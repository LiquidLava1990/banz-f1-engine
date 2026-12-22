// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in compact MoE MME path for DeepSeek V4.1 1214 large-row prefill and decode chunks.
// Controlled by BANZ_DSV41_COMPACT_MOE_MME=1 (default off), BANZ_DSV41_COMPACT_MOE_MIN_ROWS (default 256,
// range [6..2048]), BANZ_DSV41_COMPACT_MOE_M (auto/explicit), BANZ_DSV41_COMPACT_MOE_TIGHT_M
// (default 1 whenever rows >= compact_moe_min_rows(); 0 forces legacy fixed-bucket lp.chain),
// BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP (default 1; per-slot explicit SOB Quad-SRAM TPC/MME ping-pong),
// and BANZ_DSV41_COMPACT_MOE_RMW3OP (default 0; single-loop 3-OP SRAM pipelined MoE for rows <= 128).
//
// In dense prefill (rows=2048, L=96 local experts), fixed M_exp=128 packs 96 * 128 = 12,288 rows even
// though only ~2048 * 6 / 4 = 3,072 token-expert pairs are active per rank (~32 tokens/expert avg); in
// decode (rows=48..128, e.g. B=24 x MTP4 = 96), only ~144 pairs are active across ~26..55 experts (~1.5..5
// tokens/expert). Tight-M dynamic bucketing reads topk_ids/topk_w after moe_route, skips zero-count experts
// completely, packs each active expert (and any EPLB replica) contiguously at tight bucket height
// M in {8, 16, 32, 64, 128, 256} (>256 split into 256-row chunks + tight tail), collapses all primary local
// post-MME rescales into ONE 24-TPC batched Mode-2 launch per phase, and dispatches ONE batched async
// temp-chain with 4-slot quad-SRAM Dual-MME overlap across tightly packed rows.

#include "banz_dsv41_roce_fp32.hpp"
#include "banz_dsv41_fp8_mme.hpp"
#include "banz_dsv41_eplb.hpp"
#include "banz_dsv41_arc_wave.hpp"
#include "banz_dsv41_compact_b8_ondev.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace ge {
void set_next_temp_chain_pdma_wait(DirectScalCard* card, uint64_t* io_h2d_target, double timeout_ms) noexcept;
} // namespace ge

namespace banz::dsv41 {

struct ScopedTempChainPdmaWait {
    explicit ScopedTempChainPdmaWait(::ge::DirectScalCard* card, uint64_t* io_target, double timeout_ms) noexcept {
        ::ge::set_next_temp_chain_pdma_wait(card, io_target, timeout_ms);
    }
    ~ScopedTempChainPdmaWait() noexcept {
        ::ge::set_next_temp_chain_pdma_wait(nullptr, nullptr, 0.0);
    }
    ScopedTempChainPdmaWait(const ScopedTempChainPdmaWait&) = delete;
    ScopedTempChainPdmaWait& operator=(const ScopedTempChainPdmaWait&) = delete;
};

inline constexpr const char* kCompactMoeGatherFile = "banz_moe_mme_ops_bf16.o";

// The routed experts one rank's CompactMoE plan runs, and how the router's picks map to them.
//   EP pack:         the whole experts e % world == rank, local l = e / world (96 x 2304 at TP4).
//   TP-sharded pack: every expert at this rank's 1 / world slice of the intermediate, local l = e (384 x 576 at
//                    TP4): one owner world, rank 0. A rank computes w2_r(SwiGLU(w1_r x, w3_r x)) for every pick and
//                    the layer's ffn_allreduce sums the ranks' partials. The work a rank does equals EP4's (4 x the
//                    experts at 1 / 4 the width) and is the same on every rank.
struct CompactMoeOwner {
    uint32_t world      = 1u;  // the picks are split over this many owners: this rank takes e % world == rank
    uint32_t rank       = 0u;
    uint32_t n_local    = 0u;  // experts this rank runs
    uint32_t inter      = 0u;  // intermediate width of each on this rank
    bool     tp_sharded = false;

    static CompactMoeOwner of(const ::ge::LayerGraph& graph, uint32_t rank, uint32_t world) noexcept {
        const MoeRankShard shard = moe_rank_shard(graph);
        if (shard.tp_sharded_moe) {
            return CompactMoeOwner{1u, 0u, static_cast<uint32_t>(shard.moe_local_experts),
                                   static_cast<uint32_t>(shard.moe_local_inter), true};
        }
        const auto&    moe = graph.spec().ffn.moe;
        const uint32_t w   = std::max(1u, world);
        return CompactMoeOwner{w, rank, moe.n_routed_experts / w, moe.moe_intermediate_size, false};
    }

    // Local index of global expert `e` on this rank, -1 when another rank owns it.
    int32_t local_of(int32_t e) const noexcept {
        if (e < 0 || world == 0u || static_cast<uint32_t>(e) % world != rank) return -1;
        const uint32_t l = static_cast<uint32_t>(e) / world;
        return l < n_local ? static_cast<int32_t>(l) : -1;
    }

    // The BF16 expand of the dense tiles unpacks whole 256 wide tiles only, so a slice that ends in a 64 wide tail
    // (576) runs through the FP8 unpack (banz_dsv4_mxfp4_unpack_sram_f8_pc has the tail) or not at all.
    bool needs_fp8() const noexcept { return (inter % 256u) != 0u; }

    // The FP8 MME path takes this geometry: hidden in whole 256 wide tiles, the intermediate those or a 64 wide tail.
    bool fp8_dims_ok(uint32_t hidden) const noexcept { return (hidden % 256u) == 0u && fp8_chan_k_ok(inter); }
};

// One bucket height's compact GEMM shapes, from the dense tile's shape `sample`:
//   up   (w1 or w3) [m, hidden] x [hidden, inter], C rows 2 x inter apart (gate and up side by side in moe_gu)
//   down (w2)       [m, inter]  x [inter, hidden]
inline ::ge::MmeShapeKey compact_moe_up_key(::ge::MmeShapeKey sample, uint32_t m, uint32_t hidden,
                                            uint32_t inter) noexcept {
    sample.m            = m;
    sample.k            = hidden;
    sample.n            = inter;
    sample.batch        = 1u;
    sample.a_row_stride = 0u;
    sample.c_row_stride = 2u * inter;
    return sample;
}

inline ::ge::MmeShapeKey compact_moe_down_key(::ge::MmeShapeKey sample, uint32_t m, uint32_t hidden,
                                              uint32_t inter) noexcept {
    sample.m            = m;
    sample.k            = inter;
    sample.n            = hidden;
    sample.batch        = 1u;
    sample.a_row_stride = 0u;
    sample.c_row_stride = 0u;
    return sample;
}

inline bool compact_moe_mme_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_MME");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t compact_moe_min_rows() noexcept {
    static const uint32_t mr = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_MIN_ROWS");
        if (v == nullptr || v[0] == '\0') return 256u;
        const unsigned long parsed = std::strtoul(v, nullptr, 10);
        if (parsed >= 6ul && parsed <= 2048ul) return static_cast<uint32_t>(parsed);
        return 256u;
    }();
    return mr;
}

// Explicit BANZ_DSV41_COMPACT_MOE_M override (returns 0 when unset, "0", or "auto").
inline uint32_t compact_moe_bucket_m_override() noexcept {
    const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_M");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0 ||
        std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
        return 0u;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end != v && *end == '\0' &&
        (parsed == 8ul || parsed == 16ul || parsed == 32ul || parsed == 64ul || parsed == 128ul ||
         parsed == 192ul || parsed == 256ul || parsed == 512ul)) {
        return static_cast<uint32_t>(parsed);
    }
    return 0u;
}

// Small-expert M=4/M=8 compact sub-bucket & zero-gap kickoff for small-batch decode (rows <= 96)
// (`BANZ_DSV41_COMPACT_MOE_SMALL_M8`, default 0; "1" enables M=4 sub-bucket on 1..4-row experts,
// guarantees <=8-row experts never pad to M=16, and tightens Stage-1 kickoff to k_up=2/4).
inline bool compact_moe_small_m8_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_SMALL_M8");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Per-layer hot-expert FP8 HBM bypass (`BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER`, default 0; "1"
// evaluates hot-FP8 eligibility per layer instead of rejecting globally when average k/n_local < min_pct,
// supporting skew-weighted variable k_L per layer and direct per-expert MXFP4->FP8 unpack skip).
inline bool compact_moe_hot_per_layer_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP`, default 0; "1" runs per-expert
// Up(w1||w3) -> SRAM gu -> fused_mid -> SRAM act_f8 -> Down(w2) in ONE pipelined loop for rows <= 128,
// eliminating full-layer Up->Mid->Down barriers and HBM round-trips of gu and act_f8 while overlapping
// MME w2(k) with TPC unpack_w13(k+1) and MME w13(k+1) with TPC unpack_w2(k+1)).
inline bool compact_moe_rmw3op_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_RMW3OP");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Persistent Template ECB Wave-Loop for small-batch decode (`rows <= 128`, e.g. b=72/96)
// (`BANZ_DSV41_COMPACT_MOE_DECODE_WAVE`, default 1 unless `BANZ_DSV41_COMPACT_MOE_ARC_WAVE=0`
// explicitly disables template wave-loop globally; set "0" to A/B against per-layer temp-chain compile).
inline bool compact_moe_decode_wave_on() noexcept {
    static const bool on = []() noexcept {
        if (const char* aw = std::getenv("BANZ_DSV41_COMPACT_MOE_ARC_WAVE");
            aw != nullptr && std::strcmp(aw, "0") == 0) {
            return false;
        }
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_DECODE_WAVE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool compact_moe_use_arc_wave_for(uint32_t rows) noexcept {
    return compact_moe_arc_wave_on() || (compact_moe_decode_wave_on() && rows > 0u && rows <= 128u);
}

// Auto-bucket M_exp selection when BANZ_DSV41_COMPACT_MOE_M is unset/0/auto:
//   rows >= 512 -> 128; rows >= 256 -> 64; rows > 128 -> 32; rows >= 64 -> 16 (8 when SMALL_M8=1 && rows <= 96); rows < 64 -> 8.
// Using M_exp=8 for rows < 64 ensures need_gu + total_scratch (~3.01 * cap * up_row_bytes) fits inside
// the moe_gu tail for rows=32/48 without falling back to the dense legacy MoE graph.
// When an explicit large prefill override (e.g. BANZ_DSV41_COMPACT_MOE_M=256 for b=2048) is active in a
// multi-bucket process, cap small decode buckets (rows < 512) to their auto tier so b=6..256 never bloat
// `cap` or spill into tail_scratch_alloc.
inline uint32_t compact_moe_bucket_m(uint32_t rows = 0u) noexcept {
    auto auto_m = [](uint32_t r) noexcept -> uint32_t {
        if (r == 0u || r >= 512u) return 128u;
        if (r >= 256u) return 64u;
        if (r > 128u) return 32u;
        if (r >= 64u) return (compact_moe_small_m8_on() && r <= 96u) ? 8u : 16u;
        return 8u;
    };
    const uint32_t explicit_m = compact_moe_bucket_m_override();
    if (explicit_m != 0u) {
        if (rows > 0u && rows < 512u) {
            const uint32_t am = auto_m(rows);
            if (explicit_m > am) return am;
        }
        return explicit_m;
    }
    return auto_m(rows);
}

// Dynamic Tight-M expert bucketing toggle (BANZ_DSV41_COMPACT_MOE_TIGHT_M):
// returns -1 when unset/auto (defaults ON whenever rows >= compact_moe_min_rows()),
// 0 when explicitly disabled, 1 when explicitly enabled.
inline int compact_moe_tight_m_override() noexcept {
    static const int ov = []() noexcept -> int {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_TIGHT_M");
        if (v == nullptr || v[0] == '\0') return -1;
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "1") == 0) return 1;
        return -1;
    }();
    return ov;
}

inline bool compact_moe_tight_m_on(uint32_t rows) noexcept {
    const int ov = compact_moe_tight_m_override();
    if (ov >= 0) return ov != 0;
    return rows >= compact_moe_min_rows();
}

// Defer fixed-bucket `lp.chain` preparation when Tight-M is ready (default ON; 0 forces eager prepare).
// Saves ~65-80 MiB of chain_slab HBM per bucket so multi-bucket decode/prefill never spills to host_shared.
inline bool compact_moe_lazy_fixed_chain_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_LAZY_FIXED_CHAIN");
    return v == nullptr || v[0] != '0';
}

inline bool tight_m_batch_rescale_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_TIGHT_M_BATCH_RESCALE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// True 4-slot Quad-SRAM TPC/MME ping-pong overlap via per-slot explicit SOBs
// (`BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP`, default 1 when FP8 Tight-M Dual-MME is active;
// set 0 to A/B against the legacy shared-SOB schedule).
inline bool compact_moe_true_overlap_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Fused dual-matrix w1+w3 MXFP4->FP8_143 SRAM unpack (mode 3, -1,080 launches/step on b=96, -2,040 on b=2048;
// default 1, set "0" to A/B against separate w1 + w3 unpack launches).
inline bool compact_moe_fused_unpack_w13_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_FUSED_UNPACK_W13");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// 2-Expert Dual-Slot Batched SRAM Unpack + 4-GEMM B2B MME Burst (`BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK`):
//   unset / "auto" (default): Down pair unpack enabled for ALL rows (packs 2 Down w2 experts into 1 Mode-3
//                             24-TPC launch while preserving full 4-slot Quad-SRAM ping-pong overlap,
//                             cutting -1,920 Down TPC launches/step on b=2048); Up 2-expert pair burst
//                             enabled when `rows <= 128` (packs 2 contiguous Up w1+w3 experts into 1 launch).
//   "0"                     : disabled (A/B baseline).
//   "1"                     : enabled (Down pair unpack for all rows; Up 2-expert pair burst for rows <= 128).
//   "2"                     : force both Up and Down 2-expert pair unpack at all rows.
inline int compact_moe_pair_unpack_override() noexcept {
    static const int ov = []() noexcept -> int {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
            return -1;
        }
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "1") == 0) return 1;
        if (std::strcmp(v, "2") == 0) return 2;
        return -1;
    }();
    return ov;
}

inline bool compact_moe_pair_unpack_down_on(uint32_t /*rows*/) noexcept {
    const int ov = compact_moe_pair_unpack_override();
    if (ov == 0) return false;
    return true;
}

inline bool compact_moe_pair_unpack_up_on(uint32_t rows) noexcept {
    const int ov = compact_moe_pair_unpack_override();
    if (ov == 0) return false;
    if (ov >= 2) return true;
    return rows <= 128u;
}

// Fused post-Up-MME Up-Rescale + Clamped SwiGLU + UE8M0 Q32 + FP8_143 row-quant pass
// (`BANZ_DSV41_COMPACT_MOE_FUSED_MID`, default 1; set "0" to A/B against unfused 3-pass sequence).
inline bool compact_moe_fused_mid_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_FUSED_MID");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Fused Phase-1 BF16 Gather + exact FP8_143 row-quant pass
// (`BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8`, default 1; set "0" to A/B against unfused 2-pass sequence).
inline bool compact_moe_fused_gather_f8_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Fast temp-chain ECB compilation toggle (`BANZ_TEMP_ECB_FAST_COMPILE`, default ON; set "0" for A/B).
// Compatible with both host-direct (`BANZ_TEMP_ECB_HOST_DIRECT=1`) and HBM temp rings
// (`BANZ_TEMP_ECB_HOST_DIRECT=0`, e.g. 16 MiB HBM ring) whenever `BANZ_TEMP_ECB_MIB >= 8`.
// Fail-closed guard: `hw_direct_scal.cpp` disables `use_fast_broadcast` when `BANZ_INLINE_FIRST_BOX=1`
// and disables `fast_1box_shadow` when `BANZ_GROUP_EQUAL_WAITS=1`; turning off delta compaction under
// those flags falls back to the unshared 24-TPC plain stream (8.5x-9x larger ECB: 3.25 MiB vs 384 KiB),
// so only disable delta compaction when `fast_1box_shadow` can actually engage.
inline bool compact_moe_temp_ecb_fast_compile_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_TEMP_ECB_FAST_COMPILE");
        if (v != nullptr && v[0] == '0') return false;
        const char* ib = std::getenv("BANZ_INLINE_FIRST_BOX");
        if (ib != nullptr && std::strcmp(ib, "1") == 0) return false;
        const char* gw = std::getenv("BANZ_GROUP_EQUAL_WAITS");
        if (gw != nullptr && std::strcmp(gw, "1") == 0) return false;
        uint32_t mib = 16u;
        if (const char* env_mib = std::getenv("BANZ_TEMP_ECB_MIB")) {
            if (env_mib[0] != '\0') {
                char* endp = nullptr;
                const unsigned long parsed = std::strtoul(env_mib, &endp, 10);
                if (endp != env_mib && *endp == '\0' && parsed >= 4ul) {
                    mib = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64ul));
                }
            }
        }
        return mib >= 8u;
    }();
    return on;
}

inline constexpr uint32_t kHotExpertFp8BudgetAuto = 0xFFFFFFFFu;

// Opt-in per-card HBM budget (MiB) for caching pre-unpacked native `FP8_143` weights of the hottest
// local routed experts per layer (`BANZ_DSV41_HOT_EXPERT_FP8_MIB`, default 0 = OFF; `"auto"` sizes
// Backbone automatically to `free_hbm - 4.0 GiB` leaving headroom for `VmoeHotFp8` / `MtpHotFp8` /
// `b=2048` FP8 scratch, while explicit numeric MiB values `[1..65536]` are strictly respected).
// Each cached local expert uses `3 * hidden * inter` bytes (`33.75 MiB` at `5120 x 2304`), allowing
// MME to read native `FP8_143` weights directly from HBM (`mem_b = HBM`) with zero TPC unpack ops
// and zero SRAM slot contention.
inline uint32_t hot_expert_fp8_mib() noexcept {
    static const uint32_t mib = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_HOT_EXPERT_FP8_MIB");
        if (v == nullptr || v[0] == '\0') return 0u;
        if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return kHotExpertFp8BudgetAuto;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0' || parsed == 0ul) return 0u;
        return static_cast<uint32_t>(std::min<unsigned long>(parsed, 65536ul));
    }();
    return mib;
}

inline bool hot_expert_fp8_explicitly_disabled() noexcept {
    static const bool off = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_HOT_EXPERT_FP8_MIB");
        return v != nullptr && std::strcmp(v, "0") == 0;
    }();
    return off;
}

// Number of routing histogram warmup steps before populating the Hot-Expert FP8 HBM cache
// (`BANZ_DSV41_HOT_EXPERT_FP8_WARMUP`, default 1; 0 = static boot prefill of local experts 0..K-1).
inline uint32_t hot_expert_fp8_warmup_steps() noexcept {
    static const uint32_t steps = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_HOT_EXPERT_FP8_WARMUP");
        if (v == nullptr || v[0] == '\0') return 1u;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0') return 1u;
        return static_cast<uint32_t>(std::min<unsigned long>(parsed, 64ul));
    }();
    return steps;
}

inline constexpr uint32_t kCompactMoeHotDefaultMinPct = 12u;

// Minimum hot-expert coverage percentage (`BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT`, default 12 -> 12%,
// matching `k * 8 >= n_local` for n_local=32/64/96/128) required before CompactMoE Tight-M splits
// into separate hot-HBM and cold-SRAM loops. Low-coverage shared banks (e.g. Backbone k=3/96 = 3.1%)
// regress Tight-M by +3..5 ms while Quad-SRAM ping-pong already hides 100% of cold unpacks, whereas
// high-coverage banks (e.g. MTP k=12/32 = 37.5%) stay enabled. Set 0 to allow any k > 0.
inline uint32_t compact_moe_hot_min_pct() noexcept {
    static const uint32_t pct = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT");
        if (v == nullptr || v[0] == '\0') return kCompactMoeHotDefaultMinPct;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0') return kCompactMoeHotDefaultMinPct;
        return static_cast<uint32_t>(std::min<unsigned long>(parsed, 100ul));
    }();
    return pct;
}

inline constexpr bool compact_moe_hot_coverage_ok(uint32_t k_per_layer,
                                                  uint32_t n_local,
                                                  uint32_t min_pct = kCompactMoeHotDefaultMinPct) noexcept {
    if (k_per_layer == 0u || n_local == 0u) return false;
    if (min_pct == 0u) return true;
    return static_cast<uint64_t>(k_per_layer) * 100ULL >=
           static_cast<uint64_t>(n_local) * static_cast<uint64_t>(min_pct);
}

// EPLB periodic rebalance interval in steps (`BANZ_DSV41_EPLB_REBALANCE_INTERVAL`):
//   0 (default) = one-shot after initial warmup (zero periodic ~460 ms live-serving stalls);
//   N > 0       = rebalance every N completed steps.
// Read dynamically (cached inside SharedMesh at construction) so unit tests can vary env cleanly.
inline uint64_t eplb_rebalance_interval_steps() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_REBALANCE_INTERVAL");
    if (raw == nullptr || raw[0] == '\0') return 0ULL;
    uint64_t v = 0ULL;
    if (!eplb_detail::parse_strict_u64(raw, v)) return 0ULL;
    return v;
}

// Minimum completed steps before EPLB triggers its initial replica install (`BANZ_DSV41_EPLB_WARMUP_STEPS`,
// default 1; 0 treated as 1; clamped to [1..1000000]). Cached inside SharedMesh at construction.
inline uint64_t eplb_rebalance_warmup_steps() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_WARMUP_STEPS");
    if (raw == nullptr || raw[0] == '\0') return 1ULL;
    uint64_t v = 1ULL;
    if (!eplb_detail::parse_strict_u64(raw, v) || v == 0ULL) return 1ULL;
    return std::min<uint64_t>(v, 1000000ULL);
}

inline constexpr uint32_t kCompactMoeKickoffAuto = 0xFFFFFFFFu;

// Two-stage kickoff pipelining for Tight-M async temp-chain dispatch (`BANZ_DSV41_COMPACT_MOE_KICKOFF_E`):
//   "auto" / unset (default) -> splits [0, n_eg) into a small kickoff sub-chain [0, k0) + tail [k0, n_eg)
//                               when `can_async_main && n_eg >= 24`, so GPU begins executing the heaviest
//                               k0 experts immediately while CPU compiles the remaining (n_eg - k0) experts!
//   "0"                      -> disabled (single monolithic temp-chain per layer for A/B).
//   N in [2..64]             -> explicit even kickoff expert count.
inline uint32_t compact_moe_kickoff_experts() noexcept {
    static const uint32_t cfg = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_KICKOFF_E");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
            return kCompactMoeKickoffAuto;
        }
        if (std::strcmp(v, "0") == 0) return 0u;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0' || parsed < 2ul) return 0u;
        const uint32_t clamped = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64ul));
        return clamped & ~1u;
    }();
    return cfg;
}

// Pure kickoff split selector returning `k0` in [0, n_eg): 0 means single monolithic chain.
// Always picks an even `k0` (preserves Dual-MME pairing) with at least 8 experts left in the tail.
inline constexpr uint32_t choose_compact_moe_kickoff_k0(uint32_t n_eg, uint32_t cfg_val) noexcept {
    if (cfg_val == 0u || n_eg < 24u) return 0u;
    uint32_t k0 = 0u;
    if (cfg_val == kCompactMoeKickoffAuto) {
        // ~20% of active experts, rounded up to even and clamped to [8..16]:
        //   b=96  (n_eg ~ 75) -> k0 = 16 (GPU ~290 us hides ~185 us tail compile)
        //   b=2048 (n_eg = 96) -> k0 = 16 (GPU ~650 us hides ~350 us tail compile)
        k0 = ((n_eg + 4u) / 5u + 1u) & ~1u;
        if (k0 < 8u) k0 = 8u;
        if (k0 > 16u) k0 = 16u;
    } else {
        k0 = cfg_val & ~1u;
    }
    if (k0 < 2u || k0 + 8u > n_eg) return 0u;
    return k0;
}

// Phase-split async pipelining mode for Tight-M (`BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT`, default 2):
//   0 -> disabled (legacy expert-split kickoff or single monolithic chain)
//   1 -> 3-stage Phase-Split:
//          Stage 1: `gather_f8` (all rows) + `Up[0 .. k_up)`
//          Stage 2: `Up[k_up .. n_eg)` + `fused_mid` (all rows)
//          Stage 3: `Down[0 .. n_eg)` + `down_rescale` (all rows)
//   2 -> 2-stage Kickoff (default):
//          Stage 1: `gather_f8` (all rows) + `Up[0 .. k_up)` (~15-25 us exposed CPU compile)
//          Stage 2: `Up[k_up .. n_eg)` + `fused_mid` (all rows) + `Down[0 .. n_eg)` + `down_rescale` (all rows)
//        Cuts 120 -> 80 temp chains/step (-40 SCAL submits, -40 full-chip barriers) and allows
//        cold Down `w2` unpack to overlap behind `fused_mid` tail!
inline uint32_t compact_moe_phase_split_mode() noexcept {
    static const uint32_t mode = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT");
        if (v == nullptr || v[0] == '\0') return 2u;
        if (std::strcmp(v, "0") == 0) return 0u;
        if (std::strcmp(v, "1") == 0) return 1u;
        if (std::strcmp(v, "2") == 0) return 2u;
        return 2u;
    }();
    return mode;
}

inline bool compact_moe_phase_split_on() noexcept {
    return compact_moe_phase_split_mode() != 0u;
}

// Pure Stage-1 `Up` kickoff expert count for 2/3-stage phase-split: returns even `k_up` in [2, n_eg - 4],
// or 0 to execute as a single monolithic chain.
inline constexpr uint32_t choose_compact_moe_phase_split_k_up(uint32_t n_eg,
                                                              uint32_t cfg_val,
                                                              bool small_m8 = false) noexcept {
    if (cfg_val == 0u || n_eg < (small_m8 ? 6u : 10u)) return 0u;
    uint32_t k_up = 0u;
    if (cfg_val == kCompactMoeKickoffAuto) {
        // Ultra-small Stage-1 kickoff so GPU starts in < 15 us while Stage 2 compiles 100% behind GPU:
        //   small_m8 && n_eg <= 28 -> k_up = 2 (zero-gap kickoff for b=24..96 small experts)
        //   n_eg in [10..36] (b=24..96, avg_act_e~26) -> k_up = 4 (9 TPC ops ~10 us exposed)
        //   n_eg in [37..64]                          -> k_up = 6 (13 TPC ops ~14 us exposed)
        //   n_eg >= 65       (b=2048, n_eg = 96)      -> k_up = 8 (17 TPC ops ~18 us exposed;
        //                                                ~240 us Stage-1 GPU hides Stage-2 compile)
        if (small_m8 && n_eg <= 28u) {
            k_up = 2u;
        } else if (n_eg <= (small_m8 ? 48u : 36u)) {
            k_up = 4u;
        } else if (n_eg <= 64u) {
            k_up = 6u;
        } else {
            k_up = 8u;
        }
    } else {
        k_up = cfg_val & ~1u;
    }
    if (k_up < 2u || k_up + 4u > n_eg) return 0u;
    return k_up;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline void copy_from_wc_scratch_avx512(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    // Align source pointer to 64 bytes for full cache-line VMOVNTDQA streaming burst loads from WC memory.
    const uintptr_t mis = reinterpret_cast<uintptr_t>(src) & 63u;
    if (mis != 0u) {
        const size_t lead = std::min<size_t>(64u - mis, bytes);
        std::memcpy(dst, src, lead);
        i += lead;
    }
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i v0 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i)));
        const __m512i v1 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 64u)));
        const __m512i v2 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 128u)));
        const __m512i v3 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 192u)));
        _mm512_storeu_si512(static_cast<void*>(dst + i), v0);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 64u), v1);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 128u), v2);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 192u), v3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i v = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i)));
        _mm512_storeu_si512(static_cast<void*>(dst + i), v);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
}

__attribute__((target("avx2")))
inline void copy_from_wc_scratch_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    // Align source pointer to 32 bytes for VMOVNTDQA streaming burst loads from WC host_shared memory.
    const uintptr_t mis = reinterpret_cast<uintptr_t>(src) & 31u;
    if (mis != 0u) {
        const size_t lead = std::min<size_t>(32u - mis, bytes);
        std::memcpy(dst, src, lead);
        i += lead;
    }
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i v2 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i v3 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
}
#endif

// Streaming copy from SCAL host_shared (often write-combining / uncached DMA memory) into L1/L2-cached RAM.
inline void copy_from_wc_scratch(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int wc_isa = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (wc_isa >= 2 && bytes >= 128u) {
        copy_from_wc_scratch_avx512(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
        return;
    }
    if (wc_isa >= 1 && bytes >= 64u) {
        copy_from_wc_scratch_avx2(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

inline constexpr uint32_t kTightMBucketCount = 7u;
inline constexpr uint32_t kTightMBuckets[kTightMBucketCount] = {4u, 8u, 16u, 32u, 64u, 128u, 256u};
inline constexpr uint32_t kTightMMaxBucket   = 256u;
inline constexpr uint8_t  kTightMAllMask     = static_cast<uint8_t>((1u << kTightMBucketCount) - 1u);
inline constexpr uint8_t  kTightMNoM4Mask    = static_cast<uint8_t>(kTightMAllMask & ~uint8_t(1u));

inline constexpr int tight_m_bucket_idx(uint32_t m_rows) noexcept {
    if (m_rows >= 4u && m_rows <= 256u && (m_rows & (m_rows - 1u)) == 0u) {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<int>(__builtin_ctz(m_rows)) - 2;
#else
        switch (m_rows) {
        case 4u:   return 0;
        case 8u:   return 1;
        case 16u:  return 2;
        case 32u:  return 3;
        case 64u:  return 4;
        case 128u: return 5;
        case 256u: return 6;
        default:   return -1;
        }
#endif
    }
    return -1;
}

inline constexpr uint32_t tight_m_bucket_for(uint32_t cnt) noexcept {
    if (cnt <= 8u)   return 8u;
    if (cnt <= 16u)  return 16u;
    if (cnt <= 32u)  return 32u;
    if (cnt <= 64u)  return 64u;
    if (cnt <= 128u) return 128u;
    return 256u;
}

inline constexpr uint32_t tight_m_bucket_for_small(uint32_t cnt, bool allow_m4) noexcept {
    if (allow_m4 && cnt <= 4u) return 4u;
    return tight_m_bucket_for(cnt);
}

inline constexpr uint32_t tight_m_max_bucket_for_mask(uint8_t avail_mask) noexcept {
    for (int b = static_cast<int>(kTightMBucketCount) - 1; b >= 0; --b) {
        if ((avail_mask & static_cast<uint8_t>(1u << b)) != 0u) return kTightMBuckets[b];
    }
    return 0u;
}

inline constexpr uint32_t tight_m_bucket_for_mask(uint32_t cnt, uint8_t avail_mask) noexcept {
    uint32_t last = 0u;
    for (uint32_t b = 0u; b < kTightMBucketCount; ++b) {
        if ((avail_mask & static_cast<uint8_t>(1u << b)) == 0u) continue;
        last = kTightMBuckets[b];
        if (cnt <= last) return last;
    }
    return last;
}

struct TightMRoutedItem {
    uint32_t tk         = 0u;
    int32_t  tok        = -1;
    float    w          = 0.0f;
    uint32_t local_slot = 0u;
};

struct TightMChunk {
    uint32_t local_e  = 0u;
    uint32_t row_off  = 0u;
    uint32_t m_rows   = 0u;
    uint32_t real_cnt = 0u;
};

struct TightMExpertGroup {
    uint32_t local_e    = 0u;
    uint32_t chunk_beg  = 0u;
    uint32_t chunk_end  = 0u;
    uint32_t row_off    = 0u;
    uint32_t total_rows = 0u;
    uint32_t first_m    = 0u;
    uint32_t real_cnt   = 0u;
};

struct TightMPackPlan {
    bool                           fits              = false;
    uint32_t                       total_packed_rows = 0u;
    uint32_t                       active_experts    = 0u;
    uint32_t                       skipped_experts   = 0u;
    std::vector<TightMExpertGroup> groups;
    std::vector<TightMChunk>       chunks;
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline uint32_t collect_tight_m_routed_avx512(const int32_t* topk_ids,
                                              const float* topk_w,
                                              uint32_t eff_rows,
                                              uint32_t top_k,
                                              uint32_t rank,
                                              uint32_t w_mask,
                                              uint32_t w_shift,
                                              uint32_t n_local,
                                              uint32_t* tm_cnt_p,
                                              TightMRoutedItem* dst) noexcept {
    const uint32_t total      = eff_rows * top_k;
    const uint64_t max_eid64  = static_cast<uint64_t>(n_local) << w_shift;
    const bool     use_u32rng = (max_eid64 <= 0xFFFFFFFFULL);
    const __m512i  v_max_eid  = _mm512_set1_epi32(static_cast<int32_t>(use_u32rng ? static_cast<uint32_t>(max_eid64) : 0u));
    const __m512i  v_neg1     = _mm512_set1_epi32(-1);
    const __m512i  v_wmask    = _mm512_set1_epi32(static_cast<int32_t>(w_mask));
    const __m512i  v_rank     = _mm512_set1_epi32(static_cast<int32_t>(rank));
    const __m512i  v_nloc     = _mm512_set1_epi32(static_cast<int32_t>(n_local));
    const __m128i  v_shift    = _mm_cvtsi32_si128(static_cast<int32_t>(w_shift));
    const bool     tk_is_6    = (top_k == 6u && total <= 0x7FFFFFFDu);
    const bool     tk_pow2    = (top_k > 0u) && ((top_k & (top_k - 1u)) == 0u);
    const uint32_t tk_shift   = tk_pow2 ? static_cast<uint32_t>(__builtin_ctz(top_k)) : 0u;
    uint32_t       n_out      = 0u;
    uint32_t       tk         = 0u;
    uint32_t       cur_tok    = 0u;
    uint32_t       next_tok   = top_k;

    auto emit_one = [&](uint32_t idx, uint32_t l) noexcept {
        uint32_t tok = 0u;
        if (tk_is_6) {
            // Exact branchless division by 6 for all idx <= 2,147,483,645 (`ceil(2^32 / 6) = 0x2AAAAAAB`).
            tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
        } else if (tk_pow2) {
            tok = idx >> tk_shift;
        } else {
            while (idx >= next_tok) {
                ++cur_tok;
                next_tok += top_k;
            }
            tok = cur_tok;
        }
        ++tm_cnt_p[l];
        dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
    };

    if (tk_is_6 && use_u32rng) {
        for (; tk + 16u <= total; tk += 16u) {
            const __m512i   v_eid  = _mm512_loadu_si512(reinterpret_cast<const void*>(topk_ids + tk));
            const __mmask16 m_rng  = _mm512_cmplt_epu32_mask(v_eid, v_max_eid);
            const __mmask16 m_rank = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_eid, v_wmask), v_rank);
            uint32_t        mask   = static_cast<uint32_t>(m_rng & m_rank);
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                const uint32_t tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
            } while (mask != 0u);
        }
    } else {
        for (; tk + 16u <= total; tk += 16u) {
            const __m512i   v_eid    = _mm512_loadu_si512(reinterpret_cast<const void*>(topk_ids + tk));
            const __mmask16 m_nonneg = _mm512_cmpgt_epi32_mask(v_eid, v_neg1);
            const __mmask16 m_rank   = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_eid, v_wmask), v_rank);
            const __m512i   v_loc    = _mm512_srl_epi32(v_eid, v_shift);
            const __mmask16 m_loc    = _mm512_cmpgt_epi32_mask(v_nloc, v_loc);
            uint32_t        mask     = static_cast<uint32_t>(m_nonneg & m_rank & m_loc);
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                emit_one(idx, l);
            } while (mask != 0u);
        }
    }
    for (; tk < total; ++tk) {
        const int32_t eid = topk_ids[tk];
        if (eid < 0) continue;
        const uint32_t ueid = static_cast<uint32_t>(eid);
        if ((ueid & w_mask) != rank) continue;
        const uint32_t l = ueid >> w_shift;
        if (l >= n_local) continue;
        emit_one(tk, l);
    }
    return n_out;
}

__attribute__((target("avx2")))
inline uint32_t collect_tight_m_routed_avx2(const int32_t* topk_ids,
                                            const float* topk_w,
                                            uint32_t eff_rows,
                                            uint32_t top_k,
                                            uint32_t rank,
                                            uint32_t w_mask,
                                            uint32_t w_shift,
                                            uint32_t n_local,
                                            uint32_t* tm_cnt_p,
                                            TightMRoutedItem* dst) noexcept {
    const uint32_t total    = eff_rows * top_k;
    const __m256i  v_wmask  = _mm256_set1_epi32(static_cast<int32_t>(w_mask));
    const __m256i  v_rank   = _mm256_set1_epi32(static_cast<int32_t>(rank));
    const __m256i  v_nloc   = _mm256_set1_epi32(static_cast<int32_t>(n_local));
    const __m128i  v_shift  = _mm_cvtsi32_si128(static_cast<int32_t>(w_shift));
    const bool     tk_is_6  = (top_k == 6u && total <= 0x7FFFFFFDu);
    const bool     tk_pow2  = (top_k > 0u) && ((top_k & (top_k - 1u)) == 0u);
    const uint32_t tk_shift = tk_pow2 ? static_cast<uint32_t>(__builtin_ctz(top_k)) : 0u;
    uint32_t       n_out    = 0u;
    uint32_t       tk       = 0u;
    uint32_t       cur_tok  = 0u;
    uint32_t       next_tok = top_k;

    auto emit_one = [&](uint32_t idx, uint32_t l) noexcept {
        uint32_t tok = 0u;
        if (tk_is_6) {
            tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
        } else if (tk_pow2) {
            tok = idx >> tk_shift;
        } else {
            while (idx >= next_tok) {
                ++cur_tok;
                next_tok += top_k;
            }
            tok = cur_tok;
        }
        ++tm_cnt_p[l];
        dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
    };

    const __m256i v_neg1 = _mm256_set1_epi32(-1);
    if (tk_is_6) {
        for (; tk + 8u <= total; tk += 8u) {
            const __m256i v_eid    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(topk_ids + tk));
            const __m256i v_nonneg = _mm256_cmpgt_epi32(v_eid, v_neg1);
            const __m256i v_rem    = _mm256_and_si256(v_eid, v_wmask);
            const __m256i v_rankok = _mm256_cmpeq_epi32(v_rem, v_rank);
            const __m256i v_loc    = _mm256_srl_epi32(v_eid, v_shift);
            const __m256i v_locok  = _mm256_cmpgt_epi32(v_nloc, v_loc);
            const __m256i v_hit    = _mm256_and_si256(_mm256_and_si256(v_nonneg, v_rankok), v_locok);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(v_hit)));
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                const uint32_t tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
            } while (mask != 0u);
        }
    } else {
        for (; tk + 8u <= total; tk += 8u) {
            const __m256i v_eid    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(topk_ids + tk));
            const __m256i v_nonneg = _mm256_cmpgt_epi32(v_eid, v_neg1);
            const __m256i v_rem    = _mm256_and_si256(v_eid, v_wmask);
            const __m256i v_rankok = _mm256_cmpeq_epi32(v_rem, v_rank);
            const __m256i v_loc    = _mm256_srl_epi32(v_eid, v_shift);
            const __m256i v_locok  = _mm256_cmpgt_epi32(v_nloc, v_loc);
            const __m256i v_hit    = _mm256_and_si256(_mm256_and_si256(v_nonneg, v_rankok), v_locok);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(v_hit)));
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                emit_one(idx, l);
            } while (mask != 0u);
        }
    }
    for (; tk < total; ++tk) {
        const int32_t eid = topk_ids[tk];
        if (eid < 0) continue;
        const uint32_t ueid = static_cast<uint32_t>(eid);
        if ((ueid & w_mask) != rank) continue;
        const uint32_t l = ueid >> w_shift;
        if (l >= n_local) continue;
        emit_one(tk, l);
    }
    return n_out;
}
#endif

// Collect all local-rank routed `(tk, tok, w, local_slot)` entries into a caller-provided pre-sized
// buffer `dst[0 .. eff_rows * top_k)` without per-layer `std::vector::resize` default-initialization.
inline uint32_t collect_tight_m_routed_into(const int32_t* topk_ids,
                                            const float* topk_w,
                                            uint32_t eff_rows,
                                            uint32_t top_k,
                                            uint32_t rank,
                                            uint32_t world,
                                            uint32_t n_local,
                                            uint32_t* tm_cnt_p,
                                            TightMRoutedItem* dst) noexcept {
    const size_t n_eff_tk = static_cast<size_t>(eff_rows) * static_cast<size_t>(top_k);
    if (n_eff_tk == 0u || top_k == 0u || world == 0u || n_local == 0u || dst == nullptr) {
        return 0u;
    }
    const bool pow2_world = (world & (world - 1u)) == 0u;
    uint32_t n_out = 0u;
    if (pow2_world) {
        const uint32_t w_mask  = world - 1u;
        const uint32_t w_shift = static_cast<uint32_t>(__builtin_ctz(world));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const int route_isa = []() noexcept -> int {
            if (__builtin_cpu_supports("avx512f")) return 2;
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }();
        if (route_isa >= 2 && n_eff_tk >= 16u && n_eff_tk <= 0xFFFFFFFFu && n_local <= 0x7FFFFFFFu) {
            return collect_tight_m_routed_avx512(topk_ids, topk_w, eff_rows, top_k, rank,
                                                 w_mask, w_shift, n_local, tm_cnt_p, dst);
        }
        if (route_isa >= 1 && n_eff_tk >= 16u && n_eff_tk <= 0xFFFFFFFFu && n_local <= 0x7FFFFFFFu) {
            return collect_tight_m_routed_avx2(topk_ids, topk_w, eff_rows, top_k, rank,
                                               w_mask, w_shift, n_local, tm_cnt_p, dst);
        }
#endif
        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const uint32_t base_tk = tok * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t tk = base_tk + k;
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if ((ueid & w_mask) != rank) continue;
                const uint32_t l = ueid >> w_shift;
                if (l >= n_local) continue;
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), topk_w[tk], l};
            }
        }
    } else {
        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const uint32_t base_tk = tok * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t tk = base_tk + k;
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if ((ueid % world) != rank) continue;
                const uint32_t l = ueid / world;
                if (l >= n_local) continue;
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), topk_w[tk], l};
            }
        }
    }
    return n_out;
}

inline void collect_tight_m_routed_fast(const int32_t* topk_ids,
                                        const float* topk_w,
                                        uint32_t eff_rows,
                                        uint32_t top_k,
                                        uint32_t rank,
                                        uint32_t world,
                                        uint32_t n_local,
                                        uint32_t* tm_cnt_p,
                                        std::vector<TightMRoutedItem>& out_routed) {
    const size_t n_eff_tk = static_cast<size_t>(eff_rows) * static_cast<size_t>(top_k);
    if (n_eff_tk == 0u || top_k == 0u || world == 0u || n_local == 0u) {
        out_routed.clear();
        return;
    }
    if (out_routed.size() < n_eff_tk) out_routed.resize(n_eff_tk);
    const uint32_t n_out = collect_tight_m_routed_into(
        topk_ids, topk_w, eff_rows, top_k, rank, world, n_local, tm_cnt_p, out_routed.data());
    out_routed.resize(n_out);
}

// Multi-chunk routed token collector for Layer-Major prefill (unpacks each local expert ONCE
// across C chunks of `chunk_rows`, skipping padded tail rows cleanly so their slot_row stays -1).
inline uint32_t collect_tight_m_routed_multi_chunk_into(const int32_t* topk_ids,
                                                        const float* topk_w,
                                                        uint32_t num_chunks,
                                                        uint32_t chunk_rows,
                                                        const uint32_t* chunk_active_rows,
                                                        uint32_t top_k,
                                                        uint32_t rank,
                                                        uint32_t world,
                                                        uint32_t n_local,
                                                        uint32_t* __restrict__ tm_cnt_p,
                                                        TightMRoutedItem* __restrict__ dst) noexcept {
    if (topk_ids == nullptr || topk_w == nullptr || chunk_active_rows == nullptr ||
        num_chunks == 0u || chunk_rows == 0u || top_k == 0u || world == 0u || n_local == 0u) {
        return 0u;
    }
    const bool pow2_world = (world & (world - 1u)) == 0u;
    const uint32_t w_mask = world - 1u;
    const uint32_t w_shift = pow2_world ? static_cast<uint32_t>(__builtin_ctz(world)) : 0u;
    uint32_t n_out = 0u;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t act = std::min(chunk_active_rows[c], chunk_rows);
        const uint32_t row_base = c * chunk_rows;
        if (pow2_world) {
            for (uint32_t t = 0u; t < act; ++t) {
                const uint32_t g_tok   = row_base + t;
                const uint32_t base_tk = g_tok * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t tk = base_tk + k;
                    const int32_t eid = topk_ids[tk];
                    if (eid < 0) continue;
                    const uint32_t ueid = static_cast<uint32_t>(eid);
                    if ((ueid & w_mask) != rank) continue;
                    const uint32_t l = ueid >> w_shift;
                    if (l >= n_local) continue;
                    ++tm_cnt_p[l];
                    dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(g_tok), topk_w[tk], l};
                }
            }
        } else {
            for (uint32_t t = 0u; t < act; ++t) {
                const uint32_t g_tok   = row_base + t;
                const uint32_t base_tk = g_tok * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t tk = base_tk + k;
                    const int32_t eid = topk_ids[tk];
                    if (eid < 0) continue;
                    const uint32_t ueid = static_cast<uint32_t>(eid);
                    if ((ueid % world) != rank) continue;
                    const uint32_t l = ueid / world;
                    if (l >= n_local) continue;
                    ++tm_cnt_p[l];
                    dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(g_tok), topk_w[tk], l};
                }
            }
        }
    }
    return n_out;
}

// Optional multi-chunk buffer overlay for Layer-Major prefill (`BANZ_DSV41_LAYER_MAJOR_PREFILL=1`).
// Runs ONE Tight-M Dual-MME Quad-SRAM pass over `num_chunks * chunk_rows` tokens so all local experts
// unpack ONCE per layer instead of once per chunk.
struct MultiChunkMoeExecArgs {
    uint32_t        total_rows         = 0u;
    uint32_t        cap                = 0u;
    uint32_t        num_chunks         = 0u;
    uint32_t        chunk_rows         = 0u;
    const uint32_t* chunk_active_rows  = nullptr; // [num_chunks]
    const int32_t*  host_topk_ids      = nullptr; // [total_rows * top_k]
    const float*    host_topk_w        = nullptr; // [total_rows * top_k]
    uint64_t        ffn_in_q8_va       = 0ULL;    // BF16 [total_rows, hidden]
    uint64_t        x_bkt_va           = 0ULL;    // BF16 [cap, hidden]
    uint64_t        x_f8_va            = 0ULL;    // FP8  [cap, hidden]
    uint64_t        act_f8_va          = 0ULL;    // FP8  [cap, inter] (may alias x_f8_va)
    uint64_t        x_row_scale_va     = 0ULL;    // FP32 [cap]
    uint64_t        act_row_scale_va   = 0ULL;    // FP32 [cap]
    uint64_t        moe_gu_va          = 0ULL;    // BF16 [cap, 2*inter]
    uint64_t        moe_act_va         = 0ULL;    // BF16 [cap, inter]
    uint64_t        moe_rout_va        = 0ULL;    // BF16 [cap, hidden]
    uint64_t        bkt_tok_va         = 0ULL;    // I32  [cap]
    uint64_t        ovf_tok_va         = 0ULL;    // bkt_tok_va + align_up_256(cap * 4)
    uint64_t        ovf_w_va           = 0ULL;    // ovf_tok_va + align_up_256(cap * 4)
    uint64_t        route_w_va         = 0ULL;
    uint64_t        slot_row_va        = 0ULL;    // I32  [total_rows, top_k]
    uint64_t        dummy_sc_va        = 0ULL;    // FP32 [1]
    uint32_t*       out_packed_rows    = nullptr;
    uint32_t*       out_active_experts = nullptr;
    bool            force_sync_chain   = false;
};

// Build contiguous Tight-M bucket plan for all active local/replica slots (`counts[0..n_slots-1]`).
// Zero-count experts are skipped completely; active experts are rounded up to {8, 16, 32, 64, 128, 256}
// (splitting counts > max_bucket into max_bucket chunks + a tight-bucketed tail), sorted descending
// by bucket height for Dual-MME balance and QMAN delta compaction, and bounded strictly by `cap`.
inline bool build_tight_m_plan(uint32_t n_slots,
                               uint32_t cap,
                               uint8_t avail_mask,
                               const uint32_t* counts,
                               TightMPackPlan& out,
                               uint32_t n_local = 0u) {
    out.fits              = false;
    out.total_packed_rows = 0u;
    out.active_experts    = 0u;
    out.skipped_experts   = 0u;
    out.groups.clear();
    out.chunks.clear();

    const uint32_t max_b = tight_m_max_bucket_for_mask(avail_mask);
    if (max_b == 0u) return false;
    if (n_slots > 0u && counts == nullptr) return false;

    // O(E) counting pass: when EPLB replicas exist (n_local > 0 && n_local < n_slots), order all
    // primary experts (e < n_local) before replica experts (e >= n_local), each descending by
    // (first_m, total_rows), so primary experts ALWAYS coalesce into ONE single batched rescale run.
    const bool split_replicas = (n_local > 0u && n_local < n_slots);
    const int max_bi = tight_m_bucket_idx(max_b);
    uint32_t bkt_cnt[2][kTightMBucketCount] = {};
    uint64_t total_rows_sum = 0ULL;
    bool top_has_multichunk[2] = {false, false};

    for (uint32_t e = 0u; e < n_slots; ++e) {
        const uint32_t cnt = counts[e];
        if (cnt == 0u) {
            ++out.skipped_experts;
            continue;
        }
        uint64_t e_padded = 0ULL;
        uint32_t first_m  = 0u;
        const uint32_t cls = (split_replicas && e >= n_local) ? 1u : 0u;
        if (cnt <= max_b) {
            first_m  = tight_m_bucket_for_mask(cnt, avail_mask);
            e_padded = static_cast<uint64_t>(first_m);
        } else {
            first_m                 = max_b;
            top_has_multichunk[cls] = true;
            const uint32_t full_chunks = cnt / max_b;
            const uint32_t rem         = cnt - full_chunks * max_b;
            e_padded = static_cast<uint64_t>(full_chunks) * static_cast<uint64_t>(max_b) +
                       (rem > 0u ? static_cast<uint64_t>(tight_m_bucket_for_mask(rem, avail_mask)) : 0ULL);
        }
        total_rows_sum += e_padded;
        if (total_rows_sum > static_cast<uint64_t>(cap)) {
            out.total_packed_rows = static_cast<uint32_t>(std::min<uint64_t>(total_rows_sum, 0xFFFFFFFFULL));
            return false;
        }
        const int bi = tight_m_bucket_idx(first_m);
        if (bi < 0) return false;
        ++bkt_cnt[cls][bi];
        TightMExpertGroup eg{};
        eg.local_e    = e;
        eg.total_rows = static_cast<uint32_t>(e_padded);
        eg.first_m    = first_m;
        eg.real_cnt   = cnt;
        out.groups.push_back(eg);
    }

    const uint32_t n_act = static_cast<uint32_t>(out.groups.size());
    if (n_act > 1u) {
        uint32_t bkt_off[2][kTightMBucketCount] = {};
        uint32_t cls_top_beg[2] = {0u, 0u};
        uint32_t pos = 0u;
        for (uint32_t cls = 0u; cls < (split_replicas ? 2u : 1u); ++cls) {
            cls_top_beg[cls] = pos;
            for (int b = static_cast<int>(kTightMBucketCount) - 1; b >= 0; --b) {
                bkt_off[cls][b] = pos;
                pos += bkt_cnt[cls][b];
            }
        }
        // Small stack staging buffer for up to 256 active slots (zero heap allocation in normal MoE).
        TightMExpertGroup stack_tmp[256];
        std::vector<TightMExpertGroup> heap_tmp;
        TightMExpertGroup* dst = stack_tmp;
        if (n_act > 256u) {
            heap_tmp.resize(n_act);
            dst = heap_tmp.data();
        }
        for (uint32_t i = 0u; i < n_act; ++i) {
            const uint32_t cls = (split_replicas && out.groups[i].local_e >= n_local) ? 1u : 0u;
            const int bi = tight_m_bucket_idx(out.groups[i].first_m);
            dst[bkt_off[cls][bi]++] = out.groups[i];
        }
        std::memcpy(out.groups.data(), dst, static_cast<size_t>(n_act) * sizeof(TightMExpertGroup));
        for (uint32_t cls = 0u; cls < (split_replicas ? 2u : 1u); ++cls) {
            if (top_has_multichunk[cls] && max_bi >= 0 && bkt_cnt[cls][max_bi] > 1u) {
                const uint32_t beg   = cls_top_beg[cls];
                const uint32_t top_n = bkt_cnt[cls][max_bi];
                for (uint32_t i = 1u; i < top_n; ++i) {
                    const TightMExpertGroup key = out.groups[beg + i];
                    uint32_t j = i;
                    while (j > 0u && out.groups[beg + j - 1u].total_rows < key.total_rows) {
                        out.groups[beg + j] = out.groups[beg + j - 1u];
                        --j;
                    }
                    out.groups[beg + j] = key;
                }
            }
        }
    }

    uint32_t cursor = 0u;
    for (TightMExpertGroup& eg : out.groups) {
        eg.row_off   = cursor;
        eg.chunk_beg = static_cast<uint32_t>(out.chunks.size());
        uint32_t rem = eg.real_cnt;
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_b);
            const uint32_t m_e  = tight_m_bucket_for_mask(take, avail_mask);
            out.chunks.push_back(TightMChunk{eg.local_e, cursor, m_e, take});
            cursor += m_e;
            rem    -= take;
        }
        eg.chunk_end  = static_cast<uint32_t>(out.chunks.size());
        eg.total_rows = cursor - eg.row_off;
    }

    out.total_packed_rows = cursor;
    out.active_experts    = n_act;
    out.fits              = (cursor <= cap);
    return out.fits;
}

// Scatter routed tokens from `[r_ptr, r_ptr + r_cnt)` into tightly packed `bkt_tok[0..total_packed_rows-1]`,
// `bkt_w[0..total_packed_rows-1]`, `slot_row[0..n_tk-1]`, and optional `bkt_exp[0..total_packed_rows-1]`.
// Only clears the unwritten padding tails `[write_cursor[eg.local_e], eg.row_off + eg.total_rows)` per
// active group (skipping redundant full-array memset over real rows, 100% bit-exact).
inline void scatter_tight_m_tokens_span(const TightMPackPlan& plan,
                                        uint32_t n_slots,
                                        const TightMRoutedItem* r_ptr,
                                        size_t r_cnt,
                                        std::vector<uint32_t>& write_cursor,
                                        int32_t* bkt_tok,
                                        float* bkt_w,
                                        int32_t* slot_row,
                                        size_t n_tk,
                                        bool clear_slot_row = true,
                                        int32_t* bkt_exp = nullptr,
                                        uint32_t n_local = 0u) {
    if (clear_slot_row && n_tk > 0u) {
        std::memset(slot_row, 0xFF, n_tk * sizeof(int32_t));
    }
    if (write_cursor.size() < n_slots) write_cursor.resize(n_slots);
    uint32_t* const wc = write_cursor.data();
    for (const TightMExpertGroup& eg : plan.groups) {
        wc[eg.local_e] = eg.row_off;
        if (bkt_exp != nullptr && eg.total_rows > 0u) {
            const int32_t ev = (n_local == 0u || eg.local_e < n_local)
                                   ? static_cast<int32_t>(eg.local_e)
                                   : -1;
            const uint32_t real_rows = std::min(eg.real_cnt, eg.total_rows);
            if (real_rows > 0u) {
                std::fill_n(bkt_exp + eg.row_off, real_rows, ev);
            }
            if (eg.total_rows > real_rows) {
                std::fill_n(bkt_exp + eg.row_off + real_rows, eg.total_rows - real_rows, -1);
            }
        }
    }
    for (size_t i = 0u; i < r_cnt; ++i) {
        const TightMRoutedItem& it = r_ptr[i];
        const uint32_t row = wc[it.local_slot]++;
        bkt_tok[row]       = it.tok;
        bkt_w[row]         = it.w;
        slot_row[it.tk]    = static_cast<int32_t>(row);
    }
    for (const TightMExpertGroup& eg : plan.groups) {
        const uint32_t end_row = eg.row_off + eg.total_rows;
        const uint32_t written = std::min(wc[eg.local_e], end_row);
        if (written < end_row) {
            const size_t pad = static_cast<size_t>(end_row - written);
            std::memset(bkt_tok + written, 0xFF, pad * sizeof(int32_t));
            std::memset(bkt_w + written, 0, pad * sizeof(float));
        }
    }
}

inline void scatter_tight_m_tokens(const TightMPackPlan& plan,
                                   uint32_t n_slots,
                                   const std::vector<TightMRoutedItem>& routed,
                                   std::vector<uint32_t>& write_cursor,
                                   int32_t* bkt_tok,
                                   float* bkt_w,
                                   int32_t* slot_row,
                                   size_t n_tk,
                                   bool clear_slot_row = true,
                                   int32_t* bkt_exp = nullptr,
                                   uint32_t n_local = 0u) {
    scatter_tight_m_tokens_span(plan, n_slots, routed.data(), routed.size(), write_cursor,
                                bkt_tok, bkt_w, slot_row, n_tk, clear_slot_row, bkt_exp, n_local);
}

struct TightMRescaleRun {
    bool     is_replica = false;
    uint32_t e_id       = 0u; // valid when is_replica == true
    uint32_t row_off    = 0u;
    uint32_t rows       = 0u;
};

// Coalesce active Tight-M expert groups `[eg_beg, eg_end)` into minimal rescale runs:
// - Maximal contiguous runs of primary local experts (`local_e < n_local`) merge into ONE
//   batched Mode-2 rescale op (1 single 24-TPC op covering the entire layer when EPLB is inactive).
// - EPLB replica experts (`local_e >= n_local`, whose column scales live in the replica slab)
//   emit 1 Mode-1 rescale op each on their exact disjoint row slice.
inline void build_tight_m_rescale_runs(const std::vector<TightMExpertGroup>& groups,
                                       uint32_t eg_beg,
                                       uint32_t eg_end,
                                       uint32_t n_local,
                                       std::vector<TightMRescaleRun>& out_runs) {
    out_runs.clear();
    for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
        const TightMExpertGroup& eg = groups[gi];
        if (eg.total_rows == 0u) continue;
        if (eg.local_e < n_local) {
            if (!out_runs.empty() && !out_runs.back().is_replica &&
                out_runs.back().row_off + out_runs.back().rows == eg.row_off) {
                out_runs.back().rows += eg.total_rows;
            } else {
                out_runs.push_back(TightMRescaleRun{false, 0u, eg.row_off, eg.total_rows});
            }
        } else {
            out_runs.push_back(TightMRescaleRun{true, eg.local_e, eg.row_off, eg.total_rows});
        }
    }
}

// Allocate `n_tpc` cores proportionally to each rescale run's row count (`2 <= runs.size() <= n_tpc`),
// guaranteeing at least 1 core per run and exact sum `== n_tpc`.
inline void allocate_tight_m_rescale_tpcs(const std::vector<TightMRescaleRun>& runs,
                                          uint32_t n_tpc,
                                          std::array<uint32_t, 32>& out_tpcs) noexcept {
    const uint32_t k = static_cast<uint32_t>(runs.size());
    uint64_t tot_rows = 0ULL;
    for (uint32_t i = 0u; i < k && i < 32u; ++i) {
        out_tpcs[i] = 1u;
        tot_rows += runs[i].rows;
    }
    const uint32_t rem = (n_tpc > k) ? (n_tpc - k) : 0u;
    if (rem == 0u || tot_rows == 0ULL || k == 0u) return;
    uint32_t given = 0u;
    for (uint32_t i = 0u; i < k && i < 32u; ++i) {
        const uint32_t extra = static_cast<uint32_t>((uint64_t(rem) * runs[i].rows) / tot_rows);
        out_tpcs[i] += extra;
        given += extra;
    }
    while (given < rem) {
        uint32_t best = 0u;
        uint64_t best_num = uint64_t(runs[0].rows);
        uint64_t best_den = uint64_t(out_tpcs[0]);
        for (uint32_t i = 1u; i < k && i < 32u; ++i) {
            if (uint64_t(runs[i].rows) * best_den > best_num * uint64_t(out_tpcs[i])) {
                best = i;
                best_num = uint64_t(runs[i].rows);
                best_den = uint64_t(out_tpcs[i]);
            }
        }
        ++out_tpcs[best];
        ++given;
    }
}

// Populate `TpcLaunchParams` in-place for batched per-row-expert post-MME rescale via
// `banz_moe_mme_ops_bf16.o` Mode 2 (`flags = 2` or `18` [per-column FP32 `w_scales`, BF16 in-place,
// optional bit 4 = skip invalid/pad-row stores], `num_kb = 1`):
//   `out_bf16[n, m] = (mme_out[n, m] * w_scales[n, 0, slot_exp[m]]) * row_scale[m]`.
inline void fill_tight_m_batched_rescale_params_into(::ge::TpcLaunchParams& p,
                                                     uint64_t moe_ops_va,
                                                     uint64_t moe_ops_hash,
                                                     bool moe_ops_small_vlm,
                                                     uint64_t io_va,
                                                     uint64_t col_scale_base_va,
                                                     uint32_t col_scale_stride_elems,
                                                     uint32_t n_local,
                                                     uint64_t slot_exp_va,
                                                     uint64_t row_scale_va,
                                                     uint64_t dummy_va,
                                                     uint32_t n_dim,
                                                     uint32_t m_rows,
                                                     uint32_t alloc_tpcs,
                                                     bool skip_invalid_store = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    if (skip_invalid_store && alloc_tpcs == 24u && (n_chunks % 8u) == 0u && m_rows >= 6u) {
        // 8x3 2D decomposition across N-chunks and rows: each TPC spans 1/3 of all rows
        // (smoothing hot-expert-first real/pad skew by 3-4x) and touches only 1/8 of the
        // per-expert column-scale table (2.5 KiB/expert -> 100% L0 hit rate, 24 exact boxes).
        box0 = n_chunks / 8u;
        box1 = (m_rows + 2u) / 3u;
    } else {
        choose_tpc_2d_box(n_chunks, m_rows, std::max(1u, alloc_tpcs), box0, box1);
    }

    auto mk_t3d = [](uint64_t va, ::ge::TpcTensorDataType dt,
                     uint32_t d0, uint32_t d1, uint32_t d2,
                     uint32_t s1, uint32_t s2) noexcept -> ::ge::BlockTpcTensor {
        const uint32_t ad0 = std::max(1u, d0);
        const uint32_t ad1 = std::max(1u, d1);
        const uint32_t ad2 = std::max(1u, d2);
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, ad0, ad1);
        t.dim_1_stride = (s1 != 0u) ? s1 : ad0;
        t.dim_2_size   = ad2;
        t.dim_2_stride = (s2 != 0u) ? s2 : (t.dim_1_stride * ad1);
        t.dim_3_size   = 1u;
        t.dim_3_stride = t.dim_2_stride * ad2;
        t.dim_4_size   = 1u;
        t.dim_4_stride = t.dim_3_stride;
        const uint32_t last_dim = (ad2 > 1u) ? 2u : ((ad1 > 1u) ? 1u : 0u);
        t.tensor_config = (t.tensor_config & ~(0x7u << 16)) | (last_dim << 16);
        return t;
    };

    p.kernel_text_hbm_va      = moe_ops_va;
    p.code_hash               = moe_ops_hash;
    p.small_vlm               = moe_ops_small_vlm;
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    p.grid_size[0] = n_chunks;
    p.grid_size[1] = m_rows;
    p.box_size[0]  = box0;
    p.box_size[1]  = box1;

    if (p.tensors.size() != 6u) p.tensors.resize(6u);
    p.tensors[0] = mk_t3d(io_va, ::ge::kTpcDtBf16, n_dim, m_rows, 1u, n_dim, n_dim * m_rows);
    p.tensors[1] = mk_t3d(col_scale_base_va, ::ge::kTpcDtFp32, n_dim, 1u, n_local, n_dim, col_scale_stride_elems);
    p.tensors[2] = ::ge::make_tpc_tensor_2d(slot_exp_va, ::ge::kTpcDtInt32, m_rows, 1u);
    p.tensors[3] = ::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, m_rows, 1u);
    p.tensors[4] = ::ge::make_tpc_tensor_2d(io_va, ::ge::kTpcDtBf16, n_dim, m_rows);
    p.tensors[5] = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);

    if (p.srfs.size() != 6u) p.srfs.resize(6u);
    p.srfs[0] = 2u;
    p.srfs[1] = n_dim;
    p.srfs[2] = m_rows;
    p.srfs[3] = 1u;
    p.srfs[4] = skip_invalid_store ? 18u : 2u;
    p.srfs[5] = 0u;
}

// Populate `TpcLaunchParams` in-place for fused post-Up-MME Up-Rescale + Clamped SwiGLU * route_w +
// UE8M0 Q32 + dynamic per-row FP8_143 quant via `banz_moe_mme_ops_bf16.o` Mode 6 (0-ULP bit-exact).
inline void fill_fused_up_swiglu_q32_f8_params_into(::ge::TpcLaunchParams& p,
                                                    uint64_t moe_ops_va,
                                                    uint64_t moe_ops_hash,
                                                    bool moe_ops_small_vlm,
                                                    uint64_t gu_va,
                                                    uint64_t col_scale_base_va,
                                                    uint32_t col_scale_stride_elems,
                                                    uint32_t n_experts,
                                                    uint64_t slot_exp_va,
                                                    uint64_t act_f8_va,
                                                    uint64_t x_rs_va,
                                                    uint64_t act_rs_va,
                                                    uint64_t route_w_va,
                                                    uint32_t inter,
                                                    uint32_t m_rows,
                                                    uint32_t m_exp_arg,
                                                    uint32_t mode6_flags,
                                                    uint32_t alloc_tpcs) {
    const uint32_t eff_tpcs = std::max(1u, alloc_tpcs);
    const bool use_blk8_cyclic = ((mode6_flags & 2u) == 0u) && eff_tpcs >= 2u && m_rows >= eff_tpcs * 8u;
    const uint32_t tpcs = use_blk8_cyclic ? eff_tpcs : std::min(std::max(1u, m_rows), eff_tpcs);
    const uint32_t box0 = use_blk8_cyclic ? 1u : std::max(1u, (m_rows + tpcs - 1u) / tpcs);
    const uint32_t eff_m_exp = use_blk8_cyclic ? tpcs : m_exp_arg;
    const uint32_t eff_flags = use_blk8_cyclic ? (mode6_flags | 16u) : mode6_flags;

    auto mk_t2d_s = [](uint64_t va, ::ge::TpcTensorDataType dt,
                       uint32_t d0, uint32_t d1, uint32_t s1) noexcept -> ::ge::BlockTpcTensor {
        const uint32_t ad0 = std::max(1u, d0);
        const uint32_t ad1 = std::max(1u, d1);
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, ad0, ad1);
        t.dim_1_stride = (s1 != 0u) ? s1 : ad0;
        t.dim_2_size   = 1u;
        t.dim_2_stride = t.dim_1_stride * ad1;
        t.dim_3_size   = 1u;
        t.dim_3_stride = t.dim_2_stride;
        t.dim_4_size   = 1u;
        t.dim_4_stride = t.dim_3_stride;
        const uint32_t last_dim = (ad1 > 1u) ? 1u : 0u;
        t.tensor_config = (t.tensor_config & ~(0x7u << 16)) | (last_dim << 16);
        return t;
    };

    const bool in_place_rs = (act_rs_va == x_rs_va);
    const uint32_t rs_stride_elems =
        in_place_rs ? std::max(1u, m_rows)
                    : static_cast<uint32_t>((act_rs_va - x_rs_va) / sizeof(float));

    p.kernel_text_hbm_va      = moe_ops_va;
    p.code_hash               = moe_ops_hash;
    p.small_vlm               = moe_ops_small_vlm;
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    p.grid_size[0] = use_blk8_cyclic ? tpcs : m_rows;
    p.box_size[0]  = box0;

    if (p.tensors.size() != 6u) p.tensors.resize(6u);
    p.tensors[0] = ::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_rows);
    p.tensors[1] = mk_t2d_s(col_scale_base_va, ::ge::kTpcDtFp32, 2u * inter, n_experts, col_scale_stride_elems);
    p.tensors[2] = ::ge::make_tpc_tensor_2d(
        slot_exp_va, ::ge::kTpcDtInt32, ((eff_flags & 3u) != 0u) ? 1u : m_rows, 1u);
    p.tensors[3] = ::ge::make_tpc_tensor_2d(act_f8_va, ::ge::kTpcDtUint8, inter, m_rows);
    p.tensors[4] = mk_t2d_s(x_rs_va, ::ge::kTpcDtFp32, m_rows, in_place_rs ? 1u : 2u, rs_stride_elems);
    p.tensors[5] = ::ge::make_tpc_tensor_2d(route_w_va, ::ge::kTpcDtFp32, m_rows, 1u);

    uint32_t limit_bits = 0u;
    const float limit = 10.0f;
    std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
    if (p.srfs.size() != 6u) p.srfs.resize(6u);
    p.srfs[0] = 6u;
    p.srfs[1] = inter;
    p.srfs[2] = m_rows;
    p.srfs[3] = eff_m_exp;
    p.srfs[4] = eff_flags;
    p.srfs[5] = limit_bits;
}

inline ::ge::TpcLaunchParams make_tight_m_batched_rescale_params(uint64_t moe_ops_va,
                                                                 uint64_t moe_ops_hash,
                                                                 bool moe_ops_small_vlm,
                                                                 uint64_t io_va,
                                                                 uint64_t col_scale_base_va,
                                                                 uint32_t col_scale_stride_elems,
                                                                 uint32_t n_local,
                                                                 uint64_t slot_exp_va,
                                                                 uint64_t row_scale_va,
                                                                 uint64_t dummy_va,
                                                                 uint32_t n_dim,
                                                                 uint32_t m_rows,
                                                                 uint32_t alloc_tpcs = banz::kG2DefaultTpcCores) {
    ::ge::TpcLaunchParams p{};
    fill_tight_m_batched_rescale_params_into(p, moe_ops_va, moe_ops_hash, moe_ops_small_vlm,
                                             io_va, col_scale_base_va, col_scale_stride_elems, n_local,
                                             slot_exp_va, row_scale_va, dummy_va, n_dim, m_rows, alloc_tpcs);
    return p;
}

struct CompactMoeLayerPlan {
    int32_t  layer_idx   = -1;
    uint32_t rows        = 0u;
    uint32_t hidden      = 0u;
    uint32_t inter       = 0u;
    uint32_t top_k       = 0u;
    uint32_t n_local     = 0u;
    uint32_t m_exp       = 0u;
    uint32_t cap         = 0u; // n_local * m_exp
    uint32_t max_ovf     = 0u; // extra rows available in moe_rout past cap

    uint64_t ffn_in_q8_va = 0ULL;
    uint64_t topk_ids_va  = 0ULL;
    uint64_t topk_w_va    = 0ULL;
    uint64_t route_w_va   = 0ULL;
    uint64_t slot_row_va  = 0ULL;
    uint64_t moe_gu_va    = 0ULL;
    uint64_t moe_act_va   = 0ULL;
    uint64_t moe_rout_va  = 0ULL;

    // Scratch slices carved out of the unused tail of dense moe_gu (disjoint from compact moe_rout).
    uint64_t x_bkt_va    = 0ULL;
    uint64_t ovf_x_va    = 0ULL;
    uint64_t ovf_gu_va   = 0ULL;
    uint64_t ovf_act_va  = 0ULL;
    uint64_t bkt_tok_va  = 0ULL;
    uint64_t ovf_tok_va  = 0ULL;
    uint64_t ovf_w_va    = 0ULL;
    uint64_t dummy_sc_va = 0ULL;

    // FP8_143 activation scratch VAs (shared across layers from CompactMoeCache::fp8_act_alloc when use_fp8).
    uint64_t x_f8_va          = 0ULL;
    uint64_t act_f8_va        = 0ULL;
    uint64_t x_row_scale_va   = 0ULL;
    uint64_t act_row_scale_va = 0ULL;
    uint64_t ovf_x_f8_va      = 0ULL;
    uint64_t ovf_act_f8_va    = 0ULL;
    uint64_t ovf_row_scale_va = 0ULL;

    // Cached static ping-pong chain for the layer's main L * m_exp buckets (lazy when Tight-M is active).
    mutable ::ge::PreparedChain chain{};

    // Saved per-tile expand launches and SRAM bank VAs for rare m_l > m_exp overflow chunks.
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands;   // [2 * n_local]
    std::vector<uint64_t>                           up_bank_vas;  // [2 * n_local]
    std::vector<std::vector<::ge::TpcLaunchParams>> down_expands; // [n_local]
    std::vector<uint64_t>                           down_bank_vas;// [n_local]

    // Pre-remapped quad-SRAM expand templates for Tight-M hot path (zero per-layer VA remap/copy).
    bool                                            has_up_slot0      = false;
    bool                                            has_up_slot1      = false;
    bool                                            has_dn_base_slots = false;
    bool                                            has_dn_quad_slots = false;
    bool                                            has_up_fast_slot0 = false;
    bool                                            has_up_fast_slot1 = false;
    bool                                            has_dn_fast_base  = false;
    bool                                            has_dn_fast_quad  = false;
    uint64_t                                        up_quad_tile_bytes = 0ULL;
    uint64_t                                        dn_quad_tile_bytes = 0ULL;
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands_slot0;             // [2 * n_local] -> b0/b1
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands_slot1;             // [2 * n_local] -> b0+tile/b1+tile
    std::array<std::vector<std::vector<::ge::TpcLaunchParams>>, 4> down_expands_slot; // [4][n_local] -> slots[0..3]
    // Flat single-op unpack template tables (contiguous, zero inner-vector pointer chasing on FP8 hot path).
    std::vector<::ge::TpcLaunchParams>              up_fast_slot0;                // [2 * n_local]
    std::vector<::ge::TpcLaunchParams>              up_fast_slot1;                // [2 * n_local]
    bool                                            has_up_dual_slot0 = false;
    bool                                            has_up_dual_slot1 = false;
    std::vector<::ge::TpcLaunchParams>              up_dual_fast_slot0;           // [n_local] -> (b0, b1)
    std::vector<::ge::TpcLaunchParams>              up_dual_fast_slot1;           // [n_local] -> (b0+tile, b1+tile)
    std::array<std::vector<::ge::TpcLaunchParams>, 4> down_fast_slot;             // [4][n_local]
    // 2-Expert Mode-3 Pair Unpack source metadata + pre-filled 9-tensor templates (zero heap alloc per pair).
    struct PairUnpackSrc {
        uint64_t packed_va      = 0ULL;
        uint64_t scale_va       = 0ULL;
        uint64_t code_va        = 0ULL;
        uint64_t dummy_scale_va = 0ULL;
        bool     valid          = false;
    };
    bool                                            has_up_pair_tmpl = false;
    bool                                            has_dn_pair_tmpl = false;
    ::ge::TpcLaunchParams                           up_pair_tmpl{};
    ::ge::TpcLaunchParams                           dn_pair_tmpl{};
    std::vector<PairUnpackSrc>                      up_pair_src;                  // [n_local] contiguous (w1,w3)
    std::vector<PairUnpackSrc>                      dn_pair_src;                  // [n_local] w2 SWZ
    // Single-loop 3-OP SRAM pipelined MoE ping-pong activation buffers (strictly above 45 MiB weight banks).
    bool                                            rmw_sram_ready = false;
    uint32_t                                        rmw_max_m      = 0u;
    std::array<uint64_t, 2>                         rmw_gu_sram_va{};             // [2] BF16 [2*inter, rmw_max_m]
    std::array<uint64_t, 2>                         rmw_act_f8_sram_va{};         // [2] FP8_143 [inter, rmw_max_m]
};

struct CompactMmeFootprint {
    uint64_t bytes_a = 0ULL;
    uint64_t bytes_b = 0ULL;
    uint64_t bytes_c = 0ULL;
    bool     valid   = false;
};

struct CompactMoePlanIndex {
    bool                                              attempted       = false;
    bool                                              usable          = false;
    bool                                              has_ovf32       = false;
    bool                                              has_ovf64       = false;
    bool                                              has_ovf128      = false;
    bool                                              use_fp8         = false;
    bool                                              dual_up         = false;
    bool                                              dual_down       = false;
    bool                                              quad_up         = false;
    bool                                              quad_down       = false;
    bool                                              tight_m_ready   = false;
    bool                                              lazy_fixed_chain = false;
    bool                                              uses_tail_scratch = false;
    bool                                              rmw_sram_ready  = false;
    bool                                              logged          = false;
    uint8_t                                           tight_m_mask        = 0u;
    uint8_t                                           tight_dual_up       = 0u;
    uint8_t                                           tight_dual_down     = 0u;
    uint8_t                                           tight_hbm_mask      = 0u;
    uint8_t                                           tight_dual_up_hbm   = 0u;
    uint8_t                                           tight_dual_down_hbm = 0u;
    uint32_t                                          rows                = 0u;
    uint32_t                                          m_exp           = 0u;
    uint32_t                                          n_local         = 0u;
    CompactMoeOwner                                   owner{};  // whose picks the plan takes (set by plan_for)
    uint32_t                                          rmw_max_m       = 0u;
    int32_t                                           first_layer_idx = -1;
    int32_t                                           last_layer_idx  = -1;
    uint64_t                                          epoch           = 0ULL;
    uint64_t                                          swiglu_va       = 0ULL;
    uint64_t                                          swiglu_hash     = 0ULL;
    bool                                              swiglu_small_vlm = false;
    ::ge::MmeDescriptorTemplate                       tmpl_up{};
    ::ge::MmeDescriptorTemplate                       tmpl_down{};
    ::ge::MmeDescriptorTemplate                       tmpl_up_e0{};
    ::ge::MmeDescriptorTemplate                       tmpl_up_e1{};
    ::ge::MmeDescriptorTemplate                       tmpl_down_e0{};
    ::ge::MmeDescriptorTemplate                       tmpl_down_e1{};
    ::ge::MmeDescriptorTemplate                       tmpl_up32{};
    ::ge::MmeDescriptorTemplate                       tmpl_down32{};
    ::ge::MmeDescriptorTemplate                       tmpl_up64{};
    ::ge::MmeDescriptorTemplate                       tmpl_down64{};
    ::ge::MmeDescriptorTemplate                       tmpl_up128{};
    ::ge::MmeDescriptorTemplate                       tmpl_down128{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_e1{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_e1{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_e1_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_e1_fp{};
    // Opt-in HBM-B FP8_143 MME templates for Hot-Expert HBM Cache (compiled only when BANZ_DSV41_HOT_EXPERT_FP8_MIB > 0).
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm_e1{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm_e1{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_e1_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_e1_fp{};
    std::unordered_map<int32_t, CompactMoeLayerPlan>  layers;
    std::array<const CompactMoeLayerPlan*, 128>       layer_lut{};
    std::array<uint8_t, 128>                          layer_mask{};

    const ::ge::MmeDescriptorTemplate* ovf_up_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_up32;
        if (m == 64u && has_ovf64) return &tmpl_up64;
        if (m == 128u && has_ovf128) return &tmpl_up128;
        return &tmpl_up;
    }
    const ::ge::MmeDescriptorTemplate* ovf_dn_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_down32;
        if (m == 64u && has_ovf64) return &tmpl_down64;
        if (m == 128u && has_ovf128) return &tmpl_down128;
        return &tmpl_down;
    }
};

// Ready-to-launch TPC unpack + SRAM bank + FP8 column-scale descriptors for one replicated expert
// hosted on this rank (`dst_local_slot = n_local + replica_ordinal`), including pre-remapped
// Quad-SRAM slots so replicas hit the exact same zero-patch hot path as primary local experts.
struct EplbLayerReplicaSlot {
    uint32_t                            expert_id      = 0u;
    uint32_t                            dst_local_slot = 0u;
    std::vector<::ge::TpcLaunchParams>  w1_expands;
    std::vector<::ge::TpcLaunchParams>  w3_expands;
    std::vector<::ge::TpcLaunchParams>  w2_expands;
    bool                                has_up_slot1   = false;
    bool                                has_dn_base    = false;
    bool                                has_dn_quad    = false;
    std::vector<::ge::TpcLaunchParams>  w1_expands_slot1;
    std::vector<::ge::TpcLaunchParams>  w3_expands_slot1;
    bool                                has_w13_dual       = false;
    bool                                has_w13_dual_slot1 = false;
    ::ge::TpcLaunchParams               w13_dual_slot0{};
    ::ge::TpcLaunchParams               w13_dual_slot1{};
    std::array<std::vector<::ge::TpcLaunchParams>, 4> w2_expands_slot;
    uint64_t                            up_w1_bank_va  = 0ULL;
    uint64_t                            up_w3_bank_va  = 0ULL;
    uint64_t                            dn_w2_bank_va  = 0ULL;
    uint64_t                            up_c_scale_va  = 0ULL;
    uint64_t                            w2_c_scale_va  = 0ULL;
    CompactMoeLayerPlan::PairUnpackSrc  up_pair_src{};
    CompactMoeLayerPlan::PairUnpackSrc  dn_pair_src{};
};

// Contiguous merged FP8 per-channel scale table (`[n_local + n_rep]`) for a replicated layer on one rank.
// Enables primary local experts and EPLB replicas to coalesce into ONE 24-TPC batched Mode-6 / Mode-2
// rescale launch (`rs_ops = 2.0`, zero `kChainOpExplicitTpcStart`, zero kernel switch).
struct EplbLayerMergedScales {
    uint64_t up_scale_va     = 0ULL;
    uint64_t w2_scale_va     = 0ULL;
    uint32_t up_stride_elems = 0u;
    uint32_t dn_stride_elems = 0u;
    uint32_t total_slots     = 0u;
    bool     valid           = false;
};

// Primary expert MXFP4 packed/scale HBM VAs extracted on each rank during CompactMoeCache::plan_for.
struct EplbPrimaryExpertVas {
    uint64_t w1_weight_va = 0ULL;
    uint64_t w1_scale_va  = 0ULL;
    uint64_t w3_weight_va = 0ULL;
    uint64_t w3_scale_va  = 0ULL;
    uint64_t w2_weight_va = 0ULL;
    uint64_t w2_scale_va  = 0ULL;
    bool     w1_swz       = false;
    bool     w3_swz       = false;
    bool     w2_swz       = false;
    bool     valid        = false;
};

// Per-rank live EPLB replica bank coordinated across all TP ranks in the process.
// Controlled strictly by BANZ_DSV41_EPLB=1 (fail-closed default OFF -> zero allocation/overhead).
class EplbReplicaBank {
public:
    static constexpr uint64_t kRebalanceIntervalSteps = 0ULL; // Default one-shot (BANZ_DSV41_EPLB_REBALANCE_INTERVAL=0)

    struct MeshKey {
        uint32_t world       = 0u;
        uint32_t num_layers  = 0u;
        uint32_t num_experts = 0u;
        uint32_t hidden      = 0u;
        uint32_t inter       = 0u;
        bool     use_fp8     = false;

        bool operator==(const MeshKey& o) const noexcept {
            return world == o.world && num_layers == o.num_layers && num_experts == o.num_experts &&
                   hidden == o.hidden && inter == o.inter && use_fp8 == o.use_fp8;
        }
    };

    struct MeshKeyHash {
        size_t operator()(const MeshKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) noexcept { h = (h ^ v) * 1099511628211ULL; };
            mix(k.world);
            mix(k.num_layers);
            mix(k.num_experts);
            mix(k.hidden);
            mix(k.inter);
            mix(k.use_fp8 ? 1ULL : 0ULL);
            return static_cast<size_t>(h);
        }
    };

    struct RankFp8KernelInfo {
        uint64_t                 unpack_va        = 0ULL;
        uint64_t                 unpack_hash      = 0ULL;
        bool                     unpack_small_vlm = false;
        const MoeChanScaleTable* fp8_scales       = nullptr;
    };

    struct SharedMesh {
        std::mutex                                          mu;
        std::condition_variable                             cv;
        EplbGeometry                                        geom{};
        EplbController                                      controller{};
        std::array<::ge::DirectScalCard*, kEplbMaxWorld>    rank_devs{};
        std::array<EplbRankSlab<::ge::HbmAlloc>*, kEplbMaxWorld> rank_slabs{};
        std::array<EplbReplicaBank*, kEplbMaxWorld>         rank_banks{};
        std::array<RankFp8KernelInfo, kEplbMaxWorld>        rank_fp8{};
        // Indexed [layer_idx * num_experts + expert_id], populated by each expert's primary rank.
        std::vector<EplbPrimaryExpertVas>                   primary_vas;
        std::atomic<uint32_t>                               registered_mask{0u};
        std::atomic<uint64_t>                               target_rebalance_epoch{0ULL};
        uint64_t                                            completed_rebalance_epoch = 0ULL;
        uint64_t                                            steps_since_rebalance     = 0ULL;
        uint64_t                                            rebalance_interval        = 0ULL;
        uint64_t                                            rebalance_warmup_steps    = 1ULL;
        uint32_t                                            barrier_arrived           = 0u;
        uint64_t                                            barrier_epoch             = 0ULL;
        bool                                                aborted                   = false;
        std::shared_ptr<const EplbReplicaPlan>              active_plan;
        std::vector<uint8_t>                                copy_host_buf;

        explicit SharedMesh(const EplbConfig& cfg)
            : geom(cfg.geom),
              controller(cfg),
              rebalance_interval(eplb_rebalance_interval_steps()),
              rebalance_warmup_steps(eplb_rebalance_warmup_steps()) {
            primary_vas.resize(size_t(cfg.geom.num_layers) * size_t(cfg.geom.num_experts));
            auto id_plan = std::make_shared<EplbReplicaPlan>();
            id_plan->init_identity(cfg.geom, cfg.budget_bytes_per_rank, 0ULL);
            active_plan = std::move(id_plan);
        }
    };

    static std::shared_ptr<SharedMesh> get_or_create_mesh(const EplbConfig& cfg) {
        static std::mutex reg_mu;
        static std::unordered_map<MeshKey, std::weak_ptr<SharedMesh>, MeshKeyHash> reg;
        const MeshKey key{cfg.geom.world, cfg.geom.num_layers, cfg.geom.num_experts,
                          cfg.geom.hidden, cfg.geom.inter, cfg.geom.include_fp8_chan_scales};
        std::lock_guard<std::mutex> lk(reg_mu);
        auto it = reg.find(key);
        if (it != reg.end()) {
            if (auto sp = it->second.lock()) return sp;
        }
        auto sp = std::make_shared<SharedMesh>(cfg);
        reg[key] = sp;
        return sp;
    }

    static void set_tpc_tensor_va(::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
        bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
    }

    bool is_registered() const noexcept { return registered_; }

    const EplbLayerMergedScales* merged_scales_for(int32_t lid, uint64_t plan_gen) const noexcept {
        if (lid < 0 || static_cast<size_t>(lid) >= merged_scales_.size() || merged_scale_gen_ != plan_gen) {
            return nullptr;
        }
        const EplbLayerMergedScales& ms = merged_scales_[static_cast<size_t>(lid)];
        return ms.valid ? &ms : nullptr;
    }

    void free_merged_scales(::ge::DirectScalCard& dev) noexcept {
        if (merged_scale_slab_.valid() && dev.is_open()) {
            dev.free_hbm(merged_scale_slab_);
        }
        merged_scale_slab_ = ::ge::HbmAlloc{};
        merged_scale_gen_  = 0ULL;
        for (auto& ms : merged_scales_) ms = EplbLayerMergedScales{};
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (mesh_) {
            std::lock_guard<std::mutex> lk(mesh_->mu);
            if (registered_ && rank_ < kEplbMaxWorld) {
                if (mesh_->rank_devs[rank_] == &dev) {
                    mesh_->rank_devs[rank_]  = nullptr;
                    mesh_->rank_slabs[rank_] = nullptr;
                    mesh_->rank_banks[rank_] = nullptr;
                    mesh_->rank_fp8[rank_]   = RankFp8KernelInfo{};
                }
                const uint32_t mask = mesh_->registered_mask.load(std::memory_order_relaxed) &
                                      ~(1u << rank_);
                mesh_->registered_mask.store(mask, std::memory_order_release);
                mesh_->aborted = true;
                if (mask == 0u) {
                    mesh_->controller.reset_histogram();
                    mesh_->target_rebalance_epoch.store(0ULL, std::memory_order_release);
                    mesh_->completed_rebalance_epoch = 0ULL;
                    mesh_->steps_since_rebalance     = 0ULL;
                    mesh_->barrier_arrived           = 0u;
                    mesh_->barrier_epoch             = 0ULL;
                    mesh_->aborted                   = false;
                    auto id_plan = std::make_shared<EplbReplicaPlan>();
                    id_plan->init_identity(mesh_->geom, mesh_->controller.config().budget_bytes_per_rank, 0ULL);
                    mesh_->active_plan = std::move(id_plan);
                }
                mesh_->cv.notify_all();
            }
        }
        free_merged_scales(dev);
        slab_.clear(dev);
        mesh_.reset();
        registered_            = false;
        rank_                  = 0u;
        world_                 = 0u;
        local_rebalance_epoch_ = 0ULL;
        clear_slot_cache();
    }

    void clear_slot_cache() noexcept {
        slot_cache_gen_   = 0ULL;
        slot_cache_pi_    = nullptr;
        slot_cache_epoch_ = 0ULL;
        layer_slots_.clear();
        layer_slots_lut_.fill(nullptr);
    }

    void register_rank(::ge::DirectScalCard& dev,
                       const EplbGeometry& geom,
                       uint32_t rank,
                       const std::unordered_map<int32_t, std::vector<EplbPrimaryExpertVas>>& local_vas,
                       const MoeChanScaleTable& fp8_scales) {
        if (!eplb_enabled() || !geom.valid() || geom.world <= 1u || rank >= geom.world) return;
        const EplbConfig cfg = EplbConfig::from_env(geom);
        if (!cfg.enabled || cfg.budget_bytes_per_rank < geom.expert_replica_bytes()) return;

        if (!mesh_ || mesh_->geom.world != geom.world || mesh_->geom.num_layers != geom.num_layers ||
            mesh_->geom.num_experts != geom.num_experts || mesh_->geom.hidden != geom.hidden ||
            mesh_->geom.inter != geom.inter ||
            mesh_->geom.include_fp8_chan_scales != geom.include_fp8_chan_scales) {
            if (mesh_) clear(dev);
            mesh_ = get_or_create_mesh(cfg);
        }

        std::lock_guard<std::mutex> lk(mesh_->mu);
        rank_                       = rank;
        world_                      = geom.world;
        registered_                 = true;
        mesh_->aborted              = false;
        mesh_->rank_devs[rank]      = &dev;
        mesh_->rank_slabs[rank]     = &slab_;
        mesh_->rank_banks[rank]     = this;
        mesh_->rank_fp8[rank]       = RankFp8KernelInfo{fp8_scales.unpack_va, fp8_scales.unpack_hash,
                                                        fp8_scales.unpack_small_vlm, &fp8_scales};
        for (const auto& kv : local_vas) {
            if (kv.first < 0 || static_cast<uint32_t>(kv.first) >= geom.num_layers) continue;
            const uint32_t lid  = static_cast<uint32_t>(kv.first);
            const size_t   base = size_t(lid) * size_t(geom.num_experts);
            const auto&    vec  = kv.second;
            for (uint32_t l = 0u; l < vec.size() && l < geom.n_local; ++l) {
                if (!vec[l].valid) continue;
                const uint32_t eid = l * geom.world + rank;
                if (eid < geom.num_experts) {
                    mesh_->primary_vas[base + eid] = vec[l];
                }
            }
        }
        const uint32_t prev = mesh_->registered_mask.load(std::memory_order_relaxed);
        mesh_->registered_mask.store(prev | (1u << rank), std::memory_order_release);
    }

    void record_routing(uint32_t rank, int32_t lid, const int32_t* topk_ids,
                        uint32_t eff_rows, uint32_t top_k) noexcept {
        if (!registered_ || !mesh_ || rank != 0u || lid < 0) return;
        // One-shot mode (`rebalance_interval == 0`): once the initial replica plan has been scheduled,
        // skip per-layer histogram updates completely (~0 ns overhead during live serving).
        if (mesh_->rebalance_interval == 0ULL &&
            mesh_->target_rebalance_epoch.load(std::memory_order_relaxed) > 0ULL) {
            return;
        }
        mesh_->controller.record_routing(static_cast<uint32_t>(lid), topk_ids, eff_rows, top_k);
    }

    // Invoked on rank 0 at the last MoE layer BEFORE L_last.ffn_allreduce so all ranks
    // observe the identical `target_rebalance_epoch` at L_first of the next step.
    void maybe_schedule_rebalance(uint32_t rank, uint32_t world) noexcept {
        if (!registered_ || !mesh_ || rank != 0u || world <= 1u) return;
        const uint64_t cur_epoch = mesh_->target_rebalance_epoch.load(std::memory_order_relaxed);
        const uint64_t interval  = mesh_->rebalance_interval;
        if (cur_epoch > 0ULL && interval == 0ULL) return; // One-shot mode: never trigger periodic stalls.

        const uint32_t full_mask = (1u << world) - 1u;
        if (mesh_->registered_mask.load(std::memory_order_acquire) != full_mask) return;

        ++mesh_->steps_since_rebalance;
        const bool initial_ready = (cur_epoch == 0ULL && mesh_->steps_since_rebalance >= mesh_->rebalance_warmup_steps);
        const bool periodic_due  = (cur_epoch > 0ULL && interval > 0ULL && mesh_->steps_since_rebalance >= interval);
        if (!initial_ready && !periodic_due) return;

        const uint64_t min_hits = mesh_->controller.config().min_layer_hits;
        bool any_layer_ready = false;
        for (uint32_t l = 0u; l < mesh_->geom.num_layers; ++l) {
            if (mesh_->controller.layer_total_hits(l) >= min_hits) {
                any_layer_ready = true;
                break;
            }
        }
        if (!any_layer_ready) return;

        mesh_->steps_since_rebalance = 0ULL;
        mesh_->target_rebalance_epoch.store(cur_epoch + 1ULL, std::memory_order_release);
    }

    // Fast-path (~1 ns atomic check) at step start (`lid == pi.first_layer_idx`).
    // Only enters the 2-phase barrier when rank 0 scheduled a rebalance prior to the previous step's allreduce.
    bool maybe_rebalance_at_step_start(uint32_t /*rank*/,
                                       uint32_t world,
                                       const CompactMoePlanIndex& pi,
                                       EplbRouter& router,
                                       std::string* /*err*/) {
        if (!registered_ || !mesh_ || world <= 1u) return true;
        const uint64_t target = mesh_->target_rebalance_epoch.load(std::memory_order_acquire);
        if (target == local_rebalance_epoch_) {
            // Keep router synced if a plan was already installed before this cache joined.
            if (router.generation() == 0ULL && target > 0ULL) {
                std::lock_guard<std::mutex> lk(mesh_->mu);
                if (mesh_->active_plan) router.install_plan(mesh_->active_plan);
            }
            return true;
        }
        const uint32_t full_mask = (1u << world) - 1u;
        if (mesh_->registered_mask.load(std::memory_order_acquire) != full_mask) {
            return true;
        }

        std::shared_ptr<const EplbReplicaPlan> adopted;
        {
            std::unique_lock<std::mutex> lk(mesh_->mu);
            if (mesh_->aborted) {
                local_rebalance_epoch_ = target;
                return true;
            }
            ++mesh_->barrier_arrived;
            if (mesh_->barrier_arrived == world) {
                // All ranks are quiescent at L_first: compute plan, allocate slabs, stage MXFP4 copies,
                // and compute FP8 Mode-0 PoT channel scales safely without device/scratch contention.
                execute_rebalance_locked(*mesh_, pi.use_fp8);
                mesh_->barrier_arrived           = 0u;
                mesh_->completed_rebalance_epoch = target;
                ++mesh_->barrier_epoch;
                mesh_->cv.notify_all();
            } else {
                const uint64_t wait_gen = mesh_->barrier_epoch;
                const bool ok = mesh_->cv.wait_for(lk, std::chrono::seconds(30), [&]() {
                    return mesh_->barrier_epoch != wait_gen || mesh_->aborted;
                });
                if (!ok || mesh_->aborted) {
                    local_rebalance_epoch_ = target;
                    return true;
                }
            }
            adopted = mesh_->active_plan;
        }

        local_rebalance_epoch_ = target;
        clear_slot_cache();
        if (adopted) {
            router.install_plan(adopted);
        }
        return true;
    }

    // Lazily builds and returns ready-to-launch replica descriptors for `(pi, lid)` on `rank`.
    // Returns nullptr (fail-closed to baseline routing) if any replica slot cannot be bound cleanly.
    const std::vector<EplbLayerReplicaSlot>* layer_slots_for(const CompactMoePlanIndex& pi,
                                                             int32_t lid,
                                                             uint32_t rank,
                                                             const MoeChanScaleTable& fp8_scales,
                                                             const EplbReplicaPlan& plan) {
        if (!plan.active || lid < 0 || !plan.has_layer_replicas(static_cast<uint32_t>(lid))) {
            return nullptr;
        }
        if (slot_cache_gen_ != plan.generation || slot_cache_pi_ != &pi || slot_cache_epoch_ != pi.epoch) {
            clear_slot_cache();
            slot_cache_gen_   = plan.generation;
            slot_cache_pi_    = &pi;
            slot_cache_epoch_ = pi.epoch;
        }
        if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
            if (const auto* cached = layer_slots_lut_[static_cast<size_t>(lid)]) {
                return cached;
            }
        }
        const auto it = layer_slots_.find(lid);
        if (it != layer_slots_.end()) {
            if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
                layer_slots_lut_[static_cast<size_t>(lid)] = &it->second;
            }
            return &it->second;
        }

        const uint32_t ulid    = static_cast<uint32_t>(lid);
        const uint32_t n_rep   = plan.replicas_on_rank(ulid, rank);
        const auto lp_it       = pi.layers.find(lid);
        if (lp_it == pi.layers.end()) return nullptr;
        const CompactMoeLayerPlan& lp = lp_it->second;

        std::vector<EplbLayerReplicaSlot> slots(n_rep);
        if (n_rep == 0u) {
            auto [ins, _] = layer_slots_.emplace(lid, std::move(slots));
            if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
                layer_slots_lut_[static_cast<size_t>(lid)] = &ins->second;
            }
            return &ins->second;
        }
        if (lp.up_bank_vas.size() < 2u || lp.down_bank_vas.empty() ||
            lp.up_bank_vas[0] == 0ULL || lp.up_bank_vas[1] == 0ULL || lp.down_bank_vas[0] == 0ULL) {
            return nullptr;
        }

        std::vector<uint8_t> populated(n_rep, 0u);
        for (const EplbCopyOp& op : plan.copies) {
            if (op.layer_idx != ulid || op.dst_rank != rank) continue;
            if (op.dst_local_slot < lp.n_local) return nullptr;
            const uint32_t ord = op.dst_local_slot - lp.n_local;
            if (ord >= n_rep || !op.has_dst_vas()) return nullptr;

            bool w1_swz = false;
            bool w3_swz = false;
            bool w2_swz = false;
            if (mesh_) {
                const size_t idx = size_t(ulid) * size_t(mesh_->geom.num_experts) + size_t(op.expert_id);
                if (idx < mesh_->primary_vas.size() && mesh_->primary_vas[idx].valid) {
                    w1_swz = mesh_->primary_vas[idx].w1_swz;
                    w3_swz = mesh_->primary_vas[idx].w3_swz;
                    w2_swz = mesh_->primary_vas[idx].w2_swz;
                }
            }

            EplbLayerReplicaSlot rs{};
            rs.expert_id      = op.expert_id;
            rs.dst_local_slot = op.dst_local_slot;
            rs.up_w1_bank_va  = lp.up_bank_vas[0];
            rs.up_w3_bank_va  = lp.up_bank_vas[1];
            rs.dn_w2_bank_va  = lp.down_bank_vas[0];

            if (pi.use_fp8) {
                if (op.dst_fp8_meta_va == 0ULL || fp8_scales.unpack_va == 0ULL) return nullptr;
                const EplbFp8MetaOffsets mo = EplbFp8MetaOffsets::from_base(op.dst_fp8_meta_va, lp.hidden, lp.inter);
                rs.up_c_scale_va = mo.up_scale_va;
                rs.w2_c_scale_va = mo.w2_scale_va;
                rs.w1_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    op.dst_w1_weight_va, op.dst_w1_scale_va, rs.up_w1_bank_va,
                    mo.w1_code_va, mo.up_scale_va, lp.hidden, lp.inter, w1_swz));
                rs.w3_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    op.dst_w3_weight_va, op.dst_w3_scale_va, rs.up_w3_bank_va,
                    mo.w3_code_va, mo.up_scale_va + uint64_t(lp.inter) * sizeof(float),
                    lp.hidden, lp.inter, w3_swz));
                rs.w2_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    op.dst_w2_weight_va, op.dst_w2_scale_va, rs.dn_w2_bank_va,
                    mo.w2_code_va, mo.w2_scale_va, lp.inter, lp.hidden, w2_swz));
                if (w1_swz && w3_swz) {
                    rs.w13_dual_slot0 = make_fp8_unpack_sram_dual_w13_params(
                        fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                        op.dst_w1_weight_va, op.dst_w1_scale_va, rs.up_w1_bank_va, mo.w1_code_va, mo.up_scale_va,
                        op.dst_w3_weight_va, op.dst_w3_scale_va, rs.up_w3_bank_va, mo.w3_code_va,
                        lp.hidden, lp.inter);
                    rs.has_w13_dual = true;
                    const uint64_t w_stride  = uint64_t(lp.hidden / 2u) * uint64_t(lp.inter);
                    const uint64_t sc_stride = uint64_t(lp.hidden / 32u) * uint64_t(lp.inter);
                    if (op.dst_w3_weight_va == op.dst_w1_weight_va + w_stride &&
                        op.dst_w3_scale_va == op.dst_w1_scale_va + sc_stride &&
                        mo.w3_code_va == mo.w1_code_va + uint64_t(lp.inter)) {
                        rs.up_pair_src = CompactMoeLayerPlan::PairUnpackSrc{
                            op.dst_w1_weight_va, op.dst_w1_scale_va, mo.w1_code_va, mo.up_scale_va, true};
                    }
                }
                if (w2_swz) {
                    rs.dn_pair_src = CompactMoeLayerPlan::PairUnpackSrc{
                        op.dst_w2_weight_va, op.dst_w2_scale_va, mo.w2_code_va, mo.w2_scale_va, true};
                }
            } else {
                if (lp.up_expands.size() < 2u || lp.down_expands.empty() ||
                    lp.up_expands[0].size() != 1u || lp.up_expands[1].size() != 1u ||
                    lp.down_expands[0].size() != 1u ||
                    lp.up_expands[0][0].tensors.size() < 3u || lp.up_expands[1][0].tensors.size() < 3u ||
                    lp.down_expands[0][0].tensors.size() < 3u) {
                    return nullptr;
                }
                ::ge::TpcLaunchParams p_w1 = lp.up_expands[0][0];
                set_tpc_tensor_va(p_w1.tensors[0], op.dst_w1_weight_va);
                set_tpc_tensor_va(p_w1.tensors[1], op.dst_w1_scale_va);
                set_tpc_tensor_va(p_w1.tensors[2], rs.up_w1_bank_va);
                rs.w1_expands.push_back(std::move(p_w1));

                ::ge::TpcLaunchParams p_w3 = lp.up_expands[1][0];
                set_tpc_tensor_va(p_w3.tensors[0], op.dst_w3_weight_va);
                set_tpc_tensor_va(p_w3.tensors[1], op.dst_w3_scale_va);
                set_tpc_tensor_va(p_w3.tensors[2], rs.up_w3_bank_va);
                rs.w3_expands.push_back(std::move(p_w3));

                ::ge::TpcLaunchParams p_w2 = lp.down_expands[0][0];
                set_tpc_tensor_va(p_w2.tensors[0], op.dst_w2_weight_va);
                set_tpc_tensor_va(p_w2.tensors[1], op.dst_w2_scale_va);
                set_tpc_tensor_va(p_w2.tensors[2], rs.dn_w2_bank_va);
                rs.w2_expands.push_back(std::move(p_w2));
            }

            // Pre-remap Quad-SRAM expand descriptors for replicas (zero per-layer VA patching).
            auto remap_vec = [](const std::vector<::ge::TpcLaunchParams>& src,
                                uint64_t orig_va, uint64_t dst_va) -> std::vector<::ge::TpcLaunchParams> {
                std::vector<::ge::TpcLaunchParams> out = src;
                if (dst_va != 0ULL && orig_va != 0ULL && dst_va != orig_va) {
                    for (auto& p : out) {
                        for (::ge::BlockTpcTensor& bt : p.tensors) {
                            if (tpc_tensor_va(bt) == orig_va) set_tpc_tensor_va(bt, dst_va);
                        }
                    }
                }
                return out;
            };
            if (lp.has_up_slot1 && lp.up_quad_tile_bytes != 0ULL) {
                rs.w1_expands_slot1 = remap_vec(rs.w1_expands, rs.up_w1_bank_va,
                                                lp.up_bank_vas[0] + lp.up_quad_tile_bytes);
                rs.w3_expands_slot1 = remap_vec(rs.w3_expands, rs.up_w3_bank_va,
                                                lp.up_bank_vas[1] + lp.up_quad_tile_bytes);
                rs.has_up_slot1     = true;
                if (rs.has_w13_dual && rs.w13_dual_slot0.tensors.size() == 9u) {
                    rs.w13_dual_slot1 = rs.w13_dual_slot0;
                    set_tpc_tensor_va(rs.w13_dual_slot1.tensors[2], lp.up_bank_vas[0] + lp.up_quad_tile_bytes);
                    set_tpc_tensor_va(rs.w13_dual_slot1.tensors[7], lp.up_bank_vas[1] + lp.up_quad_tile_bytes);
                    rs.has_w13_dual_slot1 = true;
                }
            }
            if (lp.has_dn_base_slots && lp.down_bank_vas.size() >= 2u &&
                lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL) {
                const uint64_t db0 = lp.down_bank_vas[0];
                const uint64_t db1 = lp.down_bank_vas[1];
                rs.w2_expands_slot[0] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db0);
                rs.w2_expands_slot[1] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db1);
                rs.has_dn_base        = true;
                if (lp.has_dn_quad_slots && lp.dn_quad_tile_bytes != 0ULL) {
                    rs.w2_expands_slot[2] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db0 + lp.dn_quad_tile_bytes);
                    rs.w2_expands_slot[3] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db1 + lp.dn_quad_tile_bytes);
                    rs.has_dn_quad        = true;
                }
            }

            slots[ord]     = std::move(rs);
            populated[ord] = 1u;
        }
        for (uint8_t ok : populated) {
            if (ok == 0u) return nullptr;
        }
        auto [ins, _] = layer_slots_.emplace(lid, std::move(slots));
        if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
            layer_slots_lut_[static_cast<size_t>(lid)] = &ins->second;
        }
        return &ins->second;
    }

private:
    static bool copy_hbm_to_hbm_via_scratch(::ge::DirectScalCard& dev,
                                            uint64_t dst_va,
                                            uint64_t src_va,
                                            uint64_t bytes) noexcept {
        if (bytes == 0ULL) return true;
        const uint64_t cap = static_cast<uint64_t>(dev.scratch_bytes());
        if (cap == 0ULL || dev.scratch_dev_va() == 0ULL) return false;
        for (uint64_t off = 0ULL; off < bytes; off += cap) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(cap, bytes - off));
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), src_va + off, chunk, nullptr, nullptr)) return false;
            if (!dev.memcpy_h2d(dst_va + off, dev.scratch_dev_va(), chunk, nullptr, nullptr)) return false;
        }
        return true;
    }

    static void build_merged_scales_locked(SharedMesh& m, const EplbReplicaPlan& plan) {
        const uint32_t n_local = m.geom.n_local;
        const uint32_t hidden  = m.geom.hidden;
        const uint32_t inter   = m.geom.inter;
        const uint64_t up_row_b = uint64_t(2u * inter) * sizeof(float);
        const uint64_t dn_row_b = uint64_t(hidden) * sizeof(float);

        for (uint32_t r = 0u; r < m.geom.world && r < kEplbMaxWorld; ++r) {
            EplbReplicaBank* bank = m.rank_banks[r];
            ::ge::DirectScalCard* dev = m.rank_devs[r];
            if (bank == nullptr || dev == nullptr || !dev->is_open()) continue;
            bank->free_merged_scales(*dev);

            const MoeChanScaleTable* tbl = m.rank_fp8[r].fp8_scales;
            if (tbl == nullptr || !tbl->ready || tbl->up_scale_stride < up_row_b || tbl->dn_scale_stride < dn_row_b) {
                continue;
            }

            uint64_t total_bytes = 0ULL;
            uint32_t rep_layers  = 0u;
            for (uint32_t l = 0u; l < m.geom.num_layers && l < bank->merged_scales_.size(); ++l) {
                const uint32_t n_rep = plan.replicas_on_rank(l, r);
                if (n_rep == 0u || !tbl->has_layer(static_cast<int32_t>(l))) continue;
                const uint32_t tot_s = n_local + n_rep;
                total_bytes += detail::align_up_256(uint64_t(tot_s) * tbl->up_scale_stride);
                total_bytes += detail::align_up_256(uint64_t(tot_s) * tbl->dn_scale_stride);
                ++rep_layers;
            }
            if (total_bytes == 0ULL || rep_layers == 0u) continue;

            // Fail-closed optional optimization: if HBM allocation fails, fall back cleanly to separate rescale runs.
            ::ge::HbmAlloc slab = dev->alloc_hbm(total_bytes, nullptr);
            if (!slab.valid()) continue;

            bool copy_ok = true;
            uint64_t cur = slab.dev_va;
            for (uint32_t l = 0u; l < m.geom.num_layers && l < bank->merged_scales_.size(); ++l) {
                const uint32_t n_rep = plan.replicas_on_rank(l, r);
                if (n_rep == 0u || !tbl->has_layer(static_cast<int32_t>(l))) continue;
                const int32_t lid    = static_cast<int32_t>(l);
                const uint32_t tot_s = n_local + n_rep;
                const uint64_t up_va = cur;
                cur += detail::align_up_256(uint64_t(tot_s) * tbl->up_scale_stride);
                const uint64_t dn_va = cur;
                cur += detail::align_up_256(uint64_t(tot_s) * tbl->dn_scale_stride);

                if (!copy_hbm_to_hbm_via_scratch(*dev, up_va, tbl->up_scale_va(lid, 0u),
                                                 uint64_t(n_local) * tbl->up_scale_stride) ||
                    !copy_hbm_to_hbm_via_scratch(*dev, dn_va, tbl->w2_scale_va(lid, 0u),
                                                 uint64_t(n_local) * tbl->dn_scale_stride)) {
                    copy_ok = false;
                    break;
                }
                for (const EplbCopyOp& op : plan.copies) {
                    if (op.layer_idx != l || op.dst_rank != r) continue;
                    if (op.dst_local_slot < n_local || op.dst_local_slot >= tot_s || op.dst_fp8_meta_va == 0ULL) {
                        copy_ok = false;
                        break;
                    }
                    const EplbFp8MetaOffsets mo = EplbFp8MetaOffsets::from_base(op.dst_fp8_meta_va, hidden, inter);
                    const uint64_t dst_up = up_va + uint64_t(op.dst_local_slot) * tbl->up_scale_stride;
                    const uint64_t dst_dn = dn_va + uint64_t(op.dst_local_slot) * tbl->dn_scale_stride;
                    if (!copy_hbm_to_hbm_via_scratch(*dev, dst_up, mo.up_scale_va, up_row_b) ||
                        !copy_hbm_to_hbm_via_scratch(*dev, dst_dn, mo.w2_scale_va, dn_row_b)) {
                        copy_ok = false;
                        break;
                    }
                }
                if (!copy_ok) break;

                EplbLayerMergedScales& ms = bank->merged_scales_[l];
                ms.up_scale_va     = up_va;
                ms.w2_scale_va     = dn_va;
                ms.up_stride_elems = static_cast<uint32_t>(tbl->up_scale_stride / sizeof(float));
                ms.dn_stride_elems = static_cast<uint32_t>(tbl->dn_scale_stride / sizeof(float));
                ms.total_slots     = tot_s;
                ms.valid           = true;
            }
            if (!copy_ok) {
                dev->free_hbm(slab);
                for (auto& ms : bank->merged_scales_) ms = EplbLayerMergedScales{};
                continue;
            }
            bank->merged_scale_slab_ = slab;
            bank->merged_scale_gen_  = plan.generation;
        }
    }

    static void execute_rebalance_locked(SharedMesh& m, bool use_fp8) {
        const auto t0 = std::chrono::steady_clock::now();
        auto plan = std::make_shared<EplbReplicaPlan>(m.controller.compute_replica_plan());
        m.controller.decay_histogram(1u);

        auto fail_closed = [&](const std::string& reason) {
            for (uint32_t r = 0u; r < m.geom.world && r < kEplbMaxWorld; ++r) {
                if (m.rank_banks[r] != nullptr && m.rank_devs[r] != nullptr) {
                    m.rank_banks[r]->free_merged_scales(*m.rank_devs[r]);
                }
                if (m.rank_slabs[r] != nullptr && m.rank_devs[r] != nullptr) {
                    m.rank_slabs[r]->clear(*m.rank_devs[r]);
                }
            }
            auto id_plan = std::make_shared<EplbReplicaPlan>();
            id_plan->init_identity(m.geom, m.controller.config().budget_bytes_per_rank, plan->generation);
            m.active_plan = std::move(id_plan);
            std::fprintf(stderr, "[WARN] dsv41 eplb: rebalance fail-closed (%s); keeping identity routing\n",
                         reason.c_str());
        };

        if (!plan->active) {
            for (uint32_t r = 0u; r < m.geom.world && r < kEplbMaxWorld; ++r) {
                if (m.rank_banks[r] != nullptr && m.rank_devs[r] != nullptr) {
                    m.rank_banks[r]->free_merged_scales(*m.rank_devs[r]);
                }
                if (m.rank_slabs[r] != nullptr && m.rank_devs[r] != nullptr) {
                    m.rank_slabs[r]->clear(*m.rank_devs[r]);
                }
            }
            m.active_plan = std::move(plan);
            return;
        }

        // Bind source VAs from registered primary expert weight tables.
        for (EplbCopyOp& op : plan->copies) {
            const size_t idx = size_t(op.layer_idx) * size_t(m.geom.num_experts) + size_t(op.expert_id);
            if (idx >= m.primary_vas.size() || !m.primary_vas[idx].valid) {
                fail_closed("missing registered primary VAs for L" + std::to_string(op.layer_idx) +
                            " E" + std::to_string(op.expert_id));
                return;
            }
            const EplbPrimaryExpertVas& pv = m.primary_vas[idx];
            op.src_w1_weight_va = pv.w1_weight_va;
            op.src_w1_scale_va  = pv.w1_scale_va;
            op.src_w3_weight_va = pv.w3_weight_va;
            op.src_w3_scale_va  = pv.w3_scale_va;
            op.src_w2_weight_va = pv.w2_weight_va;
            op.src_w2_scale_va  = pv.w2_scale_va;
        }

        // Allocate per-rank replica slabs strictly within BANZ_DSV41_EPLB_BUDGET_MIB.
        for (uint32_t r = 0u; r < m.geom.world; ++r) {
            if (m.rank_devs[r] == nullptr || m.rank_slabs[r] == nullptr || !m.rank_devs[r]->is_open()) {
                fail_closed("rank " + std::to_string(r) + " device unavailable");
                return;
            }
            std::string aerr;
            if (!m.rank_slabs[r]->allocate_for_plan(*m.rank_devs[r], *plan, r, &aerr)) {
                fail_closed(aerr.empty() ? "replica HBM allocation failed" : aerr);
                return;
            }
        }

        // Execute staged D2H + H2D MXFP4 weight + scale replication copies across ranks.
        for (const EplbCopyOp& op : plan->copies) {
            std::string cerr;
            if (!eplb_execute_copy_op_staged(*m.rank_devs[op.src_rank], *m.rank_devs[op.dst_rank],
                                             op, m.copy_host_buf, &cerr)) {
                fail_closed(cerr.empty() ? "staged weight copy failed" : cerr);
                return;
            }
        }

        // In FP8_143 MME mode, compute PoT per-channel c_code + c_scale for each destination rank's replicas.
        if (use_fp8) {
            ::ge::ChainBuildOptions init_opts{};
            init_opts.in_chain_sob_reset = true;
            for (uint32_t r = 0u; r < m.geom.world; ++r) {
                std::vector<::ge::ChainOpSpec> cs_ops;
                const RankFp8KernelInfo& fk = m.rank_fp8[r];
                for (const EplbCopyOp& op : plan->copies) {
                    if (op.dst_rank != r) continue;
                    if (op.dst_fp8_meta_va == 0ULL || fk.unpack_va == 0ULL) {
                        fail_closed("missing FP8 chan-scale kernel or dst_fp8_meta_va on rank " + std::to_string(r));
                        return;
                    }
                    const EplbFp8MetaOffsets mo =
                        EplbFp8MetaOffsets::from_base(op.dst_fp8_meta_va, m.geom.hidden, m.geom.inter);
                    auto add_cs = [&](uint64_t sc_va, uint64_t cc_va, uint64_t cs_va, uint32_t k_dim, uint32_t n_dim) {
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupTpc;
                        cop.wait_before  = cs_ops.empty() ? ::ge::ChainBarrierMode::kNone
                                                          : ::ge::ChainBarrierMode::kWaitTpc;
                        cop.tpc = make_fp8_chan_scale_params(fk.unpack_va, fk.unpack_hash, fk.unpack_small_vlm,
                                                             sc_va, cc_va, cs_va, k_dim, n_dim);
                        cs_ops.push_back(std::move(cop));
                    };
                    add_cs(op.dst_w1_scale_va, mo.w1_code_va, mo.up_scale_va, m.geom.hidden, m.geom.inter);
                    add_cs(op.dst_w3_scale_va, mo.w3_code_va, mo.up_scale_va + uint64_t(m.geom.inter) * sizeof(float),
                           m.geom.hidden, m.geom.inter);
                    add_cs(op.dst_w2_scale_va, mo.w2_code_va, mo.w2_scale_va, m.geom.inter, m.geom.hidden);
                }
                if (!cs_ops.empty()) {
                    std::string f8err;
                    if (!m.rank_devs[r]->launch_temp_chain_sync(cs_ops, init_opts, &f8err, 10000.0)) {
                        fail_closed("FP8 replica chan-scale init failed on rank " + std::to_string(r) + ": " + f8err);
                        return;
                    }
                }
            }
            // Build contiguous `[n_local + n_rep]` FP8 scale tables per replicated layer so EPLB
            // replicas coalesce into the single 24-TPC batched rescale launch (`rs_ops = 2.0`).
            build_merged_scales_locked(m, *plan);
        }

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (m.rebalance_interval == 0ULL) {
            std::fprintf(stderr, "[INFO] dsv41 %s (install_ms=%.1f, mode=one-shot)\n", plan->summary().c_str(), ms);
        } else {
            std::fprintf(stderr, "[INFO] dsv41 %s (install_ms=%.1f, interval=%llu)\n", plan->summary().c_str(), ms,
                         static_cast<unsigned long long>(m.rebalance_interval));
        }
        m.active_plan = std::move(plan);
    }

    EplbRankSlab<::ge::HbmAlloc>                                      slab_{};
    ::ge::HbmAlloc                                                    merged_scale_slab_{};
    uint64_t                                                          merged_scale_gen_ = 0ULL;
    std::array<EplbLayerMergedScales, 128>                            merged_scales_{};
    std::shared_ptr<SharedMesh>                                       mesh_;
    bool                                                              registered_            = false;
    uint32_t                                                          rank_                  = 0u;
    uint32_t                                                          world_                 = 0u;
    uint64_t                                                          local_rebalance_epoch_ = 0ULL;
    uint64_t                                                          slot_cache_gen_        = 0ULL;
    const CompactMoePlanIndex*                                        slot_cache_pi_         = nullptr;
    uint64_t                                                          slot_cache_epoch_      = 0ULL;
    std::unordered_map<int32_t, std::vector<EplbLayerReplicaSlot>>    layer_slots_;
    std::array<const std::vector<EplbLayerReplicaSlot>*, 128>         layer_slots_lut_{};
};

// Per-card Hot-Expert Native `FP8_143` HBM Cache (`BANZ_DSV41_HOT_EXPERT_FP8_MIB > 0`).
// Unpacks the top-K hottest local experts per layer ONCE into contiguous HBM (`3 * hidden * inter`
// bytes = 33.75 MiB/expert at 5120 x 2304) using `banz_dsv4_mxfp4_unpack_sram_f8_pc.o` with the exact
// same per-channel PoT scales (`fp8_scales`) as the SRAM path -> 100% bit-exact MME output with zero
// runtime TPC unpack ops and zero SRAM slot contention for cached experts!
struct HotFp8ExpertSlot {
    int32_t  local_e = -1;
    uint64_t w1_va   = 0ULL;
    uint64_t w3_va   = 0ULL;
    uint64_t w2_va   = 0ULL;
};

struct HotFp8LayerState {
    int32_t                         layer_idx   = -1;
    const int32_t*                  ext_slot_of = nullptr; // non-null when attached to external bank (live-coherent!)
    std::vector<int16_t>            slot_of_expert; // [n_local], -1 if uncached else slot index
    std::vector<HotFp8ExpertSlot>   slots;          // [k_per_layer]
    std::vector<uint64_t>           hit_counts;     // [n_local] cumulative routed token counts
};

// Direct read-only view of one layer inside an external pre-unpacked FP8_143 hot-expert bank
// (e.g., `VmoeCache::HotFp8Bank`), enabling 2-load O(1) live-coherent lookups across adaptive swaps
// with zero function-pointer overhead in CompactMoE's hot per-expert loop.
struct ExternalHotFp8LayerView {
    const int32_t* slot_of    = nullptr; // [n_local], slot index in [0..k_slots) or -1
    uint32_t       n_local    = 0u;
    uint32_t       k_slots    = 0u;
    uint64_t       w_va       = 0ULL;
    uint64_t       slot_bytes = 0ULL;
    uint64_t       mat_bytes  = 0ULL;

    bool valid() const noexcept {
        return slot_of != nullptr && n_local > 0u && k_slots > 0u && w_va != 0ULL &&
               mat_bytes > 0ULL && slot_bytes >= 3ULL * mat_bytes;
    }
};

// Non-owning zero-circular-include bridge connecting `CompactMoeCache::HotExpertFp8Cache` to an
// external shared FP8_143 hot-expert slab (zero duplicate HBM allocation).
struct ExternalHotFp8Provider {
    void* ctx = nullptr;

    // Optional: returns true if the external bank feature is enabled in configuration (even before lazy init).
    bool (*is_enabled)(const void* ctx) noexcept = nullptr;

    // Returns true if the external bank is currently resident and active in HBM.
    bool (*is_active)(const void* ctx) noexcept = nullptr;

    // Returns resident experts per layer (`k_slots`).
    uint32_t (*k_per_layer)(const void* ctx) noexcept = nullptr;

    // Optional lazy initializer for prefill-first boot ordering (allocates ONE shared slab before VMOE runs).
    bool (*ensure_ready)(void* ctx,
                         ::ge::DirectScalCard& dev,
                         RankDriver& d,
                         const LiveStepBuffers& bufs,
                         const std::string& elfs_dir,
                         uint32_t rank,
                         uint32_t world,
                         std::string* err) = nullptr;

    // O(1) lookup filling `slot_out` (`local_e`, `w1_va`, `w3_va`, `w2_va`).
    bool (*lookup)(const void* ctx, int32_t lid, uint32_t local_e, HotFp8ExpertSlot* slot_out) noexcept = nullptr;

    // Optional direct per-layer view for zero-overhead live-coherent inner-loop lookups.
    bool (*layer_view)(const void* ctx, int32_t lid, ExternalHotFp8LayerView* view_out) noexcept = nullptr;

    // Feeds CompactMoE per-layer routed counts into the shared bank's adaptive histogram.
    void (*record_layer_counts)(void* ctx, int32_t lid, const uint32_t* counts, uint32_t n_local) noexcept = nullptr;

    // Notifies the shared bank that a CompactMoE step has completed.
    void (*on_step_complete)(void* ctx) noexcept = nullptr;

    // Optional step-boundary adaptive slot swap on the shared bank (drains GPU chain before writing HBM).
    bool (*maybe_adapt)(void* ctx, ::ge::DirectScalCard& dev, uint32_t rank, std::string* err) = nullptr;

    bool valid() const noexcept {
        return ctx != nullptr && is_active != nullptr && k_per_layer != nullptr && lookup != nullptr;
    }
};

// Pure-CPU top-K hot expert selector with hysteresis (1.25x threshold prevents slot thrashing).
// Returns the exact `(slot_idx, new_local_e)` replacements needed to update `cur_slots` from `counts`.
inline void select_hot_fp8_replacements(uint32_t n_local,
                                        uint32_t k_slots,
                                        const uint64_t* counts,
                                        const std::vector<HotFp8ExpertSlot>& cur_slots,
                                        bool force_fill_empty,
                                        std::vector<std::pair<uint32_t, uint32_t>>& out_updates) {
    out_updates.clear();
    if (n_local == 0u || k_slots == 0u || cur_slots.size() < k_slots) return;

    const uint32_t k = std::min(k_slots, n_local);
    std::vector<uint32_t> ranked(n_local);
    for (uint32_t e = 0u; e < n_local; ++e) ranked[e] = e;
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                      [&](uint32_t a, uint32_t b) noexcept {
                          const uint64_t ca = counts != nullptr ? counts[a] : 0ULL;
                          const uint64_t cb = counts != nullptr ? counts[b] : 0ULL;
                          if (ca != cb) return ca > cb;
                          return a < b;
                      });

    // Track which experts are already resident and which slots are empty/replaceable.
    std::vector<uint8_t> already_cached(n_local, 0u);
    std::vector<uint8_t> want_cached(n_local, 0u);
    for (uint32_t i = 0u; i < k; ++i) want_cached[ranked[i]] = 1u;
    for (uint32_t s = 0u; s < k; ++s) {
        const int32_t le = cur_slots[s].local_e;
        if (le >= 0 && static_cast<uint32_t>(le) < n_local) {
            already_cached[static_cast<uint32_t>(le)] = 1u;
        }
    }

    // Collect candidate incoming experts (in ranked hotness order) not currently resident.
    std::vector<uint32_t> incoming;
    incoming.reserve(k);
    for (uint32_t i = 0u; i < k; ++i) {
        const uint32_t e = ranked[i];
        if (!already_cached[e]) incoming.push_back(e);
    }
    if (incoming.empty()) return;

    // Collect empty slots first, then evictable slots (sorted coldest-first).
    std::vector<uint32_t> victims;
    victims.reserve(k);
    for (uint32_t s = 0u; s < k; ++s) {
        if (cur_slots[s].local_e < 0) victims.push_back(s);
    }
    std::vector<uint32_t> cold_slots;
    cold_slots.reserve(k);
    for (uint32_t s = 0u; s < k; ++s) {
        const int32_t le = cur_slots[s].local_e;
        if (le >= 0 && static_cast<uint32_t>(le) < n_local && !want_cached[static_cast<uint32_t>(le)]) {
            cold_slots.push_back(s);
        }
    }
    std::sort(cold_slots.begin(), cold_slots.end(), [&](uint32_t a, uint32_t b) noexcept {
        const uint64_t ca = counts != nullptr ? counts[cur_slots[a].local_e] : 0ULL;
        const uint64_t cb = counts != nullptr ? counts[cur_slots[b].local_e] : 0ULL;
        if (ca != cb) return ca < cb;
        return a < b;
    });
    for (uint32_t s : cold_slots) victims.push_back(s);

    const size_t n_pairs = std::min(incoming.size(), victims.size());
    for (size_t i = 0u; i < n_pairs; ++i) {
        const uint32_t slot_idx = victims[i];
        const uint32_t new_e    = incoming[i];
        const int32_t  old_e    = cur_slots[slot_idx].local_e;
        if (old_e < 0) {
            if (force_fill_empty || (counts != nullptr && counts[new_e] > 0ULL)) {
                out_updates.emplace_back(slot_idx, new_e);
            }
        } else if (counts != nullptr) {
            const uint64_t old_c = counts[static_cast<uint32_t>(old_e)];
            const uint64_t new_c = counts[new_e];
            // 1.25x hysteresis (new_c * 4 >= old_c * 5) prevents thrashing on nearly-tied experts.
            if (new_c > 0ULL && new_c * 4ULL >= old_c * 5ULL) {
                out_updates.emplace_back(slot_idx, new_e);
            }
        }
    }
}

class HotExpertFp8Cache {
public:
    static constexpr uint64_t kRefreshIntervalSteps = 4096ULL;

    void attach_external(const ExternalHotFp8Provider& prov) noexcept {
        external_provider_ = prov;
        if (!initialized_) {
            init_attempted_ = false;
        }
    }

    void detach_external() noexcept {
        external_provider_ = ExternalHotFp8Provider{};
        if (using_external_) {
            using_external_ = false;
            initialized_    = false;
            init_attempted_ = false;
            k_per_layer_    = 0u;
            layers_.clear();
            layer_idx_lut_.fill(-1);
        }
    }

    bool has_external_provider() const noexcept { return external_provider_.valid(); }
    bool is_external() const noexcept { return using_external_; }

    bool want_hot_fp8() const noexcept {
        if (hot_expert_fp8_explicitly_disabled()) return false;
        if (hot_expert_fp8_mib() > 0u) return true;
        if (external_provider_.valid()) {
            if (external_provider_.is_active(external_provider_.ctx)) return true;
            if (external_provider_.is_enabled != nullptr && external_provider_.is_enabled(external_provider_.ctx)) {
                return true;
            }
        }
        return false;
    }

    bool coverage_ok_for(uint32_t n_local, uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        return active() && compact_moe_hot_coverage_ok(k_per_layer(), n_local, min_pct);
    }

    // Returns resident hot-FP8 slot count for a specific layer (supports skew-weighted variable k_L).
    uint32_t layer_k_slots(int32_t lid) const noexcept {
        const HotFp8LayerState* st = layer_state(lid);
        if (st != nullptr) {
            return static_cast<uint32_t>(st->slots.size());
        }
        return active() ? k_per_layer() : 0u;
    }

    // Per-layer hot-expert eligibility (`BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1`):
    // avoids the global all-or-nothing k/n_local < min_pct gate by checking whether THIS layer has
    // active routed hits in the hot bank (either an external skew-weighted provider hit, or per-layer
    // resident coverage >= min_pct, or per-layer hot routed traffic >= min_pct).
    bool layer_hot_eligible(int32_t lid,
                            uint32_t n_local,
                            const uint32_t* tm_counts,
                            uint32_t total_routed_tokens,
                            uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        if (!active() || n_local == 0u || tm_counts == nullptr || total_routed_tokens == 0u) {
            return false;
        }
        const HotFp8LayerState* st = layer_state(lid);
        const uint32_t k_l = layer_k_slots(lid);
        if (st != nullptr && k_l == 0u && !using_external_) return false;
        uint32_t hot_tokens = 0u;
        uint32_t hot_experts_hit = 0u;
        HotFp8ExpertSlot sl{};
        for (uint32_t e = 0u; e < n_local; ++e) {
            const uint32_t c = tm_counts[e];
            if (c == 0u) continue;
            if (lookup_in_layer_slot(st, lid, e, sl) &&
                sl.w1_va != 0ULL && sl.w3_va != 0ULL && sl.w2_va != 0ULL) {
                hot_tokens += c;
                ++hot_experts_hit;
            }
        }
        if (hot_experts_hit == 0u) return false;
        if (using_external_) return true;
        if (min_pct == 0u) return true;
        if (compact_moe_hot_coverage_ok(k_l, n_local, min_pct)) return true;
        return static_cast<uint64_t>(hot_tokens) * 100ULL >=
               static_cast<uint64_t>(total_routed_tokens) * static_cast<uint64_t>(min_pct);
    }

    bool want_hot_fp8_for_tight_m(uint32_t n_local, uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        if (!want_hot_fp8()) return false;
        if (compact_moe_hot_per_layer_on()) return true;
        if (active()) {
            return compact_moe_hot_coverage_ok(k_per_layer(), n_local, min_pct);
        }
        if (external_provider_.valid() && external_provider_.is_active(external_provider_.ctx)) {
            return compact_moe_hot_coverage_ok(external_provider_.k_per_layer(external_provider_.ctx),
                                               n_local, min_pct);
        }
        return true;
    }

    bool active() const noexcept {
        if (using_external_) {
            return initialized_ && external_provider_.valid() &&
                   external_provider_.is_active(external_provider_.ctx) &&
                   external_provider_.k_per_layer(external_provider_.ctx) > 0u;
        }
        return initialized_ && k_per_layer_ > 0u && slab_.valid();
    }

    uint32_t k_per_layer() const noexcept {
        if (using_external_ && external_provider_.valid()) {
            return external_provider_.k_per_layer(external_provider_.ctx);
        }
        return k_per_layer_;
    }

    uint64_t slab_bytes() const noexcept { return using_external_ ? 0ULL : slab_bytes_; }

    uint64_t populated_slots() const noexcept {
        if (using_external_) {
            return active() ? (static_cast<uint64_t>(layers_.size()) * static_cast<uint64_t>(k_per_layer())) : 0ULL;
        }
        return populated_slots_;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (!using_external_ && slab_.valid() && dev.is_open()) {
            dev.free_hbm(slab_);
        }
        slab_            = ::ge::HbmAlloc{};
        slab_bytes_      = 0ULL;
        initialized_     = false;
        init_attempted_  = false;
        using_external_  = false;
        n_local_         = 0u;
        hidden_          = 0u;
        inter_           = 0u;
        k_per_layer_     = 0u;
        steps_recorded_  = 0ULL;
        last_refresh_    = 0ULL;
        populated_slots_ = 0ULL;
        layers_.clear();
        layer_idx_lut_.fill(-1);
    }

    bool ensure_initialized(::ge::DirectScalCard& dev,
                            const CompactMoePlanIndex& pi,
                            uint32_t hidden,
                            uint32_t inter,
                            uint32_t rank,
                            std::string* err) {
        return ensure_initialized(dev, nullptr, nullptr, std::string{}, pi, hidden, inter, rank, 0u, err);
    }

    bool ensure_initialized(::ge::DirectScalCard& dev,
                            RankDriver* driver_opt,
                            const LiveStepBuffers* bufs_opt,
                            const std::string& elfs_dir,
                            const CompactMoePlanIndex& pi,
                            uint32_t hidden,
                            uint32_t inter,
                            uint32_t rank,
                            uint32_t world,
                            std::string* err) {
        if (initialized_) return active();
        if (init_attempted_) return false;
        init_attempted_ = true;

        if (hot_expert_fp8_explicitly_disabled() || !pi.use_fp8 || pi.layers.empty() || pi.n_local == 0u ||
            hidden == 0u || inter == 0u) {
            return false;
        }

        const uint64_t mat_bytes = detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
        const uint64_t exp_bytes = mat_bytes * 3ULL; // w1 + w3 + w2 in native FP8_143

        // Zero-duplicate shared-bank attachment path: reuse external `VmoeCache::HotFp8Bank` HBM slab!
        if (external_provider_.valid()) {
            if (!external_provider_.is_active(external_provider_.ctx) &&
                external_provider_.ensure_ready != nullptr &&
                driver_opt != nullptr && bufs_opt != nullptr && world > 0u &&
                (external_provider_.is_enabled == nullptr || external_provider_.is_enabled(external_provider_.ctx))) {
                std::string ext_err;
                (void)external_provider_.ensure_ready(external_provider_.ctx, dev, *driver_opt, *bufs_opt,
                                                      elfs_dir, rank, world, &ext_err);
            }
            if (external_provider_.is_active(external_provider_.ctx)) {
                const uint32_t ext_k = external_provider_.k_per_layer(external_provider_.ctx);
                if (ext_k > 0u) {
                    std::vector<int32_t> lids;
                    lids.reserve(pi.layers.size());
                    for (const auto& kv : pi.layers) lids.push_back(kv.first);
                    std::sort(lids.begin(), lids.end());

                    std::vector<HotFp8LayerState> ext_layers(lids.size());
                    std::array<int32_t, 128>      ext_lut{};
                    ext_lut.fill(-1);
                    bool views_ok = true;
                    uint64_t ext_total_slots = 0ULL;
                    for (size_t li = 0u; li < lids.size(); ++li) {
                        const int32_t lid = lids[li];
                        HotFp8LayerState& st = ext_layers[li];
                        st.layer_idx = lid;
                        if (external_provider_.layer_view != nullptr) {
                            ExternalHotFp8LayerView view{};
                            const bool got_view = external_provider_.layer_view(external_provider_.ctx, lid, &view);
                            if (!got_view || view.n_local != pi.n_local || view.mat_bytes != mat_bytes) {
                                views_ok = false;
                                break;
                            }
                            if (view.k_slots == 0u) {
                                // Skew-weighted external bank may allocate 0 slots to uniform layers.
                                st.ext_slot_of = nullptr;
                                st.slots.clear();
                            } else {
                                if (!view.valid()) {
                                    views_ok = false;
                                    break;
                                }
                                st.ext_slot_of = view.slot_of;
                                st.slots.resize(view.k_slots);
                                for (uint32_t s = 0u; s < view.k_slots; ++s) {
                                    const uint64_t base = view.w_va + static_cast<uint64_t>(s) * view.slot_bytes;
                                    st.slots[s].local_e = -1;
                                    st.slots[s].w1_va   = base;
                                    st.slots[s].w3_va   = base + view.mat_bytes;
                                    st.slots[s].w2_va   = base + 2ULL * view.mat_bytes;
                                }
                                ext_total_slots += view.k_slots;
                            }
                        } else {
                            ext_total_slots += ext_k;
                        }
                        if (lid >= 0 && static_cast<size_t>(lid) < ext_lut.size()) {
                            ext_lut[static_cast<size_t>(lid)] = static_cast<int32_t>(li);
                        }
                    }
                    if (views_ok) {
                        n_local_         = pi.n_local;
                        hidden_          = hidden;
                        inter_           = inter;
                        k_per_layer_     = ext_k;
                        slab_bytes_      = 0ULL;
                        populated_slots_ = ext_total_slots;
                        layers_          = std::move(ext_layers);
                        layer_idx_lut_   = ext_lut;
                        using_external_  = true;
                        initialized_     = true;
                        if (rank == 0u) {
                            const uint32_t min_pct = compact_moe_hot_min_pct();
                            if (compact_moe_hot_per_layer_on()) {
                                std::fprintf(stderr,
                                             "[INFO] dsv41 hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(per-layer mode ON, total_slots=%llu, avg_k=%u/%u, min=%u%%, 0 MiB dup HBM)\n",
                                             static_cast<unsigned long long>(ext_total_slots), ext_k, n_local_, min_pct);
                            } else if (compact_moe_hot_coverage_ok(ext_k, n_local_, min_pct)) {
                                std::fprintf(stderr,
                                             "[INFO] dsv41 hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(k=%u/%u, min=%u%%, 0 MiB duplicate HBM)\n",
                                             ext_k, n_local_, min_pct);
                            } else {
                                std::fprintf(stderr,
                                             "[INFO] dsv41 hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(k=%u/%u < min=%u%%, Tight-M hot split bypassed, counts forwarded)\n",
                                             ext_k, n_local_, min_pct);
                            }
                        }
                        return true;
                    }
                }
            }
        }

        const uint32_t budget_mib = hot_expert_fp8_mib();
        if (budget_mib == 0u) {
            return false;
        }

        const uint32_t n_layers  = static_cast<uint32_t>(pi.layers.size());
        const bool     is_mtp    = (n_layers <= 8u);
        const bool     is_auto   = (budget_mib == kHotExpertFp8BudgetAuto);
        const uint64_t per_k_b   = exp_bytes * static_cast<uint64_t>(n_layers);
        if (per_k_b == 0ULL) return false;

        uint32_t eff_budget_mib = 0u;
        uint32_t k_max          = 0u;
        if (is_auto) {
            if (is_mtp) {
                eff_budget_mib = 1536u;
                const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
                k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, pi.n_local));
            } else {
                // Auto-size Backbone to `free_hbm - 4.0 GiB` (leaving strict headroom for VmoeHotFp8 /
                // MtpHotFp8 / b=2048 FP8 scratch / EPLB), capped at ~1/6 of local experts (min 16:
                // 16/96 on EP4, 64/384 on TP4-sharded at 1/4 width = identical HBM ceiling).
                k_max = std::min<uint32_t>(pi.n_local, std::max<uint32_t>(16u, pi.n_local / 6u));
                eff_budget_mib = static_cast<uint32_t>((static_cast<uint64_t>(k_max) * per_k_b) / (1024ULL * 1024ULL));
            }
        } else {
            eff_budget_mib = is_mtp ? std::min<uint32_t>(budget_mib, 1536u) : budget_mib;
            const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
            k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, pi.n_local));
        }
        if (k_max == 0u) return false;
        const uint32_t min_cov_pct = compact_moe_hot_per_layer_on() ? 0u : compact_moe_hot_min_pct();
        if (!compact_moe_hot_coverage_ok(k_max, pi.n_local, min_cov_pct)) {
            if (rank == 0u) {
                std::fprintf(stderr,
                             "[INFO] compact_moe: standalone hot_fp8 k_max=%u/%u below min=%u%%; skipped\n",
                             k_max, pi.n_local, min_cov_pct);
            }
            return false;
        }

        // Reserve an HBM safety floor before allocating the optional hot-expert FP8 cache so
        // large prefill buckets (b=2048 FP8 scratch), VmoeHotFp8/MtpHotFp8, and EPLB never OOM.
        // Auto backbone reserves 4.0 GiB; explicit numeric backbone reserves 3.5 GiB; MTP reserves 512 MiB.
        const uint64_t reserve_bytes =
            is_mtp ? (512ULL * 1024ULL * 1024ULL)
                   : (is_auto ? (4096ULL * 1024ULL * 1024ULL) : (3584ULL * 1024ULL * 1024ULL));
        ::ge::HbmAlloc reserve_guard = dev.alloc_hbm(reserve_bytes, nullptr);
        std::string aerr;
        uint32_t k = k_max;
        if (reserve_guard.valid()) {
            if (is_auto && !is_mtp && k_max > 2u) {
                // Binary search largest k in [1..k_max] fitting inside `free_hbm - 4.0 GiB`
                // (freeing each probe before the next so probing never fragments HBM).
                uint32_t lo = 1u, hi = k_max, best_k = 0u;
                while (lo <= hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    ::ge::HbmAlloc probe = dev.alloc_hbm(static_cast<uint64_t>(mid) * per_k_b, nullptr);
                    if (probe.valid()) {
                        dev.free_hbm(probe);
                        best_k = mid;
                        lo     = mid + 1u;
                    } else {
                        if (mid <= 1u) break;
                        hi = mid - 1u;
                    }
                }
                k = best_k;
            }
            while (k > 0u && compact_moe_hot_coverage_ok(k, pi.n_local, min_cov_pct)) {
                const uint64_t bytes = static_cast<uint64_t>(k) * per_k_b;
                slab_ = dev.alloc_hbm(bytes, &aerr);
                if (slab_.valid()) {
                    slab_bytes_ = bytes;
                    break;
                }
                --k;
            }
            if (!slab_.valid() && k > 0u) {
                aerr = "coverage below BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT=" + std::to_string(min_cov_pct) + "%";
                k = 0u;
            }
            dev.free_hbm(reserve_guard);
        } else {
            aerr = is_mtp ? "insufficient HBM headroom (<512 MiB free for MTP hot_fp8)"
                          : (is_auto ? "insufficient HBM headroom (<4.0 GiB free for auto backbone hot_fp8)"
                                     : "insufficient HBM headroom (<3.5 GiB free for b=2048 FP8/EPLB)");
            k = 0u;
        }
        if (!slab_.valid() || k == 0u) {
            if (rank == 0u) {
                if (is_auto) {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: BANZ_DSV41_HOT_EXPERT_FP8_MIB=auto (layers=%u) HBM alloc failed (%s); disabled\n",
                                 n_layers, aerr.c_str());
                } else {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: BANZ_DSV41_HOT_EXPERT_FP8_MIB=%u (eff=%u, layers=%u) HBM alloc failed (%s); disabled\n",
                                 budget_mib, eff_budget_mib, n_layers, aerr.c_str());
                }
            }
            if (err != nullptr) *err = aerr;
            return false;
        }

        n_local_     = pi.n_local;
        hidden_      = hidden;
        inter_       = inter;
        k_per_layer_ = k;
        layer_idx_lut_.fill(-1);

        std::vector<int32_t> lids;
        lids.reserve(pi.layers.size());
        for (const auto& kv : pi.layers) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        layers_.clear();
        layers_.resize(lids.size());
        uint64_t cur_va = slab_.dev_va;
        for (size_t li = 0u; li < lids.size(); ++li) {
            const int32_t lid = lids[li];
            HotFp8LayerState& st = layers_[li];
            st.layer_idx = lid;
            st.slot_of_expert.assign(n_local_, static_cast<int16_t>(-1));
            st.hit_counts.assign(n_local_, 0ULL);
            st.slots.resize(k_per_layer_);
            for (uint32_t s = 0u; s < k_per_layer_; ++s) {
                st.slots[s].local_e = -1;
                st.slots[s].w1_va   = cur_va; cur_va += mat_bytes;
                st.slots[s].w3_va   = cur_va; cur_va += mat_bytes;
                st.slots[s].w2_va   = cur_va; cur_va += mat_bytes;
            }
            if (lid >= 0 && static_cast<size_t>(lid) < layer_idx_lut_.size()) {
                layer_idx_lut_[static_cast<size_t>(lid)] = static_cast<int32_t>(li);
            }
        }
        initialized_ = true;

        // If warmup == 0, pre-populate local experts 0..k-1 statically at boot.
        if (hot_expert_fp8_warmup_steps() == 0u) {
            std::string perr;
            if (!refresh_all_layers(dev, pi, /*force_fill_empty=*/true, rank, &perr) && rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: hot_fp8 boot prefill failed (%s)\n", perr.c_str());
            }
        }

        if (rank == 0u) {
            if (is_auto) {
                std::fprintf(stderr,
                             "[INFO] dsv41 hot_expert_fp8_cache: enabled (budget=auto, alloc=%.1f MiB, "
                             "reserve=%.1f GiB, k=%u/%u experts/layer x %u layers = %u slots, warmup=%u steps)\n",
                             static_cast<double>(slab_bytes_) / (1024.0 * 1024.0),
                             static_cast<double>(reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                             k_per_layer_, n_local_, n_layers, k_per_layer_ * n_layers,
                             hot_expert_fp8_warmup_steps());
            } else {
                std::fprintf(stderr,
                             "[INFO] dsv41 hot_expert_fp8_cache: enabled (budget=%u MiB, alloc=%.1f MiB, "
                             "k=%u/%u experts/layer x %u layers = %u slots, warmup=%u steps)\n",
                             eff_budget_mib, static_cast<double>(slab_bytes_) / (1024.0 * 1024.0),
                             k_per_layer_, n_local_, n_layers, k_per_layer_ * n_layers,
                             hot_expert_fp8_warmup_steps());
            }
        }
        return true;
    }

    inline const HotFp8LayerState* layer_state(int32_t lid) const noexcept {
        if (!active() || lid < 0 || static_cast<size_t>(lid) >= layer_idx_lut_.size()) {
            return nullptr;
        }
        const int32_t li = layer_idx_lut_[static_cast<size_t>(lid)];
        return (li >= 0) ? &layers_[static_cast<size_t>(li)] : nullptr;
    }

    inline const HotFp8ExpertSlot* lookup_in_layer(const HotFp8LayerState* st, uint32_t local_e) const noexcept {
        if (st == nullptr || local_e >= n_local_) return nullptr;
        if (st->ext_slot_of != nullptr) {
            const int32_t slot_idx = st->ext_slot_of[local_e];
            return (slot_idx >= 0 && static_cast<uint32_t>(slot_idx) < st->slots.size())
                       ? &st->slots[static_cast<size_t>(slot_idx)]
                       : nullptr;
        }
        if (local_e >= st->slot_of_expert.size()) return nullptr;
        const int16_t slot_idx = st->slot_of_expert[local_e];
        return (slot_idx >= 0) ? &st->slots[static_cast<size_t>(slot_idx)] : nullptr;
    }

    inline const HotFp8ExpertSlot* lookup(int32_t lid, uint32_t local_e) const noexcept {
        return lookup_in_layer(layer_state(lid), local_e);
    }

    // By-value lookup supporting both zero-overhead direct `ext_slot_of` / standalone array indexing
    // and callback-only external providers without `layer_view`.
    inline bool lookup_in_layer_slot(const HotFp8LayerState* st, int32_t lid, uint32_t local_e,
                                     HotFp8ExpertSlot& out) const noexcept {
        if (local_e >= n_local_) return false;
        if (st != nullptr) {
            if (st->ext_slot_of != nullptr) {
                const int32_t slot_idx = st->ext_slot_of[local_e];
                if (slot_idx >= 0 && static_cast<uint32_t>(slot_idx) < st->slots.size()) {
                    out         = st->slots[static_cast<size_t>(slot_idx)];
                    out.local_e = static_cast<int32_t>(local_e);
                    return true;
                }
                return false;
            }
            if (!using_external_) {
                if (local_e >= st->slot_of_expert.size()) return false;
                const int16_t slot_idx = st->slot_of_expert[local_e];
                if (slot_idx >= 0) {
                    out = st->slots[static_cast<size_t>(slot_idx)];
                    return true;
                }
                return false;
            }
        }
        if (using_external_ && external_provider_.valid()) {
            return external_provider_.lookup(external_provider_.ctx, lid, local_e, &out);
        }
        return false;
    }

    inline bool lookup_slot(int32_t lid, uint32_t local_e, HotFp8ExpertSlot& out) const noexcept {
        return lookup_in_layer_slot(layer_state(lid), lid, local_e, out);
    }

    void record_layer_counts(int32_t lid, const uint32_t* counts, uint32_t n_local) noexcept {
        if (!initialized_ || counts == nullptr) return;
        if (using_external_) {
            if (active() && external_provider_.record_layer_counts != nullptr) {
                external_provider_.record_layer_counts(external_provider_.ctx, lid, counts, n_local);
            }
            return;
        }
        if (lid < 0 || static_cast<size_t>(lid) >= layer_idx_lut_.size()) {
            return;
        }
        const int32_t li = layer_idx_lut_[static_cast<size_t>(lid)];
        if (li < 0) return;
        HotFp8LayerState& st = layers_[static_cast<size_t>(li)];
        const uint32_t n = std::min(n_local, n_local_);
        for (uint32_t e = 0u; e < n; ++e) {
            st.hit_counts[e] += counts[e];
        }
    }

    void on_step_complete() noexcept {
        if (!initialized_) return;
        if (using_external_) {
            if (active() && external_provider_.on_step_complete != nullptr) {
                external_provider_.on_step_complete(external_provider_.ctx);
            }
            return;
        }
        ++steps_recorded_;
    }

    bool maybe_refresh_at_step_start(::ge::DirectScalCard& dev,
                                     const CompactMoePlanIndex& pi,
                                     uint32_t rank,
                                     std::string* err) {
        if (!initialized_) return true;
        if (using_external_) {
            if (!active()) return true;
            if (external_provider_.maybe_adapt != nullptr) {
                return external_provider_.maybe_adapt(external_provider_.ctx, dev, rank, err);
            }
            return true;
        }
        const uint32_t warmup = hot_expert_fp8_warmup_steps();
        if (warmup == 0u && populated_slots_ > 0ULL &&
            (steps_recorded_ < last_refresh_ + kRefreshIntervalSteps)) {
            return true;
        }
        const bool need_initial = (populated_slots_ == 0ULL && steps_recorded_ >= warmup);
        const bool need_periodic = (populated_slots_ > 0ULL &&
                                    steps_recorded_ >= last_refresh_ + kRefreshIntervalSteps);
        if (!need_initial && !need_periodic) return true;
        last_refresh_ = steps_recorded_;
        return refresh_all_layers(dev, pi, /*force_fill_empty=*/need_initial, rank, err);
    }

private:
    bool refresh_all_layers(::ge::DirectScalCard& dev,
                            const CompactMoePlanIndex& pi,
                            bool force_fill_empty,
                            uint32_t rank,
                            std::string* err) {
        // Ensure all prior GPU work reading cached HBM slots has finished before overwriting any slot.
        if (populated_slots_ > 0ULL) {
            if (!dev.wait_chain(err, 5000.0)) return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(48u);
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset           = true;
        opts.enable_qman_delta_compaction = false;
        opts.enable_qman_compaction       = true;

        auto flush_ops = [&]() -> bool {
            if (ops.empty()) return true;
            const bool ok = dev.launch_temp_chain_sync(ops, opts, err, 10000.0);
            ops.clear();
            return ok;
        };

        auto push_unpack_to_hbm = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                      uint64_t orig_sram_va, uint64_t dst_hbm_va) {
            for (const ::ge::TpcLaunchParams& ep : exps) {
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupTpc;
                cop.wait_before  = ::ge::ChainBarrierMode::kNone;
                cop.tpc          = ep;
                for (::ge::BlockTpcTensor& bt : cop.tpc.tensors) {
                    if (tpc_tensor_va(bt) == orig_sram_va) {
                        bt.base_addr_low  = static_cast<uint32_t>(dst_hbm_va & 0xFFFFFFFFULL);
                        bt.base_addr_high = static_cast<uint32_t>(dst_hbm_va >> 32u);
                    }
                }
                ops.push_back(std::move(cop));
            }
        };

        std::vector<std::pair<uint32_t, uint32_t>> updates;
        uint32_t total_updated = 0u;
        for (HotFp8LayerState& st : layers_) {
            const auto it = pi.layers.find(st.layer_idx);
            if (it == pi.layers.end()) continue;
            const CompactMoeLayerPlan& lp = it->second;
            select_hot_fp8_replacements(n_local_, k_per_layer_, st.hit_counts.data(), st.slots,
                                        force_fill_empty, updates);
            if (updates.empty()) continue;

            for (const auto& [slot_idx, new_e] : updates) {
                if (new_e >= lp.n_local || 2u * new_e + 1u >= lp.up_expands.size() ||
                    new_e >= lp.down_expands.size()) {
                    continue;
                }
                HotFp8ExpertSlot& sl = st.slots[slot_idx];
                const int32_t old_e = sl.local_e;
                if (old_e >= 0 && static_cast<uint32_t>(old_e) < n_local_) {
                    st.slot_of_expert[static_cast<uint32_t>(old_e)] = static_cast<int16_t>(-1);
                } else {
                    ++populated_slots_;
                }
                sl.local_e = static_cast<int32_t>(new_e);
                st.slot_of_expert[new_e] = static_cast<int16_t>(slot_idx);

                push_unpack_to_hbm(lp.up_expands[2u * new_e], lp.up_bank_vas[2u * new_e], sl.w1_va);
                push_unpack_to_hbm(lp.up_expands[2u * new_e + 1u], lp.up_bank_vas[2u * new_e + 1u], sl.w3_va);
                push_unpack_to_hbm(lp.down_expands[new_e], lp.down_bank_vas[new_e], sl.w2_va);
                ++total_updated;

                // Flush in bounded batches so temp ECB staging never overflows.
                if (ops.size() >= 36u) {
                    if (!flush_ops()) return false;
                }
            }
        }
        if (!flush_ops()) return false;

        if (total_updated > 0u && rank == 0u) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            std::fprintf(stderr,
                         "[INFO] dsv41 hot_expert_fp8_cache: populated %u expert slots (%llu/%u active) in %.1f ms\n",
                         total_updated, static_cast<unsigned long long>(populated_slots_),
                         static_cast<unsigned>(layers_.size() * k_per_layer_), ms);
        }
        return true;
    }

    ::ge::HbmAlloc                slab_{};
    uint64_t                      slab_bytes_      = 0ULL;
    bool                          initialized_     = false;
    bool                          init_attempted_  = false;
    bool                          using_external_  = false;
    ExternalHotFp8Provider        external_provider_{};
    uint32_t                      n_local_         = 0u;
    uint32_t                      hidden_          = 0u;
    uint32_t                      inter_           = 0u;
    uint32_t                      k_per_layer_     = 0u;
    uint64_t                      steps_recorded_  = 0ULL;
    uint64_t                      last_refresh_    = 0ULL;
    uint64_t                      populated_slots_ = 0ULL;
    std::vector<HotFp8LayerState> layers_;
    std::array<int32_t, 128>      layer_idx_lut_{};
};

struct CompactMoeCache {
    RoceFp32Kernel                                     gather_kernel{};
    bool                                               gather_borrowed = false;
    uint64_t                                           gather_va       = 0ULL;
    uint64_t                                           gather_hash     = 0ULL;
    bool                                               gather_small_vlm = false;
    bool                                               gather_tried    = false;
    bool                                               logged_active   = false;
    uint64_t                                           ovf_chunks_run  = 0ULL;
    MoeChanScaleTable                                  fp8_scales{};
    ::ge::HbmAlloc                                     fp8_act_alloc{};
    uint64_t                                           fp8_act_bytes   = 0ULL;
    ::ge::HbmAlloc                                     tail_scratch_alloc{};
    uint64_t                                           tail_scratch_bytes = 0ULL;
    HotExpertFp8Cache                                  hot_fp8_cache{};
    EplbReplicaBank                                    eplb_bank{};
    EplbRouter                                         eplb_router{};
    CompactMoeWaveCache                                arc_wave_cache{};
    ArcV17WaveBridge                                   arc_v17_bridge{};
    bool                                               arc_wave_logged = false;

    // On-device zero-host-sync CompactMoE cache (`BANZ_DSV41_COMPACT_B8_ONDEV=1`).
    struct CompactB8MmeTemplates {
        bool                        ready = false;
        ::ge::MmeDescriptorTemplate tmpl_w13{};
        ::ge::MmeDescriptorTemplate tmpl_w2{};
    };
    struct CompactB8CachedLayer {
        bool                attempted   = false;
        bool                usable      = false;
        uint32_t            rows        = 0u;
        uint32_t            cap         = 0u;
        uint32_t            num_slots   = 0u;
        uint32_t            num_patches = 0u;
        uint32_t            mme_ecb_b   = 0u;
        ::ge::HbmAlloc      ws_alloc{};
        ::ge::HbmAlloc      patch_recs_alloc{};
        ::ge::PreparedChain stage1_chain{};
        ::ge::PreparedChain wave_chain{};
    };
    std::string                                          cb8_elfs_dir;
    RoceFp32Kernel                                       cb8_route_k{};
    bool                                                 cb8_route_borrowed = false;
    uint64_t                                             cb8_route_va       = 0ULL;
    uint64_t                                             cb8_route_hash     = 0ULL;
    bool                                                 cb8_route_sv       = true;
    RoceFp32Kernel                                       cb8_moe_k{};
    bool                                                 cb8_moe_borrowed   = false;
    uint64_t                                             cb8_moe_va         = 0ULL;
    uint64_t                                             cb8_moe_hash       = 0ULL;
    bool                                                 cb8_moe_sv         = true;
    RoceFp32Kernel                                       cb8_patch_k{};
    bool                                                 cb8_patch_borrowed = false;
    uint64_t                                             cb8_patch_va       = 0ULL;
    uint64_t                                             cb8_patch_hash     = 0ULL;
    bool                                                 cb8_patch_sv       = true;
    bool                                                 cb8_kernels_tried  = false;
    bool                                                 cb8_kernels_ok     = false;
    std::unordered_map<uint64_t, CompactB8MmeTemplates>  cb8_mme_tmpls;
    std::unordered_map<uint64_t, CompactB8CachedLayer>   cb8_layers;
    uint32_t                                             cb8_active_layers  = 0u;
    bool                                                 cb8_summary_logged = false;
    bool                                                 cb8_warn_logged    = false;

    std::unordered_map<uint64_t, CompactMoePlanIndex>  plans;

    // Reusable per-rank host packing buffers (owner thread only).
    std::vector<int32_t> h_topk_ids;
    std::vector<float>   h_topk_w;
    std::vector<int32_t> h_bkt_tok;
    std::vector<float>   h_bkt_w;
    std::vector<int32_t> h_slot_row;
    std::vector<uint32_t> h_counts;

    struct OvfEntry {
        uint32_t tk = 0u;
        int32_t  tok = -1;
        float    w = 0.0f;
    };
    struct OvfChunk {
        uint32_t             local_e  = 0u;
        uint32_t             row_base = 0u;
        uint32_t             m_rows   = 0u;
        uint32_t             ovf_off  = 0u;
        std::vector<int32_t> tok;
        std::vector<float>   w;
    };
    std::vector<std::vector<OvfEntry>> h_ovf_by_e;
    std::vector<OvfChunk>              h_ovf_chunks;
    std::vector<::ge::ChainOpSpec>     h_ovf_ops;
    std::vector<uint32_t>              h_tm_counts;
    std::vector<TightMRoutedItem>      h_tm_routed;
    std::vector<uint32_t>              h_tm_write_cur;
    std::vector<int32_t>               h_tm_bkt_exp;
    std::vector<TightMRescaleRun>      h_tm_rs_runs;
    struct PooledTpcVecs {
        std::vector<::ge::BlockTpcTensor> tensors;
        std::vector<uint32_t>             srfs;
    };
    std::vector<::ge::ChainOpSpec>     h_tm_ops;
    std::vector<PooledTpcVecs>         h_tm_tpc_pool;
    std::vector<uint32_t>         h_tm_hot_gis;
    std::vector<HotFp8ExpertSlot> h_tm_hot_slots;
    std::vector<uint32_t>         h_tm_cold_gis;
    TightMPackPlan                     h_tm_plan{};

    static CompactMmeFootprint compute_compact_mme_footprint(const ::ge::MmeDescriptorTemplate& tmpl) noexcept {
        CompactMmeFootprint fp{};
        const ::ge::MmeShapeKey& k = tmpl.key;
        if (k.m == 0u || k.k == 0u || k.n == 0u || k.batch != 1u || k.trans_a != 0u) return fp;
        if (tmpl.delta_a != 0 || tmpl.delta_b != 0 || tmpl.delta_c != 0 || tmpl.delta_cout1 != 0) return fp;
        auto desc_safe = [](const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& dw) noexcept {
            if (::ge::MmeDescriptorTemplate::has_store_en1(dw)) return false;
            const uint32_t ud = dw[::ge::kGaudi2MmeUserDataDwordIdx];
            return ((ud & 0x3Fu) != 0x0Du) && (((ud >> 10) & 0x3Fu) != 0x0Du);
        };
        if (!tmpl.descs.empty()) {
            for (const auto& ed : tmpl.descs) {
                if (ed.delta_a != 0 || ed.delta_b != 0 || ed.delta_c != 0 || ed.delta_cout1 != 0) return fp;
                if (!desc_safe(ed.dwords)) return fp;
            }
        } else if (!desc_safe(tmpl.dwords)) {
            return fp;
        }
        const uint64_t in_eb  = mme_dtype_byte_size(k.dtype);
        const uint64_t out_eb = mme_dtype_byte_size(k.out_dtype);
        if (in_eb == 0ULL || out_eb == 0ULL) return fp;
        const uint64_t a_pitch = static_cast<uint64_t>(k.a_pitch());
        const uint64_t c_pitch = static_cast<uint64_t>(k.c_pitch());
        if (a_pitch < k.k || c_pitch < k.n) return fp;
        const uint64_t bytes_a = (uint64_t(k.m - 1u) * a_pitch + uint64_t(k.k)) * in_eb;
        const uint64_t bytes_b = uint64_t(k.k) * uint64_t(k.n) * in_eb;
        const uint64_t bytes_c = (uint64_t(k.m - 1u) * c_pitch + uint64_t(k.n)) * out_eb;
        if (bytes_a == 0ULL || bytes_b == 0ULL || bytes_c == 0ULL) return fp;
        fp.bytes_a = bytes_a;
        fp.bytes_b = bytes_b;
        fp.bytes_c = bytes_c;
        fp.valid   = true;
        return fp;
    }

    static void stamp_compact_mme_footprint_fast(::ge::ChainOpSpec& cop,
                                                 const CompactMmeFootprint& fp) noexcept {
        if (!fp.valid || cop.mme_addr_a == 0ULL || cop.mme_addr_b == 0ULL ||
            cop.mme_addr_c == 0ULL || cop.mme_addr_cout1 != 0ULL ||
            cop.mme_addr_a > UINT64_MAX - fp.bytes_a ||
            cop.mme_addr_b > UINT64_MAX - fp.bytes_b ||
            cop.mme_addr_c > UINT64_MAX - fp.bytes_c) {
            cop.mme_b2b_read_count      = 0u;
            cop.mme_b2b_write_count     = 0u;
            cop.mme_b2b_footprint_valid = false;
            return;
        }
        cop.mme_b2b_reads[0]        = {cop.mme_addr_a, cop.mme_addr_a + fp.bytes_a};
        cop.mme_b2b_reads[1]        = {cop.mme_addr_b, cop.mme_addr_b + fp.bytes_b};
        cop.mme_b2b_read_count      = 2u;
        cop.mme_b2b_writes[0]       = {cop.mme_addr_c, cop.mme_addr_c + fp.bytes_c};
        cop.mme_b2b_write_count     = 1u;
        cop.mme_b2b_footprint_valid = true;
    }

    // Recycle TPC `tensors`/`srfs` heap buffers from `ops` back into a lightweight 48B pool
    // (7.5x smaller than moving 360B ChainOpSpec objects -> stays L1d-resident with zero per-layer mallocs).
    static void recycle_tm_ops(std::vector<::ge::ChainOpSpec>& ops,
                               std::vector<PooledTpcVecs>& tpc_pool) noexcept {
        if (ops.empty()) return;
        const size_t pool_cap = tpc_pool.capacity();
        for (::ge::ChainOpSpec& op : ops) {
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.tensors.capacity() > 0u &&
                tpc_pool.size() < pool_cap) {
                tpc_pool.push_back(PooledTpcVecs{std::move(op.tpc.tensors), std::move(op.tpc.srfs)});
            }
        }
        ops.clear();
    }

    static ::ge::ChainOpSpec& alloc_tpc_slot(std::vector<::ge::ChainOpSpec>& ops,
                                             std::vector<PooledTpcVecs>& tpc_pool) {
        ops.emplace_back();
        ::ge::ChainOpSpec& cop = ops.back();
        cop.engine_group       = ::ge::kScalGroupTpc;
        if (!tpc_pool.empty()) {
            PooledTpcVecs& pv = tpc_pool.back();
            cop.tpc.tensors   = std::move(pv.tensors);
            cop.tpc.srfs      = std::move(pv.srfs);
            tpc_pool.pop_back();
            return cop;
        }
        cop.tpc.tensors.reserve(10u);
        cop.tpc.srfs.reserve(14u);
        return cop;
    }

    static void copy_tpc_params_into(::ge::TpcLaunchParams& dst, const ::ge::TpcLaunchParams& src) {
        static_assert(std::is_trivially_copyable_v<::ge::BlockTpcTensor>,
                      "BlockTpcTensor must be trivially copyable for fast memcpy");
        dst.kernel_text_hbm_va      = src.kernel_text_hbm_va;
        const size_t nt = src.tensors.size();
        if (nt > 0u) {
            if (dst.tensors.capacity() < nt) dst.tensors.reserve(std::max<size_t>(nt, 10u));
            dst.tensors.resize(nt);
            std::memcpy(dst.tensors.data(), src.tensors.data(), nt * sizeof(::ge::BlockTpcTensor));
        } else {
            dst.tensors.clear();
        }
        const size_t ns = src.srfs.size();
        if (ns > 0u) {
            if (dst.srfs.capacity() < ns) dst.srfs.reserve(std::max<size_t>(ns, 14u));
            dst.srfs.resize(ns);
            std::memcpy(dst.srfs.data(), src.srfs.data(), ns * sizeof(uint32_t));
        } else {
            dst.srfs.clear();
        }
        std::memcpy(dst.base_cord, src.base_cord, sizeof(dst.base_cord));
        std::memcpy(dst.grid_size, src.grid_size, sizeof(dst.grid_size));
        std::memcpy(dst.box_size,  src.box_size,  sizeof(dst.box_size));
        dst.small_vlm               = src.small_vlm;
        dst.wr_rate_limit_rst_token = src.wr_rate_limit_rst_token;
        dst.rd_rate_limit_rst_token = src.rd_rate_limit_rst_token;
        dst.code_hash               = src.code_hash;
    }

    static void patch_tpc_sram_dst_inplace(::ge::TpcLaunchParams& p, uint64_t orig_va, uint64_t new_va) noexcept {
        if (new_va == 0ULL || orig_va == 0ULL || new_va == orig_va) return;
        for (::ge::BlockTpcTensor& bt : p.tensors) {
            if (tpc_tensor_va(bt) == orig_va) {
                bt.base_addr_low  = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
                bt.base_addr_high = static_cast<uint32_t>(new_va >> 32u);
            }
        }
    }

    void fill_gather_params_into(::ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                                 uint64_t x_bkt_va, uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) const {
        const uint32_t k_bytes = hidden * 2u;
        const uint32_t tpcs    = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t box0    = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        p.kernel_text_hbm_va      = gather_va;
        p.code_hash               = gather_hash;
        p.small_vlm               = gather_small_vlm;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = m_tot;
        p.box_size[0]  = box0;
        p.tensors.clear();
        if (p.tensors.capacity() < 6u) p.tensors.reserve(6u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtUint8, k_bytes, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_bkt_va, ::ge::kTpcDtUint8, k_bytes, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.srfs.clear();
        if (p.srfs.capacity() < 6u) p.srfs.reserve(6u);
        p.srfs.push_back(0u);
        p.srfs.push_back(k_bytes);
        p.srfs.push_back(m_tot);
        p.srfs.push_back(0u);
        p.srfs.push_back(4u);
        p.srfs.push_back(0u);
    }

    // Fused Phase-1 BF16 gather + exact per-row FP8_143 dynamic quant via `banz_moe_mme_ops_bf16.o` Mode 7.
    void fill_fused_gather_f8_params_into(::ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                                          uint64_t x_f8_va, uint64_t x_rs_va, uint64_t dummy_sc_va,
                                          uint32_t hidden, uint32_t m_tot,
                                          bool skip_inv_store = false,
                                          bool enable_blk8_cyclic = false,
                                          uint32_t alloc_tpcs = banz::kG2DefaultTpcCores) const {
        const uint32_t eff_tpcs = std::max(1u, alloc_tpcs);
        const bool use_blk8_cyclic = enable_blk8_cyclic && eff_tpcs >= 2u && m_tot >= eff_tpcs * 8u;
        const uint32_t tpcs = use_blk8_cyclic ? eff_tpcs : std::min(std::max(1u, m_tot), eff_tpcs);
        const uint32_t box0 = use_blk8_cyclic ? 1u : std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        const uint32_t flags = (skip_inv_store ? 8u : 0u) | (use_blk8_cyclic ? 16u : 0u);
        p.kernel_text_hbm_va      = gather_va;
        p.code_hash               = gather_hash;
        p.small_vlm               = gather_small_vlm;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = use_blk8_cyclic ? tpcs : m_tot;
        p.box_size[0]  = box0;
        if (p.tensors.size() != 6u) p.tensors.resize(6u);
        p.tensors[0] = ::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtBf16, hidden, rows);
        p.tensors[1] = ::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u);
        p.tensors[2] = ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u);
        p.tensors[3] = ::ge::make_tpc_tensor_2d(x_f8_va, ::ge::kTpcDtUint8, hidden, m_tot);
        p.tensors[4] = ::ge::make_tpc_tensor_2d(x_rs_va, ::ge::kTpcDtFp32, m_tot, 1u);
        p.tensors[5] = ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u);
        if (p.srfs.size() != 6u) p.srfs.resize(6u);
        p.srfs[0] = 7u;
        p.srfs[1] = hidden;
        p.srfs[2] = m_tot;
        p.srfs[3] = use_blk8_cyclic ? tpcs : 0u;
        p.srfs[4] = flags;
        p.srfs[5] = 0u;
    }

    static void fill_swiglu_params_into(::ge::TpcLaunchParams& p, uint64_t swiglu_va, uint64_t swiglu_hash,
                                        bool swiglu_small_vlm, uint64_t gu_va, uint64_t w_va,
                                        uint64_t act_va, uint32_t inter, uint32_t m_tot) {
        const uint32_t g0 = (inter + 127u) / 128u;
        const uint32_t d1 = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t d0 = std::max(1u, banz::kG2DefaultTpcCores / d1);
        p.kernel_text_hbm_va      = swiglu_va;
        p.code_hash               = swiglu_hash;
        p.small_vlm               = swiglu_small_vlm;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = g0;
        p.grid_size[1] = m_tot;
        p.box_size[0]  = std::max(1u, (g0 + d0 - 1u) / d0);
        p.box_size[1]  = std::max(1u, (m_tot + d1 - 1u) / d1);
        p.tensors.clear();
        if (p.tensors.capacity() < 3u) p.tensors.reserve(3u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(act_va, ::ge::kTpcDtBf16, inter, m_tot));
        uint32_t limit_bits = 0u;
        const float limit = 10.0f;
        std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
        p.srfs.clear();
        if (p.srfs.capacity() < 2u) p.srfs.reserve(2u);
        p.srfs.push_back(limit_bits);
        p.srfs.push_back(1u);
    }

    static void fill_bf16_to_f8_quant_params_into(::ge::TpcLaunchParams& p, uint64_t kernel_va, uint64_t code_hash,
                                                  bool small_vlm, uint64_t in_bf16_va, uint64_t out_f8_va,
                                                  uint64_t row_scale_va, uint64_t dummy_col_va,
                                                  uint32_t k_dim, uint32_t rows) {
        const uint32_t box0 = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
        p.kernel_text_hbm_va      = kernel_va;
        p.code_hash               = code_hash;
        p.small_vlm               = small_vlm;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = rows;
        p.box_size[0]  = box0;
        p.tensors.clear();
        if (p.tensors.capacity() < 4u) p.tensors.reserve(4u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(in_bf16_va, ::ge::kTpcDtBf16, k_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.srfs.clear();
        if (p.srfs.capacity() < 3u) p.srfs.reserve(3u);
        p.srfs.push_back(0u);
        p.srfs.push_back(rows);
        p.srfs.push_back(k_dim);
    }

    static void fill_f8_post_mme_rescale_params_into(::ge::TpcLaunchParams& p, uint64_t kernel_va, uint64_t code_hash,
                                                     bool small_vlm, uint64_t in_va, uint64_t out_va,
                                                     uint64_t row_scale_va, uint64_t col_scale_va,
                                                     uint32_t n_dim, uint32_t rows, uint32_t alloc_tpcs,
                                                     bool f32_in = false) {
        const uint32_t n_chunks = (n_dim + 127u) / 128u;
        uint32_t box0 = 1u;
        uint32_t box1 = 1u;
        choose_tpc_2d_box(n_chunks, rows, std::max(1u, alloc_tpcs), box0, box1);
        p.kernel_text_hbm_va      = kernel_va;
        p.code_hash               = code_hash;
        p.small_vlm               = small_vlm;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = n_chunks;
        p.grid_size[1] = rows;
        p.box_size[0]  = box0;
        p.box_size[1]  = box1;
        p.tensors.clear();
        if (p.tensors.capacity() < 4u) p.tensors.reserve(4u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, n_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
        p.srfs.clear();
        if (p.srfs.capacity() < 3u) p.srfs.reserve(3u);
        p.srfs.push_back(f32_in ? 2u : 1u);
        p.srfs.push_back(rows);
        p.srfs.push_back(n_dim);
    }

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t mme_dtype_byte_size(::ge::MmeDType dt) noexcept {
        switch (dt) {
        case ::ge::MmeDType::FP8_143:
        case ::ge::MmeDType::FP8_152:
            return 1ULL;
        case ::ge::MmeDType::BF16:
        case ::ge::MmeDType::FP16:
            return 2ULL;
        case ::ge::MmeDType::FP32:
            return 4ULL;
        default:
            return 0ULL;
        }
    }

    static void stamp_compact_mme_footprint(::ge::ChainOpSpec& cop) noexcept {
        cop.mme_b2b_read_count      = 0u;
        cop.mme_b2b_write_count     = 0u;
        cop.mme_b2b_footprint_valid = false;
        const ::ge::MmeDescriptorTemplate* tmpl = cop.mme_tmpl;
        if (tmpl == nullptr || cop.mme_addr_a == 0ULL || cop.mme_addr_b == 0ULL ||
            cop.mme_addr_c == 0ULL || cop.mme_addr_cout1 != 0ULL) {
            return;
        }
        const ::ge::MmeShapeKey& k = tmpl->key;
        if (k.m == 0u || k.k == 0u || k.n == 0u || k.batch != 1u || k.trans_a != 0u) return;
        if (tmpl->delta_a != 0 || tmpl->delta_b != 0 || tmpl->delta_c != 0 || tmpl->delta_cout1 != 0) return;
        auto desc_safe = [](const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& dw) noexcept {
            if (::ge::MmeDescriptorTemplate::has_store_en1(dw)) return false;
            const uint32_t ud = dw[::ge::kGaudi2MmeUserDataDwordIdx];
            return ((ud & 0x3Fu) != 0x0Du) && (((ud >> 10) & 0x3Fu) != 0x0Du);
        };
        if (!tmpl->descs.empty()) {
            for (const auto& ed : tmpl->descs) {
                if (ed.delta_a != 0 || ed.delta_b != 0 || ed.delta_c != 0 || ed.delta_cout1 != 0) return;
                if (!desc_safe(ed.dwords)) return;
            }
        } else if (!desc_safe(tmpl->dwords)) {
            return;
        }
        const uint64_t in_eb  = mme_dtype_byte_size(k.dtype);
        const uint64_t out_eb = mme_dtype_byte_size(k.out_dtype);
        if (in_eb == 0ULL || out_eb == 0ULL) return;
        const uint64_t a_pitch = static_cast<uint64_t>(k.a_pitch());
        const uint64_t c_pitch = static_cast<uint64_t>(k.c_pitch());
        if (a_pitch < k.k || c_pitch < k.n) return;
        const uint64_t bytes_a = (uint64_t(k.m - 1u) * a_pitch + uint64_t(k.k)) * in_eb;
        const uint64_t bytes_b = uint64_t(k.k) * uint64_t(k.n) * in_eb;
        const uint64_t bytes_c = (uint64_t(k.m - 1u) * c_pitch + uint64_t(k.n)) * out_eb;
        if (bytes_a == 0ULL || bytes_b == 0ULL || bytes_c == 0ULL) return;
        if (cop.mme_addr_a > UINT64_MAX - bytes_a ||
            cop.mme_addr_b > UINT64_MAX - bytes_b ||
            cop.mme_addr_c > UINT64_MAX - bytes_c) {
            return;
        }
        cop.mme_b2b_reads[0]        = {cop.mme_addr_a, cop.mme_addr_a + bytes_a};
        cop.mme_b2b_reads[1]        = {cop.mme_addr_b, cop.mme_addr_b + bytes_b};
        cop.mme_b2b_read_count      = 2u;
        cop.mme_b2b_writes[0]       = {cop.mme_addr_c, cop.mme_addr_c + bytes_c};
        cop.mme_b2b_write_count     = 1u;
        cop.mme_b2b_footprint_valid = true;
    }

    static bool ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) noexcept {
        return a0 < b1 && b0 < a1;
    }

    static bool parse_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/t");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || *end != '\0' || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool parse_expand_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/x");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || (*end != '.' && *end != '\0') || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool is_routed_skip_op(const std::string& name) noexcept {
        return name == "moe_slots" || name == "moe_act" ||
               name.rfind("dsv4_moe_up/", 0) == 0u || name.rfind("dsv4_moe_down/", 0) == 0u;
    }

    static ::ge::ChainBuildOptions default_chain_opts() noexcept {
        static const ::ge::ChainBuildOptions cached = []() noexcept {
            ::ge::ChainBuildOptions opts{};
            opts.in_chain_sob_reset = true;
            const char* ci = std::getenv("BANZ_DSV41_COLD_ICACHE");
            opts.initial_cold_icache = (ci != nullptr && ci[0] == '1');
            const char* dc = std::getenv("BANZ_CHAIN_DELTA_COMPACTION");
            opts.enable_qman_delta_compaction = (dc == nullptr || dc[0] != '0');
            const char* tb = std::getenv("BANZ_CHAIN_TURBO");
            if (tb != nullptr && tb[0] == '1') {
                opts.enable_tpc_shadow_preload_fix = true;
                opts.enable_mme_hw_autosignal      = true;
                opts.enable_qman_compaction        = true;
            }
            const char* b2b = std::getenv("BANZ_CHAIN_MME_B2B");
            if (b2b != nullptr && b2b[0] == '1') {
                opts.enable_mme_b2b_no_eb = true;
            }
            return opts;
        }();
        return cached;
    }

    static ::ge::ChainBarrierMode pipe_barrier(TilePipe pipe_in, uint8_t bank, uint8_t prev_group,
                                               ::ge::ChainBarrierMode lead_wait, bool& same_group) noexcept {
        const bool piped = pipe_in != TilePipe::kOff && bank != 0u && prev_group != 0xFFu;
        const TilePipe pipe = piped ? pipe_in : TilePipe::kOff;
        same_group = false;
        switch (pipe) {
        case TilePipe::kExpandLead:
            return ::ge::ChainBarrierMode::kWaitMme;
        case TilePipe::kExpandSibling:
            same_group = true;
            return lead_wait;
        case TilePipe::kMmeSibling:
            same_group = true;
            return ::ge::ChainBarrierMode::kWaitTpc;
        case TilePipe::kMmeLead:
            return ::ge::ChainBarrierMode::kWaitTpc;
        default:
            break;
        }
        if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
        if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
        return ::ge::ChainBarrierMode::kNone;
    }

    static bool copy_d2h(::ge::DirectScalCard& dev, uint64_t src_va, void* dst, size_t bytes, std::string* err) {
        if (bytes == 0u) return true;
        const size_t cap = static_cast<size_t>(dev.scratch_bytes());
        uint8_t* out = static_cast<uint8_t*>(dst);
        for (size_t off = 0u; off < bytes; off += cap) {
            const size_t chunk = std::min(cap, bytes - off);
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), src_va + off, chunk, nullptr, err)) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            std::memcpy(out + off, dev.scratch_host_ptr(), chunk);
        }
        return true;
    }

    static bool copy_h2d(::ge::DirectScalCard& dev, uint64_t dst_va, const void* src, size_t bytes, std::string* err) {
        if (bytes == 0u) return true;
        const size_t cap = static_cast<size_t>(dev.scratch_bytes());
        const uint8_t* in = static_cast<const uint8_t*>(src);
        for (size_t off = 0u; off < bytes; off += cap) {
            const size_t chunk = std::min(cap, bytes - off);
            std::memcpy(dev.scratch_host_ptr(), in + off, chunk);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!dev.memcpy_h2d(dst_va + off, dev.scratch_dev_va(), chunk, nullptr, err)) return false;
        }
        return true;
    }

    ::ge::TpcLaunchParams make_gather_params(uint64_t x_in_va, uint32_t rows, uint64_t tok_va, uint64_t x_bkt_va,
                                             uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) const {
        const uint32_t k_bytes = hidden * 2u;
        const uint32_t tpcs = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t box0 = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = gather_va;
        p.code_hash          = gather_hash;
        p.small_vlm          = gather_small_vlm;
        p.grid_size[0]       = m_tot;
        p.grid_size[1]       = 1u;
        p.box_size[0]        = box0;
        p.box_size[1]        = 1u;
        p.tensors.reserve(6u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtUint8, k_bytes, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_bkt_va, ::ge::kTpcDtUint8, k_bytes, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        // main(t0..t5, mode=0, dim0=k_bytes, dim1=m_tot, dim2=0, flags=4 [skip scales], fparam=0.0f)
        p.srfs = {0u, k_bytes, m_tot, 0u, 4u, 0u};
        return p;
    }

    static ::ge::TpcLaunchParams make_swiglu_params(const ::ge::TpcKernelSlot& slot, uint64_t gu_va, uint64_t w_va,
                                                    uint64_t act_va, uint32_t inter, uint32_t m_tot) {
        const uint32_t g0 = (inter + 127u) / 128u;
        const uint32_t d1 = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t d0 = std::max(1u, banz::kG2DefaultTpcCores / d1);
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = slot.hbm_va;
        p.code_hash          = slot.code_hash != 0ULL ? slot.code_hash : slot.fnv1a_hash;
        p.small_vlm          = slot.image.small_vlm;
        p.grid_size[0]       = g0;
        p.grid_size[1]       = m_tot;
        p.box_size[0]        = std::max(1u, (g0 + d0 - 1u) / d0);
        p.box_size[1]        = std::max(1u, (m_tot + d1 - 1u) / d1);
        p.tensors.reserve(3u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(act_va, ::ge::kTpcDtBf16, inter, m_tot));
        uint32_t limit_bits = 0u;
        const float limit = 10.0f;
        std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
        p.srfs = {limit_bits, 1u};
        return p;
    }

    bool ensure_gather_kernel(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                              std::string* err) {
        if (gather_va != 0ULL) return true;
        if (gather_tried) return false;
        gather_tried = true;
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find("banz_moe_mme_ops_bf16")) {
            gather_borrowed  = true;
            gather_va        = slot->hbm_va;
            gather_hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            gather_small_vlm = slot->image.small_vlm;
            return true;
        }
        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, kCompactMoeGatherFile, gather_kernel, load_err)) {
            if (err != nullptr) *err = "compact_moe: " + load_err;
            return false;
        }
        gather_borrowed  = false;
        gather_va        = gather_kernel.dev_va();
        gather_hash      = gather_kernel.code_hash;
        gather_small_vlm = gather_kernel.small_vlm;
        return true;
    }

    bool ensure_fp8_act_scratch(::ge::DirectScalCard& dev, uint64_t need_bytes,
                                const CompactMoePlanIndex* keep_pi, std::string* err) {
        const uint64_t aligned = detail::align_up_256(need_bytes);
        if (fp8_act_alloc.valid() && fp8_act_bytes >= aligned) return true;
        if (fp8_act_alloc.valid() && dev.is_open()) {
            // Invalidate any other cached FP8 plan that baked the previous scratch VA.
            clear_cb8_layers(dev);
            for (auto& kv : plans) {
                if (&kv.second != keep_pi && kv.second.use_fp8) {
                    free_plan_chains(dev, kv.second);
                    kv.second.attempted = false;
                }
            }
            dev.free_hbm(fp8_act_alloc);
        }
        fp8_act_alloc = dev.alloc_hbm(aligned, err);
        if (!fp8_act_alloc.valid()) {
            fp8_act_bytes = 0ULL;
            return false;
        }
        fp8_act_bytes = aligned;
        return true;
    }

    // Shared HBM scratch fallback used only when a small-row bucket's moe_gu tail is too small
    // to host x_bkt + metadata scratch (e.g. rows=24 at M_exp=8: ~9.65 MiB; 0 B allocated for rows >= 32).
    bool ensure_tail_scratch(::ge::DirectScalCard& dev, uint64_t need_bytes,
                             const CompactMoePlanIndex* keep_pi, std::string* err) {
        const uint64_t aligned = detail::align_up_256(need_bytes);
        if (tail_scratch_alloc.valid() && tail_scratch_bytes >= aligned) return true;
        if (tail_scratch_alloc.valid() && dev.is_open()) {
            for (auto& kv : plans) {
                if (&kv.second != keep_pi && kv.second.uses_tail_scratch) {
                    free_plan_chains(dev, kv.second);
                    kv.second.attempted = false;
                }
            }
            dev.free_hbm(tail_scratch_alloc);
        }
        tail_scratch_alloc = dev.alloc_hbm(aligned, err);
        if (!tail_scratch_alloc.valid()) {
            tail_scratch_bytes = 0ULL;
            return false;
        }
        tail_scratch_bytes = aligned;
        return true;
    }

    // Lazily build and cache the fixed-bucket Dual-MME static chain for layer `lid` when Tight-M
    // deferred eager preparation (used only on the rare fail-closed total_packed_rows > cap fallback).
    bool prepare_fixed_dual_layer_chain(::ge::DirectScalCard& dev,
                                        const CompactMoePlanIndex& pi,
                                        const CompactMoeLayerPlan& lp,
                                        int32_t lid,
                                        std::string* err) const {
        if (lp.chain.valid()) return true;
        if (!pi.dual_up || !pi.dual_down || lp.n_local < 2u ||
            lp.up_bank_vas.size() < 2u || lp.down_bank_vas.size() < 2u ||
            lp.up_bank_vas[0] == 0ULL || lp.up_bank_vas[1] == 0ULL || lp.up_bank_vas[0] == lp.up_bank_vas[1] ||
            lp.down_bank_vas[0] == 0ULL || lp.down_bank_vas[1] == 0ULL || lp.down_bank_vas[0] == lp.down_bank_vas[1]) {
            if (err != nullptr) *err = "compact_moe: lazy fixed chain requires Dual-MME banks";
            return false;
        }
        if (pi.swiglu_va == 0ULL) {
            if (err != nullptr) *err = "compact_moe: missing swiglu VA for lazy fixed chain";
            return false;
        }

        const bool     use_fp8       = pi.use_fp8;
        const uint32_t n_local       = lp.n_local;
        const uint32_t m_exp         = lp.m_exp;
        const uint32_t cap           = lp.cap;
        const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
        const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;
        const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;

        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(size_t(n_local) * 6u + 16u);
        uint8_t prev_group = 0xFFu;
        bool seen_mme = false;
        ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;

        auto push_tpc_raw = [&](const ::ge::TpcLaunchParams& params, ::ge::ChainBarrierMode w, bool same) {
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
            cop.wait_before = w;
            if (same) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
            } else {
                group_wait = w;
            }
            cop.tpc = params;
            ops.push_back(std::move(cop));
            prev_group = ::ge::kScalGroupTpc;
        };
        auto push_mme_raw = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                ::ge::ChainBarrierMode w, bool same) {
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupMme;
            cop.wait_before  = w;
            if (same) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
            } else {
                group_wait = w;
            }
            cop.mme_tmpl   = tmpl;
            cop.mme_addr_a = a;
            cop.mme_addr_b = b;
            cop.mme_addr_c = c;
            stamp_compact_mme_footprint(cop);
            ops.push_back(std::move(cop));
            prev_group = ::ge::kScalGroupMme;
            seen_mme   = true;
        };
        auto push_tpc = [&](const ::ge::TpcLaunchParams& params, TilePipe pipe, uint8_t bank) {
            bool same = false;
            ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_group, group_wait, same);
            push_tpc_raw(params, w, same);
        };
        auto emit_dual_phase = [&](uint32_t n_tiles,
                                   const std::vector<std::vector<::ge::TpcLaunchParams>>& expands,
                                   const std::vector<uint64_t>& bank_vas,
                                   const ::ge::MmeDescriptorTemplate& tmpl_e0,
                                   const ::ge::MmeDescriptorTemplate& tmpl_e1,
                                   const ::ge::MmeDescriptorTemplate& tmpl_fallback,
                                   uint32_t k_dim,
                                   uint32_t n_dim,
                                   const auto& a_va_of,
                                   const auto& c_va_of) {
            const uint64_t b0 = bank_vas[0];
            const uint64_t b1 = bank_vas[1];
            const uint32_t n_pairs = n_tiles / 2u;
            const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
            const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(k_dim) * uint64_t(n_dim));
            const bool use_quad = use_fp8 && n_pairs >= 2u && bank_gap >= 2ULL * fp8_tile_bytes;
            const uint64_t slots[4] = {
                b0, b1,
                use_quad ? (b0 + fp8_tile_bytes) : b0,
                use_quad ? (b1 + fp8_tile_bytes) : b1,
            };
            auto emit_exp_tile = [&](uint32_t ti, uint64_t dst_slot, ::ge::ChainBarrierMode w, bool first_same) {
                const auto& exps = expands[ti];
                for (size_t j = 0u; j < exps.size(); ++j) {
                    push_tpc_raw(remap_tpc_sram_dst(exps[j], bank_vas[ti], dst_slot),
                                 w, (j == 0u) ? first_same : true);
                }
            };
            const auto entry_w = (prev_group == ::ge::kScalGroupTpc)
                                     ? ::ge::ChainBarrierMode::kWaitTpc
                                     : (prev_group == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                          : ::ge::ChainBarrierMode::kNone);
            if (use_quad) {
                emit_exp_tile(0u, slots[0], entry_w, false);
                emit_exp_tile(1u, slots[1], entry_w, true);
                for (uint32_t p = 0u; p < n_pairs; ++p) {
                    const uint32_t cur_grp = (p & 1u) * 2u;
                    const uint32_t nxt_grp = ((p + 1u) & 1u) * 2u;
                    const uint32_t t0 = 2u * p;
                    const uint32_t t1 = 2u * p + 1u;
                    if (p + 1u < n_pairs) {
                        const auto exp_w = (p == 0u) ? ::ge::ChainBarrierMode::kNone
                                                     : ::ge::ChainBarrierMode::kWaitMme;
                        emit_exp_tile(2u * (p + 1u),      slots[nxt_grp],      exp_w, false);
                        emit_exp_tile(2u * (p + 1u) + 1u, slots[nxt_grp + 1u], exp_w, true);
                        push_mme_raw(&tmpl_e0, a_va_of(t0), slots[cur_grp],      c_va_of(t0),
                                     ::ge::ChainBarrierMode::kWaitTpc, true);
                        push_mme_raw(&tmpl_e1, a_va_of(t1), slots[cur_grp + 1u], c_va_of(t1),
                                     ::ge::ChainBarrierMode::kWaitTpc, true);
                    } else {
                        push_mme_raw(&tmpl_e0, a_va_of(t0), slots[cur_grp],      c_va_of(t0),
                                     ::ge::ChainBarrierMode::kWaitTpc, false);
                        push_mme_raw(&tmpl_e1, a_va_of(t1), slots[cur_grp + 1u], c_va_of(t1),
                                     ::ge::ChainBarrierMode::kWaitTpc, true);
                    }
                }
            } else {
                for (uint32_t p = 0u; p < n_pairs; ++p) {
                    const uint32_t t0 = 2u * p;
                    const uint32_t t1 = 2u * p + 1u;
                    const auto exp_w = (p == 0u) ? entry_w : ::ge::ChainBarrierMode::kWaitMme;
                    emit_exp_tile(t0, slots[0], exp_w, false);
                    emit_exp_tile(t1, slots[1], exp_w, true);
                    push_mme_raw(&tmpl_e0, a_va_of(t0), slots[0], c_va_of(t0),
                                 ::ge::ChainBarrierMode::kWaitTpc, false);
                    push_mme_raw(&tmpl_e1, a_va_of(t1), slots[1], c_va_of(t1),
                                 ::ge::ChainBarrierMode::kWaitTpc, true);
                }
            }
            if ((n_tiles & 1u) != 0u) {
                const uint32_t tl = n_tiles - 1u;
                emit_exp_tile(tl, slots[0], ::ge::ChainBarrierMode::kWaitMme, false);
                push_mme_raw(&tmpl_fallback, a_va_of(tl), slots[0], c_va_of(tl),
                             ::ge::ChainBarrierMode::kWaitTpc, false);
            }
        };

        const bool use_fused_gat_f8 = use_fp8 && compact_moe_fused_gather_f8_on() &&
                                      gather_va != 0ULL && (lp.hidden & 255u) == 0u && lp.hidden <= 6144u;
        if (use_fused_gat_f8) {
            ::ge::TpcLaunchParams fg_p{};
            fill_fused_gather_f8_params_into(fg_p, lp.ffn_in_q8_va, lp.rows, lp.bkt_tok_va,
                                             lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, cap);
            push_tpc(fg_p, TilePipe::kOff, 0u);
        } else {
            push_tpc(make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.bkt_tok_va, lp.x_bkt_va,
                                        lp.dummy_sc_va, lp.hidden, cap),
                     TilePipe::kOff, 0u);
            if (use_fp8) {
                push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                                      lp.x_bkt_va, lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va,
                                                      lp.hidden, cap),
                         TilePipe::kOff, 0u);
            }
        }
        auto up_a_va = [&](uint32_t ti) noexcept -> uint64_t {
            const uint32_t l = ti / 2u;
            return use_fp8 ? (lp.x_f8_va + uint64_t(l) * m_exp * lp.hidden)
                           : (lp.x_bkt_va + uint64_t(l) * m_exp * h_row_bytes);
        };
        auto up_c_va = [&](uint32_t ti) noexcept -> uint64_t {
            const uint32_t l     = ti / 2u;
            const bool     is_w3 = (ti & 1u) != 0u;
            return lp.moe_gu_va + uint64_t(l) * m_exp * up_row_bytes +
                   (is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL);
        };
        emit_dual_phase(2u * n_local, lp.up_expands, lp.up_bank_vas,
                        pi.tmpl_up_e0, pi.tmpl_up_e1, pi.tmpl_up,
                        lp.hidden, lp.inter, up_a_va, up_c_va);
        const bool use_fused_mid_fb = use_fp8 && compact_moe_fused_mid_on() && gather_va != 0ULL &&
                                      (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
                                      lp.act_row_scale_va >= lp.x_row_scale_va &&
                                      ((lp.act_row_scale_va - lp.x_row_scale_va) & 3ULL) == 0ULL;
        if (use_fused_mid_fb) {
            ::ge::TpcLaunchParams fm_p{};
            fill_fused_up_swiglu_q32_f8_params_into(
                fm_p, gather_va, gather_hash, gather_small_vlm,
                lp.moe_gu_va, fp8_scales.up_scale_va(lid, 0u),
                static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float)), n_local,
                lp.dummy_sc_va, lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va,
                lp.route_w_va, lp.inter, cap, m_exp, /*mode6_flags=*/2u, banz::kG2DefaultTpcCores);
            push_tpc_raw(fm_p, ::ge::ChainBarrierMode::kWaitMme, false);
        } else {
            if (use_fp8) {
                push_tpc_raw(make_f8_post_mme_rescale_batched_params(
                                 fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                 lp.moe_gu_va, lp.moe_gu_va, lp.x_row_scale_va, fp8_scales.up_scale_va(lid, 0u),
                                 static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float)),
                                 2u * lp.inter, m_exp, n_local, false),
                             ::ge::ChainBarrierMode::kWaitMme, false);
            }
            ::ge::TpcLaunchParams sw_p{};
            fill_swiglu_params_into(sw_p, pi.swiglu_va, pi.swiglu_hash, pi.swiglu_small_vlm,
                                    lp.moe_gu_va, lp.route_w_va, lp.moe_act_va, lp.inter, cap);
            push_tpc(sw_p, TilePipe::kOff, 0u);
            if (use_fp8) {
                push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                                      lp.moe_act_va, lp.act_f8_va, lp.act_row_scale_va, lp.dummy_sc_va,
                                                      lp.inter, cap),
                         TilePipe::kOff, 0u);
            }
        }
        auto dn_a_va = [&](uint32_t ti) noexcept -> uint64_t {
            return use_fp8 ? (lp.act_f8_va + uint64_t(ti) * m_exp * lp.inter)
                           : (lp.moe_act_va + uint64_t(ti) * m_exp * act_row_bytes);
        };
        auto dn_c_va = [&](uint32_t ti) noexcept -> uint64_t {
            return lp.moe_rout_va + uint64_t(ti) * m_exp * h_row_bytes;
        };
        emit_dual_phase(n_local, lp.down_expands, lp.down_bank_vas,
                        pi.tmpl_down_e0, pi.tmpl_down_e1, pi.tmpl_down,
                        lp.inter, lp.hidden, dn_a_va, dn_c_va);
        if (use_fp8) {
            push_tpc_raw(make_f8_post_mme_rescale_batched_params(
                             fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                             lp.moe_rout_va, lp.moe_rout_va, lp.act_row_scale_va, fp8_scales.w2_scale_va(lid, 0u),
                             static_cast<uint32_t>(fp8_scales.dn_scale_stride / sizeof(float)),
                             lp.hidden, m_exp, n_local, false),
                         ::ge::ChainBarrierMode::kWaitMme, false);
        }
        return dev.prepare_chain(ops, lp.chain, default_chain_opts(), err);
    }

    static ::ge::TpcLaunchParams remap_tpc_sram_dst(const ::ge::TpcLaunchParams& base,
                                                    uint64_t orig_va,
                                                    uint64_t new_va) {
        if (new_va == 0ULL || orig_va == 0ULL || new_va == orig_va) return base;
        ::ge::TpcLaunchParams p = base;
        for (::ge::BlockTpcTensor& bt : p.tensors) {
            if (tpc_tensor_va(bt) == orig_va) {
                bt.base_addr_low  = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
                bt.base_addr_high = static_cast<uint32_t>(new_va >> 32u);
            }
        }
        return p;
    }

    void free_plan_chains(::ge::DirectScalCard& dev, CompactMoePlanIndex& pi) noexcept {
        if (dev.is_open()) {
            for (auto& kv : pi.layers) {
                if (kv.second.chain.valid()) dev.free_prepared_chain(kv.second.chain);
            }
        }
        pi.layers.clear();
        pi.layer_lut.fill(nullptr);
        pi.layer_mask.fill(0u);
        pi.usable          = false;
        pi.has_ovf32       = false;
        pi.has_ovf64       = false;
        pi.has_ovf128      = false;
        pi.use_fp8         = false;
        pi.dual_up         = false;
        pi.dual_down       = false;
        pi.quad_up         = false;
        pi.quad_down       = false;
        pi.tight_m_ready    = false;
        pi.lazy_fixed_chain = false;
        pi.uses_tail_scratch = false;
        pi.logged           = false;
        pi.tight_m_mask        = 0u;
        pi.tight_dual_up       = 0u;
        pi.tight_dual_down     = 0u;
        pi.tight_hbm_mask      = 0u;
        pi.tight_dual_up_hbm   = 0u;
        pi.tight_dual_down_hbm = 0u;
    }

    void clear_cb8_layers(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : cb8_layers) {
                CompactB8CachedLayer& c = kv.second;
                if (c.stage1_chain.valid()) dev.free_prepared_chain(c.stage1_chain);
                if (c.wave_chain.valid())   dev.free_prepared_chain(c.wave_chain);
                if (c.ws_alloc.valid())     dev.free_hbm(c.ws_alloc);
                if (c.patch_recs_alloc.valid()) dev.free_hbm(c.patch_recs_alloc);
            }
        }
        cb8_layers.clear();
        cb8_active_layers  = 0u;
        cb8_summary_logged = false;
        cb8_warn_logged    = false;
    }

    bool ensure_cb8_kernels(::ge::DirectScalCard& dev, RankDriver& d, std::string* err) {
        if (cb8_kernels_ok) return true;
        if (cb8_kernels_tried) {
            if (err != nullptr) *err = "compact_b8: kernel load previously failed";
            return false;
        }
        cb8_kernels_tried = true;

        auto load_one = [&](const char* reg_name, const char* file_name,
                            RoceFp32Kernel& kobj, bool& borrowed,
                            uint64_t& va, uint64_t& hash, bool& sv) -> bool {
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(reg_name)) {
                borrowed = true;
                va       = slot->hbm_va;
                hash     = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                sv       = slot->image.small_vlm;
                return va != 0ULL;
            }
            std::string lerr;
            if (cb8_elfs_dir.empty() || !load_roce_kernel_file(dev, cb8_elfs_dir, file_name, kobj, lerr)) {
                if (err != nullptr) {
                    *err = std::string("compact_b8: failed loading ") + file_name +
                           (lerr.empty() ? "" : (": " + lerr));
                }
                return false;
            }
            borrowed = false;
            va       = kobj.dev_va();
            hash     = kobj.code_hash;
            sv       = kobj.small_vlm;
            return va != 0ULL;
        };

        if (!load_one("banz_dsv4_compact_b8_route_i32", kCompactB8RouteFile,
                      cb8_route_k, cb8_route_borrowed, cb8_route_va, cb8_route_hash, cb8_route_sv) ||
            !load_one("banz_dsv4_compact_b8_moe_f8", kCompactB8MoeFile,
                      cb8_moe_k, cb8_moe_borrowed, cb8_moe_va, cb8_moe_hash, cb8_moe_sv) ||
            !load_one("banz_patch_mme_ecb", kCompactB8PatchEcbFile,
                      cb8_patch_k, cb8_patch_borrowed, cb8_patch_va, cb8_patch_hash, cb8_patch_sv)) {
            return false;
        }
        cb8_kernels_ok = true;
        return true;
    }

    bool is_fp8_a2_active(RankDriver& d) const noexcept {
        if (fp8_scales.unpack_va == 0ULL) return false;
        // Fast linear (`BANZ_DSV41_A2_SRAM_UNPACK=1`) and fast SWZ (`BANZ_DSV41_FAST5_SWZ=1`)
        // unpackers are fully compatible with CompactB8OnDev. Only legacy A2-permuted VMoE A2
        // (`unpack_sram_f8_a2`) must fail-closed out of CompactB8OnDev.
        if (fp8_scales.unpack_is_fast_linear || fp8_scales.unpack_is_fast_swz) return false;
        if (!fp8_scales.unpack_borrowed) {
            if (fp8_scales.unpack_kernel.dev_va() != 0ULL &&
                fp8_scales.unpack_va != fp8_scales.unpack_kernel.dev_va()) {
                return true;
            }
        } else {
            const ::ge::TpcKernelSlot* swz_slot =
                d.executor().tpc_registry().find(kDsv41Fp8UnpackKernelName);
            if (swz_slot == nullptr || fp8_scales.unpack_va != swz_slot->hbm_va) {
                return true;
            }
        }
        const ::ge::TpcKernelSlot* a2_slot =
            d.executor().tpc_registry().find("banz_dsv4_mxfp4_unpack_sram_f8_a2");
        if (a2_slot != nullptr && a2_slot->hbm_va != 0ULL &&
            fp8_scales.unpack_va == a2_slot->hbm_va) {
            return true;
        }
        return false;
    }

    CompactB8CachedLayer* get_or_prepare_cb8_layer(::ge::DirectScalCard& dev,
                                                   RankDriver& d,
                                                   const CompactMoePlanIndex& pi,
                                                   const CompactMoeLayerPlan& lp,
                                                   int32_t lid,
                                                   uint32_t rank) {
        const uint64_t key = (uint64_t(lp.rows) << 32u) | static_cast<uint32_t>(lid);
        CompactB8CachedLayer& cached = cb8_layers[key];
        if (cached.attempted) return cached.usable ? &cached : nullptr;
        cached.attempted = true;

        std::string cb8_err;
        auto fail_closed = [&](const std::string& reason) -> CompactB8CachedLayer* {
            if (dev.is_open()) {
                if (cached.stage1_chain.valid())     dev.free_prepared_chain(cached.stage1_chain);
                if (cached.wave_chain.valid())       dev.free_prepared_chain(cached.wave_chain);
                if (cached.ws_alloc.valid())         dev.free_hbm(cached.ws_alloc);
                if (cached.patch_recs_alloc.valid()) dev.free_hbm(cached.patch_recs_alloc);
            }
            cached.usable = false;
            if (!cb8_warn_logged && rank == 0u) {
                cb8_warn_logged = true;
                std::fprintf(stderr,
                             "[WARN] dsv41 compact_b8_ondev: L%d rows=%u fail-closed to tight_m (%s)\n",
                             lid, lp.rows, reason.c_str());
            }
            return nullptr;
        };

        if (!pi.use_fp8 || lp.n_local == 0u || lp.n_local > 384u ||
            lp.hidden == 0u || (lp.hidden % 256u) != 0u ||
            lp.inter == 0u || (lp.inter % 64u) != 0u ||
            lp.ffn_in_q8_va == 0ULL || lp.x_f8_va == 0ULL || lp.x_row_scale_va == 0ULL ||
            lp.topk_ids_va == 0ULL || lp.topk_w_va == 0ULL ||
            lp.slot_row_va == 0ULL || lp.moe_rout_va == 0ULL ||
            fp8_scales.row_va == 0ULL) {
            return fail_closed("missing FP8 or activation buffer VAs");
        }
        if (lp.up_expands.size() < 2u * lp.n_local || lp.down_expands.size() < lp.n_local) {
            return fail_closed("layer lacks complete per-expert up/down expand descriptors");
        }
        if (!ensure_cb8_kernels(dev, d, &cb8_err)) {
            return fail_closed(cb8_err);
        }

        // Extract per-expert VAs directly from `up_expands[2*e]` (W1), `up_expands[2*e+1]` (W3),
        // `down_expands[e]` (W2), and `fp8_scales` — supports BOTH live 4D-strided EP4 `.bnzw`
        // packs (where `w2` sits between `w1` and `w3`) AND contiguous 3D `w1||w3` packs!
        const uint32_t E = lp.n_local;
        std::vector<uint64_t> v_w1_pk(E), v_w1_st(E), v_w3_pk(E), v_w3_st(E);
        std::vector<uint64_t> v_w2_pk(E), v_w2_st(E);
        std::vector<uint64_t> v_cc13(E), v_cs13(E), v_cc2(E), v_cs2(E);
        bool any_swz = false, any_lin = false;
        for (uint32_t e = 0u; e < E; ++e) {
            const auto& u1 = lp.up_expands[2u * e];
            const auto& u3 = lp.up_expands[2u * e + 1u];
            const auto& dn = lp.down_expands[e];
            if (u1.size() != 1u || u3.size() != 1u || dn.size() != 1u ||
                u1[0].tensors.size() < 2u || u3[0].tensors.size() < 2u || dn[0].tensors.size() < 2u ||
                u1[0].srfs.size() < 3u || u3[0].srfs.size() < 3u || dn[0].srfs.size() < 3u) {
                return fail_closed("incomplete per-expert expand TPC launch descriptor");
            }
            const uint32_t m1 = u1[0].srfs[2], m3 = u3[0].srfs[2], m2 = dn[0].srfs[2];
            if ((m1 != 1u && m1 != 2u) || m3 != m1 || m2 != m1) {
                return fail_closed("unsupported or mixed FP4 pack mode across W1/W3/W2");
            }
            if (m1 == 1u) any_swz = true;
            else          any_lin = true;

            v_w1_pk[e] = tpc_tensor_va(u1[0].tensors[0]);
            v_w1_st[e] = tpc_tensor_va(u1[0].tensors[1]);
            v_w3_pk[e] = tpc_tensor_va(u3[0].tensors[0]);
            v_w3_st[e] = tpc_tensor_va(u3[0].tensors[1]);
            v_w2_pk[e] = tpc_tensor_va(dn[0].tensors[0]);
            v_w2_st[e] = tpc_tensor_va(dn[0].tensors[1]);
            v_cc13[e]  = fp8_scales.w1_code_va(lid, e);
            if (fp8_scales.w3_code_va(lid, e) != v_cc13[e] + uint64_t(lp.inter)) {
                return fail_closed("non-contiguous W1/W3 c_code layout");
            }
            v_cs13[e]  = fp8_scales.up_scale_va(lid, e);
            v_cc2[e]   = fp8_scales.w2_code_va(lid, e);
            v_cs2[e]   = fp8_scales.w2_scale_va(lid, e);
        }
        if (any_swz && any_lin) {
            return fail_closed("mixed SWZ and linear experts in layer");
        }
        CompactB8LayerVas resolved_vas{};
        if (!resolve_compact_b8_expert_layout(lp.hidden, lp.inter, E,
                                              v_w1_pk.data(), v_w1_st.data(),
                                              v_w3_pk.data(), v_w3_st.data(),
                                              v_w2_pk.data(), v_w2_st.data(),
                                              v_cc13.data(), v_cs13.data(),
                                              v_cc2.data(), v_cs2.data(),
                                              resolved_vas, &cb8_err)) {
            return fail_closed(cb8_err);
        }

        const uint32_t cap_ovr = compact_b8_cap_override();
        const uint32_t cap = (cap_ovr != 0u) ? cap_ovr : ((lp.rows <= 64u) ? 8u : 16u);
        const uint32_t max_rout_slots = lp.cap / cap;
        const uint32_t num_slots = std::min<uint32_t>(max_rout_slots, compact_b8_max_slots()) & ~1u;
        if (num_slots < 2u || uint64_t(num_slots) * cap > lp.cap) {
            return fail_closed("insufficient moe_rout capacity for wave slots");
        }
        if (pi.owner.tp_sharded && num_slots < std::min<uint32_t>(lp.rows * lp.top_k, E)) {
            return fail_closed("TP-sharded active experts exceed configured wave slots");
        }

        const std::optional<::ge::SramWindow> sram_win = dev.query_sram_window();
        if (!sram_win.has_value() || !sram_win->valid()) {
            return fail_closed("SRAM window unavailable");
        }
        uint64_t sram_base = sram_win->base;
        if (lp.up_bank_vas.size() >= 2u && lp.up_bank_vas[0] >= sram_win->base &&
            lp.up_bank_vas[1] >= sram_win->base) {
            sram_base = std::min(lp.up_bank_vas[0], lp.up_bank_vas[1]);
        }
        const uint64_t sram_hi = sram_win->base + sram_win->bytes;
        if (sram_base >= sram_hi) {
            return fail_closed("invalid SRAM base");
        }

        CompactB8Geometry geom{};
        geom.hidden        = lp.hidden;
        geom.inter         = lp.inter;
        geom.local_experts = E;
        geom.cap           = cap;
        geom.num_slots     = num_slots;
        geom.swiglu_limit  = 10.0f;

        CompactB8SramLayout sram{};
        if (!CompactB8SramLayout::build(sram_base, sram_hi - sram_base, geom, sram, &cb8_err) ||
            !sram.validate()) {
            return fail_closed(cb8_err.empty() ? "SRAM layout validation failed" : cb8_err);
        }

        // Cache compiled FP8_143->BF16 MME templates across layers sharing (hidden, inter, cap).
        const uint64_t tmpl_key = (uint64_t(lp.hidden) << 32u) | (uint64_t(lp.inter) << 12u) | uint64_t(cap);
        CompactB8MmeTemplates& tmpls = cb8_mme_tmpls[tmpl_key];
        if (!tmpls.ready) {
            if (!compile_compact_b8_mme_templates(geom, tmpls.tmpl_w13, tmpls.tmpl_w2, &cb8_err)) {
                return fail_closed(cb8_err);
            }
            tmpls.ready = true;
        }

        // Allocate small per-layer HBM route workspace (wave_eid, wave_cnt, slot_tok, slot_w, wave_meta, dummy_addr_tbl).
        const uint64_t eid_b  = detail::align_up_256(uint64_t(num_slots) * sizeof(int32_t));
        const uint64_t cnt_b  = detail::align_up_256(uint64_t(num_slots) * sizeof(int32_t));
        const uint64_t tok_b  = detail::align_up_256(uint64_t(num_slots) * cap * sizeof(int32_t));
        const uint64_t sw_b   = detail::align_up_256(uint64_t(num_slots) * cap * sizeof(float));
        const uint64_t meta_b = detail::align_up_256(64ULL * sizeof(int32_t));
        const uint64_t dtbl_b = detail::align_up_256(uint64_t(E) * 2ULL * sizeof(uint32_t));
        const uint64_t ws_tot = eid_b + cnt_b + tok_b + sw_b + meta_b + dtbl_b;
        cached.ws_alloc = dev.alloc_hbm(ws_tot, &cb8_err);
        if (!cached.ws_alloc.valid()) {
            return fail_closed("HBM workspace alloc failed: " + cb8_err);
        }

        uint64_t wcur = cached.ws_alloc.dev_va;
        CompactB8WaveBuildArgs wa{};
        wa.geom               = geom;
        wa.sram               = &sram;
        wa.tmpl_w13           = &tmpls.tmpl_w13;
        wa.tmpl_w2            = &tmpls.tmpl_w2;
        wa.kernels.route_va   = cb8_route_va;
        wa.kernels.route_hash = cb8_route_hash;
        wa.kernels.route_sv   = cb8_route_sv;
        wa.kernels.moe_va     = cb8_moe_va;
        wa.kernels.moe_hash   = cb8_moe_hash;
        wa.kernels.moe_sv     = cb8_moe_sv;
        wa.kernels.patch_va   = cb8_patch_va;
        wa.kernels.patch_hash = cb8_patch_hash;
        wa.kernels.patch_sv   = cb8_patch_sv;

        wa.vas                   = resolved_vas;
        wa.vas.topk_ids          = lp.topk_ids_va;
        wa.vas.topk_w            = lp.topk_w_va;
        wa.vas.positions         = 0ULL;
        wa.vas.x_hbm_f8          = lp.x_f8_va;
        wa.vas.xs_hbm_f32        = lp.x_row_scale_va;
        wa.vas.slot_row_va       = lp.slot_row_va;
        wa.vas.moe_rout_va       = lp.moe_rout_va;
        wa.vas.wave_eid_va       = wcur; wcur += eid_b;
        wa.vas.wave_cnt_va       = wcur; wcur += cnt_b;
        wa.vas.slot_tok_va       = wcur; wcur += tok_b;
        wa.vas.slot_w_va         = wcur; wcur += sw_b;
        wa.vas.wave_meta_va      = wcur; wcur += meta_b;
        wa.vas.dummy_addr_tbl_va = wcur;

        wa.rows            = lp.rows;
        wa.top_k           = lp.top_k;
        wa.rank            = pi.owner.rank;
        wa.world           = pi.owner.world;
        wa.strided         = true;
        wa.check_pos       = false;
        // Keep `no_nan` strictly false unless scale tables have been host-verified finite via
        // `verify_no_nan_ue8m0_scales`.
        wa.linear_w        = any_lin;
        wa.no_nan          = false;
        wa.apply_q32       = true;
        wa.w_in_sw         = true;
        wa.add_shared      = false;
        wa.zero_acc        = false;
        wa.write_slot_row  = true;
        wa.rout_store_mode = true;

        CompactB8BuiltWave built{};
        if (!build_compact_b8_ondev_wave(wa, built, &cb8_err) ||
            built.route_and_patch_ops.empty() || built.wave_ops.empty()) {
            return fail_closed(cb8_err.empty() ? "wave build failed" : cb8_err);
        }

        // Compile Stage 2 wave ECB and scan EVERY MME engine's `MME_CTRL_LO_CMD` offsets.
        ::ge::ChainSyncConfig sync_cfg{};
        if (!dev.get_chain_sync_config(sync_cfg, &cb8_err)) {
            return fail_closed("get_chain_sync_config failed: " + cb8_err);
        }
        ::ge::ChainBuildOptions wave_opts = default_chain_opts();
        wave_opts.in_chain_sob_reset = true;

        ::ge::CompiledChainImages compiled{};
        if (!::ge::compile_chain_images(built.wave_ops, sync_cfg, wave_opts, compiled, &cb8_err)) {
            return fail_closed("compile_chain_images failed: " + cb8_err);
        }
        std::vector<CompactMoeOnChipPatchRecord> recs;
        if (!scan_compact_b8_mme_patch_records(compiled.mme_img, compiled.mme_stat_chunks,
                                               compiled.mme_eng_off_chunks, sync_cfg.num_mme,
                                               built.wave_ops, built.mme_bindings, recs, &cb8_err) ||
            recs.empty()) {
            return fail_closed(cb8_err.empty() ? "MME ECB patch scan failed" : cb8_err);
        }

        // Prepare Stage 2 `wave_chain` and strictly pin its MME ECB image into `hbm_shared`
        // (host spill forbidden) so `banz_patch_mme_ecb.o` performs ZERO host-PCIe stores!
        if (!dev.prepare_chain(built.wave_ops, cached.wave_chain, wave_opts, &cb8_err)) {
            return fail_closed("prepare_chain(wave) failed: " + cb8_err);
        }
        if (!dev.stage_hbm_mme_chain_image(compiled.mme_img, cached.wave_chain, &cb8_err)) {
            return fail_closed("stage_hbm_mme_chain_image failed: " + cb8_err);
        }
        if (cached.wave_chain.mme_exec_dev_va == 0ULL ||
            (cached.wave_chain.mme_exec_dev_va & 3ULL) != 0ULL ||
            cached.wave_chain.mme_image_bytes != compiled.mme_img.size()) {
            return fail_closed("staged HBM MME ECB VA/size verification failed");
        }

        // Upload static patch records once to HBM.
        const uint64_t recs_bytes = uint64_t(recs.size()) * sizeof(CompactMoeOnChipPatchRecord);
        cached.patch_recs_alloc = dev.alloc_hbm(detail::align_up_256(recs_bytes), &cb8_err);
        if (!cached.patch_recs_alloc.valid() ||
            !copy_h2d(dev, cached.patch_recs_alloc.dev_va, recs.data(), static_cast<size_t>(recs_bytes), &cb8_err)) {
            return fail_closed("patch records H2D upload failed: " + cb8_err);
        }

        // Build Stage 1 static chain:
        //   Op 0: BF16 -> FP8_143 row quant (`ffn_in_q8_va -> x_f8_va + x_row_scale_va`)
        //   Op 1: 1-TPC on-device route bucketing (`banz_dsv4_compact_b8_route_i32.o`, writes `wave_eid` + `slot_row`)
        //   Op 2: 4-TPC in-place HBM MME ECB patcher (`banz_patch_mme_ecb.o`, active vs hardware NULL_DESC)
        std::vector<::ge::ChainOpSpec> stage1_ops;
        stage1_ops.reserve(3u);
        {
            ::ge::ChainOpSpec qop{};
            qop.engine_group = ::ge::kScalGroupTpc;
            qop.wait_before  = ::ge::ChainBarrierMode::kNone;
            qop.tpc          = make_bf16_to_f8_quant_params(
                fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                lp.ffn_in_q8_va, lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, lp.rows);
            stage1_ops.push_back(std::move(qop));
        }
        {
            ::ge::ChainOpSpec rop = std::move(built.route_and_patch_ops[0]);
            rop.wait_before       = ::ge::ChainBarrierMode::kWaitTpc;
            stage1_ops.push_back(std::move(rop));
        }
        {
            ::ge::ChainOpSpec pop{};
            pop.engine_group = ::ge::kScalGroupTpc;
            pop.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            pop.tpc          = make_onchip_patch_mme_ecb_params(
                cb8_patch_va, cb8_patch_hash, cb8_patch_sv,
                wa.vas.wave_eid_va, wa.vas.dummy_addr_tbl_va, cached.patch_recs_alloc.dev_va,
                cached.wave_chain.mme_exec_dev_va,
                static_cast<uint32_t>(recs.size()), geom.num_slots, E,
                cached.wave_chain.mme_image_bytes / 4u, 4u);
            stage1_ops.push_back(std::move(pop));
        }

        if (!dev.prepare_chain(stage1_ops, cached.stage1_chain, wave_opts, &cb8_err)) {
            return fail_closed("prepare_chain(stage1) failed: " + cb8_err);
        }

        cached.rows        = lp.rows;
        cached.cap         = cap;
        cached.num_slots   = num_slots;
        cached.num_patches = static_cast<uint32_t>(recs.size());
        cached.mme_ecb_b   = cached.wave_chain.mme_image_bytes;
        cached.usable      = true;
        ++cb8_active_layers;

        if (!cb8_summary_logged && rank == 0u && lid == pi.last_layer_idx) {
            cb8_summary_logged = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 compact_b8_ondev: enabled (rows=%u, active_layers=%u/%zu, cap=%u, "
                         "slots=%u, layout=%s, pack=%s, mme_patches=%u, mme_ecb=%u B HBM, no_nan=0)\n",
                         lp.rows, cb8_active_layers, pi.layers.size(), cap, num_slots,
                         resolved_vas.w13_is_4d ? "4D_strided" : "3D_contig",
                         any_lin ? "linear" : "swz",
                         cached.num_patches, cached.mme_ecb_b);
        }
        return &cached;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_cb8_layers(dev);
        cb8_mme_tmpls.clear();
        if (dev.is_open()) {
            if (!cb8_route_borrowed && cb8_route_k.text_alloc.valid()) dev.free_hbm(cb8_route_k.text_alloc);
            if (!cb8_moe_borrowed   && cb8_moe_k.text_alloc.valid())   dev.free_hbm(cb8_moe_k.text_alloc);
            if (!cb8_patch_borrowed && cb8_patch_k.text_alloc.valid()) dev.free_hbm(cb8_patch_k.text_alloc);
        }
        cb8_route_k        = RoceFp32Kernel{};
        cb8_moe_k          = RoceFp32Kernel{};
        cb8_patch_k        = RoceFp32Kernel{};
        cb8_route_borrowed = false;
        cb8_moe_borrowed   = false;
        cb8_patch_borrowed = false;
        cb8_route_va = cb8_moe_va = cb8_patch_va = 0ULL;
        cb8_route_hash = cb8_moe_hash = cb8_patch_hash = 0ULL;
        cb8_kernels_tried = false;
        cb8_kernels_ok    = false;
        cb8_elfs_dir.clear();
        arc_wave_cache.clear(dev);
        arc_v17_bridge.clear();
        arc_wave_logged = false;
        eplb_bank.clear(dev);
        eplb_router.reset();
        hot_fp8_cache.clear(dev);
        for (auto& kv : plans) free_plan_chains(dev, kv.second);
        plans.clear();
        if (fp8_act_alloc.valid() && dev.is_open()) {
            dev.free_hbm(fp8_act_alloc);
        }
        fp8_act_alloc = ::ge::HbmAlloc{};
        fp8_act_bytes = 0ULL;
        if (tail_scratch_alloc.valid() && dev.is_open()) {
            dev.free_hbm(tail_scratch_alloc);
        }
        tail_scratch_alloc = ::ge::HbmAlloc{};
        tail_scratch_bytes = 0ULL;
        fp8_scales.clear(dev);
        if (!gather_borrowed && gather_kernel.text_alloc.valid() && dev.is_open()) {
            dev.free_hbm(gather_kernel.text_alloc);
        }
        gather_kernel = RoceFp32Kernel{};
        gather_va     = 0ULL;
        gather_tried  = false;
    }

    CompactMoePlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena,
                                  const LiveStepBuffers& bufs, const std::string& elfs_dir, uint32_t rank,
                                  uint32_t world) {
        if (!dev.is_open() || dev.scratch_host_ptr() == nullptr || dev.scratch_bytes() < 65536u ||
            !dev.has_qman_chain_sync()) {
            return nullptr;
        }
        if (!elfs_dir.empty()) cb8_elfs_dir = elfs_dir;
        uint32_t rows = 0u;
        int32_t  probe_lid = -1;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == "moe_route") {
                rows      = op.rows;
                probe_lid = op.layer_idx;
                break;
            }
        }
        const auto& spec = d.graph().spec();
        if (!spec.ffn.moe.enabled || spec.ffn.moe.n_routed_experts == 0u || world == 0u ||
            (spec.ffn.moe.n_routed_experts % world) != 0u) {
            return nullptr;
        }
        // Whose experts the plan runs: whole experts `e % world == rank` on an EP pack, every expert at this rank's
        // slice on a TP-sharded one (CompactMoeOwner). A slice with a 64 wide tail has no BF16 expand, so it claims
        // every row bucket (`rows >= 1`) when FP8 MME is on (and declines otherwise so the driver fails closed by name).
        const CompactMoeOwner owner = CompactMoeOwner::of(d.graph(), rank, world);
        if (!owner.needs_fp8() && rows < compact_moe_min_rows()) return nullptr;
        const uint32_t n_local = owner.n_local;
        const uint32_t hidden  = spec.hidden_size;
        const uint32_t inter   = owner.inter;
        const uint32_t top_k   = spec.ffn.moe.num_experts_per_tok;
        if (n_local == 0u || hidden == 0u || ((hidden * 2u) & 255u) != 0u || inter == 0u || top_k == 0u) {
            return nullptr;
        }
        if (owner.needs_fp8() && !fp8_moe_mme_on()) return nullptr;

        const bool want_tight_m = compact_moe_tight_m_on(rows);
        const uint32_t explicit_m = compact_moe_bucket_m_override();
        uint32_t m_exp = compact_moe_bucket_m(rows);
        if (m_exp == 0u) return nullptr;
        // Legacy fixed-bucket CompactMoE requires `m_exp < rows`, whereas dynamic Tight-M skips
        // inactive experts completely and stays compact down to `rows >= 6` (e.g. b=6 decode).
        const bool tight_m_only_small = (m_exp >= rows);
        if (tight_m_only_small && !want_tight_m) return nullptr;

        // Verify the activation arena fits the chosen M_exp (stepping down 256 -> 128 -> 64 or 16 -> 8
        // when moe_gu tail is tight, e.g. b=512 with M=256 or BANZ_DSV41_COMPACT_MOE_ARENA=1, instead of
        // spilling 246 MiB to tail_scratch_alloc or falling back to the dense legacy MoE graph).
        if (((explicit_m == 0u && (m_exp == 128u || m_exp == 16u)) || (m_exp == 256u && rows >= 512u)) &&
            probe_lid >= 0) {
            const auto& aplan_chk = d.activation_plan();
            const std::string pfx = "L" + std::to_string(probe_lid) + ".";
            const act::PlannedBuffer* b_rw   = aplan_chk.find(pfx + "route_w");
            const act::PlannedBuffer* b_gu   = aplan_chk.find(pfx + "moe_gu");
            const act::PlannedBuffer* b_act  = aplan_chk.find(pfx + "moe_act");
            const act::PlannedBuffer* b_rout = aplan_chk.find(pfx + "moe_rout");
            if (b_rw && b_gu && b_act && b_rout) {
                auto arena_fits_m = [&](uint32_t cand_m) noexcept -> bool {
                    const uint32_t cap_chk       = n_local * cand_m;
                    const uint64_t up_rb         = uint64_t(2u * inter) * 2ULL;
                    const uint64_t act_rb        = uint64_t(inter) * 2ULL;
                    const uint64_t h_rb          = uint64_t(hidden) * 2ULL;
                    const uint64_t need_gu_chk   = uint64_t(cap_chk) * up_rb;
                    const uint64_t need_act_chk  = uint64_t(cap_chk) * act_rb;
                    const uint64_t max_ovf_chk   = (uint64_t(rows) * top_k / (uint64_t(cand_m) + 1ULL) + 1ULL) * uint64_t(cand_m);
                    const uint64_t need_rt_chk   = (uint64_t(cap_chk) + max_ovf_chk) * h_rb;
                    const uint64_t scr_chk =
                        detail::align_up_256(uint64_t(cap_chk) * h_rb) +
                        detail::align_up_256(uint64_t(cand_m) * h_rb) +
                        detail::align_up_256(uint64_t(cand_m) * up_rb) +
                        detail::align_up_256(uint64_t(cand_m) * act_rb) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(int32_t)) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(int32_t)) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(float)) + 4096ULL;
                    const uint64_t gu_va   = arena + b_gu->offset;
                    const uint64_t gu_end  = gu_va + b_gu->bytes;
                    const uint64_t rout_va = arena + b_rout->offset;
                    uint64_t scr_base = detail::align_up_256(gu_va + need_gu_chk + 4096ULL);
                    if (ranges_overlap(scr_base, scr_base + scr_chk, rout_va, rout_va + need_rt_chk)) {
                        scr_base = detail::align_up_256(rout_va + need_rt_chk + 4096ULL);
                    }
                    return (b_rw->bytes >= uint64_t(cap_chk) * sizeof(float)) &&
                           (b_act->bytes >= need_act_chk) &&
                           (b_rout->bytes >= need_rt_chk) &&
                           (scr_base >= gu_va + need_gu_chk) &&
                           (scr_base + scr_chk <= gu_end);
                };
                while ((m_exp == 256u || (explicit_m == 0u && (m_exp == 128u || m_exp == 16u))) &&
                       !arena_fits_m(m_exp)) {
                    const uint32_t prev_m = m_exp;
                    m_exp = (m_exp == 256u) ? 128u : ((m_exp == 128u) ? 64u : 8u);
                    if (rank == 0u) {
                        std::fprintf(stderr,
                                     "[INFO] compact_moe: M_exp=%u exceeds arena tail for rows=%u; "
                                     "stepping down to M_exp=%u\n",
                                     prev_m, rows, m_exp);
                    }
                }
            }
        }

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));
        key = mix(key, static_cast<uint64_t>(m_exp));
        key = mix(key, want_tight_m ? 1ULL : 0ULL);

        const uint64_t cur_epoch = dev.kernel_epoch();
        CompactMoePlanIndex& pi = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) {
            return pi.usable ? &pi : nullptr;
        }
        free_plan_chains(dev, pi);
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        pi.rows      = rows;
        pi.m_exp     = m_exp;
        pi.n_local   = n_local;
        pi.owner     = owner;

        std::string warn_err;
        if (!ensure_gather_kernel(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to dense MoE)\n", warn_err.c_str());
            return nullptr;
        }
        const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
        if (swiglu_slot == nullptr || !bufs.tpc_params_cb) return nullptr;
        pi.swiglu_va        = swiglu_slot->hbm_va;
        pi.swiglu_hash      = swiglu_slot->code_hash != 0ULL ? swiglu_slot->code_hash : swiglu_slot->fnv1a_hash;
        pi.swiglu_small_vlm = swiglu_slot->image.small_vlm;

        // Group dense routed MoE dispatch records by layer.
        struct LayerRecs {
            std::vector<const OpDispatchRecord*> up;
            std::vector<const OpDispatchRecord*> down;
        };
        std::unordered_map<int32_t, LayerRecs> by_layer;
        const OpDispatchRecord* sample_up_mme   = nullptr;
        const OpDispatchRecord* sample_down_mme = nullptr;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op.op_name.rfind("dsv4_moe_up/", 0) == 0u) {
                by_layer[op.layer_idx].up.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_up_mme == nullptr) sample_up_mme = &op;
            } else if (op.op_name.rfind("dsv4_moe_down/", 0) == 0u) {
                by_layer[op.layer_idx].down.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_down_mme == nullptr) sample_down_mme = &op;
            }
        }
        if (sample_up_mme == nullptr || sample_down_mme == nullptr || by_layer.empty()) return nullptr;

        std::vector<int32_t> lids;
        lids.reserve(by_layer.size());
        for (const auto& kv : by_layer) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        const uint32_t cap = tight_m_only_small
                                 ? std::min<uint32_t>(n_local * m_exp, n_local * rows)
                                 : (n_local * m_exp);
        const uint32_t max_ovf = tight_m_only_small ? 0u : (rows * top_k + n_local * m_exp); // worst case ceiling
        const uint64_t up_row_bytes   = uint64_t(2u * inter) * 2ULL;
        const uint64_t act_row_bytes  = uint64_t(inter) * 2ULL;
        const uint64_t h_row_bytes    = uint64_t(hidden) * 2ULL;
        const uint64_t need_gu_bytes  = uint64_t(cap) * up_row_bytes;
        const uint64_t need_act_bytes = uint64_t(cap) * act_row_bytes;
        const uint64_t max_ovf_rows   = tight_m_only_small
                                            ? 0ULL
                                            : ((uint64_t(rows) * top_k / (m_exp + 1u) + 1u) * m_exp);
        const uint64_t need_rt_bytes  = (uint64_t(cap) + max_ovf_rows) * h_row_bytes;
        const uint64_t x_bkt_bytes    = detail::align_up_256(uint64_t(cap) * h_row_bytes);
        const uint64_t ovf_x_bytes    = detail::align_up_256(uint64_t(m_exp) * h_row_bytes);
        const uint64_t ovf_gu_bytes   = detail::align_up_256(uint64_t(m_exp) * up_row_bytes);
        const uint64_t ovf_act_bytes  = detail::align_up_256(uint64_t(m_exp) * act_row_bytes);
        const uint64_t bkt_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_w_bytes    = detail::align_up_256(uint64_t(cap) * sizeof(float));
        const uint64_t dummy_bytes    = 4096ULL;
        const uint64_t total_scratch  = x_bkt_bytes + ovf_x_bytes + ovf_gu_bytes + ovf_act_bytes +
                                        bkt_tok_bytes + ovf_tok_bytes + ovf_w_bytes + dummy_bytes;

        // Optional FP8_143 MME setup (BANZ_DSV41_FP8_MME=1): parse MXFP4 packed/scale VAs,
        // compute boot-time PoT per-channel scales once, and allocate shared FP8 activation scratch.
        struct ParsedExpand {
            uint64_t packed_va = 0ULL;
            uint64_t scale_va  = 0ULL;
            bool     is_swz    = false;
            bool     valid     = false;
        };
        struct ParsedLayerExpands {
            std::vector<ParsedExpand> up;
            std::vector<ParsedExpand> down;
        };
        std::unordered_map<int32_t, ParsedLayerExpands> parsed_fp8;
        bool use_fp8 = false;
        const uint64_t fp8_x_bytes        = detail::align_up_256(std::max(uint64_t(cap) * hidden, uint64_t(cap) * inter));
        const uint64_t fp8_rs_bytes       = detail::align_up_256(uint64_t(cap) * sizeof(float));
        const uint64_t fp8_ovf_x_bytes    = detail::align_up_256(uint64_t(m_exp) * hidden);
        const uint64_t fp8_ovf_act_bytes  = detail::align_up_256(uint64_t(m_exp) * inter);
        const uint64_t fp8_ovf_rs_bytes   = detail::align_up_256(uint64_t(m_exp) * sizeof(float));
        const uint64_t fp8_act_need_bytes = fp8_x_bytes + 2ULL * fp8_rs_bytes +
                                            fp8_ovf_x_bytes + fp8_ovf_act_bytes + fp8_ovf_rs_bytes;

        if (fp8_moe_mme_on()) {
            std::string fp8_err;
            // The addresses of an expand record the plan takes over: the plan bind where the driver gives one
            // (it carries no launch refusal), else the launch binder.
            const auto& plan_bind = bufs.tpc_plan_bind_cb ? bufs.tpc_plan_bind_cb : bufs.tpc_params_cb;
            if (!owner.fp8_dims_ok(hidden)) {
                fp8_err = "hidden is not n x 256, or the intermediate is not n x 256 or n x 256 + 64";
            } else if (fp8_scales.ensure_kernels(dev, d, elfs_dir, &fp8_err)) {
                std::vector<MoeChanScaleTable::LayerScaleSource> scale_sources;
                scale_sources.reserve(lids.size());
                bool parse_ok = true;
                auto parse_phase = [&](const std::vector<const OpDispatchRecord*>& recs, uint32_t n_tiles,
                                       uint32_t k_dim, uint32_t n_dim,
                                       std::vector<ParsedExpand>& out_pe,
                                       std::vector<uint64_t>& out_sc) -> bool {
                    out_pe.assign(n_tiles, ParsedExpand{});
                    out_sc.assign(n_tiles, 0ULL);
                    uint32_t found = 0u;
                    for (const OpDispatchRecord* rec : recs) {
                        if (rec->op_kind != StepOpKind::TPC) continue;
                        uint32_t ti = 0u;
                        if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_tiles || out_pe[ti].valid) {
                            fp8_err = "multi-load or invalid expand tile " + rec->op_name;
                            return false;
                        }
                        const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                        if (slot == nullptr) {
                            fp8_err = "missing BF16 expand slot " + rec->tpc_kernel_name;
                            return false;
                        }
                        ::ge::TpcLaunchParams params{};
                        params.kernel_text_hbm_va = slot->hbm_va;
                        params.small_vlm          = slot->image.small_vlm;
                        params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                        params.grid_size[0]       = rec->tpc_grid_x;
                        params.box_size[0]        = 1u;
                        if (!plan_bind(*rec, params, &fp8_err)) return false;
                        if (params.tensors.size() < 3u ||
                            params.tensors[0].dim_0_size != k_dim / 2u || params.tensors[0].dim_1_size != n_dim ||
                            params.tensors[1].dim_0_size != k_dim / 32u || params.tensors[1].dim_1_size != n_dim) {
                            fp8_err = "unexpected MXFP4 tensor shape on " + rec->op_name;
                            return false;
                        }
                        if (params.srfs.size() >= 4u && params.srfs[3] != 0x3F800000u) {
                            fp8_err = "non-unit global_scale on " + rec->op_name;
                            return false;
                        }
                        const uint64_t pva = tpc_tensor_va(params.tensors[0]);
                        const uint64_t sva = tpc_tensor_va(params.tensors[1]);
                        if (pva == 0ULL || sva == 0ULL) {
                            fp8_err = "zero weight/scale VA on " + rec->op_name;
                            return false;
                        }
                        out_pe[ti].packed_va = pva;
                        out_pe[ti].scale_va  = sva;
                        out_pe[ti].is_swz    = (params.srfs.size() >= 3u &&
                                                (params.srfs[2] == 256u || params.srfs[2] == 0x100u));
                        out_pe[ti].valid     = true;
                        out_sc[ti]           = sva;
                        ++found;
                    }
                    if (found != n_tiles) {
                        fp8_err = "incomplete expand tile set";
                        return false;
                    }
                    return true;
                };
                for (int32_t lid : lids) {
                    const LayerRecs& lr = by_layer.at(lid);
                    ParsedLayerExpands ple{};
                    MoeChanScaleTable::LayerScaleSource src{};
                    src.layer_idx = lid;
                    if (!parse_phase(lr.up, 2u * n_local, hidden, inter, ple.up, src.up_scale_vas) ||
                        !parse_phase(lr.down, n_local, inter, hidden, ple.down, src.dn_scale_vas)) {
                        parse_ok = false;
                        break;
                    }
                    parsed_fp8.emplace(lid, std::move(ple));
                    scale_sources.push_back(std::move(src));
                }
                if (parse_ok &&
                    fp8_scales.ensure_initialized(dev, d, elfs_dir, n_local, hidden, inter, scale_sources, rank,
                                                  &fp8_err) &&
                    ensure_fp8_act_scratch(dev, fp8_act_need_bytes, &pi, &fp8_err)) {
                    use_fp8 = true;
                }
            }
            if (!use_fp8 && rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: BANZ_DSV41_FP8_MME=1 unavailable (%s); falling back to BF16\n",
                             fp8_err.c_str());
            }
        }

        const ::ge::MmeShapeKey up_key = compact_moe_up_key(sample_up_mme->mme_shape, m_exp, hidden, inter);
        const ::ge::MmeShapeKey dn_key = compact_moe_down_key(sample_down_mme->mme_shape, m_exp, hidden, inter);

        std::optional<::ge::MmeDescriptorTemplate> up_tmpl;
        std::optional<::ge::MmeDescriptorTemplate> dn_tmpl;
        if (use_fp8) {
            std::string f8_mme_err;
            up_tmpl = compile_fp8_mme_template(up_key, false, ::ge::MmeMemorySpace::SRAM, &f8_mme_err);
            if (up_tmpl.has_value()) {
                dn_tmpl = compile_fp8_mme_template(dn_key, false, ::ge::MmeMemorySpace::SRAM, &f8_mme_err);
            }
            if (!up_tmpl.has_value() || !dn_tmpl.has_value()) {
                if (rank == 0u) {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: FP8 MME template synthesis failed (%s); falling back to BF16\n",
                                 f8_mme_err.c_str());
                }
                use_fp8 = false;
                up_tmpl.reset();
                dn_tmpl.reset();
            }
        }
        if (!use_fp8 && owner.needs_fp8()) {
            if (rank == 0u) {
                std::fprintf(stderr,
                             "[WARN] compact_moe: a %u wide expert slice has no BF16 expand and the FP8 MME path is "
                             "not available; declining rows=%u\n",
                             inter, rows);
            }
            return nullptr;
        }
        if (!use_fp8) {
            up_tmpl = ::ge::synthesize_gaudi2_mme_template(up_key);
            dn_tmpl = ::ge::synthesize_gaudi2_mme_template(dn_key);
        }
        if (!up_tmpl.has_value() || !dn_tmpl.has_value()) {
            if (rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: failed to synthesize MME templates for M_exp=%u\n", m_exp);
            }
            return nullptr;
        }
        pi.use_fp8   = use_fp8;
        pi.tmpl_up   = std::move(*up_tmpl);
        pi.tmpl_down = std::move(*dn_tmpl);

        if (m_exp > 32u) {
            ::ge::MmeShapeKey uk32 = up_key; uk32.m = 32u;
            ::ge::MmeShapeKey dk32 = dn_key; dk32.m = 32u;
            auto u32 = use_fp8 ? compile_fp8_mme_template(uk32, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(uk32);
            auto d32 = use_fp8 ? compile_fp8_mme_template(dk32, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(dk32);
            if (u32.has_value() && d32.has_value()) {
                pi.tmpl_up32   = std::move(*u32);
                pi.tmpl_down32 = std::move(*d32);
                pi.has_ovf32   = true;
            }
        }
        if (m_exp > 64u) {
            ::ge::MmeShapeKey uk64 = up_key; uk64.m = 64u;
            ::ge::MmeShapeKey dk64 = dn_key; dk64.m = 64u;
            auto u64 = use_fp8 ? compile_fp8_mme_template(uk64, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(uk64);
            auto d64 = use_fp8 ? compile_fp8_mme_template(dk64, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(dk64);
            if (u64.has_value() && d64.has_value()) {
                pi.tmpl_up64   = std::move(*u64);
                pi.tmpl_down64 = std::move(*d64);
                pi.has_ovf64   = true;
            }
        }
        if (m_exp > 128u) {
            ::ge::MmeShapeKey uk128 = up_key; uk128.m = 128u;
            ::ge::MmeShapeKey dk128 = dn_key; dk128.m = 128u;
            auto u128 = use_fp8 ? compile_fp8_mme_template(uk128, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                : ::ge::synthesize_gaudi2_mme_template(uk128);
            auto d128 = use_fp8 ? compile_fp8_mme_template(dk128, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                : ::ge::synthesize_gaudi2_mme_template(dk128);
            if (u128.has_value() && d128.has_value()) {
                pi.tmpl_up128   = std::move(*u128);
                pi.tmpl_down128 = std::move(*d128);
                pi.has_ovf128   = true;
            }
        }

        // Optional Dual-MME (BANZ_DSV41_DUAL_MME=1): compile `single_engine_independent` templates
        // whenever `batch == 1 && N >= 64 && N % 64 == 0` (0 B HBM; supports BF16 and FP8 MME).
        if (dual_mme_on()) {
            if (dual_mme_shape_eligible(up_key)) {
                std::string derr;
                auto comb = compile_compact_mme_template(up_key, use_fp8, true, &derr);
                if (comb.has_value() && split_dual_mme_template(*comb, pi.tmpl_up_e0, pi.tmpl_up_e1)) {
                    pi.dual_up = true;
                } else if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: Dual-MME up compile skipped (%s)\n", derr.c_str());
                }
            }
            if (dual_mme_shape_eligible(dn_key)) {
                std::string derr;
                auto comb = compile_compact_mme_template(dn_key, use_fp8, true, &derr);
                if (comb.has_value() && split_dual_mme_template(*comb, pi.tmpl_down_e0, pi.tmpl_down_e1)) {
                    pi.dual_down = true;
                } else if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: Dual-MME down compile skipped (%s)\n", derr.c_str());
                }
            }
        }

        // Dynamic Tight-M bucket templates for M in {4, 8, 16, 32, 64, 128, 256} (single + Dual-MME, BF16 + FP8_143).
        // M=4 (bi == 0) is compiled when BANZ_DSV41_COMPACT_MOE_SMALL_M8=1 && rows <= 96, or in small-row Tight-M-only mode (rows <= m_exp).
        if (want_tight_m) {
            const bool allow_m4_bucket = (compact_moe_small_m8_on() && rows <= 96u) || tight_m_only_small;
            for (uint32_t bi = 0u; bi < kTightMBucketCount; ++bi) {
                const uint32_t m_b = kTightMBuckets[bi];
                if (m_b == 4u && !allow_m4_bucket) continue;
                const uint8_t  bit = static_cast<uint8_t>(1u << bi);
                ::ge::MmeShapeKey uk_b = up_key; uk_b.m = m_b;
                ::ge::MmeShapeKey dk_b = dn_key; dk_b.m = m_b;

                bool have_single = false;
                if (m_b == m_exp) {
                    pi.tight_up[bi]   = pi.tmpl_up;
                    pi.tight_down[bi] = pi.tmpl_down;
                    have_single       = true;
                } else if (m_b == 32u && pi.has_ovf32) {
                    pi.tight_up[bi]   = pi.tmpl_up32;
                    pi.tight_down[bi] = pi.tmpl_down32;
                    have_single       = true;
                } else if (m_b == 64u && pi.has_ovf64) {
                    pi.tight_up[bi]   = pi.tmpl_up64;
                    pi.tight_down[bi] = pi.tmpl_down64;
                    have_single       = true;
                } else if (m_b == 128u && pi.has_ovf128) {
                    pi.tight_up[bi]   = pi.tmpl_up128;
                    pi.tight_down[bi] = pi.tmpl_down128;
                    have_single       = true;
                } else {
                    auto ub = use_fp8 ? compile_fp8_mme_template(uk_b, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                      : ::ge::synthesize_gaudi2_mme_template(uk_b);
                    auto db = use_fp8 ? compile_fp8_mme_template(dk_b, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                      : ::ge::synthesize_gaudi2_mme_template(dk_b);
                    if (ub.has_value() && db.has_value()) {
                        pi.tight_up[bi]   = std::move(*ub);
                        pi.tight_down[bi] = std::move(*db);
                        have_single       = true;
                    }
                }
                if (!have_single) continue;
                pi.tight_up_fp[bi]   = compute_compact_mme_footprint(pi.tight_up[bi]);
                pi.tight_down_fp[bi] = compute_compact_mme_footprint(pi.tight_down[bi]);
                pi.tight_m_mask |= bit;

                if (dual_mme_on()) {
                    if (m_b == m_exp && pi.dual_up) {
                        pi.tight_up_e0[bi] = pi.tmpl_up_e0;
                        pi.tight_up_e1[bi] = pi.tmpl_up_e1;
                        pi.tight_up_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e0[bi]);
                        pi.tight_up_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e1[bi]);
                        pi.tight_dual_up |= bit;
                    } else if (dual_mme_shape_eligible(uk_b)) {
                        auto comb = compile_compact_mme_template(uk_b, use_fp8, true, nullptr);
                        if (comb.has_value() &&
                            split_dual_mme_template(*comb, pi.tight_up_e0[bi], pi.tight_up_e1[bi])) {
                            pi.tight_up_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e0[bi]);
                            pi.tight_up_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e1[bi]);
                            pi.tight_dual_up |= bit;
                        }
                    }
                    if (m_b == m_exp && pi.dual_down) {
                        pi.tight_down_e0[bi] = pi.tmpl_down_e0;
                        pi.tight_down_e1[bi] = pi.tmpl_down_e1;
                        pi.tight_down_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e0[bi]);
                        pi.tight_down_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e1[bi]);
                        pi.tight_dual_down |= bit;
                    } else if (dual_mme_shape_eligible(dk_b)) {
                        auto comb = compile_compact_mme_template(dk_b, use_fp8, true, nullptr);
                        if (comb.has_value() &&
                            split_dual_mme_template(*comb, pi.tight_down_e0[bi], pi.tight_down_e1[bi])) {
                            pi.tight_down_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e0[bi]);
                            pi.tight_down_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e1[bi]);
                            pi.tight_dual_down |= bit;
                        }
                    }
                }

                // Opt-in HBM-B FP8_143 MME templates for Hot-Expert HBM Cache (0 overhead when disabled/bypassed).
                if (use_fp8 && hot_fp8_cache.want_hot_fp8_for_tight_m(n_local)) {
                    auto uh = compile_fp8_mme_template(uk_b, false, ::ge::MmeMemorySpace::HBM, nullptr);
                    auto dh = compile_fp8_mme_template(dk_b, false, ::ge::MmeMemorySpace::HBM, nullptr);
                    if (uh.has_value() && dh.has_value()) {
                        pi.tight_up_hbm[bi]      = std::move(*uh);
                        pi.tight_down_hbm[bi]    = std::move(*dh);
                        pi.tight_up_hbm_fp[bi]   = compute_compact_mme_footprint(pi.tight_up_hbm[bi]);
                        pi.tight_down_hbm_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm[bi]);
                        pi.tight_hbm_mask |= bit;
                    }
                    if (dual_mme_on()) {
                        if (dual_mme_shape_eligible(uk_b)) {
                            auto comb = compile_fp8_mme_template(uk_b, true, ::ge::MmeMemorySpace::HBM, nullptr);
                            if (comb.has_value() &&
                                split_dual_mme_template(*comb, pi.tight_up_hbm_e0[bi], pi.tight_up_hbm_e1[bi])) {
                                pi.tight_up_hbm_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_hbm_e0[bi]);
                                pi.tight_up_hbm_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_hbm_e1[bi]);
                                pi.tight_dual_up_hbm |= bit;
                            }
                        }
                        if (dual_mme_shape_eligible(dk_b)) {
                            auto comb = compile_fp8_mme_template(dk_b, true, ::ge::MmeMemorySpace::HBM, nullptr);
                            if (comb.has_value() &&
                                split_dual_mme_template(*comb, pi.tight_down_hbm_e0[bi], pi.tight_down_hbm_e1[bi])) {
                                pi.tight_down_hbm_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm_e0[bi]);
                                pi.tight_down_hbm_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm_e1[bi]);
                                pi.tight_dual_down_hbm |= bit;
                            }
                        }
                    }
                }
            }
            pi.tight_m_ready = (pi.tight_m_mask != 0u);
            if (pi.tight_m_ready) {
                // Register compiled Tight-M MME templates with the Persistent Template ECB Wave-Loop cache
                // so delta-compacted wave templates always keep every M-varying descriptor dword patchable.
                if (compact_moe_use_arc_wave_for(rows)) {
                    auto reg_arr = [&](const std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount>& arr,
                                       uint8_t mask) {
                        const ::ge::MmeDescriptorTemplate* ptrs[kTightMBucketCount]{};
                        size_t n = 0u;
                        for (uint32_t bi = 0u; bi < kTightMBucketCount; ++bi) {
                            if ((mask & static_cast<uint8_t>(1u << bi)) != 0u) ptrs[n++] = &arr[bi];
                        }
                        if (n >= 2u) arc_wave_cache.register_tight_m_templates(ptrs, n);
                    };
                    reg_arr(pi.tight_up, pi.tight_m_mask);
                    reg_arr(pi.tight_down, pi.tight_m_mask);
                    reg_arr(pi.tight_up_e0, pi.tight_dual_up);
                    reg_arr(pi.tight_up_e1, pi.tight_dual_up);
                    reg_arr(pi.tight_down_e0, pi.tight_dual_down);
                    reg_arr(pi.tight_down_e1, pi.tight_dual_down);
                    if (pi.tight_hbm_mask != 0u) {
                        reg_arr(pi.tight_up_hbm, pi.tight_hbm_mask);
                        reg_arr(pi.tight_down_hbm, pi.tight_hbm_mask);
                        reg_arr(pi.tight_up_hbm_e0, pi.tight_dual_up_hbm);
                        reg_arr(pi.tight_up_hbm_e1, pi.tight_dual_up_hbm);
                        reg_arr(pi.tight_down_hbm_e0, pi.tight_dual_down_hbm);
                        reg_arr(pi.tight_down_hbm_e1, pi.tight_dual_down_hbm);
                    }
                }
                const size_t max_ops   = size_t(n_local) * 7u + 32u;
                const size_t pool_need = size_t(n_local) * 4u + 32u;
                if (h_tm_ops.capacity() < max_ops) h_tm_ops.reserve(max_ops);
                if (h_tm_tpc_pool.capacity() < pool_need) h_tm_tpc_pool.reserve(pool_need);
                // Pre-warm pooled TPC vector handles once so steady-state & first-step chain assembly never mallocs
                // (pair/dual unpacks use 9 tensors; reserving 10/14 prevents first-use vector growth).
                const size_t prewarm = std::min<size_t>(pool_need, 384u);
                while (h_tm_tpc_pool.size() < prewarm) {
                    h_tm_tpc_pool.emplace_back();
                    PooledTpcVecs& pv = h_tm_tpc_pool.back();
                    pv.tensors.reserve(10u);
                    pv.srfs.reserve(14u);
                }
                if (h_tm_hot_gis.capacity() < n_local + 16u) h_tm_hot_gis.reserve(n_local + 16u);
                if (h_tm_hot_slots.capacity() < n_local + 16u) h_tm_hot_slots.reserve(n_local + 16u);
                if (h_tm_cold_gis.capacity() < n_local + 16u) h_tm_cold_gis.reserve(n_local + 16u);
                if (h_tm_counts.capacity() < n_local + 16u) h_tm_counts.reserve(n_local + 16u);
                if (h_tm_write_cur.capacity() < n_local + 16u) h_tm_write_cur.reserve(n_local + 16u);
                if (h_tm_bkt_exp.capacity() < cap) h_tm_bkt_exp.reserve(cap);
                if (h_tm_rs_runs.capacity() < 32u) h_tm_rs_runs.reserve(32u);
                if (h_tm_plan.groups.capacity() < n_local + 16u) h_tm_plan.groups.reserve(n_local + 16u);
                if (h_tm_plan.chunks.capacity() < n_local * 2u + 32u) h_tm_plan.chunks.reserve(n_local * 2u + 32u);
            }
        }

        if (tight_m_only_small && !pi.tight_m_ready) {
            free_plan_chains(dev, pi);
            return nullptr;
        }

        const auto& aplan = d.activation_plan();
        const ::ge::ChainBuildOptions chain_opts = default_chain_opts();
        const std::optional<::ge::SramWindow> sram_win = dev.query_sram_window();

        for (int32_t lid : lids) {
            const std::string pfx = "L" + std::to_string(lid) + ".";
            const act::PlannedBuffer* b_in   = aplan.find(pfx + "ffn_in_q8");
            const act::PlannedBuffer* b_ids  = aplan.find(pfx + "topk_ids");
            const act::PlannedBuffer* b_tw   = aplan.find(pfx + "topk_w");
            const act::PlannedBuffer* b_rw   = aplan.find(pfx + "route_w");
            const act::PlannedBuffer* b_sr   = aplan.find(pfx + "slot_row");
            const act::PlannedBuffer* b_gu   = aplan.find(pfx + "moe_gu");
            const act::PlannedBuffer* b_act  = aplan.find(pfx + "moe_act");
            const act::PlannedBuffer* b_rout = aplan.find(pfx + "moe_rout");
            if (!b_in || !b_ids || !b_tw || !b_rw || !b_sr || !b_gu || !b_act || !b_rout) continue;
            if (b_rw->bytes < uint64_t(cap) * sizeof(float)) continue;
            if (b_sr->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_ids->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_tw->bytes < uint64_t(rows) * top_k * sizeof(float)) continue;
            if (b_act->bytes < need_act_bytes || b_rout->bytes < need_rt_bytes) continue;

            const uint64_t gu_va   = arena + b_gu->offset;
            const uint64_t gu_end  = gu_va + b_gu->bytes;
            const uint64_t act_va  = arena + b_act->offset;
            const uint64_t rout_va = arena + b_rout->offset;

            // Place scratch inside the unused tail of moe_gu without overlapping compact moe_gu or moe_rout.
            // If a small decode bucket (e.g. rows=24 at M_exp=8) has moe_gu slightly smaller than
            // need_gu + total_scratch, fall back cleanly to the shared HBM tail_scratch_alloc.
            uint64_t scr_base = detail::align_up_256(gu_va + need_gu_bytes + 4096ULL);
            if (ranges_overlap(scr_base, scr_base + total_scratch, rout_va, rout_va + need_rt_bytes)) {
                scr_base = detail::align_up_256(rout_va + need_rt_bytes + 4096ULL);
            }
            bool use_ext_scratch = false;
            if (scr_base < gu_va + need_gu_bytes || scr_base + total_scratch > gu_end) {
                if (b_gu->bytes >= need_gu_bytes &&
                    ensure_tail_scratch(dev, total_scratch, &pi, &warn_err)) {
                    scr_base        = tail_scratch_alloc.dev_va;
                    use_ext_scratch = true;
                    pi.uses_tail_scratch = true;
                } else {
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] compact_moe: L%d scratch does not fit in moe_gu tail (%s)\n",
                                     lid, warn_err.c_str());
                    }
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }
            if ((!use_ext_scratch &&
                 ranges_overlap(scr_base, scr_base + total_scratch, act_va, act_va + need_act_bytes)) ||
                ranges_overlap(gu_va, gu_va + need_gu_bytes, act_va, act_va + need_act_bytes)) {
                free_plan_chains(dev, pi);
                return nullptr;
            }

            CompactMoeLayerPlan lp{};
            lp.layer_idx    = lid;
            lp.rows         = rows;
            lp.hidden       = hidden;
            lp.inter        = inter;
            lp.top_k        = top_k;
            lp.n_local      = n_local;
            lp.m_exp        = m_exp;
            lp.cap          = cap;
            const uint32_t rout_cap_rows = static_cast<uint32_t>(b_rout->bytes / h_row_bytes);
            lp.max_ovf      = (rout_cap_rows > cap) ? std::min<uint32_t>(max_ovf, rout_cap_rows - cap) : 0u;
            lp.ffn_in_q8_va = arena + b_in->offset;
            lp.topk_ids_va  = arena + b_ids->offset;
            lp.topk_w_va    = arena + b_tw->offset;
            lp.route_w_va   = arena + b_rw->offset;
            lp.slot_row_va  = arena + b_sr->offset;
            lp.moe_gu_va    = gu_va;
            lp.moe_act_va   = act_va;
            lp.moe_rout_va  = rout_va;

            uint64_t cur = scr_base;
            lp.x_bkt_va    = cur; cur += x_bkt_bytes;
            lp.ovf_x_va    = cur; cur += ovf_x_bytes;
            lp.ovf_gu_va   = cur; cur += ovf_gu_bytes;
            lp.ovf_act_va  = cur; cur += ovf_act_bytes;
            lp.bkt_tok_va  = cur; cur += bkt_tok_bytes;
            lp.ovf_tok_va  = cur; cur += ovf_tok_bytes;
            lp.ovf_w_va    = cur; cur += ovf_w_bytes;
            lp.dummy_sc_va = cur;

            if (use_fp8) {
                uint64_t fcur = fp8_act_alloc.dev_va;
                // x_f8 and act_f8 are strictly disjoint in time across the SwiGLU barrier.
                lp.x_f8_va          = fcur;
                lp.act_f8_va        = fcur; fcur += fp8_x_bytes;
                lp.x_row_scale_va   = fcur; fcur += fp8_rs_bytes;
                lp.act_row_scale_va = fcur; fcur += fp8_rs_bytes;
                lp.ovf_x_f8_va      = fcur; fcur += fp8_ovf_x_bytes;
                lp.ovf_act_f8_va    = fcur; fcur += fp8_ovf_act_bytes;
                lp.ovf_row_scale_va = fcur;
            }

            lp.up_expands.resize(2u * n_local);
            lp.up_bank_vas.assign(2u * n_local, 0ULL);
            lp.down_expands.resize(n_local);
            lp.down_bank_vas.assign(n_local, 0ULL);

            const LayerRecs& lr = by_layer.at(lid);

            // Collect up/down SRAM bank VAs and per-tile expand launches first so Tight-M slot caches
            // and lazy fixed-bucket Dual-MME chain decisions work without allocating dead chain_slab entries.
            uint32_t up_mme_cnt = 0u;
            bool ok = true;
            for (const OpDispatchRecord* rec : lr.up) {
                if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.up_bank_vas[ti] = wit->second;
                    ++up_mme_cnt;
                }
            }
            if (!ok || up_mme_cnt != 2u * n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }
            if (use_fp8) {
                const auto& ple = parsed_fp8.at(lid);
                for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                    const uint32_t l     = ti / 2u;
                    const bool     is_w3 = (ti & 1u) != 0u;
                    const uint64_t cc_va = is_w3 ? fp8_scales.w3_code_va(lid, l) : fp8_scales.w1_code_va(lid, l);
                    const uint64_t cs_va = is_w3 ? fp8_scales.w3_scale_va(lid, l) : fp8_scales.w1_scale_va(lid, l);
                    lp.up_expands[ti].push_back(make_fp8_unpack_sram_params(
                        fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                        ple.up[ti].packed_va, ple.up[ti].scale_va, lp.up_bank_vas[ti], cc_va, cs_va,
                        hidden, inter, ple.up[ti].is_swz));
                }
            } else {
                for (const OpDispatchRecord* rec : lr.up) {
                    if (rec->op_kind != StepOpKind::TPC) continue;
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    params.kernel_text_hbm_va = slot->hbm_va;
                    params.small_vlm          = slot->image.small_vlm;
                    params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.up_expands[ti].push_back(params);
                }
                if (!ok) {
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }

            uint32_t dn_mme_cnt = 0u;
            for (const OpDispatchRecord* rec : lr.down) {
                if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.down_bank_vas[ti] = wit->second;
                    ++dn_mme_cnt;
                }
            }
            if (!ok || dn_mme_cnt != n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }
            if (use_fp8) {
                const auto& ple = parsed_fp8.at(lid);
                for (uint32_t ti = 0u; ti < n_local; ++ti) {
                    lp.down_expands[ti].push_back(make_fp8_unpack_sram_params(
                        fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                        ple.down[ti].packed_va, ple.down[ti].scale_va, lp.down_bank_vas[ti],
                        fp8_scales.w2_code_va(lid, ti), fp8_scales.w2_scale_va(lid, ti),
                        inter, hidden, ple.down[ti].is_swz));
                }
            } else {
                for (const OpDispatchRecord* rec : lr.down) {
                    if (rec->op_kind != StepOpKind::TPC) continue;
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    params.kernel_text_hbm_va = slot->hbm_va;
                    params.small_vlm          = slot->image.small_vlm;
                    params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.down_expands[ti].push_back(params);
                }
                if (!ok) {
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }

            const bool can_dual_up = pi.dual_up && n_local >= 1u &&
                                     lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                                     lp.up_bank_vas[0] != lp.up_bank_vas[1];
            const bool can_dual_dn = pi.dual_down && n_local >= 2u &&
                                     lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                                     lp.down_bank_vas[0] != lp.down_bank_vas[1];

            // Pre-cache remapped SRAM-slot expand params for Tight-M hot path (zero per-layer VA remap).
            if (pi.tight_m_ready) {
                if (lp.up_bank_vas.size() >= 2u && lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                    lp.up_bank_vas[0] != lp.up_bank_vas[1]) {
                    const uint64_t b0 = lp.up_bank_vas[0];
                    const uint64_t b1 = lp.up_bank_vas[1];
                    const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
                    lp.up_quad_tile_bytes = fp8_tile_bytes;
                    lp.has_up_slot0       = true;
                    lp.up_expands_slot0.resize(2u * n_local);
                    bool all_up_single = true;
                    for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                        const uint64_t dst_va = ((ti & 1u) != 0u) ? b1 : b0;
                        lp.up_expands_slot0[ti].reserve(lp.up_expands[ti].size());
                        for (const auto& ep : lp.up_expands[ti]) {
                            lp.up_expands_slot0[ti].push_back(remap_tpc_sram_dst(ep, lp.up_bank_vas[ti], dst_va));
                        }
                        if (lp.up_expands_slot0[ti].size() != 1u) all_up_single = false;
                    }
                    if (all_up_single) {
                        lp.has_up_fast_slot0 = true;
                        lp.up_fast_slot0.resize(2u * n_local);
                        for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                            lp.up_fast_slot0[ti] = lp.up_expands_slot0[ti][0];
                        }
                    }
                    if (use_fp8 && bank_gap >= 2ULL * fp8_tile_bytes) {
                        lp.has_up_slot1 = true;
                        pi.quad_up      = pi.quad_up || can_dual_up;
                        lp.up_expands_slot1.resize(2u * n_local);
                        for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                            const uint64_t dst_va = ((ti & 1u) != 0u) ? (b1 + fp8_tile_bytes) : (b0 + fp8_tile_bytes);
                            lp.up_expands_slot1[ti].reserve(lp.up_expands[ti].size());
                            for (const auto& ep : lp.up_expands[ti]) {
                                lp.up_expands_slot1[ti].push_back(remap_tpc_sram_dst(ep, lp.up_bank_vas[ti], dst_va));
                            }
                        }
                        if (all_up_single) {
                            lp.has_up_fast_slot1 = true;
                            lp.up_fast_slot1.resize(2u * n_local);
                            for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                                lp.up_fast_slot1[ti] = lp.up_expands_slot1[ti][0];
                            }
                        }
                    }
                    if (use_fp8) {
                        const auto& ple = parsed_fp8.at(lid);
                        bool all_swz = (ple.up.size() >= 2u * n_local);
                        bool all_lin = (ple.up.size() >= 2u * n_local);
                        for (uint32_t e = 0u; e < n_local && (all_swz || all_lin); ++e) {
                            if (!ple.up[2u * e].is_swz || !ple.up[2u * e + 1u].is_swz) all_swz = false;
                            if (ple.up[2u * e].is_swz || ple.up[2u * e + 1u].is_swz) all_lin = false;
                        }
                        if (all_swz || (fp8_scales.unpack_is_fast_linear && all_lin)) {
                            lp.has_up_dual_slot0 = true;
                            lp.up_dual_fast_slot0.reserve(n_local);
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                const uint32_t t1 = 2u * e, t3 = t1 + 1u;
                                lp.up_dual_fast_slot0.push_back(make_fp8_unpack_sram_dual_w13_params(
                                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                                    ple.up[t1].packed_va, ple.up[t1].scale_va, b0, fp8_scales.w1_code_va(lid, e),
                                    fp8_scales.w1_scale_va(lid, e),
                                    ple.up[t3].packed_va, ple.up[t3].scale_va, b1, fp8_scales.w3_code_va(lid, e),
                                    hidden, inter));
                            }
                            if (lp.has_up_slot1) {
                                lp.has_up_dual_slot1 = true;
                                lp.up_dual_fast_slot1.reserve(n_local);
                                for (uint32_t e = 0u; e < n_local; ++e) {
                                    ::ge::TpcLaunchParams p = lp.up_dual_fast_slot0[e];
                                    const uint64_t va0 = b0 + fp8_tile_bytes;
                                    const uint64_t va1 = b1 + fp8_tile_bytes;
                                    p.tensors[2].base_addr_low  = static_cast<uint32_t>(va0 & 0xFFFFFFFFULL);
                                    p.tensors[2].base_addr_high = static_cast<uint32_t>(va0 >> 32u);
                                    p.tensors[7].base_addr_low  = static_cast<uint32_t>(va1 & 0xFFFFFFFFULL);
                                    p.tensors[7].base_addr_high = static_cast<uint32_t>(va1 >> 32u);
                                    lp.up_dual_fast_slot1.push_back(std::move(p));
                                }
                            }
                            if (lp.has_up_slot1 && fp8_tile_bytes == uint64_t(hidden) * uint64_t(inter)) {
                                const uint64_t w_stride  = uint64_t(hidden / 2u) * uint64_t(inter);
                                const uint64_t sc_stride = uint64_t(hidden / 32u) * uint64_t(inter);
                                lp.up_pair_src.resize(n_local);
                                bool any_up_contig = false;
                                for (uint32_t e = 0u; e < n_local; ++e) {
                                    const uint32_t t1 = 2u * e, t3 = t1 + 1u;
                                    const uint64_t c1 = fp8_scales.w1_code_va(lid, e);
                                    const uint64_t c3 = fp8_scales.w3_code_va(lid, e);
                                    if (ple.up[t3].packed_va == ple.up[t1].packed_va + w_stride &&
                                        ple.up[t3].scale_va == ple.up[t1].scale_va + sc_stride &&
                                        c3 == c1 + uint64_t(inter)) {
                                        lp.up_pair_src[e] = CompactMoeLayerPlan::PairUnpackSrc{
                                            ple.up[t1].packed_va, ple.up[t1].scale_va, c1,
                                            fp8_scales.w1_scale_va(lid, e), true};
                                        any_up_contig = true;
                                    }
                                }
                                if (any_up_contig && n_local > 0u) {
                                    lp.up_pair_tmpl = make_fp8_unpack_sram_dual_w13_params(
                                        fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                                        ple.up[0].packed_va, ple.up[0].scale_va, b0, fp8_scales.w1_code_va(lid, 0u),
                                        fp8_scales.w1_scale_va(lid, 0u),
                                        ple.up[0].packed_va, ple.up[0].scale_va, b1, fp8_scales.w1_code_va(lid, 0u),
                                        hidden, 2u * inter);
                                    lp.has_up_pair_tmpl = (lp.up_pair_tmpl.tensors.size() == 9u);
                                }
                            }
                        }
                    }
                }
                if (lp.down_bank_vas.size() >= 2u && lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                    lp.down_bank_vas[0] != lp.down_bank_vas[1]) {
                    const uint64_t b0 = lp.down_bank_vas[0];
                    const uint64_t b1 = lp.down_bank_vas[1];
                    const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(inter) * uint64_t(hidden));
                    lp.dn_quad_tile_bytes = fp8_tile_bytes;
                    const bool has_q = use_fp8 && bank_gap >= 2ULL * fp8_tile_bytes;
                    lp.has_dn_base_slots = true;
                    lp.has_dn_quad_slots = has_q;
                    if (has_q && can_dual_dn) pi.quad_down = true;
                    const uint64_t dslots[4] = {
                        b0, b1,
                        has_q ? (b0 + fp8_tile_bytes) : b0,
                        has_q ? (b1 + fp8_tile_bytes) : b1,
                    };
                    const uint32_t n_slot_cnt = has_q ? 4u : 2u;
                    bool all_dn_single = true;
                    for (uint32_t s = 0u; s < n_slot_cnt; ++s) {
                        lp.down_expands_slot[s].resize(n_local);
                        for (uint32_t e = 0u; e < n_local; ++e) {
                            lp.down_expands_slot[s][e].reserve(lp.down_expands[e].size());
                            for (const auto& ep : lp.down_expands[e]) {
                                lp.down_expands_slot[s][e].push_back(remap_tpc_sram_dst(ep, lp.down_bank_vas[e], dslots[s]));
                            }
                            if (lp.down_expands_slot[s][e].size() != 1u) all_dn_single = false;
                        }
                    }
                    if (all_dn_single) {
                        lp.has_dn_fast_base = true;
                        lp.has_dn_fast_quad = has_q;
                        for (uint32_t s = 0u; s < n_slot_cnt; ++s) {
                            lp.down_fast_slot[s].resize(n_local);
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                lp.down_fast_slot[s][e] = lp.down_expands_slot[s][e][0];
                            }
                        }
                    }
                    if (use_fp8) {
                        const auto& ple = parsed_fp8.at(lid);
                        if (ple.down.size() >= n_local) {
                            lp.dn_pair_src.resize(n_local);
                            bool any_dn_dual = false;
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                if (ple.down[e].is_swz || fp8_scales.unpack_is_fast_linear) {
                                    lp.dn_pair_src[e] = CompactMoeLayerPlan::PairUnpackSrc{
                                        ple.down[e].packed_va, ple.down[e].scale_va,
                                        fp8_scales.w2_code_va(lid, e), fp8_scales.w2_scale_va(lid, e), true};
                                    any_dn_dual = true;
                                }
                            }
                            if (any_dn_dual && n_local > 0u) {
                                lp.dn_pair_tmpl = make_fp8_unpack_sram_dual_w13_params(
                                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                                    ple.down[0].packed_va, ple.down[0].scale_va, b0, fp8_scales.w2_code_va(lid, 0u),
                                    fp8_scales.w2_scale_va(lid, 0u),
                                    ple.down[0].packed_va, ple.down[0].scale_va, b1, fp8_scales.w2_code_va(lid, 0u),
                                    inter, hidden);
                                lp.has_dn_pair_tmpl = (lp.dn_pair_tmpl.tensors.size() == 9u);
                            }
                        }
                    }
                }
                // Allocate ping-pong SRAM activation tiles (`gu_sram[2]`, `act_f8_sram[2]`) strictly above
                // the 45 MiB Quad-SRAM weight banks for single-loop 3-OP SRAM pipelined MoE (`RMW3OP`).
                if (use_fp8 && lp.has_up_slot1 && lp.has_dn_quad_slots &&
                    lp.up_bank_vas.size() >= 2u && lp.down_bank_vas.size() >= 2u &&
                    lp.up_bank_vas[0] == lp.down_bank_vas[0] &&
                    lp.up_bank_vas[1] == lp.down_bank_vas[1] &&
                    lp.up_quad_tile_bytes == lp.dn_quad_tile_bytes &&
                    lp.up_quad_tile_bytes != 0ULL &&
                    sram_win.has_value() && sram_win->valid()) {
                    const uint64_t b0      = lp.up_bank_vas[0];
                    const uint64_t b1      = lp.up_bank_vas[1];
                    const uint64_t tile_b  = lp.up_quad_tile_bytes;
                    const uint64_t bank_lo = std::min(b0, b1);
                    const uint64_t bank_hi = std::max(b0, b1);
                    const uint64_t sram_lo = sram_win->base;
                    const uint64_t sram_hi = sram_win->base + sram_win->bytes;
                    if (bank_lo >= sram_lo && bank_hi >= bank_lo + 2ULL * tile_b &&
                        bank_hi + 2ULL * tile_b <= sram_hi) {
                        const uint64_t act_base = detail::align_up_256(bank_hi + 2ULL * tile_b);
                        const uint64_t avail    = (sram_hi > act_base) ? (sram_hi - act_base) : 0ULL;
                        static constexpr uint32_t kRmwMChoices[4] = {64u, 32u, 16u, 8u};
                        for (uint32_t cand_m : kRmwMChoices) {
                            const uint64_t gu_b  = detail::align_up_256(uint64_t(cand_m) * uint64_t(2u * inter) * 2ULL);
                            const uint64_t act_b = detail::align_up_256(uint64_t(cand_m) * uint64_t(inter));
                            const uint64_t need  = 2ULL * gu_b + 2ULL * act_b;
                            if (need <= avail) {
                                lp.rmw_sram_ready        = true;
                                lp.rmw_max_m             = cand_m;
                                lp.rmw_gu_sram_va[0]     = act_base;
                                lp.rmw_gu_sram_va[1]     = act_base + gu_b;
                                lp.rmw_act_f8_sram_va[0] = act_base + 2ULL * gu_b;
                                lp.rmw_act_f8_sram_va[1] = act_base + 2ULL * gu_b + act_b;
                                pi.rmw_sram_ready        = true;
                                pi.rmw_max_m             = (pi.rmw_max_m == 0u) ? cand_m : std::min(pi.rmw_max_m, cand_m);
                                break;
                            }
                        }
                    }
                }
            }

            // Defer fixed-bucket `lp.chain` preparation when Tight-M is active (saves ~65-80 MiB of
            // chain_slab HBM per bucket; built lazily on-demand if a layer ever overflows `lp.cap`).
            const bool defer_fixed_chain = tight_m_only_small ||
                                           (pi.tight_m_ready && compact_moe_lazy_fixed_chain_on() &&
                                            can_dual_up && can_dual_dn);
            if (defer_fixed_chain) {
                pi.lazy_fixed_chain = true;
            } else {
                std::vector<::ge::ChainOpSpec> ops;
                ops.reserve(lr.up.size() + lr.down.size() + (use_fp8 ? (2u * n_local + 4u) : 2u));
                uint8_t prev_group = 0xFFu;
                bool seen_mme = false;
                ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;

                auto push_tpc_raw = [&](const ::ge::TpcLaunchParams& params, ::ge::ChainBarrierMode w, bool same) {
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupTpc;
                    if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                    cop.wait_before = w;
                    if (same) {
                        cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                    } else {
                        group_wait = w;
                    }
                    cop.tpc = params;
                    ops.push_back(std::move(cop));
                    prev_group = ::ge::kScalGroupTpc;
                };

                auto push_mme_raw = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                        ::ge::ChainBarrierMode w, bool same) {
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupMme;
                    cop.wait_before  = w;
                    if (same) {
                        cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                    } else {
                        group_wait = w;
                    }
                    cop.mme_tmpl   = tmpl;
                    cop.mme_addr_a = a;
                    cop.mme_addr_b = b;
                    cop.mme_addr_c = c;
                    stamp_compact_mme_footprint(cop);
                    ops.push_back(std::move(cop));
                    prev_group = ::ge::kScalGroupMme;
                    seen_mme   = true;
                };

                auto push_tpc = [&](const ::ge::TpcLaunchParams& params, TilePipe pipe, uint8_t bank) {
                    bool same = false;
                    ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_group, group_wait, same);
                    push_tpc_raw(params, w, same);
                };

                auto push_mme = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                    TilePipe pipe, uint8_t bank) {
                    bool same = false;
                    ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_group, group_wait, same);
                    push_mme_raw(tmpl, a, b, c, w, same);
                };

                auto emit_dual_phase = [&](uint32_t n_tiles,
                                           const std::vector<std::vector<::ge::TpcLaunchParams>>& expands,
                                           const std::vector<uint64_t>& bank_vas,
                                           const ::ge::MmeDescriptorTemplate& tmpl_e0,
                                           const ::ge::MmeDescriptorTemplate& tmpl_e1,
                                           const ::ge::MmeDescriptorTemplate& tmpl_fallback,
                                           uint32_t k_dim,
                                           uint32_t n_dim,
                                           const auto& a_va_of,
                                           const auto& c_va_of,
                                           bool& out_quad) {
                    const uint64_t b0 = bank_vas[0];
                    const uint64_t b1 = bank_vas[1];
                    const uint32_t n_pairs = n_tiles / 2u;
                    const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(k_dim) * uint64_t(n_dim));
                    const bool use_quad = use_fp8 && n_pairs >= 2u && bank_gap >= 2ULL * fp8_tile_bytes;
                    out_quad = use_quad;
                    const uint64_t slots[4] = {
                        b0,
                        b1,
                        use_quad ? (b0 + fp8_tile_bytes) : b0,
                        use_quad ? (b1 + fp8_tile_bytes) : b1,
                    };
                    auto emit_exp_tile = [&](uint32_t ti, uint64_t dst_slot, ::ge::ChainBarrierMode w, bool first_same) {
                        const auto& exps = expands[ti];
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            push_tpc_raw(remap_tpc_sram_dst(exps[j], bank_vas[ti], dst_slot),
                                         w, (j == 0u) ? first_same : true);
                        }
                    };
                    const auto entry_w = (prev_group == ::ge::kScalGroupTpc)
                                             ? ::ge::ChainBarrierMode::kWaitTpc
                                             : (prev_group == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                                  : ::ge::ChainBarrierMode::kNone);
                    if (use_quad) {
                        // 4-slot FP8 triple-concurrency pipeline: 24 TPCs unpack pair p+1 into the alternate
                        // SRAM half-banks while MME Pair 0 and MME Pair 1 run pair p concurrently.
                        emit_exp_tile(0u, slots[0], entry_w, false);
                        emit_exp_tile(1u, slots[1], entry_w, true);
                        for (uint32_t p = 0u; p < n_pairs; ++p) {
                            const uint32_t cur_grp = (p & 1u) * 2u;
                            const uint32_t nxt_grp = ((p + 1u) & 1u) * 2u;
                            const uint32_t t0 = 2u * p;
                            const uint32_t t1 = 2u * p + 1u;
                            if (p + 1u < n_pairs) {
                                const auto exp_w = (p == 0u) ? ::ge::ChainBarrierMode::kNone
                                                             : ::ge::ChainBarrierMode::kWaitMme;
                                emit_exp_tile(2u * (p + 1u),      slots[nxt_grp],      exp_w, false);
                                emit_exp_tile(2u * (p + 1u) + 1u, slots[nxt_grp + 1u], exp_w, true);
                                push_mme_raw(&tmpl_e0, a_va_of(t0), slots[cur_grp],      c_va_of(t0),
                                             ::ge::ChainBarrierMode::kWaitTpc, true);
                                push_mme_raw(&tmpl_e1, a_va_of(t1), slots[cur_grp + 1u], c_va_of(t1),
                                             ::ge::ChainBarrierMode::kWaitTpc, true);
                            } else {
                                push_mme_raw(&tmpl_e0, a_va_of(t0), slots[cur_grp],      c_va_of(t0),
                                             ::ge::ChainBarrierMode::kWaitTpc, false);
                                push_mme_raw(&tmpl_e1, a_va_of(t1), slots[cur_grp + 1u], c_va_of(t1),
                                             ::ge::ChainBarrierMode::kWaitTpc, true);
                            }
                        }
                    } else {
                        for (uint32_t p = 0u; p < n_pairs; ++p) {
                            const uint32_t t0 = 2u * p;
                            const uint32_t t1 = 2u * p + 1u;
                            const auto exp_w = (p == 0u) ? entry_w : ::ge::ChainBarrierMode::kWaitMme;
                            emit_exp_tile(t0, slots[0], exp_w, false);
                            emit_exp_tile(t1, slots[1], exp_w, true);
                            push_mme_raw(&tmpl_e0, a_va_of(t0), slots[0], c_va_of(t0),
                                         ::ge::ChainBarrierMode::kWaitTpc, false);
                            push_mme_raw(&tmpl_e1, a_va_of(t1), slots[1], c_va_of(t1),
                                         ::ge::ChainBarrierMode::kWaitTpc, true);
                        }
                    }
                    if ((n_tiles & 1u) != 0u) {
                        const uint32_t tl = n_tiles - 1u;
                        emit_exp_tile(tl, slots[0], ::ge::ChainBarrierMode::kWaitMme, false);
                        push_mme_raw(&tmpl_fallback, a_va_of(tl), slots[0], c_va_of(tl),
                                     ::ge::ChainBarrierMode::kWaitTpc, false);
                    }
                };

                // 1. Gather active tokens into fixed-bucket x_bkt [H, L * m_exp] (or fused BF16->FP8_143).
                const bool use_fused_gat_f8 = use_fp8 && compact_moe_fused_gather_f8_on() &&
                                              gather_va != 0ULL && (hidden & 255u) == 0u && hidden <= 6144u;
                if (use_fused_gat_f8) {
                    ::ge::TpcLaunchParams fg_p{};
                    fill_fused_gather_f8_params_into(fg_p, lp.ffn_in_q8_va, rows, lp.bkt_tok_va,
                                                     lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, hidden, cap);
                    push_tpc(fg_p, TilePipe::kOff, 0u);
                } else {
                    push_tpc(make_gather_params(lp.ffn_in_q8_va, rows, lp.bkt_tok_va, lp.x_bkt_va, lp.dummy_sc_va, hidden, cap),
                             TilePipe::kOff, 0u);

                    // 1b. In FP8 MME mode, quantize gathered x_bkt BF16 -> x_f8 FP8_143 + x_row_scale.
                    if (use_fp8) {
                        push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                                              lp.x_bkt_va, lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va,
                                                              hidden, cap),
                                 TilePipe::kOff, 0u);
                    }
                }

                // 2. Schedule dsv4_moe_up (w1 and w3) with M_exp rows per expert.
                auto up_a_va = [&](uint32_t ti) noexcept -> uint64_t {
                    const uint32_t l = ti / 2u;
                    return use_fp8 ? (lp.x_f8_va + uint64_t(l) * m_exp * hidden)
                                   : (lp.x_bkt_va + uint64_t(l) * m_exp * h_row_bytes);
                };
                auto up_c_va = [&](uint32_t ti) noexcept -> uint64_t {
                    const uint32_t l     = ti / 2u;
                    const bool     is_w3 = (ti & 1u) != 0u;
                    return lp.moe_gu_va + uint64_t(l) * m_exp * up_row_bytes +
                           (is_w3 ? uint64_t(inter) * 2ULL : 0ULL);
                };
                if (can_dual_up) {
                    bool q_up = false;
                    emit_dual_phase(2u * n_local, lp.up_expands, lp.up_bank_vas,
                                    pi.tmpl_up_e0, pi.tmpl_up_e1, pi.tmpl_up,
                                    hidden, inter, up_a_va, up_c_va, q_up);
                    pi.quad_up = pi.quad_up || q_up;
                } else {
                    std::vector<size_t> exp_cursor(2u * n_local, 0u);
                    for (const OpDispatchRecord* rec : lr.up) {
                        if (rec->op_kind == StepOpKind::TPC) {
                            uint32_t ti = 0u;
                            if (!parse_expand_tile_index(rec->op_name, ti) || ti >= 2u * n_local ||
                                exp_cursor[ti] >= lp.up_expands[ti].size()) { ok = false; break; }
                            push_tpc(lp.up_expands[ti][exp_cursor[ti]++], rec->tile_pipe, rec->tile_bank);
                        } else if (rec->op_kind == StepOpKind::MME) {
                            uint32_t ti = 0u;
                            if (!parse_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                            push_mme(&pi.tmpl_up, up_a_va(ti), lp.up_bank_vas[ti], up_c_va(ti),
                                     rec->tile_pipe, rec->tile_bank);
                        }
                    }
                    if (!ok) {
                        free_plan_chains(dev, pi);
                        return nullptr;
                    }
                }

                // 2b+3+3b. In FP8 MME mode, fuse Up-Rescale + SwiGLU+Q32 + FP8_143 row quant into 1 pass.
                const bool use_fused_mid_fb = use_fp8 && compact_moe_fused_mid_on() && gather_va != 0ULL &&
                                              (inter & 255u) == 0u && inter <= 6144u &&
                                              lp.act_row_scale_va >= lp.x_row_scale_va &&
                                              ((lp.act_row_scale_va - lp.x_row_scale_va) & 3ULL) == 0ULL;
                if (use_fused_mid_fb) {
                    ::ge::TpcLaunchParams fm_p{};
                    fill_fused_up_swiglu_q32_f8_params_into(
                        fm_p, gather_va, gather_hash, gather_small_vlm,
                        lp.moe_gu_va, fp8_scales.up_scale_va(lid, 0u),
                        static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float)), n_local,
                        lp.dummy_sc_va, lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va,
                        lp.route_w_va, inter, cap, m_exp, /*mode6_flags=*/2u, banz::kG2DefaultTpcCores);
                    push_tpc_raw(fm_p, ::ge::ChainBarrierMode::kWaitMme, false);
                } else {
                    if (use_fp8) {
                        push_tpc_raw(make_f8_post_mme_rescale_batched_params(
                                         fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                         lp.moe_gu_va, lp.moe_gu_va, lp.x_row_scale_va, fp8_scales.up_scale_va(lid, 0u),
                                         static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float)),
                                         2u * inter, m_exp, n_local, false),
                                     ::ge::ChainBarrierMode::kWaitMme, false);
                    }

                    // 3. Compact SwiGLU over L * m_exp rows (waits for up MMEs in BF16 or up rescales in FP8).
                    push_tpc(make_swiglu_params(*swiglu_slot, lp.moe_gu_va, lp.route_w_va, lp.moe_act_va, inter, cap),
                             TilePipe::kOff, 0u);

                    // 3b. In FP8 MME mode, quantize SwiGLU moe_act BF16 -> act_f8 FP8_143 + act_row_scale.
                    if (use_fp8) {
                        push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                                              lp.moe_act_va, lp.act_f8_va, lp.act_row_scale_va, lp.dummy_sc_va,
                                                              inter, cap),
                                 TilePipe::kOff, 0u);
                    }
                }

                // 4. Schedule dsv4_moe_down (w2) with M_exp rows per expert.
                auto dn_a_va = [&](uint32_t ti) noexcept -> uint64_t {
                    return use_fp8 ? (lp.act_f8_va + uint64_t(ti) * m_exp * inter)
                                   : (lp.moe_act_va + uint64_t(ti) * m_exp * act_row_bytes);
                };
                auto dn_c_va = [&](uint32_t ti) noexcept -> uint64_t {
                    return lp.moe_rout_va + uint64_t(ti) * m_exp * h_row_bytes;
                };
                if (can_dual_dn) {
                    bool q_dn = false;
                    emit_dual_phase(n_local, lp.down_expands, lp.down_bank_vas,
                                    pi.tmpl_down_e0, pi.tmpl_down_e1, pi.tmpl_down,
                                    inter, hidden, dn_a_va, dn_c_va, q_dn);
                    pi.quad_down = pi.quad_down || q_dn;
                } else {
                    std::vector<size_t> exp_cursor(n_local, 0u);
                    for (const OpDispatchRecord* rec : lr.down) {
                        if (rec->op_kind == StepOpKind::TPC) {
                            uint32_t ti = 0u;
                            if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_local ||
                                exp_cursor[ti] >= lp.down_expands[ti].size()) { ok = false; break; }
                            push_tpc(lp.down_expands[ti][exp_cursor[ti]++], rec->tile_pipe, rec->tile_bank);
                        } else if (rec->op_kind == StepOpKind::MME) {
                            uint32_t ti = 0u;
                            if (!parse_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                            push_mme(&pi.tmpl_down, dn_a_va(ti), lp.down_bank_vas[ti], dn_c_va(ti),
                                     rec->tile_pipe, rec->tile_bank);
                        }
                    }
                    if (!ok) {
                        free_plan_chains(dev, pi);
                        return nullptr;
                    }
                }

                // 4b. In FP8 MME mode, rescale moe_rout in-place in ONE batched 3D TPC launch across all n_local experts.
                if (use_fp8) {
                    push_tpc_raw(make_f8_post_mme_rescale_batched_params(
                                     fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                     lp.moe_rout_va, lp.moe_rout_va, lp.act_row_scale_va, fp8_scales.w2_scale_va(lid, 0u),
                                     static_cast<uint32_t>(fp8_scales.dn_scale_stride / sizeof(float)),
                                     hidden, m_exp, n_local, false),
                                 ::ge::ChainBarrierMode::kWaitMme, false);
                }

                if (!dev.prepare_chain(ops, lp.chain, chain_opts, &warn_err)) {
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] compact_moe: L%d prepare_chain failed: %s (falling back to dense)\n",
                                     lid, warn_err.c_str());
                    }
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }
            pi.layer_mask[static_cast<size_t>(lid)] = 1u;
            auto [ins_it, _] = pi.layers.emplace(lid, std::move(lp));
            pi.layer_lut[static_cast<size_t>(lid)] = &ins_it->second;
        }

        pi.usable = !pi.layers.empty();
        if (pi.usable) {
            pi.first_layer_idx = lids.front();
            pi.last_layer_idx  = lids.back();
            for (const auto& kv : pi.layers) {
                if (pi.first_layer_idx < 0 || kv.first < pi.first_layer_idx) pi.first_layer_idx = kv.first;
                if (kv.first > pi.last_layer_idx) pi.last_layer_idx = kv.first;
            }
            if (eplb_applies(owner.tp_sharded, owner.world)) {
                EplbGeometry egeom = EplbGeometry::from_driver(d, m_exp, pi.use_fp8);
                std::unordered_map<int32_t, std::vector<EplbPrimaryExpertVas>> local_vas;
                for (const auto& kv : pi.layers) {
                    const int32_t lid_k = kv.first;
                    const CompactMoeLayerPlan& lpk = kv.second;
                    std::vector<EplbPrimaryExpertVas> vec(n_local);
                    if (pi.use_fp8) {
                        const auto pit = parsed_fp8.find(lid_k);
                        if (pit != parsed_fp8.end() && pit->second.up.size() == 2u * n_local &&
                            pit->second.down.size() == n_local) {
                            for (uint32_t l = 0u; l < n_local; ++l) {
                                const auto& w1 = pit->second.up[2u * l];
                                const auto& w3 = pit->second.up[2u * l + 1u];
                                const auto& w2 = pit->second.down[l];
                                if (w1.valid && w3.valid && w2.valid) {
                                    vec[l].w1_weight_va = w1.packed_va;
                                    vec[l].w1_scale_va  = w1.scale_va;
                                    vec[l].w1_swz       = w1.is_swz;
                                    vec[l].w3_weight_va = w3.packed_va;
                                    vec[l].w3_scale_va  = w3.scale_va;
                                    vec[l].w3_swz       = w3.is_swz;
                                    vec[l].w2_weight_va = w2.packed_va;
                                    vec[l].w2_scale_va  = w2.scale_va;
                                    vec[l].w2_swz       = w2.is_swz;
                                    vec[l].valid        = true;
                                }
                            }
                        }
                    } else {
                        for (uint32_t l = 0u; l < n_local; ++l) {
                            if (lpk.up_expands[2u * l].size() == 1u &&
                                lpk.up_expands[2u * l + 1u].size() == 1u &&
                                lpk.down_expands[l].size() == 1u) {
                                const auto& p1 = lpk.up_expands[2u * l][0];
                                const auto& p3 = lpk.up_expands[2u * l + 1u][0];
                                const auto& p2 = lpk.down_expands[l][0];
                                if (p1.tensors.size() >= 3u && p3.tensors.size() >= 3u && p2.tensors.size() >= 3u) {
                                    vec[l].w1_weight_va = tpc_tensor_va(p1.tensors[0]);
                                    vec[l].w1_scale_va  = tpc_tensor_va(p1.tensors[1]);
                                    vec[l].w1_swz       = (p1.srfs.size() >= 3u && (p1.srfs[2] == 256u || p1.srfs[2] == 0x100u));
                                    vec[l].w3_weight_va = tpc_tensor_va(p3.tensors[0]);
                                    vec[l].w3_scale_va  = tpc_tensor_va(p3.tensors[1]);
                                    vec[l].w3_swz       = (p3.srfs.size() >= 3u && (p3.srfs[2] == 256u || p3.srfs[2] == 0x100u));
                                    vec[l].w2_weight_va = tpc_tensor_va(p2.tensors[0]);
                                    vec[l].w2_scale_va  = tpc_tensor_va(p2.tensors[1]);
                                    vec[l].w2_swz       = (p2.srfs.size() >= 3u && (p2.srfs[2] == 256u || p2.srfs[2] == 0x100u));
                                    vec[l].valid        = (vec[l].w1_weight_va != 0ULL && vec[l].w1_scale_va != 0ULL &&
                                                           vec[l].w3_weight_va != 0ULL && vec[l].w3_scale_va != 0ULL &&
                                                           vec[l].w2_weight_va != 0ULL && vec[l].w2_scale_va != 0ULL);
                                }
                            }
                        }
                    }
                    local_vas.emplace(lid_k, std::move(vec));
                }
                eplb_bank.register_rank(dev, egeom, rank, local_vas, fp8_scales);
            }
        }
        if (pi.usable && pi.use_fp8 && pi.tight_m_ready && hot_fp8_cache.want_hot_fp8()) {
            std::string hot_err;
            (void)hot_fp8_cache.ensure_initialized(dev, &d, &bufs, elfs_dir, pi, hidden, inter, rank, world, &hot_err);
        }
        if (pi.usable && rank == 0u && !pi.logged) {
            pi.logged     = true;
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 compact_moe_mme: enabled (rows=%u, M_exp=%u, L=%u, cap=%u vs dense=%u, "
                         "layers=%zu, dtype=%s, unpack=%s, dual_mme=%s/%s, quad_sram=%u/%u, tight_m=%s[mask=0x%x,dual=0x%x/0x%x], "
                         "fixed_chain=%s, tail_scr=%u, fused_mid=%u, fused_gat=%u, pair_unpack=%u/%u, rmw3op=%u(max_m=%u), hot_fp8=%u/%u%s, small_m8=%u, arc_wave=%u, eplb=%s)\n",
                         rows, m_exp, n_local, cap, rows * n_local, pi.layers.size(),
                         pi.use_fp8 ? "FP8_143" : "BF16",
                         fp8_scales.unpack_is_fast_linear
                             ? "fast5_lin"
                             : (fp8_scales.unpack_is_fast_swz ? "fast5_swz" : "swz_pc"),
                         pi.dual_up ? "on" : "off", pi.dual_down ? "on" : "off",
                         pi.quad_up ? 1u : 0u, pi.quad_down ? 1u : 0u,
                         pi.tight_m_ready ? "on" : "off",
                         static_cast<unsigned>(pi.tight_m_mask),
                         static_cast<unsigned>(pi.tight_dual_up),
                         static_cast<unsigned>(pi.tight_dual_down),
                         pi.lazy_fixed_chain ? "lazy" : "eager",
                         pi.uses_tail_scratch ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_fused_mid_on() && (inter & 255u) == 0u && inter <= 6144u) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_fused_gather_f8_on()) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_pair_unpack_up_on(rows)) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_pair_unpack_down_on(rows)) ? 1u : 0u,
                         (pi.use_fp8 && pi.rmw_sram_ready && compact_moe_rmw3op_on() &&
                          (inter & 255u) == 0u && inter <= 6144u && rows <= 128u) ? 1u : 0u,
                         pi.rmw_max_m,
                         hot_fp8_cache.active() ? hot_fp8_cache.k_per_layer() : 0u, n_local,
                         (hot_fp8_cache.active() && !compact_moe_hot_per_layer_on() && !hot_fp8_cache.coverage_ok_for(n_local))
                             ? "[skip]"
                             : (hot_fp8_cache.active() && compact_moe_hot_per_layer_on() ? "[per_layer]" : ""),
                         ((compact_moe_small_m8_on() && rows <= 96u) || tight_m_only_small) ? 1u : 0u,
                         compact_moe_use_arc_wave_for(rows) ? 1u : 0u,
                         eplb_applies(owner.tp_sharded, owner.world) ? "on" : "off");
        }
        return pi.usable ? &pi : nullptr;
    }

    bool run_layer(::ge::DirectScalCard& dev, RankDriver& d, const CompactMoePlanIndex& pi, int32_t lid,
                   uint32_t rank, uint32_t world, uint32_t active_rows, std::string* err,
                   const MultiChunkMoeExecArgs* mc = nullptr) {
        static const bool prof_on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
        static const bool async_main_chain = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_ASYNC");
            return v == nullptr || v[0] != '0';
        }();
        static const bool batch_ovf_on = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_BATCH_OVF");
            return v == nullptr || v[0] != '0';
        }();
        static thread_local double p_d2h = 0, p_route = 0, p_h2d = 0, p_chain = 0, p_ovf = 0;
        static thread_local uint64_t p_ovf_n = 0, p_tm_rows = 0, p_tm_act_e = 0, p_tm_layers = 0;
        static thread_local uint64_t p_tm_ops = 0, p_tm_rs_ops = 0, p_hot_hits = 0, p_hot_tot = 0;
        if (prof_on && rank == 0u && lid == pi.first_layer_idx) {
            p_d2h = p_route = p_h2d = p_chain = p_ovf = 0;
            p_ovf_n = p_tm_rows = p_tm_act_e = p_tm_layers = 0;
            p_tm_ops = p_tm_rs_ops = p_hot_hits = p_hot_tot = 0;
        }
        auto pt0 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto pms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // Optional Hot-Expert FP8 HBM cache warmup/refresh at step start (~1 ns fast-path between refreshes).
        // When `BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1`, evaluate hot-FP8 eligibility per layer (supporting
        // skew-weighted variable k_L per layer); otherwise retain legacy global k/n_local >= min_pct gate.
        const CompactMoeOwner& own      = pi.owner;  // whose picks this plan takes (one owner world when TP-sharded)
        const bool hot_fp8_active_layer = hot_fp8_cache.active();
        const bool hot_fp8_per_layer    = compact_moe_hot_per_layer_on();
        const bool hot_fp8_step_active  = hot_fp8_active_layer &&
                                          (hot_fp8_per_layer || hot_fp8_cache.coverage_ok_for(pi.n_local));
        bool use_hot_fp8_tight_m        = hot_fp8_active_layer &&
                                          (!hot_fp8_per_layer && hot_fp8_cache.coverage_ok_for(pi.n_local));
        if (hot_fp8_step_active && lid == pi.first_layer_idx) {
            if (!hot_fp8_cache.maybe_refresh_at_step_start(dev, pi, rank, err)) return false;
        }

        // Optional EPLB step-boundary rebalance (~1 ns fast-path; avoids per-layer getenv scan).
        const bool eplb_active_cfg = eplb_bank.is_registered() && !own.tp_sharded && own.world > 1u;
        if (eplb_active_cfg && lid == pi.first_layer_idx) {
            if (!eplb_bank.maybe_rebalance_at_step_start(rank, world, pi, eplb_router, err)) return false;
        }

        const CompactMoeLayerPlan* lp_ptr =
            (lid >= 0 && static_cast<size_t>(lid) < pi.layer_lut.size())
                ? pi.layer_lut[static_cast<size_t>(lid)]
                : nullptr;
        const CompactMoeLayerPlan& lp = (lp_ptr != nullptr) ? *lp_ptr : pi.layers.at(lid);
        const std::vector<EplbLayerReplicaSlot>* rep_slots = nullptr;
        const EplbLayerMergedScales* merged_sc = nullptr;
        if (eplb_active_cfg && lid >= 0 && eplb_router.has_layer_replicas(static_cast<uint32_t>(lid)) &&
            eplb_router.plan() != nullptr) {
            rep_slots = eplb_bank.layer_slots_for(pi, lid, rank, fp8_scales, *eplb_router.plan());
            if (rep_slots != nullptr && !rep_slots->empty() && pi.use_fp8) {
                merged_sc = eplb_bank.merged_scales_for(lid, eplb_router.plan()->generation);
            }
        }
        const uint32_t n_slots = lp.n_local + (rep_slots != nullptr ? static_cast<uint32_t>(rep_slots->size()) : 0u);
        const bool has_merged_eplb_scales = (merged_sc != nullptr && merged_sc->total_slots >= n_slots);
        const uint32_t eff_n_local = has_merged_eplb_scales ? n_slots : lp.n_local;
        struct LayerBufOverlay {
            uint32_t rows             = 0u;
            uint32_t cap              = 0u;
            uint64_t ffn_in_q8_va     = 0ULL;
            uint64_t x_bkt_va         = 0ULL;
            uint64_t x_f8_va          = 0ULL;
            uint64_t act_f8_va        = 0ULL;
            uint64_t x_row_scale_va   = 0ULL;
            uint64_t act_row_scale_va = 0ULL;
            uint64_t moe_gu_va        = 0ULL;
            uint64_t moe_act_va       = 0ULL;
            uint64_t moe_rout_va      = 0ULL;
            uint64_t bkt_tok_va       = 0ULL;
            uint64_t ovf_tok_va       = 0ULL;
            uint64_t ovf_w_va         = 0ULL;
            uint64_t route_w_va       = 0ULL;
            uint64_t slot_row_va      = 0ULL;
            uint64_t dummy_sc_va      = 0ULL;
        };
        const LayerBufOverlay lb = (mc != nullptr)
            ? LayerBufOverlay{mc->total_rows, mc->cap, mc->ffn_in_q8_va, mc->x_bkt_va, mc->x_f8_va,
                              mc->act_f8_va, mc->x_row_scale_va, mc->act_row_scale_va, mc->moe_gu_va,
                              mc->moe_act_va, mc->moe_rout_va, mc->bkt_tok_va, mc->ovf_tok_va,
                              mc->ovf_w_va, mc->route_w_va, mc->slot_row_va, mc->dummy_sc_va}
            : LayerBufOverlay{lp.rows, lp.cap, lp.ffn_in_q8_va, lp.x_bkt_va, lp.x_f8_va,
                              lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va, lp.moe_gu_va,
                              lp.moe_act_va, lp.moe_rout_va, lp.bkt_tok_va, lp.ovf_tok_va,
                              lp.ovf_w_va, lp.route_w_va, lp.slot_row_va, lp.dummy_sc_va};
        const bool try_tight_m = pi.tight_m_ready && ((mc != nullptr) || compact_moe_tight_m_on(lb.rows));
        if (mc != nullptr && !try_tight_m) {
            if (err != nullptr) *err = "compact_moe: multi-chunk mode requires tight_m_ready";
            return false;
        }
        const bool can_async_main = (mc == nullptr || !mc->force_sync_chain) && async_main_chain && dev.has_async_chain();

        const size_t n_tk = size_t(lb.rows) * size_t(lp.top_k);
        const uint32_t eff_rows = (mc != nullptr) ? lb.rows : std::min(active_rows, lb.rows);
        const size_t n_eff_tk = size_t(eff_rows) * size_t(lp.top_k);
        const size_t ids_bytes = n_eff_tk * sizeof(int32_t);
        const size_t w_bytes   = n_eff_tk * sizeof(float);
        const size_t w_off     = (ids_bytes + 63u) & ~size_t(63u);

        auto finish_layer_epilogue = [&]() {
            if (hot_fp8_step_active && lid == pi.last_layer_idx) {
                hot_fp8_cache.on_step_complete();
            }
            if (eplb_active_cfg && lid == pi.last_layer_idx) {
                eplb_bank.maybe_schedule_rebalance(rank, world);
            }
            if (prof_on && rank == 0u && lid == pi.last_layer_idx) {
                if (p_tm_layers > 0u) {
                    const double inv = 1.0 / static_cast<double>(p_tm_layers);
                    if (hot_fp8_step_active) {
                        std::fprintf(stderr,
                                     "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                     "ovf_n=%llu tight_m=%llu avg_rows=%.0f/%u avg_act_e=%.1f/%u avg_ops=%.0f rs_ops=%.1f "
                                     "hot_fp8=%llu/%llu eplb_off=%llu tot=%.1f ms\n",
                                     lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                     static_cast<unsigned long long>(p_ovf_n),
                                     static_cast<unsigned long long>(p_tm_layers),
                                     static_cast<double>(p_tm_rows) * inv, lp.cap,
                                     static_cast<double>(p_tm_act_e) * inv, lp.n_local,
                                     static_cast<double>(p_tm_ops) * inv,
                                     static_cast<double>(p_tm_rs_ops) * inv,
                                     static_cast<unsigned long long>(p_hot_hits),
                                     static_cast<unsigned long long>(p_hot_tot),
                                     static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                     p_d2h + p_route + p_h2d + p_chain + p_ovf);
                    } else {
                        std::fprintf(stderr,
                                     "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                     "ovf_n=%llu tight_m=%llu avg_rows=%.0f/%u avg_act_e=%.1f/%u avg_ops=%.0f rs_ops=%.1f "
                                     "eplb_off=%llu tot=%.1f ms\n",
                                     lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                     static_cast<unsigned long long>(p_ovf_n),
                                     static_cast<unsigned long long>(p_tm_layers),
                                     static_cast<double>(p_tm_rows) * inv, lp.cap,
                                     static_cast<double>(p_tm_act_e) * inv, lp.n_local,
                                     static_cast<double>(p_tm_ops) * inv,
                                     static_cast<double>(p_tm_rs_ops) * inv,
                                     static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                     p_d2h + p_route + p_h2d + p_chain + p_ovf);
                    }
                } else {
                    std::fprintf(stderr,
                                 "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                 "ovf_n=%llu eplb_off=%llu tot=%.1f ms\n",
                                 lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                 static_cast<unsigned long long>(p_ovf_n),
                                 static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                 p_d2h + p_route + p_h2d + p_chain + p_ovf);
                }
            }
        };

        // On-device zero-host-sync CompactMoE path (`BANZ_DSV41_COMPACT_B8_ONDEV=1`):
        // replaces host D2H -> CPU bucketing -> H2D -> per-layer temp-chain compile with
        // cached Stage 1 (BF16->FP8 quant -> 1-TPC route -> HBM MME ECB patch) + Stage 2
        // (double-buffered 24-TPC SwiGLU + 15-op/19-op unpack static wave).
        // Fail-closed when VMoE A2 repacked weights are active (`fp8_scales.unpack_va` swapped
        // to `banz_dsv4_mxfp4_unpack_sram_f8_a2.o`) so A2 nibbles are never mis-decoded!
        if (mc == nullptr && compact_b8_ondev_on() && pi.use_fp8 && !eplb_active_cfg &&
            lp.rows >= compact_b8_min_rows() && lp.rows <= compact_b8_max_rows() &&
            eff_rows == lp.rows && lp.top_k > 0u) {
            if (is_fp8_a2_active(d)) {
                if (!cb8_warn_logged && rank == 0u) {
                    cb8_warn_logged = true;
                    std::fprintf(stderr,
                                 "[INFO] dsv41 compact_b8_ondev: deferred to compact_moe (VMoE A2 repacked weights active)\n");
                }
            } else {
                CompactB8CachedLayer* cb8 = get_or_prepare_cb8_layer(dev, d, pi, lp, lid, rank);
                if (cb8 != nullptr && cb8->usable) {
                    if (can_async_main) {
                        const ::ge::PreparedChain* pair[2] = {&cb8->stage1_chain, &cb8->wave_chain};
                        if (!dev.launch_chains_batch_async(pair, 2u, err)) return false;
                    } else {
                        if (!dev.launch_chain_sync(cb8->stage1_chain, nullptr, err, 5000.0)) return false;
                        if (!dev.launch_chain_sync(cb8->wave_chain, nullptr, err, 5000.0)) return false;
                    }
                    if (prof_on && rank == 0u) {
                        auto pt1_cb8 = std::chrono::steady_clock::now();
                        p_chain += pms(pt0, pt1_cb8);
                    }
                    finish_layer_epilogue();
                    return true;
                }
            }
        }

        auto reset_host_buffers = [&]() {
            if (h_slot_row.size() != n_tk) h_slot_row.resize(n_tk);
            std::memset(h_slot_row.data(), 0xFF, n_tk * sizeof(int32_t));
            if (try_tight_m) {
                if (h_tm_counts.size() != n_slots) h_tm_counts.resize(n_slots);
                std::memset(h_tm_counts.data(), 0, static_cast<size_t>(n_slots) * sizeof(uint32_t));
                // Grow-only routed scratch buffer (never cleared/shrunk per layer -> eliminates 196 KiB/layer
                // TightMRoutedItem default-init inside `p_route` on b=2048!).
                if (h_tm_routed.size() < n_eff_tk) {
                    h_tm_routed.resize(n_eff_tk);
                }
            } else {
                if (h_bkt_tok.size() != lp.cap) h_bkt_tok.resize(lp.cap);
                if (h_bkt_w.size() != lp.cap) h_bkt_w.resize(lp.cap);
                if (h_counts.size() != lp.n_local) h_counts.resize(lp.n_local);
                std::memset(h_bkt_tok.data(), 0xFF, lp.cap * sizeof(int32_t));
                std::memset(h_bkt_w.data(), 0, lp.cap * sizeof(float));
                std::memset(h_counts.data(), 0, lp.n_local * sizeof(uint32_t));
                if (h_ovf_by_e.size() < n_slots) h_ovf_by_e.resize(n_slots);
            }
        };
        const int32_t* topk_ids_ptr = nullptr;
        const float*   topk_w_ptr   = nullptr;
        if (mc != nullptr) {
            reset_host_buffers();
            topk_ids_ptr = mc->host_topk_ids;
            topk_w_ptr   = mc->host_topk_w;
        } else if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && w_off + w_bytes <= dev.scratch_bytes()) {
            uint64_t tgt = 0u;
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va(), lp.topk_ids_va, ids_bytes,
                                       &tgt, err) ||
                !dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va() + w_off, lp.topk_w_va, w_bytes,
                                       &tgt, err)) {
                return false;
            }
            // Hide host buffer clearing under the in-flight D2H PDMA transfer.
            reset_host_buffers();
            if (h_topk_ids.size() < n_eff_tk) h_topk_ids.resize(n_eff_tk);
            if (h_topk_w.size() < n_eff_tk) h_topk_w.resize(n_eff_tk);
            if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt, 5000.0, err)) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const auto* sb = static_cast<const uint8_t*>(dev.scratch_host_ptr());
            // Stream-copy out of WC/DMA-coherent host_shared scratch into L1/L2-cached RAM via VMOVNTDQA
            // so the routing scan never stalls on 4-byte uncached scalar reads (~8-9 ms saved on b=2048).
            copy_from_wc_scratch(h_topk_ids.data(), sb, ids_bytes);
            copy_from_wc_scratch(h_topk_w.data(), sb + w_off, w_bytes);
            topk_ids_ptr = h_topk_ids.data();
            topk_w_ptr   = h_topk_w.data();
        } else {
            reset_host_buffers();
            h_topk_ids.resize(n_eff_tk);
            h_topk_w.resize(n_eff_tk);
            if (!copy_d2h(dev, lp.topk_ids_va, h_topk_ids.data(), ids_bytes, err)) return false;
            if (!copy_d2h(dev, lp.topk_w_va, h_topk_w.data(), w_bytes, err)) return false;
            topk_ids_ptr = h_topk_ids.data();
            topk_w_ptr   = h_topk_w.data();
        }
        auto pt1 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt0;
        if (prof_on && rank == 0u) p_d2h += pms(pt0, pt1);

        if (eplb_active_cfg) {
            eplb_bank.record_routing(rank, lid, topk_ids_ptr, eff_rows, lp.top_k);
        }

        bool any_ovf = false;
        const bool pow2_world = (own.world > 0u) && ((own.world & (own.world - 1u)) == 0u);
        const uint32_t w_mask = own.world - 1u;
        const uint32_t w_shift = pow2_world ? static_cast<uint32_t>(__builtin_ctz(own.world)) : 0u;
        const uint32_t top_k = lp.top_k;
        const uint32_t m_exp = lp.m_exp;
        const uint32_t n_local = lp.n_local;
        int32_t* const slot_row_p = h_slot_row.data();

        // Tight-M dynamic expert bucketing fast path: skips zero-count experts, packs active experts
        // (and EPLB replicas) at M in {8, 16, 32, 64, 128, 256} inside [0..cap), collapses all primary
        // post-MME rescales into ONE 24-TPC batched Mode-2 launch per phase, and runs ONE batched async
        // temp-chain with 4-slot quad-SRAM Dual-MME overlap and zero overflow passes.
        if (try_tight_m) {
            uint32_t* const tm_cnt_p = h_tm_counts.data();
            if (h_tm_routed.size() < n_eff_tk) h_tm_routed.resize(n_eff_tk);
            TightMRoutedItem* const r_dst = h_tm_routed.data();
            size_t h_tm_routed_cnt = 0u;
            if (mc != nullptr) {
                if (rep_slots != nullptr) {
                    uint32_t r_out = 0u;
                    for (uint32_t c = 0u; c < mc->num_chunks; ++c) {
                        const uint32_t act = std::min(mc->chunk_active_rows[c], mc->chunk_rows);
                        if (act == 0u) continue;
                        const uint32_t row_base = c * mc->chunk_rows;
                        const size_t tk_base = size_t(row_base) * size_t(top_k);
                        eplb_router.route_layer(
                            static_cast<uint32_t>(lid), rank, topk_ids_ptr + tk_base, topk_w_ptr + tk_base,
                            act, top_k, m_exp,
                            [&](uint32_t tk_local, uint32_t tok_local, uint32_t /*eid*/, uint32_t local_slot, float w) {
                                if (local_slot < n_slots) {
                                    ++tm_cnt_p[local_slot];
                                    r_dst[r_out++] = TightMRoutedItem{
                                        static_cast<uint32_t>(tk_base) + tk_local,
                                        static_cast<int32_t>(row_base + tok_local), w, local_slot};
                                }
                            });
                    }
                    h_tm_routed_cnt = static_cast<size_t>(r_out);
                } else {
                    h_tm_routed_cnt = static_cast<size_t>(collect_tight_m_routed_multi_chunk_into(
                        topk_ids_ptr, topk_w_ptr, mc->num_chunks, mc->chunk_rows, mc->chunk_active_rows,
                        top_k, own.rank, own.world, n_local, tm_cnt_p, r_dst));
                }
            } else if (rep_slots != nullptr) {
                uint32_t r_out = 0u;
                eplb_router.route_layer(
                    static_cast<uint32_t>(lid), rank, topk_ids_ptr, topk_w_ptr, eff_rows, top_k, m_exp,
                    [&](uint32_t tk, uint32_t tok, uint32_t /*eid*/, uint32_t local_slot, float w) {
                        if (local_slot < n_slots) {
                            ++tm_cnt_p[local_slot];
                            r_dst[r_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), w, local_slot};
                        }
                    });
                h_tm_routed_cnt = static_cast<size_t>(r_out);
            } else {
                h_tm_routed_cnt = static_cast<size_t>(collect_tight_m_routed_into(
                    topk_ids_ptr, topk_w_ptr, eff_rows, top_k, own.rank, own.world, n_local, tm_cnt_p, r_dst));
            }
            if (hot_fp8_active_layer) {
                hot_fp8_cache.record_layer_counts(lid, tm_cnt_p, n_local);
                if (hot_fp8_per_layer) {
                    use_hot_fp8_tight_m = hot_fp8_cache.layer_hot_eligible(
                        lid, n_local, tm_cnt_p, static_cast<uint32_t>(h_tm_routed_cnt));
                }
            }

            const bool use_small_m8 = (mc == nullptr) &&
                                      ((compact_moe_small_m8_on() && lb.rows <= 96u) || (lp.m_exp >= lb.rows));
            const uint8_t eff_tight_m_mask =
                use_small_m8 ? pi.tight_m_mask : static_cast<uint8_t>(pi.tight_m_mask & kTightMNoM4Mask);

            if (build_tight_m_plan(n_slots, lb.cap, eff_tight_m_mask, tm_cnt_p, h_tm_plan,
                                   has_merged_eplb_scales ? 0u : lp.n_local)) {
                const uint32_t total_rows = h_tm_plan.total_packed_rows;
                const uint32_t n_eg       = h_tm_plan.active_experts;
                if (mc != nullptr) {
                    if (mc->out_packed_rows != nullptr) *mc->out_packed_rows = total_rows;
                    if (mc->out_active_experts != nullptr) *mc->out_active_experts = n_eg;
                }
                if (prof_on && rank == 0u) {
                    ++p_tm_layers;
                    p_tm_rows  += total_rows;
                    p_tm_act_e += n_eg;
                }

                if (total_rows == 0u) {
                    auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
                    if (prof_on && rank == 0u) p_route += pms(pt1, pt2);
                    const size_t b_sr = n_tk * sizeof(int32_t);
                    if (!copy_h2d(dev, lb.slot_row_va, slot_row_p, b_sr, err)) return false;
                    auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
                    if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);
                    finish_layer_epilogue();
                    return true;
                }

                uint64_t swiglu_va        = pi.swiglu_va;
                uint64_t swiglu_hash      = pi.swiglu_hash;
                bool     swiglu_small_vlm = pi.swiglu_small_vlm;
                if (swiglu_va == 0ULL) {
                    const ::ge::TpcKernelSlot* swiglu_slot =
                        d.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
                    if (swiglu_slot == nullptr) {
                        if (err != nullptr) *err = "compact_moe: missing swiglu kernel for tight_m";
                        return false;
                    }
                    swiglu_va        = swiglu_slot->hbm_va;
                    swiglu_hash      = swiglu_slot->code_hash != 0ULL ? swiglu_slot->code_hash : swiglu_slot->fnv1a_hash;
                    swiglu_small_vlm = swiglu_slot->image.small_vlm;
                }

                const bool use_batch_rescale = pi.use_fp8 && tight_m_batch_rescale_on() &&
                                               gather_va != 0ULL &&
                                               ((2u * lp.inter) & 127u) == 0u &&
                                               (lp.hidden & 127u) == 0u;

                if (h_bkt_tok.size() < total_rows) h_bkt_tok.resize(total_rows);
                if (h_bkt_w.size() < total_rows) h_bkt_w.resize(total_rows);
                if (use_batch_rescale && h_tm_bkt_exp.size() < total_rows) h_tm_bkt_exp.resize(total_rows);
                scatter_tight_m_tokens_span(h_tm_plan, n_slots, r_dst, h_tm_routed_cnt, h_tm_write_cur,
                                            h_bkt_tok.data(), h_bkt_w.data(), slot_row_p, n_tk,
                                            /*clear_slot_row=*/false,
                                            use_batch_rescale ? h_tm_bkt_exp.data() : nullptr,
                                            eff_n_local);

                auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
                if (prof_on && rank == 0u) p_route += pms(pt1, pt2);

                const size_t b_tok   = static_cast<size_t>(total_rows) * sizeof(int32_t);
                const size_t b_w     = static_cast<size_t>(total_rows) * sizeof(float);
                const size_t b_sr    = n_tk * sizeof(int32_t);
                const size_t b_exp   = use_batch_rescale ? (static_cast<size_t>(total_rows) * sizeof(int32_t)) : 0u;
                // Coalesce [bkt_tok | route_w | bkt_exp] into ONE contiguous 256B-aligned H2D PDMA
                // at `lp.bkt_tok_va` (which has 3 * align_up_256(cap * 4) contiguous bytes across
                // bkt_tok_va / ovf_tok_va / ovf_w_va), cutting 4 PDMA doorbells/layer -> 2.
                const uint64_t cap_b      = detail::align_up_256(uint64_t(lb.cap) * sizeof(int32_t));
                const size_t   tm_off_w   = static_cast<size_t>(detail::align_up_256(b_tok));
                const size_t   tm_off_exp = tm_off_w + static_cast<size_t>(detail::align_up_256(b_w));
                const size_t   tm_meta_b  = tm_off_exp + b_exp;
                const bool     pack_meta_h2d =
                    (lb.ovf_tok_va == lb.bkt_tok_va + cap_b) &&
                    (lb.ovf_w_va == lb.ovf_tok_va + cap_b) &&
                    (static_cast<uint64_t>(tm_meta_b) <= 3ULL * cap_b);
                const uint64_t tm_w_base_va   = pack_meta_h2d ? (lb.bkt_tok_va + tm_off_w) : lb.route_w_va;
                const uint64_t tm_exp_base_va = pack_meta_h2d ? (lb.bkt_tok_va + tm_off_exp) : lb.ovf_tok_va;

                const size_t off_w   = pack_meta_h2d ? tm_off_w : ((b_tok + 63u) & ~size_t(63u));
                const size_t off_exp = pack_meta_h2d ? tm_off_exp : ((off_w + b_w + 63u) & ~size_t(63u));
                const size_t off_sr  = (off_exp + b_exp + 63u) & ~size_t(63u);
                const size_t h2d_tot = off_sr + b_sr;
                const bool can_async_h2d = (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                            h2d_tot <= dev.scratch_bytes());
                uint64_t h2d_tgt = 0u;
                if (can_async_h2d) {
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    std::memcpy(sb, h_bkt_tok.data(), b_tok);
                    std::memcpy(sb + off_w, h_bkt_w.data(), b_w);
                    if (b_exp > 0u) {
                        std::memcpy(sb + off_exp, h_tm_bkt_exp.data(), b_exp);
                    }
                    std::memcpy(sb + off_sr, slot_row_p, b_sr);
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    if (pack_meta_h2d) {
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.bkt_tok_va, dev.scratch_dev_va(),
                                                   tm_meta_b, &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.slot_row_va,
                                                   dev.scratch_dev_va() + off_sr, b_sr, &h2d_tgt, err)) {
                            return false;
                        }
                    } else {
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                                   &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.route_w_va, dev.scratch_dev_va() + off_w,
                                                   b_w, &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.slot_row_va,
                                                   dev.scratch_dev_va() + off_sr, b_sr, &h2d_tgt, err) ||
                            (b_exp > 0u &&
                             !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.ovf_tok_va,
                                                    dev.scratch_dev_va() + off_exp, b_exp, &h2d_tgt, err))) {
                            return false;
                        }
                    }
                }

                const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;
                const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
                const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;

                static const bool tm_pipe_on = []() noexcept {
                    const char* v = std::getenv("BANZ_DSV41_OVF_PIPE");
                    return v == nullptr || v[0] != '0';
                }();

                struct TmOpsScopeRecycler {
                    std::vector<::ge::ChainOpSpec>& ops;
                    std::vector<PooledTpcVecs>&     pool;
                    ~TmOpsScopeRecycler() noexcept { recycle_tm_ops(ops, pool); }
                } tm_recycler{h_tm_ops, h_tm_tpc_pool};

                enum class TightMChainPhase : uint8_t {
                    kAll,
                    kGatherAndUpHead,
                    kUpTailAndMid,
                    kUpTailMidDownRescale,
                    kDownAndRescale,
                    kUpOnly,
                    kMidOnly,
                    kDownOnly,
                    kDownRescaleOnly,
                };

                // Check eligibility for Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP=1`):
                // eliminates the full-layer Up->Mid->Down barrier and HBM round-trips of `gu` and `act_f8`
                // for small-batch decode (`rows <= 128`) by keeping ping-pong `gu_sram[2]` + `act_f8_sram[2]`
                // hot in 48 MiB SRAM alongside the 45 MiB Quad-SRAM weight slots.
                bool can_rmw3op_layer = false;
                if (mc == nullptr && compact_moe_rmw3op_on() && pi.use_fp8 && lp.rmw_sram_ready && lb.rows <= 128u &&
                    use_batch_rescale && compact_moe_fused_mid_on() &&
                    (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
                    lp.act_row_scale_va >= lp.x_row_scale_va &&
                    ((lp.act_row_scale_va - lp.x_row_scale_va) & 3ULL) == 0ULL &&
                    ((lp.act_row_scale_va - lp.x_row_scale_va) / sizeof(float)) <= 0xFFFFFFFFULL &&
                    lp.up_bank_vas.size() >= 2u && lp.down_bank_vas.size() >= 2u &&
                    lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                    lp.up_bank_vas[0] != lp.up_bank_vas[1] &&
                    lp.up_bank_vas[0] == lp.down_bank_vas[0] &&
                    lp.up_bank_vas[1] == lp.down_bank_vas[1] &&
                    lp.has_up_slot1 && lp.has_dn_quad_slots && n_eg > 0u) {
                    uint8_t all_bmask = 0u;
                    bool all_chunks_fit = true;
                    for (uint32_t gi = 0u; gi < n_eg; ++gi) {
                        const TightMExpertGroup& eg = h_tm_plan.groups[gi];
                        if (eg.chunk_end != eg.chunk_beg + 1u) {
                            all_chunks_fit = false;
                            break;
                        }
                        const uint32_t mr = h_tm_plan.chunks[eg.chunk_beg].m_rows;
                        const int bi = tight_m_bucket_idx(mr);
                        if (bi < 0 || mr > lp.rmw_max_m) {
                            all_chunks_fit = false;
                            break;
                        }
                        all_bmask |= static_cast<uint8_t>(1u << bi);
                    }
                    if (all_chunks_fit && all_bmask != 0u &&
                        ((pi.tight_dual_up & all_bmask) == all_bmask) &&
                        ((pi.tight_m_mask & all_bmask) == all_bmask)) {
                        can_rmw3op_layer = true;
                    }
                }

                uint32_t built_rs_ops   = 0u;
                uint32_t built_hot_hits = 0u;
                uint32_t built_hot_tot  = 0u;
                auto build_tight_m_ops_range = [&](uint32_t eg_beg, uint32_t eg_end,
                                                   TightMChainPhase phase = TightMChainPhase::kAll) {
                    const auto& groups      = h_tm_plan.groups;
                    const auto& chunks      = h_tm_plan.chunks;
                    const uint32_t sub_eg   = eg_end - eg_beg;
                    const uint32_t base_row = groups[eg_beg].row_off;
                    const uint32_t sub_rows = (groups[eg_end - 1u].row_off + groups[eg_end - 1u].total_rows) - base_row;

                    const bool do_gather  = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kGatherAndUpHead);
                    const bool do_up      = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kGatherAndUpHead ||
                                             phase == TightMChainPhase::kUpTailAndMid ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kUpOnly);
                    const bool do_mid     = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kUpTailAndMid ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kMidOnly);
                    const bool do_down    = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kDownAndRescale ||
                                             phase == TightMChainPhase::kDownOnly);
                    const bool do_dn_rs   = pi.use_fp8 && (phase == TightMChainPhase::kAll ||
                                                           phase == TightMChainPhase::kUpTailMidDownRescale ||
                                                           phase == TightMChainPhase::kDownAndRescale ||
                                                           phase == TightMChainPhase::kDownRescaleOnly);
                    const bool full_span     = (phase != TightMChainPhase::kAll);
                    const bool full_down     = (phase == TightMChainPhase::kUpTailMidDownRescale);
                    const uint32_t dn_eg_beg = full_down ? 0u : eg_beg;
                    const uint32_t dn_eg_end = full_down ? n_eg : eg_end;
                    const uint32_t dn_sub_eg = dn_eg_end - dn_eg_beg;
                    const uint32_t span_eg_beg   = full_span ? 0u : eg_beg;
                    const uint32_t span_eg_end   = full_span ? n_eg : eg_end;
                    const uint32_t span_base_row = full_span ? 0u : base_row;
                    const uint32_t span_rows     = full_span ? total_rows : sub_rows;

                    recycle_tm_ops(h_tm_ops, h_tm_tpc_pool);
                    const size_t est_ops = size_t(sub_eg) * (do_up ? 4u : 0u) +
                                           size_t(dn_sub_eg) * (do_down ? 2u : 0u) +
                                           (use_batch_rescale ? 16u : size_t(span_eg_end - span_eg_beg) * 3u + 16u);
                    if (h_tm_ops.capacity() < est_ops) h_tm_ops.reserve(est_ops);
                    auto& ops = h_tm_ops;
                    uint8_t prev_grp = 0xFFu;
                    bool seen_mme = false;
                    ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;
                    built_rs_ops   = 0u;
                    built_hot_hits = 0u;
                    built_hot_tot  = do_up ? sub_eg : 0u;

                    auto begin_tpc_op = [&](::ge::ChainBarrierMode w, bool same,
                                            int32_t explicit_tpc = -1) -> ::ge::TpcLaunchParams& {
                        ::ge::ChainOpSpec& cop = alloc_tpc_slot(ops, h_tm_tpc_pool);
                        if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                        cop.wait_before = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        if (explicit_tpc >= 0) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpExplicitTpcStart);
                            cop.tpc_start_engine = static_cast<uint8_t>(explicit_tpc);
                        }
                        prev_grp = ::ge::kScalGroupTpc;
                        return cop.tpc;
                    };
                    auto begin_tpc_pipe = [&](TilePipe pipe, uint8_t bank) -> ::ge::TpcLaunchParams& {
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        return begin_tpc_op(w, same);
                    };
                    auto push_tpc_copy = [&](const ::ge::TpcLaunchParams& p, ::ge::ChainBarrierMode w, bool same,
                                             int32_t explicit_tpc = -1) {
                        copy_tpc_params_into(begin_tpc_op(w, same, explicit_tpc), p);
                    };
                    auto push_mme_raw = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                            const CompactMmeFootprint& fp,
                                            uint64_t a, uint64_t b, uint64_t c,
                                            ::ge::ChainBarrierMode w, bool same) {
                        ops.emplace_back();
                        ::ge::ChainOpSpec& cop = ops.back();
                        cop.engine_group = ::ge::kScalGroupMme;
                        cop.wait_before  = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        cop.mme_tmpl   = tmpl;
                        cop.mme_addr_a = a;
                        cop.mme_addr_b = b;
                        cop.mme_addr_c = c;
                        stamp_compact_mme_footprint_fast(cop, fp);
                        prev_grp = ::ge::kScalGroupMme;
                        seen_mme = true;
                    };
                    auto push_mme_pipe = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                             const CompactMmeFootprint& fp,
                                             uint64_t a, uint64_t b, uint64_t c,
                                             TilePipe pipe, uint8_t bank) {
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        push_mme_raw(tmpl, fp, a, b, c, w, same);
                    };

                    auto emit_exp_direct = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                               ::ge::ChainBarrierMode w,
                                               bool first_same) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            push_tpc_copy(exps[j], w, (j == 0u) ? first_same : true);
                        }
                    };
                    auto emit_exp_to_slot_inplace = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                        uint64_t orig_va,
                                                        uint64_t dst_slot,
                                                        ::ge::ChainBarrierMode w,
                                                        bool first_same) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(w, (j == 0u) ? first_same : true);
                            copy_tpc_params_into(dst, exps[j]);
                            patch_tpc_sram_dst_inplace(dst, orig_va, dst_slot);
                        }
                    };

                    // Dedicated per-SRAM-slot SOBs for true 4-slot Quad-SRAM TPC/MME ping-pong overlap.
                    // Legacy non-explicit ops (Phase 1 gather/quant, rescales, Phase 3 SwiGLU/quant) signal
                    // TPC SOB 0 (mask bit 0) and MME SOB 0; Quad-SRAM slots s in [0..3] use TPC SOBs 1..4
                    // and MME SOBs 1..4 (mask bits 17..20) so Bank A and Bank B run concurrently with zero
                    // false cross-bank serialization.
                    constexpr uint32_t kWaitLegacyTpc0 = 1u << 0;
                    auto slot_tpc_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
                    auto slot_mme_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
                    auto slot_tpc_wait = [](uint32_t s) noexcept -> uint32_t { return 1u << (1u + s); };
                    auto slot_mme_wait = [](uint32_t s) noexcept -> uint32_t {
                        return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + 1u + s);
                    };
                    auto begin_tpc_explicit = [&](uint8_t sig_slot, uint32_t wait_mask) -> ::ge::TpcLaunchParams& {
                        ::ge::ChainOpSpec& cop = alloc_tpc_slot(ops, h_tm_tpc_pool);
                        cop.wait_before     = ::ge::ChainBarrierMode::kNone;
                        cop.flags           = ::ge::kChainOpExplicitSobSlots;
                        cop.signal_sob_slot = sig_slot;
                        cop.wait_sob_mask   = wait_mask;
                        prev_grp            = ::ge::kScalGroupTpc;
                        return cop.tpc;
                    };
                    auto push_mme_explicit = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                                 const CompactMmeFootprint& fp,
                                                 uint64_t a, uint64_t b, uint64_t c,
                                                 uint8_t sig_slot, uint32_t wait_mask) {
                        ops.emplace_back();
                        ::ge::ChainOpSpec& cop = ops.back();
                        cop.engine_group    = ::ge::kScalGroupMme;
                        cop.wait_before     = ::ge::ChainBarrierMode::kNone;
                        cop.flags           = ::ge::kChainOpExplicitSobSlots;
                        cop.signal_sob_slot = sig_slot;
                        cop.wait_sob_mask   = wait_mask;
                        cop.mme_tmpl        = tmpl;
                        cop.mme_addr_a      = a;
                        cop.mme_addr_b      = b;
                        cop.mme_addr_c      = c;
                        stamp_compact_mme_footprint_fast(cop, fp);
                        prev_grp = ::ge::kScalGroupMme;
                        seen_mme = true;
                    };
                    auto emit_exp_direct_explicit = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                        uint8_t sig_slot, uint32_t wait_mask) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            copy_tpc_params_into(begin_tpc_explicit(sig_slot, (j == 0u) ? wait_mask : 0u), exps[j]);
                        }
                    };
                    auto emit_exp_to_slot_inplace_explicit = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                                 uint64_t orig_va, uint64_t dst_slot,
                                                                 uint8_t sig_slot, uint32_t wait_mask) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            ::ge::TpcLaunchParams& dst = begin_tpc_explicit(sig_slot, (j == 0u) ? wait_mask : 0u);
                            copy_tpc_params_into(dst, exps[j]);
                            patch_tpc_sram_dst_inplace(dst, orig_va, dst_slot);
                        }
                    };

                    auto get_up_exp = [&](uint32_t e_id, bool is_w3,
                                          const std::vector<::ge::TpcLaunchParams>*& exps,
                                          uint64_t& orig_va) noexcept {
                        if (e_id < lp.n_local) {
                            const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                            exps    = &lp.up_expands[ti];
                            orig_va = lp.up_bank_vas[ti];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            exps    = is_w3 ? &rs.w3_expands : &rs.w1_expands;
                            orig_va = is_w3 ? rs.up_w3_bank_va : rs.up_w1_bank_va;
                        }
                    };
                    auto get_dn_exp = [&](uint32_t e_id,
                                          const std::vector<::ge::TpcLaunchParams>*& exps,
                                          uint64_t& orig_va) noexcept {
                        if (e_id < lp.n_local) {
                            exps    = &lp.down_expands[e_id];
                            orig_va = lp.down_bank_vas[e_id];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            exps    = &rs.w2_expands;
                            orig_va = rs.dn_w2_bank_va;
                        }
                    };

                    auto up_a_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return pi.use_fp8 ? (lb.x_f8_va + uint64_t(ch.row_off) * lp.hidden)
                                          : (lb.x_bkt_va + uint64_t(ch.row_off) * h_row_bytes);
                    };
                    auto up_c_va = [&](const TightMChunk& ch, bool is_w3) noexcept -> uint64_t {
                        return lb.moe_gu_va + uint64_t(ch.row_off) * up_row_bytes +
                               (is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL);
                    };
                    auto dn_a_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return pi.use_fp8 ? (lb.act_f8_va + uint64_t(ch.row_off) * lp.inter)
                                          : (lb.moe_act_va + uint64_t(ch.row_off) * act_row_bytes);
                    };
                    auto dn_c_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return lb.moe_rout_va + uint64_t(ch.row_off) * h_row_bytes;
                    };

                    uint8_t used_bmask = 0u;
                    for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
                        for (uint32_t ci = groups[gi].chunk_beg; ci < groups[gi].chunk_end; ++ci) {
                            const int bi = tight_m_bucket_idx(chunks[ci].m_rows);
                            if (bi >= 0) used_bmask |= static_cast<uint8_t>(1u << bi);
                        }
                    }
                    uint8_t dn_used_bmask = used_bmask;
                    if (full_down) {
                        for (uint32_t gi = dn_eg_beg; gi < eg_beg; ++gi) {
                            for (uint32_t ci = groups[gi].chunk_beg; ci < groups[gi].chunk_end; ++ci) {
                                const int bi = tight_m_bucket_idx(chunks[ci].m_rows);
                                if (bi >= 0) dn_used_bmask |= static_cast<uint8_t>(1u << bi);
                            }
                        }
                    }

                    struct TightSingleTile {
                        const std::vector<::ge::TpcLaunchParams>* expands      = nullptr;
                        uint64_t                                  bank_va      = 0ULL;
                        uint64_t                                  orig_bank_va = 0ULL;
                        uint32_t                                  c_beg        = 0u;
                        uint32_t                                  c_end        = 0u;
                        bool                                      is_up        = false;
                        bool                                      is_w3        = false;
                        bool                                      is_hot_hbm   = false;
                    };
                    auto emit_single_tiles = [&](const std::vector<TightSingleTile>& tiles) {
                        auto emit_x = [&](const TightSingleTile& t, TilePipe lead, uint8_t bank) {
                            if (t.is_hot_hbm || t.expands == nullptr) return;
                            const auto& exps = *t.expands;
                            for (size_t j = 0u; j < exps.size(); ++j) {
                                ::ge::TpcLaunchParams& dst =
                                    begin_tpc_pipe(j == 0u ? lead : TilePipe::kExpandSibling, bank);
                                copy_tpc_params_into(dst, exps[j]);
                                patch_tpc_sram_dst_inplace(dst, t.orig_bank_va, t.bank_va);
                            }
                        };
                        auto emit_t = [&](const TightSingleTile& t, TilePipe lead, uint8_t bank) {
                            for (uint32_t ci = t.c_beg; ci < t.c_end; ++ci) {
                                const TightMChunk& ch = chunks[ci];
                                const int bi = tight_m_bucket_idx(ch.m_rows);
                                const ::ge::MmeDescriptorTemplate* tmpl =
                                    t.is_hot_hbm ? (t.is_up ? &pi.tight_up_hbm[bi] : &pi.tight_down_hbm[bi])
                                                 : (t.is_up ? &pi.tight_up[bi] : &pi.tight_down[bi]);
                                const CompactMmeFootprint& fp =
                                    t.is_hot_hbm ? (t.is_up ? pi.tight_up_hbm_fp[bi] : pi.tight_down_hbm_fp[bi])
                                                 : (t.is_up ? pi.tight_up_fp[bi] : pi.tight_down_fp[bi]);
                                const uint64_t a_va = t.is_up ? up_a_va(ch) : dn_a_va(ch);
                                const uint64_t c_va = t.is_up ? up_c_va(ch, t.is_w3) : dn_c_va(ch);
                                push_mme_pipe(tmpl, fp, a_va, t.bank_va, c_va,
                                              ci == t.c_beg ? lead : TilePipe::kMmeSibling, bank);
                            }
                        };
                        for (size_t s = 0u; s < tiles.size();) {
                            size_t e = s + 1u;
                            if (tm_pipe_on && !tiles[s].is_hot_hbm && tiles[s].bank_va != 0ULL &&
                                tiles[s].expands != nullptr && !tiles[s].expands->empty()) {
                                while (e < tiles.size() && !tiles[e].is_hot_hbm && tiles[e].bank_va != 0ULL &&
                                       tiles[e].expands != nullptr && !tiles[e].expands->empty() &&
                                       tiles[e].bank_va != tiles[e - 1u].bank_va) {
                                    ++e;
                                }
                            }
                            const size_t n = e - s;
                            if (n < 2u) {
                                emit_x(tiles[s], TilePipe::kOff, 0u);
                                emit_t(tiles[s], TilePipe::kOff, 0u);
                            } else {
                                auto bank_of = [](size_t i) noexcept -> uint8_t {
                                    return static_cast<uint8_t>((i & 1u) + 1u);
                                };
                                emit_x(tiles[s], TilePipe::kOff, bank_of(0u));
                                emit_x(tiles[s + 1u], TilePipe::kExpandLead, bank_of(1u));
                                for (size_t i = 0u; i < n; ++i) {
                                    emit_t(tiles[s + i],
                                           i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling,
                                           bank_of(i));
                                    if (i + 2u < n) {
                                        emit_x(tiles[s + i + 2u], TilePipe::kExpandLead, bank_of(i + 2u));
                                    }
                                }
                            }
                            s = e;
                        }
                    };

                    auto emit_tight_rescales = [&](bool is_up) {
                        const uint32_t n_tpc    = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        const uint32_t n_dim    = is_up ? (2u * lp.inter) : lp.hidden;
                        const uint32_t n_chunks = (n_dim + 127u) / 128u;
                        const auto     rs_wait  = (is_up ? do_up : do_down)
                                                      ? ::ge::ChainBarrierMode::kWaitMme
                                                      : ::ge::ChainBarrierMode::kNone;

                        if (use_batch_rescale) {
                            build_tight_m_rescale_runs(groups, span_eg_beg, span_eg_end, eff_n_local, h_tm_rs_runs);
                            const uint32_t k_runs = static_cast<uint32_t>(h_tm_rs_runs.size());
                            if (k_runs == 0u) return;

                            const uint64_t col_base_va =
                                has_merged_eplb_scales
                                    ? (is_up ? merged_sc->up_scale_va : merged_sc->w2_scale_va)
                                    : (is_up ? fp8_scales.up_scale_va(lid, 0u) : fp8_scales.w2_scale_va(lid, 0u));
                            const uint32_t col_stride_elems =
                                has_merged_eplb_scales
                                    ? (is_up ? merged_sc->up_stride_elems : merged_sc->dn_stride_elems)
                                    : static_cast<uint32_t>(
                                          (is_up ? fp8_scales.up_scale_stride : fp8_scales.dn_scale_stride) /
                                          sizeof(float));

                            std::array<uint32_t, 32> run_tpcs{};
                            std::array<uint32_t, 32> tpc_load{};
                            if (k_runs >= 2u && k_runs <= n_tpc) {
                                allocate_tight_m_rescale_tpcs(h_tm_rs_runs, n_tpc, run_tpcs);
                            }
                            uint32_t t_cursor = 0u;
                            for (uint32_t si = 0u; si < k_runs; ++si) {
                                const TightMRescaleRun& r = h_tm_rs_runs[si];
                                const uint64_t io_va = is_up
                                    ? (lb.moe_gu_va + uint64_t(r.row_off) * up_row_bytes)
                                    : (lb.moe_rout_va + uint64_t(r.row_off) * h_row_bytes);
                                const uint64_t rs_va = (is_up ? lb.x_row_scale_va : lb.act_row_scale_va) +
                                                       uint64_t(r.row_off) * sizeof(float);
                                uint32_t alloc_tpcs  = n_tpc;
                                int32_t explicit_tpc = -1;
                                if (k_runs >= 2u && n_tpc >= 2u) {
                                    if (k_runs <= n_tpc) {
                                        alloc_tpcs   = run_tpcs[si];
                                        explicit_tpc = static_cast<int32_t>(t_cursor);
                                        t_cursor    += alloc_tpcs;
                                    } else {
                                        uint32_t best_t = 0u;
                                        for (uint32_t t = 1u; t < n_tpc; ++t) {
                                            if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                        }
                                        alloc_tpcs   = 1u;
                                        explicit_tpc = static_cast<int32_t>(best_t);
                                        tpc_load[best_t] += r.rows;
                                    }
                                }
                                ::ge::TpcLaunchParams& dst = begin_tpc_op(rs_wait, si > 0u, explicit_tpc);
                                if (!r.is_replica) {
                                    const uint64_t exp_va = tm_exp_base_va + uint64_t(r.row_off) * sizeof(int32_t);
                                    fill_tight_m_batched_rescale_params_into(
                                        dst, gather_va, gather_hash, gather_small_vlm,
                                        io_va, col_base_va, col_stride_elems, eff_n_local,
                                        exp_va, rs_va, lb.dummy_sc_va, n_dim, r.rows, alloc_tpcs,
                                        /*skip_invalid_store=*/!is_up);
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[r.e_id - lp.n_local];
                                    const uint64_t cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                                    fill_f8_post_mme_rescale_params_into(
                                        dst, fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                        io_va, io_va, rs_va, cs_va, n_dim, r.rows, alloc_tpcs, false);
                                }
                                if (k_runs > n_tpc && n_tpc >= 2u) {
                                    dst.box_size[0] = n_chunks;
                                    dst.box_size[1] = r.rows;
                                }
                            }
                            built_rs_ops += k_runs;
                            return;
                        }

                        // Legacy per-expert Mode-1 rescale fallback (BANZ_DSV41_TIGHT_M_BATCH_RESCALE=0).
                        struct RsSpan {
                            uint32_t e_id;
                            uint32_t row_off;
                            uint32_t rows;
                        };
                        std::vector<RsSpan> spans;
                        const uint32_t rs_eg_cnt = span_eg_end - span_eg_beg;
                        spans.reserve(rs_eg_cnt + 8u);
                        const bool split_large = (rs_eg_cnt > n_tpc);
                        for (uint32_t gi = span_eg_beg; gi < span_eg_end; ++gi) {
                            const TightMExpertGroup& eg = groups[gi];
                            if (!split_large || eg.total_rows <= 128u) {
                                spans.push_back(RsSpan{eg.local_e, eg.row_off, eg.total_rows});
                            } else {
                                uint32_t off = eg.row_off;
                                uint32_t rem = eg.total_rows;
                                while (rem > 0u) {
                                    const uint32_t take = std::min(rem, 128u);
                                    spans.push_back(RsSpan{eg.local_e, off, take});
                                    off += take;
                                    rem -= take;
                                }
                            }
                        }
                        const uint32_t k_spans = static_cast<uint32_t>(spans.size());
                        if (k_spans == 0u) return;
                        std::array<uint32_t, 32> tpc_load{};
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_spans; ++si) {
                            const RsSpan& sp = spans[si];
                            const uint64_t io_va = is_up
                                ? (lb.moe_gu_va + uint64_t(sp.row_off) * up_row_bytes)
                                : (lb.moe_rout_va + uint64_t(sp.row_off) * h_row_bytes);
                            const uint64_t rs_va = (is_up ? lb.x_row_scale_va : lb.act_row_scale_va) +
                                                   uint64_t(sp.row_off) * sizeof(float);
                            uint64_t cs_va = 0ULL;
                            if (sp.e_id < lp.n_local) {
                                cs_va = is_up ? fp8_scales.up_scale_va(lid, sp.e_id)
                                              : fp8_scales.w2_scale_va(lid, sp.e_id);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[sp.e_id - lp.n_local];
                                cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                            }
                            uint32_t alloc_tpcs  = n_tpc;
                            int32_t explicit_tpc = -1;
                            if (k_spans >= 2u && n_tpc >= 2u) {
                                if (k_spans <= n_tpc) {
                                    const uint32_t base  = n_tpc / k_spans;
                                    const uint32_t rem   = n_tpc % k_spans;
                                    alloc_tpcs           = base + (si < rem ? 1u : 0u);
                                    explicit_tpc         = static_cast<int32_t>(t_cursor);
                                    t_cursor            += alloc_tpcs;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    alloc_tpcs   = 1u;
                                    explicit_tpc = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += sp.rows;
                                }
                            }
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(rs_wait, si > 0u, explicit_tpc);
                            fill_f8_post_mme_rescale_params_into(
                                dst, fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                io_va, io_va, rs_va, cs_va, n_dim, sp.rows, alloc_tpcs, false);
                            if (k_spans > n_tpc && n_tpc >= 2u) {
                                dst.box_size[0] = n_chunks;
                                dst.box_size[1] = sp.rows;
                            }
                        }
                        built_rs_ops += k_spans;
                    };

                    const uint64_t sub_tok_va    = lb.bkt_tok_va + uint64_t(span_base_row) * sizeof(int32_t);
                    const uint64_t sub_w_va      = tm_w_base_va + uint64_t(span_base_row) * sizeof(float);
                    const uint64_t sub_x_bkt_va  = lb.x_bkt_va + uint64_t(span_base_row) * h_row_bytes;
                    const uint64_t sub_x_f8_va   = lb.x_f8_va + uint64_t(span_base_row) * lp.hidden;
                    const uint64_t sub_x_rs_va   = lb.x_row_scale_va + uint64_t(span_base_row) * sizeof(float);
                    const uint64_t sub_gu_va     = lb.moe_gu_va + uint64_t(span_base_row) * up_row_bytes;
                    const uint64_t sub_act_va    = lb.moe_act_va + uint64_t(span_base_row) * act_row_bytes;
                    const uint64_t sub_act_f8_va = lb.act_f8_va + uint64_t(span_base_row) * lp.inter;
                    const uint64_t sub_act_rs_va = lb.act_row_scale_va + uint64_t(span_base_row) * sizeof(float);

                    const bool use_fused_gat_f8 = pi.use_fp8 && compact_moe_fused_gather_f8_on() &&
                                                  gather_va != 0ULL &&
                                                  (lp.hidden & 255u) == 0u && lp.hidden <= 6144u;
                    const bool use_fused_mid_tm = use_batch_rescale && compact_moe_fused_mid_on() &&
                                                  (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
                                                  lb.act_row_scale_va >= lb.x_row_scale_va &&
                                                  ((lb.act_row_scale_va - lb.x_row_scale_va) & 3ULL) == 0ULL &&
                                                  ((lb.act_row_scale_va - lb.x_row_scale_va) / sizeof(float)) <= 0xFFFFFFFFULL;

                    auto emit_tight_fused_mid = [&]() {
                        const uint32_t n_tpc = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        build_tight_m_rescale_runs(groups, span_eg_beg, span_eg_end, eff_n_local, h_tm_rs_runs);
                        const uint32_t k_runs = static_cast<uint32_t>(h_tm_rs_runs.size());
                        if (k_runs == 0u) return;

                        const uint64_t col_base_va =
                            has_merged_eplb_scales ? merged_sc->up_scale_va : fp8_scales.up_scale_va(lid, 0u);
                        const uint32_t col_stride_elems =
                            has_merged_eplb_scales
                                ? merged_sc->up_stride_elems
                                : static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float));
                        const auto mid_wait = do_up ? ::ge::ChainBarrierMode::kWaitMme
                                                    : ::ge::ChainBarrierMode::kNone;

                        std::array<uint32_t, 32> run_tpcs{};
                        std::array<uint32_t, 32> tpc_load{};
                        if (k_runs >= 2u && k_runs <= n_tpc) {
                            allocate_tight_m_rescale_tpcs(h_tm_rs_runs, n_tpc, run_tpcs);
                        }
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_runs; ++si) {
                            const TightMRescaleRun& r = h_tm_rs_runs[si];
                            const uint64_t r_gu_va  = lb.moe_gu_va + uint64_t(r.row_off) * up_row_bytes;
                            const uint64_t r_af8_va = lb.act_f8_va + uint64_t(r.row_off) * lp.inter;
                            const uint64_t r_xrs_va = lb.x_row_scale_va + uint64_t(r.row_off) * sizeof(float);
                            const uint64_t r_ars_va = lb.act_row_scale_va + uint64_t(r.row_off) * sizeof(float);
                            const uint64_t r_rw_va  = tm_w_base_va + uint64_t(r.row_off) * sizeof(float);

                            uint32_t alloc_tpcs  = n_tpc;
                            int32_t explicit_tpc = -1;
                            if (k_runs >= 2u && n_tpc >= 2u) {
                                if (k_runs <= n_tpc) {
                                    alloc_tpcs   = run_tpcs[si];
                                    explicit_tpc = static_cast<int32_t>(t_cursor);
                                    t_cursor    += alloc_tpcs;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    alloc_tpcs   = 1u;
                                    explicit_tpc = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += r.rows;
                                }
                            }
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(mid_wait, si > 0u, explicit_tpc);
                            if (!r.is_replica) {
                                const uint64_t exp_va = tm_exp_base_va + uint64_t(r.row_off) * sizeof(int32_t);
                                fill_fused_up_swiglu_q32_f8_params_into(
                                    dst, gather_va, gather_hash, gather_small_vlm,
                                    r_gu_va, col_base_va, col_stride_elems, eff_n_local,
                                    exp_va, r_af8_va, r_xrs_va, r_ars_va, r_rw_va,
                                    lp.inter, r.rows, 0u, /*mode6_flags=*/8u, alloc_tpcs);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[r.e_id - lp.n_local];
                                fill_fused_up_swiglu_q32_f8_params_into(
                                    dst, gather_va, gather_hash, gather_small_vlm,
                                    r_gu_va, rs.up_c_scale_va, 2u * lp.inter, 1u,
                                    lb.dummy_sc_va, r_af8_va, r_xrs_va, r_ars_va, r_rw_va,
                                    lp.inter, r.rows, 0u, /*mode6_flags=*/1u, alloc_tpcs);
                            }
                            if (k_runs > n_tpc && n_tpc >= 2u) {
                                dst.box_size[0] = r.rows;
                            }
                        }
                        built_rs_ops += k_runs;
                    };

                    // 1. Gather tightly packed active rows [span_base_row .. span_base_row + span_rows)
                    // (fused BF16 gather -> FP8_143 quant eliminates x_bkt HBM round-trip + 1 barrier).
                    if (do_gather) {
                        if (use_fused_gat_f8) {
                            const uint32_t gat_tpcs   = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                            const bool     skip_pad   = use_fused_mid_tm && use_batch_rescale;
                            fill_fused_gather_f8_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), lb.ffn_in_q8_va,
                                                             lb.rows, sub_tok_va, sub_x_f8_va, sub_x_rs_va,
                                                             lb.dummy_sc_va, lp.hidden, span_rows,
                                                             /*skip_inv_store=*/skip_pad,
                                                             /*enable_blk8_cyclic=*/true, gat_tpcs);
                        } else {
                            fill_gather_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), lb.ffn_in_q8_va, lb.rows,
                                                    sub_tok_va, sub_x_bkt_va, lb.dummy_sc_va, lp.hidden, span_rows);
                            if (pi.use_fp8) {
                                fill_bf16_to_f8_quant_params_into(begin_tpc_pipe(TilePipe::kOff, 0u),
                                                                  fp8_scales.row_va, fp8_scales.row_hash,
                                                                  fp8_scales.row_small_vlm, sub_x_bkt_va, sub_x_f8_va,
                                                                  sub_x_rs_va, lb.dummy_sc_va, lp.hidden, span_rows);
                            }
                        }
                    }

                    // 1b. Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP=1`):
                    //   Weight SRAM (45.0 MiB): slot_w1=b0, slot_w3=b1, slot_w2[0]=b0+tile, slot_w2[1]=b1+tile.
                    //   Activation SRAM (<1.5 MiB above banks): gu_sram[0..1], act_f8_sram[0..1].
                    //   Pipeline per expert k (b = k&1):
                    //     - Prologue: unpack_w13(0) -> MME0 w1(0) || MME1 w3(0) || TPC unpack_w2(0)
                    //     - Steady-state k:
                    //         TPC[0..m-1] fused_mid(k) (SRAM->SRAM) -> MME w2(k) (2-eng SRAM->HBM)
                    //         || TPC unpack_w13(k+1) -> MME0 w1(k+1) || MME1 w3(k+1) || TPC unpack_w2(k+1)
                    //     - Epilogue: 1 batched 24-TPC `down_rescale` over all active rows.
                    if (can_rmw3op_layer && phase == TightMChainPhase::kAll && sub_eg > 0u) {
                        constexpr uint8_t kRmwTpcW13  = 1u; // TPC SOB 1: slot_w1 + slot_w3 ready
                        constexpr uint8_t kRmwTpcW2_0 = 2u; // TPC SOB 2..3: slot_w2[0..1] ready
                        constexpr uint8_t kRmwTpcMid0 = 4u; // TPC SOB 4..5: act_f8_sram[0..1] ready, gu_sram[0..1] free
                        constexpr uint8_t kRmwMmeW1   = 1u; // MME SOB 1: w1 done (slot_w1 free, gu left ready)
                        constexpr uint8_t kRmwMmeW3   = 2u; // MME SOB 2: w3 done (slot_w3 free, gu right ready)
                        constexpr uint8_t kRmwMmeW2_0 = 3u; // MME SOB 3..4: w2[0..1] done (slot_w2[b]+act_f8[b] free)

                        auto rmw_tpc_w = [](uint8_t sob) noexcept -> uint32_t { return 1u << sob; };
                        auto rmw_mme_w = [](uint8_t sob) noexcept -> uint32_t {
                            return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + sob);
                        };

                        const uint64_t b0     = lp.up_bank_vas[0];
                        const uint64_t b1     = lp.up_bank_vas[1];
                        const uint64_t tile_b = lp.up_quad_tile_bytes;
                        const uint64_t rslots[4] = {b0, b1, b0 + tile_b, b1 + tile_b};
                        const uint32_t up_wait_gather = do_gather ? kWaitLegacyTpc0 : 0u;
                        const uint32_t n_tpc = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);

                        const bool rmw_can_hot = use_hot_fp8_tight_m && used_bmask != 0u &&
                                                 ((pi.tight_dual_up_hbm & used_bmask) == used_bmask) &&
                                                 ((pi.tight_hbm_mask & used_bmask) == used_bmask);
                        const HotFp8LayerState* rmw_hot_lst = rmw_can_hot ? hot_fp8_cache.layer_state(lid) : nullptr;

                        auto rmw_emit_w13_unpack = [&](uint32_t gi_in, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi_in].local_e;
                            if (compact_moe_fused_unpack_w13_on()) {
                                if (e_id < lp.n_local && lp.has_up_dual_slot0) {
                                    copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wait_mask),
                                                         lp.up_dual_fast_slot0[e_id]);
                                    return;
                                }
                                if (e_id >= lp.n_local) {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    if (rs.has_w13_dual) {
                                        copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wait_mask),
                                                             rs.w13_dual_slot0);
                                        return;
                                    }
                                }
                            }
                            auto emit_one_up = [&](bool is_w3, uint32_t wm) {
                                if (e_id < lp.n_local) {
                                    const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                                    if (lp.has_up_fast_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wm), lp.up_fast_slot0[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot0) {
                                        emit_exp_direct_explicit(lp.up_expands_slot0[ti], kRmwTpcW13, wm);
                                        return;
                                    }
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands : rs.w1_expands, kRmwTpcW13, wm);
                                    return;
                                }
                                const std::vector<::ge::TpcLaunchParams>* ex = nullptr;
                                uint64_t orig_va = 0ULL;
                                get_up_exp(e_id, is_w3, ex, orig_va);
                                emit_exp_to_slot_inplace_explicit(*ex, orig_va, rslots[is_w3 ? 1u : 0u], kRmwTpcW13, wm);
                            };
                            emit_one_up(false, wait_mask);
                            emit_one_up(true, 0u);
                        };
                        auto rmw_emit_w2_unpack = [&](uint32_t gi_in, uint32_t slot_idx, uint8_t sig_sob,
                                                      uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi_in].local_e;
                            if (e_id < lp.n_local) {
                                if (lp.has_dn_fast_quad) {
                                    copy_tpc_params_into(begin_tpc_explicit(sig_sob, wait_mask),
                                                         lp.down_fast_slot[slot_idx][e_id]);
                                    return;
                                }
                                if (lp.has_dn_quad_slots) {
                                    emit_exp_direct_explicit(lp.down_expands_slot[slot_idx][e_id], sig_sob, wait_mask);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (rs.has_dn_quad) {
                                    emit_exp_direct_explicit(rs.w2_expands_slot[slot_idx], sig_sob, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*d_ex, orig_va, rslots[slot_idx], sig_sob, wait_mask);
                        };

                        bool w13_sram_mme_used   = false;
                        bool w2_sram_mme_used[2] = {false, false};
                        bool mid_tpc_used[2]     = {false, false};
                        std::array<HotFp8ExpertSlot, 2> hot_cur{};
                        std::array<bool, 2>             is_hot_cur = {false, false};

                        auto rmw_emit_up = [&](uint32_t k_idx) {
                            const uint32_t b  = k_idx & 1u;
                            const uint32_t gi = eg_beg + k_idx;
                            const TightMExpertGroup& eg = groups[gi];
                            const TightMChunk& ch       = chunks[eg.chunk_beg];
                            const int bi                = tight_m_bucket_idx(ch.m_rows);
                            HotFp8ExpertSlot hsl{};
                            const bool hot = rmw_can_hot &&
                                             hot_fp8_cache.lookup_in_layer_slot(rmw_hot_lst, lid, eg.local_e, hsl);
                            is_hot_cur[b] = hot;
                            hot_cur[b]    = hsl;
                            if (hot) ++built_hot_hits;

                            if (!hot) {
                                const uint32_t w13_wait =
                                    w13_sram_mme_used ? (rmw_mme_w(kRmwMmeW1) | rmw_mme_w(kRmwMmeW3)) : 0u;
                                rmw_emit_w13_unpack(gi, w13_wait);
                            }
                            const uint8_t  mid_sob_b   = static_cast<uint8_t>(kRmwTpcMid0 + b);
                            const uint32_t gu_free_w   = mid_tpc_used[b] ? rmw_tpc_w(mid_sob_b) : 0u;
                            const uint32_t up_mme_wait = (hot ? 0u : rmw_tpc_w(kRmwTpcW13)) | gu_free_w |
                                                         ((k_idx == 0u) ? up_wait_gather : 0u);
                            const uint64_t a_va        = up_a_va(ch);
                            const uint64_t gu_va       = lp.rmw_gu_sram_va[b];
                            push_mme_explicit(hot ? &pi.tight_up_hbm_e0[bi] : &pi.tight_up_e0[bi],
                                              hot ? pi.tight_up_hbm_e0_fp[bi] : pi.tight_up_e0_fp[bi],
                                              a_va, hot ? hsl.w1_va : rslots[0], gu_va,
                                              kRmwMmeW1, up_mme_wait);
                            push_mme_explicit(hot ? &pi.tight_up_hbm_e1[bi] : &pi.tight_up_e1[bi],
                                              hot ? pi.tight_up_hbm_e1_fp[bi] : pi.tight_up_e1_fp[bi],
                                              a_va, hot ? hsl.w3_va : rslots[1], gu_va + uint64_t(lp.inter) * 2ULL,
                                              kRmwMmeW3, up_mme_wait);
                            if (!hot) {
                                w13_sram_mme_used = true;
                                const uint8_t  w2_tpc_sob  = static_cast<uint8_t>(kRmwTpcW2_0 + b);
                                const uint8_t  w2_mme_sob  = static_cast<uint8_t>(kRmwMmeW2_0 + b);
                                const uint32_t w2_slot_w   = w2_sram_mme_used[b] ? rmw_mme_w(w2_mme_sob) : 0u;
                                rmw_emit_w2_unpack(gi, 2u + b, w2_tpc_sob, w2_slot_w);
                            }
                        };

                        auto rmw_emit_mid_and_down = [&](uint32_t k_idx) {
                            const uint32_t b  = k_idx & 1u;
                            const uint32_t gi = eg_beg + k_idx;
                            const TightMExpertGroup& eg = groups[gi];
                            const TightMChunk& ch       = chunks[eg.chunk_beg];
                            const int bi                = tight_m_bucket_idx(ch.m_rows);
                            const bool hot              = is_hot_cur[b];
                            const HotFp8ExpertSlot& hsl = hot_cur[b];
                            const uint8_t mid_sob_b     = static_cast<uint8_t>(kRmwTpcMid0 + b);
                            const uint8_t w2_tpc_sob    = static_cast<uint8_t>(kRmwTpcW2_0 + b);
                            const uint8_t w2_mme_sob    = static_cast<uint8_t>(kRmwMmeW2_0 + b);

                            const uint32_t mid_wait = rmw_mme_w(kRmwMmeW1) | rmw_mme_w(kRmwMmeW3) |
                                                      (w2_sram_mme_used[b] ? rmw_mme_w(w2_mme_sob) : 0u);
                            const uint64_t cs_va = (eg.local_e < lp.n_local)
                                                       ? fp8_scales.up_scale_va(lid, eg.local_e)
                                                       : (*rep_slots)[eg.local_e - lp.n_local].up_c_scale_va;
                            const uint64_t r_xrs_va = lp.x_row_scale_va + uint64_t(ch.row_off) * sizeof(float);
                            const uint64_t r_ars_va = lp.act_row_scale_va + uint64_t(ch.row_off) * sizeof(float);
                            const uint64_t r_rw_va  = tm_w_base_va + uint64_t(ch.row_off) * sizeof(float);
                            fill_fused_up_swiglu_q32_f8_params_into(
                                begin_tpc_explicit(mid_sob_b, mid_wait),
                                gather_va, gather_hash, gather_small_vlm,
                                lp.rmw_gu_sram_va[b], cs_va, 2u * lp.inter, 1u,
                                lp.dummy_sc_va, lp.rmw_act_f8_sram_va[b], r_xrs_va, r_ars_va, r_rw_va,
                                lp.inter, ch.m_rows, 0u, /*mode6_flags=*/1u,
                                std::min<uint32_t>(ch.m_rows, n_tpc));
                            mid_tpc_used[b] = true;

                            const uint32_t dn_mme_wait = rmw_tpc_w(mid_sob_b) | (hot ? 0u : rmw_tpc_w(w2_tpc_sob));
                            push_mme_explicit(hot ? &pi.tight_down_hbm[bi] : &pi.tight_down[bi],
                                              hot ? pi.tight_down_hbm_fp[bi] : pi.tight_down_fp[bi],
                                              lp.rmw_act_f8_sram_va[b], hot ? hsl.w2_va : rslots[2u + b],
                                              dn_c_va(ch), w2_mme_sob, dn_mme_wait);
                            w2_sram_mme_used[b] = true;
                        };

                        rmw_emit_up(0u);
                        for (uint32_t k = 0u; k < sub_eg; ++k) {
                            rmw_emit_mid_and_down(k);
                            if (k + 1u < sub_eg) {
                                rmw_emit_up(k + 1u);
                            }
                        }
                        if (do_dn_rs) {
                            emit_tight_rescales(/*is_up=*/false);
                        }
                        return;
                    }

                    // 2. Up projections (w1, w3) across active experts only, with 4-slot quad-SRAM Dual-MME overlap.
                    bool up_used_explicit_sram = false;
                    uint32_t up_slot_mme_wait_mask[4] = {0u, 0u, 0u, 0u};
                    if (do_up) {
                    const uint32_t up_wait_gather = do_gather ? kWaitLegacyTpc0 : 0u;
                    const bool up_banks_ok = lp.up_bank_vas.size() >= 2u &&
                                             lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                                             lp.up_bank_vas[0] != lp.up_bank_vas[1];
                    const bool can_dual_up = up_banks_ok && used_bmask != 0u &&
                                             ((pi.tight_dual_up & used_bmask) == used_bmask);
                    if (can_dual_up) {
                        const uint64_t b0 = lp.up_bank_vas[0];
                        const uint64_t b1 = lp.up_bank_vas[1];
                        const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                        const uint64_t fp8_tile_bytes = (lp.up_quad_tile_bytes != 0ULL)
                                                            ? lp.up_quad_tile_bytes
                                                            : detail::align_up_256(uint64_t(lp.hidden) * uint64_t(lp.inter));
                        const bool use_quad = pi.use_fp8 && sub_eg >= 2u && bank_gap >= 2ULL * fp8_tile_bytes;
                        const uint64_t slots[4] = {
                            b0, b1,
                            use_quad ? (b0 + fp8_tile_bytes) : b0,
                            use_quad ? (b1 + fp8_tile_bytes) : b1,
                        };
                        const auto entry_w = (prev_grp == ::ge::kScalGroupTpc)
                                                 ? ::ge::ChainBarrierMode::kWaitTpc
                                                 : (prev_grp == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                                    : ::ge::ChainBarrierMode::kNone);
                        auto emit_up_pair_exp = [&](uint32_t gi, uint32_t slot_half, ::ge::ChainBarrierMode w) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                const uint32_t ti = e_id * 2u;
                                if (slot_half == 0u && lp.has_up_slot0) {
                                    emit_exp_direct(lp.up_expands_slot0[ti], w, false);
                                    emit_exp_direct(lp.up_expands_slot0[ti + 1u], w, true);
                                    return;
                                }
                                if (slot_half == 1u && lp.has_up_slot1) {
                                    emit_exp_direct(lp.up_expands_slot1[ti], w, false);
                                    emit_exp_direct(lp.up_expands_slot1[ti + 1u], w, true);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (slot_half == 0u) {
                                    emit_exp_direct(rs.w1_expands, w, false);
                                    emit_exp_direct(rs.w3_expands, w, true);
                                    return;
                                }
                                if (slot_half == 1u && rs.has_up_slot1) {
                                    emit_exp_direct(rs.w1_expands_slot1, w, false);
                                    emit_exp_direct(rs.w3_expands_slot1, w, true);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* e1 = nullptr;
                            const std::vector<::ge::TpcLaunchParams>* e3 = nullptr;
                            uint64_t o1 = 0ULL, o3 = 0ULL;
                            get_up_exp(e_id, false, e1, o1);
                            get_up_exp(e_id, true, e3, o3);
                            emit_exp_to_slot_inplace(*e1, o1, slots[slot_half * 2u], w, false);
                            emit_exp_to_slot_inplace(*e3, o3, slots[slot_half * 2u + 1u], w, true);
                        };
                        auto emit_up_one_exp_explicit = [&](uint32_t gi, bool is_w3, uint32_t slot_half,
                                                            uint8_t sig_slot, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                                if (slot_half == 0u) {
                                    if (lp.has_up_fast_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_fast_slot0[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot0) {
                                        emit_exp_direct_explicit(lp.up_expands_slot0[ti], sig_slot, wait_mask);
                                        return;
                                    }
                                } else if (slot_half == 1u) {
                                    if (lp.has_up_fast_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_fast_slot1[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot1) {
                                        emit_exp_direct_explicit(lp.up_expands_slot1[ti], sig_slot, wait_mask);
                                        return;
                                    }
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (slot_half == 0u) {
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands : rs.w1_expands, sig_slot, wait_mask);
                                    return;
                                }
                                if (slot_half == 1u && rs.has_up_slot1) {
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands_slot1 : rs.w1_expands_slot1,
                                                             sig_slot, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_up_exp(e_id, is_w3, ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*ex, orig_va,
                                                              slots[slot_half * 2u + (is_w3 ? 1u : 0u)],
                                                              sig_slot, wait_mask);
                        };
                        const bool use_true_up = compact_moe_true_overlap_on() && pi.use_fp8;
                        const bool can_hot_up  = use_true_up && use_hot_fp8_tight_m && used_bmask != 0u &&
                                                 ((pi.tight_dual_up_hbm & used_bmask) == used_bmask);
                        if (use_true_up) {
                            // True per-slot explicit-SOB ping-pong + Hot-Expert HBM FP8 fast-path:
                            //   1. Cached hot experts run FIRST directly from HBM FP8 (`mem_b=HBM`, MME SOB 0,
                            //      zero TPC unpack ops, zero SRAM slots) while 24 TPCs concurrently pre-unpack
                            //      the first cold experts into Quad-SRAM slots [0..3]!
                            //   2. Cold experts ping-pong across Quad-SRAM slots [0..3] via dedicated SOBs 1..4.
                            uint32_t cold_cnt = sub_eg;
                            if (can_hot_up) {
                                const HotFp8LayerState* hot_lst = hot_fp8_cache.layer_state(lid);
                                h_tm_hot_gis.clear();
                                h_tm_hot_slots.clear();
                                h_tm_cold_gis.clear();
                                HotFp8ExpertSlot hot_sl{};
                                for (uint32_t p = 0u; p < sub_eg; ++p) {
                                    const uint32_t gi = eg_beg + p;
                                    if (hot_fp8_cache.lookup_in_layer_slot(hot_lst, lid, groups[gi].local_e, hot_sl)) {
                                        h_tm_hot_gis.push_back(gi);
                                        h_tm_hot_slots.push_back(hot_sl);
                                    } else {
                                        h_tm_cold_gis.push_back(gi);
                                    }
                                }
                                const uint32_t hot_cnt = static_cast<uint32_t>(h_tm_hot_gis.size());
                                built_hot_hits += hot_cnt;
                                for (uint32_t hi = 0u; hi < hot_cnt; ++hi) {
                                    const TightMExpertGroup& eg = groups[h_tm_hot_gis[hi]];
                                    const HotFp8ExpertSlot& hot = h_tm_hot_slots[hi];
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == eg.chunk_beg) ? up_wait_gather : 0u;
                                        push_mme_explicit(&pi.tight_up_hbm_e0[bi], pi.tight_up_hbm_e0_fp[bi],
                                                          up_a_va(ch), hot.w1_va, up_c_va(ch, false),
                                                          /*sig_slot=*/0u, wm);
                                    }
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == eg.chunk_beg) ? up_wait_gather : 0u;
                                        push_mme_explicit(&pi.tight_up_hbm_e1[bi], pi.tight_up_hbm_e1_fp[bi],
                                                          up_a_va(ch), hot.w3_va, up_c_va(ch, true),
                                                          /*sig_slot=*/0u, wm);
                                    }
                                }
                                cold_cnt = static_cast<uint32_t>(h_tm_cold_gis.size());
                            }
                            const bool cold_use_quad = use_quad && cold_cnt >= 2u;
                            const bool use_fused_w13 = compact_moe_fused_unpack_w13_on() && lp.has_up_dual_slot0 &&
                                                       (!cold_use_quad || lp.has_up_dual_slot1);
                            const bool use_pair_up = compact_moe_pair_unpack_up_on(lp.rows) && cold_use_quad &&
                                                     lp.has_up_pair_tmpl &&
                                                     (fp8_tile_bytes == uint64_t(lp.hidden) * uint64_t(lp.inter));
                            auto stamp_pair_unpack = [&](::ge::TpcLaunchParams& dst,
                                                         const ::ge::TpcLaunchParams& tmpl,
                                                         const CompactMoeLayerPlan::PairUnpackSrc& s0_src,
                                                         const CompactMoeLayerPlan::PairUnpackSrc& s1_src,
                                                         uint64_t out0_va, uint64_t out1_va) {
                                copy_tpc_params_into(dst, tmpl);
                                auto set_va = [](::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
                                    bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                                    bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
                                };
                                set_va(dst.tensors[0], s0_src.packed_va);
                                set_va(dst.tensors[1], s0_src.scale_va);
                                set_va(dst.tensors[2], out0_va);
                                set_va(dst.tensors[3], s0_src.code_va);
                                set_va(dst.tensors[4], s0_src.dummy_scale_va);
                                set_va(dst.tensors[5], s1_src.packed_va);
                                set_va(dst.tensors[6], s1_src.scale_va);
                                set_va(dst.tensors[7], out1_va);
                                set_va(dst.tensors[8], s1_src.code_va);
                            };
                            auto get_up_pair_src = [&](uint32_t e_id) noexcept
                                -> const CompactMoeLayerPlan::PairUnpackSrc* {
                                if (e_id < lp.n_local) {
                                    return (e_id < lp.up_pair_src.size() && lp.up_pair_src[e_id].valid)
                                               ? &lp.up_pair_src[e_id]
                                               : nullptr;
                                }
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                return rs.up_pair_src.valid ? &rs.up_pair_src : nullptr;
                            };
                            auto try_emit_up_dual_explicit = [&](uint32_t gi_in, uint32_t slot_half, uint8_t sig_slot,
                                                                 uint32_t wait_mask) -> bool {
                                const uint32_t e_id = groups[gi_in].local_e;
                                if (e_id < lp.n_local) {
                                    if (slot_half == 0u && lp.has_up_dual_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_dual_fast_slot0[e_id]);
                                        return true;
                                    }
                                    if (slot_half == 1u && lp.has_up_dual_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_dual_fast_slot1[e_id]);
                                        return true;
                                    }
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    if (slot_half == 0u && rs.has_w13_dual) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             rs.w13_dual_slot0);
                                        return true;
                                    }
                                    if (slot_half == 1u && rs.has_w13_dual_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             rs.w13_dual_slot1);
                                        return true;
                                    }
                                }
                                return false;
                            };
                            up_used_explicit_sram = true;
                            uint32_t slot_mme_wait_mask[4] = {0u, 0u, 0u, 0u};
                            for (uint32_t p = 0u; p < cold_cnt;) {
                                // 2-Expert Dual-Slot Batched SRAM Unpack + 4-GEMM B2B Dual-MME Burst:
                                // Unpacks E0(w1->b0, w3->b0+tile) + E1(w1->b1, w3->b1+tile) in ONE Mode-3 24-TPC
                                // launch, then fires 4 back-to-back FP8 GEMMs across MME0 (Bank 0) & MME1 (Bank 1).
                                // Both MME0 GEMMs signal `slot_mme_sob(0)` and both MME1 GEMMs signal `slot_mme_sob(1)`,
                                // halving MON_ARM+FENCE wait packets per pair (48 vs 96) and guaranteeing exact
                                // per-slot wait masks even when mixed with odd tails or non-contiguous replicas.
                                if (use_pair_up && (p + 1u < cold_cnt)) {
                                    const uint32_t gi0 = can_hot_up ? h_tm_cold_gis[p] : (eg_beg + p);
                                    const uint32_t gi1 = can_hot_up ? h_tm_cold_gis[p + 1u] : (eg_beg + p + 1u);
                                    const TightMExpertGroup& eg0 = groups[gi0];
                                    const TightMExpertGroup& eg1 = groups[gi1];
                                    const auto* src0 = get_up_pair_src(eg0.local_e);
                                    const auto* src1 = get_up_pair_src(eg1.local_e);
                                    if (src0 != nullptr && src1 != nullptr &&
                                        eg0.chunk_beg < eg0.chunk_end && eg1.chunk_beg < eg1.chunk_end) {
                                        const uint32_t pair_wait =
                                            slot_mme_wait_mask[0] | slot_mme_wait_mask[1] |
                                            slot_mme_wait_mask[2] | slot_mme_wait_mask[3];
                                        stamp_pair_unpack(begin_tpc_explicit(slot_tpc_sob(0u), pair_wait),
                                                          lp.up_pair_tmpl, *src0, *src1, slots[0], slots[1]);
                                        // Burst 1: MME0 E0.w1 (slots[0]=b0) || MME1 E1.w1 (slots[1]=b1)
                                        for (uint32_t ci = eg0.chunk_beg; ci < eg0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            const uint32_t wm = (ci == eg0.chunk_beg) ? (slot_tpc_wait(0u) | up_wait_gather) : 0u;
                                            push_mme_explicit(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                              up_a_va(ch), slots[0], up_c_va(ch, false),
                                                              slot_mme_sob(0u), wm);
                                        }
                                        for (uint32_t ci = eg1.chunk_beg; ci < eg1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            const uint32_t wm = (ci == eg1.chunk_beg) ? (slot_tpc_wait(0u) | up_wait_gather) : 0u;
                                            push_mme_explicit(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                              up_a_va(ch), slots[1], up_c_va(ch, false),
                                                              slot_mme_sob(1u), wm);
                                        }
                                        // Burst 2 (back-to-back, zero extra TPC wait): MME0 E0.w3 (slots[2]) || MME1 E1.w3 (slots[3])
                                        for (uint32_t ci = eg0.chunk_beg; ci < eg0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_explicit(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                              up_a_va(ch), slots[2], up_c_va(ch, true),
                                                              slot_mme_sob(0u), 0u);
                                        }
                                        for (uint32_t ci = eg1.chunk_beg; ci < eg1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_explicit(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                              up_a_va(ch), slots[3], up_c_va(ch, true),
                                                              slot_mme_sob(1u), 0u);
                                        }
                                        const uint32_t w_e0 = slot_mme_wait(0u);
                                        const uint32_t w_e1 = slot_mme_wait(1u);
                                        slot_mme_wait_mask[0]    = w_e0;
                                        slot_mme_wait_mask[2]    = w_e0;
                                        slot_mme_wait_mask[1]    = w_e1;
                                        slot_mme_wait_mask[3]    = w_e1;
                                        up_slot_mme_wait_mask[0] |= w_e0;
                                        up_slot_mme_wait_mask[2] |= w_e0;
                                        up_slot_mme_wait_mask[1] |= w_e1;
                                        up_slot_mme_wait_mask[3] |= w_e1;
                                        p += 2u;
                                        continue;
                                    }
                                }

                                const uint32_t gi       = can_hot_up ? h_tm_cold_gis[p] : (eg_beg + p);
                                const uint32_t cur_half = cold_use_quad ? (p & 1u) : 0u;
                                const uint32_t s0       = cur_half * 2u;
                                const uint32_t s1       = s0 + 1u;
                                const TightMExpertGroup& eg = groups[gi];

                                const uint32_t dual_wait = slot_mme_wait_mask[s0] | slot_mme_wait_mask[s1];
                                if (use_fused_w13 && try_emit_up_dual_explicit(gi, cur_half, slot_tpc_sob(s0), dual_wait)) {
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == eg.chunk_beg) ? (slot_tpc_wait(s0) | up_wait_gather) : 0u;
                                        push_mme_explicit(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                          up_a_va(ch), slots[s0], up_c_va(ch, false),
                                                          slot_mme_sob(s0), wm);
                                    }
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == eg.chunk_beg) ? (slot_tpc_wait(s0) | up_wait_gather) : 0u;
                                        push_mme_explicit(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                          up_a_va(ch), slots[s1], up_c_va(ch, true),
                                                          slot_mme_sob(s1), wm);
                                    }
                                    slot_mme_wait_mask[s0]    = slot_mme_wait(s0);
                                    up_slot_mme_wait_mask[s0] |= slot_mme_wait(s0);
                                    slot_mme_wait_mask[s1]    = slot_mme_wait(s1);
                                    up_slot_mme_wait_mask[s1] |= slot_mme_wait(s1);
                                    ++p;
                                    continue;
                                }

                                emit_up_one_exp_explicit(gi, false, cur_half, slot_tpc_sob(s0), slot_mme_wait_mask[s0]);
                                for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    const uint32_t wm = (ci == eg.chunk_beg) ? (slot_tpc_wait(s0) | up_wait_gather) : 0u;
                                    push_mme_explicit(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                      up_a_va(ch), slots[s0], up_c_va(ch, false),
                                                      slot_mme_sob(s0), wm);
                                }
                                slot_mme_wait_mask[s0]    = slot_mme_wait(s0);
                                up_slot_mme_wait_mask[s0] |= slot_mme_wait(s0);

                                emit_up_one_exp_explicit(gi, true, cur_half, slot_tpc_sob(s1), slot_mme_wait_mask[s1]);
                                for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    const uint32_t wm = (ci == eg.chunk_beg) ? (slot_tpc_wait(s1) | up_wait_gather) : 0u;
                                    push_mme_explicit(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                      up_a_va(ch), slots[s1], up_c_va(ch, true),
                                                      slot_mme_sob(s1), wm);
                                }
                                slot_mme_wait_mask[s1]    = slot_mme_wait(s1);
                                up_slot_mme_wait_mask[s1] |= slot_mme_wait(s1);
                                ++p;
                            }
                        } else if (use_quad) {
                            emit_up_pair_exp(eg_beg, 0u, entry_w);
                            for (uint32_t p = 0u; p < sub_eg; ++p) {
                                const uint32_t cur_half = p & 1u;
                                const uint32_t nxt_half = (p + 1u) & 1u;
                                const uint32_t cur_grp  = cur_half * 2u;
                                const TightMExpertGroup& eg = groups[eg_beg + p];
                                if (p + 1u < sub_eg) {
                                    const auto exp_w = (p == 0u) ? ::ge::ChainBarrierMode::kNone
                                                                 : ::ge::ChainBarrierMode::kWaitMme;
                                    emit_up_pair_exp(eg_beg + p + 1u, nxt_half, exp_w);
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        push_mme_raw(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                     up_a_va(ch), slots[cur_grp],
                                                     up_c_va(ch, false), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        push_mme_raw(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                     up_a_va(ch), slots[cur_grp + 1u],
                                                     up_c_va(ch, true), ::ge::ChainBarrierMode::kWaitTpc, true);
                                    }
                                } else {
                                    bool first_mme = true;
                                    for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        push_mme_raw(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                     up_a_va(ch), slots[cur_grp],
                                                     up_c_va(ch, false), ::ge::ChainBarrierMode::kWaitTpc, !first_mme);
                                        first_mme = false;
                                        push_mme_raw(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                     up_a_va(ch), slots[cur_grp + 1u],
                                                     up_c_va(ch, true), ::ge::ChainBarrierMode::kWaitTpc, true);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t p = 0u; p < sub_eg; ++p) {
                                const TightMExpertGroup& eg = groups[eg_beg + p];
                                const auto exp_w = (p == 0u) ? entry_w : ::ge::ChainBarrierMode::kWaitMme;
                                emit_up_pair_exp(eg_beg + p, 0u, exp_w);
                                bool first_mme = true;
                                for (uint32_t ci = eg.chunk_beg; ci < eg.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    push_mme_raw(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi],
                                                 up_a_va(ch), slots[0],
                                                 up_c_va(ch, false), ::ge::ChainBarrierMode::kWaitTpc, !first_mme);
                                    first_mme = false;
                                    push_mme_raw(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi],
                                                 up_a_va(ch), slots[1],
                                                 up_c_va(ch, true), ::ge::ChainBarrierMode::kWaitTpc, true);
                                }
                            }
                        }
                    } else {
                        const bool can_hot_up_s = use_hot_fp8_tight_m && used_bmask != 0u &&
                                                  ((pi.tight_hbm_mask & used_bmask) == used_bmask);
                        std::vector<TightSingleTile> up_tiles;
                        up_tiles.reserve(size_t(sub_eg) * 2u);
                        for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
                            const TightMExpertGroup& eg = groups[gi];
                            if (can_hot_up_s) {
                                HotFp8ExpertSlot hot{};
                                if (hot_fp8_cache.lookup_slot(lid, eg.local_e, hot)) {
                                    up_tiles.push_back(TightSingleTile{nullptr, hot.w1_va, hot.w1_va,
                                                                       eg.chunk_beg, eg.chunk_end, true, false, true});
                                    up_tiles.push_back(TightSingleTile{nullptr, hot.w3_va, hot.w3_va,
                                                                       eg.chunk_beg, eg.chunk_end, true, true, true});
                                    ++built_hot_hits;
                                    continue;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* e1 = nullptr;
                            const std::vector<::ge::TpcLaunchParams>* e3 = nullptr;
                            uint64_t o1 = 0ULL, o3 = 0ULL;
                            get_up_exp(eg.local_e, false, e1, o1);
                            get_up_exp(eg.local_e, true, e3, o3);
                            const uint64_t w1_va = up_banks_ok ? lp.up_bank_vas[0] : o1;
                            const uint64_t w3_va = up_banks_ok ? lp.up_bank_vas[1] : o3;
                            up_tiles.push_back(TightSingleTile{e1, w1_va, o1, eg.chunk_beg, eg.chunk_end, true, false, false});
                            up_tiles.push_back(TightSingleTile{e3, w3_va, o3, eg.chunk_beg, eg.chunk_end, true, true, false});
                        }
                        emit_single_tiles(up_tiles);
                    }
                    } // end if (do_up)
                    if (do_mid) {
                        if (use_fused_mid_tm) {
                            // 2b+3+3b fused: single 24-TPC pass (Up-Rescale + SwiGLU+Q32 + FP8_143 row quant).
                            emit_tight_fused_mid();
                        } else {
                            if (pi.use_fp8) {
                                emit_tight_rescales(/*is_up=*/true);
                            }

                            // 3. Single SwiGLU over tightly packed `span_rows`.
                            fill_swiglu_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), swiglu_va, swiglu_hash,
                                                    swiglu_small_vlm, sub_gu_va, sub_w_va, sub_act_va, lp.inter,
                                                    span_rows);
                            if (pi.use_fp8) {
                                fill_bf16_to_f8_quant_params_into(begin_tpc_pipe(TilePipe::kOff, 0u),
                                                                  fp8_scales.row_va, fp8_scales.row_hash,
                                                                  fp8_scales.row_small_vlm, sub_act_va, sub_act_f8_va,
                                                                  sub_act_rs_va, lb.dummy_sc_va, lp.inter, span_rows);
                            }
                        }
                    }

                    // 4. Down projections (w2) across active experts only, paired by matching bucket height
                    // for balanced Dual-MME + 4-slot quad-SRAM overlap.
                    if (do_down) {
                    const uint32_t dn_wait_mid = do_mid ? kWaitLegacyTpc0 : 0u;
                    const bool dn_banks_ok = lp.down_bank_vas.size() >= 2u &&
                                             lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                                             lp.down_bank_vas[0] != lp.down_bank_vas[1];
                    const bool can_dual_dn = dn_banks_ok && dn_sub_eg >= 2u && dn_used_bmask != 0u &&
                                             ((pi.tight_dual_down & dn_used_bmask) == dn_used_bmask);
                    if (can_dual_dn) {
                        const uint64_t b0 = lp.down_bank_vas[0];
                        const uint64_t b1 = lp.down_bank_vas[1];
                        const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                        const uint64_t fp8_tile_bytes = (lp.dn_quad_tile_bytes != 0ULL)
                                                            ? lp.dn_quad_tile_bytes
                                                            : detail::align_up_256(uint64_t(lp.inter) * uint64_t(lp.hidden));
                        const uint32_t n_pairs  = dn_sub_eg / 2u;
                        const bool has_odd_tail = (dn_sub_eg & 1u) != 0u;
                        const bool use_true_dn  = compact_moe_true_overlap_on() && pi.use_fp8;
                        const bool use_quad     = pi.use_fp8 &&
                                                  (n_pairs >= 2u || (use_true_dn && n_pairs == 1u && has_odd_tail)) &&
                                                  bank_gap >= 2ULL * fp8_tile_bytes;
                        const uint64_t slots[4] = {
                            b0, b1,
                            use_quad ? (b0 + fp8_tile_bytes) : b0,
                            use_quad ? (b1 + fp8_tile_bytes) : b1,
                        };
                        const auto entry_w = (prev_grp == ::ge::kScalGroupTpc)
                                                 ? ::ge::ChainBarrierMode::kWaitTpc
                                                 : (prev_grp == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                                    : ::ge::ChainBarrierMode::kNone);
                        auto emit_dn_one_exp = [&](uint32_t gi, uint32_t slot_idx,
                                                   ::ge::ChainBarrierMode w, bool first_same) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                if ((slot_idx < 2u && lp.has_dn_base_slots) ||
                                    (slot_idx >= 2u && lp.has_dn_quad_slots)) {
                                    emit_exp_direct(lp.down_expands_slot[slot_idx][e_id], w, first_same);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if ((slot_idx < 2u && rs.has_dn_base) || (slot_idx >= 2u && rs.has_dn_quad)) {
                                    emit_exp_direct(rs.w2_expands_slot[slot_idx], w, first_same);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace(*d_ex, orig_va, slots[slot_idx], w, first_same);
                        };
                        auto emit_dn_one_exp_explicit = [&](uint32_t gi, uint32_t slot_idx,
                                                            uint8_t sig_slot, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                if ((slot_idx < 2u && lp.has_dn_fast_base) ||
                                    (slot_idx >= 2u && lp.has_dn_fast_quad)) {
                                    copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                         lp.down_fast_slot[slot_idx][e_id]);
                                    return;
                                }
                                if ((slot_idx < 2u && lp.has_dn_base_slots) ||
                                    (slot_idx >= 2u && lp.has_dn_quad_slots)) {
                                    emit_exp_direct_explicit(lp.down_expands_slot[slot_idx][e_id], sig_slot, wait_mask);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if ((slot_idx < 2u && rs.has_dn_base) || (slot_idx >= 2u && rs.has_dn_quad)) {
                                    emit_exp_direct_explicit(rs.w2_expands_slot[slot_idx], sig_slot, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*d_ex, orig_va, slots[slot_idx], sig_slot, wait_mask);
                        };
                        auto emit_dn_pair_exp = [&](uint32_t gi0, uint32_t gi1, uint32_t slot_half,
                                                    ::ge::ChainBarrierMode w) {
                            emit_dn_one_exp(gi0, slot_half * 2u, w, false);
                            emit_dn_one_exp(gi1, slot_half * 2u + 1u, w, true);
                        };
                        uint32_t odd_tail_slot  = 0u;
                        bool odd_tail_preloaded = false;
                        if (use_true_dn) {
                            // True per-slot explicit-SOB ping-pong for Down (w2) + Hot-Expert HBM FP8 fast-path:
                            //   1. Cached hot experts run FIRST directly from HBM FP8 (Dual-MME pairs + optional
                            //      2-engine odd tail on MME SOB 0, zero TPC unpack ops, zero SRAM slots) while
                            //      24 TPCs pre-unpack the first cold Down experts into Quad-SRAM [0..3]!
                            //   2. Cold Down experts ping-pong across Quad-SRAM slots [0..3] via SOBs 1..4.
                            const bool can_hot_dn = use_hot_fp8_tight_m && dn_used_bmask != 0u &&
                                                    ((pi.tight_dual_down_hbm & dn_used_bmask) == dn_used_bmask) &&
                                                    ((pi.tight_hbm_mask & dn_used_bmask) == dn_used_bmask);
                            uint32_t cold_cnt = dn_sub_eg;
                            if (can_hot_dn) {
                                const HotFp8LayerState* hot_lst = hot_fp8_cache.layer_state(lid);
                                h_tm_hot_gis.clear();
                                h_tm_hot_slots.clear();
                                h_tm_cold_gis.clear();
                                HotFp8ExpertSlot hot_sl{};
                                for (uint32_t p = 0u; p < dn_sub_eg; ++p) {
                                    const uint32_t gi = dn_eg_beg + p;
                                    if (hot_fp8_cache.lookup_in_layer_slot(hot_lst, lid, groups[gi].local_e, hot_sl)) {
                                        h_tm_hot_gis.push_back(gi);
                                        h_tm_hot_slots.push_back(hot_sl);
                                    } else {
                                        h_tm_cold_gis.push_back(gi);
                                    }
                                }
                                const uint32_t hot_cnt   = static_cast<uint32_t>(h_tm_hot_gis.size());
                                const uint32_t hot_pairs = hot_cnt / 2u;
                                for (uint32_t p = 0u; p < hot_pairs; ++p) {
                                    const TightMExpertGroup& e0 = groups[h_tm_hot_gis[2u * p]];
                                    const TightMExpertGroup& e1 = groups[h_tm_hot_gis[2u * p + 1u]];
                                    const HotFp8ExpertSlot& h0  = h_tm_hot_slots[2u * p];
                                    const HotFp8ExpertSlot& h1  = h_tm_hot_slots[2u * p + 1u];
                                    for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == e0.chunk_beg) ? dn_wait_mid : 0u;
                                        push_mme_explicit(&pi.tight_down_hbm_e0[bi], pi.tight_down_hbm_e0_fp[bi],
                                                          dn_a_va(ch), h0.w2_va, dn_c_va(ch),
                                                          /*sig_slot=*/0u, wm);
                                    }
                                    for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == e1.chunk_beg) ? dn_wait_mid : 0u;
                                        push_mme_explicit(&pi.tight_down_hbm_e1[bi], pi.tight_down_hbm_e1_fp[bi],
                                                          dn_a_va(ch), h1.w2_va, dn_c_va(ch),
                                                          /*sig_slot=*/0u, wm);
                                    }
                                }
                                if ((hot_cnt & 1u) != 0u) {
                                    const TightMExpertGroup& et = groups[h_tm_hot_gis[hot_cnt - 1u]];
                                    const HotFp8ExpertSlot& ht  = h_tm_hot_slots[hot_cnt - 1u];
                                    for (uint32_t ci = et.chunk_beg; ci < et.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        const uint32_t wm = (ci == et.chunk_beg) ? dn_wait_mid : 0u;
                                        push_mme_explicit(&pi.tight_down_hbm[bi], pi.tight_down_hbm_fp[bi],
                                                          dn_a_va(ch), ht.w2_va, dn_c_va(ch),
                                                          /*sig_slot=*/0u, wm);
                                    }
                                }
                                cold_cnt = static_cast<uint32_t>(h_tm_cold_gis.size());
                            }

                            const uint32_t cold_pairs    = cold_cnt / 2u;
                            const bool     cold_has_odd  = (cold_cnt & 1u) != 0u;
                            const bool     cold_use_quad = use_quad && (cold_pairs >= 2u ||
                                                                        (cold_pairs == 1u && cold_has_odd));
                            constexpr uint32_t kAllMmeSobMask =
                                ((1u << ::ge::ChainSyncConfig::kNumMmeSobs) - 1u) << ::ge::ChainSyncConfig::kNumTpcSobs;
                            const bool dn_same_banks =
                                lp.up_bank_vas.size() >= 2u &&
                                lp.down_bank_vas[0] == lp.up_bank_vas[0] &&
                                lp.down_bank_vas[1] == lp.up_bank_vas[1];
                            auto dn_init_slot_wait = [&](uint32_t s) noexcept -> uint32_t {
                                if (!do_up) return 0u;
                                if (!up_used_explicit_sram || !dn_same_banks) return kAllMmeSobMask;
                                return up_slot_mme_wait_mask[s];
                            };
                            const bool use_pair_dn = compact_moe_pair_unpack_down_on(lp.rows) && lp.has_dn_pair_tmpl;
                            auto get_dn_pair_src = [&](uint32_t e_id) noexcept
                                -> const CompactMoeLayerPlan::PairUnpackSrc* {
                                if (e_id < lp.n_local) {
                                    return (e_id < lp.dn_pair_src.size() && lp.dn_pair_src[e_id].valid)
                                               ? &lp.dn_pair_src[e_id]
                                               : nullptr;
                                }
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                return rs.dn_pair_src.valid ? &rs.dn_pair_src : nullptr;
                            };
                            bool slot_mme_used[4] = {false, false, false, false};
                            for (uint32_t p = 0u; p < cold_pairs; ++p) {
                                const uint32_t gi0      = can_hot_dn ? h_tm_cold_gis[2u * p] : (dn_eg_beg + 2u * p);
                                const uint32_t gi1      = can_hot_dn ? h_tm_cold_gis[2u * p + 1u] : (dn_eg_beg + 2u * p + 1u);
                                const uint32_t cur_half = cold_use_quad ? (p & 1u) : 0u;
                                const uint32_t s0       = cur_half * 2u;
                                const uint32_t s1       = s0 + 1u;
                                const TightMExpertGroup& e0 = groups[gi0];
                                const TightMExpertGroup& e1 = groups[gi1];

                                // 2-Expert Dual-Slot Batched Down Unpack (Mode 3, 9 tensors, full Quad-SRAM overlap):
                                // Unpacks E0.w2 -> slots[s0] and E1.w2 -> slots[s1] in ONE 24-TPC launch while
                                // preserving ping-pong overlap with the alternate SRAM half-bank!
                                if (use_pair_dn) {
                                    const auto* src0 = get_dn_pair_src(e0.local_e);
                                    const auto* src1 = get_dn_pair_src(e1.local_e);
                                    if (src0 != nullptr && src1 != nullptr &&
                                        e0.chunk_beg < e0.chunk_end && e1.chunk_beg < e1.chunk_end) {
                                        const uint32_t pair_wait =
                                            (slot_mme_used[s0] ? slot_mme_wait(s0) : dn_init_slot_wait(s0)) |
                                            (slot_mme_used[s1] ? slot_mme_wait(s1) : dn_init_slot_wait(s1));
                                        ::ge::TpcLaunchParams& dst = begin_tpc_explicit(slot_tpc_sob(s0), pair_wait);
                                        copy_tpc_params_into(dst, lp.dn_pair_tmpl);
                                        auto set_va = [](::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
                                            bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                                            bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
                                        };
                                        set_va(dst.tensors[0], src0->packed_va);
                                        set_va(dst.tensors[1], src0->scale_va);
                                        set_va(dst.tensors[2], slots[s0]);
                                        set_va(dst.tensors[3], src0->code_va);
                                        set_va(dst.tensors[4], src0->dummy_scale_va);
                                        set_va(dst.tensors[5], src1->packed_va);
                                        set_va(dst.tensors[6], src1->scale_va);
                                        set_va(dst.tensors[7], slots[s1]);
                                        set_va(dst.tensors[8], src1->code_va);
                                        for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            const uint32_t wm = (ci == e0.chunk_beg) ? (slot_tpc_wait(s0) | dn_wait_mid) : 0u;
                                            push_mme_explicit(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                              dn_a_va(ch), slots[s0], dn_c_va(ch),
                                                              slot_mme_sob(s0), wm);
                                        }
                                        for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            const uint32_t wm = (ci == e1.chunk_beg) ? (slot_tpc_wait(s0) | dn_wait_mid) : 0u;
                                            push_mme_explicit(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                              dn_a_va(ch), slots[s1], dn_c_va(ch),
                                                              slot_mme_sob(s1), wm);
                                        }
                                        slot_mme_used[s0] = true;
                                        slot_mme_used[s1] = true;
                                        continue;
                                    }
                                }

                                emit_dn_one_exp_explicit(gi0, s0, slot_tpc_sob(s0),
                                                         slot_mme_used[s0] ? slot_mme_wait(s0) : dn_init_slot_wait(s0));
                                for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    const uint32_t wm = (ci == e0.chunk_beg) ? (slot_tpc_wait(s0) | dn_wait_mid) : 0u;
                                    push_mme_explicit(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                      dn_a_va(ch), slots[s0], dn_c_va(ch),
                                                      slot_mme_sob(s0), wm);
                                }
                                slot_mme_used[s0] = true;

                                emit_dn_one_exp_explicit(gi1, s1, slot_tpc_sob(s1),
                                                         slot_mme_used[s1] ? slot_mme_wait(s1) : dn_init_slot_wait(s1));
                                for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    const uint32_t wm = (ci == e1.chunk_beg) ? (slot_tpc_wait(s1) | dn_wait_mid) : 0u;
                                    push_mme_explicit(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                      dn_a_va(ch), slots[s1], dn_c_va(ch),
                                                      slot_mme_sob(s1), wm);
                                }
                                slot_mme_used[s1] = true;
                            }
                            if (cold_has_odd) {
                                const uint32_t gi_t      = can_hot_dn ? h_tm_cold_gis[cold_cnt - 1u] : (dn_eg_beg + cold_cnt - 1u);
                                const uint32_t tail_slot = cold_use_quad ? ((cold_pairs & 1u) * 2u) : 0u;
                                const TightMExpertGroup& et = groups[gi_t];
                                emit_dn_one_exp_explicit(gi_t, tail_slot, slot_tpc_sob(tail_slot),
                                                         slot_mme_used[tail_slot] ? slot_mme_wait(tail_slot)
                                                                                  : dn_init_slot_wait(tail_slot));
                                for (uint32_t ci = et.chunk_beg; ci < et.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    const uint32_t wm = (ci == et.chunk_beg) ? (slot_tpc_wait(tail_slot) | dn_wait_mid) : 0u;
                                    push_mme_explicit(&pi.tight_down[bi], pi.tight_down_fp[bi],
                                                      dn_a_va(ch), slots[tail_slot], dn_c_va(ch),
                                                      slot_mme_sob(tail_slot), wm);
                                }
                                slot_mme_used[tail_slot] = true;
                            }
                        } else {
                            if (use_quad) {
                                emit_dn_pair_exp(dn_eg_beg, dn_eg_beg + 1u, 0u, entry_w);
                                for (uint32_t p = 0u; p < n_pairs; ++p) {
                                    const uint32_t cur_half = p & 1u;
                                    const uint32_t nxt_half = (p + 1u) & 1u;
                                    const uint32_t cur_grp  = cur_half * 2u;
                                    const TightMExpertGroup& e0 = groups[dn_eg_beg + 2u * p];
                                    const TightMExpertGroup& e1 = groups[dn_eg_beg + 2u * p + 1u];
                                    if (p + 1u < n_pairs) {
                                        // Explicit kWaitMme at p==0 costs 0 ns (Up MMEs already completed before SwiGLU)
                                        // and guarantees Up-SRAM reuse safety before overwriting Down slots[2..3].
                                        const auto exp_w = ::ge::ChainBarrierMode::kWaitMme;
                                        emit_dn_pair_exp(dn_eg_beg + 2u * (p + 1u), dn_eg_beg + 2u * (p + 1u) + 1u,
                                                         nxt_half, exp_w);
                                        for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        }
                                        for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp + 1u],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        }
                                    } else if (has_odd_tail) {
                                        // Overlap odd tail expert unpack into the alternate quad-SRAM half-bank
                                        // while the final Dual-MME pair executes from `cur_grp`.
                                        odd_tail_slot      = nxt_half * 2u;
                                        odd_tail_preloaded = true;
                                        emit_dn_one_exp(dn_eg_end - 1u, odd_tail_slot, ::ge::ChainBarrierMode::kWaitMme, false);
                                        for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        }
                                        for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp + 1u],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        }
                                    } else {
                                        bool first_mme = true;
                                        for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, !first_mme);
                                            first_mme = false;
                                        }
                                        for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                            const TightMChunk& ch = chunks[ci];
                                            const int bi = tight_m_bucket_idx(ch.m_rows);
                                            push_mme_raw(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                         dn_a_va(ch), slots[cur_grp + 1u],
                                                         dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t p = 0u; p < n_pairs; ++p) {
                                    const TightMExpertGroup& e0 = groups[dn_eg_beg + 2u * p];
                                    const TightMExpertGroup& e1 = groups[dn_eg_beg + 2u * p + 1u];
                                    const auto exp_w = (p == 0u) ? entry_w : ::ge::ChainBarrierMode::kWaitMme;
                                    emit_dn_pair_exp(dn_eg_beg + 2u * p, dn_eg_beg + 2u * p + 1u, 0u, exp_w);
                                    bool first_mme = true;
                                    for (uint32_t ci = e0.chunk_beg; ci < e0.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        push_mme_raw(&pi.tight_down_e0[bi], pi.tight_down_e0_fp[bi],
                                                     dn_a_va(ch), slots[0],
                                                     dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, !first_mme);
                                        first_mme = false;
                                    }
                                    for (uint32_t ci = e1.chunk_beg; ci < e1.chunk_end; ++ci) {
                                        const TightMChunk& ch = chunks[ci];
                                        const int bi = tight_m_bucket_idx(ch.m_rows);
                                        push_mme_raw(&pi.tight_down_e1[bi], pi.tight_down_e1_fp[bi],
                                                     dn_a_va(ch), slots[1],
                                                     dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, true);
                                    }
                                }
                            }
                            if (has_odd_tail) {
                                const TightMExpertGroup& et = groups[dn_eg_end - 1u];
                                if (!odd_tail_preloaded) {
                                    emit_dn_one_exp(dn_eg_end - 1u, 0u, ::ge::ChainBarrierMode::kWaitMme, false);
                                }
                                bool first_mme = true;
                                for (uint32_t ci = et.chunk_beg; ci < et.chunk_end; ++ci) {
                                    const TightMChunk& ch = chunks[ci];
                                    const int bi = tight_m_bucket_idx(ch.m_rows);
                                    push_mme_raw(&pi.tight_down[bi], pi.tight_down_fp[bi],
                                                 dn_a_va(ch), slots[odd_tail_slot],
                                                 dn_c_va(ch), ::ge::ChainBarrierMode::kWaitTpc, !first_mme);
                                    first_mme = false;
                                }
                            }
                        }
                    } else {
                        const bool can_hot_dn_s = use_hot_fp8_tight_m && dn_used_bmask != 0u &&
                                                  ((pi.tight_hbm_mask & dn_used_bmask) == dn_used_bmask);
                        std::vector<TightSingleTile> dn_tiles;
                        dn_tiles.reserve(dn_sub_eg);
                        for (uint32_t gi = dn_eg_beg; gi < dn_eg_end; ++gi) {
                            const TightMExpertGroup& eg = groups[gi];
                            if (can_hot_dn_s) {
                                HotFp8ExpertSlot hot{};
                                if (hot_fp8_cache.lookup_slot(lid, eg.local_e, hot)) {
                                    dn_tiles.push_back(TightSingleTile{nullptr, hot.w2_va, hot.w2_va,
                                                                       eg.chunk_beg, eg.chunk_end, false, false, true});
                                    continue;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* de = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(eg.local_e, de, orig_va);
                            const uint64_t want_va = (dn_banks_ok && orig_va != 0ULL)
                                                         ? ((dn_tiles.size() & 1u) ? lp.down_bank_vas[1] : lp.down_bank_vas[0])
                                                         : orig_va;
                            dn_tiles.push_back(TightSingleTile{de, want_va, orig_va, eg.chunk_beg, eg.chunk_end, false, false, false});
                        }
                        emit_single_tiles(dn_tiles);
                    }
                    } // end if (do_down)
                    if (do_dn_rs) {
                        emit_tight_rescales(/*is_up=*/false);
                    }
                };

                const bool     fast_temp_compile = compact_moe_temp_ecb_fast_compile_on();
                const uint32_t kickoff_cfg       = compact_moe_kickoff_experts();
                const uint32_t phase_split_mode  = (!can_rmw3op_layer && can_async_main) ? compact_moe_phase_split_mode() : 0u;
                const uint32_t phase_k_up        = (phase_split_mode != 0u)
                                                       ? choose_compact_moe_phase_split_k_up(n_eg, kickoff_cfg, use_small_m8)
                                                       : 0u;
                uint32_t kickoff_k0 = 0u;
                if (can_rmw3op_layer) {
                    if (can_async_main && kickoff_cfg != 0u && n_eg > 12u) {
                        const uint32_t cand = (kickoff_cfg == kCompactMoeKickoffAuto) ? 4u : kickoff_cfg;
                        if (cand >= 2u && cand + 4u <= n_eg) kickoff_k0 = cand;
                    }
                } else if (phase_k_up == 0u && can_async_main) {
                    kickoff_k0 = choose_compact_moe_kickoff_k0(n_eg, kickoff_cfg);
                }
                const uint32_t first_end         = (phase_k_up > 0u)
                                                       ? phase_k_up
                                                       : ((kickoff_k0 > 0u && kickoff_k0 < n_eg) ? kickoff_k0 : n_eg);
                const TightMChainPhase first_phase =
                    (phase_k_up > 0u) ? TightMChainPhase::kGatherAndUpHead : TightMChainPhase::kAll;

                // Overlap building the kickoff (or monolithic) Tight-M op chain on CPU while
                // bkt_tok + route_w + slot_row + bkt_exp H2D is in flight.
                build_tight_m_ops_range(0u, first_end, first_phase);
                if (prof_on && rank == 0u) {
                    p_tm_ops    += h_tm_ops.size();
                    p_tm_rs_ops += built_rs_ops;
                    p_hot_hits  += built_hot_hits;
                    p_hot_tot   += built_hot_tot;
                }

                if (!can_async_h2d) {
                    if (!copy_h2d(dev, lb.bkt_tok_va, h_bkt_tok.data(), b_tok, err)) return false;
                    if (!copy_h2d(dev, tm_w_base_va, h_bkt_w.data(), b_w, err)) return false;
                    if (!copy_h2d(dev, lb.slot_row_va, slot_row_p, b_sr, err)) return false;
                    if (b_exp > 0u && !copy_h2d(dev, tm_exp_base_va, h_tm_bkt_exp.data(), b_exp, err)) return false;
                }

                auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
                if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);

                auto submit_current_tm_ops = [&](::ge::ChainBuildOptions& tm_opts, std::string& tm_err) -> bool {
                    bool ok = false;
                    // Lever 1: Persistent Template ECB Wave-Loop (Path A on stock SCAL + ARC v17 auto-probe;
                    // enabled automatically for small-batch decode rows <= 128 via BANZ_DSV41_COMPACT_MOE_DECODE_WAVE=1
                    // and globally via BANZ_DSV41_COMPACT_MOE_ARC_WAVE=1).
                    if (mc == nullptr && compact_moe_use_arc_wave_for(lb.rows) && can_async_main && !h_tm_ops.empty()) {
                        const auto& det = arc_v17_bridge.probe_once(&dev);
                        if (!arc_wave_logged && rank == 0u) {
                            arc_wave_logged = true;
                            std::fprintf(stderr,
                                         "[INFO] dsv41 compact_moe_arc_wave: enabled (arc_v17=%s, onchip_patch=%u, detail=%s)\n",
                                         det.active ? "active(abi_v5)" : "fallback(path_a_template_ecb)",
                                         compact_moe_onchip_patch_on() ? 1u : 0u,
                                         det.reason.c_str());
                        }
                        uint64_t* pdma_ptr = (can_async_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr;
                        if (arc_wave_cache.try_dispatch_ops(dev, h_tm_ops, tm_opts, pdma_ptr, &tm_err, 5000.0)) {
                            return true;
                        }
                        if (dev.poisoned()) return false;
                        tm_err.clear();
                    }
                    {
                        // Overlap H2D PDMA wait (if still pending) with CPU ECB Stage-1 + Stage-2 compilation.
                        ScopedTempChainPdmaWait pdma_wait(
                            (can_async_h2d && h2d_tgt != 0ULL) ? &dev : nullptr,
                            (can_async_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr,
                            5000.0);
                        ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_tm_ops, tm_opts, &tm_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_tm_ops, tm_opts, &tm_err, 5000.0);
                    }
                    if (!ok && !dev.poisoned() && !tm_opts.enable_qman_delta_compaction) {
                        // Fail-closed retry with full QMAN delta compaction ON before sub-chain splitting.
                        tm_opts.enable_qman_delta_compaction = true;
                        tm_opts.enable_qman_compaction       = true;
                        tm_err.clear();
                        ScopedTempChainPdmaWait pdma_wait(
                            (can_async_h2d && h2d_tgt != 0ULL) ? &dev : nullptr,
                            (can_async_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr,
                            5000.0);
                        ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_tm_ops, tm_opts, &tm_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_tm_ops, tm_opts, &tm_err, 5000.0);
                    }
                    return ok;
                };

                auto launch_built_range = [&](uint32_t r_beg, uint32_t r_end, TightMChainPhase phase,
                                              std::string& tm_err) -> bool {
                    auto tm_opts = default_chain_opts();
                    if (fast_temp_compile) {
                        tm_opts.enable_qman_delta_compaction = false;
                    }
                    bool ok = submit_current_tm_ops(tm_opts, tm_err);
                    if (!ok && !dev.poisoned() &&
                        ((r_end - r_beg) > 1u || phase == TightMChainPhase::kUpTailMidDownRescale)) {
                        if (can_async_h2d && h2d_tgt != 0ULL) {
                            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                                return false;
                            }
                            h2d_tgt = 0ULL;
                        }
                        // Single chain exceeded ECB staging capacity: split into bounded async sub-chains
                        // preserving exact phase semantics (fail-closed across all phase-split stages).
                        constexpr uint32_t kMaxTightExpertsPerSubChain = 24u;
                        bool all_sub_ok = true;
                        if (phase == TightMChainPhase::kAll) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kAll);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                        } else if (phase == TightMChainPhase::kUpTailAndMid) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kUpOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kMidOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else if (phase == TightMChainPhase::kUpTailMidDownRescale) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kUpOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kMidOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                            if (all_sub_ok) {
                                for (uint32_t es = 0u; es < n_eg; es += kMaxTightExpertsPerSubChain) {
                                    const uint32_t ee = std::min(n_eg, es + kMaxTightExpertsPerSubChain);
                                    build_tight_m_ops_range(es, ee, TightMChainPhase::kDownOnly);
                                    tm_err.clear();
                                    if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                        all_sub_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (all_sub_ok && pi.use_fp8) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownRescaleOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else if (phase == TightMChainPhase::kDownAndRescale) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kDownOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok && pi.use_fp8) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownRescaleOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else {
                            all_sub_ok = false;
                        }
                        ok = all_sub_ok;
                    }
                    return ok;
                };

                std::string tm_err;
                bool tm_ok = false;
                if (phase_k_up > 0u) {
                    // Phase-Split async pipeline (rs_ops = 2.0, zero duplicate gather/mid/rescale):
                    //   Stage 1: gather_f8 (ALL rows) + Up[0 .. phase_k_up) -> minimal exposed CPU compile
                    //   Mode 2 (2-stage default):
                    //     Stage 2: Up[phase_k_up .. n_eg) + fused_mid (ALL) + Down[0 .. n_eg) + down_rescale (ALL)
                    //   Mode 1 (3-stage A/B):
                    //     Stage 2: Up[phase_k_up .. n_eg) + fused_mid (ALL)
                    //     Stage 3: Down[0 .. n_eg) + down_rescale (ALL)
                    tm_ok = launch_built_range(0u, phase_k_up, TightMChainPhase::kGatherAndUpHead, tm_err);
                    if (!tm_ok && !dev.poisoned()) {
                        // Stage 1 failed before submitting anything -> fall back cleanly to kAll sub-chains.
                        tm_err.clear();
                        build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kAll);
                        tm_ok = launch_built_range(0u, n_eg, TightMChainPhase::kAll, tm_err);
                    } else if (tm_ok && phase_split_mode >= 2u) {
                        build_tight_m_ops_range(phase_k_up, n_eg, TightMChainPhase::kUpTailMidDownRescale);
                        if (prof_on && rank == 0u) {
                            p_tm_ops    += h_tm_ops.size();
                            p_tm_rs_ops += built_rs_ops;
                            p_hot_hits  += built_hot_hits;
                            p_hot_tot   += built_hot_tot;
                        }
                        tm_ok = launch_built_range(phase_k_up, n_eg, TightMChainPhase::kUpTailMidDownRescale, tm_err);
                    } else if (tm_ok) {
                        build_tight_m_ops_range(phase_k_up, n_eg, TightMChainPhase::kUpTailAndMid);
                        if (prof_on && rank == 0u) {
                            p_tm_ops    += h_tm_ops.size();
                            p_tm_rs_ops += built_rs_ops;
                            p_hot_hits  += built_hot_hits;
                            p_hot_tot   += built_hot_tot;
                        }
                        tm_ok = launch_built_range(phase_k_up, n_eg, TightMChainPhase::kUpTailAndMid, tm_err);
                        if (tm_ok) {
                            build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownAndRescale);
                            if (prof_on && rank == 0u) {
                                p_tm_ops    += h_tm_ops.size();
                                p_tm_rs_ops += built_rs_ops;
                                p_hot_hits  += built_hot_hits;
                                p_hot_tot   += built_hot_tot;
                            }
                            tm_ok = launch_built_range(0u, n_eg, TightMChainPhase::kDownAndRescale, tm_err);
                        }
                    }
                } else {
                    tm_ok = launch_built_range(0u, first_end, TightMChainPhase::kAll, tm_err);
                    if (tm_ok && first_end < n_eg) {
                        // Kickoff [0, first_end) is now executing on GPU; build & compile tail [first_end, n_eg)
                        // on host CPU completely overlapped behind the kickoff GPU compute!
                        build_tight_m_ops_range(first_end, n_eg, TightMChainPhase::kAll);
                        if (prof_on && rank == 0u) {
                            p_tm_ops    += h_tm_ops.size();
                            p_tm_rs_ops += built_rs_ops;
                            p_hot_hits  += built_hot_hits;
                            p_hot_tot   += built_hot_tot;
                        }
                        tm_ok = launch_built_range(first_end, n_eg, TightMChainPhase::kAll, tm_err);
                    }
                }
                if (!tm_ok) {
                    if (err != nullptr) *err = tm_err.empty() ? "compact_moe: tight_m temp chain failed" : tm_err;
                    return false;
                }

                auto pt4 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt3;
                if (prof_on && rank == 0u) p_chain += pms(pt3, pt4);
                finish_layer_epilogue();
                return true;
            }

            if (mc != nullptr) {
                if (err != nullptr) {
                    *err = "compact_moe: multi-chunk Tight-M plan exceeded slab cap=" + std::to_string(lb.cap);
                }
                return false;
            }
            // Fail-closed fallback: total_packed_rows exceeded `lp.cap`; replay collected routed tokens
            // directly into the fixed-bucket `lp.chain` + `ovf_ops` buffers without double-routing EPLB.
            if (lp.cap < lp.n_local * lp.m_exp) {
                if (err != nullptr) {
                    *err = "compact_moe: small-row Tight-M plan exceeded arena cap=" + std::to_string(lp.cap);
                }
                return false;
            }
            if (h_bkt_tok.size() != lp.cap) h_bkt_tok.resize(lp.cap);
            if (h_bkt_w.size() != lp.cap) h_bkt_w.resize(lp.cap);
            if (h_counts.size() != lp.n_local) h_counts.resize(lp.n_local);
            std::memset(h_bkt_tok.data(), 0xFF, lp.cap * sizeof(int32_t));
            std::memset(h_bkt_w.data(), 0, lp.cap * sizeof(float));
            std::memset(h_counts.data(), 0, lp.n_local * sizeof(uint32_t));
            if (h_ovf_by_e.size() < n_slots) h_ovf_by_e.resize(n_slots);
            int32_t* const fb_tok_p  = h_bkt_tok.data();
            float*   const fb_w_p    = h_bkt_w.data();
            uint32_t* const fb_cnt_p = h_counts.data();
            for (size_t ri = 0u; ri < h_tm_routed_cnt; ++ri) {
                const TightMRoutedItem& it = r_dst[ri];
                if (it.local_slot < n_local) {
                    const uint32_t c = fb_cnt_p[it.local_slot]++;
                    if (c < m_exp) {
                        const uint32_t row = it.local_slot * m_exp + c;
                        fb_tok_p[row]      = it.tok;
                        fb_w_p[row]        = it.w;
                        slot_row_p[it.tk]  = static_cast<int32_t>(row);
                    } else {
                        h_ovf_by_e[it.local_slot].push_back({it.tk, it.tok, it.w});
                        any_ovf = true;
                    }
                } else if (it.local_slot < n_slots) {
                    h_ovf_by_e[it.local_slot].push_back({it.tk, it.tok, it.w});
                    any_ovf = true;
                }
            }
        } else {
            int32_t* const bkt_tok_p  = h_bkt_tok.data();
            float*   const bkt_w_p    = h_bkt_w.data();
            uint32_t* const counts_p  = h_counts.data();
            if (rep_slots != nullptr) {
                eplb_router.route_layer(
                    static_cast<uint32_t>(lid), rank, topk_ids_ptr, topk_w_ptr, eff_rows, top_k, m_exp,
                    [&](uint32_t tk, uint32_t tok, uint32_t /*eid*/, uint32_t local_slot, float w) {
                        if (local_slot < n_local) {
                            const uint32_t c = counts_p[local_slot]++;
                            if (c < m_exp) {
                                const uint32_t row = local_slot * m_exp + c;
                                bkt_tok_p[row] = static_cast<int32_t>(tok);
                                bkt_w_p[row]   = w;
                                slot_row_p[tk] = static_cast<int32_t>(row);
                            } else {
                                h_ovf_by_e[local_slot].push_back({tk, static_cast<int32_t>(tok), w});
                                any_ovf = true;
                            }
                        } else if (local_slot < n_slots) {
                            h_ovf_by_e[local_slot].push_back({tk, static_cast<int32_t>(tok), w});
                            any_ovf = true;
                        }
                    });
            } else {
                for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
                    const size_t base_tk = size_t(tok) * top_k;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const size_t tk = base_tk + k;
                        const int32_t eid = topk_ids_ptr[tk];
                        if (eid < 0) continue;
                        const uint32_t ueid = static_cast<uint32_t>(eid);
                        const uint32_t rem = pow2_world ? (ueid & w_mask) : (ueid % own.world);
                        if (rem != own.rank) continue;
                        const uint32_t l = pow2_world ? (ueid >> w_shift) : (ueid / own.world);
                        if (l >= n_local) continue;
                        const uint32_t c = counts_p[l]++;
                        const float w = topk_w_ptr[tk];
                        if (c < m_exp) {
                            const uint32_t row = l * m_exp + c;
                            bkt_tok_p[row] = static_cast<int32_t>(tok);
                            bkt_w_p[row]   = w;
                            slot_row_p[tk] = static_cast<int32_t>(row);
                        } else {
                            h_ovf_by_e[l].push_back({static_cast<uint32_t>(tk), static_cast<int32_t>(tok), w});
                            any_ovf = true;
                        }
                    }
                }
            }
        }

        int32_t* const bkt_tok_p = h_bkt_tok.data();
        float*   const bkt_w_p   = h_bkt_w.data();

        const size_t b_tok  = lp.cap * sizeof(int32_t);
        const size_t b_w    = lp.cap * sizeof(float);
        const size_t b_sr   = n_tk * sizeof(int32_t);
        const size_t off_w  = (b_tok + 63u) & ~size_t(63u);
        const size_t off_sr = (off_w + b_w + 63u) & ~size_t(63u);
        const bool can_async_h2d = (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                    off_sr + b_sr <= dev.scratch_bytes());
        uint64_t h2d_tgt = 0u;
        bool slot_row_uploaded = false;
        if (can_async_h2d) {
            auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
            std::memcpy(sb, bkt_tok_p, b_tok);
            std::memcpy(sb + off_w, bkt_w_p, b_w);
            if (!any_ovf) {
                // Fast non-overflow path: upload bkt_tok + route_w + slot_row in ONE PDMA batch (1 wait instead of 2).
                std::memcpy(sb + off_sr, slot_row_p, b_sr);
                if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.route_w_va, dev.scratch_dev_va() + off_w, b_w,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.slot_row_va, dev.scratch_dev_va() + off_sr, b_sr,
                                           &h2d_tgt, err)) {
                    return false;
                }
                slot_row_uploaded = true;
            } else {
                // Submit bkt_tok + route_w H2D early so they transfer in parallel with overflow/replica packing.
                if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.route_w_va, dev.scratch_dev_va() + off_w, b_w,
                                           &h2d_tgt, err)) {
                    for (auto& v : h_ovf_by_e) v.clear();
                    return false;
                }
            }
        }

        size_t n_ovf_used = 0u;
        uint32_t ovf_rows_tot = 0u;
        if (any_ovf) {
            uint32_t cursor = lp.cap;
            for (uint32_t l = 0u; l < n_slots; ++l) {
                auto& vec = h_ovf_by_e[l];
                if (vec.empty()) continue;
                for (size_t off = 0u; off < vec.size(); off += lp.m_exp) {
                    const size_t cnt = std::min<size_t>(lp.m_exp, vec.size() - off);
                    const uint32_t m_rows = (cnt <= 32u && pi.has_ovf32)
                                                ? 32u
                                                : ((cnt <= 64u && pi.has_ovf64)
                                                       ? 64u
                                                       : ((cnt <= 128u && pi.has_ovf128) ? 128u : lp.m_exp));
                    if (cursor + m_rows - lp.cap > lp.max_ovf) {
                        if (err != nullptr) *err = "compact_moe: overflow rows exceeded moe_rout tail";
                        for (auto& v : h_ovf_by_e) v.clear();
                        return false;
                    }
                    if (n_ovf_used >= h_ovf_chunks.size()) h_ovf_chunks.emplace_back();
                    OvfChunk& ch = h_ovf_chunks[n_ovf_used++];
                    ch.local_e  = l;
                    ch.row_base = cursor;
                    ch.m_rows   = m_rows;
                    ch.ovf_off  = ovf_rows_tot;
                    if (ch.tok.size() != m_rows) ch.tok.resize(m_rows);
                    if (ch.w.size() != m_rows) ch.w.resize(m_rows);
                    std::memset(ch.tok.data(), 0xFF, m_rows * sizeof(int32_t));
                    std::memset(ch.w.data(), 0, m_rows * sizeof(float));
                    for (size_t j = 0u; j < cnt; ++j) {
                        ch.tok[j] = vec[off + j].tok;
                        ch.w[j]   = vec[off + j].w;
                        slot_row_p[vec[off + j].tk] = static_cast<int32_t>(cursor + j);
                    }
                    cursor       += m_rows;
                    ovf_rows_tot += m_rows;
                }
                vec.clear();
            }
        }
        h_ovf_chunks.resize(n_ovf_used);

        auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
        if (prof_on && rank == 0u) p_route += pms(pt1, pt2);

        if (can_async_h2d) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                return false;
            }
        } else {
            if (!copy_h2d(dev, lp.bkt_tok_va, bkt_tok_p, b_tok, err)) return false;
            if (!copy_h2d(dev, lp.route_w_va, bkt_w_p, b_w, err)) return false;
            if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
            slot_row_uploaded = true;
        }

        auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
        if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);

        // Launch main chain immediately once bkt_tok + route_w are in HBM:
        // - if no overflow: slot_row is already uploaded; moe_combine follows in-order with 0 host wait!
        // - if overflow: slot_row + ovf_tok + ovf_w H2D + ECB build all overlap with lp.chain on silicon!
        if (!lp.chain.valid()) {
            if (!prepare_fixed_dual_layer_chain(dev, pi, lp, lid, err)) return false;
        }
        bool main_chain_inflight = false;
        if (can_async_main) {
            if (!dev.launch_chain_async(lp.chain, err)) return false;
            main_chain_inflight = !h_ovf_chunks.empty();
        } else {
            if (!slot_row_uploaded) {
                if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                slot_row_uploaded = true;
            }
            if (!dev.launch_chain_sync(lp.chain, nullptr, err, 5000.0)) return false;
        }
        auto pt4 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt3;
        if (prof_on && rank == 0u) p_chain += pms(pt3, pt4);

        if (!h_ovf_chunks.empty()) {
            const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
            if (swiglu_slot == nullptr) {
                if (main_chain_inflight) { std::string we; (void)dev.wait_chain(&we, 5000.0); }
                if (err != nullptr) *err = "compact_moe: missing swiglu kernel for overflow";
                return false;
            }
            const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;
            const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
            const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;
            const uint32_t n_ovf         = static_cast<uint32_t>(h_ovf_chunks.size());
            const uint32_t total_ovf     = ovf_rows_tot;

            // Fast zero-drain batched overflow/replica execution: dedicated ovf_tok_va/ovf_w_va are
            // disjoint from lp.chain's bkt_tok_va/route_w_va, so slot_row + ovf_tok + ovf_w H2D,
            // ECB compilation, and async submission all overlap with lp.chain with ZERO host chain wait!
            bool ran_batched_ovf = false;
            if (batch_ovf_on && total_ovf > 0u && total_ovf <= lp.cap) {
                for (uint32_t c = 0u; c < n_ovf; ++c) {
                    const OvfChunk& oc = h_ovf_chunks[c];
                    std::memcpy(h_bkt_tok.data() + oc.ovf_off, oc.tok.data(), oc.m_rows * sizeof(int32_t));
                    std::memcpy(h_bkt_w.data() + oc.ovf_off, oc.w.data(), oc.m_rows * sizeof(float));
                }

                // Combine slot_row + ovf_tok + ovf_w into ONE async PDMA batch overlapped with lp.chain!
                const size_t ob_tok = total_ovf * sizeof(int32_t);
                const size_t ob_w   = total_ovf * sizeof(float);
                const size_t off_ot = slot_row_uploaded ? 0u : ((b_sr + 63u) & ~size_t(63u));
                const size_t off_ow = (off_ot + ob_tok + 63u) & ~size_t(63u);
                const bool use_scr_ovf = dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                         off_ow + ob_w <= dev.scratch_bytes();
                uint64_t ovf_h2d_tgt = 0u;
                if (use_scr_ovf) {
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    if (!slot_row_uploaded) {
                        std::memcpy(sb, slot_row_p, b_sr);
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.slot_row_va, dev.scratch_dev_va(),
                                                   b_sr, &ovf_h2d_tgt, err)) {
                            return false;
                        }
                        slot_row_uploaded = true;
                    }
                    std::memcpy(sb + off_ot, h_bkt_tok.data(), ob_tok);
                    std::memcpy(sb + off_ow, h_bkt_w.data(), ob_w);
                    if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_tok_va, dev.scratch_dev_va() + off_ot,
                                               ob_tok, &ovf_h2d_tgt, err) ||
                        !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_w_va,
                                               dev.scratch_dev_va() + off_ow, ob_w, &ovf_h2d_tgt, err)) {
                        return false;
                    }
                } else {
                    if (!slot_row_uploaded) {
                        if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                        slot_row_uploaded = true;
                    }
                    if (!copy_h2d(dev, lp.ovf_tok_va, h_bkt_tok.data(), ob_tok, err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, h_bkt_w.data(), ob_w, err)) return false;
                }

                static const bool ovf_pipe_on = []() noexcept {
                    const char* v = std::getenv("BANZ_DSV41_OVF_PIPE");
                    return v == nullptr || v[0] != '0';
                }();

                auto build_ovf_ops_range = [&](uint32_t c_start, uint32_t c_limit) {
                    const uint32_t sub_n     = c_limit - c_start;
                    const uint32_t base_off  = h_ovf_chunks[c_start].ovf_off;
                    const uint32_t sub_rows  = (h_ovf_chunks[c_limit - 1u].ovf_off + h_ovf_chunks[c_limit - 1u].m_rows) - base_off;

                    h_ovf_ops.clear();
                    if (h_ovf_ops.capacity() < size_t(sub_n) * 8u + 4u) h_ovf_ops.reserve(size_t(sub_n) * 8u + 4u);
                    auto& ovf_ops = h_ovf_ops;
                    uint8_t prev_grp = 0xFFu;
                    bool seen_mme = false;
                    ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;

                    auto push_tpc_raw = [&](const ::ge::TpcLaunchParams& p, ::ge::ChainBarrierMode w, bool same,
                                            int32_t explicit_tpc = -1) {
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupTpc;
                        if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                        cop.wait_before = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        if (explicit_tpc >= 0) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpExplicitTpcStart);
                            cop.tpc_start_engine = static_cast<uint8_t>(explicit_tpc);
                        }
                        cop.tpc = p;
                        ovf_ops.push_back(std::move(cop));
                        prev_grp = ::ge::kScalGroupTpc;
                    };
                    auto push_tpc = [&](const ::ge::TpcLaunchParams& p, TilePipe pipe, uint8_t bank) {
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        push_tpc_raw(p, w, same);
                    };
                    auto push_mme = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                        TilePipe pipe, uint8_t bank) {
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupMme;
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        cop.wait_before = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        cop.mme_tmpl   = tmpl;
                        cop.mme_addr_a = a;
                        cop.mme_addr_b = b;
                        cop.mme_addr_c = c;
                        stamp_compact_mme_footprint(cop);
                        ovf_ops.push_back(std::move(cop));
                        prev_grp = ::ge::kScalGroupMme;
                        seen_mme = true;
                    };

                    struct OvfTile {
                        const std::vector<::ge::TpcLaunchParams>* expands      = nullptr;
                        const ::ge::MmeDescriptorTemplate*        tmpl         = nullptr;
                        uint64_t                                  bank_va      = 0ULL;
                        uint64_t                                  orig_bank_va = 0ULL;
                        uint32_t                                  c_idx        = 0u;
                        uint32_t                                  c_end        = 0u;
                        bool                                      is_up        = false;
                        bool                                      is_w3        = false;
                    };
                    auto emit_x = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                        const auto& exps = *t.expands;
                        const bool remap = (t.bank_va != 0ULL && t.orig_bank_va != 0ULL && t.bank_va != t.orig_bank_va);
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            if (!remap) {
                                push_tpc(exps[j], j == 0u ? lead : TilePipe::kExpandSibling, bank);
                            } else {
                                ::ge::TpcLaunchParams p = exps[j];
                                for (::ge::BlockTpcTensor& bt : p.tensors) {
                                    const uint64_t tva = uint64_t(bt.base_addr_low) | (uint64_t(bt.base_addr_high) << 32u);
                                    if (tva == t.orig_bank_va) {
                                        bt.base_addr_low  = static_cast<uint32_t>(t.bank_va & 0xFFFFFFFFULL);
                                        bt.base_addr_high = static_cast<uint32_t>(t.bank_va >> 32u);
                                    }
                                }
                                push_tpc(p, j == 0u ? lead : TilePipe::kExpandSibling, bank);
                            }
                        }
                    };
                    auto emit_t = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                        for (uint32_t c = t.c_idx; c < t.c_end; ++c) {
                            const OvfChunk& oc = h_ovf_chunks[c];
                            const uint32_t loc_off = oc.ovf_off - base_off;
                            const ::ge::MmeDescriptorTemplate* tmpl =
                                t.is_up ? pi.ovf_up_tmpl(oc.m_rows) : pi.ovf_dn_tmpl(oc.m_rows);
                            const uint64_t a_va = t.is_up
                                ? (pi.use_fp8 ? (lp.x_f8_va + uint64_t(loc_off) * lp.hidden)
                                              : (lp.x_bkt_va + uint64_t(loc_off) * h_row_bytes))
                                : (pi.use_fp8 ? (lp.act_f8_va + uint64_t(loc_off) * lp.inter)
                                              : (lp.moe_act_va + uint64_t(loc_off) * act_row_bytes));
                            const uint64_t c_va = t.is_up
                                ? (lp.moe_gu_va + uint64_t(loc_off) * up_row_bytes +
                                   (t.is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL))
                                : (lp.moe_rout_va + uint64_t(oc.row_base) * h_row_bytes);
                            push_mme(tmpl, a_va, t.bank_va, c_va,
                                     c == t.c_idx ? lead : TilePipe::kMmeSibling, bank);
                        }
                    };
                    auto emit_ovf_tiles = [&](const std::vector<OvfTile>& tiles) {
                        for (size_t s = 0u; s < tiles.size();) {
                            size_t e = s + 1u;
                            if (ovf_pipe_on && tiles[s].bank_va != 0ULL && !tiles[s].expands->empty()) {
                                while (e < tiles.size() && tiles[e].bank_va != 0ULL && !tiles[e].expands->empty() &&
                                       tiles[e].bank_va != tiles[e - 1u].bank_va) {
                                    ++e;
                                }
                            }
                            const size_t n = e - s;
                            if (n < 2u) {
                                emit_x(tiles[s], TilePipe::kOff, 0u);
                                emit_t(tiles[s], TilePipe::kOff, 0u);
                            } else {
                                auto bank_of = [](size_t i) noexcept -> uint8_t {
                                    return static_cast<uint8_t>((i & 1u) + 1u);
                                };
                                emit_x(tiles[s], TilePipe::kOff, bank_of(0u));
                                emit_x(tiles[s + 1u], TilePipe::kExpandLead, bank_of(1u));
                                for (size_t i = 0u; i < n; ++i) {
                                    emit_t(tiles[s + i],
                                           i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling,
                                           bank_of(i));
                                    if (i + 2u < n) {
                                        emit_x(tiles[s + i + 2u], TilePipe::kExpandLead, bank_of(i + 2u));
                                    }
                                }
                            }
                            s = e;
                        }
                    };

                    auto emit_ovf_rescales = [&](bool is_up) {
                        struct RsSpan {
                            uint32_t e_id;
                            uint32_t loc_off0;
                            uint32_t rb0;
                            uint32_t e_rows;
                        };
                        std::vector<RsSpan> spans;
                        spans.reserve(sub_n);
                        uint32_t ci = c_start;
                        while (ci < c_limit) {
                            const uint32_t e_id     = h_ovf_chunks[ci].local_e;
                            const uint32_t loc_off0 = h_ovf_chunks[ci].ovf_off - base_off;
                            const uint32_t rb0      = h_ovf_chunks[ci].row_base;
                            uint32_t e_rows = 0u;
                            uint32_t ce = ci;
                            while (ce < c_limit && h_ovf_chunks[ce].local_e == e_id) {
                                e_rows += h_ovf_chunks[ce].m_rows;
                                ++ce;
                            }
                            spans.push_back(RsSpan{e_id, loc_off0, rb0, e_rows});
                            ci = ce;
                        }
                        const uint32_t k_spans = static_cast<uint32_t>(spans.size());
                        if (k_spans == 0u) return;
                        const uint32_t n_tpc    = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        const uint32_t n_dim    = is_up ? (2u * lp.inter) : lp.hidden;
                        const uint32_t n_chunks = (n_dim + 127u) / 128u;
                        std::array<uint32_t, 32> tpc_load{};
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_spans; ++si) {
                            const RsSpan& sp = spans[si];
                            const uint64_t io_va = is_up
                                ? (lp.moe_gu_va + uint64_t(sp.loc_off0) * up_row_bytes)
                                : (lp.moe_rout_va + uint64_t(sp.rb0) * h_row_bytes);
                            const uint64_t rs_va = (is_up ? lp.x_row_scale_va : lp.act_row_scale_va) +
                                                   uint64_t(sp.loc_off0) * sizeof(float);
                            uint64_t cs_va = 0ULL;
                            if (sp.e_id < lp.n_local) {
                                cs_va = is_up ? fp8_scales.up_scale_va(lid, sp.e_id)
                                              : fp8_scales.w2_scale_va(lid, sp.e_id);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[sp.e_id - lp.n_local];
                                cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                            }
                            ::ge::TpcLaunchParams p = make_f8_post_mme_rescale_params(
                                fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                io_va, io_va, rs_va, cs_va, n_dim, sp.e_rows, false);
                            int32_t explicit_tpc = -1;
                            if (k_spans >= 2u && n_tpc >= 2u) {
                                if (k_spans <= n_tpc) {
                                    const uint32_t base  = n_tpc / k_spans;
                                    const uint32_t rem   = n_tpc % k_spans;
                                    const uint32_t t_cnt = base + (si < rem ? 1u : 0u);
                                    choose_tpc_2d_box(n_chunks, sp.e_rows, t_cnt, p.box_size[0], p.box_size[1]);
                                    explicit_tpc = static_cast<int32_t>(t_cursor);
                                    t_cursor += t_cnt;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    p.box_size[0] = n_chunks;
                                    p.box_size[1] = sp.e_rows;
                                    explicit_tpc  = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += sp.e_rows;
                                }
                            }
                            push_tpc_raw(p, ::ge::ChainBarrierMode::kWaitMme, si > 0u, explicit_tpc);
                        }
                    };

                    const uint64_t sub_tok_va = lp.ovf_tok_va + uint64_t(base_off) * sizeof(int32_t);
                    const uint64_t sub_w_va   = lp.ovf_w_va + uint64_t(base_off) * sizeof(float);

                    // 1. Gather overflow/replica rows into dead `x_bkt_va` using disjoint `ovf_tok_va`.
                    push_tpc(make_gather_params(lp.ffn_in_q8_va, lp.rows, sub_tok_va, lp.x_bkt_va,
                                                lp.dummy_sc_va, lp.hidden, sub_rows),
                             TilePipe::kOff, 0u);
                    if (pi.use_fp8) {
                        push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash,
                                                              fp8_scales.row_small_vlm, lp.x_bkt_va, lp.x_f8_va,
                                                              lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, sub_rows),
                                 TilePipe::kOff, 0u);
                    }

                    // 2. Up projections (w1, w3) grouped by consecutive chunks, ping-ponged across alternating SRAM banks.
                    std::vector<OvfTile> up_tiles;
                    up_tiles.reserve(size_t(sub_n) * 2u);
                    uint32_t c_idx = c_start;
                    while (c_idx < c_limit) {
                        const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                        uint32_t c_end = c_idx + 1u;
                        while (c_end < c_limit && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                        if (e_id < lp.n_local) {
                            const uint32_t t_w1 = e_id * 2u;
                            const uint32_t t_w3 = e_id * 2u + 1u;
                            up_tiles.push_back(OvfTile{&lp.up_expands[t_w1], &pi.tmpl_up, lp.up_bank_vas[t_w1],
                                                       lp.up_bank_vas[t_w1], c_idx, c_end, true, false});
                            up_tiles.push_back(OvfTile{&lp.up_expands[t_w3], &pi.tmpl_up, lp.up_bank_vas[t_w3],
                                                       lp.up_bank_vas[t_w3], c_idx, c_end, true, true});
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            up_tiles.push_back(OvfTile{&rs.w1_expands, &pi.tmpl_up, rs.up_w1_bank_va,
                                                       rs.up_w1_bank_va, c_idx, c_end, true, false});
                            up_tiles.push_back(OvfTile{&rs.w3_expands, &pi.tmpl_up, rs.up_w3_bank_va,
                                                       rs.up_w3_bank_va, c_idx, c_end, true, true});
                        }
                        c_idx = c_end;
                    }
                    emit_ovf_tiles(up_tiles);
                    if (pi.use_fp8) {
                        emit_ovf_rescales(/*is_up=*/true);
                    }

                    // 3. Single SwiGLU over all `sub_rows` using disjoint `sub_w_va`.
                    push_tpc(make_swiglu_params(*swiglu_slot, lp.moe_gu_va, sub_w_va, lp.moe_act_va,
                                                lp.inter, sub_rows),
                             TilePipe::kOff, 0u);
                    if (pi.use_fp8) {
                        push_tpc(make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash,
                                                              fp8_scales.row_small_vlm, lp.moe_act_va, lp.act_f8_va,
                                                              lp.act_row_scale_va, lp.dummy_sc_va, lp.inter, sub_rows),
                                 TilePipe::kOff, 0u);
                    }

                    // 4. Down projections (w2) grouped by expert, strictly ping-ponged across alternating SRAM banks.
                    const uint64_t dn_b0 = !lp.down_bank_vas.empty() ? lp.down_bank_vas[0] : 0ULL;
                    const uint64_t dn_b1 = lp.down_bank_vas.size() > 1u ? lp.down_bank_vas[1] : 0ULL;
                    const bool can_ping_dn = (dn_b0 != 0ULL && dn_b1 != 0ULL && dn_b0 != dn_b1);
                    std::vector<OvfTile> dn_tiles;
                    dn_tiles.reserve(sub_n);
                    c_idx = c_start;
                    while (c_idx < c_limit) {
                        const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                        uint32_t c_end = c_idx + 1u;
                        while (c_end < c_limit && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                        const std::vector<::ge::TpcLaunchParams>* dn_exp = nullptr;
                        uint64_t orig_va = 0ULL;
                        if (e_id < lp.n_local) {
                            dn_exp  = &lp.down_expands[e_id];
                            orig_va = lp.down_bank_vas[e_id];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            dn_exp  = &rs.w2_expands;
                            orig_va = rs.dn_w2_bank_va;
                        }
                        const uint64_t want_va = (can_ping_dn && orig_va != 0ULL)
                                                     ? ((dn_tiles.size() & 1u) ? dn_b1 : dn_b0)
                                                     : orig_va;
                        dn_tiles.push_back(OvfTile{dn_exp, &pi.tmpl_down, want_va, orig_va,
                                                   c_idx, c_end, false, false});
                        c_idx = c_end;
                    }
                    emit_ovf_tiles(dn_tiles);
                    if (pi.use_fp8) {
                        emit_ovf_rescales(/*is_up=*/false);
                    }
                };

                build_ovf_ops_range(0u, n_ovf);

                // Wait only for the tiny slot_row + ovf_tok + ovf_w PDMA (never wait for lp.chain!),
                // always overlapping the wait with CPU ECB compilation via ScopedTempChainPdmaWait.
                const bool fast_ovf_compile = compact_moe_temp_ecb_fast_compile_on();
                auto ovf_opts = default_chain_opts();
                if (fast_ovf_compile) {
                    ovf_opts.enable_qman_delta_compaction = false;
                }
                std::string batch_err;
                bool ovf_ok = false;
                {
                    ScopedTempChainPdmaWait pdma_wait(
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &dev : nullptr,
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &ovf_h2d_tgt : nullptr,
                        5000.0);
                    ovf_ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_ovf_ops, ovf_opts, &batch_err, 5000.0);
                }
                if (!ovf_ok && !dev.poisoned() && !ovf_opts.enable_qman_delta_compaction) {
                    ovf_opts.enable_qman_delta_compaction = true;
                    ovf_opts.enable_qman_compaction      = true;
                    batch_err.clear();
                    ScopedTempChainPdmaWait pdma_wait(
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &dev : nullptr,
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &ovf_h2d_tgt : nullptr,
                        5000.0);
                    ovf_ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_ovf_ops, ovf_opts, &batch_err, 5000.0);
                }
                if (ovf_ok) {
                    ovf_chunks_run += n_ovf;
                    ran_batched_ovf = true;
                    main_chain_inflight = false;
                } else if (dev.poisoned()) {
                    if (err != nullptr) *err = batch_err;
                    return false;
                } else {
                    if (use_scr_ovf && ovf_h2d_tgt != 0ULL) {
                        if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, ovf_h2d_tgt, 5000.0, err)) {
                            return false;
                        }
                        ovf_h2d_tgt = 0ULL;
                    }
                    if (can_async_main && n_ovf > 1u) {
                        // Single temp-chain exceeded ECB half-ring: split into bounded async sub-chains
                        // on force-ordered compute0 with ZERO host wait_chain()!
                        constexpr uint32_t kMaxChunksPerSubChain = 8u;
                        bool all_sub_ok = true;
                        for (uint32_t cs = 0u; cs < n_ovf; cs += kMaxChunksPerSubChain) {
                            const uint32_t ce = std::min(n_ovf, cs + kMaxChunksPerSubChain);
                            build_ovf_ops_range(cs, ce);
                            batch_err.clear();
                            if (!dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)) {
                                all_sub_ok = false;
                                if (dev.poisoned()) {
                                    if (err != nullptr) *err = batch_err;
                                    return false;
                                }
                                break;
                            }
                            ovf_chunks_run += (ce - cs);
                        }
                        if (all_sub_ok) {
                            ran_batched_ovf     = true;
                            main_chain_inflight = false;
                        }
                    }
                }
            }

            if (!ran_batched_ovf) {
                if (!slot_row_uploaded) {
                    if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                    slot_row_uploaded = true;
                }
                if (main_chain_inflight) {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    main_chain_inflight = false;
                }
                for (const OvfChunk& ch : h_ovf_chunks) {
                    const uint32_t mr = ch.m_rows > 0u ? ch.m_rows : lp.m_exp;
                    const ::ge::MmeDescriptorTemplate& up_t = *pi.ovf_up_tmpl(mr);
                    const ::ge::MmeDescriptorTemplate& dn_t = *pi.ovf_dn_tmpl(mr);
                    if (!copy_h2d(dev, lp.ovf_tok_va, ch.tok.data(), mr * sizeof(int32_t), err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, ch.w.data(), mr * sizeof(float), err)) return false;

                    const std::vector<::ge::TpcLaunchParams>* w1_exps = nullptr;
                    const std::vector<::ge::TpcLaunchParams>* w3_exps = nullptr;
                    const std::vector<::ge::TpcLaunchParams>* w2_exps = nullptr;
                    uint64_t w1_bank = 0ULL;
                    uint64_t w3_bank = 0ULL;
                    uint64_t w2_bank = 0ULL;
                    uint64_t up_cs   = 0ULL;
                    uint64_t dn_cs   = 0ULL;
                    if (ch.local_e < lp.n_local) {
                        const uint32_t t_w1 = ch.local_e * 2u;
                        const uint32_t t_w3 = ch.local_e * 2u + 1u;
                        w1_exps = &lp.up_expands[t_w1];
                        w3_exps = &lp.up_expands[t_w3];
                        w2_exps = &lp.down_expands[ch.local_e];
                        w1_bank = lp.up_bank_vas[t_w1];
                        w3_bank = lp.up_bank_vas[t_w3];
                        w2_bank = lp.down_bank_vas[ch.local_e];
                        if (pi.use_fp8) {
                            up_cs = fp8_scales.up_scale_va(lid, ch.local_e);
                            dn_cs = fp8_scales.w2_scale_va(lid, ch.local_e);
                        }
                    } else {
                        const EplbLayerReplicaSlot& rs = (*rep_slots)[ch.local_e - lp.n_local];
                        w1_exps = &rs.w1_expands;
                        w3_exps = &rs.w3_expands;
                        w2_exps = &rs.w2_expands;
                        w1_bank = rs.up_w1_bank_va;
                        w3_bank = rs.up_w3_bank_va;
                        w2_bank = rs.dn_w2_bank_va;
                        up_cs   = rs.up_c_scale_va;
                        dn_cs   = rs.w2_c_scale_va;
                    }

                    const auto gather_p = make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.ovf_tok_va, lp.ovf_x_va,
                                                             lp.dummy_sc_va, lp.hidden, mr);
                    if (!dev.launch_tpc_sync(gather_p, nullptr, err)) return false;
                    const uint64_t up_a = pi.use_fp8 ? lp.ovf_x_f8_va : lp.ovf_x_va;
                    if (pi.use_fp8) {
                        const auto qx_p = make_bf16_to_f8_quant_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_x_va, lp.ovf_x_f8_va, lp.ovf_row_scale_va, lp.dummy_sc_va, lp.hidden, mr);
                        if (!dev.launch_tpc_sync(qx_p, nullptr, err)) return false;
                    }
                    for (const auto& ep : *w1_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, up_a, w1_bank, lp.ovf_gu_va, nullptr, err)) {
                        return false;
                    }
                    for (const auto& ep : *w3_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, up_a, w3_bank,
                                             lp.ovf_gu_va + uint64_t(lp.inter) * 2ULL, nullptr, err)) {
                        return false;
                    }
                    if (pi.use_fp8) {
                        const auto rsu_p = make_f8_post_mme_rescale_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_gu_va, lp.ovf_gu_va, lp.ovf_row_scale_va, up_cs, 2u * lp.inter, mr, false);
                        if (!dev.launch_tpc_sync(rsu_p, nullptr, err)) return false;
                    }
                    const auto swiglu_p = make_swiglu_params(*swiglu_slot, lp.ovf_gu_va, lp.ovf_w_va, lp.ovf_act_va,
                                                             lp.inter, mr);
                    if (!dev.launch_tpc_sync(swiglu_p, nullptr, err)) return false;
                    const uint64_t dn_a = pi.use_fp8 ? lp.ovf_act_f8_va : lp.ovf_act_va;
                    if (pi.use_fp8) {
                        const auto qa_p = make_bf16_to_f8_quant_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_act_va, lp.ovf_act_f8_va, lp.ovf_row_scale_va, lp.dummy_sc_va, lp.inter, mr);
                        if (!dev.launch_tpc_sync(qa_p, nullptr, err)) return false;
                    }
                    for (const auto& ep : *w2_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    const uint64_t out_va = lp.moe_rout_va + uint64_t(ch.row_base) * h_row_bytes;
                    if (!dev.launch_mme_sync(dn_t, dn_a, w2_bank, out_va, nullptr, err)) {
                        return false;
                    }
                    if (pi.use_fp8) {
                        const auto rsd_p = make_f8_post_mme_rescale_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            out_va, out_va, lp.ovf_row_scale_va, dn_cs, lp.hidden, mr, false);
                        if (!dev.launch_tpc_sync(rsd_p, nullptr, err)) return false;
                    }
                    ++ovf_chunks_run;
                }
            }
        }
        if (prof_on && rank == 0u) {
            auto pt5 = std::chrono::steady_clock::now();
            p_ovf += pms(pt4, pt5);
            p_ovf_n += h_ovf_chunks.size();
        }
        finish_layer_epilogue();
        return true;
    }
};

} // namespace banz::dsv41


