// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 EP4 SRAM Ping-Pong MoE + Device-Generated HBM MME QMAN Chain Builder
// (`tools/banz_dsv41_ep4_pingpong.hpp`).
//
// Activates on EP4 packs (`dims.moe_tp_sharded == false`, `I = 2304`, `n_local = 96`, `H = 5120`,
// `R <= 6`) with `BANZ_DSV41_DD_EP4_PINGPONG=1`:
//   - Zero host drains and zero `read_route_meta_fn` inside the FFN block (1 unbroken `PreparedChain`
//     per layer covering FFN-prep, shared expert, on-device EP4 filtering + QMAN generation, dual-bank
//     45.00 MiB SRAM MXFP4 dequant + MME W13/W2 ping-pong, 2-wave SwiGLU, and rescaled BF16 reduce
//     directly to `comm_tx_va`).
//   - Exact 45.00 MiB dual-bank SRAM geometry (identical footprint to TP4 ping-pong, strictly disjoint
//     behind R<=6 attn SRAM inside <= 47 MiB):
//       * W13: 1 expert/bank (`5120 * 4608 = 22.50 MiB`), 36 stages alternating Bank 0 / Bank 1
//       * W2:  2 experts/bank (`2 * 2304 * 5120 = 22.50 MiB`), 18 stages alternating Bank 0 / Bank 1
//   - On typical `b = 6` (`~9` active local experts/rank), empty stages `s >= n_act` take ~0.3 us
//     in `deq` (early exit) and execute pure `PACKET_NOP`s in LowerQM (0 MME triggers!).
//   - Supports BOTH live 4D-strided EP4 `.bnzw` weight layouts (where `w1` and `w3` are separated by
//     `w2`) AND contiguous `w1||w3` EP4 packs with zero extra HBM or host pointer patching.
//   - All dynamic MME QMAN writes stay strictly in device HBM (`recipe_base[1]`, `addr_index=1`),
//     sharing exact hi32 with `mme_exec_dev_va` (`hbm_shared`) and validated via
//     `ge::validate_dyn_hbm_qman_pair` (zero Host-ECB TPC writes).

#include "banz/dyn_hbm_qman.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41 {

// ============================================================================
// Constants & Geometry (EP4 DSv4.1: H=5120, I=2304, E_local=96, E=384, R<=6)
// ============================================================================

inline constexpr uint32_t kEp4PingPongMaxRows        = 6u;
inline constexpr uint32_t kEp4PingPongHidden         = 5120u;
inline constexpr uint32_t kEp4PingPongInter          = 2304u;
inline constexpr uint32_t kEp4PingPongLocalExperts   = 96u;
inline constexpr uint32_t kEp4PingPongTotalExperts   = 384u;
inline constexpr uint32_t kEp4PingPongWorldSize      = 4u;
inline constexpr uint32_t kEp4PingPongTopk           = 6u;
inline constexpr uint32_t kEp4PingPongMinKSram       = 8u;   // Minimum supported even compact slot count
inline constexpr uint32_t kEp4PingPongDefaultKSram   = 18u;  // Default: 18 W13 + 9 W2 = 27 stages (81 KiB QMAN)
inline constexpr uint32_t kEp4PingPongMaxKSram       = 36u;  // Maximum compact slot capacity (54 stages, 162 KiB)
inline constexpr uint32_t kEp4PingPongKSram          = kEp4PingPongMaxKSram;
inline constexpr uint32_t kEp4PingPongMCap           = 8u;
inline constexpr uint32_t kEp4PingPongW13Batch       = 1u;   // 1 expert/bank = 22.50 MiB
inline constexpr uint32_t kEp4PingPongMaxW13Stages   = kEp4PingPongMaxKSram;      // 36
inline constexpr uint32_t kEp4PingPongW13Stages      = kEp4PingPongMaxW13Stages;
inline constexpr uint32_t kEp4PingPongW2Batch        = 2u;   // 2 experts/bank = 22.50 MiB
inline constexpr uint32_t kEp4PingPongMaxW2Stages    = kEp4PingPongMaxKSram / 2u; // 18
inline constexpr uint32_t kEp4PingPongW2Stages       = kEp4PingPongMaxW2Stages;
inline constexpr uint32_t kEp4PingPongQmanSlotsPerSt = 4u;   // 4 x 64B = 256B full TPC vector store
inline constexpr uint32_t kEp4PingPongSwigluWaveA    = 24u;  // Wave A at max k_sram=36 (slots 0..23)
inline constexpr uint32_t kEp4PingPongSwigluWaveB    = 12u;  // Wave B at max k_sram=36 (slots 24..35)
inline constexpr uint32_t kEp4PingPongCfgU32Count    = 256u;
inline constexpr uint64_t kEp4PingPongW13ExpBytes    = uint64_t(kEp4PingPongHidden) * (2ULL * kEp4PingPongInter); // 23,592,960 B (22.50 MiB)
inline constexpr uint64_t kEp4PingPongW2ExpBytes     = uint64_t(kEp4PingPongInter) * kEp4PingPongHidden;          // 11,796,480 B (11.25 MiB)
inline constexpr uint64_t kEp4PingPongBankBytes      = kEp4PingPongW13Batch * kEp4PingPongW13ExpBytes;            // 23,592,960 B (22.50 MiB)
inline constexpr uint64_t kEp4PingPongQmanCapBytes   = 196608ULL; // 192 KiB cap (162 KiB @ 36, 81 KiB @ 18, 72 KiB @ 16)

static_assert(kEp4PingPongW13Batch * kEp4PingPongW13ExpBytes == kEp4PingPongW2Batch * kEp4PingPongW2ExpBytes,
              "W13 1-expert bank and W2 2-expert bank must both equal 22.50 MiB");
static_assert(kEp4PingPongMaxW13Stages * kEp4PingPongW13Batch == kEp4PingPongMaxKSram,
              "W13 max stages must tile max k_sram exactly");
static_assert(kEp4PingPongMaxW2Stages * kEp4PingPongW2Batch == kEp4PingPongMaxKSram,
              "W2 max stages must tile max k_sram exactly");
static_assert(kEp4PingPongSwigluWaveA + kEp4PingPongSwigluWaveB == kEp4PingPongMaxKSram,
              "SwiGLU Wave A + Wave B must cover max k_sram exactly");

inline constexpr bool ep4_pingpong_valid_ksram(uint32_t k_sram) noexcept {
    return k_sram >= kEp4PingPongMinKSram && k_sram <= kEp4PingPongMaxKSram && (k_sram & 1u) == 0u;
}

// Even SwiGLU Wave A split (~2/3 of k_sram, capped to 24 TPCs and [4, k_sram - 2]):
//   k_sram = 36 -> Wave A 24 (0..23), Wave B 12 (24..35)
//   k_sram = 24 -> Wave A 16 (0..15), Wave B  8 (16..23)
//   k_sram = 20 -> Wave A 12 (0..11), Wave B  8 (12..19)
//   k_sram = 18 -> Wave A 12 (0..11), Wave B  6 (12..17)
//   k_sram = 16 -> Wave A 10 (0..9),  Wave B  6 (10..15)
//   k_sram = 14 -> Wave A 10 (0..9),  Wave B  4 (10..13)  (covers ~9 typical active experts in Wave A)
//   k_sram = 12 -> Wave A  8 (0..7),  Wave B  4 (8..11)
inline constexpr uint32_t ep4_pingpong_swiglu_wave_a(uint32_t k_sram) noexcept {
    if (k_sram == 14u) return 10u;
    uint32_t wa = ((k_sram * 2u) / 3u) & ~1u;
    if (wa > 24u) wa = 24u;
    if (wa + 2u > k_sram) wa = (k_sram >= 4u) ? (k_sram - 2u) : 2u;
    if (wa < 4u && k_sram >= 6u) wa = 4u;
    return wa;
}

inline constexpr uint32_t ep4_pingpong_swiglu_wave_b(uint32_t k_sram) noexcept {
    return k_sram - ep4_pingpong_swiglu_wave_a(k_sram);
}

// Reads `BANZ_DSV41_DD_EP4_PP_KSRAM` (even integer in [8..36]); defaults to 18 (27 stages, 81 KiB QMAN),
// or 36 (overflow-free for R<=6, topk=6) when `BANZ_DSV41_A2_SRAM_UNPACK=1` keeps weights linear.
inline uint32_t ep4_pingpong_configured_ksram() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_DD_EP4_PP_KSRAM");
    const char* fast_env = std::getenv("BANZ_DSV41_A2_SRAM_UNPACK");
    const uint32_t def_k =
        (fast_env != nullptr && std::strcmp(fast_env, "1") == 0) ? kEp4PingPongMaxKSram : kEp4PingPongDefaultKSram;
    if (raw == nullptr || raw[0] == '\0') return def_k;
    char* end = nullptr;
    const unsigned long val = std::strtoul(raw, &end, 10);
    if (end == raw || (end != nullptr && *end != '\0')) return def_k;
    const uint32_t k = static_cast<uint32_t>(val);
    return ep4_pingpong_valid_ksram(k) ? k : def_k;
}

// Reads `BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM` (0 = disabled; even integer in [primary+2..36]).
// Enables overflow-safe dual-tier promotion (e.g. primary 12 or 14 -> fallback 24) without dropping
// all the way to StepExecutor when a rare routing spike exceeds tight `k_sram`.
// When `BANZ_DSV41_A2_SRAM_UNPACK=1`, promotes fallback to 36 (overflow-free for R<=6, topk=6)
// whenever `primary_ksram < 36` so linear weights never fall back to SWZ-only RMW.
inline uint32_t ep4_pingpong_fallback_ksram(uint32_t primary_ksram) noexcept {
    const char* fast_env = std::getenv("BANZ_DSV41_A2_SRAM_UNPACK");
    if (fast_env != nullptr && std::strcmp(fast_env, "1") == 0) {
        return (primary_ksram < kEp4PingPongMaxKSram) ? kEp4PingPongMaxKSram : 0u;
    }
    const char* raw = std::getenv("BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM");
    if (raw == nullptr || raw[0] == '\0') return 0u;
    char* end = nullptr;
    const unsigned long val = std::strtoul(raw, &end, 10);
    if (end == raw || (end != nullptr && *end != '\0')) return 0u;
    const uint32_t k = static_cast<uint32_t>(val);
    return (ep4_pingpong_valid_ksram(k) && k > primary_ksram) ? k : 0u;
}

// Opt-in slim QMAN stages (`BANZ_DSV41_DD_EP4_PP_SLIM_QMAN=1`, default OFF):
// stage 0 of W13 and stage 0 of W2 emit the full 736B static MME descriptor WREG_BULK;
// follow-on stages omit the redundant 736B register reload (2.4x smaller QMAN stages).
inline bool ep4_pingpong_slim_qman_on() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_DD_EP4_PP_SLIM_QMAN");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

// Opt-in dynamic empty-stage TPC skip (`BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP=1`, default OFF):
// appends 512B device-patched HBM TPC QMAN triggers (256B NOP guard pad + 256B patchable slot) for every
// W13 deq, W2 deq, and SwiGLU wave. Empty stages `s >= n_act` execute pure NOPs (0 TPC launches, 0 EB=1)
// while static ECB `MSG_LONG` preserves exact cumulative SOB target counts.
inline bool ep4_pingpong_dynamic_skip_on() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

inline constexpr uint32_t kEp4PingPongTpcTrigPadBytes   = 256u;
inline constexpr uint32_t kEp4PingPongTpcTrigPatchBytes = 256u;
inline constexpr uint32_t kEp4PingPongTpcTrigStageBytes =
    kEp4PingPongTpcTrigPadBytes + kEp4PingPongTpcTrigPatchBytes; // 512 B per TPC trigger stage

// ============================================================================
// Dual-Bank 45.00 MiB SRAM Layout (Prefers Disjoint Placement Behind Attn SRAM)
// ============================================================================

struct Ep4PingPongSramLayout {
    uint64_t bank[2]            = {0ULL, 0ULL}; // Two 22.50 MiB linear FP8_143 ping-pong banks
    uint64_t total_bytes        = 0ULL;
    bool     disjoint_from_attn = false;        // True => banks sit after attn_sram (zero shared_down overlap)

    bool valid() const noexcept {
        return bank[0] != 0ULL && bank[1] == bank[0] + kEp4PingPongBankBytes &&
               total_bytes == 2ULL * kEp4PingPongBankBytes;
    }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      const DirectDecodeAttnSramLayout& attn_sram,
                      Ep4PingPongSramLayout& out,
                      std::string* err = nullptr) {
        out = Ep4PingPongSramLayout{};
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "ep4_pingpong: SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t usable_base = dd_align_up(sram_base + kDirectDecodeSramReservedBottom,
                                                 kDirectDecodeSramAlignBytes);
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        const uint64_t limit       = usable_base + budget;
        const uint64_t two_banks   = 2ULL * kEp4PingPongBankBytes;
        if (usable_base + two_banks > limit) {
            if (err != nullptr) *err = "ep4_pingpong: 45 MiB dual-bank SRAM exceeds budget";
            return false;
        }
        const uint64_t after_attn = dd_align_up(attn_sram.base + attn_sram.total_bytes,
                                                kDirectDecodeSramAlignBytes);
        if (attn_sram.base >= usable_base && after_attn >= attn_sram.base && after_attn + two_banks <= limit) {
            out.bank[0]            = after_attn;
            out.bank[1]            = after_attn + kEp4PingPongBankBytes;
            out.disjoint_from_attn = true;
        } else {
            out.bank[0]            = usable_base;
            out.bank[1]            = usable_base + kEp4PingPongBankBytes;
            out.disjoint_from_attn = false;
        }
        out.total_bytes = two_banks;
        return true;
    }
};

// ============================================================================
// Device-HBM Workspace Layout (~7.43 MiB global_hbm + 192 KiB hbm_shared QMAN)
// ============================================================================

struct Ep4PingPongWorkspaceVas {
    uint64_t slab_base_va     = 0ULL;
    uint64_t slab_bytes       = 0ULL;
    uint64_t moe_x_exp_va     = 0ULL; // FP8_143 [5120, 8, 36]  (1,474,560 B)
    uint64_t moe_y_w13_va     = 0ULL; // BF16    [4608, 8, 36]  (2,654,208 B)
    uint64_t moe_act_exp_va   = 0ULL; // FP8_143 [2304, 8, 36]  (  663,552 B)
    uint64_t moe_y_w2_va      = 0ULL; // BF16    [5120, 8, 36]  (2,949,120 B)
    uint64_t exp_cnt_va       = 0ULL; // I32     [64, 36]       (    9,216 B)
    uint64_t exp_tw_va        = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t exp_sx_va        = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t exp_as_va        = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t tok_em_va        = 0ULL; // I32     [64, 6, R]     (    9,216 B)
    uint64_t exp_meta_va      = 0ULL; // I32     [64, 2]        (      512 B)
    uint64_t tok_active_va    = 0ULL; // I32     [R]            (      256 B; optional: 0 => all rows active)
    uint64_t cfg_u32_va       = 0ULL; // I32     [256]          (    1,024 B)
    uint64_t overflow_flag_va = 0ULL; // I32     [64]           (      256 B; sticky latch: 1 if any layer n_act > k_sram)
    uint64_t qman_hbm_va      = 0ULL; // I32     [qman_bytes/4] (  196,608 B; hbm_shared recipe_base[1])
    uint64_t qman_hbm_bytes   = 0ULL;

    bool valid_hbm_only(std::string* err = nullptr) const {
        if (!::ge::validate_dyn_hbm_qman_va(qman_hbm_va, err)) return false;
        if (qman_hbm_bytes < 4096ULL || (qman_hbm_bytes & 255ULL) != 0ULL) {
            if (err != nullptr) *err = "ep4_pingpong: qman_hbm_bytes must be >= 4096 and 256B-aligned";
            return false;
        }
        const std::array<uint64_t, 13> req_vas = {
            moe_x_exp_va, moe_y_w13_va,     moe_act_exp_va, moe_y_w2_va,
            exp_cnt_va,   exp_tw_va,        exp_sx_va,      exp_as_va,
            tok_em_va,    exp_meta_va,      cfg_u32_va,     overflow_flag_va,
            qman_hbm_va,
        };
        for (uint64_t va : req_vas) {
            if (!::ge::is_valid_g2_hbm_qman_va(va)) {
                if (err != nullptr) *err = "ep4_pingpong: workspace VA is not a 256B-aligned Gaudi 2 HBM address";
                return false;
            }
        }
        if (tok_active_va != 0ULL && !::ge::is_valid_g2_hbm_qman_va(tok_active_va)) {
            if (err != nullptr) *err = "ep4_pingpong: tok_active_va is not a 256B-aligned Gaudi 2 HBM address";
            return false;
        }
        return true;
    }
};

struct Ep4PingPongWorkspaceLayout {
    uint64_t off_moe_x_exp     = 0ULL;
    uint64_t off_moe_y_w13     = 0ULL;
    uint64_t off_moe_act_exp   = 0ULL;
    uint64_t off_moe_y_w2      = 0ULL;
    uint64_t off_exp_cnt       = 0ULL;
    uint64_t off_exp_tw        = 0ULL;
    uint64_t off_exp_sx        = 0ULL;
    uint64_t off_exp_as        = 0ULL;
    uint64_t off_tok_em        = 0ULL;
    uint64_t off_exp_meta      = 0ULL;
    uint64_t off_tok_active    = 0ULL;
    uint64_t off_cfg_u32       = 0ULL;
    uint64_t off_overflow_flag = 0ULL;
    uint64_t off_qman_hbm      = 0ULL;
    uint64_t qman_hbm_bytes    = kEp4PingPongQmanCapBytes;
    uint64_t total_bytes       = 0ULL;

    static Ep4PingPongWorkspaceLayout compute(uint32_t max_rows = kEp4PingPongMaxRows,
                                              bool include_qman_in_slab = true) noexcept {
        const uint64_t R = std::max<uint64_t>(1ULL, std::min<uint64_t>(max_rows, kEp4PingPongMaxRows));
        const uint64_t K = kEp4PingPongMaxKSram;
        const uint64_t M = kEp4PingPongMCap;
        const uint64_t H = kEp4PingPongHidden;
        const uint64_t I = kEp4PingPongInter;
        const uint64_t J = kEp4PingPongTopk;
        auto bump = [](uint64_t& cur, uint64_t bytes) noexcept -> uint64_t {
            const uint64_t off = dd_align_up(cur, 256ULL);
            cur = dd_align_up(off + std::max<uint64_t>(256ULL, bytes), 256ULL);
            return off;
        };
        Ep4PingPongWorkspaceLayout l{};
        uint64_t cur        = 0ULL;
        l.off_moe_x_exp     = bump(cur, H * M * K * 1ULL);
        l.off_moe_y_w13     = bump(cur, (2ULL * I) * M * K * 2ULL);
        l.off_moe_act_exp   = bump(cur, I * M * K * 1ULL);
        l.off_moe_y_w2      = bump(cur, H * M * K * 2ULL);
        l.off_exp_cnt       = bump(cur, 64ULL * K * sizeof(int32_t));
        l.off_exp_tw        = bump(cur, 64ULL * K * sizeof(float));
        l.off_exp_sx        = bump(cur, 64ULL * K * sizeof(float));
        l.off_exp_as        = bump(cur, 64ULL * K * sizeof(float));
        l.off_tok_em        = bump(cur, 64ULL * J * R * sizeof(int32_t));
        l.off_exp_meta      = bump(cur, 64ULL * 2ULL * sizeof(int32_t));
        l.off_tok_active    = bump(cur, R * sizeof(int32_t));
        l.off_cfg_u32       = bump(cur, uint64_t(kEp4PingPongCfgU32Count) * sizeof(uint32_t));
        l.off_overflow_flag = bump(cur, 64ULL * sizeof(int32_t));
        l.off_qman_hbm      = include_qman_in_slab ? bump(cur, kEp4PingPongQmanCapBytes) : 0ULL;
        l.qman_hbm_bytes    = kEp4PingPongQmanCapBytes;
        l.total_bytes       = cur;
        return l;
    }

    Ep4PingPongWorkspaceVas bind(uint64_t hbm_base_va,
                                 bool with_tok_active = true,
                                 uint64_t qman_hbm_va_override = 0ULL) const noexcept {
        Ep4PingPongWorkspaceVas v{};
        v.slab_base_va     = hbm_base_va;
        v.slab_bytes       = total_bytes;
        v.moe_x_exp_va     = hbm_base_va + off_moe_x_exp;
        v.moe_y_w13_va     = hbm_base_va + off_moe_y_w13;
        v.moe_act_exp_va   = hbm_base_va + off_moe_act_exp;
        v.moe_y_w2_va      = hbm_base_va + off_moe_y_w2;
        v.exp_cnt_va       = hbm_base_va + off_exp_cnt;
        v.exp_tw_va        = hbm_base_va + off_exp_tw;
        v.exp_sx_va        = hbm_base_va + off_exp_sx;
        v.exp_as_va        = hbm_base_va + off_exp_as;
        v.tok_em_va        = hbm_base_va + off_tok_em;
        v.exp_meta_va      = hbm_base_va + off_exp_meta;
        v.tok_active_va    = with_tok_active ? (hbm_base_va + off_tok_active) : 0ULL;
        v.cfg_u32_va       = hbm_base_va + off_cfg_u32;
        v.overflow_flag_va = hbm_base_va + off_overflow_flag;
        v.qman_hbm_va      = (qman_hbm_va_override != 0ULL) ? qman_hbm_va_override : (hbm_base_va + off_qman_hbm);
        v.qman_hbm_bytes   = qman_hbm_bytes;
        return v;
    }
};

// ============================================================================
// EP4 Ping-Pong Kernel Names, Compiled Entries & 4D Weight Windows
// ============================================================================

struct Ep4PingPongKernelNames {
    static constexpr const char* kPackQman        = "banz_dsv4_ep4_sram_pack_qman";
    static constexpr const char* kDeqBatchedF8    = "banz_dsv4_mxfp4_deq_ep4_batched_f8";
    static constexpr const char* kDeqFastF8       = "banz_dsv4_mxfp4_deq_ep4_fast_f8";
    static constexpr const char* kDeqFastSwzF8    = "banz_dsv4_mxfp4_deq_ep4_fast_swz_f8";
    static constexpr const char* kSramSwigluF8    = "banz_dsv4_ep4_sram_swiglu_f8";
    static constexpr const char* kMmeReduceF8     = "banz_dsv4_ep4_mxfp4_mme_reduce_f8";
    static constexpr const char* kRouterPackQman  = "banz_dsv4_ep4_router_pack_qman";
    static constexpr const char* kReduceSinkhorn  = "banz_dsv4_ep4_reduce_sinkhorn_f8";
};

struct Ep4PingPongKernels {
    DirectDecodeKernelEntry pack_qman;          // banz_dsv4_ep4_sram_pack_qman (14T, 2 SRF)
    DirectDecodeKernelEntry deq_batched_f8;     // banz_dsv4_mxfp4_deq_ep4_batched_f8 (5T, 2 SRF)
    DirectDecodeKernelEntry sram_swiglu_f8;     // banz_dsv4_ep4_sram_swiglu_f8 (8T, 4 SRF)
    DirectDecodeKernelEntry mme_reduce_f8;      // banz_dsv4_ep4_mxfp4_mme_reduce_f8 (9T, 2 SRF)
    DirectDecodeKernelEntry router_pack_qman;   // optional fused router + pack_qman (16T, 7 SRF)
    DirectDecodeKernelEntry reduce_sinkhorn_f8; // optional fused reduce + sinkhorn (16T, 7 SRF)

    bool complete() const noexcept {
        return pack_qman.valid() && deq_batched_f8.valid() &&
               sram_swiglu_f8.valid() && mme_reduce_f8.valid();
    }
};

// Uniform 4D strided tensor descriptors for one layer's EP4 MXFP4 weights (`w1`/`w3` and `w2`).
// Supports BOTH live EP4 `.bnzw` packs (`fp4_contiguous_w13 == false`, e.g. `s2 = 12,533,760`,
// `s3 = 18,800,640`) AND contiguous `w1||w3` EP4 packs (`fp4_contiguous_w13 == true`).
struct Ep4PingPongLayerWeights {
    ::ge::BlockTpcTensor w13_pk{}; // U8 [2560, 2304, 2, 96]
    ::ge::BlockTpcTensor w13_st{}; // U8 [160,  2304, 2, 96]
    ::ge::BlockTpcTensor w2_pk{};  // U8 [1152, 5120, 1, 96]
    ::ge::BlockTpcTensor w2_st{};  // U8 [72,   5120, 1, 96]

    static bool build_from_layer(const DirectDecodeLayerWeights& lw,
                                 Ep4PingPongLayerWeights& out,
                                 std::string* err = nullptr) {
        out = Ep4PingPongLayerWeights{};
        auto fail = [err](std::string msg) {
            if (err != nullptr) *err = std::move(msg);
            return false;
        };
        const uint32_t H = kEp4PingPongHidden;
        const uint32_t I = kEp4PingPongInter;
        const uint32_t E = lw.local_n_experts;
        if (E != kEp4PingPongLocalExperts) {
            return fail("ep4_pingpong: requires local_n_experts == 96 (got " + std::to_string(E) + ")");
        }

        std::vector<uint64_t> up_w(size_t(E) * 2u), up_s(size_t(E) * 2u);
        std::vector<uint64_t> dn_w(E), dn_s(E);
        const uint64_t kW1Bytes = uint64_t(H / 2u) * I;
        const uint64_t kS1Bytes = uint64_t(H / 32u) * I;
        const uint64_t kW2Bytes = uint64_t(I / 2u) * H;
        const uint64_t kS2Bytes = uint64_t(I / 32u) * H;

        for (uint32_t l = 0u; l < E; ++l) {
            if (lw.fp4_contiguous_w13) {
                const uint64_t w13_st_b = (lw.fp4_w13_stride > 0u) ? lw.fp4_w13_stride : (2ULL * kW1Bytes);
                const uint64_t s13_st_b = (lw.fp4_s13_stride > 0u) ? lw.fp4_s13_stride : (2ULL * kS1Bytes);
                const uint64_t w2_st_b  = (lw.fp4_w2_stride > 0u)  ? lw.fp4_w2_stride  : kW2Bytes;
                const uint64_t s2_st_b  = (lw.fp4_s2_stride > 0u)  ? lw.fp4_s2_stride  : kS2Bytes;
                up_w[size_t(l) * 2u]      = lw.fp4_pk13_va + uint64_t(l) * w13_st_b;
                up_w[size_t(l) * 2u + 1u] = up_w[size_t(l) * 2u] + kW1Bytes;
                up_s[size_t(l) * 2u]      = lw.fp4_st13_va + uint64_t(l) * s13_st_b;
                up_s[size_t(l) * 2u + 1u] = up_s[size_t(l) * 2u] + kS1Bytes;
                dn_w[l]                   = lw.fp4_pk2_va + uint64_t(l) * w2_st_b;
                dn_s[l]                   = lw.fp4_st2_va + uint64_t(l) * s2_st_b;
            } else {
                up_w[size_t(l) * 2u]      = lw.w1_pk_va[l];
                up_w[size_t(l) * 2u + 1u] = lw.w3_pk_va[l];
                up_s[size_t(l) * 2u]      = lw.w1_st_va[l];
                up_s[size_t(l) * 2u + 1u] = lw.w3_st_va[l];
                dn_w[l]                   = lw.w2_pk_va[l];
                dn_s[l]                   = lw.w2_st_va[l];
            }
        }

        auto make_4d = [&](const std::vector<uint64_t>& vas, uint32_t row_bytes, uint32_t n_rows,
                           uint32_t parts, ::ge::BlockTpcTensor& dst, const char* tag) -> bool {
            const uint64_t mat_bytes = uint64_t(row_bytes) * n_rows;
            const uint64_t base      = vas[0];
            if (base == 0ULL) return fail(std::string("ep4_pingpong: zero base VA for ") + tag);
            const uint64_t p1 = (parts > 1u) ? vas[1] : (base + mat_bytes);
            const uint64_t l1 = (E > 1u) ? vas[parts] : (base + (p1 - base) * parts);
            if (p1 < base || l1 < base) return fail(std::string("ep4_pingpong: descending VAs for ") + tag);
            const uint64_t s2 = p1 - base;
            const uint64_t s3 = l1 - base;
            if (s2 < mat_bytes || s3 < s2 * (parts - 1u) + mat_bytes) {
                return fail(std::string("ep4_pingpong: overlapping strides for ") + tag);
            }
            if (s2 > 0xFFFFFFFFULL || s3 > 0xFFFFFFFFULL) {
                return fail(std::string("ep4_pingpong: stride exceeds 32 bits for ") + tag);
            }
            for (uint32_t l = 0u; l < E; ++l) {
                for (uint32_t p = 0u; p < parts; ++p) {
                    if (vas[size_t(l) * parts + p] != base + uint64_t(p) * s2 + uint64_t(l) * s3) {
                        return fail(std::string("ep4_pingpong: non-uniform expert spacing for ") + tag);
                    }
                }
            }
            dst = dd_make_tpc_tensor_4d_strided(base, ::ge::kTpcDtUint8, row_bytes, n_rows, parts, E,
                                                row_bytes, static_cast<uint32_t>(s2), static_cast<uint32_t>(s3));
            return true;
        };

        return make_4d(up_w, H / 2u,  I, 2u, out.w13_pk, "w13_pk") &&
               make_4d(up_s, H / 32u, I, 2u, out.w13_st, "w13_st") &&
               make_4d(dn_w, I / 2u,  H, 1u, out.w2_pk,  "w2_pk") &&
               make_4d(dn_s, I / 32u, H, 1u, out.w2_st,  "w2_st");
    }
};

// ============================================================================
// HBM QMAN Stage Plan (Configurable Even k_sram in [8..36], Default 18 -> 27 Stages)
// ============================================================================

struct Ep4PingPongQmanPlan {
    std::array<std::array<uint32_t, 2>, kEp4PingPongMaxW13Stages> w13_off{};
    std::array<std::array<uint32_t, 2>, kEp4PingPongMaxW13Stages> w13_size{};
    std::array<std::array<uint32_t, 2>, kEp4PingPongMaxW2Stages>  w2_off{};
    std::array<std::array<uint32_t, 2>, kEp4PingPongMaxW2Stages>  w2_size{};
    std::array<uint32_t, kEp4PingPongMaxW13Stages>                w13_tpc_off{};
    std::array<uint32_t, kEp4PingPongMaxW2Stages>                 w2_tpc_off{};
    uint32_t                                                      swiglu_a_tpc_off = 0u;
    uint32_t                                                      swiglu_b_tpc_off = 0u;
    uint32_t                                                      tpc_trig_size    = 0u;
    std::vector<uint8_t>                                          qman_init_bytes;
    std::array<uint32_t, kEp4PingPongCfgU32Count>                 cfg_u32{};
    uint32_t                                                      k_sram        = kEp4PingPongDefaultKSram;
    uint32_t                                                      n_w13_stages  = kEp4PingPongDefaultKSram;
    uint32_t                                                      n_w2_stages   = kEp4PingPongDefaultKSram / 2u;
    uint32_t                                                      swiglu_wave_a = ep4_pingpong_swiglu_wave_a(kEp4PingPongDefaultKSram);
    uint32_t                                                      swiglu_wave_b = ep4_pingpong_swiglu_wave_b(kEp4PingPongDefaultKSram);
    bool                                                          slim_qman     = false;
    bool                                                          dynamic_skip  = false;
    bool                                                          valid         = false;

    // `ep_strided = true` (default): live EP4 pack (`gid % world == rank, local_e = gid / world`).
    // `ep_strided = false`: contiguous EP4 (`gid in [rank*96, (rank+1)*96), local_e = gid - rank*96`).
    // `k_sram_override == 0`: reads `BANZ_DSV41_DD_EP4_PP_KSRAM` (default 18; supports 8..36 even).
    // `slim_qman_override < 0`: reads `BANZ_DSV41_DD_EP4_PP_SLIM_QMAN` (default 0).
    // `dynamic_skip_override < 0`: reads `BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP` (default 0).
    static bool build(const ::ge::MmeDescriptorTemplate& w13_tmpl,
                      const ::ge::MmeDescriptorTemplate& w2_tmpl,
                      const Ep4PingPongWorkspaceVas& ws,
                      const Ep4PingPongSramLayout& sram,
                      uint32_t rank,
                      Ep4PingPongQmanPlan& out,
                      std::string* err = nullptr,
                      bool ep_strided = true,
                      uint32_t world_size = kEp4PingPongWorldSize,
                      uint32_t k_sram_override = 0u,
                      int slim_qman_override = -1,
                      int dynamic_skip_override = -1) {
        out = Ep4PingPongQmanPlan{};
        auto fail = [err](std::string msg) {
            if (err != nullptr) *err = std::move(msg);
            return false;
        };
        if (!ws.valid_hbm_only(err)) return false;
        if (!sram.valid()) return fail("ep4_pingpong: invalid dual-bank SRAM layout");
        if (world_size == 0u || rank >= world_size) {
            return fail("ep4_pingpong: invalid rank/world_size");
        }
        const uint32_t k_sram = (k_sram_override == 0u) ? ep4_pingpong_configured_ksram() : k_sram_override;
        if (!ep4_pingpong_valid_ksram(k_sram)) {
            return fail("ep4_pingpong: k_sram must be an even integer in [8..36] (got " +
                        std::to_string(k_sram) + ")");
        }
        const uint32_t n_w13  = k_sram;
        const uint32_t n_w2   = k_sram / kEp4PingPongW2Batch;
        const uint32_t wave_a = ep4_pingpong_swiglu_wave_a(k_sram);
        const uint32_t wave_b = k_sram - wave_a;

        auto check_key = [&](const ::ge::MmeDescriptorTemplate& t, uint32_t k, uint32_t n, const char* tag) {
            if (t.key.m != kEp4PingPongMCap || t.key.k != k || t.key.n != n ||
                t.key.dtype != ::ge::MmeDType::FP8_143 || t.key.out_dtype != ::ge::MmeDType::BF16 ||
                t.key.trans_a != 0u || t.key.trans_b != 1u) {
                return fail(std::string("ep4_pingpong: unexpected ") + tag + " MME shape/dtype");
            }
            return true;
        };
        if (!check_key(w13_tmpl, kEp4PingPongHidden, 2u * kEp4PingPongInter, "w13_cap8") ||
            !check_key(w2_tmpl, kEp4PingPongInter, kEp4PingPongHidden, "w2_cap8")) {
            return false;
        }

        // Build per-engine HBM QMAN stage templates (`num_patch_slots = 4` = 256B full TPC vector store;
        // W13 patches slot 0 and fills slots 1..3 with NOP; W2 patches slots 0..1 and fills 2..3 with NOP).
        const bool use_slim = (slim_qman_override < 0) ? ep4_pingpong_slim_qman_on() : (slim_qman_override != 0);
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w13{};
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w13_slim{};
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w2{};
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w2_slim{};
        for (uint32_t e = 0u; e < 2u; ++e) {
            ::ge::DynHbmQmanStageConfig c13{};
            c13.mme_tmpl              = &w13_tmpl;
            c13.engine_id             = e;
            c13.num_patch_slots       = kEp4PingPongQmanSlotsPerSt;
            c13.default_addr_a        = ws.moe_x_exp_va;
            c13.default_addr_b        = sram.bank[0];
            c13.default_addr_c        = ws.moe_y_w13_va;
            c13.include_entry_fence   = false;
            c13.msg_long_addr         = 0ULL;
            c13.finish_eng_barrier    = true;
            c13.finish_swtc           = false;
            c13.omit_static_wreg_bulk = false;
            if (!::ge::build_dyn_hbm_qman_stage_template(c13, st_w13[e], err)) return false;
            if (use_slim) {
                c13.omit_static_wreg_bulk = true;
                if (!::ge::build_dyn_hbm_qman_stage_template(c13, st_w13_slim[e], err)) return false;
            }

            ::ge::DynHbmQmanStageConfig c2{};
            c2.mme_tmpl              = &w2_tmpl;
            c2.engine_id             = e;
            c2.num_patch_slots       = kEp4PingPongQmanSlotsPerSt;
            c2.default_addr_a        = ws.moe_act_exp_va;
            c2.default_addr_b        = sram.bank[0];
            c2.default_addr_c        = ws.moe_y_w2_va;
            c2.include_entry_fence   = false;
            c2.msg_long_addr         = 0ULL;
            c2.finish_eng_barrier    = true;
            c2.finish_swtc           = false;
            c2.omit_static_wreg_bulk = false;
            if (!::ge::build_dyn_hbm_qman_stage_template(c2, st_w2[e], err)) return false;
            if (use_slim) {
                c2.omit_static_wreg_bulk = true;
                if (!::ge::build_dyn_hbm_qman_stage_template(c2, st_w2_slim[e], err)) return false;
            }
        }

        auto check_deltas = [&](const std::array<::ge::DynHbmQmanStageTemplate, 2>& st, const char* tag) {
            if (st[0].eff_delta_a != st[1].eff_delta_a ||
                st[0].eff_delta_b != st[1].eff_delta_b ||
                st[0].eff_delta_c != st[1].eff_delta_c ||
                st[0].eff_delta_cout1 != 0 || st[1].eff_delta_cout1 != 0) {
                return fail(std::string("ep4_pingpong: MME0/MME1 base delta mismatch on ") + tag);
            }
            if ((st[0].slots_base_offset & 255u) != 0u || (st[1].slots_base_offset & 255u) != 0u) {
                return fail(std::string("ep4_pingpong: patch slots must be 256B-aligned on ") + tag);
            }
            return true;
        };
        if (!check_deltas(st_w13, "w13_cap8") || !check_deltas(st_w2, "w2_cap8")) return false;

        // Default stage offsets [0..107] and dynamic TPC trigger offsets [140..195] to -1 (inactive).
        out.cfg_u32.fill(0u);
        for (uint32_t i = 0u; i < 108u; ++i) {
            out.cfg_u32[i] = static_cast<uint32_t>(-1);
        }
        for (uint32_t i = 140u; i <= 195u; ++i) {
            out.cfg_u32[i] = static_cast<uint32_t>(-1);
        }
        const bool use_dyn_skip =
            (dynamic_skip_override < 0) ? ep4_pingpong_dynamic_skip_on() : (dynamic_skip_override != 0);

        std::vector<uint8_t> buf;
        buf.reserve(static_cast<size_t>(ws.qman_hbm_bytes));
        auto append_stage = [&](const ::ge::DynHbmQmanStageTemplate& st,
                                uint32_t& out_stage_off,
                                uint32_t& out_stage_sz,
                                uint32_t& out_slots_u32_off) {
            const uint32_t aligned = static_cast<uint32_t>(dd_align_up(buf.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
            if (aligned > buf.size()) buf.resize(aligned, 0u);
            out_stage_off     = aligned;
            out_stage_sz      = st.size_bytes();
            out_slots_u32_off = (aligned + st.slots_base_offset) / 4u;
            buf.insert(buf.end(), st.bytes.begin(), st.bytes.end());
        };

        for (uint32_t s = 0u; s < n_w13; ++s) {
            for (uint32_t e = 0u; e < 2u; ++e) {
                uint32_t slots_u32 = 0u;
                const auto& tmpl = (use_slim && s > 0u) ? st_w13_slim[e] : st_w13[e];
                append_stage(tmpl, out.w13_off[s][e], out.w13_size[s][e], slots_u32);
                out.cfg_u32[(e == 0u ? 0u : kEp4PingPongMaxW13Stages) + s] = slots_u32;
            }
        }
        for (uint32_t p = 0u; p < n_w2; ++p) {
            for (uint32_t e = 0u; e < 2u; ++e) {
                uint32_t slots_u32 = 0u;
                const auto& tmpl = (use_slim && p > 0u) ? st_w2_slim[e] : st_w2[e];
                append_stage(tmpl, out.w2_off[p][e], out.w2_size[p][e], slots_u32);
                out.cfg_u32[(e == 0u ? 72u : 90u) + p] = slots_u32;
            }
        }
        if (use_dyn_skip) {
            std::vector<uint8_t> tpc_trig_tmpl;
            tpc_trig_tmpl.reserve(kEp4PingPongTpcTrigStageBytes);
            for (uint32_t i = 0u; i < kEp4PingPongTpcTrigPadBytes / 8u; ++i) {
                ::ge::append_qman_nop(tpc_trig_tmpl, /*eng_barrier=*/false, /*msg_barrier=*/false, /*swtc=*/false);
            }
            for (uint32_t i = 0u; i < kEp4PingPongTpcTrigPatchBytes / 8u; ++i) {
                ::ge::append_qman_nop(tpc_trig_tmpl, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/false);
            }
            auto append_tpc_trig = [&](uint32_t& out_stage_off, uint32_t& out_patch_u32_off) {
                const uint32_t aligned = static_cast<uint32_t>(
                    dd_align_up(buf.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
                if (aligned > buf.size()) buf.resize(aligned, 0u);
                out_stage_off     = aligned;
                out_patch_u32_off = (aligned + kEp4PingPongTpcTrigPadBytes) / 4u;
                buf.insert(buf.end(), tpc_trig_tmpl.begin(), tpc_trig_tmpl.end());
            };
            for (uint32_t s = 0u; s < n_w13; ++s) {
                uint32_t patch_u32 = 0u;
                append_tpc_trig(out.w13_tpc_off[s], patch_u32);
                out.cfg_u32[140u + s] = patch_u32;
            }
            for (uint32_t p = 0u; p < n_w2; ++p) {
                uint32_t patch_u32 = 0u;
                append_tpc_trig(out.w2_tpc_off[p], patch_u32);
                out.cfg_u32[176u + p] = patch_u32;
            }
            uint32_t swa_u32 = 0u, swb_u32 = 0u;
            append_tpc_trig(out.swiglu_a_tpc_off, swa_u32);
            append_tpc_trig(out.swiglu_b_tpc_off, swb_u32);
            out.cfg_u32[194u] = swa_u32;
            out.cfg_u32[195u] = swb_u32;
            out.tpc_trig_size = kEp4PingPongTpcTrigStageBytes;
        }
        const size_t padded_total = static_cast<size_t>(dd_align_up(buf.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
        buf.resize(padded_total, 0u);
        if (buf.size() > ws.qman_hbm_bytes) {
            return fail("ep4_pingpong: packed HBM QMAN buffer (" + std::to_string(buf.size()) +
                        " B) exceeds allocated qman_hbm_bytes (" + std::to_string(ws.qman_hbm_bytes) + " B)");
        }

        auto add_delta = [](uint64_t va, int64_t delta) noexcept -> uint64_t {
            return static_cast<uint64_t>(static_cast<int64_t>(va) + delta);
        };
        auto set_va64 = [&](uint32_t idx, uint64_t va) noexcept {
            out.cfg_u32[idx]      = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
            out.cfg_u32[idx + 1u] = static_cast<uint32_t>(va >> 32u);
        };

        const uint64_t x_va   = add_delta(ws.moe_x_exp_va,   st_w13[0].eff_delta_a);
        const uint64_t y13_va = add_delta(ws.moe_y_w13_va,   st_w13[0].eff_delta_c);
        const uint64_t a_va   = add_delta(ws.moe_act_exp_va, st_w2[0].eff_delta_a);
        const uint64_t y2_va  = add_delta(ws.moe_y_w2_va,    st_w2[0].eff_delta_c);
        const uint64_t s13_b0 = add_delta(sram.bank[0],      st_w13[0].eff_delta_b);
        const uint64_t s13_b1 = add_delta(sram.bank[1],      st_w13[0].eff_delta_b);
        const uint64_t s2_b0  = add_delta(sram.bank[0],      st_w2[0].eff_delta_b);
        const uint64_t s2_b1  = add_delta(sram.bank[1],      st_w2[0].eff_delta_b);

        set_va64(108u, x_va);
        out.cfg_u32[110u] = kEp4PingPongHidden * kEp4PingPongMCap;                 // 40,960 B
        set_va64(111u, y13_va);
        out.cfg_u32[113u] = (2u * kEp4PingPongInter) * kEp4PingPongMCap * 2u;      // 73,728 B
        set_va64(114u, a_va);
        out.cfg_u32[116u] = kEp4PingPongInter * kEp4PingPongMCap;                  // 18,432 B
        set_va64(117u, y2_va);
        out.cfg_u32[119u] = kEp4PingPongHidden * kEp4PingPongMCap * 2u;            // 81,920 B

        set_va64(120u, s13_b0);
        out.cfg_u32[122u] = static_cast<uint32_t>(kEp4PingPongW13ExpBytes);        // 23,592,960 B
        set_va64(123u, s13_b1);
        out.cfg_u32[125u] = n_w13;                                                 // 18 default (16..36)

        set_va64(126u, s2_b0);
        out.cfg_u32[128u] = static_cast<uint32_t>(kEp4PingPongW2ExpBytes);         // 11,796,480 B
        set_va64(129u, s2_b1);
        out.cfg_u32[131u] = n_w2;                                                  // 9 default (8..18)

        out.cfg_u32[132u] = k_sram;                                                // 18 default (16..36)
        out.cfg_u32[133u] = kEp4PingPongLocalExperts;                              // 96
        out.cfg_u32[134u] = rank;
        out.cfg_u32[135u] = world_size;                                            // 4
        out.cfg_u32[136u] = ep_strided ? 1u : 0u;
        out.cfg_u32[137u] = use_dyn_skip ? 1u : 0u;
        out.cfg_u32[196u] = wave_a;

        out.k_sram          = k_sram;
        out.n_w13_stages    = n_w13;
        out.n_w2_stages     = n_w2;
        out.swiglu_wave_a   = wave_a;
        out.swiglu_wave_b   = wave_b;
        out.slim_qman       = use_slim;
        out.dynamic_skip    = use_dyn_skip;
        out.qman_init_bytes = std::move(buf);
        out.valid           = true;
        return true;
    }
};

struct DirectDecodeEp4PingPongBinding {
    Ep4PingPongKernels      kernels{};
    Ep4PingPongWorkspaceVas ws{};
    Ep4PingPongSramLayout   sram{};
    Ep4PingPongQmanPlan     plan{};

    bool valid(std::string* err = nullptr) const {
        if (!kernels.complete()) {
            if (err != nullptr) *err = "ep4_pingpong: missing one or more compiled EP4 Ping-Pong TPC ELFs";
            return false;
        }
        if (!ws.valid_hbm_only(err)) return false;
        if (!sram.valid()) {
            if (err != nullptr) *err = "ep4_pingpong: invalid dual-bank SRAM layout";
            return false;
        }
        if (!plan.valid || !ep4_pingpong_valid_ksram(plan.k_sram) ||
            plan.n_w13_stages != plan.k_sram || plan.n_w2_stages * kEp4PingPongW2Batch != plan.k_sram ||
            plan.swiglu_wave_a + plan.swiglu_wave_b != plan.k_sram) {
            if (err != nullptr) *err = "ep4_pingpong: QMAN stage plan not built or invalid k_sram";
            return false;
        }
        return true;
    }
};

// ============================================================================
// Unbroken Per-Layer FFN + EP4 SRAM Ping-Pong MoE Chain Builder
// ============================================================================

namespace detail_dag {

// Dedicated SOB slots behind `build_ffn_stage_ops` (which uses TPC 0..5, MME 0..3):
inline constexpr int32_t kEp4PpT6_PackQman = 6;
inline constexpr int32_t kEp4PpT7_DeqBank0 = 7;
inline constexpr int32_t kEp4PpT8_DeqBank1 = 8;
inline constexpr int32_t kEp4PpT9_SwigluA  = 9;
inline constexpr int32_t kEp4PpT10_SwigluB = 10;

inline constexpr int32_t kEp4PpM4_Bank0    = 4;
inline constexpr int32_t kEp4PpM5_Bank1    = 5;
inline constexpr int32_t kEp4PpM6_W13WaveA = 6;
inline constexpr int32_t kEp4PpM7_Done     = 7;

inline ::ge::ChainOpSpec make_ep4_dyn_hbm_qman_mme_op(const std::array<uint32_t, 2>& stage_off,
                                                      const std::array<uint32_t, 2>& stage_sz,
                                                      uint32_t wait_mask,
                                                      int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group    = ::ge::kScalGroupMme;
    op.kind            = ::ge::ChainOpKind::kDynHbmQmanMme;
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask   = wait_mask;
    op.mme_engine_mask = 0x3u;
    op.dyn_qman_off    = stage_off;
    op.dyn_qman_size   = stage_sz;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    return op;
}

// Builds ONE unbroken per-layer FFN chain (`ffn_prep` + shared expert + device EP4 QMAN pack +
// 36-stage W13 dual-bank SRAM ping-pong + 2-wave SwiGLU + 18-stage W2 dual-bank SRAM ping-pong +
// BF16 reduce directly to `comm_tx_va`). Zero host drains, zero route reads, zero Host-ECB TPC writes.
inline std::vector<::ge::ChainOpSpec> build_ffn_ep4_pingpong_chain_ops(uint32_t rows,
                                                                       uint32_t rank,
                                                                       const DirectDecodeDims& d,
                                                                       const DirectDecodeConfig& cfg,
                                                                       const DirectDecodeAttnSramLayout& S,
                                                                       const DirectDecodeKernelBank& kb,
                                                                       const DirectDecodeMmeBank& mb,
                                                                       const DirectDecodeLayerWeights& lw,
                                                                       const DirectDecodeWorkspaceVas& ws,
                                                                       const DirectDecodeEp4PingPongBinding& pp,
                                                                       uint64_t comm_rx_va,
                                                                       uint64_t comm_tx_va,
                                                                       bool with_shared_expert,
                                                                       bool add_shared_in_epilogue,
                                                                       std::string* err = nullptr) {
    if (d.moe_tp_sharded || rows == 0u || rows > kEp4PingPongMaxRows ||
        d.hidden_size != kEp4PingPongHidden || d.rank_moe_inter() != kEp4PingPongInter ||
        d.rank_experts() != kEp4PingPongLocalExperts || d.topk != kEp4PingPongTopk ||
        !pp.valid(err)) {
        if (err != nullptr && err->empty()) {
            *err = "ep4_pingpong: geometry/mode gate rejected (requires EP4 I=2304, E_local=96, H=5120, R<=6)";
        }
        return {};
    }

    Ep4PingPongLayerWeights lw4d{};
    if (!Ep4PingPongLayerWeights::build_from_layer(lw, lw4d, err)) {
        return {};
    }

    const Ep4PingPongWorkspaceVas& pw   = pp.ws;
    const Ep4PingPongSramLayout&   sram = pp.sram;
    const Ep4PingPongQmanPlan&     plan = pp.plan;
    const Ep4PingPongKernels&      pk   = pp.kernels;

    const uint32_t H      = kEp4PingPongHidden;
    const uint32_t I      = kEp4PingPongInter;
    const uint32_t E      = kEp4PingPongLocalExperts;
    const uint32_t K      = plan.k_sram;
    const uint32_t n_w13  = plan.n_w13_stages;
    const uint32_t n_w2   = plan.n_w2_stages;
    const uint32_t wave_a = plan.swiglu_wave_a;
    const uint32_t wave_b = plan.swiglu_wave_b;
    const uint32_t M      = kEp4PingPongMCap;
    const uint32_t J      = kEp4PingPongTopk;

    const bool inline_hc = (direct_decode_uses_fast_ar(rows) ? cfg.inline_hc_small_b : cfg.inline_hc_large_b) &&
                           DirectDecodeMmeBank::tmpl_ready(mb.hc_proj_bf16) && lw.hc_ffn_fn_va != 0ULL &&
                           lw.hc_ffn_scale_va != 0ULL && lw.hc_ffn_base_va != 0ULL;
    const bool fold_stage = inline_hc && cfg.fused_tpc_ops && kb.hc_stage_q32.valid() &&
                            (d.hidden_size % 256u) == 0u &&
                            fp8_scale_planes_ok(ws.ffn_x_fp8_va, ws.ffn_x_scale_va, d.hidden_size, rows);
    const bool use_fused_router_pack = cfg.fused_router_pack && pk.router_pack_qman.valid() && K >= 3u;
    const bool use_fused_reduce_sink = cfg.fused_sinkhorn && pk.reduce_sinkhorn_f8.valid();

    FfnStageOptions fo{};
    fo.with_shared_expert = with_shared_expert;
    fo.defer_shared_tail  = with_shared_expert && cfg.late_shared && sram.disjoint_from_attn;
    fo.emit_route         = false;
    fo.emit_router        = !use_fused_router_pack;
    fo.emit_sinkhorn      = !use_fused_reduce_sink;
    fo.want_fp8_codes     = true; // Ranks 1..3 must emit ffn_x_fp8 + ffn_x_scale for pack_qman
    std::vector<::ge::ChainOpSpec> ops = build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, fo);
    ops.reserve(ops.size() + 2u * n_w13 + 2u * n_w2 + 8u);

    // 1. On-device [fused Router TopK +] EP4 filter + dedup + activation gather + HBM MME QMAN patch.
    {
        const bool     use_act  = (pw.tok_active_va != 0ULL);
        const uint32_t q_u32    = static_cast<uint32_t>(pw.qman_hbm_bytes / sizeof(uint32_t));
        const bool     fold_q32 = fold_stage ||
                                  (inline_hc && stage_norm_q32_foldable(cfg, kb, ws.ffn_x_fp8_va, ws.ffn_x_scale_va,
                                                                        d.hidden_size, rows));
        const uint32_t norm_sob = tpc_sob_bit(fold_q32 ? kFfnT0_Norm : kFfnT5_NormQ);
        if (use_fused_router_pack) {
            const uint64_t bias_vl_va = (lw.gate_bias_vl_va != 0ULL) ? lw.gate_bias_vl_va : lw.gate_bias_va;
            const uint64_t is_img_va  = (ws.is_image_va != 0ULL) ? ws.is_image_va : ws.rope_pos_va;
            const uint32_t use_vl     = (lw.gate_bias_vl_va != 0ULL && lw.gate_bias_vl_va != lw.gate_bias_va) ? 1u : 0u;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_2d(S.router_logits, ::ge::kTpcDtFp32, d.num_routed_experts, rows),
                dd_make_tpc_tensor_1d(lw.gate_bias_va, ::ge::kTpcDtFp32, d.num_routed_experts),
                dd_make_tpc_tensor_1d(bias_vl_va, ::ge::kTpcDtFp32, d.num_routed_experts),
                dd_make_tpc_tensor_1d(is_img_va, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(use_act ? pw.tok_active_va : ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_3d(pw.moe_x_exp_va, ::ge::kTpcDtFp8_143, H, M, K),
                dd_make_tpc_tensor_2d(pw.exp_cnt_va, ::ge::kTpcDtInt32, 64u, K),
                dd_make_tpc_tensor_2d(pw.exp_tw_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_2d(pw.exp_sx_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_3d(pw.tok_em_va, ::ge::kTpcDtInt32, 64u, J, rows),
                dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
                dd_make_tpc_tensor_1d(pw.qman_hbm_va, ::ge::kTpcDtInt32, q_u32),
                dd_make_tpc_tensor_1d(pw.cfg_u32_va, ::ge::kTpcDtInt32, kEp4PingPongCfgU32Count),
                dd_make_tpc_tensor_1d(pw.overflow_flag_va, ::ge::kTpcDtInt32, 64u),
            };
            std::vector<uint32_t> srfs = {
                0u /*l_off*/,
                use_act ? 1u : 0u,
                d.topk,
                dd_f32_bits(1.0f / d.gate_temp),
                dd_f32_bits(d.route_scale),
                use_vl,
                1u /*renorm*/,
            };
            const uint32_t wait_pack = mme_sob_bit(kFfnM0_Router) | norm_sob;
            ops.push_back(make_tpc_op(pk.router_pack_qman, std::move(t), std::move(srfs),
                                      kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                      wait_pack, kEp4PpT6_PackQman));
        } else {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, J, rows),
                dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, J, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(use_act ? pw.tok_active_va : ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_3d(pw.moe_x_exp_va, ::ge::kTpcDtFp8_143, H, M, K),
                dd_make_tpc_tensor_2d(pw.exp_cnt_va, ::ge::kTpcDtInt32, 64u, K),
                dd_make_tpc_tensor_2d(pw.exp_tw_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_2d(pw.exp_sx_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_3d(pw.tok_em_va, ::ge::kTpcDtInt32, 64u, J, rows),
                dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
                dd_make_tpc_tensor_1d(pw.qman_hbm_va, ::ge::kTpcDtInt32, q_u32),
                dd_make_tpc_tensor_1d(pw.cfg_u32_va, ::ge::kTpcDtInt32, kEp4PingPongCfgU32Count),
                dd_make_tpc_tensor_1d(pw.overflow_flag_va, ::ge::kTpcDtInt32, 64u),
            };
            const uint32_t wait_pack = tpc_sob_bit(kFfnT2_Topk) | norm_sob;
            ops.push_back(make_tpc_op(pk.pack_qman, std::move(t), {0u /*l_off*/, use_act ? 1u : 0u},
                                      kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                      wait_pack, kEp4PpT6_PackQman));
        }
    }

    auto push_deq_w13 = [&](uint32_t stage, uint32_t wait_mask, int32_t sig_slot) {
        std::vector<::ge::BlockTpcTensor> t = {
            lw4d.w13_pk,
            lw4d.w13_st,
            dd_make_tpc_tensor_2d(lw.fp4_cc13_va, ::ge::kTpcDtUint8, 2u * I, E),
            dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
            dd_make_tpc_tensor_3d(sram.bank[stage & 1u], ::ge::kTpcDtFp8_143, H, 2u * I, kEp4PingPongW13Batch),
        };
        // Stage 0 flushes D/L/T after pack_qman wrote exp_meta; follow-on stages read only immutable weights + exp_meta.
        const uint8_t inv_flag = (stage > 0u)
                                     ? dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDltCacheInv)
                                     : 0u;
        ::ge::ChainOpSpec op = make_tpc_op(pk.deq_batched_f8, std::move(t),
                                           {stage * kEp4PingPongW13Batch, kEp4PingPongW13Batch},
                                           kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                           wait_mask, sig_slot, /*pin_tpc0=*/false, -1, inv_flag);
        if (plan.dynamic_skip) {
            op.flags            |= ::ge::kChainOpDynHbmTpcTrigger;
            op.dyn_tpc_qman_off  = plan.w13_tpc_off[stage];
            op.dyn_tpc_qman_size = plan.tpc_trig_size;
        }
        ops.push_back(std::move(op));
    };

    auto push_deq_w2 = [&](uint32_t stage, uint32_t wait_mask, int32_t sig_slot) {
        std::vector<::ge::BlockTpcTensor> t = {
            lw4d.w2_pk,
            lw4d.w2_st,
            dd_make_tpc_tensor_2d(lw.fp4_cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
            dd_make_tpc_tensor_3d(sram.bank[stage & 1u], ::ge::kTpcDtFp8_143, I, H, kEp4PingPongW2Batch),
        };
        const uint8_t inv_flag = dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDltCacheInv);
        ::ge::ChainOpSpec op = make_tpc_op(pk.deq_batched_f8, std::move(t),
                                           {stage * kEp4PingPongW2Batch, kEp4PingPongW2Batch},
                                           kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                           wait_mask, sig_slot, /*pin_tpc0=*/false, -1, inv_flag);
        if (plan.dynamic_skip) {
            op.flags            |= ::ge::kChainOpDynHbmTpcTrigger;
            op.dyn_tpc_qman_off  = plan.w2_tpc_off[stage];
            op.dyn_tpc_qman_size = plan.tpc_trig_size;
        }
        ops.push_back(std::move(op));
    };

    auto push_swiglu = [&](uint32_t k_off, uint32_t k_chunk, uint32_t wait_mask, int32_t sig_slot,
                           int32_t explicit_start_tpc, uint32_t dyn_trig_off) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(pw.moe_y_w13_va, ::ge::kTpcDtBf16, 2u * I, M, K),
            dd_make_tpc_tensor_2d(lw.fp4_cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
            dd_make_tpc_tensor_2d(pw.exp_cnt_va, ::ge::kTpcDtInt32, 64u, K),
            dd_make_tpc_tensor_2d(pw.exp_tw_va, ::ge::kTpcDtFp32, 64u, K),
            dd_make_tpc_tensor_2d(pw.exp_sx_va, ::ge::kTpcDtFp32, 64u, K),
            dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
            dd_make_tpc_tensor_3d(pw.moe_act_exp_va, ::ge::kTpcDtFp8_143, I, M, K),
            dd_make_tpc_tensor_2d(pw.exp_as_va, ::ge::kTpcDtFp32, 64u, K),
        };
        ::ge::ChainOpSpec op = make_tpc_op_3d(pk.sram_swiglu_f8, std::move(t),
                                              {dd_f32_bits(d.swiglu_limit), k_off, k_chunk, 1u /*apply_q32*/},
                                              k_chunk, 1u, 1u, 1u, 1u, 1u, wait_mask, sig_slot,
                                              /*pin_tpc0=*/false, explicit_start_tpc);
        if (plan.dynamic_skip) {
            op.flags            |= ::ge::kChainOpDynHbmTpcTrigger;
            op.dyn_tpc_qman_off  = dyn_trig_off;
            op.dyn_tpc_qman_size = plan.tpc_trig_size;
        }
        ops.push_back(std::move(op));
    };

    // 2. W13 Dual-Bank Ping-Pong Loop (`n_w13 = k_sram` even stages x 1 expert).
    //    Stage `wave_a - 1` (odd, Bank 1) signals `kEp4PpM6_W13WaveA` to release SwiGLU Wave A
    //    (slots `0..wave_a-1`) overlapped behind `mme_w13[wave_a..n_w13-1]`.
    //    Stage `n_w13 - 2` (even, Bank 0) signals `kEp4PpM4_Bank0` (releases `deq_w2[0]`).
    //    Stage `n_w13 - 1` (odd, Bank 1) signals `kEp4PpM7_Done`  (releases `deq_w2[1]` and SwiGLU Wave B).
    auto w13_mme_sob = [wave_a, n_w13](uint32_t s) noexcept -> int32_t {
        if (s == wave_a - 1u) return kEp4PpM6_W13WaveA; // odd, Bank 1
        if (s == n_w13 - 1u)  return kEp4PpM7_Done;     // odd, Bank 1
        return ((s & 1u) == 0u) ? kEp4PpM4_Bank0 : kEp4PpM5_Bank1;
    };

    for (uint32_t s = 0u; s < n_w13; ++s) {
        const int32_t deq_sob  = ((s & 1u) == 0u) ? kEp4PpT7_DeqBank0 : kEp4PpT8_DeqBank1;
        // Dependency-only wait: only stages 0 and 1 wait directly on `kEp4PpT6_PackQman`.
        // Stages s >= 2 wait on `mme_w13[s - 2]`, which already transitively waits on `pack_qman`
        // (eliminates (n_w13 - 2) redundant SOB monitor-waits per layer).
        uint32_t deq_wait = (s < 2u) ? tpc_sob_bit(kEp4PpT6_PackQman) : 0u;
        if (s < 2u && !sram.disjoint_from_attn && with_shared_expert) {
            deq_wait |= mme_sob_bit(kFfnM3_SharedDn);
        }
        if (s >= 2u) {
            deq_wait |= mme_sob_bit(static_cast<uint32_t>(w13_mme_sob(s - 2u)));
        }
        push_deq_w13(s, deq_wait, deq_sob);
        ops.push_back(make_ep4_dyn_hbm_qman_mme_op(plan.w13_off[s], plan.w13_size[s],
                                                   tpc_sob_bit(static_cast<uint32_t>(deq_sob)),
                                                   w13_mme_sob(s)));

        // Emit SwiGLU Wave A (slots `0..wave_a-1`) right after `mme_w13[wave_a + 1]`.
        if (s == wave_a + 1u) {
            const int32_t swa_start = dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && wave_a <= 12u, 12u);
            push_swiglu(0u, wave_a, mme_sob_bit(kEp4PpM6_W13WaveA), kEp4PpT9_SwigluA,
                        swa_start, plan.swiglu_a_tpc_off);
        }
    }

    // Rank-0 late shared tail: `shared_up` already completed under W13, so `shared_mid` never fences
    // `router`/`pack_qman`, and `shared_down` runs in the in-order MME queue before the last W2 stage.
    if (fo.defer_shared_tail) {
        append_shared_tail_ops(ops, rows, d, S, kb, mb, lw, ws, kFfnM1_SharedUp, kFfnT1_Swiglu, kFfnM3_SharedDn);
    }

    // 3. W2 Dual-Bank Ping-Pong Loop (`n_w2 = k_sram / 2` stages x 2 experts) + SwiGLU Wave B.
    //    Stage 0 (Bank 0, slots 0..1) waits on `mme_w13[n_w13 - 2]` (`M4_Bank0`);
    //    Stage 1 (Bank 1, slots 2..3) waits on `mme_w13[n_w13 - 1]` (`M7_Done`).
    for (uint32_t p = 0u; p < n_w2; ++p) {
        const bool    even     = ((p & 1u) == 0u);
        const int32_t deq_sob  = even ? kEp4PpT7_DeqBank0 : kEp4PpT8_DeqBank1;
        uint32_t      deq_wait = 0u;
        if (p == 0u) {
            deq_wait = mme_sob_bit(kEp4PpM4_Bank0); // mme_w13[n_w13 - 2] freed Bank 0
        } else if (p == 1u) {
            deq_wait = mme_sob_bit(kEp4PpM7_Done);  // mme_w13[n_w13 - 1] freed Bank 1
        } else {
            deq_wait = mme_sob_bit(static_cast<uint32_t>(even ? kEp4PpM4_Bank0 : kEp4PpM5_Bank1));
        }
        push_deq_w2(p, deq_wait, deq_sob);

        const uint32_t slot_beg = p * kEp4PingPongW2Batch;
        const uint32_t sw_wait  = (slot_beg < wave_a)
                                      ? tpc_sob_bit(kEp4PpT9_SwigluA)
                                      : tpc_sob_bit(kEp4PpT10_SwigluB);
        const int32_t  mme_sig  = (p == n_w2 - 1u)
                                      ? kEp4PpM7_Done
                                      : (even ? kEp4PpM4_Bank0 : kEp4PpM5_Bank1);
        ops.push_back(make_ep4_dyn_hbm_qman_mme_op(plan.w2_off[p], plan.w2_size[p],
                                                   tpc_sob_bit(static_cast<uint32_t>(deq_sob)) | sw_wait,
                                                   mme_sig));

        // Emit SwiGLU Wave B (slots `wave_a..k_sram-1`) right after `mme_w2[1]` (overlapped with `mme_w2[0..1]`).
        if (p == 1u) {
            const int32_t swb_start = dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && wave_b <= 6u, 18u);
            push_swiglu(wave_a, wave_b, mme_sob_bit(kEp4PpM7_Done), kEp4PpT10_SwigluB,
                        swb_start, plan.swiglu_b_tpc_off);
        }
    }

    // 4. Final Rescaled EP4 MoE Reduce + Shared Expert Epilogue (`banz_dsv4_ep4_mxfp4_mme_reduce_f8`).
    //    Writes BF16 directly to `comm_tx_va`. Handles `n_act == 0` cleanly (preserves shared expert on
    //    Rank 0 and writes exact BF16 0.0f on Ranks 1..3).
    {
        const uint32_t g_shift    = 2u; // 4 slices/token -> 24 TPCs at R=6
        const uint32_t grid0      = rows << g_shift;
        const uint32_t red_flags  = (add_shared_in_epilogue ? (1u /*add_shared*/ | 2u /*sh_rescale*/) : 0u) |
                                    4u /*bf16_round_each*/;
        // Strictly dependency-only final wait: `kEp4PpM7_Done` is signaled by `mme_w2[n_w2 - 1]`
        // after `finish_eng_barrier=true`, strictly behind every earlier W2 stage and `shared_down`
        // in the single force-ordered MME LowerQM stream (saves 2 redundant SOB waits/layer).
        if (use_fused_reduce_sink) {
            const uint32_t wait_final = mme_sob_bit(kEp4PpM7_Done) |
                                        (inline_hc ? mme_sob_bit(kFfnM2_HcProj) : 0u);
            const uint64_t sc_va = inline_hc ? lw.hc_ffn_scale_va : ws.hc_ms_va;
            const uint64_t bs_va = inline_hc ? lw.hc_ffn_base_va  : ws.hc_ms_va;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(pw.moe_y_w2_va, ::ge::kTpcDtBf16, H, M, K),
                dd_make_tpc_tensor_2d(lw.fp4_cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(pw.exp_as_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_3d(pw.tok_em_va, ::ge::kTpcDtInt32, 64u, J, rows),
                dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
                dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, H, rows),
                dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
                dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.shared_down_s_va, ::ge::kTpcDtFp32, H),
                dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(sc_va, ::ge::kTpcDtFp32, 3u),
                dd_make_tpc_tensor_1d(bs_va, ::ge::kTpcDtFp32, 24u),
                dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            };
            std::vector<uint32_t> srfs = {
                g_shift,
                red_flags | (inline_hc ? 16u : 0u),
                dd_f32_bits(d.hc_rms_eps),
                dd_f32_bits(d.hc_pre_eps),
                dd_f32_bits(d.hc_sinkhorn_eps),
                dd_f32_bits(d.hc_post_mult),
                d.hc_sinkhorn_iters,
            };
            ops.push_back(make_tpc_op(pk.reduce_sinkhorn_f8, std::move(t), std::move(srfs),
                                      grid0, dd_active_tpcs(grid0), wait_final, -1));
        } else {
            const uint32_t wait_final = mme_sob_bit(kEp4PpM7_Done);
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(pw.moe_y_w2_va, ::ge::kTpcDtBf16, H, M, K),
                dd_make_tpc_tensor_2d(lw.fp4_cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(pw.exp_as_va, ::ge::kTpcDtFp32, 64u, K),
                dd_make_tpc_tensor_3d(pw.tok_em_va, ::ge::kTpcDtInt32, 64u, J, rows),
                dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
                dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, H, rows),
                dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
                dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.shared_down_s_va, ::ge::kTpcDtFp32, H),
            };
            ops.push_back(make_tpc_op(pk.mme_reduce_f8, std::move(t), {g_shift, red_flags},
                                      grid0, dd_active_tpcs(grid0), wait_final, -1));
        }
    }

    return ops;
}

} // namespace detail_dag

} // namespace banz::dsv41
