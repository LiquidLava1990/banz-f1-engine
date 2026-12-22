// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 TP4 SRAM Ping-Pong MoE + Device-Generated HBM MME QMAN Chain Builder
// (`tools/banz_dsv41_tp4_pingpong.hpp`).
//
// Included by `tools/banz_dsv41_direct_decode.hpp` right after `detail_dag`.
// Activates ONLY when `BANZ_DSV41_DD_TP4_PINGPONG=1`, `dims.moe_tp_sharded == true`
// (`I_rank == 576`, `E == 384`, `H == 5120`), and `rows <= 6`:
//   - Zero host drains and zero `read_route_meta_fn` inside the FFN block (1 unbroken `PreparedChain`
//     per layer covering FFN-prep, shared expert, on-device QMAN generation, dual-bank 45 MiB SRAM
//     MXFP4 dequant + MME W13/W2 ping-pong, 2-wave SwiGLU, and rescaled BF16 reduce directly to
//     `comm_tx_va`).
//   - All dynamic MME QMAN writes stay strictly in device HBM (`recipe_base[1]`, `addr_index=1`),
//     sharing exact hi32 with `mme_exec_dev_va` (`hbm_shared`) and validated via
//     `ge::validate_dyn_hbm_qman_pair` (zero PCIe/Host-ECB TPC writes -> DMAR-safe by construction).

#include "banz/dyn_hbm_qman.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41 {

// ============================================================================
// Constants & Geometry (TP4-sharded DSv4.1: H=5120, I_rank=576, E=384, R<=6)
// ============================================================================

inline constexpr uint32_t kTp4PingPongMaxRows      = 6u;
inline constexpr uint32_t kTp4PingPongHidden       = 5120u;
inline constexpr uint32_t kTp4PingPongInter        = 576u;
inline constexpr uint32_t kTp4PingPongExperts      = 384u;
inline constexpr uint32_t kTp4PingPongTopk         = 6u;
inline constexpr uint32_t kTp4PingPongKSram        = 36u;
inline constexpr uint32_t kTp4PingPongMCap         = 8u;
inline constexpr uint32_t kTp4PingPongW13Batch     = 4u;
inline constexpr uint32_t kTp4PingPongW13Stages    = 9u;  // 9 x 4 = 36 slots
inline constexpr uint32_t kTp4PingPongW2Batch      = 8u;
inline constexpr uint32_t kTp4PingPongW2Stages     = 5u;  // 5 x 8 = 40 >= 36 slots
inline constexpr uint32_t kTp4PingPongSwigluWaveA  = 28u; // Slots 0..27 (ready after mme_w13[6])
inline constexpr uint32_t kTp4PingPongSwigluWaveB  = 8u;  // Slots 28..35 (ready after mme_w13[8])
inline constexpr uint32_t kTp4PingPongCfgU32Count  = 64u;
inline constexpr uint64_t kTp4PingPongW13ExpBytes  = uint64_t(kTp4PingPongHidden) * (2ULL * kTp4PingPongInter); // 5,898,240 B
inline constexpr uint64_t kTp4PingPongW2ExpBytes   = uint64_t(kTp4PingPongInter) * kTp4PingPongHidden;          // 2,949,120 B
inline constexpr uint64_t kTp4PingPongBankBytes    = kTp4PingPongW13Batch * kTp4PingPongW13ExpBytes;           // 22.50 MiB
inline constexpr uint64_t kTp4PingPongQmanCapBytes = 65536ULL; // 64 KiB (>= 45,568 B needed for 9x2 W13 + 5x2 W2)

static_assert(kTp4PingPongW13Batch * kTp4PingPongW13ExpBytes == kTp4PingPongW2Batch * kTp4PingPongW2ExpBytes,
              "W13 4-expert bank and W2 8-expert bank must both equal 22.50 MiB");
static_assert(kTp4PingPongW13Stages * kTp4PingPongW13Batch == kTp4PingPongKSram,
              "W13 stages must tile k_sram exactly");
static_assert(kTp4PingPongSwigluWaveA + kTp4PingPongSwigluWaveB == kTp4PingPongKSram,
              "SwiGLU Wave A + Wave B must cover k_sram exactly");

// ============================================================================
// Dual-Bank 45.00 MiB SRAM Layout (Prefers Disjoint Placement Behind Attn SRAM)
// ============================================================================

struct Tp4PingPongSramLayout {
    uint64_t bank[2]            = {0ULL, 0ULL}; // Two 22.50 MiB linear FP8_143 ping-pong banks
    uint64_t total_bytes        = 0ULL;
    bool     disjoint_from_attn = false;        // True => banks sit after attn_sram (zero shared_down overlap)

    bool valid() const noexcept {
        return bank[0] != 0ULL && bank[1] == bank[0] + kTp4PingPongBankBytes &&
               total_bytes == 2ULL * kTp4PingPongBankBytes;
    }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      const DirectDecodeAttnSramLayout& attn_sram,
                      Tp4PingPongSramLayout& out,
                      std::string* err = nullptr) {
        out = Tp4PingPongSramLayout{};
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "tp4_pingpong: SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t usable_base = dd_align_up(sram_base + kDirectDecodeSramReservedBottom,
                                                 kDirectDecodeSramAlignBytes);
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        const uint64_t limit       = usable_base + budget;
        const uint64_t two_banks   = 2ULL * kTp4PingPongBankBytes;
        if (usable_base + two_banks > limit) {
            if (err != nullptr) *err = "tp4_pingpong: 45 MiB dual-bank SRAM exceeds budget";
            return false;
        }
        const uint64_t after_attn = dd_align_up(attn_sram.base + attn_sram.total_bytes,
                                                kDirectDecodeSramAlignBytes);
        if (attn_sram.base >= usable_base && after_attn >= attn_sram.base && after_attn + two_banks <= limit) {
            out.bank[0]            = after_attn;
            out.bank[1]            = after_attn + kTp4PingPongBankBytes;
            out.disjoint_from_attn = true;
        } else {
            out.bank[0]            = usable_base;
            out.bank[1]            = usable_base + kTp4PingPongBankBytes;
            out.disjoint_from_attn = false;
        }
        out.total_bytes = two_banks;
        return true;
    }
};

// ============================================================================
// Device-HBM Workspace Layout (~5.15 MiB total, strictly 256B-aligned HBM only)
// ============================================================================

struct Tp4PingPongWorkspaceVas {
    uint64_t slab_base_va   = 0ULL;
    uint64_t slab_bytes     = 0ULL;
    uint64_t moe_x_exp_va   = 0ULL; // FP8_143 [5120, 8, 36]  (1,474,560 B)
    uint64_t moe_y_w13_va   = 0ULL; // BF16    [1152, 8, 36]  (  663,552 B)
    uint64_t moe_act_exp_va = 0ULL; // FP8_143 [576,  8, 36]  (  165,888 B)
    uint64_t moe_y_w2_va    = 0ULL; // BF16    [5120, 8, 36]  (2,949,120 B)
    uint64_t exp_cnt_va     = 0ULL; // I32     [64, 36]       (    9,216 B)
    uint64_t exp_tw_va      = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t exp_sx_va      = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t exp_as_va      = 0ULL; // F32     [64, 36]       (    9,216 B)
    uint64_t tok_em_va      = 0ULL; // I32     [64, 6, R]     (    9,216 B)
    uint64_t exp_meta_va    = 0ULL; // I32     [64, 2]        (      512 B)
    uint64_t tok_active_va  = 0ULL; // I32     [R]            (      256 B; optional: 0 => all rows active)
    uint64_t cfg_u32_va     = 0ULL; // I32     [64]           (      256 B)
    uint64_t qman_hbm_va    = 0ULL; // I32     [qman_bytes/4] (   65,536 B; hbm_shared recipe_base[1])
    uint64_t qman_hbm_bytes = 0ULL;

    bool valid_hbm_only(std::string* err = nullptr) const {
        if (!::ge::validate_dyn_hbm_qman_va(qman_hbm_va, err)) return false;
        if (qman_hbm_bytes < 4096ULL || (qman_hbm_bytes & 255ULL) != 0ULL) {
            if (err != nullptr) *err = "tp4_pingpong: qman_hbm_bytes must be >= 4096 and 256B-aligned";
            return false;
        }
        const std::array<uint64_t, 12> req_vas = {
            moe_x_exp_va, moe_y_w13_va, moe_act_exp_va, moe_y_w2_va,
            exp_cnt_va,   exp_tw_va,    exp_sx_va,      exp_as_va,
            tok_em_va,    exp_meta_va,  cfg_u32_va,     qman_hbm_va,
        };
        for (uint64_t va : req_vas) {
            if (!::ge::is_valid_g2_hbm_qman_va(va)) {
                if (err != nullptr) *err = "tp4_pingpong: workspace VA is not a 256B-aligned Gaudi 2 HBM address";
                return false;
            }
        }
        if (tok_active_va != 0ULL && !::ge::is_valid_g2_hbm_qman_va(tok_active_va)) {
            if (err != nullptr) *err = "tp4_pingpong: tok_active_va is not a 256B-aligned Gaudi 2 HBM address";
            return false;
        }
        return true;
    }
};

struct Tp4PingPongWorkspaceLayout {
    uint64_t off_moe_x_exp   = 0ULL;
    uint64_t off_moe_y_w13   = 0ULL;
    uint64_t off_moe_act_exp = 0ULL;
    uint64_t off_moe_y_w2    = 0ULL;
    uint64_t off_exp_cnt     = 0ULL;
    uint64_t off_exp_tw      = 0ULL;
    uint64_t off_exp_sx      = 0ULL;
    uint64_t off_exp_as      = 0ULL;
    uint64_t off_tok_em      = 0ULL;
    uint64_t off_exp_meta    = 0ULL;
    uint64_t off_tok_active  = 0ULL;
    uint64_t off_cfg_u32     = 0ULL;
    uint64_t off_qman_hbm    = 0ULL;
    uint64_t qman_hbm_bytes  = kTp4PingPongQmanCapBytes;
    uint64_t total_bytes     = 0ULL;

    static Tp4PingPongWorkspaceLayout compute(uint32_t max_rows = kTp4PingPongMaxRows,
                                              bool include_qman_in_slab = true) noexcept {
        const uint64_t R    = std::max<uint64_t>(1ULL, std::min<uint64_t>(max_rows, kTp4PingPongMaxRows));
        const uint64_t K    = kTp4PingPongKSram;
        const uint64_t M    = kTp4PingPongMCap;
        const uint64_t H    = kTp4PingPongHidden;
        const uint64_t I    = kTp4PingPongInter;
        const uint64_t J    = kTp4PingPongTopk;
        auto bump = [](uint64_t& cur, uint64_t bytes) noexcept -> uint64_t {
            const uint64_t off = dd_align_up(cur, 256ULL);
            cur = dd_align_up(off + std::max<uint64_t>(256ULL, bytes), 256ULL);
            return off;
        };
        Tp4PingPongWorkspaceLayout l{};
        uint64_t cur       = 0ULL;
        l.off_moe_x_exp    = bump(cur, H * M * K * 1ULL);
        l.off_moe_y_w13    = bump(cur, (2ULL * I) * M * K * 2ULL);
        l.off_moe_act_exp  = bump(cur, I * M * K * 1ULL);
        l.off_moe_y_w2     = bump(cur, H * M * K * 2ULL);
        l.off_exp_cnt      = bump(cur, 64ULL * K * sizeof(int32_t));
        l.off_exp_tw       = bump(cur, 64ULL * K * sizeof(float));
        l.off_exp_sx       = bump(cur, 64ULL * K * sizeof(float));
        l.off_exp_as       = bump(cur, 64ULL * K * sizeof(float));
        l.off_tok_em       = bump(cur, 64ULL * J * R * sizeof(int32_t));
        l.off_exp_meta     = bump(cur, 64ULL * 2ULL * sizeof(int32_t));
        l.off_tok_active   = bump(cur, R * sizeof(int32_t));
        l.off_cfg_u32      = bump(cur, uint64_t(kTp4PingPongCfgU32Count) * sizeof(uint32_t));
        l.off_qman_hbm     = include_qman_in_slab ? bump(cur, kTp4PingPongQmanCapBytes) : 0ULL;
        l.qman_hbm_bytes   = kTp4PingPongQmanCapBytes;
        l.total_bytes      = cur;
        return l;
    }

    Tp4PingPongWorkspaceVas bind(uint64_t hbm_base_va,
                                 bool with_tok_active = true,
                                 uint64_t qman_hbm_va_override = 0ULL) const noexcept {
        Tp4PingPongWorkspaceVas v{};
        v.slab_base_va   = hbm_base_va;
        v.slab_bytes     = total_bytes;
        v.moe_x_exp_va   = hbm_base_va + off_moe_x_exp;
        v.moe_y_w13_va   = hbm_base_va + off_moe_y_w13;
        v.moe_act_exp_va = hbm_base_va + off_moe_act_exp;
        v.moe_y_w2_va    = hbm_base_va + off_moe_y_w2;
        v.exp_cnt_va     = hbm_base_va + off_exp_cnt;
        v.exp_tw_va      = hbm_base_va + off_exp_tw;
        v.exp_sx_va      = hbm_base_va + off_exp_sx;
        v.exp_as_va      = hbm_base_va + off_exp_as;
        v.tok_em_va      = hbm_base_va + off_tok_em;
        v.exp_meta_va    = hbm_base_va + off_exp_meta;
        v.tok_active_va  = with_tok_active ? (hbm_base_va + off_tok_active) : 0ULL;
        v.cfg_u32_va     = hbm_base_va + off_cfg_u32;
        v.qman_hbm_va    = (qman_hbm_va_override != 0ULL) ? qman_hbm_va_override : (hbm_base_va + off_qman_hbm);
        v.qman_hbm_bytes = qman_hbm_bytes;
        return v;
    }
};

// ============================================================================
// Phase 2 Compiled Kernel Entries & HBM QMAN Stage Plan
// ============================================================================

struct Tp4PingPongKernels {
    DirectDecodeKernelEntry pack_qman;      // banz_dsv4_tp4_sram_pack_qman (13T, 2 SRF)
    DirectDecodeKernelEntry deq_batched_f8; // banz_dsv4_mxfp4_deq_tp4_batched_f8 (5T, 2 SRF)
    DirectDecodeKernelEntry sram_swiglu_f8; // banz_dsv4_sram_swiglu_f8 (8T, 4 SRF)
    DirectDecodeKernelEntry mme_reduce_f8;  // banz_dsv4_mxfp4_mme_reduce_f8 (9T, 2 SRF)

    bool complete() const noexcept {
        return pack_qman.valid() && deq_batched_f8.valid() &&
               sram_swiglu_f8.valid() && mme_reduce_f8.valid();
    }
};

struct Tp4PingPongQmanPlan {
    std::array<std::array<uint32_t, 2>, kTp4PingPongW13Stages> w13_off{};
    std::array<std::array<uint32_t, 2>, kTp4PingPongW13Stages> w13_size{};
    std::array<std::array<uint32_t, 2>, kTp4PingPongW2Stages>  w2_off{};
    std::array<std::array<uint32_t, 2>, kTp4PingPongW2Stages>  w2_size{};
    std::vector<uint8_t>                                       qman_init_bytes;
    std::array<uint32_t, kTp4PingPongCfgU32Count>              cfg_u32{};
    bool                                                       valid = false;

    static bool build(const ::ge::MmeDescriptorTemplate& w13_tmpl,
                      const ::ge::MmeDescriptorTemplate& w2_tmpl,
                      const Tp4PingPongWorkspaceVas& ws,
                      const Tp4PingPongSramLayout& sram,
                      Tp4PingPongQmanPlan& out,
                      std::string* err = nullptr) {
        out = Tp4PingPongQmanPlan{};
        auto fail = [err](std::string msg) {
            if (err != nullptr) *err = std::move(msg);
            return false;
        };
        if (!ws.valid_hbm_only(err)) return false;
        if (!sram.valid()) return fail("tp4_pingpong: invalid dual-bank SRAM layout");

        auto check_key = [&](const ::ge::MmeDescriptorTemplate& t, uint32_t k, uint32_t n, const char* tag) {
            if (t.key.m != kTp4PingPongMCap || t.key.k != k || t.key.n != n ||
                t.key.dtype != ::ge::MmeDType::FP8_143 || t.key.out_dtype != ::ge::MmeDType::BF16 ||
                t.key.trans_a != 0u || t.key.trans_b != 1u) {
                return fail(std::string("tp4_pingpong: unexpected ") + tag + " MME shape/dtype");
            }
            return true;
        };
        if (!check_key(w13_tmpl, kTp4PingPongHidden, 2u * kTp4PingPongInter, "w13_cap8") ||
            !check_key(w2_tmpl, kTp4PingPongInter, kTp4PingPongHidden, "w2_cap8")) {
            return false;
        }

        // Build per-engine HBM QMAN stage templates (`include_entry_fence = false` because
        // `compile_chain_images` emits MON_ARM + FENCE3 in the pre-segment and SOB signal in post-segment).
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w13{};
        std::array<::ge::DynHbmQmanStageTemplate, 2> st_w2{};
        for (uint32_t e = 0u; e < 2u; ++e) {
            ::ge::DynHbmQmanStageConfig c13{};
            c13.mme_tmpl            = &w13_tmpl;
            c13.engine_id           = e;
            c13.num_patch_slots     = kTp4PingPongW13Batch;
            c13.default_addr_a      = ws.moe_x_exp_va;
            c13.default_addr_b      = sram.bank[0];
            c13.default_addr_c      = ws.moe_y_w13_va;
            c13.include_entry_fence = false;
            c13.msg_long_addr       = 0ULL;
            c13.finish_eng_barrier  = true;
            c13.finish_swtc         = false;
            if (!::ge::build_dyn_hbm_qman_stage_template(c13, st_w13[e], err)) return false;

            ::ge::DynHbmQmanStageConfig c2{};
            c2.mme_tmpl            = &w2_tmpl;
            c2.engine_id           = e;
            c2.num_patch_slots     = kTp4PingPongW2Batch;
            c2.default_addr_a      = ws.moe_act_exp_va;
            c2.default_addr_b      = sram.bank[0];
            c2.default_addr_c      = ws.moe_y_w2_va;
            c2.include_entry_fence = false;
            c2.msg_long_addr       = 0ULL;
            c2.finish_eng_barrier  = true;
            c2.finish_swtc         = false;
            if (!::ge::build_dyn_hbm_qman_stage_template(c2, st_w2[e], err)) return false;
        }

        // `banz_dsv4_tp4_sram_pack_qman` broadcasts identical 64B slot packets to MME0 and MME1, so
        // both engines must agree on base address deltas (all zero for native Gaudi 2 descriptors).
        auto check_deltas = [&](const std::array<::ge::DynHbmQmanStageTemplate, 2>& st, const char* tag) {
            if (st[0].eff_delta_a != st[1].eff_delta_a ||
                st[0].eff_delta_b != st[1].eff_delta_b ||
                st[0].eff_delta_c != st[1].eff_delta_c ||
                st[0].eff_delta_cout1 != 0 || st[1].eff_delta_cout1 != 0) {
                return fail(std::string("tp4_pingpong: MME0/MME1 base delta mismatch on ") + tag);
            }
            if ((st[0].slots_base_offset & 255u) != 0u || (st[1].slots_base_offset & 255u) != 0u) {
                return fail(std::string("tp4_pingpong: patch slots must be 256B-aligned on ") + tag);
            }
            return true;
        };
        if (!check_deltas(st_w13, "w13_cap8") || !check_deltas(st_w2, "w2_cap8")) return false;

        // Default all stage offset entries in `cfg_u32[0..35]` to -1 (inactive).
        out.cfg_u32.fill(0u);
        for (uint32_t i = 0u; i < 36u; ++i) {
            out.cfg_u32[i] = static_cast<uint32_t>(-1);
        }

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

        for (uint32_t s = 0u; s < kTp4PingPongW13Stages; ++s) {
            for (uint32_t e = 0u; e < 2u; ++e) {
                uint32_t slots_u32 = 0u;
                append_stage(st_w13[e], out.w13_off[s][e], out.w13_size[s][e], slots_u32);
                out.cfg_u32[(e == 0u ? 0u : 12u) + s] = slots_u32;
            }
        }
        for (uint32_t p = 0u; p < kTp4PingPongW2Stages; ++p) {
            for (uint32_t e = 0u; e < 2u; ++e) {
                uint32_t slots_u32 = 0u;
                append_stage(st_w2[e], out.w2_off[p][e], out.w2_size[p][e], slots_u32);
                out.cfg_u32[(e == 0u ? 24u : 30u) + p] = slots_u32;
            }
        }
        const size_t padded_total = static_cast<size_t>(dd_align_up(buf.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
        buf.resize(padded_total, 0u);
        if (buf.size() > ws.qman_hbm_bytes) {
            return fail("tp4_pingpong: packed HBM QMAN buffer (" + std::to_string(buf.size()) +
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

        set_va64(36u, x_va);
        out.cfg_u32[38u] = kTp4PingPongHidden * kTp4PingPongMCap;                 // 40,960 B
        set_va64(39u, y13_va);
        out.cfg_u32[41u] = (2u * kTp4PingPongInter) * kTp4PingPongMCap * 2u;      // 18,432 B
        set_va64(42u, a_va);
        out.cfg_u32[44u] = kTp4PingPongInter * kTp4PingPongMCap;                  //  4,608 B
        set_va64(45u, y2_va);
        out.cfg_u32[47u] = kTp4PingPongHidden * kTp4PingPongMCap * 2u;            // 81,920 B

        set_va64(48u, s13_b0);
        out.cfg_u32[50u] = static_cast<uint32_t>(kTp4PingPongW13ExpBytes);        // 5,898,240 B
        set_va64(51u, s13_b1);
        out.cfg_u32[53u] = kTp4PingPongW13Stages;                                 // 9

        set_va64(54u, s2_b0);
        out.cfg_u32[56u] = static_cast<uint32_t>(kTp4PingPongW2ExpBytes);         // 2,949,120 B
        set_va64(57u, s2_b1);
        out.cfg_u32[59u] = kTp4PingPongW2Stages;                                  // 5
        out.cfg_u32[60u] = kTp4PingPongKSram;                                     // 36

        out.qman_init_bytes = std::move(buf);
        out.valid           = true;
        return true;
    }
};

struct DirectDecodeTp4PingPongBinding {
    Tp4PingPongKernels      kernels{};
    Tp4PingPongWorkspaceVas ws{};
    Tp4PingPongSramLayout   sram{};
    Tp4PingPongQmanPlan     plan{};

    bool valid(std::string* err = nullptr) const {
        if (!kernels.complete()) {
            if (err != nullptr) *err = "tp4_pingpong: missing one or more compiled Phase 2 TPC ELFs";
            return false;
        }
        if (!ws.valid_hbm_only(err)) return false;
        if (!sram.valid()) {
            if (err != nullptr) *err = "tp4_pingpong: invalid dual-bank SRAM layout";
            return false;
        }
        if (!plan.valid) {
            if (err != nullptr) *err = "tp4_pingpong: QMAN stage plan not built";
            return false;
        }
        return true;
    }
};

// ============================================================================
// Unbroken Per-Layer FFN + TP4 SRAM Ping-Pong MoE Chain Builder
// ============================================================================

namespace detail_dag {

// Dedicated SOB slots behind `build_ffn_stage_ops` (which uses TPC 0..5, MME 0..3):
inline constexpr int32_t kTp4PpT6_PackQman = 6;
inline constexpr int32_t kTp4PpT7_DeqBank0 = 7;
inline constexpr int32_t kTp4PpT8_DeqBank1 = 8;
inline constexpr int32_t kTp4PpT9_SwigluA  = 9;
inline constexpr int32_t kTp4PpT10_SwigluB = 10;

inline constexpr int32_t kTp4PpM4_Bank0    = 4;
inline constexpr int32_t kTp4PpM5_Bank1    = 5;
inline constexpr int32_t kTp4PpM6_W13WaveA = 6;
inline constexpr int32_t kTp4PpM7_Done     = 7;

inline ::ge::ChainOpSpec make_dyn_hbm_qman_mme_op(const std::array<uint32_t, 2>& stage_off,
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

// Builds ONE unbroken per-layer FFN chain (`ffn_prep` + shared expert + device QMAN pack +
// 9-stage W13 SRAM ping-pong + 2-wave SwiGLU + 5-stage W2 SRAM ping-pong + BF16 reduce directly
// to `comm_tx_va`). Zero host drains, zero route reads, zero Host-ECB TPC writes.
inline std::vector<::ge::ChainOpSpec> build_ffn_tp4_pingpong_chain_ops(uint32_t rows,
                                                                       uint32_t rank,
                                                                       const DirectDecodeDims& d,
                                                                       const DirectDecodeConfig& cfg,
                                                                       const DirectDecodeAttnSramLayout& S,
                                                                       const DirectDecodeKernelBank& kb,
                                                                       const DirectDecodeMmeBank& mb,
                                                                       const DirectDecodeLayerWeights& lw,
                                                                       const DirectDecodeWorkspaceVas& ws,
                                                                       const DirectDecodeTp4PingPongBinding& pp,
                                                                       uint64_t comm_rx_va,
                                                                       uint64_t comm_tx_va,
                                                                       bool with_shared_expert,
                                                                       bool add_shared_in_epilogue) {
    if (!d.moe_tp_sharded || rows == 0u || rows > kTp4PingPongMaxRows ||
        d.hidden_size != kTp4PingPongHidden || d.rank_moe_inter() != kTp4PingPongInter ||
        d.rank_experts() != kTp4PingPongExperts || d.topk != kTp4PingPongTopk ||
        !lw.fp4_contiguous_w13 || !pp.valid()) {
        return {};
    }

    FfnStageOptions fo{};
    fo.with_shared_expert = with_shared_expert;
    fo.emit_route         = false;
    fo.want_fp8_codes     = true; // Ranks 1..3 must still emit ffn_x_fp8 + ffn_x_scale for pack_qman
    std::vector<::ge::ChainOpSpec> ops = build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, fo);
    ops.reserve(ops.size() + 34u);

    const uint32_t H = kTp4PingPongHidden;
    const uint32_t I = kTp4PingPongInter;
    const uint32_t E = kTp4PingPongExperts;
    const uint32_t K = kTp4PingPongKSram;
    const uint32_t M = kTp4PingPongMCap;
    const uint32_t J = kTp4PingPongTopk;

    const uint32_t w13_stride = (lw.fp4_w13_stride > 0u) ? lw.fp4_w13_stride : ((H / 2u) * (2u * I));
    const uint32_t s13_stride = (lw.fp4_s13_stride > 0u) ? lw.fp4_s13_stride : ((H / 32u) * (2u * I));
    const uint32_t w2_stride  = (lw.fp4_w2_stride > 0u)  ? lw.fp4_w2_stride  : ((I / 2u) * H);
    const uint32_t s2_stride  = (lw.fp4_s2_stride > 0u)  ? lw.fp4_s2_stride  : ((I / 32u) * H);

    const Tp4PingPongWorkspaceVas& pw   = pp.ws;
    const Tp4PingPongSramLayout&   sram = pp.sram;
    const Tp4PingPongQmanPlan&     plan = pp.plan;
    const Tp4PingPongKernels&      pk   = pp.kernels;

    // 1. On-device dedup + activation gather + HBM MME QMAN patch (`banz_dsv4_tp4_sram_pack_qman`).
    //    Reads/writes HBM only -> overlaps 100% with shared_down + mhc_sinkhorn.
    {
        const bool     use_act = (pw.tok_active_va != 0ULL);
        const uint32_t q_u32   = static_cast<uint32_t>(pw.qman_hbm_bytes / sizeof(uint32_t));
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
            dd_make_tpc_tensor_1d(pw.cfg_u32_va, ::ge::kTpcDtInt32, kTp4PingPongCfgU32Count),
        };
        const uint32_t wait_pack =
            tpc_sob_bit(kFfnT2_Topk) | tpc_sob_bit(kFfnT0_Norm) | tpc_sob_bit(kFfnT5_NormQ);
        ops.push_back(make_tpc_op(pk.pack_qman, std::move(t), {0u /*l_off*/, use_act ? 1u : 0u},
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_pack, kTp4PpT6_PackQman));
    }

    auto push_deq_w13 = [&](uint32_t stage, uint32_t wait_mask, int32_t sig_slot) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d_strided(lw.fp4_pk13_va, ::ge::kTpcDtUint8, H / 2u, 2u * I, H / 2u, E, w13_stride),
            dd_make_tpc_tensor_3d_strided(lw.fp4_st13_va, ::ge::kTpcDtUint8, H / 32u, 2u * I, H / 32u, E, s13_stride),
            dd_make_tpc_tensor_2d(lw.fp4_cc13_va, ::ge::kTpcDtUint8, 2u * I, E),
            dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
            dd_make_tpc_tensor_3d(sram.bank[stage & 1u], ::ge::kTpcDtFp8_143, H, 2u * I, kTp4PingPongW13Batch),
        };
        ops.push_back(make_tpc_op(pk.deq_batched_f8, std::move(t),
                                  {stage * kTp4PingPongW13Batch, kTp4PingPongW13Batch},
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_mask, sig_slot));
    };

    auto push_deq_w2 = [&](uint32_t stage, uint32_t wait_mask, int32_t sig_slot) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d_strided(lw.fp4_pk2_va, ::ge::kTpcDtUint8, I / 2u, H, I / 2u, E, w2_stride),
            dd_make_tpc_tensor_3d_strided(lw.fp4_st2_va, ::ge::kTpcDtUint8, I / 32u, H, I / 32u, E, s2_stride),
            dd_make_tpc_tensor_2d(lw.fp4_cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(pw.exp_meta_va, ::ge::kTpcDtInt32, 64u, 2u),
            dd_make_tpc_tensor_3d(sram.bank[stage & 1u], ::ge::kTpcDtFp8_143, I, H, kTp4PingPongW2Batch),
        };
        ops.push_back(make_tpc_op(pk.deq_batched_f8, std::move(t),
                                  {stage * kTp4PingPongW2Batch, kTp4PingPongW2Batch},
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_mask, sig_slot));
    };

    auto push_swiglu = [&](uint32_t k_off, uint32_t k_chunk, uint32_t wait_mask, int32_t sig_slot) {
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
        // Grid {k_chunk, 1, 1} with box {1, 1, 1}: Wave A (28) fans across all 24 TPCs (24 + 4);
        // Wave B (8) runs 8 TPCs in 1 wave. `flags = 1` applies block-32 E4M3FN UE8M0 fake-quant + tw.
        ops.push_back(make_tpc_op_3d(pk.sram_swiglu_f8, std::move(t),
                                     {dd_f32_bits(d.swiglu_limit), k_off, k_chunk, 1u /*apply_q32*/},
                                     k_chunk, 1u, 1u, 1u, 1u, 1u, wait_mask, sig_slot));
    };

    // 2. W13 Dual-Bank Ping-Pong Loop (9 stages x 4 experts = 36 slots).
    constexpr std::array<int32_t, kTp4PingPongW13Stages> kW13MmeSob = {
        kTp4PpM4_Bank0,    // s = 0 (bank 0)
        kTp4PpM5_Bank1,    // s = 1 (bank 1)
        kTp4PpM4_Bank0,    // s = 2 (bank 0)
        kTp4PpM5_Bank1,    // s = 3 (bank 1)
        kTp4PpM4_Bank0,    // s = 4 (bank 0)
        kTp4PpM5_Bank1,    // s = 5 (bank 1)
        kTp4PpM6_W13WaveA, // s = 6 (bank 0; releases SwiGLU Wave A for slots 0..27!)
        kTp4PpM5_Bank1,    // s = 7 (bank 1)
        kTp4PpM7_Done,     // s = 8 (bank 0; releases SwiGLU Wave B & W2 bank 0!)
    };
    for (uint32_t s = 0u; s < kTp4PingPongW13Stages; ++s) {
        const int32_t  deq_sob  = ((s & 1u) == 0u) ? kTp4PpT7_DeqBank0 : kTp4PpT8_DeqBank1;
        uint32_t       deq_wait = tpc_sob_bit(kTp4PpT6_PackQman);
        if (s == 0u && !sram.disjoint_from_attn && with_shared_expert) {
            deq_wait |= mme_sob_bit(kFfnM3_SharedDn);
        }
        if (s >= 2u) {
            deq_wait |= mme_sob_bit(static_cast<uint32_t>(kW13MmeSob[s - 2u]));
        }
        push_deq_w13(s, deq_wait, deq_sob);
        ops.push_back(make_dyn_hbm_qman_mme_op(plan.w13_off[s], plan.w13_size[s],
                                               tpc_sob_bit(static_cast<uint32_t>(deq_sob)),
                                               kW13MmeSob[s]));
    }

    // 3. SwiGLU Wave A (slots 0..27): overlaps directly behind mme_w13[7..8] once deq_w13[8] finishes.
    push_swiglu(0u, kTp4PingPongSwigluWaveA, mme_sob_bit(kTp4PpM6_W13WaveA), kTp4PpT9_SwigluA);

    // 4. W2 Dual-Bank Ping-Pong Loop (5 stages x 8 experts = 40 >= 36 slots) + SwiGLU Wave B (slots 28..35).
    //    Stage 0 (bank 0, slots 0..7) waits on mme_w13[8]; stage 1 (bank 1, slots 8..15) waits on mme_w13[7].
    push_deq_w2(0u, mme_sob_bit(kTp4PpM7_Done), kTp4PpT7_DeqBank0);
    ops.push_back(make_dyn_hbm_qman_mme_op(
        plan.w2_off[0], plan.w2_size[0],
        tpc_sob_bit(kTp4PpT7_DeqBank0) | tpc_sob_bit(kTp4PpT9_SwigluA), kTp4PpM4_Bank0));

    push_deq_w2(1u, mme_sob_bit(kTp4PpM5_Bank1), kTp4PpT8_DeqBank1);
    ops.push_back(make_dyn_hbm_qman_mme_op(
        plan.w2_off[1], plan.w2_size[1],
        tpc_sob_bit(kTp4PpT8_DeqBank1) | tpc_sob_bit(kTp4PpT9_SwigluA), kTp4PpM5_Bank1));

    // SwiGLU Wave B (slots 28..35): overlaps on TPC while MME executes mme_w2[0..1].
    push_swiglu(kTp4PingPongSwigluWaveA, kTp4PingPongSwigluWaveB,
                mme_sob_bit(kTp4PpM7_Done), kTp4PpT10_SwigluB);

    // Stage 2 (bank 0, slots 16..23): needs mme_w2[0] (bank 0) + SwiGLU Wave A.
    push_deq_w2(2u, mme_sob_bit(kTp4PpM4_Bank0), kTp4PpT7_DeqBank0);
    ops.push_back(make_dyn_hbm_qman_mme_op(
        plan.w2_off[2], plan.w2_size[2],
        tpc_sob_bit(kTp4PpT7_DeqBank0) | tpc_sob_bit(kTp4PpT9_SwigluA), kTp4PpM4_Bank0));

    // Stage 3 (bank 1, slots 24..31): needs mme_w2[1] (bank 1) + SwiGLU Wave A (24..27) + Wave B (28..31).
    push_deq_w2(3u, mme_sob_bit(kTp4PpM5_Bank1), kTp4PpT8_DeqBank1);
    ops.push_back(make_dyn_hbm_qman_mme_op(
        plan.w2_off[3], plan.w2_size[3],
        tpc_sob_bit(kTp4PpT8_DeqBank1) | tpc_sob_bit(kTp4PpT9_SwigluA) | tpc_sob_bit(kTp4PpT10_SwigluB),
        kTp4PpM5_Bank1));

    // Stage 4 (bank 0, slots 32..35): needs mme_w2[2] (bank 0) + SwiGLU Wave B (32..35).
    push_deq_w2(4u, mme_sob_bit(kTp4PpM4_Bank0), kTp4PpT7_DeqBank0);
    ops.push_back(make_dyn_hbm_qman_mme_op(
        plan.w2_off[4], plan.w2_size[4],
        tpc_sob_bit(kTp4PpT7_DeqBank0) | tpc_sob_bit(kTp4PpT10_SwigluB), kTp4PpM7_Done));

    // 5. Final Rescaled MoE Reduce + Shared Expert Epilogue (`banz_dsv4_mxfp4_mme_reduce_f8`).
    //    Writes BF16 directly to `comm_tx_va`. `bf16_round_each` (bit 2) matches `rmw_2op_f8` bit-exact.
    {
        const uint32_t g_shift    = 2u; // 4 slices/token -> 24 TPCs at R=6 (5 x 256-BF16 chunks/slice)
        const uint32_t grid0      = rows << g_shift;
        const uint32_t red_flags  = (add_shared_in_epilogue ? (1u /*add_shared*/ | 2u /*sh_rescale*/) : 0u) |
                                    4u /*bf16_round_each*/;
        const uint32_t wait_final = mme_sob_bit(kTp4PpM7_Done) | mme_sob_bit(kTp4PpM5_Bank1) |
                                    ((with_shared_expert && add_shared_in_epilogue)
                                         ? mme_sob_bit(kFfnM3_SharedDn)
                                         : 0u);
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

    return ops;
}

} // namespace detail_dag

} // namespace banz::dsv41
