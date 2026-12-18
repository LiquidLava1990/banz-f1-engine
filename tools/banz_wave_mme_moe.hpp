// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: On-Card Dynamic Wave MME FP8 MoE Core (`tools/banz_wave_mme_moe.hpp`, Item #16).
//
// Zero custom ARC firmware, zero per-token host ECB rebuild/PDMA round-trips!
// Works for Qwen4-35B-A3B (E=256, H=2048, EF=512, K=8, 40L), GLM-5.3-Flash TP4
// (E=288, H=4096, EF=512, K=8, 42L), and any future Unified Runner MoE model:
//   1. Startup pins a permanent HBM base-address table `expert_addr_tbl[E]` for all E experts.
//   2. Chain-build compiles a single `U`-slot MME Static ECB wave image (e.g. `U=8..64`),
//      scans it structurally via `scan_mme_ecb_wave()` to extract exact dword offsets of every
//      `baseAddrLowB` (reg 0xB020), `baseAddrHighB` (reg 0xB024), `MME_CTRL_LO_CMD` (reg 0xB004,
//      bit 15 = hardware `NULL_DESC`), and optional `ARCH_NON_TENSOR_START_HEADER_LOW` (reg 0xB030)
//      across both MME master/slave pairs (MME0+MME1 = engine 0, MME2+MME3 = engine 1), and
//      validates every offset fail-closed.
//   3. At decode/prefill time, `tpc_kernels/banz_patch_mme_ecb.c` patches the HBM MME ECB image
//      in-place via uncached `s_u32_st_g(..., SW_L0CS)` BEFORE MME ECB dispatch:
//        - CRITICAL HARDWARE COHERENCY REQUIREMENT (P1-7): MME QMAN CP prefetches static ECB
//          bytes ahead of execution. `ALLOC_BARRIER_V2` + `DISPATCH_BARRIER` are NON-BLOCKING
//          on the Scheduler ARC (Scheduler ARC continues issuing subsequent dispatches immediately,
//          causing MME static chunk 0 slots 0..3 to prefetch stale pre-patch HBM bytes!).
//          Callers MUST use either:
//            * `WaveMmeDispatchMode::kSingleCcbSchedFence` (Path A, Zero-Firmware Single-CCB):
//              `DISPATCH_TPC(banz_patch_mme_ecb)` signals `sm=1` `sob_patch += active_tpcs`
//              (via `QMAN_MSG_LONG(eng_barrier=1, msg_barrier=1, swtc=1)` after `SW_L0CS` stores),
//              followed by `sm=1` monitor writing `SchedMonExpFenceUpdate{opcode=0, fence_id=63}`
//              to `compute0`'s `sched_dccm_mq` + `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT(63, 1)`.
//              This ACTUALLY SUSPENDS the Scheduler ARC stream inside ONE `compute0` CCB until
//              all `SW_L0CS` HBM writes land, BEFORE issuing `DISPATCH_COMPUTE_ECB_LIST_V3(MME)`!
//            * `WaveMmeDispatchMode::kSeparateCcbDispatch` (legacy two-CCB path):
//              TPC patcher completes in CCB 1 before CCB 2 dispatches the MME wave.
//        - Active slot (`0 <= eid < E`): swaps 64-bit `BASE_ADDR_B` (+ optional per-activation
//          delta) and clears `NULL_DESC` (`MME_CTRL_LO_CMD = active_cmd_dw`, e.g. `0x000003FFu`).
//        - Skipped/empty slot (`eid < 0`) or fail-closed OOB (`eid >= E`): sets hardware
//          `NULL_DESC` (`MME_CTRL_LO_CMD = active_cmd_dw | 0x8000u`, e.g. `0x000083FFu`) so
//          Gaudi 2 MME skips AGU/EU/WBC work cleanly in hardware without stalling the graph.
//        - RMW BF16 ADD COMPACTION INVARIANT: When `rmw_bf16_add` is enabled on slots `1..U-1`
//          (slot 0 overwrites, slots `1..U-1` hardware-accumulate onto `addr_c`), active experts
//          MUST be compacted contiguously starting from slot 0 (zero `-1` / `NULL_DESC` holes
//          before any active slot), otherwise slot 0 would be skipped and slot `s >= 1` would
//          RMW-accumulate onto stale HBM data!
//
// Hardware citations (Intel MIT/Apache-2.0 headers):
//   - `dcore0_mme_ctrl_lo_masks.h:47-67`: `DCORE0_MME_CTRL_LO_CMD_NULL_DESC_MASK = 0x8000` (bit 15)
//   - `dcore0_mme_ctrl_lo_arch_non_tensor_start_regs.h:23-33`: `HEADER_LOW = 0xB030` (dw[10])
//   - `gaudi2_packets.h`, `gaudi2_arc_eng_packets.h`: QMAN + Engine ARC Static ECB packet formats

#pragma once

#include "banz/chained_step_ecb.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"
#include "banz_moe_mme_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>
#if defined(__unix__)
#include <dlfcn.h>
#endif

namespace banz_wave_mme {

// A one-row FP8 tile has no row stride to fix up. Multi-row tiles need
// adjacent 128-byte slices laid out block first for the matrix descriptor.
constexpr bool needs_k128_pack(bool split_k, uint32_t rows_per_slot) noexcept {
    return split_k && rows_per_slot > 1u;
}
constexpr uint64_t split_k_input_offset(uint64_t row, uint32_t block,
                                        uint64_t rows, uint32_t width,
                                        uint32_t rows_per_slot) noexcept {
    return needs_k128_pack(true, rows_per_slot)
        ? (uint64_t(block) * rows + row) * 128ULL
        : row * width + uint64_t(block) * 128ULL;
}

// ============================================================================
// Verified Gaudi 2 MME Register & Hardware NULL_DESC Constants
// ============================================================================

inline constexpr uint16_t kRegMmeCtrlLoCmd         = ::ge::kRegMmeCtrlLoCmd;       // 0xB004
inline constexpr uint16_t kRegMmeBaseAddrCout1Lo   = ::ge::kRegMmeBaseAddrCout1Lo; // 0xB008 (dw[0])
inline constexpr uint16_t kRegMmeBaseAddrBLo       = 0xB020u;                      // 0xB008 + 6*4 (dw[6])
inline constexpr uint16_t kRegMmeBaseAddrBHi       = 0xB024u;                      // 0xB008 + 7*4 (dw[7])
inline constexpr uint16_t kRegMmeHeaderLo          = 0xB030u;                      // 0xB008 + 10*4 (dw[10])

inline constexpr uint32_t kMmeCmdNullDescBit       = 1u << 15;                     // 0x00008000u (dcore0_mme_ctrl_lo_masks.h:67)
inline constexpr uint32_t kMmeCmdActiveDefault     = ::ge::kMmeCommitAllMask;      // 0x000003FFu (Gate D2 verified)
inline constexpr uint32_t kMmeCmdNullDefault       = kMmeCmdActiveDefault | kMmeCmdNullDescBit; // 0x000083FFu
inline constexpr uint32_t kMmeCmdForbiddenAlias    = ::banz::kMmeCmdDualOutAliasMask; // 0x00006000u (NEVER set!)

inline constexpr uint32_t kPatchSkipOffset         = 0xFFFFFFFFu;
inline constexpr uint32_t kPatchRecordDwords       = 8u;
inline constexpr uint32_t kGaudi2MmeEnginePairs    = 2u; // engine 0 = MME0+MME1, engine 1 = MME2+MME3
inline constexpr uint32_t kMaxWaveSlots            = 256u;

// ============================================================================
// 1. ABI-Exact Patch Record (Matches `tpc_kernels/banz_patch_mme_ecb.c` Tensor 2)
// ============================================================================

struct WaveMmePatchRecord {
    uint32_t slot_idx       = 0u;                   // Wave expert slot s in [0, num_slots)
    uint32_t off_b_lo_dw    = kPatchSkipOffset;     // Dword index of baseAddrLowB (0xB020) in ecb_buf
    uint32_t off_b_hi_dw    = kPatchSkipOffset;     // Dword index of baseAddrHighB (0xB024) in ecb_buf
    uint32_t off_ctrl_dw    = kPatchSkipOffset;     // Dword index of MME_CTRL_LO_CMD (0xB004) in ecb_buf
    uint32_t active_ctrl_dw = kMmeCmdActiveDefault; // Restored when slot active (NULL_DESC = 0)
    uint32_t null_ctrl_dw   = kMmeCmdNullDefault;   // Written when slot skipped/OOB (NULL_DESC = 1)
    uint32_t delta_b_lo     = 0u;                   // Low 32b of per-activation byte delta on B VA
    uint32_t delta_b_hi     = 0u;                   // High 32b of per-activation byte delta on B VA
};
static_assert(sizeof(WaveMmePatchRecord) == kPatchRecordDwords * sizeof(uint32_t),
              "WaveMmePatchRecord must match 8-dword TPC Tensor 2 ABI");

// Rich host-side metadata for one scanned MME descriptor inside a compiled ECB image.
struct WaveMmePatchEntry {
    uint32_t slot_idx          = 0u;
    uint8_t  engine_id         = 0u;                // 0 = MME0+MME1, 1 = MME2+MME3
    uint16_t activation_idx    = 0u;                // Activation index within slot on this engine
    uint32_t off_b_lo_dw       = kPatchSkipOffset;  // Dword offset of baseAddrLowB (0xB020)
    uint32_t off_b_hi_dw       = kPatchSkipOffset;  // Dword offset of baseAddrHighB (0xB024)
    uint32_t off_cmd_dw        = kPatchSkipOffset;  // Dword offset of MME_CTRL_LO_CMD (0xB004)
    uint32_t off_hdr_lo_dw     = kPatchSkipOffset;  // Optional dword offset of header_lo (0xB030)
    uint32_t active_cmd_dw     = kMmeCmdActiveDefault;
    uint32_t null_cmd_dw       = kMmeCmdNullDefault;
    uint32_t orig_hdr_lo_dw    = 0u;
    uint64_t initial_base_b_va = 0ULL;
    int64_t  delta_b           = 0;
    uint32_t static_chunk_off  = 0u;                // Payload byte offset of enclosing StaticDescV2
};

// Complete validated patch plan for a compiled `U`-slot MME wave Static ECB image.
struct WaveMmeEcbPlan {
    uint32_t num_slots                 = 0u;
    uint32_t num_engines               = kGaudi2MmeEnginePairs;
    uint32_t activations_per_slot_eng0 = 0u;
    uint32_t activations_per_slot_eng1 = 0u;
    uint32_t ecb_image_bytes           = 0u;
    uint32_t ecb_num_dwords            = 0u;
    uint32_t dyn_off                   = 0u;
    uint32_t stat_off                  = 0u;
    uint16_t eng_offset_chunks         = 0u;
    bool     single_static             = true;
    bool     rmw_bf16_add_enabled      = false; // True when slots 1..U-1 RMW-accumulate (requires slot-0 compaction!)

    std::vector<WaveMmePatchEntry>  entries;
    std::vector<WaveMmePatchRecord> records;

    [[nodiscard]] bool valid() const noexcept {
        return num_slots > 0u && ecb_num_dwords > 0u &&
               !entries.empty() && entries.size() == records.size();
    }
};

// ============================================================================
// 2. Startup-Pinned Expert Address Table (Qwen4 E=256, GLM-5.3 E=288, Any E)
// ============================================================================

struct PinnedExpertAddrTable {
    uint64_t layer_base_va       = 0ULL;
    uint64_t expert_stride_bytes = 0ULL;
    uint32_t num_experts         = 0u;
    // Flat [2, num_experts] uint32 table: lo_hi_dwords[2*e + 0] = lo, [2*e + 1] = hi.
    std::vector<uint32_t> lo_hi_dwords;

    [[nodiscard]] bool valid() const noexcept {
        return num_experts > 0u && lo_hi_dwords.size() == static_cast<size_t>(num_experts) * 2u;
    }

    [[nodiscard]] uint64_t lookup_va(uint32_t eid) const noexcept {
        if (eid >= num_experts || lo_hi_dwords.size() < static_cast<size_t>(eid + 1u) * 2u) {
            return 0ULL;
        }
        const uint64_t lo = lo_hi_dwords[static_cast<size_t>(eid) * 2u + 0u];
        const uint64_t hi = lo_hi_dwords[static_cast<size_t>(eid) * 2u + 1u];
        return lo | (hi << 32);
    }
};

[[nodiscard]] inline bool build_pinned_expert_table(
    uint64_t layer_base_va,
    uint64_t expert_stride_bytes,
    uint32_t num_experts,
    PinnedExpertAddrTable& out,
    std::string* err = nullptr) {
    out = PinnedExpertAddrTable{};
    if (layer_base_va == 0ULL) {
        if (err) *err = "build_pinned_expert_table: layer_base_va must be non-zero";
        return false;
    }
    if (expert_stride_bytes == 0ULL || (expert_stride_bytes & 3ULL) != 0ULL) {
        if (err) *err = "build_pinned_expert_table: expert_stride_bytes must be non-zero and 4B-aligned";
        return false;
    }
    if (num_experts == 0u || num_experts > 65536u) {
        if (err) *err = "build_pinned_expert_table: num_experts out of range [1, 65536]";
        return false;
    }
    // Fail-closed 64-bit address overflow check.
    const uint64_t max_idx = static_cast<uint64_t>(num_experts - 1u);
    if (max_idx > (std::numeric_limits<uint64_t>::max() - layer_base_va) / expert_stride_bytes) {
        if (err) *err = "build_pinned_expert_table: 64-bit VA overflow";
        return false;
    }

    out.layer_base_va       = layer_base_va;
    out.expert_stride_bytes = expert_stride_bytes;
    out.num_experts         = num_experts;
    out.lo_hi_dwords.resize(static_cast<size_t>(num_experts) * 2u);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint64_t va = layer_base_va + static_cast<uint64_t>(e) * expert_stride_bytes;
        out.lo_hi_dwords[static_cast<size_t>(e) * 2u + 0u] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        out.lo_hi_dwords[static_cast<size_t>(e) * 2u + 1u] = static_cast<uint32_t>(va >> 32);
    }
    return true;
}

// Explicit non-uniform / multi-buffer expert VA table builder (e.g. sharded or per-expert allocs).
[[nodiscard]] inline bool build_pinned_expert_table_explicit(
    const std::vector<uint64_t>& expert_vas,
    PinnedExpertAddrTable& out,
    std::string* err = nullptr) {
    out = PinnedExpertAddrTable{};
    if (expert_vas.empty() || expert_vas.size() > 65536u) {
        if (err) *err = "build_pinned_expert_table_explicit: expert_vas count out of range [1, 65536]";
        return false;
    }
    out.layer_base_va = expert_vas.front();
    out.expert_stride_bytes = 0ULL;
    out.num_experts = static_cast<uint32_t>(expert_vas.size());
    out.lo_hi_dwords.resize(expert_vas.size() * 2u);
    for (size_t e = 0u; e < expert_vas.size(); ++e) {
        if (expert_vas[e] == 0ULL) {
            if (err) *err = "build_pinned_expert_table_explicit: zero VA at expert " + std::to_string(e);
            out = PinnedExpertAddrTable{};
            return false;
        }
        out.lo_hi_dwords[e * 2u + 0u] = static_cast<uint32_t>(expert_vas[e] & 0xFFFFFFFFULL);
        out.lo_hi_dwords[e * 2u + 1u] = static_cast<uint32_t>(expert_vas[e] >> 32);
    }
    return true;
}

// ============================================================================
// 3. Structural Gaudi 2 MME Static ECB Scanner & Fail-Closed Validator
// ============================================================================

namespace detail {

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

// Decodes byte length of a single Gaudi 2 QMAN packet starting at `p` (`rem` bytes available).
// Matches Intel MIT `gaudi2_packets.h` opcodes: WREG32(1)=8B, WREG_BULK(2)=8+8*size64 B,
// MSG_LONG(3)=16B, MSG_SHORT(4)=8B, FENCE(8)=8B, NOP(0xA)=8B.
inline bool decode_qman_pkt_len(const uint8_t* p, size_t rem, uint32_t& out_opcode, uint32_t& out_bytes) noexcept {
    if (rem < 8u) return false;
    const uint32_t w0 = read_u32_le(p + 0u);
    const uint32_t w1 = read_u32_le(p + 4u);
    const uint32_t op = (w1 >> 24) & 0x1Fu;
    out_opcode = op;
    switch (op) {
        case ::ge::kQmanWreg32:
        case ::ge::kQmanMsgShort:
        case ::ge::kQmanFence:
        case ::ge::kQmanNop:
            out_bytes = 8u;
            return true;
        case ::ge::kQmanMsgLong:
            out_bytes = 16u;
            return rem >= 16u;
        case ::ge::kQmanWregBulk: {
            const uint32_t size64 = w0 & 0xFFFFu;
            const uint64_t total = 8ULL + static_cast<uint64_t>(size64) * 8ULL;
            if (total > rem || total > 0xFFFFFFFFULL) return false;
            out_bytes = static_cast<uint32_t>(total);
            return true;
        }
        default:
            return false;
    }
}

} // namespace detail

// Fail-closed validation of a scanned `WaveMmeEcbPlan` against its compiled ECB image.
[[nodiscard]] inline bool validate_wave_mme_ecb_plan(
    const std::vector<uint8_t>& ecb_image,
    const WaveMmeEcbPlan& plan,
    std::string* err = nullptr,
    bool require_both_engines = true) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (ecb_image.empty() || (ecb_image.size() & 3u) != 0u) {
        return fail("validate_wave_mme_ecb_plan: ECB image empty or not 4B-aligned");
    }
    if (ecb_image.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("validate_wave_mme_ecb_plan: ECB image exceeds UINT32_MAX bytes");
    }
    if ((plan.stat_off & 3u) != 0u) {
        return fail("validate_wave_mme_ecb_plan: stat_off must be 4B-aligned");
    }
    const uint32_t n_dw = static_cast<uint32_t>(ecb_image.size() / 4u);
    if (plan.num_slots == 0u || plan.num_slots > kMaxWaveSlots) {
        return fail("validate_wave_mme_ecb_plan: num_slots out of range");
    }
    if (plan.ecb_image_bytes != ecb_image.size() || plan.ecb_num_dwords != n_dw) {
        return fail("validate_wave_mme_ecb_plan: ECB image size mismatch vs plan");
    }
    if (plan.entries.empty() || plan.entries.size() != plan.records.size()) {
        return fail("validate_wave_mme_ecb_plan: empty or mismatched entries/records");
    }

    std::unordered_set<uint32_t> seen_offsets;
    seen_offsets.reserve(plan.entries.size() * 4u);
    std::array<uint32_t, kGaudi2MmeEnginePairs> eng_counts = {0u, 0u};
    std::vector<uint32_t> slot_counts(plan.num_slots, 0u);

    for (size_t i = 0u; i < plan.entries.size(); ++i) {
        const auto& e = plan.entries[i];
        const auto& r = plan.records[i];
        if (e.slot_idx >= plan.num_slots) {
            return fail("validate_wave_mme_ecb_plan: slot_idx out of range at entry " + std::to_string(i));
        }
        if (e.engine_id >= kGaudi2MmeEnginePairs) {
            return fail("validate_wave_mme_ecb_plan: engine_id >= 2 at entry " + std::to_string(i));
        }
        if (e.off_b_lo_dw >= n_dw || e.off_b_hi_dw >= n_dw || e.off_cmd_dw >= n_dw) {
            return fail("validate_wave_mme_ecb_plan: patch offset out of ECB bounds at entry " + std::to_string(i));
        }
        if (e.off_b_hi_dw != e.off_b_lo_dw + 1u && e.off_b_hi_dw != e.off_b_lo_dw + 2u) {
            return fail("validate_wave_mme_ecb_plan: baseAddrHighB must follow baseAddrLowB by +1 (WREG_BULK) or +2 (WREG_32 pair) dwords");
        }
        if (e.off_hdr_lo_dw != kPatchSkipOffset && e.off_hdr_lo_dw >= n_dw) {
            return fail("validate_wave_mme_ecb_plan: off_hdr_lo_dw out of ECB bounds");
        }
        if (!seen_offsets.insert(e.off_b_lo_dw).second ||
            !seen_offsets.insert(e.off_b_hi_dw).second ||
            !seen_offsets.insert(e.off_cmd_dw).second) {
            return fail("validate_wave_mme_ecb_plan: colliding dword patch offset at entry " + std::to_string(i));
        }
        if ((e.active_cmd_dw & kMmeCmdForbiddenAlias) != 0u) {
            return fail("validate_wave_mme_ecb_plan: forbidden Gate D2 AGU alias bits (0x6000) in active_cmd_dw");
        }
        if ((e.active_cmd_dw & kMmeCmdNullDescBit) != 0u) {
            return fail("validate_wave_mme_ecb_plan: active_cmd_dw must have NULL_DESC bit 15 clear");
        }
        if (e.null_cmd_dw != (e.active_cmd_dw | kMmeCmdNullDescBit)) {
            return fail("validate_wave_mme_ecb_plan: null_cmd_dw must equal active_cmd_dw | 0x8000");
        }

        // Verify live bytes in ECB image at off_cmd_dw match active_cmd_dw or null_cmd_dw.
        const uint32_t live_cmd = detail::read_u32_le(ecb_image.data() + static_cast<size_t>(e.off_cmd_dw) * 4u);
        if (live_cmd != e.active_cmd_dw && live_cmd != e.null_cmd_dw) {
            return fail("validate_wave_mme_ecb_plan: live ECB cmd dword mismatch at entry " + std::to_string(i));
        }

        // Verify ABI record mirrors entry exactly.
        const uint64_t db_u64 = static_cast<uint64_t>(e.delta_b);
        if (r.slot_idx != e.slot_idx ||
            r.off_b_lo_dw != e.off_b_lo_dw ||
            r.off_b_hi_dw != e.off_b_hi_dw ||
            r.off_ctrl_dw != e.off_cmd_dw ||
            r.active_ctrl_dw != e.active_cmd_dw ||
            r.null_ctrl_dw != e.null_cmd_dw ||
            r.delta_b_lo != static_cast<uint32_t>(db_u64 & 0xFFFFFFFFULL) ||
            r.delta_b_hi != static_cast<uint32_t>(db_u64 >> 32)) {
            return fail("validate_wave_mme_ecb_plan: record/entry ABI mismatch at entry " + std::to_string(i));
        }

        ++eng_counts[e.engine_id];
        ++slot_counts[e.slot_idx];
    }

    if (require_both_engines && (eng_counts[0] == 0u || eng_counts[1] == 0u)) {
        return fail("validate_wave_mme_ecb_plan: expected both MME engine pairs (0 and 1) to be covered");
    }
    for (uint32_t s = 0u; s < plan.num_slots; ++s) {
        if (slot_counts[s] == 0u) {
            return fail("validate_wave_mme_ecb_plan: wave slot " + std::to_string(s) + " has 0 MME descriptors");
        }
    }
    return true;
}

// Structurally scans ANY compiled Gaudi 2 MME Static ECB image (`build_batched_mme_static_image`,
// `prepare_chain`, or `prepare_mme_launch`) for a wave of `num_slots` expert slots across
// MME0..MME3 (2 master/slave pairs). Locates exact dword offsets of every `baseAddrLowB` (0xB020),
// `baseAddrHighB` (0xB024), `MME_CTRL_LO_CMD` (0xB004, bit 15 = `NULL_DESC`), and optional
// `ARCH_NON_TENSOR_START_HEADER_LOW` (0xB030).
//
// `per_slot_eng_deltas`: optional signed byte deltas (`delta_b`) indexed by
// `[eid][act_idx_within_slot]`; pass nullptr when all activations have `delta_b == 0` (native MME).
[[nodiscard]] inline bool scan_mme_ecb_wave(
    const std::vector<uint8_t>& ecb_image,
    uint32_t dyn_off,
    uint32_t stat_off,
    uint16_t eng_offset_chunks,
    uint32_t num_slots,
    WaveMmeEcbPlan& out_plan,
    std::string* err = nullptr,
    uint32_t num_engines = kGaudi2MmeEnginePairs,
    bool require_both_engines = true,
    const std::array<std::vector<int64_t>, kGaudi2MmeEnginePairs>* per_slot_eng_deltas = nullptr) {
    out_plan = WaveMmeEcbPlan{};
    auto fail = [&](const std::string& msg) -> bool {
        out_plan = WaveMmeEcbPlan{};
        if (err) *err = msg;
        return false;
    };

    if (ecb_image.empty() || (ecb_image.size() % ::ge::kEcbChunkBytes) != 0u) {
        return fail("scan_mme_ecb_wave: ECB image must be non-empty and 256B-aligned");
    }
    if (ecb_image.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("scan_mme_ecb_wave: ECB image exceeds UINT32_MAX bytes");
    }
    if ((stat_off & 3u) != 0u) {
        return fail("scan_mme_ecb_wave: stat_off must be 4B-aligned");
    }
    if (num_slots == 0u || num_slots > kMaxWaveSlots) {
        return fail("scan_mme_ecb_wave: num_slots out of range [1, 256]");
    }
    if (num_engines == 0u || num_engines > kGaudi2MmeEnginePairs) {
        return fail("scan_mme_ecb_wave: num_engines must be 1 or 2");
    }
    if (eng_offset_chunks == 0u) {
        return fail("scan_mme_ecb_wave: eng_offset_chunks must be >= 1");
    }
    const size_t per_eng_ecb_bytes = static_cast<size_t>(eng_offset_chunks) * ::ge::kEcbChunkBytes;
    if (static_cast<size_t>(stat_off) + static_cast<size_t>(num_engines) * per_eng_ecb_bytes > ecb_image.size()) {
        return fail("scan_mme_ecb_wave: static ECB lists exceed image size");
    }

    struct ScannedAct {
        uint8_t  engine_id         = 0u;
        uint32_t off_b_lo_dw       = kPatchSkipOffset;
        uint32_t off_b_hi_dw       = kPatchSkipOffset;
        uint32_t off_cmd_dw        = kPatchSkipOffset;
        uint32_t off_hdr_lo_dw     = kPatchSkipOffset;
        uint32_t active_cmd_dw     = 0u;
        uint32_t orig_hdr_lo_dw    = 0u;
        uint64_t initial_base_b_va = 0ULL;
        uint32_t static_chunk_off  = 0u;
    };
    std::array<std::vector<ScannedAct>, kGaudi2MmeEnginePairs> per_eng_acts;

    for (uint32_t eid = 0u; eid < num_engines; ++eid) {
        const size_t list_base = static_cast<size_t>(stat_off) + static_cast<size_t>(eid) * per_eng_ecb_bytes;
        const uint32_t hdr_w0 = detail::read_u32_le(ecb_image.data() + list_base);
        const uint32_t cmd_type0 = hdr_w0 & 0xFu;
        const uint32_t list_size = (hdr_w0 >> 8) & 0x00FFFFFFu;
        if (cmd_type0 != ::ge::kEcbListSize || list_size < 4u || list_size > per_eng_ecb_bytes) {
            return fail("scan_mme_ecb_wave: invalid EngCmdListSize header for MME engine " + std::to_string(eid));
        }

        // Persistent register-offset trackers across static chunks for this engine.
        uint32_t cur_b_lo_dw    = kPatchSkipOffset;
        uint32_t cur_b_hi_dw    = kPatchSkipOffset;
        uint32_t cur_hdr_lo_dw  = kPatchSkipOffset;
        uint32_t cur_hdr_lo_val = 0u;

        size_t pos = 4u; // Past EngCmdListSize (4 bytes)
        while (pos < list_size) {
            if (pos + 4u > list_size) {
                return fail("scan_mme_ecb_wave: truncated Engine ARC ECB command");
            }
            const uint32_t cw = detail::read_u32_le(ecb_image.data() + list_base + pos);
            const uint32_t ctype = cw & 0xFu;
            if (ctype == ::ge::kEcbNop) {
                const uint32_t extra_dw = (cw >> 9) & 0x007FFFFFu;
                const size_t adv = 4u + static_cast<size_t>(extra_dw) * 4u;
                if (pos + adv > list_size) {
                    return fail("scan_mme_ecb_wave: EngCmdNop overflows ECB list");
                }
                pos += adv;
                continue;
            }
            if (ctype == ::ge::kEcbStaticDescV2) {
                if (pos + 8u > list_size) {
                    return fail("scan_mme_ecb_wave: truncated EngCmdStaticDescV2");
                }
                const uint8_t  cpu_idx   = static_cast<uint8_t>((cw >> 8) & 0xFFu);
                const uint32_t pkt_size  = (cw >> 16) & 0x1FFFu;
                const uint32_t addr_off  = detail::read_u32_le(ecb_image.data() + list_base + pos + 4u);
                pos += 8u;

                if (cpu_idx != ::ge::kCpuIndexAll && cpu_idx != static_cast<uint8_t>(eid)) {
                    continue; // Static desc belongs to another engine index
                }
                if (pkt_size == 0u || (pkt_size & 7u) != 0u || (addr_off & 3u) != 0u ||
                    static_cast<size_t>(addr_off) + pkt_size > ecb_image.size()) {
                    return fail("scan_mme_ecb_wave: StaticDescV2 payload out of bounds or unaligned");
                }

                // Walk QMAN packets inside [addr_off, addr_off + pkt_size).
                size_t qpos = 0u;
                const uint8_t* qbase = ecb_image.data() + addr_off;
                while (qpos < pkt_size) {
                    uint32_t qop = 0u;
                    uint32_t qlen = 0u;
                    if (!detail::decode_qman_pkt_len(qbase + qpos, pkt_size - qpos, qop, qlen)) {
                        return fail("scan_mme_ecb_wave: invalid/truncated QMAN packet at byte " +
                                    std::to_string(addr_off + qpos));
                    }
                    const uint32_t w0 = detail::read_u32_le(qbase + qpos + 0u);
                    const uint32_t w1 = detail::read_u32_le(qbase + qpos + 4u);
                    const uint16_t reg_off = static_cast<uint16_t>((w1 >> 8) & 0xFFFFu);

                    if (qop == ::ge::kQmanWregBulk) {
                        const uint32_t num_dw = (w0 & 0xFFFFu) * 2u;
                        const uint32_t payload_byte = addr_off + static_cast<uint32_t>(qpos) + 8u;
                        const uint32_t reg_end = static_cast<uint32_t>(reg_off) + num_dw * 4u;

                        auto locate_reg = [&](uint16_t target_reg, uint32_t& out_dw_off) -> bool {
                            if (target_reg >= reg_off &&
                                static_cast<uint32_t>(target_reg) + 4u <= reg_end &&
                                ((target_reg - reg_off) & 3u) == 0u) {
                                const uint32_t byte_off = payload_byte + (target_reg - reg_off);
                                out_dw_off = byte_off / 4u;
                                return true;
                            }
                            return false;
                        };
                        (void)locate_reg(kRegMmeBaseAddrBLo, cur_b_lo_dw);
                        (void)locate_reg(kRegMmeBaseAddrBHi, cur_b_hi_dw);
                        uint32_t hdr_dw = kPatchSkipOffset;
                        if (locate_reg(kRegMmeHeaderLo, hdr_dw)) {
                            cur_hdr_lo_dw  = hdr_dw;
                            cur_hdr_lo_val = detail::read_u32_le(ecb_image.data() + static_cast<size_t>(hdr_dw) * 4u);
                        }
                    } else if (qop == ::ge::kQmanWreg32) {
                        const uint32_t val_dw_off = (addr_off + static_cast<uint32_t>(qpos)) / 4u;
                        if (reg_off == kRegMmeBaseAddrBLo) {
                            cur_b_lo_dw = val_dw_off;
                        } else if (reg_off == kRegMmeBaseAddrBHi) {
                            cur_b_hi_dw = val_dw_off;
                        } else if (reg_off == kRegMmeHeaderLo) {
                            cur_hdr_lo_dw  = val_dw_off;
                            cur_hdr_lo_val = w0;
                        } else if (reg_off == kRegMmeCtrlLoCmd) {
                            if (cur_b_lo_dw == kPatchSkipOffset || cur_b_hi_dw == kPatchSkipOffset) {
                                return fail("scan_mme_ecb_wave: MME_CTRL_LO_CMD commit without prior baseAddrB write");
                            }
                            if ((w0 & kMmeCmdForbiddenAlias) != 0u) {
                                return fail("scan_mme_ecb_wave: MME_CTRL_LO_CMD has forbidden 0x6000 AGU alias bits");
                            }
                            const uint32_t clean_active = w0 & ~kMmeCmdNullDescBit;
                            const uint64_t b_lo = detail::read_u32_le(ecb_image.data() + static_cast<size_t>(cur_b_lo_dw) * 4u);
                            const uint64_t b_hi = detail::read_u32_le(ecb_image.data() + static_cast<size_t>(cur_b_hi_dw) * 4u);

                            ScannedAct sa{};
                            sa.engine_id         = static_cast<uint8_t>(eid);
                            sa.off_b_lo_dw       = cur_b_lo_dw;
                            sa.off_b_hi_dw       = cur_b_hi_dw;
                            sa.off_cmd_dw        = val_dw_off;
                            sa.off_hdr_lo_dw     = cur_hdr_lo_dw;
                            sa.active_cmd_dw     = clean_active;
                            sa.orig_hdr_lo_dw    = cur_hdr_lo_val;
                            sa.initial_base_b_va = b_lo | (b_hi << 32);
                            sa.static_chunk_off  = addr_off;
                            per_eng_acts[eid].push_back(sa);

                            // Reset per-activation B offsets so the NEXT activation MUST explicitly write B!
                            // (Fail-closed against accidentally aliasing two slots to one B-addr write.)
                            cur_b_lo_dw   = kPatchSkipOffset;
                            cur_b_hi_dw   = kPatchSkipOffset;
                            cur_hdr_lo_dw = kPatchSkipOffset;
                        }
                    }
                    qpos += qlen;
                }
                continue;
            }
            if (ctype == ::ge::kEcbSfg || ctype == ::ge::kEcbWdFenceAndExec || ctype == ::ge::kEcbResetSoset) {
                pos += 4u;
                continue;
            }
            if (ctype == ::ge::kEcbSchedDma || ctype == ::ge::kEcbSchedDmaV2) {
                if (pos + 8u > list_size) return fail("scan_mme_ecb_wave: truncated SchedDma ECB command");
                pos += 8u;
                continue;
            }
            return fail("scan_mme_ecb_wave: unknown Engine ARC ECB cmd_type=" + std::to_string(ctype));
        }
    }

    if (require_both_engines && (per_eng_acts[0].empty() || per_eng_acts[1].empty())) {
        return fail("scan_mme_ecb_wave: expected MME activations on both engine 0 and engine 1");
    }

    // Verify each active engine has an exact integer multiple of `num_slots` activations.
    std::array<uint32_t, kGaudi2MmeEnginePairs> acts_per_slot = {0u, 0u};
    for (uint32_t eid = 0u; eid < num_engines; ++eid) {
        const size_t cnt = per_eng_acts[eid].size();
        if (cnt == 0u) continue;
        if ((cnt % num_slots) != 0u) {
            return fail("scan_mme_ecb_wave: engine " + std::to_string(eid) + " activation count (" +
                        std::to_string(cnt) + ") is not divisible by num_slots (" +
                        std::to_string(num_slots) + ")");
        }
        acts_per_slot[eid] = static_cast<uint32_t>(cnt / num_slots);
        if (per_slot_eng_deltas && !(*per_slot_eng_deltas)[eid].empty() &&
            (*per_slot_eng_deltas)[eid].size() != acts_per_slot[eid]) {
            return fail("scan_mme_ecb_wave: per_slot_eng_deltas size mismatch for engine " + std::to_string(eid));
        }
    }

    out_plan.num_slots                 = num_slots;
    out_plan.num_engines               = num_engines;
    out_plan.activations_per_slot_eng0 = acts_per_slot[0];
    out_plan.activations_per_slot_eng1 = acts_per_slot[1];
    out_plan.ecb_image_bytes           = static_cast<uint32_t>(ecb_image.size());
    out_plan.ecb_num_dwords            = static_cast<uint32_t>(ecb_image.size() / 4u);
    out_plan.dyn_off                   = dyn_off;
    out_plan.stat_off                  = stat_off;
    out_plan.eng_offset_chunks         = eng_offset_chunks;
    out_plan.single_static             = (eng_offset_chunks == 1u);

    const size_t total_entries = per_eng_acts[0].size() + per_eng_acts[1].size();
    out_plan.entries.reserve(total_entries);
    out_plan.records.reserve(total_entries);

    // Emit entries grouped slot-by-slot (s = 0..U-1), engine-by-engine (eid = 0..1), act-by-act.
    for (uint32_t s = 0u; s < num_slots; ++s) {
        for (uint32_t eid = 0u; eid < num_engines; ++eid) {
            const uint32_t aps = acts_per_slot[eid];
            for (uint32_t ai = 0u; ai < aps; ++ai) {
                const ScannedAct& sa = per_eng_acts[eid][static_cast<size_t>(s) * aps + ai];
                int64_t db = 0;
                if (per_slot_eng_deltas && !(*per_slot_eng_deltas)[eid].empty()) {
                    db = (*per_slot_eng_deltas)[eid][ai];
                }
                const uint64_t db_u64 = static_cast<uint64_t>(db);

                WaveMmePatchEntry pe{};
                pe.slot_idx          = s;
                pe.engine_id         = sa.engine_id;
                pe.activation_idx    = static_cast<uint16_t>(ai);
                pe.off_b_lo_dw       = sa.off_b_lo_dw;
                pe.off_b_hi_dw       = sa.off_b_hi_dw;
                pe.off_cmd_dw        = sa.off_cmd_dw;
                pe.off_hdr_lo_dw     = sa.off_hdr_lo_dw;
                pe.active_cmd_dw     = sa.active_cmd_dw;
                pe.null_cmd_dw       = sa.active_cmd_dw | kMmeCmdNullDescBit;
                pe.orig_hdr_lo_dw    = sa.orig_hdr_lo_dw;
                pe.initial_base_b_va = sa.initial_base_b_va;
                pe.delta_b           = db;
                pe.static_chunk_off  = sa.static_chunk_off;

                WaveMmePatchRecord rec{};
                rec.slot_idx       = s;
                rec.off_b_lo_dw    = pe.off_b_lo_dw;
                rec.off_b_hi_dw    = pe.off_b_hi_dw;
                rec.off_ctrl_dw    = pe.off_cmd_dw;
                rec.active_ctrl_dw = pe.active_cmd_dw;
                rec.null_ctrl_dw   = pe.null_cmd_dw;
                rec.delta_b_lo     = static_cast<uint32_t>(db_u64 & 0xFFFFFFFFULL);
                rec.delta_b_hi     = static_cast<uint32_t>(db_u64 >> 32);

                out_plan.entries.push_back(pe);
                out_plan.records.push_back(rec);
            }
        }
    }

    return validate_wave_mme_ecb_plan(ecb_image, out_plan, err, require_both_engines);
}

// Convenience wave builder: builds a `U`-slot MME Static ECB image from one `ge::MmeDescriptorTemplate`
// (e.g. synthesized via `ge::compile_gaudi2_mme_descriptor`) with per-slot A/C buffers and a safe
// pinned fallback B address (`fallback_expert0_va`), then scans & validates it into `WaveMmeEcbPlan`.
//
// RMW BF16 ADD invariant: if `rmw_bf16_add == true` on any slot `s >= 1`, slot 0 MUST have
// `rmw_bf16_add == false` (overwrite initializer), and runtime `expert_ids` MUST compact active
// experts contiguously from slot 0 (verify via `validate_wave_expert_ids_for_rmw()`).
struct WaveMmeSlotBuffers {
    uint64_t addr_a        = 0ULL;
    uint64_t addr_c        = 0ULL;
    uint64_t addr_cout1    = 0ULL;
    bool     rmw_bf16_add  = false;
    bool     dual_out_03ff = false;
};

// Fail-closed runtime assertion for RMW BF16 ADD wave compaction:
// When `rmw_bf16_add_enabled == true`, active experts (`0 <= eid < num_experts`) MUST be
// compacted contiguously starting from slot 0 with zero `-1` / OOB holes preceding an active
// slot (so slot 0 ALWAYS executes as overwrite before any slot `s >= 1` RMW-accumulates).
[[nodiscard]] inline bool validate_wave_expert_ids_for_rmw(
    const int32_t* expert_ids,
    uint32_t num_slots,
    uint32_t num_experts,
    bool rmw_bf16_add_enabled,
    std::string* err = nullptr) {
    if (!expert_ids || num_slots == 0u || num_experts == 0u) {
        if (err) *err = "validate_wave_expert_ids_for_rmw: null or zero dimension";
        return false;
    }
    if (!rmw_bf16_add_enabled) {
        return true;
    }
    bool saw_inactive = false;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        const int32_t eid = expert_ids[s];
        const bool is_active = (eid >= 0 && static_cast<uint32_t>(eid) < num_experts);
        if (!is_active) {
            saw_inactive = true;
        } else if (saw_inactive) {
            if (err) {
                *err = "validate_wave_expert_ids_for_rmw: active expert at slot " +
                       std::to_string(s) +
                       " follows inactive/NULL_DESC slot while rmw_bf16_add is enabled "
                       "(active experts must be compacted from slot 0)";
            }
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool build_wave_mme_ecb_image(
    const ::ge::MmeDescriptorTemplate& tmpl,
    const std::vector<WaveMmeSlotBuffers>& slot_bufs,
    uint64_t fallback_expert0_va,
    const ::banz_moe_mme::BatchedMmeBuildOpts& build_opts,
    std::vector<uint8_t>& out_ecb_image,
    WaveMmeEcbPlan& out_plan,
    std::string* err = nullptr) {
    if (slot_bufs.empty() || slot_bufs.size() > kMaxWaveSlots) {
        if (err) *err = "build_wave_mme_ecb_image: slot_bufs count out of range [1, 256]";
        return false;
    }
    if (fallback_expert0_va == 0ULL) {
        if (err) *err = "build_wave_mme_ecb_image: fallback_expert0_va must be non-zero";
        return false;
    }
    if (slot_bufs[0].rmw_bf16_add) {
        if (err) {
            *err = "build_wave_mme_ecb_image: slot 0 must have rmw_bf16_add=false (overwrite) "
                   "so compacted active experts initialize addr_c cleanly";
        }
        return false;
    }

    bool any_rmw_enabled = false;
    std::vector<::banz_moe_mme::MmeOpItem> ops;
    ops.reserve(slot_bufs.size());
    for (size_t s = 0u; s < slot_bufs.size(); ++s) {
        if (slot_bufs[s].addr_a == 0ULL || slot_bufs[s].addr_c == 0ULL) {
            if (err) *err = "build_wave_mme_ecb_image: zero addr_a or addr_c at slot " + std::to_string(s);
            return false;
        }
        if (slot_bufs[s].rmw_bf16_add) {
            any_rmw_enabled = true;
        }
        ::banz_moe_mme::MmeOpItem item{};
        item.tmpl          = &tmpl;
        item.addr_a        = slot_bufs[s].addr_a;
        item.addr_b        = fallback_expert0_va;
        item.addr_c        = slot_bufs[s].addr_c;
        item.addr_cout1    = slot_bufs[s].addr_cout1;
        item.rmw_bf16_add  = slot_bufs[s].rmw_bf16_add;
        item.dual_out_03ff = slot_bufs[s].dual_out_03ff;
        ops.push_back(item);
    }

    uint32_t dyn_off = 0u;
    uint32_t stat_off = 0u;
    uint16_t eng_off_chunks = 0u;
    bool single_static = true;
    if (!::banz_moe_mme::build_batched_mme_static_image(
            ops, build_opts, out_ecb_image, dyn_off, stat_off, eng_off_chunks, single_static, err)) {
        return false;
    }

    // Collect exact per-activation `delta_b` from template (zero for native MME; may be non-zero for Synapse dumps).
    std::array<std::vector<int64_t>, kGaudi2MmeEnginePairs> deltas;
    if (!tmpl.descs.empty()) {
        for (const auto& ed : tmpl.descs) {
            if (ed.engine_id < kGaudi2MmeEnginePairs) {
                deltas[ed.engine_id].push_back(tmpl.delta_b + ed.delta_b);
            }
        }
    } else {
        deltas[0].push_back(tmpl.delta_b);
        deltas[1].push_back(tmpl.delta_b);
    }
    const bool has_both = !deltas[0].empty() && !deltas[1].empty();

    if (!scan_mme_ecb_wave(out_ecb_image, dyn_off, stat_off, eng_off_chunks,
                           static_cast<uint32_t>(slot_bufs.size()), out_plan, err,
                           kGaudi2MmeEnginePairs, has_both, &deltas)) {
        return false;
    }
    out_plan.single_static        = single_static;
    out_plan.rmw_bf16_add_enabled = any_rmw_enabled;
    return true;
}

// ============================================================================
// 4. TPC Launch & ChainOpSpec Builders (`banz_patch_mme_ecb.o`)
// ============================================================================

struct WavePatchLaunchConfig {
    uint64_t kernel_text_hbm_va = 0ULL;
    uint64_t kernel_code_hash   = 0ULL;
    bool     small_vlm          = false; // MUST be false for LUT-free `banz_patch_mme_ecb.o` (meta4=0x00)

    uint64_t expert_ids_va      = 0ULL;  // INT32  [num_slots]
    uint64_t expert_addr_tbl_va = 0ULL;  // UINT32 [2, num_experts]
    uint64_t patch_records_va   = 0ULL;  // UINT32 [8, num_patches]
    uint64_t ecb_buf_va         = 0ULL;  // UINT32 [ecb_num_dwords]

    uint32_t num_patches        = 0u;
    uint32_t num_slots          = 0u;
    uint32_t num_experts        = 0u;
    uint32_t ecb_num_dwords     = 0u;

    // 0 = auto-select min(24u, num_patches) TPCs so all available TPCs patch in parallel.
    uint32_t num_tpcs           = 0u;

    ::ge::ChainBarrierMode wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
    bool                   signal_after = true;
    uint8_t                chain_flags  = 0u;
    uint8_t                tpc_start_engine = 0u;
};

[[nodiscard]] inline bool build_patch_mme_ecb_tpc_params(
    const WavePatchLaunchConfig& cfg,
    ::ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    out = ::ge::TpcLaunchParams{};
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (cfg.kernel_text_hbm_va == 0ULL) return fail("build_patch_mme_ecb_tpc_params: zero kernel_text_hbm_va");
    if (cfg.small_vlm) return fail("build_patch_mme_ecb_tpc_params: banz_patch_mme_ecb.o is LUT-free (small_vlm must be false)");
    if (cfg.expert_ids_va == 0ULL || cfg.expert_addr_tbl_va == 0ULL ||
        cfg.patch_records_va == 0ULL || cfg.ecb_buf_va == 0ULL) {
        return fail("build_patch_mme_ecb_tpc_params: null tensor VA");
    }
    if ((cfg.expert_ids_va & 3ULL) != 0ULL || (cfg.expert_addr_tbl_va & 3ULL) != 0ULL ||
        (cfg.patch_records_va & 3ULL) != 0ULL || (cfg.ecb_buf_va & 3ULL) != 0ULL) {
        return fail("build_patch_mme_ecb_tpc_params: tensor VAs must be 4B-aligned");
    }
    if (cfg.num_patches == 0u || cfg.num_slots == 0u ||
        cfg.num_experts == 0u || cfg.ecb_num_dwords == 0u) {
        return fail("build_patch_mme_ecb_tpc_params: zero dimension");
    }
    if (cfg.num_patches > 0x7FFFFFFFu || cfg.num_slots > 0x7FFFFFFFu ||
        cfg.num_experts > 0x7FFFFFFFu || cfg.ecb_num_dwords > 0x7FFFFFFFu) {
        return fail("build_patch_mme_ecb_tpc_params: dimension exceeds INT32_MAX");
    }

    uint32_t tpcs = cfg.num_tpcs;
    if (tpcs == 0u) {
        tpcs = std::min<uint32_t>(24u, cfg.num_patches);
    }
    tpcs = std::clamp<uint32_t>(tpcs, 1u, 24u);
    tpcs = std::min<uint32_t>(tpcs, cfg.num_patches);
    const uint32_t box0 = (cfg.num_patches + tpcs - 1u) / tpcs;

    out.kernel_text_hbm_va = cfg.kernel_text_hbm_va;
    out.code_hash          = cfg.kernel_code_hash;
    out.small_vlm          = false;

    // 4 tensors matching `banz_patch_mme_ecb.c` ABI exactly.
    // Keep L0 caching enabled (`bypass_l0_cache = false`) on read-only input tables (`expert_ids`,
    // `expert_addr_tbl`, `patch_records`) while preserving L0CD bypass (`bypass_l0_cache = true`)
    // alongside `SW_L0CS` uncached stores on in-place-patched `ecb_buf` for HBM coherence.
    out.tensors.resize(4u);
    out.tensors[0] = ::ge::make_tpc_tensor_2d(cfg.expert_ids_va,      ::ge::kTpcDtInt32,  cfg.num_slots,           1u,              /*bypass_l0_cache=*/false);
    out.tensors[1] = ::ge::make_tpc_tensor_2d(cfg.expert_addr_tbl_va, ::ge::kTpcDtUint32, 2u,                      cfg.num_experts, /*bypass_l0_cache=*/false);
    out.tensors[2] = ::ge::make_tpc_tensor_2d(cfg.patch_records_va,   ::ge::kTpcDtUint32, kPatchRecordDwords,      cfg.num_patches, /*bypass_l0_cache=*/false);
    out.tensors[3] = ::ge::make_tpc_tensor_2d(cfg.ecb_buf_va,         ::ge::kTpcDtUint32, cfg.ecb_num_dwords,      1u,              /*bypass_l0_cache=*/true);

    // 4 SRFs matching `banz_patch_mme_ecb.c` main(...) signature exactly.
    out.srfs = {
        cfg.num_patches,
        cfg.num_slots,
        cfg.num_experts,
        cfg.ecb_num_dwords,
    };

    // Gaudi 2 TPC index space: `grid_size[0]` is the total element extent (`num_patches`),
    // while `box_size[0]` is elements per TPC box (`ceil(num_patches / tpcs)`), yielding
    // `ceil(grid_size[0] / box_size[0]) == tpcs` boxes covering all `0..num_patches-1` slots!
    out.base_cord[0] = 0u;
    out.grid_size[0] = cfg.num_patches;
    out.box_size[0]  = box0;
    for (int d = 1; d < 5; ++d) {
        out.base_cord[d] = 0u;
        out.grid_size[d] = 1u;
        out.box_size[d]  = 1u;
    }
    return true;
}

// First-class dispatch mode for on-card dynamic Wave MME FP8 MoE:
//   - `kSeparateCcbDispatch`: Legacy 2-CCB-per-wave path (patch CCB -> wait -> MME wave CCB).
//   - `kSingleCcbSchedFence`: Path A zero-firmware single-CCB path (`DISPATCH_TPC` -> `sm=1`
//     monitor `MON_EXP_FENCE_UPDATE` -> `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT(63, 1)` -> `DISPATCH_MME`)
//     supporting both single-wave and full 40L/42L multi-layer chains inside ONE `compute0` CCB!
enum class WaveMmeDispatchMode : uint8_t {
    kSeparateCcbDispatch = 0u,
    kSingleCcbSchedFence = 1u,
};

// Scheduler-ARC-level barrier discipline between `banz_patch_mme_ecb` (TPC) and
// `DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme)` (P1-7).
// NOTE: `ALLOC_BARRIER_V2` + `DISPATCH_BARRIER` are non-blocking on Scheduler ARC; prefer
// `kSingleCcbSchedFence` (true Scheduler ARC suspension via `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT`)
// or `kSeparateCcbDispatch`. `kSchedArcAllocBarrierV2` is retained for backwards compatibility.
enum class WaveMmeDispatchBarrier : uint8_t {
    kNoneUnsafe               = 0u, // UNSAFE: MME QMAN CP may prefetch pre-patch ECB bytes!
    kSchedArcAllocBarrierV2   = 1u, // Legacy enum value (NOTE: non-blocking on Scheduler ARC; use kSingleCcbSchedFence!)
    kSeparateCcbDispatch      = 2u, // Safe: TPC patcher completes in prior CCB before MME CCB submit
    kSingleCcbSchedFence      = 3u, // Safe (Path A): sm=1 MON -> sched_dccm_mq + SCHED_COMPUTE_ARC_CMD_FENCE_WAIT
};

[[nodiscard]] inline bool validate_patch_mme_dispatch_barrier(
    const ::ge::ChainOpSpec& patch_op,
    WaveMmeDispatchBarrier barrier_before_mme_dispatch,
    std::string* err = nullptr) {
    if (patch_op.engine_group != ::ge::kScalGroupTpc) {
        if (err) *err = "validate_patch_mme_dispatch_barrier: patch_op must target kScalGroupTpc";
        return false;
    }
    if (!patch_op.signal_after) {
        if (err) {
            *err = "validate_patch_mme_dispatch_barrier: patch_op.signal_after must be true "
                   "so Scheduler-ARC ALLOC_BARRIER_V2 / DISPATCH_BARRIER observes TPC patch completion";
        }
        return false;
    }
    // [internal W16 P2-2] Reject BOTH kNoneUnsafe AND kSchedArcAllocBarrierV2 (non-blocking on Scheduler ARC).
    if (barrier_before_mme_dispatch != WaveMmeDispatchBarrier::kSeparateCcbDispatch &&
        barrier_before_mme_dispatch != WaveMmeDispatchBarrier::kSingleCcbSchedFence) {
        if (err) {
            *err = "validate_patch_mme_dispatch_barrier: blocking Scheduler-ARC barrier "
                   "(kSingleCcbSchedFence or kSeparateCcbDispatch) is REQUIRED between "
                   "banz_patch_mme_ecb and DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme); "
                   "kNoneUnsafe and non-blocking kSchedArcAllocBarrierV2 are rejected";
        }
        return false;
    }
    return true;
}

[[nodiscard]] inline bool build_patch_mme_ecb_op(
    const WavePatchLaunchConfig& cfg,
    ::ge::ChainOpSpec& out_op,
    std::string* err = nullptr) {
    out_op = ::ge::ChainOpSpec{};
    if (!cfg.signal_after) {
        if (err) {
            *err = "build_patch_mme_ecb_op: signal_after must be true to satisfy Scheduler-ARC "
                   "ALLOC_BARRIER_V2 + DISPATCH_BARRIER ordering before MME ECB dispatch";
        }
        return false;
    }
    out_op.engine_group     = ::ge::kScalGroupTpc;
    out_op.wait_before      = cfg.wait_before;
    out_op.signal_after     = cfg.signal_after;
    out_op.tpc_start_engine = cfg.tpc_start_engine;
    out_op.flags            = cfg.chain_flags;
    return build_patch_mme_ecb_tpc_params(cfg, out_op.tpc, err);
}

// Builds `WaveMmePatchRecord` entries for patching per-expert FP8 block-scale 64-bit base
// addresses into either a flat HBM pointer table (`slot_scale_va[U]`, stride=2 dwords) OR
// a TPC ECB tensor descriptor stream (custom stride/offsets, `off_ctrl_dw = kPatchSkipOffset`).
[[nodiscard]] inline bool build_scale_addr_patch_records(
    uint32_t num_slots,
    uint32_t base_dst_dw_offset,
    uint32_t dst_stride_dwords,
    std::vector<WaveMmePatchRecord>& out_records,
    std::string* err = nullptr,
    int64_t scale_delta_bytes = 0) {
    out_records.clear();
    if (num_slots == 0u || num_slots > kMaxWaveSlots) {
        if (err) *err = "build_scale_addr_patch_records: num_slots out of range [1, 256]";
        return false;
    }
    if (dst_stride_dwords < 2u) {
        if (err) *err = "build_scale_addr_patch_records: dst_stride_dwords must be >= 2";
        return false;
    }
    const uint64_t max_off = static_cast<uint64_t>(base_dst_dw_offset) +
                             static_cast<uint64_t>(num_slots - 1u) * dst_stride_dwords + 1ULL;
    if (max_off >= static_cast<uint64_t>(kPatchSkipOffset)) {
        if (err) *err = "build_scale_addr_patch_records: destination dword offset overflow";
        return false;
    }
    const uint64_t d_u64 = static_cast<uint64_t>(scale_delta_bytes);
    out_records.reserve(num_slots);
    for (uint32_t s = 0u; s < num_slots; ++s) {
        const uint32_t off_lo = base_dst_dw_offset + s * dst_stride_dwords;
        WaveMmePatchRecord r{};
        r.slot_idx       = s;
        r.off_b_lo_dw    = off_lo;
        r.off_b_hi_dw    = off_lo + 1u;
        r.off_ctrl_dw    = kPatchSkipOffset; // Pure 64-bit scale address patch (no MME CMD word)
        r.active_ctrl_dw = 0u;
        r.null_ctrl_dw   = 0u;
        r.delta_b_lo     = static_cast<uint32_t>(d_u64 & 0xFFFFFFFFULL);
        r.delta_b_hi     = static_cast<uint32_t>(d_u64 >> 32);
        out_records.push_back(r);
    }
    return true;
}

// Companion ChainOpSpec for patching per-expert FP8 block-scale addresses in parallel with
// MME ECB patching (sets `kChainOpSameGroupAsPrev` so both TPC patch ops execute concurrently!).
[[nodiscard]] inline bool build_patch_scale_addrs_op(
    const WavePatchLaunchConfig& base_cfg,
    uint64_t scale_addr_tbl_va,
    uint64_t scale_patch_records_va,
    uint64_t dst_scale_buf_va,
    uint32_t num_scale_patches,
    uint32_t dst_scale_num_dwords,
    ::ge::ChainOpSpec& out_op,
    std::string* err = nullptr) {
    WavePatchLaunchConfig sc_cfg = base_cfg;
    sc_cfg.expert_addr_tbl_va = scale_addr_tbl_va;
    sc_cfg.patch_records_va   = scale_patch_records_va;
    sc_cfg.ecb_buf_va         = dst_scale_buf_va;
    sc_cfg.num_patches        = num_scale_patches;
    sc_cfg.ecb_num_dwords     = dst_scale_num_dwords;
    sc_cfg.chain_flags       |= ::ge::kChainOpSameGroupAsPrev;
    return build_patch_mme_ecb_op(sc_cfg, out_op, err);
}

// ============================================================================
// 5. Bit-Exact CPU Emulator of `tpc_kernels/banz_patch_mme_ecb.c`
// ============================================================================

inline void emulate_patch_mme_ecb_cpu(
    const int32_t* expert_ids,
    uint32_t num_slots,
    const uint32_t* expert_addr_tbl_lo_hi,
    uint32_t num_experts,
    const WaveMmePatchRecord* patch_records,
    uint32_t num_patches,
    uint8_t* ecb_buf_bytes,
    uint32_t ecb_num_dwords) noexcept {
    if (!expert_ids || !expert_addr_tbl_lo_hi || !patch_records || !ecb_buf_bytes) return;
    if (num_patches == 0u || num_slots == 0u || num_experts == 0u || ecb_num_dwords == 0u) return;

    for (uint32_t p = 0u; p < num_patches; ++p) {
        const WaveMmePatchRecord& rec = patch_records[p];
        int32_t eid = -1;
        if (rec.slot_idx < num_slots) {
            eid = expert_ids[rec.slot_idx];
        }

        if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) {
            if (rec.off_b_lo_dw < ecb_num_dwords && rec.off_b_hi_dw < ecb_num_dwords) {
                const uint32_t base_lo = expert_addr_tbl_lo_hi[static_cast<size_t>(eid) * 2u + 0u];
                const uint32_t base_hi = expert_addr_tbl_lo_hi[static_cast<size_t>(eid) * 2u + 1u];
                const uint32_t eff_lo  = base_lo + rec.delta_b_lo;
                const uint32_t carry   = (eff_lo < base_lo) ? 1u : 0u;
                const uint32_t eff_hi  = base_hi + rec.delta_b_hi + carry;
                detail::write_u32_le(ecb_buf_bytes + static_cast<size_t>(rec.off_b_lo_dw) * 4u, eff_lo);
                detail::write_u32_le(ecb_buf_bytes + static_cast<size_t>(rec.off_b_hi_dw) * 4u, eff_hi);
            }
            if (rec.off_ctrl_dw < ecb_num_dwords) {
                detail::write_u32_le(ecb_buf_bytes + static_cast<size_t>(rec.off_ctrl_dw) * 4u, rec.active_ctrl_dw);
            }
        } else {
            if (rec.off_ctrl_dw < ecb_num_dwords) {
                detail::write_u32_le(ecb_buf_bytes + static_cast<size_t>(rec.off_ctrl_dw) * 4u, rec.null_ctrl_dw);
            }
        }
    }
}

// ============================================================================
// 6. Theoretical vs Measured Wave MME FP8 MoE Timing Model
// ============================================================================

struct WaveMoeModelSpec {
    const char* name              = "custom";
    uint32_t    hidden_size       = 2048u; // H
    uint32_t    expert_inter_size = 512u;  // EF (per TP shard)
    uint32_t    num_experts       = 256u;  // E
    uint32_t    top_k             = 8u;    // K
    uint32_t    num_moe_layers    = 40u;   // L
    uint32_t    fp8_block_size    = 128u;  // Block-128 FP32 scales

    static constexpr WaveMoeModelSpec qwen4_35b_tp1() noexcept {
        return WaveMoeModelSpec{"Qwen4-35B-A3B-TP1", 2048u, 512u, 256u, 8u, 40u, 128u};
    }
    static constexpr WaveMoeModelSpec glm53_flash_tp4() noexcept {
        return WaveMoeModelSpec{"GLM-5.3-Flash-TP4", 4096u, 512u, 288u, 8u, 42u, 128u};
    }

    // Bytes per single expert across gate_up (2*EF*H) + down (EF*H) in FP8_143 + FP32 block scales.
    [[nodiscard]] constexpr uint64_t expert_gate_up_bytes() const noexcept {
        return 2ULL * expert_inter_size * hidden_size;
    }
    [[nodiscard]] constexpr uint64_t expert_down_bytes() const noexcept {
        return 1ULL * expert_inter_size * hidden_size;
    }
    [[nodiscard]] constexpr uint64_t expert_scale_bytes() const noexcept {
        const uint64_t blk = (fp8_block_size > 0u) ? fp8_block_size : 128u;
        const uint64_t gu_sc = ((2ULL * expert_inter_size + blk - 1u) / blk) *
                               ((hidden_size + blk - 1u) / blk) * 4ULL;
        const uint64_t dn_sc = ((hidden_size + blk - 1u) / blk) *
                               ((expert_inter_size + blk - 1u) / blk) * 4ULL;
        return gu_sc + dn_sc;
    }
    [[nodiscard]] constexpr uint64_t expert_total_bytes() const noexcept {
        return expert_gate_up_bytes() + expert_down_bytes() + expert_scale_bytes();
    }
};

struct WaveHardwareSpec {
    double hbm_bw_gbps          = 2450.0; // Gaudi 2 HBM2E aggregate bandwidth (GB/s)
    double mme_fp8_tflops       = 865.0;  // Gaudi 2 peak FP8 MME throughput (TFLOPS)
    double tpc_ecb_patch_us     = 1.20;   // On-card `banz_patch_mme_ecb.o` + SOB fence per wave
    double null_desc_skip_us    = 0.04;   // Hardware `NULL_DESC` skip cost per empty slot
    double swiglu_pack_us       = 8.50;   // Route/pack + SwiGLU + scatter TPC overhead per layer
    double host_roundtrip_us    = 45.0;   // Legacy host-CPU ECB rebuild + PDMA H2D per projection
};

struct WaveLayerEstimate {
    uint32_t batch_tokens           = 1u;
    uint32_t wave_slots             = 8u;
    double   expected_active_experts = 8.0;
    double   expected_skipped_slots = 0.0;
    uint64_t active_weight_bytes    = 0ULL;
    double   active_tflops          = 0.0;
    double   hbm_floor_us           = 0.0;
    double   compute_floor_us       = 0.0;
    double   patch_overhead_us      = 0.0;
    double   null_skip_overhead_us  = 0.0;
    double   total_layer_us         = 0.0;
    double   legacy_host_layer_us   = 0.0;
    double   host_bypass_saved_us   = 0.0;
};

struct WaveTimingComparison {
    double theoretical_layer_us  = 0.0;
    double measured_layer_us     = 0.0;
    double theoretical_model_ms  = 0.0;
    double measured_model_ms     = 0.0;
    double achieved_hbm_gbps     = 0.0;
    double achieved_tflops       = 0.0;
    double hbm_efficiency_pct    = 0.0;
    double model_efficiency_pct  = 0.0;
    double speedup_vs_legacy_host = 0.0;
};

class WaveMmeMoeTimingModel {
public:
    explicit WaveMmeMoeTimingModel(WaveMoeModelSpec model,
                                   WaveHardwareSpec hw = {}) noexcept
        : model_(model), hw_(hw) {}

    // Exact coupon-collector expected unique active experts for batch `B` tokens choosing `K` of `E`.
    [[nodiscard]] double expected_unique_experts(uint32_t batch_tokens) const noexcept {
        if (batch_tokens == 0u || model_.num_experts == 0u || model_.top_k == 0u) return 0.0;
        const double E = static_cast<double>(model_.num_experts);
        const double K = std::min<double>(static_cast<double>(model_.top_k), E);
        const double p_miss_1 = std::max(0.0, 1.0 - K / E);
        return E * (1.0 - std::pow(p_miss_1, static_cast<double>(batch_tokens)));
    }

    // Estimates per-layer dynamic wave MME FP8 MoE latency for `batch_tokens` and `wave_slots` (`U`).
    [[nodiscard]] WaveLayerEstimate estimate_layer(uint32_t batch_tokens,
                                                   uint32_t wave_slots) const noexcept {
        WaveLayerEstimate est{};
        est.batch_tokens = batch_tokens;
        est.wave_slots   = wave_slots;
        if (batch_tokens == 0u || wave_slots == 0u) return est;

        const double exp_u = std::min<double>(expected_unique_experts(batch_tokens),
                                              static_cast<double>(wave_slots));
        est.expected_active_experts = exp_u;
        est.expected_skipped_slots  = std::max(0.0, static_cast<double>(wave_slots) - exp_u);

        est.active_weight_bytes = static_cast<uint64_t>(
            std::llround(exp_u * static_cast<double>(model_.expert_total_bytes())));

        // Total MoE FLOPs for `B * K` token-expert assignments:
        // gate_up: 2 * (B*K) * H * (2*EF) + down: 2 * (B*K) * EF * H = 6 * B * K * H * EF FLOPs.
        const double flops = 6.0 * static_cast<double>(batch_tokens) *
                             static_cast<double>(model_.top_k) *
                             static_cast<double>(model_.hidden_size) *
                             static_cast<double>(model_.expert_inter_size);
        est.active_tflops = flops / 1.0e12;

        // 1e9 B/s = 1 GB/s -> bytes / (GB/s * 1e3) = microseconds.
        est.hbm_floor_us     = (hw_.hbm_bw_gbps > 0.0)
                                   ? (static_cast<double>(est.active_weight_bytes) / (hw_.hbm_bw_gbps * 1.0e3))
                                   : 0.0;
        est.compute_floor_us = (hw_.mme_fp8_tflops > 0.0)
                                   ? (flops / (hw_.mme_fp8_tflops * 1.0e6))
                                   : 0.0;
        const double mme_core_us = std::max(est.hbm_floor_us, est.compute_floor_us);

        // Two waves per layer: gate_up wave + down wave.
        est.patch_overhead_us     = 2.0 * hw_.tpc_ecb_patch_us;
        est.null_skip_overhead_us = 2.0 * est.expected_skipped_slots * hw_.null_desc_skip_us;
        est.total_layer_us        = mme_core_us + est.patch_overhead_us +
                                    est.null_skip_overhead_us + hw_.swiglu_pack_us;
        est.legacy_host_layer_us  = mme_core_us + 2.0 * hw_.host_roundtrip_us + hw_.swiglu_pack_us;
        est.host_bypass_saved_us  = std::max(0.0, est.legacy_host_layer_us - est.total_layer_us);
        return est;
    }

    [[nodiscard]] double estimate_model_moe_ms(uint32_t batch_tokens,
                                               uint32_t wave_slots) const noexcept {
        const WaveLayerEstimate le = estimate_layer(batch_tokens, wave_slots);
        return (le.total_layer_us * static_cast<double>(model_.num_moe_layers)) / 1000.0;
    }

    [[nodiscard]] WaveTimingComparison compare_measured(uint32_t batch_tokens,
                                                        uint32_t wave_slots,
                                                        double measured_layer_us) const noexcept {
        const WaveLayerEstimate le = estimate_layer(batch_tokens, wave_slots);
        WaveTimingComparison c{};
        c.theoretical_layer_us = le.total_layer_us;
        c.measured_layer_us    = measured_layer_us;
        c.theoretical_model_ms = (le.total_layer_us * static_cast<double>(model_.num_moe_layers)) / 1000.0;
        c.measured_model_ms    = (measured_layer_us * static_cast<double>(model_.num_moe_layers)) / 1000.0;
        if (measured_layer_us > 0.0) {
            c.achieved_hbm_gbps     = static_cast<double>(le.active_weight_bytes) / (measured_layer_us * 1.0e3);
            c.achieved_tflops       = (le.active_tflops * 1.0e6) / measured_layer_us;
            c.hbm_efficiency_pct    = (hw_.hbm_bw_gbps > 0.0)
                                          ? (100.0 * c.achieved_hbm_gbps / hw_.hbm_bw_gbps)
                                          : 0.0;
            c.model_efficiency_pct  = 100.0 * le.total_layer_us / measured_layer_us;
            c.speedup_vs_legacy_host = le.legacy_host_layer_us / measured_layer_us;
        }
        return c;
    }

    [[nodiscard]] const WaveMoeModelSpec& model() const noexcept { return model_; }
    [[nodiscard]] const WaveHardwareSpec& hw() const noexcept { return hw_; }

private:
    WaveMoeModelSpec model_{};
    WaveHardwareSpec hw_{};
};

// ============================================================================
// 7. Path A: Zero-Firmware Single-CCB Wave MME (`kSingleCcbSchedFence`)
//    (`DISPATCH_TPC` -> `sm=1` MON_ARM -> `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT` -> `DISPATCH_MME`)
// ============================================================================

inline constexpr uint64_t kSmMonPayAddrLOff           = 0x08000ULL;
inline constexpr uint64_t kSmMonPayAddrHOff           = 0x0A000ULL;
inline constexpr uint64_t kSmMonPayDataOff            = 0x0C000ULL;
inline constexpr uint64_t kSmMonArmOff                = 0x0E000ULL;
inline constexpr uint64_t kSmMonConfigOff             = 0x10000ULL;
// [internal W16 P1-2] Disjoint from `CrossStreamSobHandle` (`kChainFenceId = 63`) so dual-stream
// SOB probes and Path A Wave MME can NEVER cross-credit each other on a shared Scheduler ARC!
inline constexpr uint8_t  kDefaultWaveFenceId         = 62u;
static_assert(kDefaultWaveFenceId != static_cast<uint8_t>(::ge::kChainFenceId),
              "Wave MME fence_id must be disjoint from CrossStreamSobHandle kChainFenceId (63)");
// [internal W17 P2-1] Dedicated `compute1` embedded Path A fence_id=61, strictly disjoint from BOTH
// `compute0` standalone Path A (`kDefaultWaveFenceId = 62`) AND `CrossStreamSobHandle` (`kChainFenceId = 63`).
inline constexpr uint8_t  kEmbeddedCompute1WaveFenceId = 61u;
static_assert(kEmbeddedCompute1WaveFenceId != kDefaultWaveFenceId &&
              kEmbeddedCompute1WaveFenceId != static_cast<uint8_t>(::ge::kChainFenceId),
              "Embedded compute1 Wave MME fence_id (61) must be disjoint from compute0 (62) and kChainFenceId (63)");
inline constexpr uint16_t kMaxGaudi2SobValue          = 32767u; // 15-bit Gaudi 2 SOB max
inline constexpr uint16_t kMaxSafeWaveSobTarget       = 30000u; // Auto-reset threshold below 32767
inline constexpr uint32_t kWaveFencePchainTopSobs     = 6u;     // PreparedChain top reserved SOBs
inline constexpr uint32_t kWaveFencePchainTopMons     = 26u;    // PreparedChain top reserved monitors
inline constexpr uint32_t kDefaultWaveFenceSlotOffset = 4u;     // Disjoint from compute1 slot 0..3 & PreparedChain top
// [Wave 17 Embedded Path A] Dedicated `compute1` sm=1 SOB/MON slot strictly disjoint from:
//   - Slots 0..3:  CrossStreamSobHandle (fence_id=63)
//   - Slot  4:     compute0 standalone WaveSchedFenceHandle (kDefaultWaveFenceSlotOffset)
//   - Slots 5..11: 5-EDMA SRAM prefetch SOBs (5..8) and MONs (5..11)
//   - Top slots:   PreparedChain reserved top 6 SOBs / 26 MONs
inline constexpr uint32_t kEmbeddedCompute1WaveFenceSlotOffset = 12u;
static_assert(kEmbeddedCompute1WaveFenceSlotOffset > kDefaultWaveFenceSlotOffset + 7u,
              "Embedded compute1 wave fence slot must sit strictly above slots 0..11 (CrossStream + compute0 + 5-EDMA)");
inline constexpr uint32_t kForbiddenLongMonWaSobLbw   = 0xFC107FE0u;
inline constexpr uint32_t kDefaultCompute0MaxCcbBytes = 65280u; // 65536 - 256 submission alignment headroom

namespace sched_fence_detail {

struct StreamInfoAbi {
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

struct SoPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

struct ControlCoreInfoV2Abi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    dccm_message_queue_address;
    unsigned    hdCore;
};

inline bool is_hcl_loaded_in_process() noexcept {
#if defined(__unix__)
    const char* override_env = std::getenv("BANZ_ALLOW_PCHAIN_WITH_HCL");
    if (override_env && std::strcmp(override_env, "1") == 0) return false;
    static constexpr const char* kLibs[] = {
        "libhcl.so", "/usr/lib/habanalabs/libhcl.so",
        "libhccl.so", "/usr/lib/habanalabs/libhccl.so",
    };
    for (const char* lib : kLibs) {
        void* h = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
        if (h) {
            dlclose(h);
            return true;
        }
    }
    (void)dlerror();
#endif
    return false;
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

} // namespace sched_fence_detail

// Wire-compatible counterpart to `banz::spec::CrossStreamSobHandle` targeting `compute0`'s
// Scheduler ARC DCCM message queue via `sm=1` hardware SOB + monitor + `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT`.
struct WaveSchedFenceHandle {
    bool     ready            = false;
    uint32_t sm_index         = 1u;
    uint64_t sm_base_addr     = 0ULL;
    uint16_t sob_id           = 0u;
    uint16_t mon_id           = 0u;
    uint64_t sched_dccm_mq    = 0ULL;
    uint8_t  fence_id         = kDefaultWaveFenceId; // 62 (disjoint from kChainFenceId=63)
    void*    scheduler_handle = nullptr;             // [internal W16 P1-2] Bound stream scheduler identity

    // Zero-overhead converter from `banz::spec::CrossStreamSobHandle` (or any structurally identical handle).
    template <typename CrossHandleT>
    [[nodiscard]] static WaveSchedFenceHandle from_cross_stream_handle(const CrossHandleT& h) noexcept {
        WaveSchedFenceHandle out{};
        out.ready         = h.ready;
        out.sm_index      = h.sm_index;
        out.sm_base_addr  = h.sm_base_addr;
        out.sob_id        = h.sob_id;
        out.mon_id        = h.mon_id;
        out.sched_dccm_mq = h.sched_dccm_mq;
        out.fence_id      = h.fence_id;
        return out;
    }

    [[nodiscard]] uint64_t sob_addr64() const noexcept {
        return sm_base_addr + 4ULL * static_cast<uint64_t>(sob_id);
    }

    [[nodiscard]] uint32_t sob_lbu_addr() const noexcept {
        return static_cast<uint32_t>(sob_addr64() & 0xFFFFFFFFULL);
    }

    [[nodiscard]] uint32_t mon_reg_lbu_addr(uint64_t reg_off) const noexcept {
        return static_cast<uint32_t>((sm_base_addr + reg_off + 4ULL * static_cast<uint64_t>(mon_id)) & 0xFFFFFFFFULL);
    }

    [[nodiscard]] bool valid() const noexcept {
        if (!ready || sm_base_addr == 0ULL || sched_dccm_mq == 0ULL) return false;
        if (fence_id > 63u) return false;
        const uint32_t sob_lbu = sob_lbu_addr();
        if ((sob_lbu & 0xF0000000u) != 0xF0000000u || sob_lbu == kForbiddenLongMonWaSobLbw) return false;
        const uint32_t mon_lbu = mon_reg_lbu_addr(kSmMonArmOff);
        if ((mon_lbu & 0xF0000000u) != 0xF0000000u) return false;
        return true;
    }

    // Emits an atomic SOB increment (+delta) from Scheduler ARC CCB.
    void emit_signal(::ge::CommandStreamBuilder& ccb, uint16_t delta = 1u) const {
        ccb.emit_lbw_write(sob_lbu_addr(), ::ge::make_g2_sob_inc(delta));
    }

    // Resets `sob_patch` to 0 via LBW write (must be emitted ONLY when no producer TPC is in flight!).
    void emit_reset(::ge::CommandStreamBuilder& ccb) const {
        ccb.emit_lbw_write(sob_lbu_addr(), 0u);
    }

    // Bit-exact match to `CrossStreamSobHandle::emit_arm_and_fence_wait`:
    // Arms `sm=1` monitor (`sob_id >= target_val`, GREQ) writing `SchedMonExpFenceUpdate{opcode=0, fence_id}`
    // to `compute0`'s `sched_dccm_mq`, then suspends Scheduler ARC via `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT(fence_id, 1)`.
    void emit_arm_and_fence_wait(::ge::CommandStreamBuilder& ccb, uint16_t target_val) const {
        ::ge::SchedMonExpFenceUpdate upd{};
        upd.opcode   = 0u; // MON_EXP_FENCE_UPDATE
        upd.fence_id = fence_id & 0x3Fu;
        uint32_t pay_data = 0u;
        std::memcpy(&pay_data, &upd, sizeof(pay_data));

        const uint32_t mcfg = ::ge::make_g2_mon_config(sob_id, 0u, false, false, false);
        const uint32_t marm = ::ge::make_g2_mon_arm(sob_id, target_val, /*equal_mode=*/false);
        ccb.emit_lbw_write(mon_reg_lbu_addr(kSmMonPayAddrLOff),
                           static_cast<uint32_t>(sched_dccm_mq & 0xFFFFFFFFULL));
        ccb.emit_lbw_write(mon_reg_lbu_addr(kSmMonPayAddrHOff),
                           static_cast<uint32_t>(sched_dccm_mq >> 32));
        ccb.emit_lbw_write(mon_reg_lbu_addr(kSmMonPayDataOff), pay_data);
        ccb.emit_lbw_write(mon_reg_lbu_addr(kSmMonConfigOff),  mcfg);
        ccb.emit_lbw_write(mon_reg_lbu_addr(kSmMonArmOff),     marm);
        ccb.emit_fence_wait(fence_id, 1u);
    }
};

// [internal W16 P1-2] Allocates a disjoint `sm=1` SOB+monitor handle targeting the EXACT submitting
// SCAL stream (`stream_name`, e.g. `"compute0"` for Qwen4 or `"compute1"` for GLM-5.3).
// When `expected_sched_handle != nullptr`, asserts `si.scheduler_handle == expected_sched_handle`
// and fails closed (falling back to `kSeparateCcbDispatch`) on any mismatch.
// Also rejects `fence_id == kChainFenceId (63)` to prevent cross-crediting with `CrossStreamSobHandle`.
[[nodiscard]] inline bool init_stream_wave_fence_handle(
    ::ge::DirectScalCard& card,
    const char* stream_name,
    void* expected_sched_handle,
    WaveSchedFenceHandle& out,
    uint32_t slot_offset = kDefaultWaveFenceSlotOffset,
    uint8_t fence_id = kDefaultWaveFenceId,
    bool emit_initial_sob_reset = true,
    std::string* err = nullptr) {
    out = WaveSchedFenceHandle{};
    if (!card.is_open() || !card.scal_handle()) {
        if (err) *err = "init_stream_wave_fence_handle: DirectScalCard is not open";
        return false;
    }
    if (!stream_name || stream_name[0] == '\0') {
        if (err) *err = "init_stream_wave_fence_handle: stream_name must be non-empty";
        return false;
    }
    if (fence_id > 63u) {
        if (err) *err = "init_stream_wave_fence_handle: fence_id must be in [0, 63]";
        return false;
    }
    if (fence_id == static_cast<uint8_t>(::ge::kChainFenceId)) {
        if (err) {
            *err = "init_stream_wave_fence_handle: fence_id 63 is reserved for CrossStreamSobHandle; "
                   "use disjoint fence_id (default 62)";
        }
        return false;
    }
#if !defined(__unix__)
    (void)expected_sched_handle; (void)slot_offset; (void)emit_initial_sob_reset;
    if (err) *err = "init_stream_wave_fence_handle requires Linux libscal.so";
    return false;
#else
    if (sched_fence_detail::is_hcl_loaded_in_process()) {
        if (err) *err = "init_stream_wave_fence_handle: HCL loaded in-process; sm=1 pool blocked";
        return false;
    }
    ::ge::ScalApiTable api{};
    if (!::ge::load_scal_api(api, err)) return false;

    using FnGetByName  = int (*)(void*, const char*, void**);
    using FnStrmInfo   = int (*)(void*, sched_fence_detail::StreamInfoAbi*);
    using FnSoPoolInfo = int (*)(void*, sched_fence_detail::SoPoolInfoAbi*);
    using FnCoreInfoV2 = int (*)(void*, sched_fence_detail::ControlCoreInfoV2Abi*);

    auto fn_get_strm  = reinterpret_cast<FnGetByName>(api.scal_get_stream_handle_by_name);
    auto fn_strm_info = reinterpret_cast<FnStrmInfo>(api.scal_stream_get_info);
    auto fn_so_pool   = reinterpret_cast<FnGetByName>(api.scal_get_so_pool_handle_by_name);
    auto fn_so_info   = reinterpret_cast<FnSoPoolInfo>(api.scal_so_pool_get_info);
    auto fn_mon_pool  = reinterpret_cast<FnGetByName>(api.scal_get_so_monitor_handle_by_name);
    auto fn_mon_info  = reinterpret_cast<FnSoPoolInfo>(dlsym(api.handle, "scal_monitor_pool_get_info"));
    auto fn_core_info = reinterpret_cast<FnCoreInfoV2>(dlsym(api.handle, "scal_control_core_get_infoV2"));
    if (!fn_get_strm || !fn_strm_info || !fn_so_pool || !fn_so_info ||
        !fn_mon_pool || !fn_mon_info || !fn_core_info) {
        if (err) *err = "init_stream_wave_fence_handle: missing libscal.so stream/monitor/core symbols";
        return false;
    }

    void* scal = card.scal_handle();
    void* target_stream = nullptr;
    if (fn_get_strm(scal, stream_name, &target_stream) != 0 || !target_stream) {
        if (err) *err = std::string("init_stream_wave_fence_handle: scal_get_stream_handle_by_name(") + stream_name + ") failed";
        return false;
    }
    sched_fence_detail::StreamInfoAbi si{};
    if (fn_strm_info(target_stream, &si) != 0 || !si.scheduler_handle) {
        if (err) *err = std::string("init_stream_wave_fence_handle: scal_stream_get_info(") + stream_name + ") failed";
        return false;
    }
    if (expected_sched_handle != nullptr && si.scheduler_handle != expected_sched_handle) {
        if (err) {
            *err = std::string("init_stream_wave_fence_handle: scheduler_handle mismatch for stream ") + stream_name;
        }
        return false;
    }
    sched_fence_detail::ControlCoreInfoV2Abi cinfo{};
    if (fn_core_info(si.scheduler_handle, &cinfo) != 0 || cinfo.dccm_message_queue_address == 0ULL) {
        if (err) {
            *err = std::string("init_stream_wave_fence_handle: failed to query scheduler dccm_message_queue_address for ") + stream_name;
        }
        return false;
    }

    void* sp = nullptr;
    void* mp = nullptr;
    sched_fence_detail::SoPoolInfoAbi spi{};
    sched_fence_detail::SoPoolInfoAbi mpi{};
    if (fn_so_pool(scal, "network_gp_sos_2", &sp) != 0 || !sp ||
        fn_mon_pool(scal, "network_gp_monitors_2", &mp) != 0 || !mp ||
        fn_so_info(sp, &spi) != 0 || fn_mon_info(mp, &mpi) != 0 ||
        spi.smIndex != mpi.smIndex) {
        if (err) *err = "init_stream_wave_fence_handle: same-SM network_gp_*_2 pool unavailable";
        return false;
    }
    if (spi.size <= kWaveFencePchainTopSobs + slot_offset ||
        mpi.size <= kWaveFencePchainTopMons + slot_offset) {
        if (err) {
            *err = "init_stream_wave_fence_handle: slot_offset collides with PreparedChain reserved top SOBs/mons";
        }
        return false;
    }

    out.ready            = true;
    out.sm_index         = spi.smIndex;
    out.sm_base_addr     = (spi.smBaseAddr != 0ULL)
                               ? spi.smBaseAddr
                               : (0x1000007FFC100000ULL + static_cast<uint64_t>(spi.smIndex) * 0x200000ULL);
    out.sob_id           = static_cast<uint16_t>(spi.baseIdx + slot_offset);
    out.mon_id           = static_cast<uint16_t>(mpi.baseIdx + slot_offset);
    out.sched_dccm_mq    = cinfo.dccm_message_queue_address;
    out.fence_id         = fence_id;
    out.scheduler_handle = si.scheduler_handle;

    if (!out.valid()) {
        out = WaveSchedFenceHandle{};
        if (err) *err = "init_stream_wave_fence_handle: constructed handle failed validation";
        return false;
    }

    if (emit_initial_sob_reset) {
        ::ge::CommandStreamBuilder reset_ccb;
        reset_ccb.set_command_alignment(card.compute_cmd_align());
        const uint8_t all_grps[4] = {
            ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
        };
        reset_ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                        card.compute_barrier_target_all(),
                                        all_grps, 4u, /*alloc_so_set=*/true, /*rel_so_set=*/true, 1u);
        out.emit_reset(reset_ccb);
        reset_ccb.emit_dispatch_barrier(all_grps, 4u);
        reset_ccb.pad_to_256();
        if (reset_ccb.has_error()) {
            out = WaveSchedFenceHandle{};
            if (err) *err = "init_stream_wave_fence_handle: CommandStreamBuilder error during initial SOB reset";
            return false;
        }
        uint64_t tgt = 0ULL;
        if (!card.submit_compute_ccb(reset_ccb.bytes(), &tgt, nullptr, err) ||
            !card.wait_compute_cg(tgt, 2000.0, err)) {
            out = WaveSchedFenceHandle{};
            return false;
        }
    }
    return true;
#endif
}

// Convenience wrapper targeting `DirectScalCard`'s `compute0` stream.
[[nodiscard]] inline bool init_compute0_wave_fence_handle(
    ::ge::DirectScalCard& card,
    WaveSchedFenceHandle& out,
    uint32_t slot_offset = kDefaultWaveFenceSlotOffset,
    uint8_t fence_id = kDefaultWaveFenceId,
    bool emit_initial_sob_reset = true,
    std::string* err = nullptr) {
    return init_stream_wave_fence_handle(
        card, "compute0", nullptr, out, slot_offset, fence_id, emit_initial_sob_reset, err);
}

// Metadata for a built signaling TPC patcher Static ECB image (ready for `ScalPoolHelper::upload_image`).
struct WavePatchTpcEcbMeta {
    uint32_t dyn_off           = 0u;
    uint32_t stat_off          = 0u;
    uint16_t static_chunks     = 1u;
    uint16_t eng_offset_chunks = 0u;
    uint32_t image_bytes       = 0u;
    uint32_t active_tpcs       = 0u; // Exact count of TPCs that emit `sob_patch += 1` upon SW_L0CS completion
    uint32_t total_boxes       = 0u;
    uint32_t num_tpc_engines   = 24u;
    uint64_t signal_sob_addr64 = 0ULL;
    bool     single_static     = true;
    bool     single_dynamic    = true;
};

// Builds a standalone Dynamic+Static TPC ECB image for `banz_patch_mme_ecb.o` that signals
// `signal_sob_addr64 += 1` from EVERY active TPC via `QmanPacketMsgLong(eng_barrier=1, msg_barrier=1, swtc=1)`
// strictly AFTER `TPC_EXECUTE` retires and flushes all `SW_L0CS` uncached HBM writes!
// Idle TPCs (receiving 0 boxes) emit `QMAN_NOP(eb=0, mb=1, swtc=1)` and do NOT touch `sob_patch`.
[[nodiscard]] inline bool build_patch_mme_ecb_signaling_image(
    const ::ge::TpcLaunchParams& params,
    uint64_t signal_sob_addr64,
    uint32_t tpc_sink_sob_lbw,
    uint32_t num_tpc_engines,
    bool invalidate_icache,
    std::vector<uint8_t>& out_img,
    WavePatchTpcEcbMeta& out_meta,
    std::string* err = nullptr) {
    out_img.clear();
    out_meta = WavePatchTpcEcbMeta{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (params.kernel_text_hbm_va == 0ULL) {
        return fail("build_patch_mme_ecb_signaling_image: zero kernel_text_hbm_va");
    }
    if (params.tensors.empty() || params.tensors.size() > 16u) {
        return fail("build_patch_mme_ecb_signaling_image: invalid tensor count");
    }
    if (params.srfs.size() > 32u) {
        return fail("build_patch_mme_ecb_signaling_image: too many SRFs (>32)");
    }
    if (signal_sob_addr64 == 0ULL || (signal_sob_addr64 & 3ULL) != 0ULL) {
        return fail("build_patch_mme_ecb_signaling_image: signal_sob_addr64 must be non-zero and 4B-aligned");
    }
    const uint32_t sig_lbu = static_cast<uint32_t>(signal_sob_addr64 & 0xFFFFFFFFULL);
    if ((sig_lbu & 0xF0000000u) != 0xF0000000u || sig_lbu == kForbiddenLongMonWaSobLbw) {
        return fail("build_patch_mme_ecb_signaling_image: invalid signal_sob_addr64 LBU window");
    }
    if (tpc_sink_sob_lbw == 0u || (tpc_sink_sob_lbw & 0xF0000000u) != 0xF0000000u ||
        tpc_sink_sob_lbw == kForbiddenLongMonWaSobLbw) {
        return fail("build_patch_mme_ecb_signaling_image: invalid owned tpc_sink_sob_lbw");
    }
    if (num_tpc_engines == 0u || num_tpc_engines > 24u) {
        return fail("build_patch_mme_ecb_signaling_image: num_tpc_engines must be in [1, 24]");
    }

    constexpr size_t kMaxChunkBytes = 8160u;
    struct TpcBox {
        uint32_t base[5];
        uint32_t size[5];
    };
    std::vector<std::vector<TpcBox>> per_tpc_boxes(num_tpc_engines);
    uint32_t g_sz[5]{}, b_sz[5]{};
    for (int d = 0; d < 5; ++d) {
        g_sz[d] = std::max<uint32_t>(1u, params.grid_size[d]);
        b_sz[d] = std::max<uint32_t>(1u, params.box_size[d]);
    }
    uint32_t box_idx = 0u;
    for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
    for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
    for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
    for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
        TpcBox bx{};
        bx.base[0] = params.base_cord[0] + c0; bx.size[0] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
        bx.base[1] = params.base_cord[1] + c1; bx.size[1] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
        bx.base[2] = params.base_cord[2] + c2; bx.size[2] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
        bx.base[3] = params.base_cord[3] + c3; bx.size[3] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
        bx.base[4] = params.base_cord[4] + c4; bx.size[4] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
        per_tpc_boxes[box_idx % num_tpc_engines].push_back(bx);
        ++box_idx;
    }
    if (box_idx == 0u) {
        return fail("build_patch_mme_ecb_signaling_image: zero index-space boxes");
    }

    struct PayloadChunk {
        uint32_t             off = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<PayloadChunk> shared_chunks;
    auto append_shared_group = [&](const std::vector<uint8_t>& grp) -> bool {
        if (grp.size() > kMaxChunkBytes) return false;
        if (shared_chunks.empty() || shared_chunks.back().bytes.size() + grp.size() > kMaxChunkBytes) {
            shared_chunks.push_back(PayloadChunk{});
            shared_chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 1024u));
        }
        shared_chunks.back().bytes.insert(shared_chunks.back().bytes.end(), grp.begin(), grp.end());
        return true;
    };

    std::vector<uint8_t> grp_tmp;
    grp_tmp.reserve(256u);
    for (size_t ti = 0u; ti < params.tensors.size(); ++ti) {
        grp_tmp.clear();
        const uint16_t tbase = static_cast<uint16_t>(::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
        const auto* tw = reinterpret_cast<const uint32_t*>(&params.tensors[ti]);
        ::ge::append_qman_wreg32(grp_tmp, tbase, tw[0], /*swtc=*/false);
        ::ge::append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(tbase + 4u), tw + 1, /*num_qwords=*/9u, /*swtc=*/false);
        ::ge::append_qman_wreg32(grp_tmp, static_cast<uint16_t>(tbase + 76u), tw[19], /*swtc=*/false);
        if (!append_shared_group(grp_tmp)) {
            return fail("build_patch_mme_ecb_signaling_image: tensor packet exceeds 8160B chunk limit");
        }
    }

    grp_tmp.clear();
    ::ge::append_qman_wreg32(grp_tmp, ::ge::kRegTpcSyncObjMessage, 0x80000000u, /*swtc=*/false);
    ::ge::append_qman_wreg32(grp_tmp, ::ge::kRegTpcSyncObjAddr,    tpc_sink_sob_lbw, /*swtc=*/false);
    const ::ge::BlockTpcNonTensorDesc nt = ::ge::make_tpc_non_tensor_desc(
        params.kernel_text_hbm_va,
        params.srfs.empty() ? nullptr : params.srfs.data(),
        static_cast<uint32_t>(params.srfs.size()),
        params.small_vlm,
        params.wr_rate_limit_rst_token,
        params.rd_rate_limit_rst_token);
    const auto* nt_words = reinterpret_cast<const uint32_t*>(&nt);
    ::ge::append_qman_wreg32(grp_tmp, ::ge::kRegTpcNonTensorBase, nt_words[0], /*swtc=*/false);
    ::ge::append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 4u),
                                nt_words + 1, /*num_qwords=*/26u, /*swtc=*/false);
    {
        ::ge::QmanPacketWreg32 cmd_pkt{};
        cmd_pkt.value       = invalidate_icache ? 0x0Fu : 0x0Eu;
        cmd_pkt.reg_offset  = ::ge::kRegTpcCmd;
        cmd_pkt.opcode      = ::ge::kQmanWreg32;
        cmd_pkt.eng_barrier = 1u;
        cmd_pkt.msg_barrier = 1u;
        const auto* pp = reinterpret_cast<const uint8_t*>(&cmd_pkt);
        grp_tmp.insert(grp_tmp.end(), pp, pp + sizeof(cmd_pkt));
    }
    if (!append_shared_group(grp_tmp)) {
        return fail("build_patch_mme_ecb_signaling_image: non-tensor packet exceeds 8160B chunk limit");
    }

    uint32_t active_tpcs = 0u;
    std::vector<std::vector<PayloadChunk>> tpc_chunks(num_tpc_engines);
    std::vector<uint8_t> box_tmp;
    box_tmp.reserve(128u);
    for (uint32_t tid = 0u; tid < num_tpc_engines; ++tid) {
        auto& chunks = tpc_chunks[tid];
        const auto& boxes = per_tpc_boxes[tid];
        if (boxes.empty()) {
            PayloadChunk pc{};
            ::ge::append_qman_nop(pc.bytes, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/true);
            chunks.push_back(std::move(pc));
        } else {
            ++active_tpcs;
            for (size_t bi = 0u; bi < boxes.size(); ++bi) {
                box_tmp.clear();
                const TpcBox& bx = boxes[bi];
                for (int d = 0; d < 5; ++d) {
                    ::ge::append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u),      bx.base[d], /*swtc=*/false);
                    ::ge::append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), bx.size[d], /*swtc=*/false);
                }
                ::ge::append_qman_wreg32(box_tmp, ::ge::kRegTpcExecute, 1u, /*swtc=*/false);
                const bool is_last = (bi + 1u == boxes.size());
                if (is_last) {
                    // `eng_barrier=1, msg_barrier=1`: stalls QMAN until TPC retires all `SW_L0CS` HBM
                    // stores, THEN atomically increments `sob_patch += 1` on `sm=1` and sets `swtc=1`!
                    ::ge::append_qman_msg_long(box_tmp, signal_sob_addr64, ::ge::make_g2_sob_inc(1u),
                                               /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/true);
                } else {
                    ::ge::append_qman_nop(box_tmp, /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/false);
                }
                if (chunks.empty() || chunks.back().bytes.size() + box_tmp.size() > kMaxChunkBytes) {
                    chunks.push_back(PayloadChunk{});
                    chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 256u));
                }
                chunks.back().bytes.insert(chunks.back().bytes.end(), box_tmp.begin(), box_tmp.end());
            }
        }
    }

    auto build_stat_ecb = [&]() {
        ::ge::EngineEcbBuilder sb;
        sb.begin(/*topology_start=*/true);
        for (const auto& sc : shared_chunks) {
            sb.emit_static_desc(::ge::kCpuIndexAll, /*addr_index=*/1u, sc.off,
                                static_cast<uint16_t>(sc.bytes.size()), /*yield=*/false);
        }
        for (uint32_t tid = 0u; tid < num_tpc_engines; ++tid) {
            for (const auto& tc : tpc_chunks[tid]) {
                sb.emit_static_desc(static_cast<uint8_t>(tid), /*addr_index=*/1u, tc.off,
                                    static_cast<uint16_t>(tc.bytes.size()), /*yield=*/false);
            }
        }
        sb.finish_256();
        return sb;
    };

    // Pass 1: measure static ECB size.
    ::ge::EngineEcbBuilder probe_ecb = build_stat_ecb();
    if (probe_ecb.has_error() || probe_ecb.size() == 0u || (probe_ecb.size() % ::ge::kEcbChunkBytes) != 0u) {
        return fail("build_patch_mme_ecb_signaling_image: static ECB encoding error");
    }
    const uint32_t stat_bytes  = static_cast<uint32_t>(probe_ecb.size());
    const uint32_t stat_chunks = stat_bytes / ::ge::kEcbChunkBytes;

    constexpr uint32_t kDynOff    = 0x000u;
    constexpr uint32_t kStaticOff = 0x100u;
    uint64_t cur_off = static_cast<uint64_t>(kStaticOff) + stat_bytes;
    for (auto& sc : shared_chunks) {
        sc.off = static_cast<uint32_t>(cur_off);
        cur_off = sched_fence_detail::align_up_u64(cur_off + sc.bytes.size(), 64ULL);
    }
    for (uint32_t tid = 0u; tid < num_tpc_engines; ++tid) {
        for (auto& tc : tpc_chunks[tid]) {
            if (cur_off > 0xFFFFFFFFULL) {
                return fail("build_patch_mme_ecb_signaling_image: offset exceeds 32-bit limit");
            }
            tc.off = static_cast<uint32_t>(cur_off);
            cur_off = sched_fence_detail::align_up_u64(cur_off + tc.bytes.size(), 64ULL);
        }
    }

    const uint64_t stage_bytes64 = sched_fence_detail::align_up_u64(cur_off, ::ge::kEcbChunkBytes);
    if (stage_bytes64 > (64ULL * 1024ULL * 1024ULL)) {
        return fail("build_patch_mme_ecb_signaling_image: image exceeds 64 MiB cap");
    }

    ::ge::EngineEcbBuilder dyn_ecb;
    dyn_ecb.begin(/*topology_start=*/true);
    dyn_ecb.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn_ecb.finish_256();

    ::ge::EngineEcbBuilder stat_ecb = build_stat_ecb();
    if (dyn_ecb.has_error() || stat_ecb.has_error() ||
        dyn_ecb.size() != ::ge::kEcbChunkBytes || stat_ecb.size() != stat_bytes) {
        return fail("build_patch_mme_ecb_signaling_image: final ECB build mismatch");
    }

    out_img.assign(static_cast<size_t>(stage_bytes64), 0u);
    std::memcpy(out_img.data() + kDynOff,    dyn_ecb.bytes().data(),  dyn_ecb.size());
    std::memcpy(out_img.data() + kStaticOff, stat_ecb.bytes().data(), stat_ecb.size());
    for (const auto& sc : shared_chunks) {
        std::memcpy(out_img.data() + sc.off, sc.bytes.data(), sc.bytes.size());
    }
    for (uint32_t tid = 0u; tid < num_tpc_engines; ++tid) {
        for (const auto& tc : tpc_chunks[tid]) {
            std::memcpy(out_img.data() + tc.off, tc.bytes.data(), tc.bytes.size());
        }
    }

    out_meta.dyn_off           = kDynOff;
    out_meta.stat_off          = kStaticOff;
    out_meta.static_chunks     = static_cast<uint16_t>((kStaticOff - kDynOff) / ::ge::kEcbChunkBytes);
    out_meta.eng_offset_chunks = 0u;
    out_meta.image_bytes       = static_cast<uint32_t>(out_img.size());
    out_meta.active_tpcs       = active_tpcs;
    out_meta.total_boxes       = box_idx;
    out_meta.num_tpc_engines   = num_tpc_engines;
    out_meta.signal_sob_addr64 = signal_sob_addr64;
    out_meta.single_static     = (stat_chunks == 1u);
    out_meta.single_dynamic    = true;
    return true;
}

// Lightweight reference to an uploaded Dynamic+Static ECB image (either TPC patcher or MME wave).
struct WaveEcbDispatchRef {
    uint64_t exec_dev_va       = 0ULL;
    uint32_t dyn_core_addr     = 0u;
    uint16_t static_chunks     = 1u;
    uint16_t eng_offset_chunks = 0u;
    bool     single_static     = true;
    bool     single_dynamic    = true;

    [[nodiscard]] static WaveEcbDispatchRef from_static_ecb(const ::banz_moe_mme::StaticEcbImage& img) noexcept {
        WaveEcbDispatchRef r{};
        r.exec_dev_va       = img.exec_dev_va;
        r.dyn_core_addr     = img.dyn_core_addr;
        r.static_chunks     = img.static_chunks;
        r.eng_offset_chunks = img.eng_offset_chunks;
        r.single_static     = img.single_static;
        r.single_dynamic    = img.single_dynamic;
        return r;
    }

    [[nodiscard]] bool valid() const noexcept {
        return exec_dev_va != 0ULL && static_chunks > 0u;
    }
};

// One Patch->Fence->MME stage inside a single-CCB wave dispatch (e.g. one GU wave or one DN wave).
struct WaveSingleCcbStage {
    WaveEcbDispatchRef patch_tpc{};
    uint32_t           patch_active_tpcs = 0u; // Exact active TPC count signaling `sob_patch` (1..24)
    WaveEcbDispatchRef wave_mme{};
    uint32_t           layer_index       = 0u;
    bool               is_down_wave      = false;
};

struct WaveSingleCcbConfig {
    uint8_t  cg_index              = 0u;
    uint16_t barrier_target_all    = 0u;
    uint32_t cmd_align             = ::ge::kCcbAlignBytes;
    uint32_t max_ccb_bytes         = kDefaultCompute0MaxCcbBytes;
    uint16_t max_safe_sob_target   = kMaxSafeWaveSobTarget;
    bool     reset_sob_at_head     = true;  // Zeroes `sob_patch` before Stage 0 (safe even if interleaved with separate-CCB!)
    bool     reset_sob_at_tail     = true;  // Emits post-FENCE_WAIT SOB reset so CCB is 100% re-entrant
    bool     allow_aliased_mme_ecb = false; // Fail-closed: reject reusing same MME ECB VA in one CCB

    [[nodiscard]] static WaveSingleCcbConfig from_card(const ::ge::DirectScalCard& card) noexcept {
        WaveSingleCcbConfig c{};
        c.cg_index           = static_cast<uint8_t>(card.compute_cg_index());
        c.barrier_target_all = card.compute_barrier_target_all();
        c.cmd_align          = card.compute_cmd_align();
        c.max_ccb_bytes      = kDefaultCompute0MaxCcbBytes;
        return c;
    }
};

struct WaveSingleCcbBuildReport {
    uint32_t              num_stages           = 0u;
    uint32_t              total_ccb_bytes      = 0u;
    uint32_t              total_sob_increments = 0u;
    uint16_t              peak_sob_target      = 0u;
    uint32_t              mid_chain_sob_resets = 0u;
    bool                  head_sob_reset       = false;
    bool                  tail_sob_reset       = false;
    std::vector<uint16_t> stage_sob_targets;
};

// Builds ONE single `compute0` CCB implementing Path A (`WaveMmeDispatchMode::kSingleCcbSchedFence`)
// for 1 wave OR an entire multi-layer model chain (e.g. 40L Qwen4 = 80 waves, 42L GLM-5.3 = 84 waves):
//   ALLOC_BARRIER_V2(all_grps)
//   for each stage i:
//     [optional race-free SOB reset if running_target + active_tpcs > max_safe_sob_target]
//     UPDATE_RECIPE_BASE_V2(TPC, patch_i)
//     DISPATCH_COMPUTE_ECB_LIST_V3(TPC, patch_i)
//     MON_PAY_ADDRL/H/DATA/CONFIG + MON_ARM(sob_patch >= running_target) + SCHED_FENCE_WAIT(fence_id, 1)
//     UPDATE_RECIPE_BASE_V2(MME, wave_i)
//     DISPATCH_COMPUTE_ECB_LIST_V3(MME, wave_i)
//   [tail SOB reset after final FENCE_WAIT]
//   DISPATCH_BARRIER(all_grps)
//   PAD_TO_256
[[nodiscard]] inline bool build_wave_mme_single_ccb(
    const WaveSingleCcbConfig& cfg,
    const WaveSchedFenceHandle& fence,
    const std::vector<WaveSingleCcbStage>& stages,
    std::vector<uint8_t>& out_ccb,
    WaveSingleCcbBuildReport* out_report = nullptr,
    std::string* err = nullptr) {
    out_ccb.clear();
    if (out_report) *out_report = WaveSingleCcbBuildReport{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (!fence.valid()) {
        return fail("build_wave_mme_single_ccb: invalid WaveSchedFenceHandle");
    }
    if (stages.empty()) {
        return fail("build_wave_mme_single_ccb: stages must not be empty");
    }
    if (cfg.barrier_target_all == 0u || cfg.barrier_target_all > 0x3FFFu) {
        return fail("build_wave_mme_single_ccb: barrier_target_all out of 14-bit range [1, 16383]");
    }
    if (cfg.max_safe_sob_target < 24u || cfg.max_safe_sob_target > kMaxGaudi2SobValue) {
        return fail("build_wave_mme_single_ccb: max_safe_sob_target must be in [24, 32767]");
    }

    std::unordered_set<uint64_t> seen_mme_vas;
    seen_mme_vas.reserve(stages.size());
    for (size_t i = 0u; i < stages.size(); ++i) {
        const auto& st = stages[i];
        if (!st.patch_tpc.valid()) {
            return fail("build_wave_mme_single_ccb: invalid patch_tpc ref at stage " + std::to_string(i));
        }
        if (!st.wave_mme.valid()) {
            return fail("build_wave_mme_single_ccb: invalid wave_mme ref at stage " + std::to_string(i));
        }
        if (st.patch_active_tpcs == 0u || st.patch_active_tpcs > 24u) {
            return fail("build_wave_mme_single_ccb: patch_active_tpcs out of [1, 24] at stage " + std::to_string(i));
        }
        if (!cfg.allow_aliased_mme_ecb && !seen_mme_vas.insert(st.wave_mme.exec_dev_va).second) {
            return fail("build_wave_mme_single_ccb: aliased wave_mme exec_dev_va at stage " + std::to_string(i) +
                        " (in-flight MME ECB reuse inside one CCB requires distinct ECB buffers per stage)");
        }
    }

    const uint8_t all_grps[4] = {
        ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
    };
    const uint8_t tpc_grp = ::ge::kScalGroupTpc;
    const uint8_t mme_grp = ::ge::kScalGroupMme;

    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cfg.cmd_align);
    ccb.emit_alloc_barrier_v2(cfg.cg_index, cfg.barrier_target_all, all_grps, 4u,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true, /*watch_dog_sig_value=*/1u);

    WaveSingleCcbBuildReport rep{};
    rep.num_stages = static_cast<uint32_t>(stages.size());
    rep.stage_sob_targets.reserve(stages.size());

    if (cfg.reset_sob_at_head) {
        // Safe head reset: guarantees `sob_patch == 0` before Stage 0 even after interleaved non-fenced runs.
        // Because any prior Path A CCB drained all its TPCs at its final `FENCE_WAIT` before this CCB
        // begins executing on Scheduler ARC, zero producer TPCs can race this reset!
        fence.emit_reset(ccb);
        rep.head_sob_reset = true;
    }

    uint32_t running_target = 0u;
    for (size_t i = 0u; i < stages.size(); ++i) {
        const auto& st = stages[i];
        if (running_target + st.patch_active_tpcs > cfg.max_safe_sob_target) {
            // Safe mid-chain reset: stage i-1's `FENCE_WAIT` ALREADY drained all prior patch TPCs!
            fence.emit_reset(ccb);
            running_target = 0u;
            ++rep.mid_chain_sob_resets;
        }
        running_target += st.patch_active_tpcs;
        rep.total_sob_increments += st.patch_active_tpcs;
        rep.peak_sob_target = std::max<uint16_t>(rep.peak_sob_target, static_cast<uint16_t>(running_target));
        rep.stage_sob_targets.push_back(static_cast<uint16_t>(running_target));

        // 1) Dispatch TPC `banz_patch_mme_ecb` (writes SW_L0CS then signals `sob_patch += active_tpcs`).
        ccb.emit_update_recipe_base0(st.patch_tpc.exec_dev_va, &tpc_grp, 1u);
        ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc,
                                 st.patch_tpc.dyn_core_addr,
                                 st.patch_tpc.static_chunks,
                                 st.patch_tpc.single_static,
                                 st.patch_tpc.single_dynamic,
                                 st.patch_tpc.eng_offset_chunks);

        // 2) Suspend Scheduler ARC via `sm=1` MON_ARM -> `sched_dccm_mq` + `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT`.
        fence.emit_arm_and_fence_wait(ccb, static_cast<uint16_t>(running_target));

        // 3) ONLY AFTER Scheduler ARC resumes (all SW_L0CS writes committed to HBM), dispatch MME wave!
        ccb.emit_update_recipe_base0(st.wave_mme.exec_dev_va, &mme_grp, 1u);
        ccb.emit_dispatch_ecb_v3(::ge::kScalGroupMme,
                                 st.wave_mme.dyn_core_addr,
                                 st.wave_mme.static_chunks,
                                 st.wave_mme.single_static,
                                 st.wave_mme.single_dynamic,
                                 st.wave_mme.eng_offset_chunks);
    }

    if (cfg.reset_sob_at_tail) {
        // Safe tail reset: final stage's `FENCE_WAIT` ALREADY drained all TPC patchers in this CCB.
        fence.emit_reset(ccb);
        rep.tail_sob_reset = true;
    }

    ccb.emit_dispatch_barrier(all_grps, 4u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        return fail("build_wave_mme_single_ccb: CommandStreamBuilder error");
    }
    if (ccb.size() == 0u || (ccb.size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("build_wave_mme_single_ccb: CCB not 256B-aligned");
    }
    if (cfg.max_ccb_bytes > 0u && ccb.size() > cfg.max_ccb_bytes) {
        return fail("build_wave_mme_single_ccb: CCB size " + std::to_string(ccb.size()) +
                    " exceeds max_ccb_bytes " + std::to_string(cfg.max_ccb_bytes));
    }

    out_ccb = ccb.bytes();
    rep.total_ccb_bytes = static_cast<uint32_t>(out_ccb.size());
    if (out_report) *out_report = std::move(rep);
    return true;
}

// Legacy `WaveMmeDispatchMode::kSeparateCcbDispatch` builder: emits `[patch_ccb_i, wave_ccb_i]`
// for each stage (2 host CCBs per wave, full backwards compatibility with W13/W15 separate-CCB path).
[[nodiscard]] inline bool build_wave_mme_separate_ccbs(
    const WaveSingleCcbConfig& cfg,
    const std::vector<WaveSingleCcbStage>& stages,
    std::vector<std::vector<uint8_t>>& out_ccbs,
    std::string* err = nullptr) {
    out_ccbs.clear();
    if (stages.empty()) {
        if (err) *err = "build_wave_mme_separate_ccbs: stages must not be empty";
        return false;
    }
    if (cfg.barrier_target_all == 0u || cfg.barrier_target_all > 0x3FFFu) {
        if (err) *err = "build_wave_mme_separate_ccbs: barrier_target_all out of range";
        return false;
    }
    const uint8_t all_grps[4] = {
        ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
    };
    const uint8_t tpc_grp = ::ge::kScalGroupTpc;
    const uint8_t mme_grp = ::ge::kScalGroupMme;
    out_ccbs.reserve(stages.size() * 2u);

    for (size_t i = 0u; i < stages.size(); ++i) {
        const auto& st = stages[i];
        if (!st.patch_tpc.valid() || !st.wave_mme.valid()) {
            if (err) *err = "build_wave_mme_separate_ccbs: invalid stage ref at " + std::to_string(i);
            return false;
        }
        // CCB 1: TPC patcher
        {
            ::ge::CommandStreamBuilder pccb;
            pccb.set_command_alignment(cfg.cmd_align);
            pccb.emit_update_recipe_base0(st.patch_tpc.exec_dev_va, &tpc_grp, 1u);
            pccb.emit_alloc_barrier_v2(cfg.cg_index, cfg.barrier_target_all, all_grps, 4u, true, true, 1u);
            pccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc, st.patch_tpc.dyn_core_addr,
                                      st.patch_tpc.static_chunks, st.patch_tpc.single_static,
                                      st.patch_tpc.single_dynamic, st.patch_tpc.eng_offset_chunks);
            pccb.emit_dispatch_barrier(all_grps, 4u);
            pccb.pad_to_256();
            if (pccb.has_error()) {
                if (err) *err = "build_wave_mme_separate_ccbs: patch CCB build error";
                return false;
            }
            out_ccbs.push_back(pccb.bytes());
        }
        // CCB 2: MME wave
        {
            ::ge::CommandStreamBuilder wccb;
            wccb.set_command_alignment(cfg.cmd_align);
            wccb.emit_update_recipe_base0(st.wave_mme.exec_dev_va, &mme_grp, 1u);
            wccb.emit_alloc_barrier_v2(cfg.cg_index, cfg.barrier_target_all, all_grps, 4u, true, true, 1u);
            wccb.emit_dispatch_ecb_v3(::ge::kScalGroupMme, st.wave_mme.dyn_core_addr,
                                      st.wave_mme.static_chunks, st.wave_mme.single_static,
                                      st.wave_mme.single_dynamic, st.wave_mme.eng_offset_chunks);
            wccb.emit_dispatch_barrier(all_grps, 4u);
            wccb.pad_to_256();
            if (wccb.has_error()) {
                if (err) *err = "build_wave_mme_separate_ccbs: wave CCB build error";
                return false;
            }
            out_ccbs.push_back(wccb.bytes());
        }
    }
    return true;
}

// Unified dispatch builder supporting BOTH `kSingleCcbSchedFence` (returns 1 CCB) and
// `kSeparateCcbDispatch` (returns `2 * stages.size()` CCBs).
[[nodiscard]] inline bool build_wave_mme_dispatch_ccbs(
    WaveMmeDispatchMode mode,
    const WaveSingleCcbConfig& cfg,
    const WaveSchedFenceHandle* fence,
    const std::vector<WaveSingleCcbStage>& stages,
    std::vector<std::vector<uint8_t>>& out_ccbs,
    WaveSingleCcbBuildReport* out_report = nullptr,
    std::string* err = nullptr) {
    out_ccbs.clear();
    if (out_report) *out_report = WaveSingleCcbBuildReport{};
    if (mode == WaveMmeDispatchMode::kSeparateCcbDispatch) {
        return build_wave_mme_separate_ccbs(cfg, stages, out_ccbs, err);
    }
    if (!fence) {
        if (err) *err = "build_wave_mme_dispatch_ccbs: kSingleCcbSchedFence requires non-null WaveSchedFenceHandle";
        return false;
    }
    std::vector<uint8_t> single_ccb;
    if (!build_wave_mme_single_ccb(cfg, *fence, stages, single_ccb, out_report, err)) {
        return false;
    }
    out_ccbs.push_back(std::move(single_ccb));
    return true;
}

// Structural byte-level verification report for `kSingleCcbSchedFence` CCB streams.
struct WaveSingleCcbVerifyReport {
    uint32_t alloc_barriers    = 0u;
    uint32_t dispatch_barriers = 0u;
    uint32_t tpc_dispatches    = 0u;
    uint32_t mme_dispatches    = 0u;
    uint32_t mon_arms          = 0u;
    uint32_t fence_waits       = 0u;
    uint32_t sob_resets        = 0u;
    uint32_t mid_chain_resets  = 0u;
    bool     head_reset_seen   = false;
    bool     tail_reset_seen   = false;
    std::vector<uint16_t> decoded_arm_targets;
};

// Decodes a raw `compute0` CCB byte stream command-by-command and proves strict Path A ordering:
//   - Exactly 1 `ALLOC_BARRIER_V2` before any stage, 1 `DISPATCH_BARRIER` at end, 256B aligned
//   - For EVERY stage: `DISPATCH_TPC` -> `MON_PAY_ADDRL/H/DATA(MON_EXP_FENCE_UPDATE)` ->
//     `MON_CONFIG(sob_id)` -> `MON_ARM(sob_id, target, GREQ)` -> `FENCE_WAIT(fence_id, 1)` -> `DISPATCH_MME`
//   - Strictly monotonic SOB targets between resets (`prev < cur <= 32767`), zero wraparound,
//     and every SOB reset occurs strictly AFTER a `FENCE_WAIT` (zero race with in-flight TPCs).
[[nodiscard]] inline bool verify_wave_mme_single_ccb_packets(
    const std::vector<uint8_t>& ccb_bytes,
    const WaveSchedFenceHandle& fence,
    uint32_t expected_stages,
    WaveSingleCcbVerifyReport* out_rep = nullptr,
    std::string* err = nullptr) {
    WaveSingleCcbVerifyReport rep{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!fence.valid()) {
        return fail("verify_wave_mme_single_ccb_packets: invalid fence handle");
    }
    if (ccb_bytes.empty() || (ccb_bytes.size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("verify_wave_mme_single_ccb_packets: CCB empty or not 256B aligned");
    }

    const uint32_t addr_l_reg = fence.mon_reg_lbu_addr(kSmMonPayAddrLOff);
    const uint32_t addr_h_reg = fence.mon_reg_lbu_addr(kSmMonPayAddrHOff);
    const uint32_t data_reg   = fence.mon_reg_lbu_addr(kSmMonPayDataOff);
    const uint32_t cfg_reg    = fence.mon_reg_lbu_addr(kSmMonConfigOff);
    const uint32_t arm_reg    = fence.mon_reg_lbu_addr(kSmMonArmOff);
    const uint32_t sob_reg    = fence.sob_lbu_addr();

    ::ge::SchedMonExpFenceUpdate exp_upd{};
    exp_upd.opcode   = 0u;
    exp_upd.fence_id = fence.fence_id & 0x3Fu;
    uint32_t exp_pay_data = 0u;
    std::memcpy(&exp_pay_data, &exp_upd, sizeof(exp_pay_data));
    const uint32_t exp_mcfg = ::ge::make_g2_mon_config(fence.sob_id, 0u, false, false, false);

    enum class Phase : uint8_t {
        kNeedAllocBarrier = 0u,
        kNeedTpcDispatch,
        kNeedMonPayAddrL,
        kNeedMonPayAddrH,
        kNeedMonPayData,
        kNeedMonConfig,
        kNeedMonArm,
        kNeedFenceWait,
        kNeedMmeDispatch,
        kDoneBarrier,
    };

    Phase phase = Phase::kNeedAllocBarrier;
    uint16_t prev_target = 0u;
    size_t pos = 0u;
    while (pos < ccb_bytes.size()) {
        if (pos + 4u > ccb_bytes.size()) {
            return fail("verify_wave_mme_single_ccb_packets: truncated command word");
        }
        const uint32_t w0 = detail::read_u32_le(ccb_bytes.data() + pos);
        const uint32_t op = w0 & 0x1Fu;

        if (op == ::ge::kOpNop) {
            ::ge::SchedCmdNop nop{};
            std::memcpy(&nop, ccb_bytes.data() + pos, sizeof(nop));
            const size_t nbytes = static_cast<size_t>(nop.padding_count + 1u) * 4u;
            if (pos + nbytes > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: NOP overruns CCB");
            }
            pos += nbytes;
            continue;
        }
        if (op == ::ge::kOpAllocBarrierV2) {
            if (pos + sizeof(::ge::SchedCmdAllocBarrierV2) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated ALLOC_BARRIER_V2");
            }
            if (phase != Phase::kNeedAllocBarrier) {
                return fail("verify_wave_mme_single_ccb_packets: unexpected ALLOC_BARRIER_V2");
            }
            ++rep.alloc_barriers;
            phase = Phase::kNeedTpcDispatch;
            pos += sizeof(::ge::SchedCmdAllocBarrierV2);
            continue;
        }
        if (op == ::ge::kOpUpdateRecipeBaseV2) {
            if (pos + sizeof(::ge::SchedCmdUpdateRecipeBaseV2Hdr) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated UPDATE_RECIPE_BASE_V2");
            }
            ::ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, ccb_bytes.data() + pos, sizeof(hdr));
            const size_t nbytes = sizeof(hdr) + static_cast<size_t>(hdr.num_recipe_addrs) * sizeof(uint64_t);
            if (pos + nbytes > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: UPDATE_RECIPE_BASE_V2 overruns CCB");
            }
            pos += nbytes;
            continue;
        }
        if (op == ::ge::kOpDispatchComputeEcbListV3) {
            if (pos + sizeof(::ge::SchedCmdDispatchComputeEcbV3) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated DISPATCH_COMPUTE_ECB_LIST_V3");
            }
            ::ge::SchedCmdDispatchComputeEcbV3 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.engine_group_type == ::ge::kScalGroupTpc) {
                if (phase != Phase::kNeedTpcDispatch) {
                    return fail("verify_wave_mme_single_ccb_packets: DISPATCH_TPC out of sequence");
                }
                ++rep.tpc_dispatches;
                phase = Phase::kNeedMonPayAddrL;
            } else if (cmd.engine_group_type == ::ge::kScalGroupMme) {
                if (phase != Phase::kNeedMmeDispatch) {
                    return fail("verify_wave_mme_single_ccb_packets: DISPATCH_MME emitted before FENCE_WAIT (P1-7!)");
                }
                ++rep.mme_dispatches;
                phase = Phase::kNeedTpcDispatch;
            } else {
                return fail("verify_wave_mme_single_ccb_packets: unexpected engine group in DISPATCH_ECB");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpLbwWrite) {
            if (pos + sizeof(::ge::SchedCmdLbwWrite) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated LBW_WRITE");
            }
            ::ge::SchedCmdLbwWrite cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.dst_addr == sob_reg && cmd.src_data == 0u) {
                // SOB reset is ONLY allowed at:
                //   (a) Head (before Stage 0 DISPATCH_TPC, `tpc_dispatches == 0`),
                //   (b) Mid-chain (strictly after prior stage's FENCE_WAIT + MME dispatch), or
                //   (c) Tail (strictly after final stage's FENCE_WAIT + MME dispatch).
                if (phase != Phase::kNeedTpcDispatch || rep.fence_waits != rep.tpc_dispatches) {
                    return fail("verify_wave_mme_single_ccb_packets: SOB reset racing with in-flight TPC!");
                }
                ++rep.sob_resets;
                prev_target = 0u;
                if (rep.tpc_dispatches == 0u) {
                    if (rep.head_reset_seen) {
                        return fail("verify_wave_mme_single_ccb_packets: duplicate head SOB reset");
                    }
                    rep.head_reset_seen = true;
                } else if (rep.mme_dispatches < expected_stages) {
                    ++rep.mid_chain_resets;
                } else {
                    rep.tail_reset_seen = true;
                }
            } else if (phase == Phase::kNeedMonPayAddrL && cmd.dst_addr == addr_l_reg &&
                       cmd.src_data == static_cast<uint32_t>(fence.sched_dccm_mq & 0xFFFFFFFFULL)) {
                phase = Phase::kNeedMonPayAddrH;
            } else if (phase == Phase::kNeedMonPayAddrH && cmd.dst_addr == addr_h_reg &&
                       cmd.src_data == static_cast<uint32_t>(fence.sched_dccm_mq >> 32)) {
                phase = Phase::kNeedMonPayData;
            } else if (phase == Phase::kNeedMonPayData && cmd.dst_addr == data_reg &&
                       cmd.src_data == exp_pay_data) {
                phase = Phase::kNeedMonConfig;
            } else if (phase == Phase::kNeedMonConfig && cmd.dst_addr == cfg_reg &&
                       cmd.src_data == exp_mcfg) {
                phase = Phase::kNeedMonArm;
            } else if (phase == Phase::kNeedMonArm && cmd.dst_addr == arm_reg) {
                const uint32_t sid_mask_sop = cmd.src_data & 0x1FFFFu;
                const uint32_t exp_low      = ::ge::make_g2_mon_arm(fence.sob_id, 0u, false) & 0x1FFFFu;
                if (sid_mask_sop != exp_low) {
                    return fail("verify_wave_mme_single_ccb_packets: MON_ARM sob_id/mask/GREQ mismatch");
                }
                const uint16_t tgt = static_cast<uint16_t>((cmd.src_data >> 17) & 0x7FFFu);
                if (tgt == 0u || tgt > kMaxGaudi2SobValue || tgt <= prev_target) {
                    return fail("verify_wave_mme_single_ccb_packets: non-monotonic or wrapped MON_ARM target");
                }
                prev_target = tgt;
                rep.decoded_arm_targets.push_back(tgt);
                ++rep.mon_arms;
                phase = Phase::kNeedFenceWait;
            } else {
                return fail("verify_wave_mme_single_ccb_packets: unexpected LBW_WRITE addr/data/order");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpFenceWait) {
            if (pos + sizeof(::ge::SchedCmdFenceWait) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated FENCE_WAIT");
            }
            ::ge::SchedCmdFenceWait cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (phase != Phase::kNeedFenceWait) {
                return fail("verify_wave_mme_single_ccb_packets: FENCE_WAIT out of sequence");
            }
            if (cmd.fence_id != (fence.fence_id & 0x3Fu) || cmd.target != 1u) {
                return fail("verify_wave_mme_single_ccb_packets: FENCE_WAIT fence_id or target != 1 mismatch");
            }
            ++rep.fence_waits;
            phase = Phase::kNeedMmeDispatch;
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpDispatchBarrier) {
            if (pos + sizeof(::ge::SchedCmdDispatchBarrier) > ccb_bytes.size()) {
                return fail("verify_wave_mme_single_ccb_packets: truncated DISPATCH_BARRIER");
            }
            if (phase != Phase::kNeedTpcDispatch) {
                return fail("verify_wave_mme_single_ccb_packets: DISPATCH_BARRIER in incomplete stage");
            }
            ++rep.dispatch_barriers;
            phase = Phase::kDoneBarrier;
            pos += sizeof(::ge::SchedCmdDispatchBarrier);
            continue;
        }
        return fail("verify_wave_mme_single_ccb_packets: unknown Scheduler ARC opcode=" + std::to_string(op));
    }

    if (phase != Phase::kDoneBarrier || rep.alloc_barriers != 1u || rep.dispatch_barriers != 1u) {
        return fail("verify_wave_mme_single_ccb_packets: expected exactly 1 ALLOC_BARRIER_V2 and 1 DISPATCH_BARRIER");
    }
    if (rep.tpc_dispatches != expected_stages || rep.mme_dispatches != expected_stages ||
        rep.mon_arms != expected_stages || rep.fence_waits != expected_stages) {
        return fail("verify_wave_mme_single_ccb_packets: stage count mismatch across TPC/MON/FENCE/MME");
    }
    if (out_rep) *out_rep = std::move(rep);
    return true;
}

// ============================================================================
// 8. Wave 17: Whole-Model Single-CCB Embedded Path A (`PreparedChain` + Wave MME)
//    Interleaves Pre-MoE PreparedChain -> [Patch(GU+DN) -> FENCE_WAIT(62) -> MME(GU)]
//    -> Mid-MoE PreparedChain -> MME(DN) -> Post-MoE PreparedChain across ALL 40L
//    inside ONE single `compute1` CCB (40 fences total, ZERO host syncs per layer!).
// ============================================================================

struct WaveEmbeddedChainRef {
    WaveEcbDispatchRef tpc{};
    WaveEcbDispatchRef mme{};
};

struct WaveEmbeddedLayerStage {
    WaveEcbDispatchRef gu_patch_tpc{};
    uint32_t           gu_patch_active_tpcs  = 0u;
    WaveEcbDispatchRef dn_patch_tpc{};
    uint32_t           dn_patch_active_tpcs  = 0u;
    WaveEcbDispatchRef gu_wave_mme{};
    WaveEcbDispatchRef dn_wave_mme{};
    uint32_t           layer_index           = 0u;
    // When true (default): patches BOTH gu_wave_mme & dn_wave_mme back-to-back before
    // ONE shared `MON_ARM + FENCE_WAIT(62, 1)` per layer -> 40 fences instead of 80!
    bool               combined_single_fence = true;
};

struct WaveEmbeddedCcbConfig {
    uint8_t  cg_index            = 0u;
    uint16_t all_target          = 36u;
    uint16_t two_target          = 29u;
    bool     use_two_grp         = true;
    uint32_t cmd_align           = ::ge::kCcbAlignBytes;
    uint32_t max_ccb_bytes       = kDefaultCompute0MaxCcbBytes; // 65280 B (<= 64 KiB ring check)
    uint16_t max_safe_sob_target = kMaxSafeWaveSobTarget;       // 30000 (< 32767 15-bit SOB cap)
    bool     reset_sob_at_head   = true;
    bool     reset_sob_at_tail   = true;
};

struct WaveEmbeddedCcbBuildReport {
    uint32_t              num_layers           = 0u;
    uint32_t              outer_barriers       = 0u;
    uint32_t              total_fences         = 0u;
    uint32_t              total_ccb_bytes      = 0u;
    uint32_t              total_sob_increments = 0u;
    uint16_t              peak_sob_target      = 0u;
    uint32_t              mid_chain_sob_resets = 0u;
    bool                  head_sob_reset       = false;
    bool                  tail_sob_reset       = false;
    std::vector<uint16_t> fence_sob_targets;
};

struct WaveEmbeddedCcbVerifyReport {
    uint32_t              alloc_barriers       = 0u;
    uint32_t              dispatch_barriers    = 0u;
    uint32_t              total_tpc_dispatches = 0u;
    uint32_t              total_mme_dispatches = 0u;
    uint32_t              patch_tpc_dispatches = 0u;
    uint32_t              wave_gu_dispatches   = 0u;
    uint32_t              wave_dn_dispatches   = 0u;
    uint32_t              mon_arms             = 0u;
    uint32_t              fence_waits          = 0u;
    uint32_t              sob_resets           = 0u;
    uint32_t              mid_chain_resets     = 0u;
    bool                  head_reset_seen      = false;
    bool                  tail_reset_seen      = false;
    uint16_t              peak_sob_target      = 0u;
    std::vector<uint16_t> decoded_arm_targets;
};

// Builds ONE single whole-model `compute1` CCB embedding Path A Wave MME directly between
// `PreparedChain` segments across all `L` layers (`pre_chains.size() == L`, `layers.size() == L`,
// `mid_chains.size() == L`, plus final `tail_chain`):
//   - Barrier 0 (`kAllGrps`): optional Head `sob_patch = 0` reset + `pre_chains[0]`
//   - For each layer `l = 0..L-1`:
//       * (if l > 0) `pre_chains[l]` (fuses Layer l-1 Post-MoE + Layer l Pre-MoE + Router + Gather)
//       * Combined mode (`combined_single_fence == true`, 1 fence/layer = 40 fences for 40L):
//           - `ALLOC_BARRIER_V2` -> [mid-chain reset if needed] -> `patch_gu_l` -> `patch_dn_l`
//             -> `MON_ARM + FENCE_WAIT(62, 1)` -> `gu_wave_mme` -> `DISPATCH_BARRIER`
//           - `mid_chains[l]` (`gu_scale_m2` + `swiglu_m3` [+ `pack_k128`])
//           - `ALLOC_BARRIER_V2` -> `dn_wave_mme` (already patched & fenced!) -> `DISPATCH_BARRIER`
//       * Split mode (`combined_single_fence == false`, 2 fences/layer = 80 fences for 40L):
//           - `ALLOC_BARRIER_V2` -> [mid-chain reset if needed] -> `patch_gu_l`
//             -> `MON_ARM + FENCE_WAIT(62, 1)` -> `gu_wave_mme` -> `DISPATCH_BARRIER`
//           - `mid_chains[l]`
//           - `ALLOC_BARRIER_V2` -> [mid-chain reset if needed] -> `patch_dn_l`
//             -> `MON_ARM + FENCE_WAIT(62, 1)` -> `dn_wave_mme` -> `DISPATCH_BARRIER`
//   - Final Tail Barrier (`kAllGrps`): optional Tail `sob_patch = 0` reset (strictly after final
//     `FENCE_WAIT(62, 1)`) + `tail_chain` (Layer L-1 Post-MoE + Final HC + LM Head + Sampler)
//   - `pad_to_256()`
[[nodiscard]] inline bool build_embedded_wave_mme_ccb(
    const WaveEmbeddedCcbConfig& cfg,
    const WaveSchedFenceHandle& fence,
    const std::vector<WaveEmbeddedChainRef>& pre_chains,
    const std::vector<WaveEmbeddedLayerStage>& layers,
    const std::vector<WaveEmbeddedChainRef>& mid_chains,
    const WaveEmbeddedChainRef& tail_chain,
    std::vector<uint8_t>& out_ccb,
    uint32_t& out_outer_barriers,
    WaveEmbeddedCcbBuildReport* out_report = nullptr,
    std::string* err = nullptr) {
    out_ccb.clear();
    out_outer_barriers = 0u;
    if (out_report) *out_report = WaveEmbeddedCcbBuildReport{};
    auto fail = [&](const std::string& msg) -> bool {
        out_ccb.clear();
        out_outer_barriers = 0u;
        if (err) *err = msg;
        return false;
    };

    if (!fence.valid()) {
        return fail("build_embedded_wave_mme_ccb: invalid WaveSchedFenceHandle");
    }
    if (fence.fence_id == static_cast<uint8_t>(::ge::kChainFenceId) ||
        fence.fence_id == kDefaultWaveFenceId) {
        return fail("build_embedded_wave_mme_ccb: fence_id must be disjoint from compute0 (62) and CrossStreamSobHandle (63)");
    }
    if (layers.empty() || pre_chains.size() != layers.size() || mid_chains.size() != layers.size()) {
        return fail("build_embedded_wave_mme_ccb: layer/pre_chain/mid_chain count mismatch or empty");
    }
    if (cfg.all_target == 0u || cfg.all_target > 0x3FFFu ||
        (cfg.use_two_grp && (cfg.two_target == 0u || cfg.two_target > 0x3FFFu))) {
        return fail("build_embedded_wave_mme_ccb: barrier target out of 14-bit range");
    }
    if (cfg.max_safe_sob_target < 48u || cfg.max_safe_sob_target > kMaxGaudi2SobValue) {
        return fail("build_embedded_wave_mme_ccb: max_safe_sob_target must be in [48, 32767]");
    }
    for (size_t l = 0u; l < layers.size(); ++l) {
        const auto& st = layers[l];
        if (!st.gu_patch_tpc.valid() || !st.dn_patch_tpc.valid() ||
            !st.gu_wave_mme.valid() || !st.dn_wave_mme.valid()) {
            return fail("build_embedded_wave_mme_ccb: invalid dispatch ref at layer " + std::to_string(l));
        }
        if (st.gu_patch_active_tpcs == 0u || st.gu_patch_active_tpcs > 24u ||
            st.dn_patch_active_tpcs == 0u || st.dn_patch_active_tpcs > 24u) {
            return fail("build_embedded_wave_mme_ccb: patch active TPC count out of [1, 24] at layer " + std::to_string(l));
        }
        if (st.gu_wave_mme.exec_dev_va == st.dn_wave_mme.exec_dev_va) {
            return fail("build_embedded_wave_mme_ccb: gu_wave_mme and dn_wave_mme must not alias at layer " + std::to_string(l));
        }
        if (!pre_chains[l].tpc.valid() && !pre_chains[l].mme.valid()) {
            return fail("build_embedded_wave_mme_ccb: empty pre_chain at layer " + std::to_string(l));
        }
        if (!mid_chains[l].tpc.valid() && !mid_chains[l].mme.valid()) {
            return fail("build_embedded_wave_mme_ccb: empty mid_chain at layer " + std::to_string(l));
        }
    }
    if (!tail_chain.tpc.valid() && !tail_chain.mme.valid()) {
        return fail("build_embedded_wave_mme_ccb: empty tail_chain");
    }

    static constexpr uint8_t kAllGrps[4] = {
        ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
    };
    static constexpr uint8_t kTwoGrps[2] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};
    const uint8_t* int_grps  = cfg.use_two_grp ? kTwoGrps : kAllGrps;
    const uint8_t  int_ngrps = cfg.use_two_grp ? 2u : 4u;
    const uint16_t int_tgt   = cfg.use_two_grp ? cfg.two_target : cfg.all_target;

    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cfg.cmd_align);
    uint64_t lb_tpc = 0ULL;
    uint64_t lb_mme = 0ULL;
    auto set_base = [&](uint8_t grp, uint64_t va, uint64_t& lb) {
        if (lb != va) {
            ccb.emit_update_recipe_base0(va, &grp, 1u);
            lb = va;
        }
    };
    auto emit_dispatch_ref = [&](uint8_t grp, const WaveEcbDispatchRef& r, uint64_t& lb) {
        set_base(grp, r.exec_dev_va, lb);
        ccb.emit_dispatch_ecb_v3(grp, r.dyn_core_addr, r.static_chunks,
                                 r.single_static, r.single_dynamic, r.eng_offset_chunks);
    };
    auto emit_chain_ref = [&](const WaveEmbeddedChainRef& ch,
                              const uint8_t* grps, uint8_t ngrps, uint16_t tgt,
                              bool emit_head_reset, bool emit_tail_reset) {
        ccb.emit_alloc_barrier_v2(cfg.cg_index, tgt, grps, ngrps,
                                  /*alloc_so_set=*/true, /*rel_so_set=*/true, /*watch_dog_sig_value=*/1u);
        if (emit_head_reset || emit_tail_reset) {
            fence.emit_reset(ccb);
        }
        if (ch.tpc.valid()) emit_dispatch_ref(::ge::kScalGroupTpc, ch.tpc, lb_tpc);
        if (ch.mme.valid()) emit_dispatch_ref(::ge::kScalGroupMme, ch.mme, lb_mme);
        ccb.emit_dispatch_barrier(grps, ngrps);
        ++out_outer_barriers;
    };

    WaveEmbeddedCcbBuildReport rep{};
    rep.num_layers = static_cast<uint32_t>(layers.size());
    rep.fence_sob_targets.reserve(layers.size() * 2u);

    uint32_t running_target = 0u;
    auto emit_fence_for_tpcs = [&](uint32_t add_tpcs) {
        running_target += add_tpcs;
        rep.total_sob_increments += add_tpcs;
        rep.peak_sob_target = std::max<uint16_t>(rep.peak_sob_target, static_cast<uint16_t>(running_target));
        rep.fence_sob_targets.push_back(static_cast<uint16_t>(running_target));
        fence.emit_arm_and_fence_wait(ccb, static_cast<uint16_t>(running_target));
        ++rep.total_fences;
    };
    auto maybe_mid_reset = [&](uint32_t next_add_tpcs) {
        if (running_target + next_add_tpcs > cfg.max_safe_sob_target) {
            fence.emit_reset(ccb);
            running_target = 0u;
            ++rep.mid_chain_sob_resets;
        }
    };

    // Barrier 0 (always kAllGrps per P6-33): Head SOB reset (before any patcher TPC!) + Layer 0 Pre-MoE.
    rep.head_sob_reset = cfg.reset_sob_at_head;
    emit_chain_ref(pre_chains[0], kAllGrps, 4u, cfg.all_target, cfg.reset_sob_at_head, false);

    for (size_t l = 0u; l < layers.size(); ++l) {
        if (l > 0u) {
            emit_chain_ref(pre_chains[l], int_grps, int_ngrps, int_tgt, false, false);
        }
        const auto& st = layers[l];
        if (st.combined_single_fence) {
            // Combined GU+DN patcher before ONE single FENCE_WAIT(62, 1) per layer (40 fences total for 40L!).
            const uint32_t layer_tpcs = st.gu_patch_active_tpcs + st.dn_patch_active_tpcs;
            ccb.emit_alloc_barrier_v2(cfg.cg_index, int_tgt, int_grps, int_ngrps, true, true, 1u);
            maybe_mid_reset(layer_tpcs);
            emit_dispatch_ref(::ge::kScalGroupTpc, st.gu_patch_tpc, lb_tpc);
            emit_dispatch_ref(::ge::kScalGroupTpc, st.dn_patch_tpc, lb_tpc);
            emit_fence_for_tpcs(layer_tpcs);
            emit_dispatch_ref(::ge::kScalGroupMme, st.gu_wave_mme, lb_mme);
            ccb.emit_dispatch_barrier(int_grps, int_ngrps);
            ++out_outer_barriers;

            emit_chain_ref(mid_chains[l], int_grps, int_ngrps, int_tgt, false, false);

            // DN wave MME: already patched & fenced above before GU; ZERO extra patcher or fence!
            ccb.emit_alloc_barrier_v2(cfg.cg_index, int_tgt, int_grps, int_ngrps, true, true, 1u);
            emit_dispatch_ref(::ge::kScalGroupMme, st.dn_wave_mme, lb_mme);
            ccb.emit_dispatch_barrier(int_grps, int_ngrps);
            ++out_outer_barriers;
        } else {
            // Split 2-fence mode: Patch(GU)->Fence(62)->MME(GU) -> Mid-MoE -> Patch(DN)->Fence(62)->MME(DN).
            ccb.emit_alloc_barrier_v2(cfg.cg_index, int_tgt, int_grps, int_ngrps, true, true, 1u);
            maybe_mid_reset(st.gu_patch_active_tpcs);
            emit_dispatch_ref(::ge::kScalGroupTpc, st.gu_patch_tpc, lb_tpc);
            emit_fence_for_tpcs(st.gu_patch_active_tpcs);
            emit_dispatch_ref(::ge::kScalGroupMme, st.gu_wave_mme, lb_mme);
            ccb.emit_dispatch_barrier(int_grps, int_ngrps);
            ++out_outer_barriers;

            emit_chain_ref(mid_chains[l], int_grps, int_ngrps, int_tgt, false, false);

            ccb.emit_alloc_barrier_v2(cfg.cg_index, int_tgt, int_grps, int_ngrps, true, true, 1u);
            maybe_mid_reset(st.dn_patch_active_tpcs);
            emit_dispatch_ref(::ge::kScalGroupTpc, st.dn_patch_tpc, lb_tpc);
            emit_fence_for_tpcs(st.dn_patch_active_tpcs);
            emit_dispatch_ref(::ge::kScalGroupMme, st.dn_wave_mme, lb_mme);
            ccb.emit_dispatch_barrier(int_grps, int_ngrps);
            ++out_outer_barriers;
        }
    }

    // Final Tail Barrier (always kAllGrps for clean cross-stream handoff): Tail SOB reset + tail_chain.
    rep.tail_sob_reset = cfg.reset_sob_at_tail;
    emit_chain_ref(tail_chain, kAllGrps, 4u, cfg.all_target, false, cfg.reset_sob_at_tail);

    ccb.pad_to_256();
    if (ccb.has_error()) {
        return fail("build_embedded_wave_mme_ccb: CommandStreamBuilder error");
    }
    if (ccb.size() == 0u || (ccb.size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("build_embedded_wave_mme_ccb: CCB not 256B-aligned");
    }
    if (cfg.max_ccb_bytes > 0u && ccb.size() > cfg.max_ccb_bytes) {
        return fail("build_embedded_wave_mme_ccb: CCB size " + std::to_string(ccb.size()) +
                    " exceeds max_ccb_bytes " + std::to_string(cfg.max_ccb_bytes));
    }

    out_ccb = ccb.bytes();
    rep.outer_barriers  = out_outer_barriers;
    rep.total_ccb_bytes = static_cast<uint32_t>(out_ccb.size());
    if (out_report) *out_report = std::move(rep);
    return true;
}

// Structural byte-level verifier for a whole-model single-CCB embedded Path A stream.
// Proves:
//   - 256B alignment, size <= max_ccb_bytes, balanced ALLOC_BARRIER_V2 == DISPATCH_BARRIER
//   - Head SOB reset strictly BEFORE first patcher TPC; Tail SOB reset strictly AFTER final FENCE_WAIT;
//     Mid-chain SOB reset strictly when 0 patcher TPCs are pending (zero race!)
//   - Exact `sm=1` MON_PAY_ADDRL/H/DATA(MON_EXP_FENCE_UPDATE, fence_id!=63) -> MON_CONFIG -> MON_ARM
//     -> FENCE_WAIT(fence_id, 1) sequence with strictly monotonic SOB targets (<= 32767, zero wrap!)
//   - Strict P1-7 coherency: EVERY GU and DN Wave MME dispatch (`gu_mme_vas` / `dn_mme_vas`) is
//     strictly preceded by its patcher TPC (`gu_patch_vas` / `dn_patch_vas`) AND a releasing
//     `FENCE_WAIT(fence_id, 1)` with ZERO un-fenced patchers pending!
[[nodiscard]] inline bool verify_embedded_wave_mme_ccb_packets(
    const std::vector<uint8_t>& ccb_bytes,
    const WaveSchedFenceHandle& fence,
    uint32_t expected_layers,
    uint32_t expected_fences,
    const std::unordered_set<uint64_t>& gu_patch_vas,
    const std::unordered_set<uint64_t>& dn_patch_vas,
    const std::unordered_set<uint64_t>& gu_mme_vas,
    const std::unordered_set<uint64_t>& dn_mme_vas,
    uint32_t max_ccb_bytes = kDefaultCompute0MaxCcbBytes,
    WaveEmbeddedCcbVerifyReport* out_rep = nullptr,
    std::string* err = nullptr) {
    WaveEmbeddedCcbVerifyReport rep{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!fence.valid() ||
        fence.fence_id == static_cast<uint8_t>(::ge::kChainFenceId) ||
        fence.fence_id == kDefaultWaveFenceId) {
        return fail("verify_embedded_wave_mme_ccb_packets: invalid fence handle or forbidden fence_id (62/63)");
    }
    if (expected_layers == 0u || expected_fences == 0u) {
        return fail("verify_embedded_wave_mme_ccb_packets: expected_layers and expected_fences must be > 0");
    }
    if (ccb_bytes.empty() || (ccb_bytes.size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("verify_embedded_wave_mme_ccb_packets: CCB empty or not 256B-aligned");
    }
    if (max_ccb_bytes > 0u && ccb_bytes.size() > max_ccb_bytes) {
        return fail("verify_embedded_wave_mme_ccb_packets: CCB exceeds max_ccb_bytes");
    }

    const uint32_t addr_l_reg = fence.mon_reg_lbu_addr(kSmMonPayAddrLOff);
    const uint32_t addr_h_reg = fence.mon_reg_lbu_addr(kSmMonPayAddrHOff);
    const uint32_t data_reg   = fence.mon_reg_lbu_addr(kSmMonPayDataOff);
    const uint32_t cfg_reg    = fence.mon_reg_lbu_addr(kSmMonConfigOff);
    const uint32_t arm_reg    = fence.mon_reg_lbu_addr(kSmMonArmOff);
    const uint32_t sob_reg    = fence.sob_lbu_addr();

    ::ge::SchedMonExpFenceUpdate exp_upd{};
    exp_upd.opcode   = 0u;
    exp_upd.fence_id = fence.fence_id & 0x3Fu;
    uint32_t exp_pay_data = 0u;
    std::memcpy(&exp_pay_data, &exp_upd, sizeof(exp_pay_data));
    const uint32_t exp_mcfg = ::ge::make_g2_mon_config(fence.sob_id, 0u, false, false, false);

    enum class MonPhase : uint8_t {
        kIdle = 0u,
        kNeedAddrH,
        kNeedData,
        kNeedConfig,
        kNeedArm,
        kNeedFenceWait,
    };

    bool     in_barrier            = false;
    MonPhase mon_phase             = MonPhase::kIdle;
    uint64_t cur_tpc_base          = 0ULL;
    uint64_t cur_mme_base          = 0ULL;
    uint16_t prev_target           = 0u;
    uint32_t pending_patch_disps   = 0u;
    bool     gu_patch_pending      = false;
    bool     dn_patch_pending      = false;
    bool     gu_fenced_ready       = false;
    bool     dn_fenced_ready       = false;

    size_t pos = 0u;
    while (pos < ccb_bytes.size()) {
        if (pos + 4u > ccb_bytes.size()) {
            return fail("verify_embedded_wave_mme_ccb_packets: truncated command header");
        }
        const uint32_t w0 = detail::read_u32_le(ccb_bytes.data() + pos);
        const uint32_t op = w0 & 0x1Fu;

        if (op == ::ge::kOpNop) {
            ::ge::SchedCmdNop nop{};
            std::memcpy(&nop, ccb_bytes.data() + pos, sizeof(nop));
            const size_t nbytes = static_cast<size_t>(nop.padding_count + 1u) * 4u;
            if (pos + nbytes > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: NOP overruns CCB");
            }
            pos += nbytes;
            continue;
        }
        if (op == ::ge::kOpAllocBarrierV2) {
            if (pos + sizeof(::ge::SchedCmdAllocBarrierV2) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated ALLOC_BARRIER_V2");
            }
            if (in_barrier || mon_phase != MonPhase::kIdle) {
                return fail("verify_embedded_wave_mme_ccb_packets: nested ALLOC_BARRIER_V2 or incomplete MON sequence");
            }
            ::ge::SchedCmdAllocBarrierV2 ab{};
            std::memcpy(&ab, ccb_bytes.data() + pos, sizeof(ab));
            if (ab.b2b_exec_with_no_fence != 0u) {
                return fail("verify_embedded_wave_mme_ccb_packets: forbidden unfenced b2b_exec_with_no_fence=1");
            }
            in_barrier = true;
            ++rep.alloc_barriers;
            pos += sizeof(::ge::SchedCmdAllocBarrierV2);
            continue;
        }
        if (op == ::ge::kOpDispatchBarrier) {
            if (pos + sizeof(::ge::SchedCmdDispatchBarrier) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated DISPATCH_BARRIER");
            }
            if (!in_barrier || mon_phase != MonPhase::kIdle || pending_patch_disps != 0u) {
                return fail("verify_embedded_wave_mme_ccb_packets: DISPATCH_BARRIER outside barrier or with unfenced patcher");
            }
            in_barrier = false;
            ++rep.dispatch_barriers;
            pos += sizeof(::ge::SchedCmdDispatchBarrier);
            continue;
        }
        if (op == ::ge::kOpUpdateRecipeBaseV2) {
            if (pos + sizeof(::ge::SchedCmdUpdateRecipeBaseV2Hdr) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated UPDATE_RECIPE_BASE_V2");
            }
            ::ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, ccb_bytes.data() + pos, sizeof(hdr));
            const size_t nbytes = sizeof(hdr) + static_cast<size_t>(hdr.num_recipe_addrs) * sizeof(uint64_t);
            if (pos + nbytes > ccb_bytes.size() || hdr.num_recipe_addrs == 0u) {
                return fail("verify_embedded_wave_mme_ccb_packets: invalid UPDATE_RECIPE_BASE_V2");
            }
            uint64_t addr0 = 0ULL;
            std::memcpy(&addr0, ccb_bytes.data() + pos + sizeof(hdr), sizeof(addr0));
            for (uint32_t g = 0u; g < hdr.num_engine_group_type && g < 4u; ++g) {
                if (hdr.engine_group_type[g] == ::ge::kScalGroupTpc) cur_tpc_base = addr0;
                if (hdr.engine_group_type[g] == ::ge::kScalGroupMme) cur_mme_base = addr0;
            }
            pos += nbytes;
            continue;
        }
        if (op == ::ge::kOpDispatchComputeEcbListV3) {
            if (pos + sizeof(::ge::SchedCmdDispatchComputeEcbV3) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated DISPATCH_COMPUTE_ECB_LIST_V3");
            }
            if (!in_barrier || mon_phase != MonPhase::kIdle) {
                return fail("verify_embedded_wave_mme_ccb_packets: DISPATCH_ECB outside barrier or mid-MON sequence");
            }
            ::ge::SchedCmdDispatchComputeEcbV3 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.engine_group_type == ::ge::kScalGroupTpc) {
                ++rep.total_tpc_dispatches;
                const bool is_gu_p = (gu_patch_vas.count(cur_tpc_base) != 0u);
                const bool is_dn_p = (dn_patch_vas.count(cur_tpc_base) != 0u);
                if (is_gu_p || is_dn_p) {
                    if (rep.tail_reset_seen) {
                        return fail("verify_embedded_wave_mme_ccb_packets: patcher TPC emitted after tail SOB reset");
                    }
                    ++rep.patch_tpc_dispatches;
                    ++pending_patch_disps;
                    if (is_gu_p) {
                        gu_patch_pending = true;
                        gu_fenced_ready  = false;
                    }
                    if (is_dn_p) {
                        dn_patch_pending = true;
                        dn_fenced_ready  = false;
                    }
                }
            } else if (cmd.engine_group_type == ::ge::kScalGroupMme) {
                ++rep.total_mme_dispatches;
                const bool is_gu_m = (gu_mme_vas.count(cur_mme_base) != 0u);
                const bool is_dn_m = (dn_mme_vas.count(cur_mme_base) != 0u);
                if (is_gu_m) {
                    if (!gu_fenced_ready || pending_patch_disps != 0u) {
                        return fail("verify_embedded_wave_mme_ccb_packets: GU wave MME dispatched before FENCE_WAIT (P1-7!)");
                    }
                    gu_fenced_ready = false;
                    ++rep.wave_gu_dispatches;
                } else if (is_dn_m) {
                    if (!dn_fenced_ready || pending_patch_disps != 0u) {
                        return fail("verify_embedded_wave_mme_ccb_packets: DN wave MME dispatched before FENCE_WAIT (P1-7!)");
                    }
                    dn_fenced_ready = false;
                    ++rep.wave_dn_dispatches;
                }
            } else {
                return fail("verify_embedded_wave_mme_ccb_packets: unexpected engine group in DISPATCH_ECB");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpLbwWrite) {
            if (pos + sizeof(::ge::SchedCmdLbwWrite) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated LBW_WRITE");
            }
            if (!in_barrier) {
                return fail("verify_embedded_wave_mme_ccb_packets: LBW_WRITE outside barrier");
            }
            ::ge::SchedCmdLbwWrite cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.dst_addr == sob_reg && cmd.src_data == 0u) {
                if (mon_phase != MonPhase::kIdle || pending_patch_disps != 0u) {
                    return fail("verify_embedded_wave_mme_ccb_packets: SOB reset racing with in-flight patcher TPC!");
                }
                ++rep.sob_resets;
                prev_target = 0u;
                if (rep.patch_tpc_dispatches == 0u) {
                    if (rep.head_reset_seen) {
                        return fail("verify_embedded_wave_mme_ccb_packets: duplicate head SOB reset");
                    }
                    rep.head_reset_seen = true;
                } else if (rep.fence_waits < expected_fences) {
                    ++rep.mid_chain_resets;
                } else {
                    rep.tail_reset_seen = true;
                }
            } else if (mon_phase == MonPhase::kIdle && cmd.dst_addr == addr_l_reg &&
                       cmd.src_data == static_cast<uint32_t>(fence.sched_dccm_mq & 0xFFFFFFFFULL)) {
                if (pending_patch_disps == 0u) {
                    return fail("verify_embedded_wave_mme_ccb_packets: MON_ARM started without preceding patcher TPC");
                }
                mon_phase = MonPhase::kNeedAddrH;
            } else if (mon_phase == MonPhase::kNeedAddrH && cmd.dst_addr == addr_h_reg &&
                       cmd.src_data == static_cast<uint32_t>(fence.sched_dccm_mq >> 32)) {
                mon_phase = MonPhase::kNeedData;
            } else if (mon_phase == MonPhase::kNeedData && cmd.dst_addr == data_reg &&
                       cmd.src_data == exp_pay_data) {
                mon_phase = MonPhase::kNeedConfig;
            } else if (mon_phase == MonPhase::kNeedConfig && cmd.dst_addr == cfg_reg &&
                       cmd.src_data == exp_mcfg) {
                mon_phase = MonPhase::kNeedArm;
            } else if (mon_phase == MonPhase::kNeedArm && cmd.dst_addr == arm_reg) {
                const uint32_t sid_mask_sop = cmd.src_data & 0x1FFFFu;
                const uint32_t exp_low      = ::ge::make_g2_mon_arm(fence.sob_id, 0u, false) & 0x1FFFFu;
                if (sid_mask_sop != exp_low) {
                    return fail("verify_embedded_wave_mme_ccb_packets: MON_ARM sob_id/mask/GREQ mismatch");
                }
                const uint16_t tgt = static_cast<uint16_t>((cmd.src_data >> 17) & 0x7FFFu);
                if (tgt == 0u || tgt > kMaxGaudi2SobValue || tgt <= prev_target) {
                    return fail("verify_embedded_wave_mme_ccb_packets: non-monotonic or wrapped MON_ARM target");
                }
                prev_target = tgt;
                rep.peak_sob_target = std::max(rep.peak_sob_target, tgt);
                rep.decoded_arm_targets.push_back(tgt);
                ++rep.mon_arms;
                mon_phase = MonPhase::kNeedFenceWait;
            } else {
                return fail("verify_embedded_wave_mme_ccb_packets: unexpected LBW_WRITE addr/data/order");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpFenceWait) {
            if (pos + sizeof(::ge::SchedCmdFenceWait) > ccb_bytes.size()) {
                return fail("verify_embedded_wave_mme_ccb_packets: truncated FENCE_WAIT");
            }
            ::ge::SchedCmdFenceWait cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (mon_phase != MonPhase::kNeedFenceWait) {
                return fail("verify_embedded_wave_mme_ccb_packets: FENCE_WAIT out of sequence");
            }
            if (cmd.fence_id != (fence.fence_id & 0x3Fu) || cmd.target != 1u) {
                return fail("verify_embedded_wave_mme_ccb_packets: FENCE_WAIT fence_id or target != 1 mismatch");
            }
            ++rep.fence_waits;
            if (gu_patch_pending) {
                gu_fenced_ready  = true;
                gu_patch_pending = false;
            }
            if (dn_patch_pending) {
                dn_fenced_ready  = true;
                dn_patch_pending = false;
            }
            pending_patch_disps = 0u;
            mon_phase = MonPhase::kIdle;
            pos += sizeof(cmd);
            continue;
        }
        return fail("verify_embedded_wave_mme_ccb_packets: unknown Scheduler ARC opcode=" + std::to_string(op));
    }

    if (in_barrier || mon_phase != MonPhase::kIdle || pending_patch_disps != 0u ||
        rep.alloc_barriers == 0u || rep.alloc_barriers != rep.dispatch_barriers) {
        return fail("verify_embedded_wave_mme_ccb_packets: unbalanced barriers or dangling patcher/MON state");
    }
    if (rep.fence_waits != expected_fences || rep.mon_arms != expected_fences) {
        return fail("verify_embedded_wave_mme_ccb_packets: fence_waits/mon_arms mismatch");
    }
    if (rep.wave_gu_dispatches != expected_layers || rep.wave_dn_dispatches != expected_layers ||
        rep.patch_tpc_dispatches != expected_layers * 2u) {
        return fail("verify_embedded_wave_mme_ccb_packets: wave GU/DN or patch TPC dispatch count mismatch");
    }
    if (out_rep) *out_rep = std::move(rep);
    return true;
}

// ============================================================================
// 9. Step 2: Model-Agnostic Custom MME ARC `op9` Engine & Compiler Foundation
//    - Versioned ABI v2 (`0x40` B, `fw_v1`) & ABI v3 (`0x50` B + b_min_va/b_max_va
//      + 8-bit `wave_epoch` in `op9` `word0[31:24]`, `fw_v1.1`).
//    - `WaveOp9CtrlArena`: manages per-layer `BanzMoeCtrlBlock` slots, per-layer
//      `s_topk_ids_shared[L]` slots (zero cross-layer WAR hazard across 40/42/61+ L),
//      pinned `expert_b_table[L][wave]`, and `[b_min_va, b_max_va]` bounds for any
//      `(num_layers, num_experts, top_k, T)`.
//    - `build_static_op9_wave_image` + byte-for-byte `verify_static_op9_wave_image`.
// ============================================================================

inline constexpr uint32_t kBanzArcAbiVersionV2         = 2u;
inline constexpr uint32_t kBanzArcAbiVersionV3         = 3u;
inline constexpr uint32_t kBanzArcAbiVersionV4         = 4u;
inline constexpr uint32_t kEcbCmdBanzMoeExec           = ::ge::kEcbCmdBanzMoeExec;         // 9u
inline constexpr uint32_t kBanzMoeW0YieldBit           = ::ge::kBanzMoeW0YieldBit;         // 1u << 4
inline constexpr uint32_t kBanzMoeW0SwtcBit            = ::ge::kBanzMoeW0SwtcBit;          // 1u << 5
inline constexpr uint32_t kBanzMoeW0InterEbBit         = ::ge::kBanzMoeW0InterEbBit;       // 1u << 6
inline constexpr uint32_t kBanzMoeW0WaitSobBit         = ::ge::kBanzMoeW0WaitSobBit;       // 1u << 7
inline constexpr uint16_t kBanzMoeCtrlFlagTelem        = 1u << 0;
inline constexpr uint16_t kBanzMoeCtrlFlagBoundsCheck  = 1u << 1;                          // ABI v3 optional explicit flag
inline constexpr uint32_t kBanzArcMaxExperts           = 1024u;
inline constexpr uint32_t kBanzArcMaxSlots             = ::ge::kBanzArcMaxSlots;           // 256u
inline constexpr uint32_t kBanzArcMaxSobDcore          = ::ge::kBanzArcMaxSobDcore;        // 3u
inline constexpr uint32_t kBanzArcMaxSobIdV2           = ::ge::kBanzArcMaxSobIdV2;         // 1023u (`fw_v1`)
inline constexpr uint32_t kBanzArcMaxSobIdV3           = ::ge::kBanzArcMaxSobIdV3;         // 8191u (`fw_v1.1`, covers SM1 2554..2559!)
inline constexpr uint32_t kBanzArcMaxSobTarget         = ::ge::kBanzArcMaxSobTarget;       // 32767u
inline constexpr uint32_t kBanzArcCoreAddrMinGlobal    = ::ge::kBanzArcCoreAddrMinGlobal;  // 0x40000000u
inline constexpr uint32_t kBanzArcCoreAddrMaxGlobal    = ::ge::kBanzArcCoreAddrMaxGlobal;  // 0x7FFFFFFFu
inline constexpr uint32_t kBanzGaudi2SmSobBase         = 0xF4100000u;
inline constexpr uint16_t kRegMmeUserData              = 0xB2A0u;                          // dw[166] (RMW BF16 ADD = 0x03F0340D)
inline constexpr uint32_t kRmwBf16AddUserDataVal       = ::ge::kBanzMmeRmwBf16AddUserData; // 0x03F0340Du

enum class WaveOp9AbiVersion : uint8_t {
    kV2FwV1   = 2u, // Proven `fw_v1` (64 B / 0x40 B ctrl block, sob_id <= 1023, word0[31:24] == 0)
    kV3FwV1_1 = 3u, // Hardened `fw_v1.1` (80 B / 0x50 B ctrl block + b_min_va/b_max_va + 8-bit wave_epoch, sob_id <= 8191)
    kV4FwV1_2 = 4u, // Burst-EID + zero-DMA stride `fw_v1.2` (96 B / 0x60 B ctrl block + b_base_va/expert_stride, sob_id <= 8191)
};

[[nodiscard]] inline constexpr uint32_t wave_op9_ctrl_block_bytes(WaveOp9AbiVersion abi) noexcept {
    if (abi == WaveOp9AbiVersion::kV2FwV1) return ::ge::kBanzArcCtrlBlockBytesV2;
    if (abi == WaveOp9AbiVersion::kV3FwV1_1) return ::ge::kBanzArcCtrlBlockBytesV3;
    return ::ge::kBanzArcCtrlBlockBytesV4;
}

[[nodiscard]] inline constexpr uint32_t wave_op9_max_sob_id(WaveOp9AbiVersion abi) noexcept {
    return (abi == WaveOp9AbiVersion::kV2FwV1) ? kBanzArcMaxSobIdV2 : kBanzArcMaxSobIdV3;
}

// Exact Gaudi 2 MME Engine ARC direct LBW Sync Manager SOB address:
// `0xF4100000 + (dcore << 21) + (sob_id << 2)`.
[[nodiscard]] inline constexpr uint32_t gaudi2_arc_lbw_sob_addr(uint8_t dcore, uint16_t sob_id) noexcept {
    return kBanzGaudi2SmSobBase
         + (static_cast<uint32_t>(dcore) << 21)
         + (static_cast<uint32_t>(sob_id) << 2);
}

// 15-bit hardware SOB target wrapping (`0..32767`).
[[nodiscard]] inline constexpr uint16_t wrap_sob_target_15b(uint32_t cumulative_target) noexcept {
    return static_cast<uint16_t>(cumulative_target & 0x7FFFu);
}

// Wrap-safe 15-bit signed-distance reach predicate matching `banz_moe_handler.c`:
// returns true iff `hw_val` is at or ahead of `target` within half the 15-bit ring (`< 0x4000`).
[[nodiscard]] inline constexpr bool sob_reached_wrap_safe(uint16_t hw_val, uint16_t target) noexcept {
    return (((static_cast<uint32_t>(hw_val) - static_cast<uint32_t>(target)) & 0x7FFFu) < 0x4000u);
}

// 8-byte Static ECB command `ECB_CMD_BANZ_MOE_EXEC` (`op9`).
struct BanzEngCmdMoeExec {
    uint32_t word0          = 0u; // [3:0]=9,[4]=yield,[5]=swtc,[6]=inter_eb,[7]=wait_sob,[15:8]=cpu,[23:16]=slot,[31:24]=epoch
    uint32_t ctrl_core_addr = 0u; // 8B-aligned 32-bit ARC core_address in [hbm_min..hbm_max]
};
static_assert(sizeof(BanzEngCmdMoeExec) == 8u, "BanzEngCmdMoeExec must be 8 bytes");

[[nodiscard]] inline constexpr uint32_t encode_op9_word0(
    uint8_t cpu_index,
    uint8_t slot_idx,
    bool yield,
    bool swtc,
    bool inter_eb,
    bool wait_sob,
    uint8_t wave_epoch = 0u) noexcept {
    uint32_t w0 = kEcbCmdBanzMoeExec;
    if (yield)    w0 |= kBanzMoeW0YieldBit;
    if (swtc)     w0 |= kBanzMoeW0SwtcBit;
    if (inter_eb) w0 |= kBanzMoeW0InterEbBit;
    if (wait_sob) w0 |= kBanzMoeW0WaitSobBit;
    w0 |= (static_cast<uint32_t>(cpu_index)  & 0xFFu) << 8;
    w0 |= (static_cast<uint32_t>(slot_idx)   & 0xFFu) << 16;
    w0 |= (static_cast<uint32_t>(wave_epoch) & 0xFFu) << 24;
    return w0;
}

// Exact 64-byte (`0x40` B) ABI v2 control block matching silicon-proven `fw_v1/eng_mme_cmpt.bin`.
struct BanzMoeCtrlBlockV2 {
    uint32_t abi_version          = kBanzArcAbiVersionV2; // +0x00: MUST equal 2
    uint32_t struct_size          = 0x40u;                // +0x04: MUST equal 64
    uint32_t expert_ids_core_addr = 0u;                   // +0x08: 8B-aligned core_address of int32_t[num_slots]
    uint32_t expert_tbl_core_addr = 0u;                   // +0x0C: 8B-aligned core_address of uint64_t[num_experts]
    uint32_t num_experts          = 0u;                   // +0x10: 1..1024
    uint32_t num_slots            = 0u;                   // +0x14: 1..256
    uint32_t hbm_min_core_addr    = 0u;                   // +0x18: inclusive lower bound (>= 0x40000000)
    uint32_t hbm_max_core_addr    = 0u;                   // +0x1C: inclusive upper bound (<= 0x7FFFFFFF)
    uint8_t  sob_dcore            = 1u;                   // +0x20: 0..3 (SM1 = 1)
    uint8_t  wait_sob             = 0u;                   // +0x21: 0 or 1
    uint16_t sob_id               = 0u;                   // +0x22: 0..1023
    uint16_t sob_target           = 0u;                   // +0x24: 0..32767 (15-bit wrap-safe)
    uint16_t flags                = 0u;                   // +0x26: kBanzMoeCtrlFlagTelem
    uint32_t wave_nonce           = 0u;                   // +0x28: host-supplied wave nonce
    uint32_t reserved0            = 0u;                   // +0x2C: MUST be 0
    int64_t  delta_b[2]           = {0, 0};               // +0x30..0x3F: signed per-engine delta_b
};
static_assert(sizeof(BanzMoeCtrlBlockV2) == 0x40u, "BanzMoeCtrlBlockV2 must be exactly 64 bytes (0x40)");

// Exact 80-byte (`0x50` B) ABI v3 control block matching hardened `fw_v1.1/eng_mme_cmpt.bin`.
// Strictly extends V2 (+0x00..+0x3F identical) with internal P2-10 `[b_min_va, b_max_va]` VA bounds
// and internal P2-1 8-bit `wave_epoch` (`wave_nonce & 0xFFu` matched against `op9 word0[31:24]`).
struct BanzMoeCtrlBlockV3 {
    uint32_t abi_version          = kBanzArcAbiVersionV3; // +0x00: MUST equal 3
    uint32_t struct_size          = 0x50u;                // +0x04: MUST equal 80
    uint32_t expert_ids_core_addr = 0u;                   // +0x08: 8B-aligned core_address of int32_t[num_slots]
    uint32_t expert_tbl_core_addr = 0u;                   // +0x0C: 8B-aligned core_address of uint64_t[num_experts]
    uint32_t num_experts          = 0u;                   // +0x10: 1..1024
    uint32_t num_slots            = 0u;                   // +0x14: 1..256
    uint32_t hbm_min_core_addr    = 0u;                   // +0x18: inclusive lower bound (>= 0x40000000)
    uint32_t hbm_max_core_addr    = 0u;                   // +0x1C: inclusive upper bound (<= 0x7FFFFFFF)
    uint8_t  sob_dcore            = 1u;                   // +0x20: 0..3 (SM1 = 1)
    uint8_t  wait_sob             = 0u;                   // +0x21: 0 or 1
    uint16_t sob_id               = 0u;                   // +0x22: 0..8191 (covers SM1 PreparedChain SOBs!)
    uint16_t sob_target           = 0u;                   // +0x24: 0..32767 (15-bit wrap-safe)
    uint16_t flags                = 0u;                   // +0x26: kBanzMoeCtrlFlagTelem | kBanzMoeCtrlFlagBoundsCheck
    uint32_t wave_nonce           = 0u;                   // +0x28: wave nonce (low 8b == op9 word0[31:24] wave_epoch)
    uint32_t reserved0            = 0u;                   // +0x2C: MUST be 0
    int64_t  delta_b[2]           = {0, 0};               // +0x30..0x3F: signed per-engine delta_b
    uint64_t b_min_va             = 0ULL;                 // +0x40: inclusive min allowed eff_b VA (internal P2-10)
    uint64_t b_max_va             = 0ULL;                 // +0x48: inclusive max allowed eff_b VA (internal P2-10)
};
static_assert(sizeof(BanzMoeCtrlBlockV3) == 0x50u, "BanzMoeCtrlBlockV3 must be exactly 80 bytes (0x50)");

// Exact 96-byte (`0x60` B) ABI v4 control block matching `fw_v1.2/banz_arc_abi.h` (Burst-EID + Zero-DMA Stride).
// Strictly extends V3 (+0x00..+0x4F identical) with `b_base_va` (+0x50) and `expert_stride` (+0x58).
struct BanzMoeCtrlBlockV4 {
    uint32_t abi_version          = kBanzArcAbiVersionV4; // +0x00: MUST equal 4
    uint32_t struct_size          = 0x60u;                // +0x04: MUST equal 96
    uint32_t expert_ids_core_addr = 0u;                   // +0x08: 8B-aligned core_address of int32_t[num_slots]
    uint32_t expert_tbl_core_addr = 0u;                   // +0x0C: 8B-aligned core_address of uint64_t[num_experts] (when expert_stride==0)
    uint32_t num_experts          = 0u;                   // +0x10: 1..1024
    uint32_t num_slots            = 0u;                   // +0x14: 1..256
    uint32_t hbm_min_core_addr    = 0u;                   // +0x18: inclusive lower bound (>= 0x40000000)
    uint32_t hbm_max_core_addr    = 0u;                   // +0x1C: inclusive upper bound (<= 0x7FFFFFFF)
    uint8_t  sob_dcore            = 1u;                   // +0x20: 0..3 (SM1 = 1)
    uint8_t  wait_sob             = 0u;                   // +0x21: 0 or 1
    uint16_t sob_id               = 0u;                   // +0x22: 0..8191
    uint16_t sob_target           = 0u;                   // +0x24: 0..32767 (15-bit wrap-safe)
    uint16_t flags                = 0u;                   // +0x26: kBanzMoeCtrlFlagTelem ONLY (unknown bits rejected by fw_v1.2)
    uint32_t wave_nonce           = 0u;                   // +0x28: wave nonce (low 8b == op9 word0[31:24] wave_epoch)
    uint32_t reserved0            = 0u;                   // +0x2C: MUST be 0
    int64_t  delta_b[2]           = {0, 0};               // +0x30..0x3F: signed per-engine delta_b
    uint64_t b_min_va             = 0ULL;                 // +0x40: inclusive min allowed eff_b VA (internal P2-10)
    uint64_t b_max_va             = 0ULL;                 // +0x48: inclusive max allowed eff_b VA (internal P2-10)
    uint64_t b_base_va            = 0ULL;                 // +0x50: base HBM VA of contiguous expert weight tensor (required when expert_stride!=0)
    uint64_t expert_stride        = 0ULL;                 // +0x58: byte stride between experts (0 = legacy table DMA; !=0 = zero-DMA stride math)
};
static_assert(sizeof(BanzMoeCtrlBlockV4) == 0x60u, "BanzMoeCtrlBlockV4 must be exactly 96 bytes (0x60)");
static_assert(offsetof(BanzMoeCtrlBlockV4, abi_version)          == 0x00u, "BanzMoeCtrlBlockV4.abi_version offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, struct_size)          == 0x04u, "BanzMoeCtrlBlockV4.struct_size offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, expert_ids_core_addr) == 0x08u, "BanzMoeCtrlBlockV4.expert_ids_core_addr offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, expert_tbl_core_addr) == 0x0Cu, "BanzMoeCtrlBlockV4.expert_tbl_core_addr offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, num_experts)          == 0x10u, "BanzMoeCtrlBlockV4.num_experts offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, num_slots)            == 0x14u, "BanzMoeCtrlBlockV4.num_slots offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, hbm_min_core_addr)    == 0x18u, "BanzMoeCtrlBlockV4.hbm_min_core_addr offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, hbm_max_core_addr)    == 0x1Cu, "BanzMoeCtrlBlockV4.hbm_max_core_addr offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, sob_dcore)            == 0x20u, "BanzMoeCtrlBlockV4.sob_dcore offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, wait_sob)             == 0x21u, "BanzMoeCtrlBlockV4.wait_sob offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, sob_id)               == 0x22u, "BanzMoeCtrlBlockV4.sob_id offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, sob_target)           == 0x24u, "BanzMoeCtrlBlockV4.sob_target offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, flags)                == 0x26u, "BanzMoeCtrlBlockV4.flags offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, wave_nonce)           == 0x28u, "BanzMoeCtrlBlockV4.wave_nonce offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, reserved0)            == 0x2Cu, "BanzMoeCtrlBlockV4.reserved0 offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, delta_b)              == 0x30u, "BanzMoeCtrlBlockV4.delta_b offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, b_min_va)             == 0x40u, "BanzMoeCtrlBlockV4.b_min_va offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, b_max_va)             == 0x48u, "BanzMoeCtrlBlockV4.b_max_va offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, b_base_va)            == 0x50u, "BanzMoeCtrlBlockV4.b_base_va offset");
static_assert(offsetof(BanzMoeCtrlBlockV4, expert_stride)        == 0x58u, "BanzMoeCtrlBlockV4.expert_stride offset");

namespace detail {

[[nodiscard]] inline constexpr bool arc_core_range_ok(
    uint32_t addr, uint32_t len, uint32_t lo, uint32_t hi) noexcept {
    if (len == 0u || lo > hi || addr < lo || addr > hi) return false;
    return (len - 1u) <= (hi - addr);
}

[[nodiscard]] inline constexpr uint64_t align_up_u64_op9(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline void append_u32_le_op9(std::vector<uint8_t>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

inline void ensure_ecb_chunk_fit_op9(std::vector<uint8_t>& s, size_t cmd_bytes) {
    const size_t rem = s.size() % ::ge::kEcbChunkBytes;
    if (rem != 0u && rem + cmd_bytes > ::ge::kEcbChunkBytes) {
        const size_t pad_bytes = ::ge::kEcbChunkBytes - rem;
        const uint32_t pad_dw  = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
        ::ge::EngCmdNop nop{};
        nop.cmd_type = ::ge::kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le_op9(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
}

inline void finish_ecb_stream_op9(std::vector<uint8_t>& s, uint32_t min_chunks = 1u) {
    const size_t rem = s.size() % ::ge::kEcbChunkBytes;
    if (rem != 0u) {
        const size_t pad_bytes = ::ge::kEcbChunkBytes - rem;
        const uint32_t pad_dw  = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
        ::ge::EngCmdNop nop{};
        nop.cmd_type = ::ge::kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le_op9(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
    const size_t target_bytes = static_cast<size_t>(min_chunks) * ::ge::kEcbChunkBytes;
    while (s.size() < target_bytes) {
        const uint32_t pad_dw = (::ge::kEcbChunkBytes / 4u) - 1u;
        ::ge::EngCmdNop nop{};
        nop.cmd_type = ::ge::kEcbNop;
        nop.padding  = pad_dw & 0x007FFFFFu;
        uint32_t w = 0u;
        std::memcpy(&w, &nop, sizeof(w));
        append_u32_le_op9(s, w);
        s.insert(s.end(), static_cast<size_t>(pad_dw) * 4u, 0u);
    }
    ::ge::EngCmdListSize hdr{};
    hdr.cmd_type       = ::ge::kEcbListSize;
    hdr.topology_start = 1u;
    hdr.list_size      = static_cast<uint32_t>(s.size()) & 0x00FFFFFFu;
    std::memcpy(s.data(), &hdr, sizeof(hdr));
}

template <typename CtrlT>
[[nodiscard]] inline bool validate_moe_ctrl_common(
    const CtrlT& c,
    uint32_t expected_abi,
    uint32_t expected_size,
    uint16_t allowed_flags,
    uint32_t max_sob_id,
    uint32_t ctrl_core_addr,
    std::string* err,
    bool require_expert_tbl = true) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (c.abi_version != expected_abi) {
        return fail("BanzMoeCtrlBlock abi_version mismatch");
    }
    if (c.struct_size != expected_size) {
        return fail("BanzMoeCtrlBlock struct_size mismatch");
    }
    if (c.reserved0 != 0u) {
        return fail("BanzMoeCtrlBlock reserved0 must be 0");
    }
    if ((c.flags & static_cast<uint16_t>(~allowed_flags)) != 0u) {
        return fail("BanzMoeCtrlBlock unknown flag bits set");
    }
    if (c.num_experts == 0u || c.num_experts > kBanzArcMaxExperts) {
        return fail("BanzMoeCtrlBlock num_experts out of [1, 1024]");
    }
    if (c.num_slots == 0u || c.num_slots > kBanzArcMaxSlots) {
        return fail("BanzMoeCtrlBlock num_slots out of [1, 256]");
    }
    if (c.hbm_min_core_addr < kBanzArcCoreAddrMinGlobal ||
        c.hbm_max_core_addr > kBanzArcCoreAddrMaxGlobal ||
        c.hbm_min_core_addr > c.hbm_max_core_addr) {
        return fail("BanzMoeCtrlBlock hbm core window out of [0x40000000, 0x7FFFFFFF]");
    }
    if ((ctrl_core_addr & 7u) != 0u ||
        !arc_core_range_ok(ctrl_core_addr, expected_size, c.hbm_min_core_addr, c.hbm_max_core_addr)) {
        return fail("BanzMoeCtrlBlock ctrl_core_addr unaligned or outside hbm window");
    }
    const uint32_t eid_bytes = ((c.num_slots + 1u) & ~1u) << 2;
    if ((c.expert_ids_core_addr & 7u) != 0u ||
        !arc_core_range_ok(c.expert_ids_core_addr, eid_bytes, c.hbm_min_core_addr, c.hbm_max_core_addr)) {
        return fail("BanzMoeCtrlBlock expert_ids_core_addr unaligned or outside hbm window");
    }
    if (require_expert_tbl) {
        const uint32_t tbl_bytes = c.num_experts << 3;
        if ((c.expert_tbl_core_addr & 7u) != 0u ||
            !arc_core_range_ok(c.expert_tbl_core_addr, tbl_bytes, c.hbm_min_core_addr, c.hbm_max_core_addr)) {
            return fail("BanzMoeCtrlBlock expert_tbl_core_addr unaligned or outside hbm window");
        }
    }
    if (c.sob_dcore > kBanzArcMaxSobDcore || c.sob_id > max_sob_id ||
        c.sob_target > kBanzArcMaxSobTarget || c.wait_sob > 1u) {
        return fail("BanzMoeCtrlBlock SOB field out of bounds");
    }
    return true;
}

} // namespace detail

[[nodiscard]] inline bool validate_moe_ctrl_block_v2(
    const BanzMoeCtrlBlockV2& c,
    uint32_t ctrl_core_addr,
    std::string* err = nullptr) {
    return detail::validate_moe_ctrl_common(
        c, kBanzArcAbiVersionV2, 0x40u, kBanzMoeCtrlFlagTelem, kBanzArcMaxSobIdV2, ctrl_core_addr, err);
}

[[nodiscard]] inline bool validate_moe_ctrl_block_v3(
    const BanzMoeCtrlBlockV3& c,
    uint32_t ctrl_core_addr,
    std::string* err = nullptr) {
    constexpr uint16_t kAllowedV3Flags = static_cast<uint16_t>(kBanzMoeCtrlFlagTelem | kBanzMoeCtrlFlagBoundsCheck);
    if (!detail::validate_moe_ctrl_common(
            c, kBanzArcAbiVersionV3, 0x50u, kAllowedV3Flags, kBanzArcMaxSobIdV3, ctrl_core_addr, err)) {
        return false;
    }
    if (c.b_min_va == 0ULL || c.b_max_va < c.b_min_va) {
        if (err) *err = "BanzMoeCtrlBlockV3 requires non-zero b_min_va <= b_max_va (internal P2-10)";
        return false;
    }
    return true;
}

[[nodiscard]] inline bool validate_moe_ctrl_block_v4(
    const BanzMoeCtrlBlockV4& c,
    uint32_t ctrl_core_addr,
    std::string* err = nullptr) {
    // Matches `fw_v1.2/banz_moe_handler.c:banz_validate_ctrl` byte-for-byte:
    //   - flags strictly allows kBanzMoeCtrlFlagTelem ONLY
    //   - expert_stride != 0: requires b_base_va != 0, no 64b overflow in b_base_va + (E-1)*stride,
    //     and endpoints shifted by delta_b[0..1] inside [b_min_va, b_max_va] without wrap
    //   - expert_stride == 0: requires b_base_va == 0 and valid 8B-aligned expert_tbl_core_addr
    const bool need_tbl = (c.expert_stride == 0ULL);
    if (!detail::validate_moe_ctrl_common(
            c, kBanzArcAbiVersionV4, 0x60u, kBanzMoeCtrlFlagTelem, kBanzArcMaxSobIdV3,
            ctrl_core_addr, err, need_tbl)) {
        return false;
    }
    if (c.b_min_va == 0ULL || c.b_max_va < c.b_min_va) {
        if (err) *err = "BanzMoeCtrlBlockV4 requires non-zero b_min_va <= b_max_va (internal P2-10)";
        return false;
    }
    if (c.expert_stride != 0ULL) {
        if (c.b_base_va == 0ULL) {
            if (err) *err = "BanzMoeCtrlBlockV4 stride mode requires non-zero b_base_va";
            return false;
        }
        const uint64_t max_idx = static_cast<uint64_t>(c.num_experts - 1u);
        if (max_idx > std::numeric_limits<uint64_t>::max() / c.expert_stride) {
            if (err) *err = "BanzMoeCtrlBlockV4 (num_experts - 1) * expert_stride overflows uint64";
            return false;
        }
        const uint64_t max_off = max_idx * c.expert_stride;
        if (max_off > std::numeric_limits<uint64_t>::max() - c.b_base_va) {
            if (err) *err = "BanzMoeCtrlBlockV4 b_base_va + (num_experts - 1) * expert_stride overflows uint64";
            return false;
        }
        const uint64_t endpoints[2] = {c.b_base_va, c.b_base_va + max_off};
        for (uint64_t base_b : endpoints) {
            for (int64_t d : c.delta_b) {
                const uint64_t eff_b = base_b + static_cast<uint64_t>(d);
                const bool wrapped = (d >= 0) ? (eff_b < base_b) : (eff_b > base_b);
                if (wrapped || eff_b < c.b_min_va || eff_b > c.b_max_va) {
                    if (err) *err = "BanzMoeCtrlBlockV4 stride range + delta_b wraps or falls outside [b_min_va, b_max_va]";
                    return false;
                }
            }
        }
    } else if (c.b_base_va != 0ULL) {
        if (err) *err = "BanzMoeCtrlBlockV4 legacy table mode (expert_stride==0) requires b_base_va == 0";
        return false;
    }
    return true;
}

[[nodiscard]] inline BanzMoeCtrlBlockV3 to_ctrl_block_v3(const BanzMoeCtrlBlockV4& v4) noexcept {
    BanzMoeCtrlBlockV3 v3{};
    v3.abi_version          = kBanzArcAbiVersionV3;
    v3.struct_size          = 0x50u;
    v3.expert_ids_core_addr = v4.expert_ids_core_addr;
    v3.expert_tbl_core_addr = v4.expert_tbl_core_addr;
    v3.num_experts          = v4.num_experts;
    v3.num_slots            = v4.num_slots;
    v3.hbm_min_core_addr    = v4.hbm_min_core_addr;
    v3.hbm_max_core_addr    = v4.hbm_max_core_addr;
    v3.sob_dcore            = v4.sob_dcore;
    v3.wait_sob             = v4.wait_sob;
    v3.sob_id               = v4.sob_id;
    v3.sob_target           = v4.sob_target;
    v3.flags                = v4.flags;
    v3.wave_nonce           = v4.wave_nonce;
    v3.reserved0            = 0u;
    v3.delta_b[0]           = v4.delta_b[0];
    v3.delta_b[1]           = v4.delta_b[1];
    v3.b_min_va             = v4.b_min_va;
    v3.b_max_va             = v4.b_max_va;
    return v3;
}

[[nodiscard]] inline BanzMoeCtrlBlockV2 to_ctrl_block_v2(const BanzMoeCtrlBlockV3& v3) noexcept {
    BanzMoeCtrlBlockV2 v2{};
    v2.abi_version          = kBanzArcAbiVersionV2;
    v2.struct_size          = 0x40u;
    v2.expert_ids_core_addr = v3.expert_ids_core_addr;
    v2.expert_tbl_core_addr = v3.expert_tbl_core_addr;
    v2.num_experts          = v3.num_experts;
    v2.num_slots            = v3.num_slots;
    v2.hbm_min_core_addr    = v3.hbm_min_core_addr;
    v2.hbm_max_core_addr    = v3.hbm_max_core_addr;
    v2.sob_dcore            = v3.sob_dcore;
    v2.wait_sob             = v3.wait_sob;
    v2.sob_id               = v3.sob_id;
    v2.sob_target           = v3.sob_target;
    v2.flags                = static_cast<uint16_t>(v3.flags & kBanzMoeCtrlFlagTelem);
    v2.wave_nonce           = v3.wave_nonce;
    v2.reserved0            = 0u;
    v2.delta_b[0]           = v3.delta_b[0];
    v2.delta_b[1]           = v3.delta_b[1];
    return v2;
}

[[nodiscard]] inline BanzMoeCtrlBlockV2 to_ctrl_block_v2(const BanzMoeCtrlBlockV4& v4) noexcept {
    return to_ctrl_block_v2(to_ctrl_block_v3(v4));
}

// Model-agnostic `hbm_shared` arena manager for Custom MME ARC `op9` MoE waves.
// Supports Qwen4 (40L, E=256, K=8), GLM-5.3 (42L, E=256..288, K=8), DeepSeek (61L, E=256, K=8),
// MiniMax, Ernie, Ling, Step, and any future MoE architecture (`num_layers <= 256, E <= 1024, U <= 256`).
struct WaveOp9ArenaConfig {
    uint32_t          num_layers           = 40u;
    uint32_t          num_experts          = 256u;
    uint32_t          top_k                = 8u;
    uint32_t          max_tokens           = 8u;   // T; num_slots = top_k * max_tokens <= 256
    uint32_t          waves_per_layer      = 2u;   // 0 = gate_up, 1 = down (1..4 supported)
    uint32_t          acts_per_wave        = 1u;   // 1 for native MME; >1 for multi-activation shapes
    uint32_t          topk_ring_depth      = 1u;   // >=1 per-layer dedicated topk slices (eliminates WAR hazards!)
    WaveOp9AbiVersion abi_version          = WaveOp9AbiVersion::kV3FwV1_1;
    uint32_t          arena_base_core_addr = 0x41000000u; // 64B-aligned ARC core_address in hbm_shared
    uint64_t          arena_base_dev_va    = 0x100041000000ULL; // Corresponding 64-bit device_address
    uint16_t          ctrl_flags           = 0u;
    uint32_t          base_wave_nonce      = 0x1001u;
};

class WaveOp9CtrlArena {
public:
    [[nodiscard]] bool init(const WaveOp9ArenaConfig& cfg, std::string* err = nullptr) {
        reset();
        auto fail = [&](const std::string& msg) -> bool {
            reset();
            if (err) *err = msg;
            return false;
        };
        if (cfg.num_layers == 0u || cfg.num_layers > 256u) {
            return fail("WaveOp9CtrlArena: num_layers out of [1, 256]");
        }
        if (cfg.num_experts == 0u || cfg.num_experts > kBanzArcMaxExperts) {
            return fail("WaveOp9CtrlArena: num_experts out of [1, 1024]");
        }
        if (cfg.top_k == 0u || cfg.max_tokens == 0u) {
            return fail("WaveOp9CtrlArena: top_k and max_tokens must be >= 1");
        }
        const uint64_t slots64 = static_cast<uint64_t>(cfg.top_k) * static_cast<uint64_t>(cfg.max_tokens);
        if (slots64 == 0ULL || slots64 > kBanzArcMaxSlots) {
            return fail("WaveOp9CtrlArena: top_k * max_tokens exceeds kBanzArcMaxSlots (256)");
        }
        if (cfg.waves_per_layer == 0u || cfg.waves_per_layer > 4u) {
            return fail("WaveOp9CtrlArena: waves_per_layer out of [1, 4]");
        }
        if (cfg.acts_per_wave == 0u || cfg.acts_per_wave > 16u) {
            return fail("WaveOp9CtrlArena: acts_per_wave out of [1, 16]");
        }
        if (cfg.topk_ring_depth == 0u || cfg.topk_ring_depth > 8u) {
            return fail("WaveOp9CtrlArena: topk_ring_depth out of [1, 8]");
        }
        if ((cfg.arena_base_core_addr & 63u) != 0u ||
            cfg.arena_base_core_addr < kBanzArcCoreAddrMinGlobal ||
            cfg.arena_base_core_addr > kBanzArcCoreAddrMaxGlobal) {
            return fail("WaveOp9CtrlArena: arena_base_core_addr must be 64B-aligned in [0x40000000, 0x7FFFFFFF]");
        }
        if (cfg.arena_base_dev_va == 0ULL || (cfg.arena_base_dev_va & 63ULL) != 0ULL) {
            return fail("WaveOp9CtrlArena: arena_base_dev_va must be non-zero and 64B-aligned");
        }
        const uint16_t allowed_flags = (cfg.abi_version == WaveOp9AbiVersion::kV3FwV1_1)
                                           ? static_cast<uint16_t>(kBanzMoeCtrlFlagTelem | kBanzMoeCtrlFlagBoundsCheck)
                                           : kBanzMoeCtrlFlagTelem;
        if ((cfg.ctrl_flags & static_cast<uint16_t>(~allowed_flags)) != 0u) {
            return fail("WaveOp9CtrlArena: invalid ctrl_flags for selected ABI version");
        }

        cfg_       = cfg;
        num_slots_ = static_cast<uint32_t>(slots64);

        // Region A: per-layer `s_topk_ids_shared[L][ring_slot]` (64B-aligned slices, >= 8B).
        const uint32_t raw_topk_bytes = ((num_slots_ + 1u) & ~1u) * static_cast<uint32_t>(sizeof(int32_t));
        topk_slice_stride_ = static_cast<uint32_t>(detail::align_up_u64_op9(std::max<uint32_t>(8u, raw_topk_bytes), 64ULL));
        topk_region_off_   = 0u;
        const uint64_t topk_region_bytes = static_cast<uint64_t>(cfg.num_layers) * cfg.topk_ring_depth * topk_slice_stride_;

        // Region B: per-layer/wave pinned `expert_b_table[L][wave]` (64B-aligned).
        tbl_stride_     = static_cast<uint32_t>(detail::align_up_u64_op9(static_cast<uint64_t>(cfg.num_experts) * 8ULL, 64ULL));
        tbl_region_off_ = static_cast<uint32_t>(detail::align_up_u64_op9(topk_region_off_ + topk_region_bytes, 64ULL));
        const uint64_t tbl_region_bytes = static_cast<uint64_t>(cfg.num_layers) * cfg.waves_per_layer * tbl_stride_;

        // Region C: per-layer/wave/act `BanzMoeCtrlBlock` slots (exact 0x40 B for V2, 0x50 B for V3).
        ctrl_stride_     = wave_op9_ctrl_block_bytes(cfg.abi_version);
        ctrl_region_off_ = static_cast<uint32_t>(detail::align_up_u64_op9(tbl_region_off_ + tbl_region_bytes, 64ULL));
        const uint64_t total_ctrls =
            static_cast<uint64_t>(cfg.num_layers) * cfg.waves_per_layer * cfg.acts_per_wave;
        const uint64_t ctrl_region_bytes = total_ctrls * ctrl_stride_;
        const uint64_t total_bytes64     = detail::align_up_u64_op9(ctrl_region_off_ + ctrl_region_bytes, 256ULL);

        if (total_bytes64 == 0ULL || total_bytes64 > 0x3FFFFFFFULL ||
            !detail::arc_core_range_ok(cfg.arena_base_core_addr, static_cast<uint32_t>(total_bytes64),
                                       kBanzArcCoreAddrMinGlobal, kBanzArcCoreAddrMaxGlobal)) {
            return fail("WaveOp9CtrlArena: arena overflows 32-bit ARC hbm_shared window");
        }
        if (total_bytes64 > std::numeric_limits<uint64_t>::max() - cfg.arena_base_dev_va) {
            return fail("WaveOp9CtrlArena: 64-bit device_address overflow");
        }

        hbm_min_core_addr_ = cfg.arena_base_core_addr;
        hbm_max_core_addr_ = cfg.arena_base_core_addr + static_cast<uint32_t>(total_bytes64) - 1u;
        host_image_.assign(static_cast<size_t>(total_bytes64), 0u);
        ctrls_v4_.resize(static_cast<size_t>(total_ctrls));

        // Initialize every ctrl block slot with deterministic non-overlapping core addresses & nonces.
        uint32_t seq = 0u;
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            for (uint32_t w = 0u; w < cfg.waves_per_layer; ++w) {
                for (uint32_t a = 0u; a < cfg.acts_per_wave; ++a) {
                    BanzMoeCtrlBlockV4 c{};
                    c.abi_version          = static_cast<uint32_t>(cfg.abi_version);
                    c.struct_size          = ctrl_stride_;
                    c.expert_ids_core_addr = topk_ids_core_addr(l, 0u);
                    c.expert_tbl_core_addr = expert_table_core_addr(l, w);
                    c.num_experts          = cfg.num_experts;
                    c.num_slots            = num_slots_;
                    c.hbm_min_core_addr    = hbm_min_core_addr_;
                    c.hbm_max_core_addr    = hbm_max_core_addr_;
                    c.sob_dcore            = 1u;
                    c.wait_sob             = 0u;
                    c.sob_id               = 0u;
                    c.sob_target           = 0u;
                    c.flags                = cfg.ctrl_flags;
                    c.wave_nonce           = cfg.base_wave_nonce + seq;
                    c.reserved0            = 0u;
                    c.delta_b[0]           = 0;
                    c.delta_b[1]           = 0;
                    c.b_min_va             = 0ULL;
                    c.b_max_va             = 0ULL;
                    c.b_base_va            = 0ULL;
                    c.expert_stride        = 0ULL;
                    ctrls_v4_[ctrl_flat_index(l, w, a)] = c;
                    flush_ctrl_slot(l, w, a);
                    ++seq;
                }
            }
        }

        // Pre-fill all s_topk_ids_shared slots with -1 (fail-closed NULL_DESC until router writes!).
        const uint32_t neg1 = 0xFFFFFFFFu;
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            for (uint32_t r = 0u; r < cfg.topk_ring_depth; ++r) {
                const uint32_t off = topk_ids_offset(l, r);
                for (uint32_t s = 0u; s < num_slots_; ++s) {
                    detail::write_u32_le(host_image_.data() + off + static_cast<size_t>(s) * 4u, neg1);
                }
            }
        }

        initialized_ = true;
        return true;
    }

    void reset() noexcept {
        initialized_       = false;
        cfg_               = WaveOp9ArenaConfig{};
        num_slots_         = 0u;
        topk_region_off_   = 0u;
        topk_slice_stride_ = 0u;
        tbl_region_off_    = 0u;
        tbl_stride_        = 0u;
        ctrl_region_off_   = 0u;
        ctrl_stride_       = 0u;
        hbm_min_core_addr_ = 0u;
        hbm_max_core_addr_ = 0u;
        host_image_.clear();
        ctrls_v4_.clear();
    }

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] const WaveOp9ArenaConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] uint32_t num_slots() const noexcept { return num_slots_; }
    [[nodiscard]] uint32_t total_bytes() const noexcept { return static_cast<uint32_t>(host_image_.size()); }
    [[nodiscard]] uint32_t hbm_min_core_addr() const noexcept { return hbm_min_core_addr_; }
    [[nodiscard]] uint32_t hbm_max_core_addr() const noexcept { return hbm_max_core_addr_; }
    [[nodiscard]] const std::vector<uint8_t>& host_image() const noexcept { return host_image_; }

    [[nodiscard]] uint32_t topk_ids_offset(uint32_t layer, uint32_t ring_slot = 0u) const noexcept {
        return topk_region_off_ + (layer * cfg_.topk_ring_depth + ring_slot) * topk_slice_stride_;
    }
    [[nodiscard]] uint32_t topk_ids_core_addr(uint32_t layer, uint32_t ring_slot = 0u) const noexcept {
        return cfg_.arena_base_core_addr + topk_ids_offset(layer, ring_slot);
    }
    [[nodiscard]] uint64_t topk_ids_dev_va(uint32_t layer, uint32_t ring_slot = 0u) const noexcept {
        return cfg_.arena_base_dev_va + static_cast<uint64_t>(topk_ids_offset(layer, ring_slot));
    }

    [[nodiscard]] uint32_t expert_table_offset(uint32_t layer, uint32_t wave) const noexcept {
        return tbl_region_off_ + (layer * cfg_.waves_per_layer + wave) * tbl_stride_;
    }
    [[nodiscard]] uint32_t expert_table_core_addr(uint32_t layer, uint32_t wave) const noexcept {
        return cfg_.arena_base_core_addr + expert_table_offset(layer, wave);
    }
    [[nodiscard]] uint64_t expert_table_dev_va(uint32_t layer, uint32_t wave) const noexcept {
        return cfg_.arena_base_dev_va + static_cast<uint64_t>(expert_table_offset(layer, wave));
    }

    [[nodiscard]] uint32_t ctrl_offset(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return ctrl_region_off_ + ctrl_flat_index(layer, wave, act) * ctrl_stride_;
    }
    [[nodiscard]] uint32_t ctrl_core_addr(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return cfg_.arena_base_core_addr + ctrl_offset(layer, wave, act);
    }
    [[nodiscard]] uint64_t ctrl_dev_va(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return cfg_.arena_base_dev_va + static_cast<uint64_t>(ctrl_offset(layer, wave, act));
    }

    // Returns 0 for ABI v2 (`fw_v1`) or exact 8-bit `wave_nonce[7:0]` for ABI v3/v4 (`fw_v1.1` / `fw_v1.2`).
    [[nodiscard]] uint8_t wave_epoch(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        if (!initialized_ || cfg_.abi_version == WaveOp9AbiVersion::kV2FwV1) return 0u;
        return static_cast<uint8_t>(ctrls_v4_[ctrl_flat_index(layer, wave, act)].wave_nonce & 0xFFu);
    }

    [[nodiscard]] const BanzMoeCtrlBlockV4& ctrl_v4(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return ctrls_v4_[ctrl_flat_index(layer, wave, act)];
    }

    [[nodiscard]] BanzMoeCtrlBlockV3 ctrl_v3(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return to_ctrl_block_v3(ctrls_v4_[ctrl_flat_index(layer, wave, act)]);
    }

    [[nodiscard]] BanzMoeCtrlBlockV2 ctrl_v2(uint32_t layer, uint32_t wave, uint32_t act = 0u) const noexcept {
        return to_ctrl_block_v2(ctrls_v4_[ctrl_flat_index(layer, wave, act)]);
    }

    // Pins `expert_b_table[L][wave]` into `host_image_` and automatically computes tight
    // `[b_min_va, b_max_va]` bounds across all experts and both MME engines `{0, 1}`!
    [[nodiscard]] bool set_layer_expert_table(
        uint32_t layer,
        uint32_t wave,
        const PinnedExpertAddrTable& tbl,
        int64_t delta_b_e0 = 0,
        int64_t delta_b_e1 = 0,
        uint32_t act = 0u,
        std::string* err = nullptr) {
        if (!initialized_) {
            if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: arena not initialized";
            return false;
        }
        if (layer >= cfg_.num_layers || wave >= cfg_.waves_per_layer || act >= cfg_.acts_per_wave) {
            if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: index out of range";
            return false;
        }
        if (!tbl.valid() || tbl.num_experts != cfg_.num_experts) {
            if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: invalid table or num_experts mismatch";
            return false;
        }

        uint64_t min_va = std::numeric_limits<uint64_t>::max();
        uint64_t max_va = 0ULL;
        const uint32_t tbl_off = expert_table_offset(layer, wave);
        const std::array<int64_t, 2> deltas = {delta_b_e0, delta_b_e1};

        for (uint32_t e = 0u; e < tbl.num_experts; ++e) {
            const uint64_t base_va = tbl.lookup_va(e);
            if (base_va == 0ULL) {
                if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: zero expert VA";
                return false;
            }
            if (act == 0u) {
                std::memcpy(host_image_.data() + tbl_off + static_cast<size_t>(e) * 8u, &base_va, sizeof(base_va));
            }
            for (int64_t d : deltas) {
                uint64_t eff = 0ULL;
                if (d >= 0) {
                    const uint64_t ud = static_cast<uint64_t>(d);
                    if (ud > std::numeric_limits<uint64_t>::max() - base_va) {
                        if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: 64-bit VA + delta_b overflow";
                        return false;
                    }
                    eff = base_va + ud;
                } else {
                    const uint64_t ud = static_cast<uint64_t>(-(d + 1)) + 1ULL;
                    if (ud > base_va) {
                        if (err) *err = "WaveOp9CtrlArena::set_layer_expert_table: 64-bit VA + delta_b underflow";
                        return false;
                    }
                    eff = base_va - ud;
                }
                min_va = std::min(min_va, eff);
                max_va = std::max(max_va, eff);
            }
        }

        // Programmatically verify uniform positive expert stride for ABI v4 zero-DMA stride mode.
        uint64_t b_base_va     = 0ULL;
        uint64_t expert_stride = 0ULL;
        if (cfg_.abi_version == WaveOp9AbiVersion::kV4FwV1_2) {
            const uint64_t va0 = tbl.lookup_va(0u);
            if (tbl.num_experts == 1u) {
                if (tbl.expert_stride_bytes != 0ULL) {
                    b_base_va     = va0;
                    expert_stride = tbl.expert_stride_bytes;
                }
            } else {
                const uint64_t va1 = tbl.lookup_va(1u);
                if (va1 > va0) {
                    const uint64_t cand_stride = va1 - va0;
                    bool uniform = true;
                    for (uint32_t e = 0u; e < tbl.num_experts; ++e) {
                        if (static_cast<uint64_t>(e) > std::numeric_limits<uint64_t>::max() / cand_stride) {
                            uniform = false;
                            break;
                        }
                        const uint64_t off = static_cast<uint64_t>(e) * cand_stride;
                        if (off > std::numeric_limits<uint64_t>::max() - va0 ||
                            (va0 + off) != tbl.lookup_va(e)) {
                            uniform = false;
                            break;
                        }
                    }
                    if (uniform) {
                        b_base_va     = va0;
                        expert_stride = cand_stride;
                    }
                }
            }
        }

        auto& c = ctrls_v4_[ctrl_flat_index(layer, wave, act)];
        c.delta_b[0]    = delta_b_e0;
        c.delta_b[1]    = delta_b_e1;
        c.b_min_va      = min_va;
        c.b_max_va      = max_va;
        c.b_base_va     = b_base_va;
        c.expert_stride = expert_stride;
        flush_ctrl_slot(layer, wave, act);
        return true;
    }

    // Rebinds a `(layer, wave)` control block to a specific `s_topk_ids_shared[L][ring_slot]` slice.
    [[nodiscard]] bool bind_topk_ring_slot(uint32_t layer, uint32_t wave, uint32_t ring_slot,
                                           std::string* err = nullptr) {
        if (!initialized_ || layer >= cfg_.num_layers || wave >= cfg_.waves_per_layer ||
            ring_slot >= cfg_.topk_ring_depth) {
            if (err) *err = "WaveOp9CtrlArena::bind_topk_ring_slot: index out of range";
            return false;
        }
        const uint32_t ca = topk_ids_core_addr(layer, ring_slot);
        for (uint32_t a = 0u; a < cfg_.acts_per_wave; ++a) {
            ctrls_v4_[ctrl_flat_index(layer, wave, a)].expert_ids_core_addr = ca;
            flush_ctrl_slot(layer, wave, a);
        }
        return true;
    }

    // Stamps compile-time constant `sm=1` (`dcore`) SOB wait target into `(layer, wave)` ctrl blocks.
    [[nodiscard]] bool patch_sob_target(
        uint32_t layer,
        uint32_t wave,
        uint8_t sob_dcore,
        uint16_t sob_id,
        uint16_t sob_target,
        bool wait_sob,
        std::string* err = nullptr) {
        if (!initialized_ || layer >= cfg_.num_layers || wave >= cfg_.waves_per_layer) {
            if (err) *err = "WaveOp9CtrlArena::patch_sob_target: invalid arena or layer/wave index";
            return false;
        }
        const uint32_t max_sid = wave_op9_max_sob_id(cfg_.abi_version);
        if (sob_dcore > kBanzArcMaxSobDcore || sob_id > max_sid || sob_target > kBanzArcMaxSobTarget) {
            if (err) *err = "WaveOp9CtrlArena::patch_sob_target: SOB parameter out of ABI bounds";
            return false;
        }
        for (uint32_t a = 0u; a < cfg_.acts_per_wave; ++a) {
            auto& c = ctrls_v4_[ctrl_flat_index(layer, wave, a)];
            c.sob_dcore  = sob_dcore;
            c.sob_id     = sob_id;
            c.sob_target = static_cast<uint16_t>(sob_target & 0x7FFFu);
            c.wait_sob   = wait_sob ? 1u : 0u;
            flush_ctrl_slot(layer, wave, a);
        }
        return true;
    }

    // Returns a decoupled `ge::WaveOp9SobPatchFn` callback for `PreparedChain` compilation.
    [[nodiscard]] ::ge::WaveOp9SobPatchFn make_sob_patch_callback(uint32_t layer, uint32_t wave) {
        return [this, layer, wave](uint8_t dcore, uint16_t sob_id, uint16_t sob_target, bool wait_sob) -> bool {
            return this->patch_sob_target(layer, wave, dcore, sob_id, sob_target, wait_sob, nullptr);
        };
    }

    // Validates EVERY control block byte-for-byte in `host_image_` against the configured ABI (v2, v3, or v4).
    [[nodiscard]] bool validate_all(std::string* err = nullptr) const {
        if (!initialized_) {
            if (err) *err = "WaveOp9CtrlArena::validate_all: arena not initialized";
            return false;
        }
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            for (uint32_t w = 0u; w < cfg_.waves_per_layer; ++w) {
                for (uint32_t a = 0u; a < cfg_.acts_per_wave; ++a) {
                    const uint32_t off = ctrl_offset(l, w, a);
                    const uint32_t ca  = ctrl_core_addr(l, w, a);
                    if (cfg_.abi_version == WaveOp9AbiVersion::kV2FwV1) {
                        BanzMoeCtrlBlockV2 raw{};
                        std::memcpy(&raw, host_image_.data() + off, sizeof(raw));
                        if (!validate_moe_ctrl_block_v2(raw, ca, err)) return false;
                    } else if (cfg_.abi_version == WaveOp9AbiVersion::kV3FwV1_1) {
                        BanzMoeCtrlBlockV3 raw{};
                        std::memcpy(&raw, host_image_.data() + off, sizeof(raw));
                        if (!validate_moe_ctrl_block_v3(raw, ca, err)) return false;
                    } else {
                        BanzMoeCtrlBlockV4 raw{};
                        std::memcpy(&raw, host_image_.data() + off, sizeof(raw));
                        if (!validate_moe_ctrl_block_v4(raw, ca, err)) return false;
                    }
                }
            }
        }
        return true;
    }

private:
    [[nodiscard]] uint32_t ctrl_flat_index(uint32_t layer, uint32_t wave, uint32_t act) const noexcept {
        return (layer * cfg_.waves_per_layer + wave) * cfg_.acts_per_wave + act;
    }

    void flush_ctrl_slot(uint32_t layer, uint32_t wave, uint32_t act) noexcept {
        const uint32_t off = ctrl_offset(layer, wave, act);
        const auto& v4     = ctrls_v4_[ctrl_flat_index(layer, wave, act)];
        if (cfg_.abi_version == WaveOp9AbiVersion::kV2FwV1) {
            const BanzMoeCtrlBlockV2 v2 = to_ctrl_block_v2(v4);
            std::memcpy(host_image_.data() + off, &v2, sizeof(v2));
        } else if (cfg_.abi_version == WaveOp9AbiVersion::kV3FwV1_1) {
            const BanzMoeCtrlBlockV3 v3 = to_ctrl_block_v3(v4);
            std::memcpy(host_image_.data() + off, &v3, sizeof(v3));
        } else {
            std::memcpy(host_image_.data() + off, &v4, sizeof(v4));
        }
    }

    bool               initialized_       = false;
    WaveOp9ArenaConfig cfg_{};
    uint32_t           num_slots_         = 0u;
    uint32_t           topk_region_off_   = 0u;
    uint32_t           topk_slice_stride_ = 0u;
    uint32_t           tbl_region_off_    = 0u;
    uint32_t           tbl_stride_        = 0u;
    uint32_t           ctrl_region_off_   = 0u;
    uint32_t           ctrl_stride_       = 0u;
    uint32_t           hbm_min_core_addr_ = 0u;
    uint32_t           hbm_max_core_addr_ = 0u;
    std::vector<uint8_t>            host_image_;
    std::vector<BanzMoeCtrlBlockV4> ctrls_v4_;
};

// Standalone / pre-flight Static `op9` Wave Image Builder & Byte-for-Byte Verifier.
struct StaticOp9WaveBuildOpts {
    WaveOp9AbiVersion abi_version          = WaveOp9AbiVersion::kV3FwV1_1;
    uint32_t          ctrl_core_addr       = 0u;
    uint8_t           wave_epoch           = 0u;   // 0 for ABI v2 (`fw_v1`); 8-bit epoch for ABI v3 (`fw_v1.1`)
    uint64_t          fallback_b_va        = 0ULL; // If 0, skips 0xB020/0xB024 in STATIC_DESC_V2
    bool              wait_sob_on_slot0    = true; // Sets WAIT_SOB on slot 0
    bool              inter_eb_non_last    = true; // Sets INTER_EB on slots 0..U-2
    bool              emit_yield_swtc_last = true; // Sets YIELD+SWTC on slot U-1 (standalone wave)
    bool              omit_qman_delay      = true;
};

struct StaticOp9WaveImageMeta {
    uint32_t dyn_off           = 0u;
    uint32_t stat_off          = 0u;
    uint16_t eng_offset_chunks = 0u;
    bool     single_static     = true; // Exact `(stat_chunks == 1u)`
    uint32_t image_bytes       = 0u;
    uint32_t num_slots         = 0u;
    uint32_t op9_cmds_per_eng  = 0u;
};

// Pre-flight byte-for-byte verifier for a standalone Static `op9` wave image.
// Proves:
//   - Dynamic ECB chunk 0 is `LIST_SIZE(256)` + `NOP(yield=0, switch_cq=1)`,
//   - `meta.single_static == (meta.eng_offset_chunks == 1u)`,
//   - Zero 256B chunk straddles across both MME engine pairs (0 and 1),
//   - Strict alternating `STATIC_DESC_V2` -> `op9` pair for every slot `0..U-1`,
//   - ZERO writes to `0xB004` (`MME_CTRL_LO_CMD`) in any `STATIC_DESC_V2`, exact `dw[166]` RMW word,
//   - Exact `WAIT_SOB` on slot 0 only, `INTER_EB` on slots `0..U-2`, `YIELD+SWTC` on slot `U-1`,
//     exact `wave_epoch` (`0` in V2, `opts.wave_epoch` in V3), valid 8B-aligned `ctrl_core_addr`.
[[nodiscard]] inline bool verify_static_op9_wave_image(
    const std::vector<uint8_t>& img,
    const StaticOp9WaveImageMeta& meta,
    const std::vector<WaveMmeSlotBuffers>& slot_bufs,
    const StaticOp9WaveBuildOpts& opts,
    std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (img.empty() || (img.size() % ::ge::kEcbChunkBytes) != 0u) {
        return fail("verify_static_op9_wave_image: image empty or not 256B-aligned");
    }
    if (slot_bufs.empty() || slot_bufs.size() > kBanzArcMaxSlots) {
        return fail("verify_static_op9_wave_image: slot_bufs count out of [1, 256]");
    }
    if (meta.dyn_off != 0u || meta.stat_off != ::ge::kEcbChunkBytes || meta.eng_offset_chunks == 0u) {
        return fail("verify_static_op9_wave_image: invalid dyn_off/stat_off/eng_offset_chunks");
    }
    if (meta.single_static != (meta.eng_offset_chunks == 1u)) {
        return fail("verify_static_op9_wave_image: single_static must equal (eng_offset_chunks == 1)");
    }
    if (meta.image_bytes != img.size() || meta.num_slots != slot_bufs.size()) {
        return fail("verify_static_op9_wave_image: metadata size/num_slots mismatch");
    }
    const uint32_t ctrl_sz = wave_op9_ctrl_block_bytes(opts.abi_version);
    if ((opts.ctrl_core_addr & 7u) != 0u ||
        !detail::arc_core_range_ok(opts.ctrl_core_addr, ctrl_sz,
                                   kBanzArcCoreAddrMinGlobal, kBanzArcCoreAddrMaxGlobal)) {
        return fail("verify_static_op9_wave_image: invalid ctrl_core_addr");
    }
    if (opts.abi_version == WaveOp9AbiVersion::kV2FwV1 && opts.wave_epoch != 0u) {
        return fail("verify_static_op9_wave_image: ABI v2 requires wave_epoch == 0");
    }

    const uint32_t per_eng_bytes = static_cast<uint32_t>(meta.eng_offset_chunks) * ::ge::kEcbChunkBytes;
    if (static_cast<size_t>(meta.stat_off) + 2u * per_eng_bytes > img.size()) {
        return fail("verify_static_op9_wave_image: static ECB lists exceed image size");
    }

    // 1. Dynamic ECB chunk 0: LIST_SIZE=256 + NOP(yield=0, switch_cq=1).
    {
        ::ge::EngCmdListSize dhdr{};
        std::memcpy(&dhdr, img.data(), sizeof(dhdr));
        if (dhdr.cmd_type != ::ge::kEcbListSize || dhdr.list_size != ::ge::kEcbChunkBytes) {
            return fail("verify_static_op9_wave_image: invalid Dynamic ECB LIST_SIZE");
        }
        ::ge::EngCmdNop dnop{};
        std::memcpy(&dnop, img.data() + 4u, sizeof(dnop));
        if (dnop.cmd_type != ::ge::kEcbNop || dnop.yield != 0u || dnop.switch_cq != 1u) {
            return fail("verify_static_op9_wave_image: Dynamic ECB must start with NOP(yield=0, switch_cq=1)");
        }
    }

    // 2. Verify QMAN setup payload helper (ZERO 0xB004, exact dw[166] user_data).
    auto verify_setup_qman = [&](const uint8_t* pkt, size_t bytes, bool expect_rmw) -> bool {
        bool saw_ud = false;
        uint32_t ud_val = 0u;
        size_t off = 0u;
        while (off < bytes) {
            uint32_t qop = 0u;
            uint32_t qlen = 0u;
            if (!detail::decode_qman_pkt_len(pkt + off, bytes - off, qop, qlen)) {
                return fail("verify_static_op9_wave_image: invalid/truncated QMAN packet in setup payload");
            }
            const uint32_t qw0 = detail::read_u32_le(pkt + off);
            const uint32_t qw1 = detail::read_u32_le(pkt + off + 4u);
            const uint16_t reg = static_cast<uint16_t>((qw1 >> 8) & 0xFFFFu);
            if (qop == ::ge::kQmanWreg32) {
                if (reg == kRegMmeCtrlLoCmd) {
                    return fail("verify_static_op9_wave_image: FORBIDDEN WREG_32 to 0xB004 inside STATIC_DESC_V2");
                }
                if (reg == kRegMmeUserData) {
                    saw_ud = true;
                    ud_val = qw0;
                }
            } else if (qop == ::ge::kQmanWregBulk) {
                const uint32_t payload_bytes = (qw0 & 0xFFFFu) * 8u;
                const uint32_t reg_end = static_cast<uint32_t>(reg) + payload_bytes;
                if (kRegMmeCtrlLoCmd >= reg && kRegMmeCtrlLoCmd < reg_end) {
                    return fail("verify_static_op9_wave_image: FORBIDDEN WREG_BULK covering 0xB004 inside STATIC_DESC_V2");
                }
                if (kRegMmeUserData >= reg && kRegMmeUserData < reg_end) {
                    ud_val = detail::read_u32_le(pkt + off + 8u + (kRegMmeUserData - reg));
                    saw_ud = true;
                }
            }
            off += qlen;
        }
        if (!saw_ud) {
            return fail("verify_static_op9_wave_image: setup payload missing dw[166] (0xB2A0)");
        }
        const uint32_t exp_ud = expect_rmw ? kRmwBf16AddUserDataVal : 0u;
        if (ud_val != exp_ud) {
            return fail("verify_static_op9_wave_image: setup payload dw[166] RMW mismatch");
        }
        return true;
    };

    // 3. Walk both MME engines' Static ECB streams byte-for-byte.
    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        const size_t base = static_cast<size_t>(meta.stat_off) + static_cast<size_t>(eid) * per_eng_bytes;
        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + base, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size != per_eng_bytes) {
            return fail("verify_static_op9_wave_image: invalid Static ECB LIST_SIZE header");
        }

        size_t pos = 4u;
        size_t seen_slots = 0u;
        bool expect_op9 = false;

        while (pos < per_eng_bytes) {
            const uint32_t w0 = detail::read_u32_le(img.data() + base + pos);
            const uint32_t op = w0 & 0xFu;

            if (op == ::ge::kEcbNop) {
                ::ge::EngCmdNop nop{};
                std::memcpy(&nop, img.data() + base + pos, sizeof(nop));
                const size_t adv = 4u + static_cast<size_t>(nop.padding) * 4u;
                if ((pos % ::ge::kEcbChunkBytes) + adv > ::ge::kEcbChunkBytes || pos + adv > per_eng_bytes) {
                    return fail("verify_static_op9_wave_image: NOP straddles 256B chunk boundary");
                }
                pos += adv;
                continue;
            }
            if (op == ::ge::kEcbStaticDescV2) {
                if (expect_op9) {
                    return fail("verify_static_op9_wave_image: two consecutive STATIC_DESC_V2 without op9");
                }
                if ((pos % ::ge::kEcbChunkBytes) + sizeof(::ge::EngCmdStaticDescV2) > ::ge::kEcbChunkBytes ||
                    pos + sizeof(::ge::EngCmdStaticDescV2) > per_eng_bytes || seen_slots >= slot_bufs.size()) {
                    return fail("verify_static_op9_wave_image: STATIC_DESC_V2 straddles 256B chunk or OOB");
                }
                ::ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + base + pos, sizeof(sd));
                if (sd.cpu_index != eid) {
                    return fail("verify_static_op9_wave_image: STATIC_DESC_V2 cpu_index mismatch");
                }
                if (sd.size == 0u || static_cast<size_t>(sd.addr_offset) + sd.size > img.size()) {
                    return fail("verify_static_op9_wave_image: STATIC_DESC_V2 payload OOB");
                }
                if (!verify_setup_qman(img.data() + sd.addr_offset, sd.size, slot_bufs[seen_slots].rmw_bf16_add)) {
                    return false;
                }
                expect_op9 = true;
                pos += sizeof(::ge::EngCmdStaticDescV2);
                continue;
            }
            if (op == kEcbCmdBanzMoeExec) {
                if (!expect_op9) {
                    return fail("verify_static_op9_wave_image: op9 without preceding STATIC_DESC_V2");
                }
                if ((pos % ::ge::kEcbChunkBytes) + sizeof(BanzEngCmdMoeExec) > ::ge::kEcbChunkBytes ||
                    pos + sizeof(BanzEngCmdMoeExec) > per_eng_bytes) {
                    return fail("verify_static_op9_wave_image: op9 straddles 256B chunk boundary");
                }
                BanzEngCmdMoeExec me{};
                std::memcpy(&me, img.data() + base + pos, sizeof(me));

                const bool is_last   = (seen_slots + 1u == slot_bufs.size());
                const bool rmw_bndry = slot_bufs[seen_slots].rmw_bf16_add ||
                                       (!is_last && slot_bufs[seen_slots + 1u].rmw_bf16_add);
                const bool exp_yield = is_last && opts.emit_yield_swtc_last;
                const bool exp_swtc  = is_last && opts.emit_yield_swtc_last;
                const bool exp_ieb   = !is_last && (opts.inter_eb_non_last || rmw_bndry);
                const bool exp_wsob  = (seen_slots == 0u) && opts.wait_sob_on_slot0;
                const uint32_t exp_w0 = encode_op9_word0(
                    eid, static_cast<uint8_t>(seen_slots), exp_yield, exp_swtc, exp_ieb, exp_wsob, opts.wave_epoch);

                if (me.word0 != exp_w0 || me.ctrl_core_addr != opts.ctrl_core_addr) {
                    return fail("verify_static_op9_wave_image: op9 word0 or ctrl_core_addr mismatch at slot " +
                                std::to_string(seen_slots));
                }
                expect_op9 = false;
                ++seen_slots;
                pos += sizeof(BanzEngCmdMoeExec);
                continue;
            }
            return fail("verify_static_op9_wave_image: unexpected Static ECB opcode " + std::to_string(op));
        }

        if (expect_op9 || seen_slots != slot_bufs.size()) {
            return fail("verify_static_op9_wave_image: slot count mismatch on engine " + std::to_string(eid));
        }
    }
    return true;
}

// Emits a complete, verified Static `op9` MME wave image (Dynamic ECB + per-engine Static ECB
// `STATIC_DESC_V2` + `op9` pairs + 64B-aligned QMAN setup payloads, ZERO writes to `0xB004`,
// ZERO 256B chunk straddles, exact `out_meta.single_static = (stat_chunks == 1u)`).
[[nodiscard]] inline bool build_static_op9_wave_image(
    const ::ge::MmeDescriptorTemplate& tmpl,
    const std::vector<WaveMmeSlotBuffers>& slot_bufs,
    const StaticOp9WaveBuildOpts& opts,
    std::vector<uint8_t>& out_img,
    StaticOp9WaveImageMeta& out_meta,
    std::string* err = nullptr) {
    out_img.clear();
    out_meta = StaticOp9WaveImageMeta{};
    auto fail = [&](const std::string& msg) -> bool {
        out_img.clear();
        out_meta = StaticOp9WaveImageMeta{};
        if (err) *err = msg;
        return false;
    };

    if (slot_bufs.empty() || slot_bufs.size() > kBanzArcMaxSlots) {
        return fail("build_static_op9_wave_image: slot_bufs count out of [1, 256]");
    }
    if (slot_bufs[0].rmw_bf16_add) {
        return fail("build_static_op9_wave_image: slot 0 must have rmw_bf16_add=false");
    }
    if (opts.abi_version == WaveOp9AbiVersion::kV2FwV1 && opts.wave_epoch != 0u) {
        return fail("build_static_op9_wave_image: ABI v2 requires wave_epoch == 0");
    }
    const uint32_t ctrl_sz = wave_op9_ctrl_block_bytes(opts.abi_version);
    if ((opts.ctrl_core_addr & 7u) != 0u ||
        !detail::arc_core_range_ok(opts.ctrl_core_addr, ctrl_sz,
                                   kBanzArcCoreAddrMinGlobal, kBanzArcCoreAddrMaxGlobal)) {
        return fail("build_static_op9_wave_image: invalid/unaligned ctrl_core_addr");
    }

    struct SetupChunk {
        uint8_t              eid      = 0u;
        uint32_t             slot_idx = 0u;
        uint32_t             rel_off  = 0u;
        bool                 inter_eb = false;
        bool                 is_last  = false;
        std::vector<uint8_t> bytes;
    };
    std::array<std::vector<SetupChunk>, 2> per_eng;
    uint64_t cur_rel_off = 0ULL;

    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>* raw_dw = &tmpl.dwords;
        int64_t da = 0, db = 0, dc = 0, dc1 = 0;
        for (const auto& ed : tmpl.descs) {
            if (ed.engine_id == eid) {
                raw_dw = &ed.dwords;
                da = ed.delta_a; db = ed.delta_b; dc = ed.delta_c; dc1 = ed.delta_cout1;
                break;
            }
        }
        ::ge::MmeDescriptorTemplate tmp = tmpl;
        tmp.dwords = *raw_dw;

        for (size_t s = 0u; s < slot_bufs.size(); ++s) {
            if (slot_bufs[s].addr_a == 0ULL || slot_bufs[s].addr_c == 0ULL) {
                return fail("build_static_op9_wave_image: zero addr_a/addr_c at slot " + std::to_string(s));
            }
            std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> patched{};
            if (!tmp.patch_into(slot_bufs[s].addr_a, opts.fallback_b_va, slot_bufs[s].addr_c,
                                /*sob_addr=*/0u, patched, slot_bufs[s].addr_cout1, da, db, dc, dc1)) {
                return fail("build_static_op9_wave_image: patch_into failed at slot " + std::to_string(s));
            }
            if (slot_bufs[s].rmw_bf16_add) {
                ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(patched);
            } else {
                patched[166] = 0u;
            }
            patched[80] &= ~(0x40u | 0x4000u | 0x20000u);

            std::vector<uint8_t> pkt;
            pkt.reserve(800u);
            if (!opts.omit_qman_delay) {
                const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                const auto* dp = reinterpret_cast<const uint8_t*>(qd);
                pkt.insert(pkt.end(), dp, dp + sizeof(qd));
            }
            // Emits 0xB008..0xB2DF, NEVER emits 0xB004 (MME_CTRL_LO_CMD).
            ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo, patched.data() + 0, 1u, false);
            if (opts.fallback_b_va == 0ULL) {
                ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo + 0x8u, patched.data() + 2, 2u, false);
            } else {
                ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo + 0x8u, patched.data() + 2, 3u, false);
            }
            ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo + 0x20u, patched.data() + 8, 87u, false);

            if (cur_rel_off > 0xFFFFFFFFULL) {
                return fail("build_static_op9_wave_image: payload offset overflow");
            }
            const bool is_last   = (s + 1u == slot_bufs.size());
            const bool rmw_bndry = slot_bufs[s].rmw_bf16_add ||
                                   (!is_last && slot_bufs[s + 1u].rmw_bf16_add);
            SetupChunk sc{};
            sc.eid      = eid;
            sc.slot_idx = static_cast<uint32_t>(s);
            sc.rel_off  = static_cast<uint32_t>(cur_rel_off);
            sc.inter_eb = !is_last && (opts.inter_eb_non_last || rmw_bndry);
            sc.is_last  = is_last;
            sc.bytes    = std::move(pkt);
            cur_rel_off = detail::align_up_u64_op9(cur_rel_off + sc.bytes.size(), 64ULL);
            per_eng[eid].push_back(std::move(sc));
        }
    }

    auto build_stat_stream = [&](uint8_t eid, uint32_t payload_base, uint32_t min_chunks) -> std::vector<uint8_t> {
        std::vector<uint8_t> s;
        s.reserve(512u);
        detail::append_u32_le_op9(s, 0u); // LIST_SIZE placeholder
        for (const auto& sc : per_eng[eid]) {
            detail::ensure_ecb_chunk_fit_op9(s, sizeof(::ge::EngCmdStaticDescV2));
            ::ge::EngCmdStaticDescV2 sd{};
            sd.cmd_type    = ::ge::kEcbStaticDescV2;
            sd.yield       = 0u;
            sd.reserved    = 0u;
            sd.cpu_index   = eid;
            sd.size        = static_cast<uint32_t>(sc.bytes.size()) & 0x1FFFu;
            sd.addr_index  = 0u; // Recipe base 0 (set identically to 1 & 2 by UPDATE_RECIPE_BASE_V2)
            sd.addr_offset = payload_base + sc.rel_off;
            const auto* sp = reinterpret_cast<const uint8_t*>(&sd);
            s.insert(s.end(), sp, sp + sizeof(sd));

            detail::ensure_ecb_chunk_fit_op9(s, sizeof(BanzEngCmdMoeExec));
            BanzEngCmdMoeExec me{};
            me.word0 = encode_op9_word0(
                eid,
                static_cast<uint8_t>(sc.slot_idx),
                sc.is_last && opts.emit_yield_swtc_last,
                sc.is_last && opts.emit_yield_swtc_last,
                sc.inter_eb,
                opts.wait_sob_on_slot0 && (sc.slot_idx == 0u),
                opts.wave_epoch);
            me.ctrl_core_addr = opts.ctrl_core_addr;
            const auto* mp = reinterpret_cast<const uint8_t*>(&me);
            s.insert(s.end(), mp, mp + sizeof(me));
        }
        detail::finish_ecb_stream_op9(s, min_chunks);
        return s;
    };

    const auto s0_probe = build_stat_stream(0u, 0u, 1u);
    const auto s1_probe = build_stat_stream(1u, 0u, 1u);
    const uint32_t per_eng_bytes = static_cast<uint32_t>(std::max(s0_probe.size(), s1_probe.size()));
    const uint32_t stat_chunks   = per_eng_bytes / ::ge::kEcbChunkBytes;
    if (stat_chunks == 0u || stat_chunks > 0xFFFFu) {
        return fail("build_static_op9_wave_image: stat_chunks out of [1, 65535]");
    }

    constexpr uint32_t kDynOff  = 0x000u;
    constexpr uint32_t kStatOff = ::ge::kEcbChunkBytes;
    const uint32_t payload_base = kStatOff + 2u * per_eng_bytes;
    const uint64_t total_bytes  = detail::align_up_u64_op9(
        static_cast<uint64_t>(payload_base) + cur_rel_off,
        static_cast<uint64_t>(::ge::kEcbChunkBytes));
    if (total_bytes > (64ULL * 1024ULL * 1024ULL)) {
        return fail("build_static_op9_wave_image: image exceeds 64 MiB limit");
    }

    out_img.assign(static_cast<size_t>(total_bytes), 0u);

    // Dynamic ECB chunk 0: NOP(yield=0, switch_cq=1).
    ::ge::EngineEcbBuilder dyn;
    dyn.begin(true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    if (dyn.has_error() || dyn.size() != ::ge::kEcbChunkBytes) {
        return fail("build_static_op9_wave_image: failed to build Dynamic ECB");
    }
    std::memcpy(out_img.data() + kDynOff, dyn.bytes().data(), ::ge::kEcbChunkBytes);

    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        const auto stat = build_stat_stream(eid, payload_base, stat_chunks);
        if (stat.size() != per_eng_bytes) {
            return fail("build_static_op9_wave_image: engine static ECB chunk mismatch");
        }
        std::memcpy(out_img.data() + kStatOff + static_cast<size_t>(eid) * per_eng_bytes,
                    stat.data(), per_eng_bytes);
        for (const auto& sc : per_eng[eid]) {
            std::memcpy(out_img.data() + payload_base + sc.rel_off, sc.bytes.data(), sc.bytes.size());
        }
    }

    out_meta.dyn_off           = kDynOff;
    out_meta.stat_off          = kStatOff;
    out_meta.eng_offset_chunks = static_cast<uint16_t>(stat_chunks);
    out_meta.single_static     = (stat_chunks == 1u);
    out_meta.image_bytes       = static_cast<uint32_t>(out_img.size());
    out_meta.num_slots         = static_cast<uint32_t>(slot_bufs.size());
    out_meta.op9_cmds_per_eng  = static_cast<uint32_t>(slot_bufs.size());

    if (!verify_static_op9_wave_image(out_img, out_meta, slot_bufs, opts, err)) {
        out_img.clear();
        out_meta = StaticOp9WaveImageMeta{};
        return false;
    }
    return true;
}

} // namespace banz_wave_mme
