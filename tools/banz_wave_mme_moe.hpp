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
//          bytes ahead of execution. Callers MUST enforce a Scheduler-ARC-level barrier
//          (`ALLOC_BARRIER_V2` + `DISPATCH_BARRIER` on the TPC patch completion group, or a
//          separate CCB dispatch) between `banz_patch_mme_ecb` and
//          `DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme)` so MME QMAN CP NEVER prefetches
//          pre-patch ECB bytes! An intra-chain QMAN SOB/MON/FENCE alone is NOT sufficient if
//          both TPC and MME ECB lists are dispatched in the same CCB without a Scheduler-ARC
//          barrier.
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
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace banz_wave_mme {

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

// Scheduler-ARC-level barrier discipline between `banz_patch_mme_ecb` (TPC) and
// `DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme)` (P1-7).
// MME QMAN CP prefetches static ECB bytes ahead of execution; an intra-chain QMAN SOB/MON/FENCE
// alone cannot stop MME QMAN CP from prefetching stale pre-patch ECB bytes if MME's ECB list is
// already dispatched in the same CCB! Callers MUST insert a Scheduler-ARC barrier
// (`ALLOC_BARRIER_V2` + `DISPATCH_BARRIER` waiting on TPC patch completion) or dispatch MME in
// a separate CCB after the TPC patcher completes.
enum class WaveMmeDispatchBarrier : uint8_t {
    kNoneUnsafe               = 0u, // UNSAFE: MME QMAN CP may prefetch pre-patch ECB bytes!
    kSchedArcAllocBarrierV2   = 1u, // Safe: ALLOC_BARRIER_V2 + DISPATCH_BARRIER before MME ECB dispatch
    kSeparateCcbDispatch      = 2u, // Safe: TPC patcher completes in prior CCB before MME CCB submit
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
    if (barrier_before_mme_dispatch == WaveMmeDispatchBarrier::kNoneUnsafe) {
        if (err) {
            *err = "validate_patch_mme_dispatch_barrier: Scheduler-ARC barrier "
                   "(ALLOC_BARRIER_V2 + DISPATCH_BARRIER or separate CCB dispatch) is REQUIRED "
                   "between banz_patch_mme_ecb and DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme) "
                   "to prevent MME QMAN CP prefetch of pre-patch ECB bytes";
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

} // namespace banz_wave_mme
