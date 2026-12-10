// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 5-EDMA Double-Buffered 48 MiB SRAM Prefetch Ring Planner &
// QMAN / SOB Overlap Schedule (`engine/include/banz/edma_sram_prefetch.hpp`).
//
// Strictly clean-room Apache-2.0 C++20 module (Item #19).
// Models Gaudi 2's 48 MiB on-die SRAM split into:
//   - 64 KiB bottom SCAL/ARC guard (never allocated)
//   - Bank A: 16 MiB ping-pong prefetch bank (even layers L = 0, 2, 4, ...)
//   - Bank B: 16 MiB ping-pong prefetch bank (odd  layers L = 1, 3, 5, ...)
//   - Persistent hot decode scratch: remaining SCAL-usable SRAM (~15.93 MiB,
//     capped at 16 MiB) for resident activations, norms, & hot decode state.
//
// Driven by up to 5 compute EDMA engines (`edma0..edma4`, COMMIT = 0x80000001u).
// Enforces strict two-way SOB barrier handoff across all N layers (e.g. 45 GLM /
// 40 Qwen4 layers):
//   - `EDMA_{L+1}` waits on `MME_{L-1}` bank-release SOB before overwriting bank((L+1)&1)
//   - `MME_{L+1}`  waits on `EDMA_{L+1}` completion SOB before consuming bank((L+1)&1)
// guaranteeing ZERO bank aliasing and maximal HBM-to-SRAM bandwidth overlap.

#pragma once

#include "banz/contracts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace banz::sram_prefetch {

// ============================================================================
// Gaudi 2 Hardware SRAM & 5-EDMA Constants
// ============================================================================

inline constexpr uint32_t kMaxEdmaEngines           = 5u;
inline constexpr uint64_t kDefaultPingPongBankBytes = 16ULL * 1024ULL * 1024ULL; // 16 MiB
inline constexpr uint64_t kMaxPersistentScratchBytes = 16ULL * 1024ULL * 1024ULL; // <= 16 MiB
inline constexpr uint64_t kSramGuardBottomBytes     = ::ge::kSramReservedBottom; // 64 KiB
inline constexpr uint64_t kSramSliceAlignBytes      = ::ge::kSramAlignBytes;     // 128 B
inline constexpr uint64_t kDefaultSramBaseAddr      = ::ge::kGaudi2SramBaseAddr;
inline constexpr uint64_t kDefaultSramUsableBytes   = ::ge::kSramTotalBytes;     // 48 MiB - 2 KiB

// Verified Gaudi 2 DMA_CORE_CTX QMAN register offsets & linear commit value
// (Gate C1/C2 verified on live Node A Module 4/5; Intel `dma_core_ctx_regs.h`).
inline constexpr uint32_t kEdmaQmanCommitLinearWrComp = 0x80000001u; // bit 31 lin | bit 0 wr_comp_en
inline constexpr uint32_t kQmanOpcodeWreg32           = 0x1u;        // Packet opcode WREG_32
inline constexpr uint16_t kEdmaRegCtrl                = 0xB874u;     // Shadow-persistent CTRL (zero before linear COMMIT)
inline constexpr uint16_t kEdmaRegSrcTsize0           = 0xB878u;
inline constexpr uint16_t kEdmaRegDimsZeroFirst       = 0xB87Cu;     // SRC_TSIZE_1 .. DST_STRIDE_4 (16 regs)
inline constexpr uint16_t kEdmaRegDimsZeroLast        = 0xB8B8u;
inline constexpr uint16_t kEdmaRegWrCompHi            = 0xB8BCu;
inline constexpr uint16_t kEdmaRegWrCompLo            = 0xB8C0u;
inline constexpr uint16_t kEdmaRegWrCompWdata         = 0xB8C4u;
inline constexpr uint16_t kEdmaRegSrcOffsetLo         = 0xB8C8u;     // SRC/DST_OFFSET_LO/HI (4 regs, zero before linear COMMIT)
inline constexpr uint16_t kEdmaRegSrcOffsetHi         = 0xB8CCu;
inline constexpr uint16_t kEdmaRegDstOffsetLo         = 0xB8D0u;
inline constexpr uint16_t kEdmaRegDstOffsetHi         = 0xB8D4u;
inline constexpr uint16_t kEdmaRegSrcBaseLo           = 0xB8D8u;
inline constexpr uint16_t kEdmaRegSrcBaseHi           = 0xB8DCu;
inline constexpr uint16_t kEdmaRegDstBaseLo           = 0xB8E0u;
inline constexpr uint16_t kEdmaRegDstBaseHi           = 0xB8E4u;
inline constexpr uint16_t kEdmaRegDstTsize0           = 0xB8E8u;
inline constexpr uint16_t kEdmaRegCommit              = 0xB8ECu;

inline constexpr uint32_t kDefaultSobIncOne           = 0x80000001u; // Atomic SOB += 1
inline constexpr uint32_t kMaxHardwareSobValue        = 0x7FFFu;     // 15-bit Gaudi 2 SOB counter ceiling
inline constexpr uint16_t kMaxHardwareSobId           = 8192u;       // Gaudi 2 hardware SOB ID space [0, 8192)

[[nodiscard]] inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    if (align <= 1ULL) return value;
    const uint64_t rem = align - 1ULL;
    if (value > std::numeric_limits<uint64_t>::max() - rem) return 0ULL;
    return (value + rem) & ~rem;
}

[[nodiscard]] inline constexpr uint64_t align_down_u64(uint64_t value, uint64_t align) noexcept {
    if (align <= 1ULL) return value;
    return value & ~(align - 1ULL);
}

// ============================================================================
// 1. 48 MiB SRAM Partition Layout (2 x 16 MiB Ping-Pong + Hot Decode Scratch)
// ============================================================================

struct SramRingLayout {
    uint64_t sram_base_addr          = 0ULL;
    uint64_t sram_usable_bytes       = 0ULL;
    uint64_t guard_bottom_bytes      = kSramGuardBottomBytes;
    uint64_t bank_a_addr             = 0ULL;
    uint64_t bank_b_addr             = 0ULL;
    uint64_t bank_bytes              = 0ULL;
    uint64_t hot_scratch_addr        = 0ULL;
    uint64_t hot_scratch_bytes       = 0ULL;
    bool     valid                   = false;

    [[nodiscard]] constexpr uint64_t bank_addr(uint8_t bank_idx) const noexcept {
        return ((bank_idx & 1u) == 0u) ? bank_a_addr : bank_b_addr;
    }

    [[nodiscard]] constexpr uint64_t usable_end_addr() const noexcept {
        return sram_base_addr + sram_usable_bytes;
    }

    [[nodiscard]] constexpr bool contains_range(uint8_t bank_idx,
                                                uint64_t addr,
                                                uint64_t bytes) const noexcept {
        if (!valid || bytes == 0ULL) return false;
        const uint64_t base = bank_addr(bank_idx);
        if (addr < base) return false;
        if (addr > base + bank_bytes) return false;
        return bytes <= (base + bank_bytes - addr);
    }
};

// Partitions Gaudi 2's 48 MiB SRAM cleanly into:
//   [base, base + guard)                          : SCAL/ARC reserved bottom guard (64 KiB)
//   [bank_a, bank_a + bank_bytes)                 : 16 MiB Ping-Pong Bank A
//   [bank_b, bank_b + bank_bytes)                 : 16 MiB Ping-Pong Bank B
//   [hot_scratch, hot_scratch + hot_scratch_bytes): Persistent hot decode scratch (<= 16 MiB)
[[nodiscard]] inline bool build_sram_ring_layout(
    SramRingLayout& out,
    uint64_t sram_base_addr = kDefaultSramBaseAddr,
    uint64_t sram_usable_bytes = kDefaultSramUsableBytes,
    uint64_t bank_bytes = kDefaultPingPongBankBytes,
    uint64_t guard_bottom_bytes = kSramGuardBottomBytes,
    std::string* err = nullptr) noexcept {
    out = SramRingLayout{};
    auto fail = [&](const char* msg) noexcept -> bool {
        if (err) *err = msg;
        return false;
    };

    if (sram_base_addr == 0ULL) return fail("sram_base_addr must be non-zero");
    if (guard_bottom_bytes < kSramGuardBottomBytes) {
        return fail("guard_bottom_bytes must be >= 64 KiB SCAL/ARC safety floor");
    }
    if (bank_bytes == 0ULL || (bank_bytes % kSramSliceAlignBytes) != 0ULL) {
        return fail("bank_bytes must be non-zero and 128B aligned");
    }
    if (sram_usable_bytes <= guard_bottom_bytes) {
        return fail("sram_usable_bytes must exceed bottom guard");
    }
    if (sram_usable_bytes > std::numeric_limits<uint64_t>::max() - sram_base_addr ||
        guard_bottom_bytes > std::numeric_limits<uint64_t>::max() - sram_base_addr) {
        return fail("SRAM address range overflows 64-bit address space");
    }

    const uint64_t usable_start = align_up_u64(sram_base_addr + guard_bottom_bytes, kSramSliceAlignBytes);
    const uint64_t usable_end   = align_down_u64(sram_base_addr + sram_usable_bytes, kSramSliceAlignBytes);
    if (usable_start == 0ULL || usable_end <= usable_start) {
        return fail("aligned SRAM usable window is empty");
    }

    const uint64_t avail = usable_end - usable_start;
    if (bank_bytes > avail / 2ULL) {
        return fail("2x ping-pong banks exceed usable SRAM window");
    }

    const uint64_t bank_a = usable_start;
    const uint64_t bank_b = bank_a + bank_bytes;
    const uint64_t scratch_start = bank_b + bank_bytes;
    const uint64_t scratch_avail = usable_end - scratch_start;
    const uint64_t scratch_bytes = std::min<uint64_t>(scratch_avail, kMaxPersistentScratchBytes);

    if (scratch_bytes == 0ULL) {
        return fail("zero bytes left for persistent hot decode scratch");
    }

    out.sram_base_addr     = sram_base_addr;
    out.sram_usable_bytes  = sram_usable_bytes;
    out.guard_bottom_bytes = guard_bottom_bytes;
    out.bank_a_addr        = bank_a;
    out.bank_b_addr        = bank_b;
    out.bank_bytes         = bank_bytes;
    out.hot_scratch_addr   = scratch_start;
    out.hot_scratch_bytes  = scratch_bytes;
    out.valid              = true;
    return true;
}

// ============================================================================
// 2. 5-EDMA Disjoint Linear Slice Partitioner & Static QMAN Word Emitter
// ============================================================================

struct EdmaEngineSlice {
    uint8_t  engine_id  = 0u;    // 0..4 (edma0..edma4)
    uint64_t hbm_src_va = 0ULL;
    uint64_t sram_dst_va = 0ULL;
    uint64_t byte_offset = 0ULL; // Offset relative to transfer start
    uint64_t bytes       = 0ULL; // Disjoint byte count (0 if idle)
};

struct EdmaTransferSlices {
    uint32_t active_engines = 0u;
    uint64_t total_bytes    = 0ULL;
    std::array<EdmaEngineSlice, kMaxEdmaEngines> slices{};
};

// Partitions a linear HBM -> SRAM transfer across `requested_engines` (1..5)
// into strictly disjoint, contiguous slices. Every non-tail slice is aligned to
// 128 B (`kSramSliceAlignBytes`), and `sum(slices[e].bytes) == total_bytes`
// with ZERO overlap and ZERO overrun past `sram_dst_va + total_bytes`.
[[nodiscard]] inline bool partition_5edma_linear_transfer(
    uint64_t hbm_src_va,
    uint64_t sram_dst_va,
    uint64_t total_bytes,
    uint32_t requested_engines,
    EdmaTransferSlices& out,
    std::string* err = nullptr) noexcept {
    out = EdmaTransferSlices{};
    auto fail = [&](const char* msg) noexcept -> bool {
        if (err) *err = msg;
        return false;
    };

    if (hbm_src_va == 0ULL || sram_dst_va == 0ULL) {
        return fail("hbm_src_va and sram_dst_va must be non-zero");
    }
    if ((sram_dst_va % kSramSliceAlignBytes) != 0ULL) {
        return fail("sram_dst_va must be 128B aligned");
    }
    if (total_bytes == 0ULL) {
        return fail("total_bytes must be non-zero");
    }
    if (requested_engines == 0u || requested_engines > kMaxEdmaEngines) {
        return fail("requested_engines must be in 1..5");
    }
    if (total_bytes > std::numeric_limits<uint32_t>::max()) {
        return fail("total_bytes exceeds 32-bit EDMA linear TSIZE0 limit");
    }
    if (total_bytes > std::numeric_limits<uint64_t>::max() - hbm_src_va ||
        total_bytes > std::numeric_limits<uint64_t>::max() - sram_dst_va) {
        return fail("EDMA transfer address range overflows 64-bit VA space");
    }

    // Divide into 128B chunks first so intermediate slices stay 128B aligned.
    const uint64_t full_chunks = total_bytes / kSramSliceAlignBytes;
    const uint64_t rem_bytes   = total_bytes % kSramSliceAlignBytes;

    uint32_t used_engines = requested_engines;
    if (full_chunks == 0ULL) {
        used_engines = 1u;
    } else if (full_chunks < static_cast<uint64_t>(used_engines)) {
        used_engines = static_cast<uint32_t>(full_chunks);
    }

    const uint64_t base_chunks  = full_chunks / used_engines;
    const uint64_t extra_chunks = full_chunks % used_engines;

    uint64_t cursor = 0ULL;
    for (uint32_t e = 0u; e < kMaxEdmaEngines; ++e) {
        out.slices[e].engine_id = static_cast<uint8_t>(e);
        if (e < used_engines) {
            uint64_t len = (base_chunks + (e < extra_chunks ? 1ULL : 0ULL)) * kSramSliceAlignBytes;
            if (e + 1u == used_engines) {
                len += rem_bytes;
            }
            out.slices[e].hbm_src_va  = hbm_src_va + cursor;
            out.slices[e].sram_dst_va = sram_dst_va + cursor;
            out.slices[e].byte_offset = cursor;
            out.slices[e].bytes       = len;
            cursor += len;
        }
    }

    if (cursor != total_bytes) {
        return fail("internal slice sum mismatch");
    }

    out.active_engines = used_engines;
    out.total_bytes    = total_bytes;
    return true;
}

// Encodes one Gaudi 2 QMAN WREG_32 packet (2 dwords = 8 bytes):
//   dw0 = reg_value
//   dw1 = ((reg_offset & 0xFFFF) << 8) | (opcode << 24)
struct QmanWreg32 {
    uint32_t value  = 0u;
    uint32_t header = 0u;
};

[[nodiscard]] inline constexpr QmanWreg32 make_qman_wreg32(uint16_t reg_offset,
                                                           uint32_t reg_value) noexcept {
    return QmanWreg32{
        reg_value,
        (static_cast<uint32_t>(reg_offset) << 8) | (kQmanOpcodeWreg32 << 24)
    };
}

// Emits the verified Gaudi 2 static QMAN WREG_32 sequence for ONE compute EDMA
// linear HBM -> SRAM slice with atomic SOB completion write-back.
// Clears all shadow-persistent `DMA_CORE_CTX` registers (`0xB874` CTRL, `0xB87C..0xB8B8`
// dims 1..4 TSIZE/STRIDE, `0xB8C8..0xB8D4` SRC/DST_OFFSET_LO/HI) before `COMMIT` so
// prior strided/tensor DMA descriptors can never corrupt linear transfers (P0-6).
[[nodiscard]] inline bool emit_edma_linear_qman_words(
    const EdmaEngineSlice& slice,
    uint64_t sob_completion_addr,
    uint32_t sob_wdata,
    std::vector<uint32_t>& out_dwords) {
    if (slice.bytes == 0ULL || slice.hbm_src_va == 0ULL || slice.sram_dst_va == 0ULL) {
        return false;
    }
    if (slice.bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    if (slice.bytes > std::numeric_limits<uint64_t>::max() - slice.hbm_src_va ||
        slice.bytes > std::numeric_limits<uint64_t>::max() - slice.sram_dst_va) {
        return false;
    }
    if (sob_completion_addr == 0ULL || (sob_completion_addr & 3ULL) != 0ULL) {
        return false;
    }

    auto push = [&](uint16_t reg, uint32_t val) {
        const QmanWreg32 pkt = make_qman_wreg32(reg, val);
        out_dwords.push_back(pkt.value);
        out_dwords.push_back(pkt.header);
    };

    // Zero shadow-persistent DMA_CORE_CTX registers before linear COMMIT (P0-6).
    push(kEdmaRegCtrl, 0u);
    for (uint32_t reg = kEdmaRegDimsZeroFirst; reg <= kEdmaRegDimsZeroLast; reg += 4u) {
        push(static_cast<uint16_t>(reg), 0u);
    }
    push(kEdmaRegSrcOffsetLo, 0u);
    push(kEdmaRegSrcOffsetHi, 0u);
    push(kEdmaRegDstOffsetLo, 0u);
    push(kEdmaRegDstOffsetHi, 0u);

    const uint32_t len32 = static_cast<uint32_t>(slice.bytes);
    push(kEdmaRegSrcBaseLo,   static_cast<uint32_t>(slice.hbm_src_va & 0xFFFFFFFFULL));
    push(kEdmaRegSrcBaseHi,   static_cast<uint32_t>(slice.hbm_src_va >> 32));
    push(kEdmaRegDstBaseLo,   static_cast<uint32_t>(slice.sram_dst_va & 0xFFFFFFFFULL));
    push(kEdmaRegDstBaseHi,   static_cast<uint32_t>(slice.sram_dst_va >> 32));
    push(kEdmaRegSrcTsize0,   len32);
    push(kEdmaRegDstTsize0,   len32);
    push(kEdmaRegWrCompLo,    static_cast<uint32_t>(sob_completion_addr & 0xFFFFFFFFULL));
    push(kEdmaRegWrCompHi,    static_cast<uint32_t>(sob_completion_addr >> 32));
    push(kEdmaRegWrCompWdata, sob_wdata);
    push(kEdmaRegCommit,      kEdmaQmanCommitLinearWrComp);
    return true;
}

// ============================================================================
// 3. Per-Layer Prefetch Payload Bundle & Multi-Layer SOB Overlap Schedule
// ============================================================================

enum class PrefetchPayloadKind : uint8_t {
    SharedExpert = 0u,
    DenseMlp     = 1u,
    MlaKvBProj   = 2u,
    KvPages      = 3u,
    HotExpert    = 4u,
};

struct PrefetchPayloadItem {
    PrefetchPayloadKind kind       = PrefetchPayloadKind::SharedExpert;
    uint64_t            hbm_src_va = 0ULL;
    uint64_t            bytes      = 0ULL;
    uint64_t            sram_va    = 0ULL; // Assigned inside layer's ping-pong bank (128B aligned)
    EdmaTransferSlices  edma_plan{};       // Disjoint 1..5 EDMA slice table for this item
};

struct LayerPrefetchSpec {
    uint32_t layer_id        = 0u;
    double   mme_compute_us  = 0.0; // Expected Layer L MME+TPC compute time (us)
    std::vector<PrefetchPayloadItem> items;
};

struct SobWaitTarget {
    bool     enabled = false;
    uint16_t sob_id  = 0u;
    uint32_t target  = 0u; // Monotonic cumulative SOB threshold
};

struct SobSignalOp {
    uint16_t sob_id    = 0u;
    uint32_t increment = 0u;
    uint32_t new_value = 0u; // Post-signal monotonic SOB value
};

struct LayerOverlapStep {
    uint32_t layer_id         = 0u;
    uint8_t  bank_idx         = 0u; // L & 1 (0 = Bank A, 1 = Bank B)
    uint64_t bank_base_addr   = 0ULL;
    uint64_t total_prefetch_bytes = 0ULL;
    uint32_t edma_engines_used    = 0u;

    // EDMA_L prefetch dependency & completion signal:
    //   - For L >= 2: waits on MME_{L-2} releasing bank (L & 1)!
    //   - For L == 0, 1: bank has never been used yet (no release wait).
    //   - Signals `edma_done_sob[L & 1]` upon finishing all items in Layer L.
    SobWaitTarget edma_wait_mme_release{};
    SobSignalOp   edma_signal_done{};

    // MME_L compute dependency & bank release signal:
    //   - Waits on `edma_done_sob[L & 1]` == `edma_signal_done.new_value`.
    //   - Signals `mme_release_sob[L & 1]` when MME_L finishes reading bank (L & 1),
    //     unblocking `EDMA_{L+2}` (which runs concurrently with `MME_{L+1}`).
    SobWaitTarget mme_wait_edma_done{};
    SobSignalOp   mme_signal_release{};

    // Resolved items with assigned SRAM VAs and 5-EDMA slice partitions.
    std::vector<PrefetchPayloadItem> resolved_items;

    // Expected Layer L compute duration carried from LayerPrefetchSpec.
    double mme_compute_us = 0.0;
};

struct SobBankPoolConfig {
    uint16_t edma_done_sob_bank_a   = 100u;
    uint16_t edma_done_sob_bank_b   = 101u;
    uint16_t mme_release_sob_bank_a = 102u;
    uint16_t mme_release_sob_bank_b = 103u;
    uint32_t mme_completions_per_layer = 2u; // 2 Gaudi 2 MME Master/Slave pairs
    uint32_t active_edma_engines    = kMaxEdmaEngines; // 1..5
};

struct PrefetchRingSchedule {
    SramRingLayout                layout{};
    SobBankPoolConfig             sob_cfg{};
    std::vector<LayerOverlapStep> steps;
    uint64_t                      peak_bank_used_bytes = 0ULL;
    bool                          valid                = false;
};

// Builds a full multi-layer double-buffered 5-EDMA prefetch ring schedule.
// Supports arbitrary layer counts (e.g. 45-layer GLM-5.3-Flash, 40-layer Qwen4-35B-A3B).
// Fails closed if any layer's payload exceeds `layout.bank_bytes` (16 MiB),
// if any SOB IDs alias each other, or if any item has invalid HBM VA / 0 bytes.
[[nodiscard]] inline bool build_prefetch_ring_schedule(
    const SramRingLayout& layout,
    const std::vector<LayerPrefetchSpec>& layers,
    const SobBankPoolConfig& sob_cfg,
    PrefetchRingSchedule& out,
    std::string* err = nullptr) {
    out = PrefetchRingSchedule{};
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (!layout.valid) return fail("SramRingLayout is not valid");
    if (layers.empty()) return fail("layers list must be non-empty");
    if (sob_cfg.active_edma_engines == 0u || sob_cfg.active_edma_engines > kMaxEdmaEngines) {
        return fail("active_edma_engines must be in 1..5");
    }
    if (sob_cfg.mme_completions_per_layer == 0u) {
        return fail("mme_completions_per_layer must be >= 1");
    }

    // Ensure all 4 hardware SOB IDs are strictly distinct so Bank A & Bank B
    // signals can never alias.
    const std::array<uint16_t, 4> sob_ids = {{
        sob_cfg.edma_done_sob_bank_a,
        sob_cfg.edma_done_sob_bank_b,
        sob_cfg.mme_release_sob_bank_a,
        sob_cfg.mme_release_sob_bank_b,
    }};
    for (size_t i = 0; i < sob_ids.size(); ++i) {
        if (sob_ids[i] >= kMaxHardwareSobId) {
            return fail("SOB ID exceeds Gaudi 2 hardware limit (< 8192)");
        }
        for (size_t j = i + 1; j < sob_ids.size(); ++j) {
            if (sob_ids[i] == sob_ids[j]) {
                return fail("SOB IDs for Bank A/B done & release must be distinct");
            }
        }
    }

    out.layout  = layout;
    out.sob_cfg = sob_cfg;
    out.steps.reserve(layers.size());

    // Monotonic cumulative counters per bank (0 = Bank A, 1 = Bank B).
    uint32_t edma_done_val[2]   = {0u, 0u};
    uint32_t mme_release_val[2] = {0u, 0u};
    uint32_t bank_uses[2]       = {0u, 0u};

    for (size_t idx = 0; idx < layers.size(); ++idx) {
        const auto& spec = layers[idx];
        const uint8_t bank = static_cast<uint8_t>(idx & 1u);
        const uint64_t bank_base = layout.bank_addr(bank);
        const uint16_t done_sob = (bank == 0u) ? sob_cfg.edma_done_sob_bank_a
                                               : sob_cfg.edma_done_sob_bank_b;
        const uint16_t rel_sob  = (bank == 0u) ? sob_cfg.mme_release_sob_bank_a
                                               : sob_cfg.mme_release_sob_bank_b;

        LayerOverlapStep step{};
        step.layer_id       = spec.layer_id;
        step.bank_idx       = bank;
        step.bank_base_addr = bank_base;
        step.mme_compute_us = spec.mme_compute_us;

        if (spec.items.empty()) {
            return fail("layer prefetch spec must contain at least one item (empty layer would deadlock SOB)");
        }

        uint64_t cursor = bank_base;
        uint32_t total_edma_sigs = 0u;
        uint32_t max_engines_used = 0u;

        step.resolved_items.reserve(spec.items.size());
        for (const auto& item : spec.items) {
            if (item.hbm_src_va == 0ULL || item.bytes == 0ULL) {
                return fail("prefetch item has zero HBM VA or zero bytes");
            }
            if (item.bytes > std::numeric_limits<uint64_t>::max() - item.hbm_src_va) {
                return fail("prefetch item HBM source VA range overflows 64-bit space");
            }
            const uint64_t aligned_sram = align_up_u64(cursor, kSramSliceAlignBytes);
            if (aligned_sram == 0ULL ||
                aligned_sram < bank_base ||
                aligned_sram > bank_base + layout.bank_bytes ||
                item.bytes > std::numeric_limits<uint64_t>::max() - aligned_sram ||
                item.bytes > (bank_base + layout.bank_bytes - aligned_sram)) {
                return fail("layer prefetch bundle exceeds 16 MiB ping-pong bank");
            }
            const uint64_t aligned_end = aligned_sram + item.bytes;

            PrefetchPayloadItem resolved = item;
            resolved.sram_va = aligned_sram;
            if (!partition_5edma_linear_transfer(
                    item.hbm_src_va,
                    aligned_sram,
                    item.bytes,
                    sob_cfg.active_edma_engines,
                    resolved.edma_plan,
                    err)) {
                return false;
            }

            const uint64_t next_cursor = align_up_u64(aligned_end, kSramSliceAlignBytes);
            if (next_cursor == 0ULL || next_cursor > bank_base + layout.bank_bytes) {
                return fail("aligned layer prefetch cursor exceeds 16 MiB ping-pong bank");
            }
            cursor = next_cursor;
            step.total_prefetch_bytes += item.bytes;
            total_edma_sigs += resolved.edma_plan.active_engines;
            max_engines_used = std::max(max_engines_used, resolved.edma_plan.active_engines);
            step.resolved_items.push_back(resolved);
        }

        const uint64_t bank_used = cursor - bank_base;
        out.peak_bank_used_bytes = std::max(out.peak_bank_used_bytes, bank_used);
        step.edma_engines_used   = max_engines_used;

        // If this bank was already consumed by an earlier layer (L-2), EDMA_L MUST wait
        // on MME_{L-2}'s bank-release SOB before writing a single byte into `bank`.
        if (bank_uses[bank] > 0u) {
            step.edma_wait_mme_release.enabled = true;
            step.edma_wait_mme_release.sob_id  = rel_sob;
            step.edma_wait_mme_release.target  = mme_release_val[bank];
        } else {
            step.edma_wait_mme_release.enabled = false;
            step.edma_wait_mme_release.sob_id  = rel_sob;
            step.edma_wait_mme_release.target  = 0u;
        }

        // EDMA_L signals completion on `done_sob` (enforce 15-bit Gaudi 2 SOB hardware limit <= 0x7FFF).
        if (total_edma_sigs == 0u || total_edma_sigs > kMaxHardwareSobValue - edma_done_val[bank]) {
            return fail("EDMA completion SOB target exceeds 15-bit hardware limit (0x7FFF)");
        }
        edma_done_val[bank] += total_edma_sigs;
        step.edma_signal_done.sob_id    = done_sob;
        step.edma_signal_done.increment = total_edma_sigs;
        step.edma_signal_done.new_value = edma_done_val[bank];

        // MME_L waits on EDMA_L completion before reading `bank`.
        step.mme_wait_edma_done.enabled = true;
        step.mme_wait_edma_done.sob_id  = done_sob;
        step.mme_wait_edma_done.target  = edma_done_val[bank];

        // MME_L releases `bank` when finished so EDMA_{L+2} can safely reuse it.
        if (sob_cfg.mme_completions_per_layer > kMaxHardwareSobValue - mme_release_val[bank]) {
            return fail("MME bank-release SOB target exceeds 15-bit hardware limit (0x7FFF)");
        }
        mme_release_val[bank] += sob_cfg.mme_completions_per_layer;
        step.mme_signal_release.sob_id    = rel_sob;
        step.mme_signal_release.increment = sob_cfg.mme_completions_per_layer;
        step.mme_signal_release.new_value = mme_release_val[bank];

        ++bank_uses[bank];
        out.steps.push_back(std::move(step));
    }

    out.valid = true;
    return true;
}

// ============================================================================
// 4. Discrete-Event Overlap Simulator & Zero-Bank-Aliasing Formal Verifier
// ============================================================================

struct EdmaOverlapHardwareModel {
    // Sustained 5-EDMA HBM2e -> SRAM aggregate bandwidth (GB/s).
    // Gaudi 2 peak HBM2e is 2450 GB/s; 5 compute EDMAs sustain ~1500-1800 GB/s.
    double edma_5eng_bw_gbps       = 1600.0;
    double per_item_qman_launch_us = 0.8;  // QMAN descriptor launch overhead
    double sob_fence_us            = 0.35; // Hardware SOB monitor + fence latency
};

struct LayerTimingWindow {
    uint32_t layer_id      = 0u;
    uint8_t  bank_idx      = 0u;
    double   edma_start_us = 0.0;
    double   edma_end_us   = 0.0;
    double   mme_start_us  = 0.0;
    double   mme_end_us    = 0.0;
};

struct OverlapSimulationResult {
    bool     ok                     = false;
    bool     zero_bank_aliasing     = false;
    uint32_t aliasing_violations    = 0u;
    uint32_t sob_ordering_errors    = 0u;
    double   serial_total_us        = 0.0;
    double   overlapped_total_us    = 0.0;
    double   total_edma_us          = 0.0;
    double   total_mme_us           = 0.0;
    double   hidden_prefetch_us     = 0.0;
    double   overlap_efficiency     = 0.0; // hidden_prefetch_us / total_edma_us
    double   speedup_vs_serial      = 0.0;
    std::vector<LayerTimingWindow> windows;
};

// Simulates the exact SOB-synchronized timeline of a `PrefetchRingSchedule`
// on 5 compute EDMAs + MME engines, and formally verifies:
//   1. Strict SOB causality (`mme_start[L] >= edma_end[L]`, `edma_start[L] >= mme_end[L-2]`).
//   2. Strictly zero bank aliasing across ALL pairs of operations targeting the same SRAM bank.
//   3. Quantifies hidden prefetch latency and overlap efficiency.
[[nodiscard]] inline OverlapSimulationResult simulate_overlap_schedule(
    const PrefetchRingSchedule& sched,
    const EdmaOverlapHardwareModel& hw = {}) {
    OverlapSimulationResult res{};
    if (!sched.valid || sched.steps.empty() || hw.edma_5eng_bw_gbps <= 0.0) {
        return res;
    }

    const double engine_scale =
        static_cast<double>(sched.sob_cfg.active_edma_engines) / static_cast<double>(kMaxEdmaEngines);
    const double eff_bw_bytes_per_us =
        hw.edma_5eng_bw_gbps * engine_scale * 1e3; // GB/s -> B/us (1e9 B/s = 1e3 B/us)

    res.windows.resize(sched.steps.size());

    double edma_engine_free_us = 0.0;
    double mme_engine_free_us  = 0.0;
    double bank_mme_release_us[2] = {0.0, 0.0};
    uint32_t last_edma_done[2]    = {0u, 0u};
    uint32_t last_mme_rel[2]      = {0u, 0u};

    for (size_t i = 0; i < sched.steps.size(); ++i) {
        const auto& st = sched.steps[i];
        const uint8_t bank = st.bank_idx & 1u;

        // Verify monotonic SOB progression.
        if (st.edma_wait_mme_release.enabled) {
            if (st.edma_wait_mme_release.target != last_mme_rel[bank] || last_mme_rel[bank] == 0u) {
                ++res.sob_ordering_errors;
            }
        } else if (i >= 2u) {
            // For L >= 2, bank reuse MUST wait on MME_{L-2}'s release SOB!
            ++res.sob_ordering_errors;
        }
        if (st.edma_signal_done.new_value <= last_edma_done[bank]) {
            ++res.sob_ordering_errors;
        }
        if (!st.mme_wait_edma_done.enabled ||
            st.mme_wait_edma_done.target != st.edma_signal_done.new_value) {
            ++res.sob_ordering_errors;
        }
        if (st.mme_signal_release.new_value <= last_mme_rel[bank]) {
            ++res.sob_ordering_errors;
        }

        // Compute EDMA_L duration.
        const double xfer_us =
            (st.total_prefetch_bytes > 0ULL)
                ? (static_cast<double>(st.total_prefetch_bytes) / eff_bw_bytes_per_us +
                   hw.per_item_qman_launch_us * static_cast<double>(st.resolved_items.size()))
                : 0.0;

        // EDMA_L can launch once the EDMA cluster is free AND (if L>=2) MME_{L-2} released `bank`.
        double edma_start = edma_engine_free_us;
        if (st.edma_wait_mme_release.enabled) {
            edma_start = std::max(edma_start, bank_mme_release_us[bank] + hw.sob_fence_us);
        }
        const double edma_end = edma_start + xfer_us;
        edma_engine_free_us = edma_end;

        // MME_L can launch once the MME cluster is free AND EDMA_L finished filling `bank`.
        const double mme_start = std::max(mme_engine_free_us, edma_end + hw.sob_fence_us);
        const double mme_end   = mme_start + std::max(0.0, st.mme_compute_us);
        mme_engine_free_us     = mme_end;
        bank_mme_release_us[bank] = mme_end;

        last_edma_done[bank] = st.edma_signal_done.new_value;
        last_mme_rel[bank]   = st.mme_signal_release.new_value;

        res.windows[i] = LayerTimingWindow{
            st.layer_id, bank, edma_start, edma_end, mme_start, mme_end
        };

        res.total_edma_us += xfer_us;
        res.total_mme_us  += std::max(0.0, st.mme_compute_us);
    }

    // Exhaustive O(N^2) formal check for ZERO bank aliasing on both Bank A and Bank B:
    // No EDMA write window on bank `b` may ever intersect ANY other EDMA write or MME read
    // window on the same bank `b`!
    constexpr double kEps = 1e-9;
    auto intervals_overlap = [](double a0, double a1, double b0, double b1) noexcept -> bool {
        return (a0 < b1 - kEps) && (b0 < a1 - kEps);
    };

    for (size_t i = 0; i < res.windows.size(); ++i) {
        const auto& wi = res.windows[i];
        // Self check: EDMA_i must finish before MME_i starts.
        if (wi.edma_end_us > wi.mme_start_us + kEps) {
            ++res.aliasing_violations;
        }
        for (size_t j = i + 1; j < res.windows.size(); ++j) {
            const auto& wj = res.windows[j];
            if (wi.bank_idx != wj.bank_idx) continue;
            // Same physical bank! Check all 4 cross-layer interval pairs:
            if (intervals_overlap(wi.edma_start_us, wi.edma_end_us, wj.edma_start_us, wj.edma_end_us) ||
                intervals_overlap(wi.edma_start_us, wi.edma_end_us, wj.mme_start_us,  wj.mme_end_us)  ||
                intervals_overlap(wi.mme_start_us,  wi.mme_end_us,  wj.edma_start_us, wj.edma_end_us) ||
                intervals_overlap(wi.mme_start_us,  wi.mme_end_us,  wj.mme_start_us,  wj.mme_end_us)) {
                ++res.aliasing_violations;
            }
        }
    }

    res.serial_total_us     = res.total_edma_us + res.total_mme_us;
    res.overlapped_total_us = res.windows.back().mme_end_us;
    res.hidden_prefetch_us  = std::max(0.0, res.serial_total_us - res.overlapped_total_us);
    res.overlap_efficiency  = (res.total_edma_us > 0.0)
                                  ? std::clamp(res.hidden_prefetch_us / res.total_edma_us, 0.0, 1.0)
                                  : 0.0;
    res.speedup_vs_serial   = (res.overlapped_total_us > 0.0)
                                  ? (res.serial_total_us / res.overlapped_total_us)
                                  : 1.0;
    res.zero_bank_aliasing  = (res.aliasing_violations == 0u);
    res.ok                  = res.zero_bank_aliasing && (res.sob_ordering_errors == 0u);
    return res;
}

// Convenience preset builders for GLM-5.3-Flash (45L) and Qwen4-35B-A3B (40L).
[[nodiscard]] inline std::vector<LayerPrefetchSpec> make_glm53_45layer_prefetch_specs(
    uint64_t hbm_weight_base = 0x200000000ULL,
    uint64_t hbm_kv_base     = 0x600000000ULL,
    uint64_t shared_exp_bytes = 6ULL * 1024ULL * 1024ULL,  // 6 MiB shared expert FP8/BF16
    uint64_t mla_kv_b_bytes   = 4ULL * 1024ULL * 1024ULL,  // 4 MiB MLA kv_b_proj
    uint64_t kv_pages_bytes   = 2ULL * 1024ULL * 1024ULL,  // 2 MiB active KV pages
    double   mme_compute_us   = 22.0) {
    constexpr uint32_t kGlmLayers = 45u;
    std::vector<LayerPrefetchSpec> specs;
    specs.reserve(kGlmLayers);
    for (uint32_t l = 0u; l < kGlmLayers; ++l) {
        LayerPrefetchSpec s{};
        s.layer_id       = l;
        s.mme_compute_us = mme_compute_us;
        const uint64_t layer_off = static_cast<uint64_t>(l) * (16ULL * 1024ULL * 1024ULL);
        s.items.push_back(PrefetchPayloadItem{
            PrefetchPayloadKind::SharedExpert, hbm_weight_base + layer_off, shared_exp_bytes, 0ULL, {}
        });
        s.items.push_back(PrefetchPayloadItem{
            PrefetchPayloadKind::MlaKvBProj,
            hbm_weight_base + layer_off + shared_exp_bytes,
            mla_kv_b_bytes,
            0ULL,
            {}
        });
        s.items.push_back(PrefetchPayloadItem{
            PrefetchPayloadKind::KvPages,
            hbm_kv_base + static_cast<uint64_t>(l) * kv_pages_bytes,
            kv_pages_bytes,
            0ULL,
            {}
        });
        specs.push_back(std::move(s));
    }
    return specs;
}

[[nodiscard]] inline std::vector<LayerPrefetchSpec> make_qwen4_40layer_prefetch_specs(
    uint64_t hbm_weight_base = 0x300000000ULL,
    uint64_t hbm_kv_base     = 0x700000000ULL,
    uint64_t shared_mlp_bytes = 5ULL * 1024ULL * 1024ULL,  // 5 MiB shared expert / dense MLP
    uint64_t kv_pages_bytes   = 3ULL * 1024ULL * 1024ULL,  // 3 MiB GDN/Attn KV pages
    double   mme_compute_us   = 18.0) {
    constexpr uint32_t kQwen4Layers = 40u;
    std::vector<LayerPrefetchSpec> specs;
    specs.reserve(kQwen4Layers);
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        LayerPrefetchSpec s{};
        s.layer_id       = l;
        s.mme_compute_us = mme_compute_us;
        const uint64_t layer_off = static_cast<uint64_t>(l) * (16ULL * 1024ULL * 1024ULL);
        s.items.push_back(PrefetchPayloadItem{
            PrefetchPayloadKind::DenseMlp, hbm_weight_base + layer_off, shared_mlp_bytes, 0ULL, {}
        });
        s.items.push_back(PrefetchPayloadItem{
            PrefetchPayloadKind::KvPages,
            hbm_kv_base + static_cast<uint64_t>(l) * kv_pages_bytes,
            kv_pages_bytes,
            0ULL,
            {}
        });
        specs.push_back(std::move(s));
    }
    return specs;
}

} // namespace banz::sram_prefetch
