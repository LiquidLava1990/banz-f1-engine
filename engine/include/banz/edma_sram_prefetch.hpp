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
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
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

// ============================================================================
// 5. W16 Live 5-EDMA Static QMAN Decode Prefetch (Non-Aliasing Tail SRAM,
//    256B-Aligned Striped 5-EDMA ECBs, Hardware SOB/MON Headroom & Verifiers)
// ============================================================================

inline constexpr uint64_t kEdmaQmanAlignBytes           = 256ULL;
inline constexpr uint32_t kMaxStaticEdmaChunkBytes      = 8160u;
inline constexpr uint64_t kDefaultMinPingPongBankBytes  = 2ULL * 1024ULL * 1024ULL; // 2 MiB floor (fits sh_down)

// Silicon-exact Gaudi 2 compute_edma QMAN & Sync Manager addresses (habanalabs 1.24.2
// `gaudi2_blocks_linux_driver.h` / `dcore0_edma0_qm_regs.h`).
inline constexpr uint64_t kG2Dcore0Edma0QmBase          = 0x1000007FFC1CA000ULL;
inline constexpr uint64_t kG2EdmaQmStride               = 0x0000000000010000ULL;
inline constexpr uint64_t kG2DcoreStride                = 0x0000000000200000ULL;
inline constexpr uint64_t kG2QmCpFence3Rdata4           = 0x02DCULL;
inline constexpr uint64_t kG2QmCpFence3Cnt4             = 0x032CULL;
inline constexpr uint8_t  kG2EdmaQmanFenceId            = 3u;

inline constexpr uint64_t kG2Dcore0SmObjsBase           = 0x1000007FFC100000ULL;
inline constexpr uint64_t kG2SmMonPayAddrLOff           = 0x08000ULL;
inline constexpr uint64_t kG2SmMonPayAddrHOff           = 0x0A000ULL;
inline constexpr uint64_t kG2SmMonPayDataOff            = 0x0C000ULL;
inline constexpr uint64_t kG2SmMonArmOff                = 0x0E000ULL;
inline constexpr uint64_t kG2SmMonConfigOff             = 0x10000ULL;

inline constexpr uint32_t kEdmaSobAtomicNoop            = 0x80000000u; // Atomic SOB += 0 (sink SOB)
inline constexpr uint64_t kQwen4ShGateUpBytes           = 1024ULL * 2048ULL * 2ULL; // 4.0 MiB BF16
inline constexpr uint64_t kQwen4ShDownBytes             = 2048ULL * 512ULL * 2ULL;  // 2.0 MiB BF16
inline constexpr uint64_t kQwen4RouterWBytes            = 256ULL  * 2048ULL * 2ULL; // 1.0 MiB BF16

// Returns exact Gaudi 2 LBW QM base address for compute_edma[engine_idx] (`engine_idx in 0..4`):
//   0 -> DCORE0_EDMA_0, 1 -> DCORE0_EDMA_1, 2 -> DCORE1_EDMA_0, 3 -> DCORE1_EDMA_1, 4 -> DCORE2_EDMA_0.
[[nodiscard]] inline constexpr uint64_t gaudi2_compute_edma_qm_base(uint32_t engine_idx) noexcept {
    if (engine_idx >= kMaxEdmaEngines) return 0ULL;
    const uint64_t dcore = static_cast<uint64_t>(engine_idx / 2u);
    const uint64_t local = static_cast<uint64_t>(engine_idx % 2u);
    return kG2Dcore0Edma0QmBase + dcore * kG2DcoreStride + local * kG2EdmaQmStride;
}

[[nodiscard]] inline constexpr uint64_t gaudi2_compute_edma_fence_rdata_addr(uint32_t engine_idx) noexcept {
    const uint64_t qm = gaudi2_compute_edma_qm_base(engine_idx);
    return (qm != 0ULL) ? (qm + kG2QmCpFence3Rdata4) : 0ULL;
}

// Overflow-safe half-open interval overlap check `[a_base, a_base + a_bytes) vs [b_base, b_base + b_bytes)`.
[[nodiscard]] inline constexpr bool ranges_overlap_u64(uint64_t a_base,
                                                       uint64_t a_bytes,
                                                       uint64_t b_base,
                                                       uint64_t b_bytes) noexcept {
    if (a_bytes == 0ULL || b_bytes == 0ULL) return false;
    if (a_bytes > std::numeric_limits<uint64_t>::max() - a_base ||
        b_bytes > std::numeric_limits<uint64_t>::max() - b_base) {
        return true; // Conservative fail-closed on 64-bit wraparound
    }
    const uint64_t a_end = a_base + a_bytes;
    const uint64_t b_end = b_base + b_bytes;
    return (a_base < b_end) && (b_base < a_end);
}

struct SramReservedRegion {
    const char* name  = "";
    uint64_t    base  = 0ULL;
    uint64_t    bytes = 0ULL;
};

// Verifies that `layout`'s Bank A & Bank B are 256B-aligned, strictly disjoint from each other,
// stay within `[sram_base + guard_bottom, sram_base + sram_usable]`, and NEVER alias any
// reserved SRAM region (guard, hot_pin, decode_ovl, hot_exp_cache, etc.).
[[nodiscard]] inline bool verify_zero_sram_aliasing(
    const SramRingLayout& layout,
    const std::vector<SramReservedRegion>& reserved,
    std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!layout.valid || layout.sram_base_addr == 0ULL || layout.bank_bytes == 0ULL) {
        return fail("invalid SramRingLayout");
    }
    if (layout.guard_bottom_bytes < kSramGuardBottomBytes) {
        return fail("guard_bottom_bytes < 64 KiB floor");
    }
    if (layout.sram_usable_bytes > std::numeric_limits<uint64_t>::max() - layout.sram_base_addr) {
        return fail("SRAM usable range overflows uint64");
    }
    const uint64_t guard_end = layout.sram_base_addr + layout.guard_bottom_bytes;
    const uint64_t sram_end  = layout.sram_base_addr + layout.sram_usable_bytes;
    if (guard_end < layout.sram_base_addr || guard_end >= sram_end) {
        return fail("SRAM guard covers entire usable window");
    }
    if ((layout.bank_a_addr % kEdmaQmanAlignBytes) != 0ULL ||
        (layout.bank_b_addr % kEdmaQmanAlignBytes) != 0ULL ||
        (layout.bank_bytes  % kEdmaQmanAlignBytes) != 0ULL) {
        return fail("ping-pong banks must be strictly 256-byte aligned");
    }
    if (layout.bank_bytes > std::numeric_limits<uint64_t>::max() - layout.bank_a_addr ||
        layout.bank_bytes > std::numeric_limits<uint64_t>::max() - layout.bank_b_addr) {
        return fail("bank range overflows uint64");
    }
    const uint64_t a_end = layout.bank_a_addr + layout.bank_bytes;
    const uint64_t b_end = layout.bank_b_addr + layout.bank_bytes;
    if (layout.bank_a_addr < guard_end || a_end > sram_end) {
        return fail("Bank A escapes [sram_base + guard, sram_base + sram_usable]");
    }
    if (layout.bank_b_addr < guard_end || b_end > sram_end) {
        return fail("Bank B escapes [sram_base + guard, sram_base + sram_usable]");
    }
    if (ranges_overlap_u64(layout.bank_a_addr, layout.bank_bytes,
                           layout.bank_b_addr, layout.bank_bytes)) {
        return fail("Bank A and Bank B overlap");
    }
    for (const auto& r : reserved) {
        if (r.bytes == 0ULL) continue;
        if (ranges_overlap_u64(layout.bank_a_addr, layout.bank_bytes, r.base, r.bytes)) {
            return fail(std::string("Bank A aliases reserved SRAM region: ") + (r.name ? r.name : "?"));
        }
        if (ranges_overlap_u64(layout.bank_b_addr, layout.bank_bytes, r.base, r.bytes)) {
            return fail(std::string("Bank B aliases reserved SRAM region: ") + (r.name ? r.name : "?"));
        }
    }
    return true;
}

// Carves strictly non-aliasing 256B-aligned Bank A & Bank B out of Qwen4's free SRAM tail
// `[free_tail_va, min(sram_base + sram_usable, free_tail_va + free_tail_bytes))`.
// Fails closed if the resulting per-bank capacity is below `min_bank_bytes` or if either
// bank aliases ANY region in `reserved` (guard, hot_pin, decode_ovl, hot_exp_cache).
[[nodiscard]] inline bool build_non_aliasing_sram_ring_layout(
    SramRingLayout& out,
    uint64_t sram_base_addr,
    uint64_t sram_usable_bytes,
    uint64_t free_tail_va,
    uint64_t free_tail_bytes,
    const std::vector<SramReservedRegion>& reserved,
    uint64_t min_bank_bytes = kDefaultMinPingPongBankBytes,
    uint64_t guard_bottom_bytes = kSramGuardBottomBytes,
    std::string* err = nullptr) {
    out = SramRingLayout{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (sram_base_addr == 0ULL || sram_usable_bytes <= guard_bottom_bytes) {
        return fail("invalid SRAM base or usable size");
    }
    if (guard_bottom_bytes < kSramGuardBottomBytes) {
        return fail("guard_bottom_bytes < 64 KiB floor");
    }
    if (sram_usable_bytes > std::numeric_limits<uint64_t>::max() - sram_base_addr ||
        free_tail_bytes   > std::numeric_limits<uint64_t>::max() - free_tail_va) {
        return fail("SRAM address range overflows uint64");
    }
    const uint64_t guard_end = sram_base_addr + guard_bottom_bytes;
    const uint64_t sram_end  = sram_base_addr + sram_usable_bytes;
    if (free_tail_va < guard_end || free_tail_va >= sram_end || free_tail_bytes == 0ULL) {
        return fail("free SRAM tail lies outside usable [sram_base + guard, sram_end)");
    }
    if (free_tail_va + free_tail_bytes > sram_end) {
        return fail("free SRAM tail extends past sram_base + sram_usable");
    }
    const uint64_t tail_start = align_up_u64(free_tail_va, kEdmaQmanAlignBytes);
    const uint64_t tail_end   = align_down_u64(free_tail_va + free_tail_bytes, kEdmaQmanAlignBytes);
    if (tail_start == 0ULL || tail_end <= tail_start) {
        return fail("256B-aligned free SRAM tail is empty");
    }
    const uint64_t bank_bytes = align_down_u64((tail_end - tail_start) / 2ULL, kEdmaQmanAlignBytes);
    if (bank_bytes < min_bank_bytes || bank_bytes == 0ULL) {
        return fail("free SRAM tail too small for 2x ping-pong banks");
    }

    SramRingLayout cand{};
    cand.sram_base_addr     = sram_base_addr;
    cand.sram_usable_bytes  = sram_usable_bytes;
    cand.guard_bottom_bytes = guard_bottom_bytes;
    cand.bank_a_addr        = tail_start;
    cand.bank_b_addr        = tail_start + bank_bytes;
    cand.bank_bytes         = bank_bytes;
    cand.hot_scratch_addr   = guard_end;
    cand.hot_scratch_bytes  = (tail_start > guard_end) ? (tail_start - guard_end) : 0ULL;
    cand.valid              = true;

    if (!verify_zero_sram_aliasing(cand, reserved, err)) {
        return false;
    }
    out = cand;
    return true;
}

// Striped 1..5 compute EDMA linear transfer partitioner with configurable alignment (default 256B).
// Guarantees zero gaps, zero overlaps, exact total_bytes coverage, and every slice start aligned
// to `align_bytes` (when `sram_dst_va` is aligned to `align_bytes`).
[[nodiscard]] inline bool partition_5edma_linear_transfer_aligned(
    uint64_t hbm_src_va,
    uint64_t sram_dst_va,
    uint64_t total_bytes,
    uint32_t requested_engines,
    uint64_t align_bytes,
    EdmaTransferSlices& out,
    std::string* err = nullptr) noexcept {
    out = EdmaTransferSlices{};
    auto fail = [&](const char* msg) noexcept -> bool {
        if (err) *err = msg;
        return false;
    };
    if (align_bytes == 0ULL || (align_bytes & (align_bytes - 1ULL)) != 0ULL ||
        align_bytes < kSramSliceAlignBytes) {
        return fail("align_bytes must be a power of 2 >= 128B");
    }
    if (hbm_src_va == 0ULL || sram_dst_va == 0ULL) {
        return fail("hbm_src_va and sram_dst_va must be non-zero");
    }
    if ((sram_dst_va % align_bytes) != 0ULL) {
        return fail("sram_dst_va is not aligned to align_bytes");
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

    const uint64_t full_chunks = total_bytes / align_bytes;
    const uint64_t rem_bytes   = total_bytes % align_bytes;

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
            uint64_t len = (base_chunks + (e < extra_chunks ? 1ULL : 0ULL)) * align_bytes;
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

[[nodiscard]] inline bool partition_5edma_linear_transfer_256(
    uint64_t hbm_src_va,
    uint64_t sram_dst_va,
    uint64_t total_bytes,
    uint32_t requested_engines,
    EdmaTransferSlices& out,
    std::string* err = nullptr) noexcept {
    return partition_5edma_linear_transfer_aligned(
        hbm_src_va, sram_dst_va, total_bytes, requested_engines, kEdmaQmanAlignBytes, out, err);
}

// ============================================================================
// 5a. Static QMAN 5-EDMA ECB Image Builder & Binary Verifier
// ============================================================================

enum class EdmaQmanSyncMode : uint8_t {
    // Gate C1/C2 silicon-verified mode for outer ALLOC_BARRIER_V2(kAll) ... DISPATCH_BARRIER(kAll):
    // WR_COMP writes atomic +0 to card's dummy tpc_sink_sob; tail NOP (EB=1, MB=1, SWTC=1) drains
    // all 5 EDMAs cleanly to outer DISPATCH_BARRIER(kAll) with zero SOB drift across infinite steps.
    OuterBarrierSink = 0u,
    // Monotonic QMAN SOB/MON mode: optional pre-transfer MON_ARM + QMAN FENCE3 wait on MME bank
    // release SOB, and WR_COMP atomic += 1 (0x80000001u) to monotonic edma_done_sob[bank].
    MonotonicSobMon  = 1u,
};

struct EdmaQmanSobWaitSpec {
    bool     enabled      = false;
    uint64_t sm_base_addr = 0ULL;
    std::array<uint16_t, kMaxEdmaEngines> mon_edma_ids{};
    uint16_t wait_sob_id  = 0u;
    uint16_t wait_target  = 0u;
};

struct EdmaStaticEcbResult {
    std::vector<uint8_t> image;
    uint32_t dyn_off           = 0u;
    uint32_t stat_off          = 0u;
    uint16_t static_chunks     = 0u;
    uint16_t eng_offset_chunks = 0u;
    bool     single_static     = true;
    uint32_t total_engines     = 0u;
    uint32_t active_engines    = 0u;
    uint32_t total_slices      = 0u;
    uint64_t total_bytes       = 0ULL;
};

// Builds a complete, 256B-aligned Gaudi 2 Static + Dynamic ECB image for `kScalGroupEdma`
// covering all items in `resolved_items` striped across `active_engines` (1..5) compute EDMAs.
// Emits verified shadow-persistent DMA_CORE_CTX clears (0xB874, 0xB87C..0xB8B8, 0xB8C8..0xB8D4)
// before every linear COMMIT = 0x80000001u, optional QMAN MON_ARM + CP_FENCE3 wait, and tail
// QMAN NOP (EB=1 when active, MB=1, SWTC=1).
[[nodiscard]] inline bool build_static_qman_5edma_ecb_image(
    const std::vector<PrefetchPayloadItem>& resolved_items,
    uint32_t active_engines,
    uint32_t total_engines,
    uint64_t wr_comp_sob_addr,
    EdmaQmanSyncMode sync_mode,
    const EdmaQmanSobWaitSpec* pre_wait,
    EdmaStaticEcbResult& out,
    std::string* err = nullptr) {
    out = EdmaStaticEcbResult{};
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (resolved_items.empty()) return fail("build_static_qman_5edma_ecb_image: empty items");
    if (active_engines == 0u || active_engines > kMaxEdmaEngines ||
        total_engines == 0u || active_engines > total_engines || total_engines > 8u) {
        return fail("build_static_qman_5edma_ecb_image: invalid engine count");
    }
    if (wr_comp_sob_addr == 0ULL || (wr_comp_sob_addr & 3ULL) != 0ULL) {
        return fail("build_static_qman_5edma_ecb_image: wr_comp_sob_addr must be non-zero & 4B aligned");
    }
    const bool emit_pre_wait = (sync_mode == EdmaQmanSyncMode::MonotonicSobMon &&
                                pre_wait != nullptr && pre_wait->enabled);
    if (emit_pre_wait) {
        if (pre_wait->sm_base_addr == 0ULL || (pre_wait->sm_base_addr & 0xFFFFULL) != 0ULL) {
            return fail("build_static_qman_5edma_ecb_image: invalid sm_base_addr for MON_ARM");
        }
        if (pre_wait->wait_sob_id >= kMaxHardwareSobId ||
            pre_wait->wait_target == 0u || pre_wait->wait_target > kMaxHardwareSobValue) {
            return fail("build_static_qman_5edma_ecb_image: invalid wait SOB id or target");
        }
        for (uint32_t e = 0u; e < active_engines; ++e) {
            if (pre_wait->mon_edma_ids[e] >= 2048u) {
                return fail("build_static_qman_5edma_ecb_image: mon_edma_id >= 2048");
            }
        }
    }

    std::vector<std::vector<uint8_t>> raw_pkts(total_engines);
    std::vector<bool> eng_has_dma(total_engines, false);

    // Pre-partition all items with strict 256B stripe alignment so we know which engines are active.
    std::vector<EdmaTransferSlices> item_slices(resolved_items.size());
    uint64_t total_bytes = 0ULL;
    uint32_t total_slices = 0u;
    for (size_t i = 0u; i < resolved_items.size(); ++i) {
        const auto& it = resolved_items[i];
        if (!partition_5edma_linear_transfer_256(
                it.hbm_src_va, it.sram_va, it.bytes, active_engines, item_slices[i], err)) {
            return false;
        }
        for (uint32_t e = 0u; e < item_slices[i].active_engines; ++e) {
            if (item_slices[i].slices[e].bytes > 0ULL) {
                eng_has_dma[e] = true;
                ++total_slices;
            }
        }
        total_bytes += it.bytes;
    }

    // 1. Optional pre-transfer QMAN MON_ARM + CP_FENCE3 wait before any engine touches the target bank.
    if (emit_pre_wait) {
        const uint32_t arm_val = ::ge::make_g2_mon_arm(
            pre_wait->wait_sob_id, pre_wait->wait_target, /*equal_mode=*/false);
        for (uint32_t e = 0u; e < active_engines; ++e) {
            if (!eng_has_dma[e]) continue;
            const uint64_t mon_arm_addr =
                pre_wait->sm_base_addr + kG2SmMonArmOff + 4ULL * static_cast<uint64_t>(pre_wait->mon_edma_ids[e]);
            ::ge::append_qman_msg_long(raw_pkts[e], mon_arm_addr, arm_val,
                                       /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/false);
            ::ge::append_qman_fence(raw_pkts[e], kG2EdmaQmanFenceId, /*target=*/1u, /*dec=*/1u,
                                    /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/false);
        }
    }

    // 2. Emit exact Gaudi 2 static QMAN WREG_32 linear DMA descriptors across active engines.
    const uint32_t wr_wdata = (sync_mode == EdmaQmanSyncMode::MonotonicSobMon)
                                  ? kDefaultSobIncOne
                                  : kEdmaSobAtomicNoop;
    for (size_t i = 0u; i < item_slices.size(); ++i) {
        const auto& plan = item_slices[i];
        for (uint32_t e = 0u; e < plan.active_engines; ++e) {
            const auto& sl = plan.slices[e];
            if (sl.bytes == 0ULL) continue;
            const uint32_t sz = static_cast<uint32_t>(sl.bytes);
            auto& p = raw_pkts[e];
            ::ge::append_qman_wreg32(p, kEdmaRegCtrl, 0u, false);
            ::ge::append_qman_wreg32(p, kEdmaRegSrcTsize0, sz, false);
            for (uint16_t r = kEdmaRegDimsZeroFirst; r <= kEdmaRegDimsZeroLast; r = static_cast<uint16_t>(r + 4u)) {
                ::ge::append_qman_wreg32(p, r, 0u, false);
            }
            ::ge::append_qman_wreg32(p, kEdmaRegWrCompHi, static_cast<uint32_t>(wr_comp_sob_addr >> 32), false);
            ::ge::append_qman_wreg32(p, kEdmaRegWrCompLo, static_cast<uint32_t>(wr_comp_sob_addr & 0xFFFFFFFFULL), false);
            ::ge::append_qman_wreg32(p, kEdmaRegWrCompWdata, wr_wdata, false);
            ::ge::append_qman_wreg32(p, kEdmaRegSrcOffsetLo, 0u, false);
            ::ge::append_qman_wreg32(p, kEdmaRegSrcOffsetHi, 0u, false);
            ::ge::append_qman_wreg32(p, kEdmaRegDstOffsetLo, 0u, false);
            ::ge::append_qman_wreg32(p, kEdmaRegDstOffsetHi, 0u, false);
            ::ge::append_qman_wreg32(p, kEdmaRegSrcBaseLo, static_cast<uint32_t>(sl.hbm_src_va & 0xFFFFFFFFULL), false);
            ::ge::append_qman_wreg32(p, kEdmaRegSrcBaseHi, static_cast<uint32_t>(sl.hbm_src_va >> 32), false);
            ::ge::append_qman_wreg32(p, kEdmaRegDstBaseLo, static_cast<uint32_t>(sl.sram_dst_va & 0xFFFFFFFFULL), false);
            ::ge::append_qman_wreg32(p, kEdmaRegDstBaseHi, static_cast<uint32_t>(sl.sram_dst_va >> 32), false);
            ::ge::append_qman_wreg32(p, kEdmaRegDstTsize0, sz, false);
            ::ge::append_qman_wreg32(p, kEdmaRegCommit, kEdmaQmanCommitLinearWrComp, false);
        }
    }

    // 3. Tail QMAN NOP (EB=1 if DMA issued, MB=1, SWTC=1) and packet-aligned chunking <= 8160 B.
    struct EngChunk {
        uint8_t              cpu_index = 0u;
        uint32_t             rel_off   = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<EngChunk> all_chunks;
    uint32_t cur_rel = 0u;
    for (uint32_t e = 0u; e < total_engines; ++e) {
        auto& p = raw_pkts[e];
        ::ge::append_qman_nop(p, /*eng_barrier=*/!p.empty(), /*msg_barrier=*/true, /*swtc=*/true);
        // Every packet here is 8B (WREG32/FENCE/NOP) or 16B (MSG_LONG); chunk on 16B boundary.
        size_t pos = 0u;
        while (pos < p.size()) {
            const size_t max_take = (kMaxStaticEdmaChunkBytes & ~15u);
            size_t take = std::min<size_t>(p.size() - pos, max_take);
            if (pos + take < p.size()) {
                // Never split a 16-byte MSG_LONG packet across chunks: walk packet lengths cleanly.
                size_t walk = 0u;
                while (pos + walk + 8u <= p.size()) {
                    uint32_t hdr = 0u;
                    std::memcpy(&hdr, p.data() + pos + walk + 4u, 4u);
                    const uint32_t op = (hdr >> 24) & 0x1Fu;
                    const size_t pkt_len = (op == ::ge::kQmanMsgLong) ? 16u : 8u;
                    if (walk + pkt_len > max_take || pos + walk + pkt_len > p.size()) break;
                    walk += pkt_len;
                }
                if (walk == 0u) return fail("build_static_qman_5edma_ecb_image: packet exceeds chunk cap");
                take = walk;
            }
            EngChunk ec{};
            ec.cpu_index = static_cast<uint8_t>(e);
            ec.rel_off   = cur_rel;
            ec.bytes.assign(p.begin() + static_cast<ptrdiff_t>(pos),
                            p.begin() + static_cast<ptrdiff_t>(pos + take));
            cur_rel = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(cur_rel) + take, 64ULL));
            all_chunks.push_back(std::move(ec));
            pos += take;
        }
    }

    ::ge::EngineEcbBuilder dyn, stat_probe;
    dyn.begin(true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    stat_probe.begin(true);
    for (const auto& ec : all_chunks) {
        stat_probe.emit_static_desc(ec.cpu_index, 1u, 0u, static_cast<uint16_t>(ec.bytes.size()), false);
    }
    stat_probe.finish_256();
    if (dyn.has_error() || stat_probe.has_error()) {
        return fail("build_static_qman_5edma_ecb_image: ECB builder overflow");
    }

    constexpr uint32_t kDynOff  = 0x000u;
    constexpr uint32_t kStatOff = ::ge::kEcbChunkBytes; // 0x100u
    const uint32_t stat_bytes   = static_cast<uint32_t>(stat_probe.size());
    const uint32_t payload_base = kStatOff + stat_bytes;
    const uint32_t total_bytes_img = static_cast<uint32_t>(align_up_u64(payload_base + cur_rel, kEdmaQmanAlignBytes));

    ::ge::EngineEcbBuilder stat;
    stat.begin(true);
    for (const auto& ec : all_chunks) {
        stat.emit_static_desc(ec.cpu_index, 1u, payload_base + ec.rel_off,
                              static_cast<uint16_t>(ec.bytes.size()), false);
    }
    stat.finish_256();
    if (stat.size() != stat_bytes) {
        return fail("build_static_qman_5edma_ecb_image: static ECB size mismatch");
    }

    out.image.assign(total_bytes_img, 0u);
    std::memcpy(out.image.data() + kDynOff, dyn.bytes().data(), ::ge::kEcbChunkBytes);
    std::memcpy(out.image.data() + kStatOff, stat.bytes().data(), stat_bytes);
    for (const auto& ec : all_chunks) {
        std::memcpy(out.image.data() + payload_base + ec.rel_off, ec.bytes.data(), ec.bytes.size());
    }
    out.dyn_off           = kDynOff;
    out.stat_off          = kStatOff;
    out.static_chunks     = static_cast<uint16_t>((kStatOff - kDynOff) / ::ge::kEcbChunkBytes);
    out.eng_offset_chunks = 0u;
    out.single_static     = (stat.chunk_count() == 1u);
    out.total_engines     = total_engines;
    out.active_engines    = active_engines;
    out.total_slices      = total_slices;
    out.total_bytes       = total_bytes;
    return true;
}

struct VerifiedEdmaTransfer {
    uint8_t  engine_id          = 0u;
    uint64_t src_va             = 0ULL;
    uint64_t dst_va             = 0ULL;
    uint32_t bytes              = 0u;
    uint64_t wr_comp_addr       = 0ULL;
    uint32_t wr_comp_wdata      = 0u;
    uint32_t commit_val         = 0u;
    bool     shadow_regs_zeroed = false;
};

struct VerifiedEdmaEcbReport {
    bool                              ok                = false;
    uint32_t                          engines_with_swtc = 0u;
    uint32_t                          mon_arms_found    = 0u;
    uint32_t                          fence_waits_found = 0u;
    uint64_t                          total_bytes       = 0ULL;
    std::vector<VerifiedEdmaTransfer> transfers;
    std::string                       error;
};

// Parses a built static QMAN 5-EDMA ECB binary image and verifies alignment, ECB chunk headers,
// shadow-persistent DMA_CORE_CTX zeroing before every COMMIT=0x80000001u, SWTC=1 termination on
// every engine, and optional strict containment inside `expected_bank_idx`.
[[nodiscard]] inline VerifiedEdmaEcbReport verify_static_qman_5edma_ecb_image(
    const EdmaStaticEcbResult& ecb,
    const SramRingLayout* optional_layout = nullptr,
    uint8_t expected_bank_idx = 0u) {
    VerifiedEdmaEcbReport rpt{};
    auto fail = [&](const std::string& msg) -> VerifiedEdmaEcbReport {
        rpt.ok    = false;
        rpt.error = msg;
        return rpt;
    };
    if (ecb.image.empty() || (ecb.image.size() % kEdmaQmanAlignBytes) != 0u) {
        return fail("ECB image must be non-empty and 256-byte aligned");
    }
    if ((ecb.dyn_off % ::ge::kEcbChunkBytes) != 0u || (ecb.stat_off % ::ge::kEcbChunkBytes) != 0u ||
        ecb.stat_off >= ecb.image.size()) {
        return fail("ECB dyn/stat offsets invalid");
    }
    if (ecb.total_engines == 0u || ecb.total_engines > 8u) {
        return fail("invalid total_engines");
    }

    // Reassemble per-engine raw QMAN byte streams from static ECB `EngCmdStaticDescV2` entries.
    std::vector<std::vector<uint8_t>> eng_streams(ecb.total_engines);
    if (ecb.stat_off + ::ge::kEcbChunkBytes > ecb.image.size()) {
        return fail("static ECB truncated before first 256B chunk");
    }
    ::ge::EngCmdListSize list_hdr{};
    std::memcpy(&list_hdr, ecb.image.data() + ecb.stat_off, sizeof(list_hdr));
    if (list_hdr.cmd_type != ::ge::kEcbListSize ||
        list_hdr.list_size < ::ge::kEcbChunkBytes ||
        (list_hdr.list_size % ::ge::kEcbChunkBytes) != 0u ||
        ecb.stat_off + list_hdr.list_size > ecb.image.size()) {
        return fail("invalid static ECB EngCmdListSize header");
    }
    const size_t stat_end = ecb.stat_off + list_hdr.list_size;
    size_t pos = ecb.stat_off + sizeof(list_hdr);
    while (pos < stat_end) {
        const uint8_t cmd_type = ecb.image[pos] & 0x0Fu;
        if (cmd_type == ::ge::kEcbStaticDescV2) {
            if (pos + sizeof(::ge::EngCmdStaticDescV2) > stat_end) {
                return fail("truncated EngCmdStaticDescV2 in static ECB");
            }
            ::ge::EngCmdStaticDescV2 sd{};
            std::memcpy(&sd, ecb.image.data() + pos, sizeof(sd));
            if (sd.cpu_index >= ecb.total_engines) {
                return fail("EngCmdStaticDescV2 cpu_index out of range");
            }
            if (sd.addr_offset + sd.size > ecb.image.size()) {
                return fail("EngCmdStaticDescV2 payload exceeds ECB image bounds");
            }
            auto& dst = eng_streams[sd.cpu_index];
            dst.insert(dst.end(),
                       ecb.image.begin() + static_cast<ptrdiff_t>(sd.addr_offset),
                       ecb.image.begin() + static_cast<ptrdiff_t>(sd.addr_offset + sd.size));
            pos += sizeof(::ge::EngCmdStaticDescV2);
        } else if (cmd_type == ::ge::kEcbNop) {
            if (pos + sizeof(::ge::EngCmdNop) > stat_end) break;
            ::ge::EngCmdNop np{};
            std::memcpy(&np, ecb.image.data() + pos, sizeof(np));
            pos += sizeof(::ge::EngCmdNop) + static_cast<size_t>(np.padding) * 4u;
        } else {
            return fail("unexpected ECB command type in static EDMA list");
        }
    }

    for (uint32_t e = 0u; e < ecb.total_engines; ++e) {
        const auto& s = eng_streams[e];
        if (s.empty() || (s.size() % 8u) != 0u) {
            return fail("engine QMAN stream empty or not 8-byte aligned");
        }
        uint32_t ctrl = 1u, src_t0 = 0u, dst_t0 = 0u, wr_hi = 0u, wr_lo = 0u, wr_data = 0u;
        uint32_t src_lo = 0u, src_hi = 0u, dst_lo = 0u, dst_hi = 0u;
        uint32_t shadow_zero_mask = 0u; // bit 0: ctrl, bits 1..16: dims, bits 17..20: offsets (21 bits = 0x1FFFFF)
        bool saw_swtc = false;

        size_t p = 0u;
        while (p + 8u <= s.size()) {
            uint32_t dw0 = 0u, dw1 = 0u;
            std::memcpy(&dw0, s.data() + p, 4u);
            std::memcpy(&dw1, s.data() + p + 4u, 4u);
            const uint32_t op = (dw1 >> 24) & 0x1Fu;
            const bool swtc   = ((dw1 >> 30) & 1u) != 0u;
            if (swtc) saw_swtc = true;

            if (op == ::ge::kQmanWreg32) {
                const uint16_t reg = static_cast<uint16_t>((dw1 >> 8) & 0xFFFFu);
                if (reg == kEdmaRegCtrl) {
                    ctrl = dw0;
                    if (dw0 == 0u) shadow_zero_mask |= (1u << 0);
                } else if (reg >= kEdmaRegDimsZeroFirst && reg <= kEdmaRegDimsZeroLast && ((reg - kEdmaRegDimsZeroFirst) % 4u) == 0u) {
                    const uint32_t bi = 1u + static_cast<uint32_t>((reg - kEdmaRegDimsZeroFirst) / 4u);
                    if (dw0 == 0u) shadow_zero_mask |= (1u << bi);
                } else if (reg == kEdmaRegSrcOffsetLo) { if (dw0 == 0u) shadow_zero_mask |= (1u << 17); }
                else if (reg == kEdmaRegSrcOffsetHi)   { if (dw0 == 0u) shadow_zero_mask |= (1u << 18); }
                else if (reg == kEdmaRegDstOffsetLo)   { if (dw0 == 0u) shadow_zero_mask |= (1u << 19); }
                else if (reg == kEdmaRegDstOffsetHi)   { if (dw0 == 0u) shadow_zero_mask |= (1u << 20); }
                else if (reg == kEdmaRegSrcTsize0)     { src_t0 = dw0; }
                else if (reg == kEdmaRegDstTsize0)     { dst_t0 = dw0; }
                else if (reg == kEdmaRegWrCompHi)      { wr_hi  = dw0; }
                else if (reg == kEdmaRegWrCompLo)      { wr_lo  = dw0; }
                else if (reg == kEdmaRegWrCompWdata)   { wr_data = dw0; }
                else if (reg == kEdmaRegSrcBaseLo)     { src_lo = dw0; }
                else if (reg == kEdmaRegSrcBaseHi)     { src_hi = dw0; }
                else if (reg == kEdmaRegDstBaseLo)     { dst_lo = dw0; }
                else if (reg == kEdmaRegDstBaseHi)     { dst_hi = dw0; }
                else if (reg == kEdmaRegCommit) {
                    const uint64_t sva = (static_cast<uint64_t>(src_hi) << 32) | src_lo;
                    const uint64_t dva = (static_cast<uint64_t>(dst_hi) << 32) | dst_lo;
                    const uint64_t wca = (static_cast<uint64_t>(wr_hi)  << 32) | wr_lo;
                    const bool all_zeroed = (ctrl == 0u) && (shadow_zero_mask == 0x1FFFFFu);
                    if (!all_zeroed) {
                        return fail("EDMA COMMIT without zeroing all 21 shadow-persistent DMA_CORE_CTX regs");
                    }
                    if (dw0 != kEdmaQmanCommitLinearWrComp) {
                        return fail("EDMA COMMIT value mismatch (expected 0x80000001u)");
                    }
                    if (src_t0 == 0u || src_t0 != dst_t0) {
                        return fail("EDMA SRC_TSIZE0 != DST_TSIZE0 or zero");
                    }
                    if ((dva % kEdmaQmanAlignBytes) != 0ULL) {
                        return fail("EDMA SRAM dst_va is not 256-byte aligned");
                    }
                    if (optional_layout != nullptr &&
                        !optional_layout->contains_range(expected_bank_idx, dva, src_t0)) {
                        return fail("EDMA SRAM dst slice escapes assigned ping-pong bank");
                    }
                    rpt.transfers.push_back(VerifiedEdmaTransfer{
                        static_cast<uint8_t>(e), sva, dva, src_t0, wca, wr_data, dw0, all_zeroed
                    });
                    rpt.total_bytes += src_t0;
                    // Reset shadow mask so each subsequent COMMIT must re-zero cleanly!
                    shadow_zero_mask = 0u;
                    ctrl = 1u;
                }
                p += 8u;
            } else if (op == ::ge::kQmanMsgLong) {
                if (p + 16u > s.size()) return fail("truncated QMAN MSG_LONG");
                ++rpt.mon_arms_found;
                p += 16u;
            } else if (op == ::ge::kQmanFence) {
                ++rpt.fence_waits_found;
                p += 8u;
            } else if (op == ::ge::kQmanNop) {
                p += 8u;
            } else {
                return fail("unexpected QMAN opcode in EDMA stream");
            }
        }
        if (!saw_swtc) {
            return fail("engine QMAN stream missing SWTC=1 termination");
        }
        ++rpt.engines_with_swtc;
    }

    if (rpt.engines_with_swtc != ecb.total_engines) {
        return fail("not all EDMA engines terminated with SWTC=1");
    }
    rpt.ok = true;
    return rpt;
}

// ============================================================================
// 5b. PreparedChain SOB/Monitor Headroom & Ping-Pong Producer-Consumer DAG Audit
// ============================================================================

// [internal W16 P1-4] Disjoint sm=1 low-pool slot layout:
//   - Slots 0..3: IsolatedSecondaryComputeStream / CrossStreamSobHandle
//   - Slot  4:    Path A Wave MME Scheduler-ARC fence (`kDefaultWaveFenceSlotOffset = 4`)
//   - Slots 5..:  5-EDMA SRAM prefetch SOBs (5..8) and MONs (5..11), strictly disjoint from 0..4!
inline constexpr uint32_t kWaveFenceSlotOffsetCeiling = 4u;
inline constexpr uint32_t kEdmaLowPoolSlotOffset      = kWaveFenceSlotOffsetCeiling + 1u; // 5
static_assert(kEdmaLowPoolSlotOffset > kWaveFenceSlotOffsetCeiling,
              "EDMA low-pool SOB/MON slots must start strictly above wave fence slot offset 4");

struct EdmaSobPoolHeadroom {
    uint32_t pchain_reserved_sobs = 6u;  // 4 TPC + 2 MME SOBs at top of network_gp_sos_2
    uint32_t pchain_reserved_mons = 26u; // 24 TPC + 2 MME MONs at top of network_gp_monitors_2
    uint32_t low_reserved_slots   = kEdmaLowPoolSlotOffset; // Slots 0..4 reserved for cross-stream + wave fence
    uint32_t edma_needed_sobs     = 4u;  // 2 edma_done + 2 mme_release SOBs at base + low_reserved_slots
    uint32_t edma_needed_mons     = 7u;  // 5 EDMA + 2 MME private MONs at base + low_reserved_slots
    uint32_t pool_sobs_total      = 0u;
    uint32_t pool_mons_total      = 0u;
    uint32_t pool_sob_base        = 0u;
    uint32_t pool_mon_base        = 0u;
    uint32_t sm_index_sob         = 0u;
    uint32_t sm_index_mon         = 0u;
};

// Checks that `network_gp_sos_2` / `network_gp_monitors_2` have strictly disjoint headroom
// above low-pool reserved slots (`0..4`: cross-stream + wave fence) and below `PreparedChain`'s
// top-allocated SOBs & Monitors on the same SM.
[[nodiscard]] inline bool check_edma_sob_pool_headroom(
    const EdmaSobPoolHeadroom& h,
    SobBankPoolConfig& out_sob_cfg,
    std::array<uint16_t, kMaxEdmaEngines>& out_edma_mons,
    std::array<uint16_t, 2>& out_mme_mons,
    std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (h.sm_index_sob != h.sm_index_mon) {
        return fail("EDMA prefetch SOB and Monitor pools are not on the same Sync Manager");
    }
    if (h.edma_needed_sobs < 4u || h.edma_needed_mons < 7u) {
        return fail("invalid EDMA SOB/Monitor requirement");
    }
    if (h.low_reserved_slots < kEdmaLowPoolSlotOffset) {
        return fail("EDMA low_reserved_slots must be >= 5 (strictly above wave fence slot 4)");
    }
    if (h.pool_sobs_total < h.low_reserved_slots + h.pchain_reserved_sobs + h.edma_needed_sobs) {
        return fail("insufficient PreparedChain SOB pool headroom for 5-EDMA ping-pong SOBs");
    }
    if (h.pool_mons_total < h.low_reserved_slots + h.pchain_reserved_mons + h.edma_needed_mons) {
        return fail("insufficient PreparedChain Monitor pool headroom for 5-EDMA ping-pong MONs");
    }
    const uint32_t first_sob = h.pool_sob_base + h.low_reserved_slots;
    const uint32_t last_sob  = first_sob + h.edma_needed_sobs - 1u;
    const uint32_t pchain_sob_start = h.pool_sob_base + h.pool_sobs_total - h.pchain_reserved_sobs;
    if (last_sob >= pchain_sob_start || (h.pool_sob_base + h.pool_sobs_total) > kMaxHardwareSobId) {
        return fail("EDMA SOB allocation would alias PreparedChain SOBs or exceed 8192 limit");
    }
    if ((first_sob >> 11) != (last_sob >> 11)) {
        return fail("EDMA SOBs cross 2048-SOB msb_sid boundary");
    }
    const uint32_t first_mon = h.pool_mon_base + h.low_reserved_slots;
    const uint32_t pchain_mon_start = h.pool_mon_base + h.pool_mons_total - h.pchain_reserved_mons;
    const uint32_t last_mon = first_mon + h.edma_needed_mons - 1u;
    if (last_mon >= pchain_mon_start || (h.pool_mon_base + h.pool_mons_total) > 2048u) {
        return fail("EDMA Monitor allocation would alias PreparedChain MONs or exceed 2048 limit");
    }

    out_sob_cfg.edma_done_sob_bank_a   = static_cast<uint16_t>(first_sob + 0u);
    out_sob_cfg.edma_done_sob_bank_b   = static_cast<uint16_t>(first_sob + 1u);
    out_sob_cfg.mme_release_sob_bank_a = static_cast<uint16_t>(first_sob + 2u);
    out_sob_cfg.mme_release_sob_bank_b = static_cast<uint16_t>(first_sob + 3u);
    for (uint32_t e = 0u; e < kMaxEdmaEngines; ++e) {
        out_edma_mons[e] = static_cast<uint16_t>(first_mon + e);
    }
    out_mme_mons[0] = static_cast<uint16_t>(first_mon + kMaxEdmaEngines + 0u);
    out_mme_mons[1] = static_cast<uint16_t>(first_mon + kMaxEdmaEngines + 1u);
    return true;
}

struct PingPongDagAudit {
    bool        ok                     = false;
    uint32_t    layers_checked         = 0u;
    uint32_t    raw_hazards            = 0u;
    uint32_t    war_hazards            = 0u;
    uint32_t    monotonic_violations   = 0u;
    uint32_t    sob_ceiling_violations = 0u;
    uint32_t    slice_coverage_errors  = 0u;
    uint32_t    max_edma_sob_value     = 0u;
    uint32_t    max_mme_sob_value      = 0u;
    std::string error;
};

// Strictly verifies producer-consumer SOB/MON ordering (zero RAW, zero WAR, strict monotonic
// progression < 32767, exact 5-EDMA gap-free/overlap-free slice coverage) across all layers.
[[nodiscard]] inline PingPongDagAudit verify_ping_pong_sob_dag(const PrefetchRingSchedule& sched) {
    PingPongDagAudit audit{};
    auto fail = [&](const std::string& msg) -> PingPongDagAudit {
        audit.ok    = false;
        audit.error = msg;
        return audit;
    };
    if (!sched.valid || !sched.layout.valid || sched.steps.empty()) {
        return fail("invalid or empty PrefetchRingSchedule");
    }

    uint32_t last_edma_done[2]   = {0u, 0u};
    uint32_t last_mme_release[2] = {0u, 0u};
    uint32_t bank_uses[2]        = {0u, 0u};

    for (size_t idx = 0u; idx < sched.steps.size(); ++idx) {
        const auto& st = sched.steps[idx];
        const uint8_t bank = static_cast<uint8_t>(idx & 1u);
        const uint16_t exp_done_sob = (bank == 0u) ? sched.sob_cfg.edma_done_sob_bank_a
                                                   : sched.sob_cfg.edma_done_sob_bank_b;
        const uint16_t exp_rel_sob  = (bank == 0u) ? sched.sob_cfg.mme_release_sob_bank_a
                                                   : sched.sob_cfg.mme_release_sob_bank_b;
        if (st.bank_idx != bank || st.bank_base_addr != sched.layout.bank_addr(bank)) {
            return fail("bank alternation mismatch at layer " + std::to_string(idx));
        }

        // 1. WAR check: for bank reuse (idx >= 2), EDMA_idx MUST wait for MME_{idx-2} release!
        if (bank_uses[bank] > 0u) {
            if (!st.edma_wait_mme_release.enabled ||
                st.edma_wait_mme_release.sob_id != exp_rel_sob ||
                st.edma_wait_mme_release.target != last_mme_release[bank]) {
                ++audit.war_hazards;
            }
        } else if (st.edma_wait_mme_release.enabled) {
            ++audit.war_hazards; // Initial bank use waiting on unreleased SOB would deadlock!
        }

        // 2. Monotonic EDMA done progression & 15-bit ceiling.
        if (st.edma_signal_done.sob_id != exp_done_sob ||
            st.edma_signal_done.increment == 0u ||
            st.edma_signal_done.new_value != last_edma_done[bank] + st.edma_signal_done.increment) {
            ++audit.monotonic_violations;
        }
        if (st.edma_signal_done.new_value > kMaxHardwareSobValue) {
            ++audit.sob_ceiling_violations;
        }
        last_edma_done[bank] = st.edma_signal_done.new_value;
        audit.max_edma_sob_value = std::max(audit.max_edma_sob_value, last_edma_done[bank]);

        // 3. RAW check: MME_idx MUST wait for EDMA_idx done SOB before reading bank!
        if (!st.mme_wait_edma_done.enabled ||
            st.mme_wait_edma_done.sob_id != exp_done_sob ||
            st.mme_wait_edma_done.target != last_edma_done[bank]) {
            ++audit.raw_hazards;
        }

        // 4. Monotonic MME release progression & 15-bit ceiling.
        if (st.mme_signal_release.sob_id != exp_rel_sob ||
            st.mme_signal_release.increment == 0u ||
            st.mme_signal_release.new_value != last_mme_release[bank] + st.mme_signal_release.increment) {
            ++audit.monotonic_violations;
        }
        if (st.mme_signal_release.new_value > kMaxHardwareSobValue) {
            ++audit.sob_ceiling_violations;
        }
        last_mme_release[bank] = st.mme_signal_release.new_value;
        audit.max_mme_sob_value = std::max(audit.max_mme_sob_value, last_mme_release[bank]);

        // 5. Verify exact gap-free, overlap-free striped slice coverage inside bank!
        uint64_t prev_item_end = sched.layout.bank_addr(bank);
        for (const auto& it : st.resolved_items) {
            if (it.sram_va < prev_item_end ||
                !sched.layout.contains_range(bank, it.sram_va, it.bytes)) {
                ++audit.slice_coverage_errors;
            }
            uint64_t cursor = 0ULL;
            for (uint32_t e = 0u; e < it.edma_plan.active_engines; ++e) {
                const auto& sl = it.edma_plan.slices[e];
                if (sl.byte_offset != cursor ||
                    sl.hbm_src_va != it.hbm_src_va + cursor ||
                    sl.sram_dst_va != it.sram_va + cursor ||
                    sl.bytes == 0ULL) {
                    ++audit.slice_coverage_errors;
                }
                cursor += sl.bytes;
            }
            if (cursor != it.bytes) {
                ++audit.slice_coverage_errors;
            }
            prev_item_end = it.sram_va + it.bytes;
        }
        ++bank_uses[bank];
        ++audit.layers_checked;
    }

    audit.ok = (audit.raw_hazards == 0u &&
                audit.war_hazards == 0u &&
                audit.monotonic_violations == 0u &&
                audit.sob_ceiling_violations == 0u &&
                audit.slice_coverage_errors == 0u);
    if (!audit.ok) {
        audit.error = "ping-pong SOB DAG verification failed (raw=" + std::to_string(audit.raw_hazards) +
                      " war=" + std::to_string(audit.war_hazards) +
                      " mono=" + std::to_string(audit.monotonic_violations) +
                      " ceil=" + std::to_string(audit.sob_ceiling_violations) +
                      " slice=" + std::to_string(audit.slice_coverage_errors) + ")";
    }
    return audit;
}

// ============================================================================
// 5c. Qwen4-35B-A3B 40-Layer Non-Aliasing Decode Prefetch Plan Builder
// ============================================================================

struct Qwen4LayerDenseWeights {
    uint64_t sh_gate_up_hbm        = 0ULL; // BF16 [1024, 2048] = 4 MiB
    uint64_t sh_down_hbm           = 0ULL; // BF16 [2048, 512]  = 2 MiB
    uint64_t router_w_hbm          = 0ULL; // BF16 [256, 2048]  = 1 MiB
    bool     router_w_already_pinned = false;
};

struct Qwen4LayerSramMap {
    uint8_t  bank_idx        = 0u;
    uint64_t sh_gate_up_sram = 0ULL; // 0 if kept in HBM
    uint64_t sh_down_sram    = 0ULL; // 0 if kept in HBM
    uint64_t router_w_sram   = 0ULL; // 0 if already pinned or kept in HBM
    uint64_t total_bytes     = 0ULL;
};

struct Qwen4DecodePrefetchPlan {
    bool                          valid                  = false;
    SramRingLayout                layout{};
    PrefetchRingSchedule          schedule{};
    OverlapSimulationResult       sim{};
    PingPongDagAudit              dag_audit{};
    std::vector<Qwen4LayerSramMap> layer_maps;
    uint64_t                      bytes_per_layer        = 0ULL;
    uint64_t                      total_prefetched_bytes = 0ULL;
    uint32_t                      active_edma_engines    = 0u;
};

// Plans a strictly non-aliasing 40-layer Qwen4 decode 5-EDMA HBM->SRAM prefetch schedule
// inside `[free_tail_va, free_tail_va + free_tail_bytes)` without touching `guard`, `hot_pin`,
// or `decode_ovl`. Greedily packs per-layer hot dense BF16 MME weights:
//   - sh_gate_up (4 MiB) + sh_down (2 MiB) + unpinned router_w (1 MiB) when bank >= 7 MiB,
//   - sh_gate_up (4 MiB) + sh_down (2 MiB)                             when bank >= 6 MiB,
//   - sh_gate_up (4 MiB)                                               when bank >= 4 MiB,
//   - sh_down    (2 MiB)                                               when bank >= 2 MiB,
// and fails closed cleanly if bank < 2 MiB or any zero-aliasing / SOB DAG invariant fails.
[[nodiscard]] inline bool build_qwen4_decode_prefetch_plan(
    uint64_t sram_base_addr,
    uint64_t sram_usable_bytes,
    uint64_t free_tail_va,
    uint64_t free_tail_bytes,
    const std::vector<SramReservedRegion>& reserved,
    const std::vector<Qwen4LayerDenseWeights>& layer_weights,
    uint32_t active_edma_engines,
    const SobBankPoolConfig& sob_cfg_in,
    Qwen4DecodePrefetchPlan& out,
    std::string* err = nullptr) {
    out = Qwen4DecodePrefetchPlan{};
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (layer_weights.empty()) {
        return fail("empty Qwen4 layer weight table");
    }
    if (active_edma_engines == 0u || active_edma_engines > kMaxEdmaEngines) {
        return fail("active_edma_engines must be in 1..5");
    }

    SramRingLayout layout{};
    if (!build_non_aliasing_sram_ring_layout(
            layout, sram_base_addr, sram_usable_bytes,
            free_tail_va, free_tail_bytes, reserved,
            kDefaultMinPingPongBankBytes, kSramGuardBottomBytes, err)) {
        return false;
    }

    std::vector<LayerPrefetchSpec> specs;
    specs.reserve(layer_weights.size());
    std::vector<Qwen4LayerSramMap> maps(layer_weights.size());

    for (size_t l = 0u; l < layer_weights.size(); ++l) {
        const auto& lw = layer_weights[l];
        const uint8_t bank = static_cast<uint8_t>(l & 1u);
        const uint64_t bank_base = layout.bank_addr(bank);
        uint64_t cursor = bank_base;

        LayerPrefetchSpec s{};
        s.layer_id       = static_cast<uint32_t>(l);
        s.mme_compute_us = 18.0;
        maps[l].bank_idx = bank;

        auto try_add = [&](PrefetchPayloadKind kind, uint64_t hbm_va, uint64_t nbytes, uint64_t& out_sram_va) {
            if (hbm_va == 0ULL || nbytes == 0ULL) return;
            const uint64_t aligned = align_up_u64(cursor, kEdmaQmanAlignBytes);
            if (aligned == 0ULL || aligned + nbytes > bank_base + layout.bank_bytes) return;
            s.items.push_back(PrefetchPayloadItem{kind, hbm_va, nbytes, aligned, {}});
            out_sram_va = aligned;
            cursor = align_up_u64(aligned + nbytes, kEdmaQmanAlignBytes);
            maps[l].total_bytes += nbytes;
        };

        try_add(PrefetchPayloadKind::SharedExpert, lw.sh_gate_up_hbm, kQwen4ShGateUpBytes, maps[l].sh_gate_up_sram);
        try_add(PrefetchPayloadKind::DenseMlp,     lw.sh_down_hbm,    kQwen4ShDownBytes,   maps[l].sh_down_sram);
        if (!lw.router_w_already_pinned) {
            try_add(PrefetchPayloadKind::HotExpert, lw.router_w_hbm,  kQwen4RouterWBytes,  maps[l].router_w_sram);
        }
        if (s.items.empty()) {
            return fail("no Qwen4 dense weights fit inside non-aliasing ping-pong bank at layer " + std::to_string(l));
        }
        specs.push_back(std::move(s));
    }

    SobBankPoolConfig sob_cfg = sob_cfg_in;
    sob_cfg.active_edma_engines = active_edma_engines;

    PrefetchRingSchedule sched{};
    if (!build_prefetch_ring_schedule(layout, specs, sob_cfg, sched, err)) {
        return false;
    }

    // Re-partition every resolved item with strict 256B alignment so SRAM VAs and EDMA slices
    // match `build_static_qman_5edma_ecb_image` byte-for-byte.
    for (size_t l = 0u; l < sched.steps.size(); ++l) {
        auto& st = sched.steps[l];
        const uint8_t bank = st.bank_idx;
        for (size_t ii = 0u; ii < st.resolved_items.size(); ++ii) {
            auto& it = st.resolved_items[ii];
            if ((it.sram_va % kEdmaQmanAlignBytes) != 0ULL ||
                !layout.contains_range(bank, it.sram_va, it.bytes)) {
                return fail("resolved Qwen4 item failed 256B alignment or bank containment check");
            }
            if (!partition_5edma_linear_transfer_256(
                    it.hbm_src_va, it.sram_va, it.bytes, active_edma_engines, it.edma_plan, err)) {
                return false;
            }
            // Cross-check assigned SRAM VA against layer_maps.
            if (it.kind == PrefetchPayloadKind::SharedExpert) maps[l].sh_gate_up_sram = it.sram_va;
            else if (it.kind == PrefetchPayloadKind::DenseMlp) maps[l].sh_down_sram = it.sram_va;
            else if (it.kind == PrefetchPayloadKind::HotExpert) maps[l].router_w_sram = it.sram_va;
        }
    }

    const OverlapSimulationResult sim = simulate_overlap_schedule(sched);
    if (!sim.ok || !sim.zero_bank_aliasing || sim.sob_ordering_errors != 0u) {
        return fail("Qwen4 decode prefetch overlap simulation failed zero-aliasing/SOB checks");
    }
    const PingPongDagAudit dag = verify_ping_pong_sob_dag(sched);
    if (!dag.ok) {
        return fail(dag.error);
    }

    uint64_t total_pf = 0ULL;
    for (const auto& m : maps) total_pf += m.total_bytes;

    out.valid                  = true;
    out.layout                 = layout;
    out.schedule               = std::move(sched);
    out.sim                    = sim;
    out.dag_audit              = dag;
    out.layer_maps             = std::move(maps);
    out.bytes_per_layer        = out.layer_maps.empty() ? 0ULL : out.layer_maps[0].total_bytes;
    out.total_prefetched_bytes = total_pf;
    out.active_edma_engines    = active_edma_engines;
    return true;
}

} // namespace banz::sram_prefetch
