#pragma once

#include <cstdint>
#include <algorithm>

namespace ge {

// Hardware & measured Gaudi 2 invariants locked from Day 1.
// Ground truth: Intel habanalabs-dkms `gaudi2.h:40-41` (`SRAM_BASE_ADDR`, `SRAM_SIZE`).
inline constexpr uint64_t kGaudi2SramBaseAddr     = 0x1000FFFFFD000000ULL; // Physical/device SRAM base (gaudi2.h:40)
inline constexpr uint64_t kGaudi2SramRawBytes     = 48ULL * 1024 * 1024;   // 48 MiB raw hardware SRAM (0x3000000)
// Default SCAL-usable SRAM size on Gaudi 2: 48 MiB - 2 KiB = 50,329,600 B (47.998 MiB).
// Live device callers MUST query `scal_get_sram_size` / `DirectScalCard::query_sram_window()`
// rather than assuming raw 48 MiB.
inline constexpr uint64_t kSramTotalBytes         = 50329600ULL;           // 48 MiB - 2 KiB SCAL usable default
inline constexpr uint64_t kSramReservedBottom     = 64ULL * 1024;          // Reserve bottom 64 KiB for SCAL/ARC
inline constexpr uint64_t kSramAlignBytes         = 128ULL;                // Gaudi2 MME/TPC 128-byte alignment
// Gaudi 2 TPC Vector Local Memory (VLM) sizes (selected by KERNEL_CONFIG bit 0 `small_vlm`):
//   small_vlm == 0 (no SFU/LUT) -> 80 KiB Big VLM
//   small_vlm == 1 (SFU/LUT)    -> 16 KiB Small VLM
inline constexpr uint64_t kTpcBigVlmBytes         = 80ULL * 1024ULL;       // 80 KiB when small_vlm=0
inline constexpr uint64_t kTpcSmallVlmBytes       = 16ULL * 1024ULL;       // 16 KiB when small_vlm=1
inline constexpr uint32_t kMaxWorldSize           = 8u;                    // TP1..TP8
inline constexpr uint32_t kFastArMaxRows          = 128u;                  // Covers C8x16(TP4) and C16x8(TP8)
inline constexpr uint64_t kFastArMaxBytesPerRank  = 512ULL * 1024;         // >512 KiB/rank falls back to HCCL
// Split-Half MME + FastArShm layout contract (internal A P1-7):
//   `SplitHalfAllReducePlan` requires MME to emit TWO SEPARATE contiguous [R, H/2] output
//   tensors placed sequentially in memory: half 0 at `dev_base` (`half0_bytes`) and half 1
//   at `dev_base + half0_bytes` (`half1_bytes`). Splitting a single strided row-major [R, H]
//   tensor by columns without separate contiguous buffers is INVALID.
inline constexpr uint32_t kCanonicalKvBlockTokens = 128u;                  // 128-token prefix cache alignment
inline constexpr uint32_t kRecipeBaseIndex0       = 0u;                  // dsv41 HW fix: never 6 (avoids clean-device PMMU fault)
inline constexpr uint32_t kAsyncFlightDepth       = 2u;                  // Depth-2 double-buffered Host-ECB pipeline
inline constexpr uint32_t kMoeSramMmeRowThreshold = 12u;                 // 1..8 TPC streaming GEMV, >=12 Rolling/RMW-SRAM MME

// Spec-safe Copy-on-Write recurrent/conv slot count per sequence: ALWAYS (1 + K), never hardcoded 2.
constexpr uint32_t cow_slots_per_seq(uint32_t max_draft_k) noexcept {
    return 1u + max_draft_k;
}

// Valid tensor-parallel topologies: strictly TP1, TP2, TP4, or TP8.
constexpr bool is_valid_world_size(uint32_t world_size) noexcept {
    return world_size == 1u || world_size == 2u || world_size == 4u || world_size == 8u;
}

// Adaptive draft width K(B) ladder for fine-grained MoE / dense models across TP1, TP2, TP4, TP8:
// Keeps total verify rows B*(1+K) inside Gaudi 2's Rolling/RMW-SRAM MME sweet spot.
constexpr uint32_t adaptive_draft_k(uint32_t world_size, uint32_t active_seqs, uint32_t max_draft_k, bool is_dspine) noexcept {
    if (max_draft_k == 0u || active_seqs == 0u || !is_valid_world_size(world_size)) return 0u;
    const uint32_t cap_rows = (world_size == 8u) ? 128u :
                              (world_size == 4u) ? 64u  :
                              (world_size == 2u) ? 48u  : 32u;
    const uint32_t high_b_cutoff = (world_size == 8u) ? 32u :
                                   (world_size == 4u) ? 16u :
                                   (world_size == 2u) ? 12u : 8u;
    if (active_seqs > high_b_cutoff) return 0u;

    const uint32_t sweet_b = (world_size == 8u) ? 16u :
                             (world_size == 4u) ? 8u  :
                             (world_size == 2u) ? 6u  : 4u;

    uint32_t target_k = 0u;
    if (active_seqs <= 2u) {
        target_k = is_dspine ? 15u : 3u;
    } else if (active_seqs <= sweet_b) {
        target_k = is_dspine ? 7u : 3u;
    } else {
        target_k = (world_size <= 2u && is_dspine) ? 3u : 1u;
    }

    // Clamp so verify rows B*(1+K) <= cap_rows
    const uint32_t max_k_by_rows = (cap_rows / active_seqs > 0u) ? (cap_rows / active_seqs - 1u) : 0u;
    return std::min({target_k, max_draft_k, max_k_by_rows});
}

// Width-gated MoE selector: TPC streaming GEMV for tiny batches, Rolling/RMW-SRAM MME for medium/large.
constexpr bool use_sram_mme_moe(uint32_t total_rows) noexcept {
    return total_rows >= kMoeSramMmeRowThreshold;
}

} // namespace ge
