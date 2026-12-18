// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Whole-Step Single-Doorbell Chained ARC ECB, 2-Stream Dual-Step A/B,
// 8-EDMA Reclaim Planner, Extended Streaming Prefill Chunker, and MME Dual-Output /
// TPC Hardware Descriptor Helpers.
//
// Strictly clean-room Apache-2.0 C++20 module (`namespace banz`).
// Hardware bitfields and register offsets verified against:
//   - Intel MIT `gaudi2_arc_sched_packets.h` (DISPATCH_COMPUTE_ECB_LIST_V3, ALLOC_BARRIER_V2)
//   - Intel MIT `gaudi2_arc_eng_packets.h`   (tpc/mme/edma virt SOBs, STATIC_DESC_V2,
//                                             tpc_wd_ctxt_t::enable_two_boxes,
//                                             arc_cmd_nic_edma_lin_ops_v3_t)
//   - Intel MIT `gaudi2_packets.h`           (QMAN packet opcodes and exact byte sizes)
//   - Intel MIT `TPC_IO_REG_SPACE_GEN6.h`    (KERNEL_TENSOR_0_TENSOR_CONFIG bits 19, 21..26)
//   - Intel Apache-2.0 w/ LLVM-exc `tpc-defs.h` (ST_TNSR RMW_SEL: RMW_OP_MAX_0_ADD, RMW_SET)
//   - `banz/scal_packets.hpp`, `banz/silicon_turbo.hpp`, `banz/mme_cache.hpp`
//
// Note (MinGW ABI): Our own packed structs use strictly uniform `uint32_t` bitfield base types.
// Included `scal_packets.hpp` mixes `uint32_t`/`uint16_t` bitfields; compile with Linux GCC
// or `-mno-ms-bitfields` on Windows MinGW.

#pragma once

#include "banz/contracts.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/silicon_turbo.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz {

// ============================================================================
// Hardware Constants & Feature Gates (Gaudi 2)
// ============================================================================

inline constexpr uint32_t kEcbAlignBytes                  = ::ge::kEcbChunkBytes; // 256 B
inline constexpr uint32_t kCcbAlignBytes                  = ::ge::kCcbAlignBytes; // 256 B
inline constexpr uint32_t kMaxStaticDescBytes             = 8191u;                // EngCmdStaticDescV2::size (13-bit, gaudi2_arc_eng_packets.h:1091)
inline constexpr uint32_t kMaxSchedDmaBytes               = 1023u;                // EngCmdSchedDma::size (10-bit, gaudi2_arc_eng_packets.h:1197)
inline constexpr uint32_t kMaxEcbListBytes                = 0x00FFFF00u;          // 24-bit list_size aligned down to 256B
inline constexpr uint32_t kMaxStaticEcbOffsetChunks       = 0xFFFFu;              // 16-bit static_ecb_list_offset (256B chunks)
inline constexpr uint8_t  kAutoWdCtxtId                   = 0xFFu;                // Auto-cycle DCCM WD context slot 0..7
inline constexpr uint32_t kPatchSlotAlignBytes            = 8u;                   // Single aligned 64-bit PCIe/WC write

// FNV-1a-64 constants (matches hw_direct_scal.cpp kernel `.text` hashing)
inline constexpr uint64_t kFnv1a64OffsetBasis             = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1a64Prime                   = 1099511628211ULL;

// Wildcard selectors for `StepPatchUpdate`
inline constexpr int32_t  kPatchAnyLayer                  = -99;
inline constexpr uint32_t kPatchAnyTag                    = 0xFFFFFFFFu;

// Default SCAL compute cluster completion counts (Gaudi 2 single card)
inline constexpr uint16_t kDefaultTpcCompletions          = 24u;
inline constexpr uint16_t kDefaultMmeCompletions          = 2u;
inline constexpr uint16_t kDefaultEdmaCompletions         = 5u;

// ============================================================================
// 1. Unified Extended Dynamic Prefill Chunk Buckets (64 .. 16,384 tokens)
//    Aligned identically with T3 `concurrency_turbo.rs` tier table & pad-up policy.
// ============================================================================

inline constexpr std::array<uint32_t, 10> kExtendedPrefillRidgeBuckets = {{
    64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 4096u, 8192u, 16384u
}};

inline constexpr uint32_t kMinExtendedPrefillBucket  = kExtendedPrefillRidgeBuckets.front(); // 64
inline constexpr uint32_t kMaxExtendedPrefillBucket  = kExtendedPrefillRidgeBuckets.back();  // 16384
inline constexpr uint32_t kPracticalMaxContextTokens = 524288u;                              // 512K locked user cap
inline constexpr uint32_t kDefaultMaxChunkIdle       = 16384u;

// Shared concurrency tier cap (identical to T3 `AdaptiveChunkerConfig::default()`):
//   active_decode_rows == 0    -> max_chunk_idle (default 16384)
//   active_decode_rows in 1..4 -> 2048
//   active_decode_rows in 5..8 -> 1024
//   active_decode_rows in 9..16-> 512
//   active_decode_rows > 16    -> 256
[[nodiscard]] constexpr uint32_t prefill_decode_tier_cap(
    uint32_t active_decode_rows,
    uint32_t max_chunk_idle = kDefaultMaxChunkIdle) noexcept {
    if (active_decode_rows == 0u) return max_chunk_idle;
    if (active_decode_rows <= 4u) return 2048u;
    if (active_decode_rows <= 8u) return 1024u;
    if (active_decode_rows <= 16u) return 512u;
    return 256u;
}

struct AdaptivePrefillChunk {
    uint32_t actual_tokens = 0u;    // Real unpadded tokens consumed this step (0 if empty or deferred)
    uint32_t bucket_tokens = 0u;    // Exact pre-baked bucket in kExtendedPrefillRidgeBuckets (0 if empty/deferred)
    uint32_t pad_tokens    = 0u;    // bucket_tokens - actual_tokens (zero unbucketed 1..63 shapes!)
    uint32_t effective_cap = 0u;    // Effective cap after tier, max_chunk_with_decode, and mixed-step clamps
    bool     deferred      = false; // True when remaining > 0 but effective_cap < 64 (decode reserved first)
};

// Unified T1/T3 adaptive prefill chunk selector:
//   1. `effective_cap` starts at `prefill_decode_tier_cap(active_decode_rows, max_chunk_idle)`.
//   2. If `active_decode_rows > 0 && max_chunk_with_decode > 0`, clamp to `max_chunk_with_decode`.
//   3. If `max_mixed_step_tokens > 0`, clamp to `max(0, max_mixed_step_tokens - active_decode_rows)`.
//   4. Clamp to `kMaxExtendedPrefillBucket` (16,384).
//   5. `cap_bucket` = largest bucket <= `effective_cap`. If `< 64`, defer (`actual=0, bucket=0, deferred=true`).
//   6. If `remaining_tokens >= cap_bucket`, emit `{actual=cap_bucket, bucket=cap_bucket, pad=0}`.
//   7. Else emit `{actual=remaining_tokens, bucket=smallest bucket >= remaining_tokens, pad=bucket-actual}`
//      (strictly guarantees `bucket <= cap_bucket` and `active_decode_rows + bucket <= max_mixed_step_tokens`,
//       with ZERO unbucketed 1..63 graph shapes!).
[[nodiscard]] AdaptivePrefillChunk select_adaptive_chunk(
    uint32_t remaining_tokens,
    uint32_t active_decode_rows,
    uint32_t max_chunk_with_decode = 0u,
    uint32_t max_chunk_idle = kDefaultMaxChunkIdle,
    uint32_t max_mixed_step_tokens = 0u) noexcept;

// Convenience wrapper returning `actual_tokens` (0 if empty or deferred).
[[nodiscard]] uint32_t select_adaptive_chunk_size(
    uint32_t remaining_tokens,
    uint32_t active_decode_rows,
    uint32_t max_chunk_with_decode = 0u,
    uint32_t max_chunk_idle = kDefaultMaxChunkIdle,
    uint32_t max_mixed_step_tokens = 0u) noexcept;

// Snaps `tokens` UP to the smallest bucket in `kExtendedPrefillRidgeBuckets` >= `tokens`.
// Returns 0 for `tokens == 0` OR `tokens > 16384` (never clamps down and never under-allocates!).
[[nodiscard]] uint32_t snap_extended_prefill_bucket(uint32_t tokens) noexcept;

// Drains `total_tokens` across repeated `select_adaptive_chunk` calls (arbitrary prompt sizes).
// Returns empty vector if `total_tokens == 0` or prefill is deferred (`effective_cap < 64`).
[[nodiscard]] std::vector<AdaptivePrefillChunk> plan_streaming_prefill_chunks(
    uint32_t total_tokens,
    uint32_t active_decode_rows,
    uint32_t max_chunk_with_decode = 0u,
    uint32_t max_chunk_idle = kDefaultMaxChunkIdle,
    uint32_t max_mixed_step_tokens = 0u);

// ============================================================================
// 2. Anti-Stale FNV-1a-64 Kernel Hash Helpers
// ============================================================================

[[nodiscard]] uint64_t fnv1a_64(const uint8_t* data,
                                size_t len,
                                uint64_t seed = kFnv1a64OffsetBasis) noexcept;

// Deterministically combines an ordered sequence of per-kernel `.text` FNV-1a-64 hashes
// into a single chain stamp (returns 0 for empty input).
[[nodiscard]] uint64_t combine_kernel_code_hashes(const uint64_t* hashes,
                                                  size_t count) noexcept;

// ============================================================================
// 3. Gaudi 2 QMAN Packet-Aware Static Payload Walker (P0-2)
//    Citation: Intel MIT `hl-thunk-open/include/specs/gaudi2/gaudi2_packets.h:16-423`
// ============================================================================

struct QmanStaticChunk {
    uint32_t offset       = 0u; // Byte offset inside the op's static QMAN payload (8B aligned)
    uint32_t size         = 0u; // Whole-packet byte length strictly in [8, 8191]
    uint32_t packet_count = 0u; // Number of complete QMAN packets in this chunk
};

// Decodes the byte length of the single Gaudi 2 QMAN packet starting at `data` (with `remaining`
// bytes available). Returns std::nullopt on truncated header/body or unknown opcode.
[[nodiscard]] std::optional<uint32_t> decode_qman_packet_bytes(const uint8_t* data,
                                                               size_t remaining) noexcept;

// Walks a Gaudi 2 QMAN command buffer packet-by-packet and partitions it into contiguous
// whole-packet chunks of size <= `max_chunk_bytes` (default `kMaxStaticDescBytes = 8191`).
// Never splits inside a packet. Fails closed on empty buffer, non-8B alignment, unknown opcode,
// truncated header/body, or any single packet > `max_chunk_bytes`.
[[nodiscard]] bool split_qman_static_payload(const uint8_t* data,
                                             size_t len,
                                             std::vector<QmanStaticChunk>& out_chunks,
                                             std::string* out_error = nullptr,
                                             uint32_t max_chunk_bytes = kMaxStaticDescBytes);

// ============================================================================
// 4. MME Dual-Output (`Cout0 + Cout1`) & TPC Hardware Descriptor Helpers
// ============================================================================

// Verified Gaudi 2 MME descriptor dword indices relative to reg 0xB008 (dwords[0]):
//   dw[0..1]  (0xB008/0xB00C): baseAddrCOut1 (secondary dual-output base, e.g. HBM)
//   dw[2..3]  (0xB010/0xB014): baseAddrCOut0 (primary output base, e.g. 48 MiB SRAM)
//   dw[4..5]  (0xB018/0xB01C): baseAddrA
//   dw[6..7]  (0xB020/0xB024): baseAddrB
//   dw[10]    (0xB030):        _MmeHeader low word (storeEn0=bit 22, storeEn1=bit 23)
//   dw[80]    (0xB148):        ARCH_SYNC_OBJ_DW0 (signalEn0=bit 6, signalEn1=bit 14)
inline constexpr uint32_t kMmeDescCout1AddrLoIdx        = 0u;
inline constexpr uint32_t kMmeDescCout0AddrLoIdx        = 2u;
inline constexpr uint32_t kMmeDescAAddrLoIdx            = 4u;
inline constexpr uint32_t kMmeDescBAddrLoIdx            = 6u;
inline constexpr uint32_t kMmeDescHeaderLowIdx          = ::ge::kGaudi2MmeHeaderLowDwordIdx; // 10
inline constexpr uint32_t kMmeDescSyncObjDw0Idx         = (0x148u - 0x08u) / 4u;             // 80
inline constexpr uint32_t kMmeHeaderStoreEn0Bit         = ::ge::kGaudi2MmeHeaderStoreEn0Mask; // 0x00400000u (bit 22)
inline constexpr uint32_t kMmeHeaderStoreEn1Bit         = ::ge::kGaudi2MmeHeaderStoreEn1Mask; // 0x00800000u (bit 23)
inline constexpr uint32_t kMmeSyncObjSignalEn0Bit       = 1u << 6;                            // 0x00000040u
inline constexpr uint32_t kMmeSyncObjSignalEn1Bit       = 1u << 14;                           // 0x00004000u
inline constexpr uint32_t kMmeSyncObjSlaveSignalEnBit   = 1u << 17;                           // 0x00020000u

// MME_CTRL_LO_CMD (reg 0xB004) AGU aliasing bits (Gate D2 LIVE SILICON WARNING):
//   bit 13 (0x2000): AGU_OUT1_FROM_AGU0_DW0   (alias aguOut1 dim0 stride/size from aguOut0)
//   bit 14 (0x4000): AGU_OUT1_FROM_AGU0_DW1_4 (alias aguOut1 dims 1..4 from aguOut0)
// On Gaudi 2 MME, `aguOut0` and `aguOut1` are the TWO 128-wide writeback (WBC) tile ports
// (columns 0..127 and columns 128..255), NOT `Cout0` vs `Cout1`! Setting bits 13..14 (0x63FF)
// clobbers `aguOut1` col offset `128 -> 0` and leaves columns 128..255 untouched poison.
// Verified on live Node A Module 5 (`SILICON_GATES_PASS3_RECEIPT.md` Gate D2):
//   - 0x63FF (alias=true):  FAIL (16,384/32,768 poison left!)
//   - 0x03FF (alias=false): PASS 4/4 (32,768/32,768 bit-exact: HBM+HBM, HBM+SRAM, SRAM+HBM, HBM+SRAM+RMW)
inline constexpr uint32_t kMmeCmdAguOut1FromAgu0Dw0     = 1u << 13; // 0x00002000u (DO NOT set for dual-port 256-wide MME!)
inline constexpr uint32_t kMmeCmdAguOut1FromAgu0Dw1_4   = 1u << 14; // 0x00004000u (DO NOT set for dual-port 256-wide MME!)
inline constexpr uint32_t kMmeCmdDualOutAliasMask       = kMmeCmdAguOut1FromAgu0Dw0 |
                                                          kMmeCmdAguOut1FromAgu0Dw1_4; // 0x00006000u
inline constexpr uint32_t kMmeCmdDualOutCommit          = ::ge::kMmeCommitAllMask;      // 0x000003FFu (Gate D2 verified!)

// Configures ONE Gaudi 2 MME GEMM to write BOTH `Cout0` (e.g. SRAM) AND `Cout1` (e.g. HBM).
// Default `alias_agu_out1_from_agu0 = false` emits `0x03FF` (Gate D2 verified; clears any stale
// 0x6000 alias bits so WBC port 1 preserves its column offset 128).
// Fails closed (returns false without mutating inputs) if `addr_cout0 == 0 || addr_cout1 == 0`.
[[nodiscard]] bool enable_mme_dual_output(
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& desc_dwords,
    uint32_t& cmd_reg_io,
    uint64_t addr_cout0,
    uint64_t addr_cout1,
    bool alias_agu_out1_from_agu0 = false,
    bool patch_cout0_base = true) noexcept;

// Rejects `0x6000` AGU alias bits by default (`allow_agu_alias = false`) per Gate D2 silicon proof.
[[nodiscard]] bool is_mme_dual_output_valid(
    const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& desc_dwords,
    uint32_t cmd_reg,
    bool allow_agu_alias = false) noexcept;

// Gaudi 2 TPC Tensor Descriptor `KERNEL_TENSOR_x_TENSOR_CONFIG` bitfields
// Citation: Intel MIT `SynapseAI_Core/external_includes/gaudi2/TPC_IO_REG_SPACE_GEN6.h:98-115`
inline constexpr uint32_t kTpcTensorCfgRmwSetShift   = 19u;
inline constexpr uint32_t kTpcTensorCfgRmwSetMask    = 1u << 19;   // 0x00080000u (descriptor RMW_SET)
inline constexpr uint32_t kTpcTensorCfgRmwOpShift    = 21u;
inline constexpr uint32_t kTpcTensorCfgRmwOpMask     = 0x7u << 21; // 0x00E00000u (3-bit RMW_OP)
inline constexpr uint32_t kTpcTensorCfgDupOobBit     = 1u << 24;   // 0x01000000u (DUP_OOB)
inline constexpr uint32_t kTpcTensorCfgL0cdBit       = 1u << 25;   // 0x02000000u (L0CD bypass)
inline constexpr uint32_t kTpcTensorCfgTPrefDisBit   = 1u << 26;   // 0x04000000u (T_PREF_DIS for random gathers)

// Gaudi 2 TPC `ST_TNSR` `RMW_SEL` instruction switch word bitfields (`__gaudi2__`)
// Citation: Intel Apache-2.0 w/ LLVM-exc `tpc_llvm/clang/lib/Headers/tpc-defs.h:615-636`
enum class TpcRmwOp : uint8_t {
    Add     = 0u, // RMW_OP_ADD       (0x0 << 4)
    Sub     = 1u, // RMW_OP_SUB       (0x1 << 4)
    Min     = 2u, // RMW_OP_MIN       (0x2 << 4)
    Max     = 3u, // RMW_OP_MAX       (0x3 << 4)
    Max0Add = 4u, // RMW_OP_MAX_0_ADD (0x4 << 4) - fused atomic ReLU + ADD
};

inline constexpr uint32_t kTpcRmwOpMax0Add           = 4u;      // tpc-defs.h:630
inline constexpr uint32_t kTpcStTnsrRmwOpShift       = 4u;      // bits [6:4] in ST_TNSR RMW_SEL
inline constexpr uint32_t kTpcStTnsrRmwTnsrDtBit     = 1u << 7; // 0x080u RMW_TNSR_DT (tpc-defs.h:631)
inline constexpr uint32_t kTpcStTnsrRmwSetBit        = 1u << 8; // 0x100u RMW_SET on __gaudi2__ (tpc-defs.h:633; NOT bit 6!)

[[nodiscard]] constexpr uint32_t make_tpc_st_tnsr_rmw_sel(
    TpcRmwOp op,
    uint8_t rmw_dt = 0u,
    bool use_tensor_dt = true,
    bool rmw_set = true) noexcept {
    return (static_cast<uint32_t>(rmw_dt) & 0x0Fu)
         | ((static_cast<uint32_t>(op) & 0x07u) << kTpcStTnsrRmwOpShift)
         | (use_tensor_dt ? kTpcStTnsrRmwTnsrDtBit : 0u)
         | (rmw_set ? kTpcStTnsrRmwSetBit : 0u);
}

// Descriptor-level `BlockTpcTensor::tensor_config` helpers (`TPC_IO_REG_SPACE_GEN6.h:106-115`).
// Note (P2-8): bit positions `RMW_SET` (19) and `RMW_OP` ([23:21]) are verified from
// `TPC_IO_REG_SPACE_GEN6.h`; numeric `TpcRmwOp` enum values (0..4) are verified for `ST_TNSR`
// `RMW_SEL` in `tpc-defs.h:626-630` and assumed identical on the descriptor register.
void set_tpc_tensor_dup_oob(::ge::BlockTpcTensor& tensor, bool enable) noexcept;
void set_tpc_tensor_prefetch_disable(::ge::BlockTpcTensor& tensor, bool disable) noexcept;
void set_tpc_tensor_l0_bypass(::ge::BlockTpcTensor& tensor, bool bypass) noexcept;
[[nodiscard]] bool set_tpc_tensor_rmw(::ge::BlockTpcTensor& tensor,
                                      TpcRmwOp op,
                                      bool enable = true) noexcept;

// TPC `enable_two_boxes` work-distribution helpers (`gaudi2_arc_eng_packets.h:927-945`, MIT).
// Firmware counts `two_box_tpc_index` relative to `ctxt.shuffle_index`:
//   engines `[shuffle_index .. (shuffle_index + split - 1) % 24]` execute `box_size[dim]`,
//   remaining `24 - split` engines decrement `box_size[dim]` by 1.
[[nodiscard]] bool set_tpc_two_boxes(::ge::TpcWdCtxt& ctxt,
                                     uint8_t dim_index,
                                     uint8_t split_tpc_index) noexcept;

// Strictly requires `num_engines == kTpcComputeEngines` (24), `ctxt.shuffle_index < 24`,
// and `total_work_units >= 24` (`q >= 1`, guaranteeing zero zero-size boxes!).
[[nodiscard]] bool configure_tpc_two_boxes(::ge::TpcWdCtxt& ctxt,
                                           uint8_t dim_index,
                                           uint32_t total_work_units,
                                           uint32_t num_engines = ::ge::kTpcComputeEngines) noexcept;

// ============================================================================
// 5. 8-EDMA Full Reclaim Planner (H1 Tier 1 #10: 5 compute + 3 network_edma_0)
// ============================================================================

inline constexpr uint32_t kComputeEdmaCount                 = ::ge::kEdmaComputeEngines; // 5
inline constexpr uint32_t kNetworkEdmaCount                 = 3u;                        // DCORE2_EDMA_1, DCORE3_EDMA_0, DCORE3_EDMA_1
inline constexpr uint32_t kTotalReclaimEdmaCount            = kComputeEdmaCount + kNetworkEdmaCount; // 8
inline constexpr uint32_t kEdmaCommitLinearWrCompEn         = ::ge::kEdmaCommitLinearWrCompEn; // 0x80000001u (bit 31 lin | bit 0 wr_comp_en)
inline constexpr uint32_t kEdmaCommitForbiddenGaudi1LinBit  = 1u << 3;                   // 0x00000008u (reserved on Gaudi 2!)
inline constexpr uint32_t kNicEdmaCmdLinOpsV3Opcode         = 1u;                        // gaudi2_arc_eng_packets.h:2428

// Feature gate: stays `false` until a live 2-engine/8-engine Gaudi 2 card gate validates
// `edma_tensor_t::box_offset` unit semantics and `network_edma_0` handoff safety.
inline constexpr bool kEightEdmaSiliconValidated            = false;

inline constexpr std::array<const char*, kTotalReclaimEdmaCount> kGaudi2EdmaEngineNames = {{
    "DCORE0_EDMA_0", // compute_edma[0]
    "DCORE0_EDMA_1", // compute_edma[1]
    "DCORE1_EDMA_0", // compute_edma[2]
    "DCORE1_EDMA_1", // compute_edma[3]
    "DCORE2_EDMA_0", // compute_edma[4]
    "DCORE2_EDMA_1", // network_edma_0[0] (idle when TP1 or PCIe-SHM FastArShm)
    "DCORE3_EDMA_0", // network_edma_0[1] (idle when TP1 or PCIe-SHM FastArShm)
    "DCORE3_EDMA_1", // network_edma_0[2] (idle when TP1 or PCIe-SHM FastArShm)
}};

#pragma pack(push, 4)
// Bit-exact layout of Intel MIT `arc_cmd_nic_edma_lin_ops_v3_t`
// (`gaudi2_arc_eng_packets.h:2609-2697`, 7 DW = 28 bytes).
// All bitfields use uniform `uint32_t` base type (safe across GCC and MinGW ABIs).
// Hardware caveat (line 2675): `src_addr_hi` is 24 bits; Intel's comment states
// `src_addr_hi[31:25]` are taken from `dst_addr_hi[31:25]`. Our encoder enforces the
// strictly safer full top-byte equality `(src_va >> 56) == (dst_va >> 56)`.
struct ArcCmdNicEdmaLinOpsV3 {
    uint32_t opcode             : 4;  // kNicEdmaCmdLinOpsV3Opcode (1)
    uint32_t sob_address        : 27; // 0xF8000000 | sob_address (MUST be non-zero!)
    uint32_t reserved0          : 1;

    uint32_t input_datasize     : 2;  // 0=8b, 1=16b, 2=32b
    uint32_t output_datasize    : 2;  // 0=8b, 1=16b, 2=32b
    uint32_t dtype              : 2;  // 0=unsigned, 1=signed, 2=FP16, 3=BF16
    uint32_t context_id         : 7;  // profiler trace context ID
    uint32_t reserved1          : 19;

    uint32_t transfer_size;           // bytes
    uint32_t dst_addr_lo;
    uint32_t dst_addr_hi;
    uint32_t src_addr_lo;

    uint32_t src_addr_hi        : 24; // bits [55:32]; upper bits inherited from dst_addr_hi
    uint32_t reduction_ind      : 1;
    uint32_t reduction_in_place : 1;
    uint32_t reduction_op       : 2;
    uint32_t reserved2          : 4;
};
static_assert(sizeof(ArcCmdNicEdmaLinOpsV3) == 28, "ArcCmdNicEdmaLinOpsV3 must be 28 bytes");
static_assert(std::is_standard_layout_v<ArcCmdNicEdmaLinOpsV3>, "ArcCmdNicEdmaLinOpsV3 must be standard-layout");
#pragma pack(pop)

// Encodes one `ArcCmdNicEdmaLinOpsV3` linear copy packet.
// Fails closed if `src_va == 0 || dst_va == 0 || transfer_bytes == 0 || transfer_bytes > 0xFFFFFFFFull`,
// if `(sob_addr_lsb & 0x07FFFFFFu) == 0u` (never signal SOB 0 at 0xF8000000!),
// or if `(src_va >> 56) != (dst_va >> 56)`.
[[nodiscard]] bool encode_nic_edma_lin_ops_v3(uint64_t src_va,
                                              uint64_t dst_va,
                                              uint64_t transfer_bytes,
                                              uint32_t sob_addr_lsb,
                                              ArcCmdNicEdmaLinOpsV3& out_cmd,
                                              uint8_t input_datasize = 1u,
                                              uint8_t output_datasize = 1u,
                                              uint8_t dtype = 3u) noexcept;

struct EightEdmaConfig {
    uint64_t src_va                      = 0ull;  // 128B-aligned HBM or SRAM source base
    uint64_t dst_va                      = 0ull;  // 128B-aligned SRAM or HBM destination base
    uint64_t total_bytes                 = 0ull;  // Non-zero, 128B-aligned, <= 0xFFFFFFFFu
    uint64_t dst_bank_capacity_bytes     = 0ull;  // Optional hard cap (0 = unchecked)
    uint32_t world_size                  = 1u;    // TP1/TP2/TP4/TP8
    bool     using_fast_ar_shm           = false; // True when PCIe-SHM FastArShm handles AllReduce (NICs idle)
    bool     hcl_scaleup_nic_active      = false; // True forces safe 5-EDMA fallback
    bool     allow_unvalidated_dry_run   = false; // Sets dry_run_only=true, live_dispatchable=false while gate==false
    bool     require_equal_compute_boxes = false; // If true, fail closed unless compute slices are 5 equal boxes
    uint8_t  shuffle_index               = 0u;    // Starting compute EDMA (0..4)
    uint16_t sig_inc_value               = 1u;
    uint16_t wait_mme_threshold          = 0u;
    uint8_t  wait_mme_sob_pair           = 0u;
    uint8_t  edma_sub_soset_id           = 0u;    // 0 = Stream A, 1 = Stream B
    uint32_t nic_sob_addr_lsb            = 0u;    // 27-bit SOB address LSB (MUST be non-zero when 8-EDMA active!)
    bool     switch_bit                  = true;
};

struct EightEdmaEngineSlice {
    uint32_t    engine_idx      = 0u;    // 0..4 compute_edma, 5..7 network_edma_0
    const char* engine_name     = "";
    bool        is_network_edma = false;
    uint64_t    offset          = 0ull;  // Byte offset from src_va / dst_va
    uint64_t    size            = 0ull;  // Exact disjoint slice size (128B aligned; 0 if inactive)
    uint64_t    src_va          = 0ull;
    uint64_t    dst_va          = 0ull;
    uint32_t    dma_commit_reg  = kEdmaCommitLinearWrCompEn; // 0x80000001u
};

struct EightEdmaTransferPlan {
    bool     valid                            = false;
    bool     silicon_validated                = kEightEdmaSiliconValidated;
    bool     dry_run_only                     = false; // True when unvalidated 8-EDMA plan built via dry-run flag
    bool     live_dispatchable                = false; // False for unvalidated 8-EDMA (and while silicon gate==false)
    bool     reclaim_eligible                 = false; // True iff !hcl_nic_active && (world_size==1 || fast_ar_shm)
    bool     gated_by_silicon_flag            = false; // True iff reclaim_eligible but fell back to 5 due to gate
    bool     uses_shared_compute_wd_ctxt      = false; // True ONLY when all 5 compute slices are equal & non-zero (0 overlap!)
    bool     uses_per_engine_compute_wd_ctxts = false; // True when compute slices differ -> dispatch per_engine_wd_ctxts[]
    bool     nic_lin_ops_encoded              = false; // True iff all active network_edma_0 packets encoded cleanly
    uint32_t active_engines                   = 0u;    // 5 or 8
    uint32_t compute_engines_used             = 0u;    // <= 5
    uint32_t network_engines_used             = 0u;    // 0 (5-EDMA) or <= 3 (8-EDMA)
    uint64_t total_bytes                      = 0ull;
    uint64_t compute_subrange_bytes           = 0ull;  // Sum of slices 0..4
    uint64_t network_subrange_bytes           = 0ull;  // Sum of slices 5..7
    uint32_t dma_commit_reg                   = kEdmaCommitLinearWrCompEn; // Always 0x80000001u
    uint64_t offset[kTotalReclaimEdmaCount]   = {};
    uint64_t size[kTotalReclaimEdmaCount]     = {};
    std::array<EightEdmaEngineSlice, kTotalReclaimEdmaCount> slices{};

    // Populated ONLY when `uses_shared_compute_wd_ctxt == true` (exact equal boxes, ZERO overlap!).
    // Zeroed otherwise so callers can never accidentally launch overlapping clamped boxes.
    ::ge::EdmaWdCtxt compute_wd_ctxt{};

    // Always populated with strictly disjoint per-engine exact-box WD contexts for engines 0..4
    // (entries with `size[e] == 0` are zeroed). Every byte in `[0, compute_subrange_bytes)` is
    // covered by EXACTLY 1 engine!
    std::array<::ge::EdmaWdCtxt, kComputeEdmaCount>      per_engine_wd_ctxts{};
    std::array<ArcCmdNicEdmaLinOpsV3, kNetworkEdmaCount> nic_lin_ops{};

    [[nodiscard]] constexpr bool can_dispatch_live_8_edma() const noexcept {
        return valid && !dry_run_only && live_dispatchable &&
               active_engines == kTotalReclaimEdmaCount && kEightEdmaSiliconValidated;
    }

    [[nodiscard]] constexpr double parallelism_speedup() const noexcept {
        return (active_engines > 0u)
                   ? (static_cast<double>(active_engines) / static_cast<double>(kComputeEdmaCount))
                   : 0.0;
    }

    [[nodiscard]] static constexpr uint32_t select_live_engine_count(const EightEdmaConfig& cfg) noexcept {
        const bool eligible = !cfg.hcl_scaleup_nic_active &&
                              (cfg.world_size == 1u || cfg.using_fast_ar_shm);
        return (eligible && kEightEdmaSiliconValidated) ? kTotalReclaimEdmaCount : kComputeEdmaCount;
    }

    // Builds an exact 128B-aligned strictly disjoint transfer plan with ZERO bytes overrun
    // and ZERO bytes overlapped across engines. Fails closed on invalid/unaligned/null inputs
    // or when 8-EDMA network engines are active with `nic_sob_addr_lsb == 0`.
    [[nodiscard]] static bool build(const EightEdmaConfig& cfg,
                                    EightEdmaTransferPlan& out_plan) noexcept;
};

// ============================================================================
// 6. True 2-Stream Dual-Step MicroBatch A/B SOB Allocator & DAG Verifier
//    IMPORTANT SILICON GATE (P1-T1-8):
//    Intel's `tpc_wd_ctxt_t` and `mme_wd_ctxt_t` (`gaudi2_arc_eng_packets.h:567-602, 905-977`)
//    have NO producer-side signal `sob_offset` field; ARC firmware selects which SOB an engine
//    signals, while `virt_sob_ids` controls the WAIT side only. Keep dual-stream dispatch gated
//    OFF (`kDualStreamSobSiliconValidated = false`) until a live 2-card/silicon test validates
//    the firmware's signal cursor parity!
// ============================================================================

inline constexpr bool     kDualStreamSobSiliconValidated = false;
inline constexpr uint32_t kTpcVirtSobSignalUnit          = 32u; // gaudi2_arc_eng_packets.h:253-257

inline constexpr uint32_t kStreamATpcSobAllowedMask      = 0x55555555u;
inline constexpr uint32_t kStreamBTpcSobAllowedMask      = 0xAAAAAAAAu;
inline constexpr uint8_t  kStreamAMmePairAllowedMask     = 0x05u;   // pairs {0, 2}
inline constexpr uint8_t  kStreamBMmePairAllowedMask     = 0x0Au;   // pairs {1, 3}
inline constexpr uint8_t  kStreamAMmePhysAllowedMask     = 0x33u;   // SOBs {0,1,4,5}
inline constexpr uint8_t  kStreamBMmePhysAllowedMask     = 0xCCu;   // SOBs {2,3,6,7}
inline constexpr uint8_t  kStreamAEdmaSubAllowedMask     = 0x01u;   // sub_soset 0
inline constexpr uint8_t  kStreamBEdmaSubAllowedMask     = 0x02u;   // sub_soset 1
inline constexpr uint16_t kStreamAEdmaPhysAllowedMask    = 0x001Fu; // SOBs {0..4}
inline constexpr uint16_t kStreamBEdmaPhysAllowedMask    = 0x1F00u; // SOBs {8..12}

inline constexpr uint16_t kMaxTpcVirtSobThresholdDiv32   = 1023u;   // 10-bit (units of 32 signals)
inline constexpr uint16_t kMaxMmeVirtSobThreshold        = 8191u;   // 13-bit
inline constexpr uint16_t kMaxEdmaVirtSobThreshold       = 32767u;  // 15-bit

// Converts `(num_tpc_engines * sig_inc_value)` to exact Gaudi 2 TPC virtual-SOB threshold units
// of 32 signals (`gaudi2_arc_eng_packets.h:253-257`).
// Fails closed (returns std::nullopt) when product < 32, product % 32 != 0 (e.g. 24 TPCs * 1 = 24),
// or `(product / 32) > 1023`.
[[nodiscard]] constexpr std::optional<uint16_t> compute_tpc_vsob_threshold_units(
    uint32_t num_tpc_engines, uint16_t sig_inc_value) noexcept {
    const uint64_t total_signals =
        static_cast<uint64_t>(num_tpc_engines) * static_cast<uint64_t>(sig_inc_value);
    if (total_signals < kTpcVirtSobSignalUnit || (total_signals % kTpcVirtSobSignalUnit) != 0ull) {
        return std::nullopt;
    }
    const uint64_t units = total_signals / kTpcVirtSobSignalUnit;
    if (units > kMaxTpcVirtSobThresholdDiv32) {
        return std::nullopt;
    }
    return static_cast<uint16_t>(units);
}

struct StreamSobToken {
    uint8_t  lane_id   = 0u; // even = Stream A, odd = Stream B
    uint8_t  vsob_bit  = 0u; // ge::kVirtSobBitTpc / Mme / Edma (0 for physical SOB)
    uint16_t raw_vsob  = 0u; // Packed hardware tpc/mme/edma_virt_sob_id_t
    uint16_t sob_slot  = 0u; // sob_offset (TPC), sob_pair_id (MME), sub_soset_id (EDMA), or phys SOB index
    uint16_t threshold = 0u; // Threshold encoded in raw_vsob (for TPC: units of 32 signals)
};

struct StreamSobMasks {
    uint32_t tpc_sob_mask      = 0u;
    uint8_t  mme_pair_mask     = 0u;
    uint8_t  mme_phys_sob_mask = 0u;
    uint8_t  edma_sub_mask     = 0u;
    uint16_t edma_phys_mask    = 0u;
    uint64_t phys_sob_mask     = 0ull;
};

class DualStreamSobAllocator {
public:
    explicit DualStreamSobAllocator(uint32_t phys_sob_base = 0u,
                                    uint32_t phys_sob_count = 64u) noexcept;

    [[nodiscard]] static constexpr bool can_dispatch_live_dual_stream() noexcept {
        return kDualStreamSobSiliconValidated;
    }

    // Resets software threshold cursors ONLY when hardware SO set release is confirmed
    // (e.g. ALLOC_BARRIER_V2::rel_so_set = 1 / RESET_SOSET). Returns false without zeroing
    // cursors if `so_set_released == false` (prevents software/hardware threshold skew!).
    [[nodiscard]] bool reset(bool so_set_released) noexcept;

    [[nodiscard]] static constexpr bool is_stream_a(uint8_t lane_id) noexcept {
        return (lane_id & 1u) == 0u;
    }

    [[nodiscard]] static constexpr bool is_valid_tpc_vsob_for_lane(uint16_t tpc_raw,
                                                                   uint8_t lane_id) noexcept {
        const uint32_t offset = static_cast<uint32_t>(tpc_raw) & 0x1Fu;
        const uint32_t thresh = (static_cast<uint32_t>(tpc_raw) >> 5u) & 0x3FFu;
        return thresh > 0u && ((offset & 1u) == (static_cast<uint32_t>(lane_id) & 1u));
    }

    [[nodiscard]] static constexpr bool is_valid_mme_vsob_for_lane(uint16_t mme_raw,
                                                                   uint8_t lane_id) noexcept {
        const uint32_t thresh  = static_cast<uint32_t>(mme_raw) & 0x1FFFu;
        const uint32_t pair_id = (static_cast<uint32_t>(mme_raw) >> 13u) & 0x03u;
        return thresh > 0u && ((pair_id & 1u) == (static_cast<uint32_t>(lane_id) & 1u));
    }

    [[nodiscard]] static constexpr bool is_valid_edma_vsob_for_lane(uint16_t edma_raw,
                                                                    uint8_t lane_id) noexcept {
        const uint32_t thresh = static_cast<uint32_t>(edma_raw) & 0x7FFFu;
        const uint32_t sub_id = (static_cast<uint32_t>(edma_raw) >> 15u) & 0x01u;
        return thresh > 0u && (sub_id == (static_cast<uint32_t>(lane_id) & 1u));
    }

    // Allocate TPC virtual-SOB wait threshold directly in units of 32 signals.
    [[nodiscard]] std::optional<StreamSobToken> alloc_tpc_signal(
        uint8_t lane_id, uint16_t inc_div32 = 1u) noexcept;

    // Preferred TPC allocator: enforces exact `(num_tpc_engines * sig_inc_value) % 32 == 0`.
    [[nodiscard]] std::optional<StreamSobToken> alloc_tpc_signal_for_engines(
        uint8_t lane_id, uint32_t num_tpc_engines, uint16_t sig_inc_value) noexcept;

    [[nodiscard]] std::optional<StreamSobToken> alloc_mme_signal(
        uint8_t lane_id, uint16_t inc = 1u) noexcept;
    [[nodiscard]] std::optional<StreamSobToken> alloc_edma_signal(
        uint8_t lane_id, uint16_t inc = 1u) noexcept;
    [[nodiscard]] std::optional<StreamSobToken> alloc_phys_sob(uint8_t lane_id) noexcept;

    [[nodiscard]] const StreamSobMasks& stream_a_masks() const noexcept { return masks_[0]; }
    [[nodiscard]] const StreamSobMasks& stream_b_masks() const noexcept { return masks_[1]; }
    [[nodiscard]] bool are_streams_strictly_disjoint() const noexcept;

    [[nodiscard]] uint32_t phys_sob_base() const noexcept { return phys_base_; }
    [[nodiscard]] uint32_t phys_sob_count() const noexcept { return phys_count_; }

private:
    struct LaneState {
        uint8_t  tpc_slot_idx  = 0u; // 0..15 -> offset = 2*idx + parity
        uint16_t tpc_thresh    = 0u; // 0..1023 (units of 32 signals)
        uint8_t  mme_pair_idx  = 0u; // 0..1  -> pair   = 2*idx + parity
        uint16_t mme_thresh    = 0u; // 0..8191
        uint16_t edma_thresh   = 0u; // 0..32767 (sub_soset = parity)
        uint32_t phys_next_idx = 0u; // 0.. -> offset = 2*idx + parity
    };

    uint32_t       phys_base_  = 0u;
    uint32_t       phys_count_ = 64u;
    LaneState      state_[2]{};
    StreamSobMasks masks_[2]{};
};

enum class DagEngineClass : uint8_t {
    TPC        = 0u,
    MME        = 1u,
    EDMA       = 2u,
    PDMA       = 3u,
    ALLREDUCE  = 4u,
    MTP_VERIFY = 5u,
};

struct DualStreamDagNode {
    uint32_t              node_id               = 0u;
    int32_t               layer_idx             = 0;
    uint8_t               lane_id               = 0u; // even = Stream A, odd = Stream B
    DagEngineClass        engine                = DagEngineClass::TPC;
    uint8_t               wait_vsob_bitmap      = 0u;
    ::ge::VirtSobIds      wait_vsob_ids{};
    std::vector<uint32_t> deps;
    bool                  explicit_sync_barrier = false;
    // internal Delta Re-Vet N-2: optional producer signal ordinal/slot (0 = auto-compute 1-based ordinal).
    uint32_t              prod_signal_ordinal   = 0u;
    uint16_t              prod_sob_slot_idx     = 0u;
    uint16_t              prod_sob_threshold    = 0u;
};

struct DualStreamDagReport {
    bool        valid                              = false;
    bool        acyclic                            = false;
    bool        sobs_strictly_disjoint             = false;
    uint32_t    node_count                         = 0u;
    uint32_t    edge_count                         = 0u;
    uint32_t    stream_a_nodes                     = 0u;
    uint32_t    stream_b_nodes                     = 0u;
    uint32_t    false_cross_stream_edges           = 0u;
    uint32_t    unsynced_cross_engine_edges        = 0u; // P0-1 / N-2: missing or under-threshold vSOB wait!
    uint32_t    under_threshold_cross_engine_edges = 0u; // N-2: vSOB wait bit set but threshold < prod_signal_ordinal
    uint32_t    invalid_vsob_parity_nodes          = 0u;
    uint32_t    invalid_dep_edges                  = 0u;
    uint32_t    concurrent_mme_a_vs_other_b        = 0u;
    uint32_t    concurrent_mme_b_vs_other_a        = 0u;
    std::string error;
};

// Verifies acyclicity (Kahn sort), strict even/odd virtual-SOB parity, zero unintended
// cross-stream edges, mandatory virtual-SOB waits on cross-engine compute edges (P0-1),
// and MME <-> TPC/EDMA/PDMA/AllReduce overlap.
[[nodiscard]] DualStreamDagReport verify_dual_stream_dag(
    const std::vector<DualStreamDagNode>& nodes);

// ============================================================================
// 6b. Dual-Stream MME+TPC Monotonic Shared-SO-Set SOB Fix (Wave-12 Item #5)
//
// Root cause of earlier dual-stream silicon timeouts on Gaudi 2:
//   1. `tpc_wd_ctxt_t` and `mme_wd_ctxt_t` carry NO producer-side SOB slot/parity
//      override: Engine ARC firmware ALWAYS increments its active SO-set counter
//      monotonically starting from slot 0 (advancing to slot 1 only on 1023*32 TPC
//      or 8191 MME rollover). Assigning Stream B odd parity (`sob_offset=1` or
//      `mme_pair=1`) before rollover caused Stream B consumers to wait forever on
//      an SOB slot that no engine would ever signal!
//   2. TPC virtual-SOB thresholds count in units of 32 signals (`kTpcVirtSobSignalUnit`);
//      24 TPCs * sig_inc_value=1 = 24 is unaligned and cannot be represented exactly
//      without `sig_inc_value % 4 == 0` (e.g. 4 -> 96 = 3 * 32) or 32 for 23/24 TPCs.
//
// Fix (gated behind opt-in `DualStreamSobProbeConfig::enable_monotonic_sob_probe`):
//   Track the true shared hardware monotonic producer cursor per engine group across
//   interleaved Stream A / Stream B ops on ONE SO set, emit consumer waits strictly
//   against the actual slot/threshold emitted prior in dispatch order, and require
//   an explicit epoch drain barrier before resetting cursors (`ALLOC_BARRIER_V2`
//   `rel_so_set=1`).
// ============================================================================

struct DualStreamSobProbeConfig {
    bool     enable_monotonic_sob_probe = false; // Opt-in probe gate (default OFF until silicon receipt)
    uint32_t num_tpc_engines            = ::ge::kTpcComputeEngines; // 24 (or 23 on fused card)
    uint16_t tpc_sig_inc_value          = 4u;    // 24 * 4 = 96 = 3 * 32 exact vSOB units!
    uint16_t mme_sig_inc_value          = 1u;    // 1 MME activation unit per op
    uint16_t edma_sig_inc_value         = 1u;    // 1 EDMA completion unit per op
    double   probe_timeout_ms           = 250.0; // Bounded silicon probe watchdog
};

struct MonotonicSobToken {
    uint8_t  lane_id        = 0u; // 0 = Stream A, 1 = Stream B
    uint8_t  vsob_bit       = 0u; // ge::kVirtSobBitTpc / Mme / Edma
    uint16_t sob_slot       = 0u; // Monotonic hardware slot (0 until rollover, NEVER forced odd!)
    uint16_t threshold      = 0u; // In-slot threshold (TPC: units of 32 signals)
    uint16_t raw_vsob       = 0u; // Packed hardware tpc/mme/edma_virt_sob_id_t
    uint32_t global_ordinal = 0u; // Strictly increasing cumulative producer ordinal
};

struct MonotonicSobOp {
    uint32_t              op_id            = 0u;
    int32_t               layer_idx        = 0;
    uint8_t               lane_id          = 0u;
    DagEngineClass        engine           = DagEngineClass::TPC;
    uint32_t              num_engines      = 24u; // 24 for TPC, 2 for MME, 5 for EDMA
    uint16_t              sig_inc_value    = 4u;
    uint8_t               wait_vsob_bitmap = 0u;
    ::ge::VirtSobIds      wait_vsob_ids{};
    bool                  epoch_drain_barrier = false; // Resets shared SO set ONLY after all prior ops drain
    std::vector<uint32_t> deps;
};

struct MonotonicSobScheduleReport {
    bool        valid                    = false;
    bool        monotonic_ok             = false;
    bool        zero_deadlock            = false;
    bool        zero_unreachable_slots   = false;
    uint32_t    ops_executed             = 0u;
    uint32_t    sim_ticks                = 0u;
    uint32_t    concurrent_mme_tpc_ticks = 0u;
    uint32_t    epoch_resets             = 0u;
    std::string error;
};

class DualStreamMonotonicSobPlanner {
public:
    explicit DualStreamMonotonicSobPlanner(const DualStreamSobProbeConfig& cfg = {}) noexcept
        : cfg_(cfg) {}

    [[nodiscard]] bool is_probe_enabled() const noexcept {
        return cfg_.enable_monotonic_sob_probe || kDualStreamSobSiliconValidated;
    }

    // Resets shared monotonic cursors ONLY when an explicit epoch drain barrier releases the SO set.
    [[nodiscard]] bool reset_at_epoch_barrier(bool epoch_drained) noexcept {
        if (!epoch_drained) return false;
        tpc_slot_ = 0u; tpc_thresh_ = 0u; tpc_ord_ = 0u;
        mme_pair_ = 0u; mme_thresh_ = 0u; mme_ord_ = 0u;
        edma_sub_ = 0u; edma_thresh_ = 0u; edma_ord_ = 0u;
        return true;
    }

    [[nodiscard]] std::optional<MonotonicSobToken> record_tpc_producer(
        uint8_t lane_id, uint32_t num_tpc_engines, uint16_t sig_inc_value) noexcept {
        const auto units_opt = compute_tpc_vsob_threshold_units(num_tpc_engines, sig_inc_value);
        if (!units_opt.has_value()) return std::nullopt;
        const uint16_t u = *units_opt;
        if (static_cast<uint32_t>(tpc_thresh_) + u > kMaxTpcVirtSobThresholdDiv32) {
            if (tpc_slot_ >= 31u) return std::nullopt;
            ++tpc_slot_;
            tpc_thresh_ = u;
        } else {
            tpc_thresh_ = static_cast<uint16_t>(tpc_thresh_ + u);
        }
        tpc_ord_ += u;
        MonotonicSobToken tok{};
        tok.lane_id        = lane_id;
        tok.vsob_bit       = ::ge::kVirtSobBitTpc;
        tok.sob_slot       = tpc_slot_;
        tok.threshold      = tpc_thresh_;
        tok.raw_vsob       = ::ge::pack_tpc_virt_sob(static_cast<uint8_t>(tpc_slot_), tpc_thresh_);
        tok.global_ordinal = tpc_ord_;
        return tok;
    }

    [[nodiscard]] std::optional<MonotonicSobToken> record_mme_producer(
        uint8_t lane_id, uint16_t sig_inc_value = 1u) noexcept {
        if (sig_inc_value == 0u || sig_inc_value > kMaxMmeVirtSobThreshold) return std::nullopt;
        if (static_cast<uint32_t>(mme_thresh_) + sig_inc_value > kMaxMmeVirtSobThreshold) {
            if (mme_pair_ >= 3u) return std::nullopt;
            ++mme_pair_;
            mme_thresh_ = sig_inc_value;
        } else {
            mme_thresh_ = static_cast<uint16_t>(mme_thresh_ + sig_inc_value);
        }
        mme_ord_ += sig_inc_value;
        MonotonicSobToken tok{};
        tok.lane_id        = lane_id;
        tok.vsob_bit       = ::ge::kVirtSobBitMme;
        tok.sob_slot       = mme_pair_;
        tok.threshold      = mme_thresh_;
        tok.raw_vsob       = ::ge::pack_mme_virt_sob(mme_thresh_, static_cast<uint8_t>(mme_pair_));
        tok.global_ordinal = mme_ord_;
        return tok;
    }

    [[nodiscard]] std::optional<MonotonicSobToken> record_edma_producer(
        uint8_t lane_id, uint16_t sig_inc_value = 1u) noexcept {
        if (sig_inc_value == 0u || sig_inc_value > kMaxEdmaVirtSobThreshold) return std::nullopt;
        if (static_cast<uint32_t>(edma_thresh_) + sig_inc_value > kMaxEdmaVirtSobThreshold) {
            if (edma_sub_ >= 1u) return std::nullopt;
            ++edma_sub_;
            edma_thresh_ = sig_inc_value;
        } else {
            edma_thresh_ = static_cast<uint16_t>(edma_thresh_ + sig_inc_value);
        }
        edma_ord_ += sig_inc_value;
        MonotonicSobToken tok{};
        tok.lane_id        = lane_id;
        tok.vsob_bit       = ::ge::kVirtSobBitEdma;
        tok.sob_slot       = edma_sub_;
        tok.threshold      = edma_thresh_;
        tok.raw_vsob       = ::ge::pack_edma_virt_sob(edma_thresh_, static_cast<uint8_t>(edma_sub_));
        tok.global_ordinal = edma_ord_;
        return tok;
    }

    [[nodiscard]] uint16_t current_tpc_slot() const noexcept { return tpc_slot_; }
    [[nodiscard]] uint16_t current_tpc_thresh() const noexcept { return tpc_thresh_; }
    [[nodiscard]] uint16_t current_mme_pair() const noexcept { return mme_pair_; }
    [[nodiscard]] uint16_t current_mme_thresh() const noexcept { return mme_thresh_; }

private:
    DualStreamSobProbeConfig cfg_{};
    uint16_t tpc_slot_    = 0u;
    uint16_t tpc_thresh_  = 0u;
    uint32_t tpc_ord_     = 0u;
    uint16_t mme_pair_    = 0u;
    uint16_t mme_thresh_  = 0u;
    uint32_t mme_ord_     = 0u;
    uint16_t edma_sub_    = 0u;
    uint16_t edma_thresh_ = 0u;
    uint32_t edma_ord_    = 0u;
};

// Simulates Gaudi 2 shared-SO-set hardware execution for an interleaved Stream A/B
// MME+TPC+EDMA schedule, proving:
//   1. Strict monotonic producer & wait thresholds (never waiting on unreachable parity slot!),
//   2. Exact 32-signal TPC unit alignment,
//   3. Zero deadlock (all ops complete in finite simulated hardware ticks),
//   4. MME || TPC concurrent execution without cross-stream starvation.
[[nodiscard]] inline MonotonicSobScheduleReport verify_dual_stream_monotonic_sob_schedule(
    const std::vector<MonotonicSobOp>& ops) {
    MonotonicSobScheduleReport rpt{};
    if (ops.empty()) {
        rpt.valid                  = true;
        rpt.monotonic_ok           = true;
        rpt.zero_deadlock          = true;
        rpt.zero_unreachable_slots = true;
        return rpt;
    }

    // Track hardware per-engine-group monotonic counters AND per-engine dispatch queues.
    struct GroupCursor {
        uint16_t slot      = 0u;
        uint16_t thresh    = 0u;
        uint32_t max_slot  = 0u;
        uint32_t max_thr   = 1u;
        uint16_t last_w_sl = 0u;
        uint16_t last_w_th = 0u;
        bool     has_wait  = false;
    };
    // Index: 0=MME, 1=TPC, 2=EDMA
    auto make_cursors = []() noexcept -> std::array<GroupCursor, 3> {
        return {{
            {0u, 0u, 3u, kMaxMmeVirtSobThreshold, 0u, 0u, false},
            {0u, 0u, 31u, kMaxTpcVirtSobThresholdDiv32, 0u, 0u, false},
            {0u, 0u, 1u, kMaxEdmaVirtSobThreshold, 0u, 0u, false},
        }};
    };
    auto eng_idx = [](DagEngineClass e) noexcept -> int {
        switch (e) {
            case DagEngineClass::MME:        return 0;
            case DagEngineClass::TPC:
            case DagEngineClass::MTP_VERIFY: return 1;
            case DagEngineClass::EDMA:       return 2;
            default:                         return -1;
        }
    };

    // Pass 1: Static dispatch-order monotonicity + unreachable-slot + alignment + dep-edge check.
    struct ProducedOpInfo {
        int      engine_group = -1;
        uint32_t epoch        = 0u;
        uint16_t slot         = 0u;
        uint16_t thresh       = 0u;
    };
    std::unordered_map<uint32_t, ProducedOpInfo> produced_by_id;
    produced_by_id.reserve(ops.size());

    auto decode_wait_for_group = [](const MonotonicSobOp& op, int src_g,
                                    uint8_t& out_bit, uint16_t& out_slot, uint16_t& out_thr) noexcept {
        if (src_g == 0) {
            out_bit  = ::ge::kVirtSobBitMme;
            out_slot = static_cast<uint16_t>((op.wait_vsob_ids.mme_raw >> 13u) & 0x03u);
            out_thr  = static_cast<uint16_t>(op.wait_vsob_ids.mme_raw & 0x1FFFu);
        } else if (src_g == 1) {
            out_bit  = ::ge::kVirtSobBitTpc;
            out_slot = static_cast<uint16_t>(op.wait_vsob_ids.tpc_raw & 0x1Fu);
            out_thr  = static_cast<uint16_t>((op.wait_vsob_ids.tpc_raw >> 5u) & 0x3FFu);
        } else {
            out_bit  = ::ge::kVirtSobBitEdma;
            out_slot = static_cast<uint16_t>((op.wait_vsob_ids.edma_raw >> 15u) & 0x01u);
            out_thr  = static_cast<uint16_t>(op.wait_vsob_ids.edma_raw & 0x7FFFu);
        }
    };

    auto dispatch_cur = make_cursors();
    std::vector<uint32_t> op_epoch(ops.size(), 0u);
    uint32_t cur_epoch = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        const int g = eng_idx(op.engine);
        if (g < 0) {
            rpt.error = "Unsupported non-compute engine in monotonic SOB schedule at op " +
                        std::to_string(op.op_id);
            return rpt;
        }
        if (produced_by_id.find(op.op_id) != produced_by_id.end()) {
            rpt.error = "Duplicate op_id=" + std::to_string(op.op_id) + " in monotonic SOB schedule";
            return rpt;
        }
        if (op.epoch_drain_barrier) {
            ++cur_epoch;
            dispatch_cur = make_cursors();
            ++rpt.epoch_resets;
        }
        op_epoch[i] = cur_epoch;

        auto check_wait = [&](uint8_t bit, int src_g, uint16_t w_slot, uint16_t w_thr) -> bool {
            if ((op.wait_vsob_bitmap & bit) == 0u) return true;
            if (w_thr == 0u) {
                rpt.error = "Op " + std::to_string(op.op_id) + " has zero vSOB wait threshold";
                return false;
            }
            const auto& sc = dispatch_cur[static_cast<size_t>(src_g)];
            // Catch the exact Gaudi 2 dual-stream timeout bug: waiting on a slot or threshold
            // beyond what ARC firmware has emitted prior in dispatch order!
            if (w_slot > sc.slot || (w_slot == sc.slot && w_thr > sc.thresh)) {
                rpt.error = "Unreachable/over-threshold SOB wait at op " + std::to_string(op.op_id) +
                            " (wait slot=" + std::to_string(w_slot) + " thr=" + std::to_string(w_thr) +
                            " > emitted slot=" + std::to_string(sc.slot) +
                            " thr=" + std::to_string(sc.thresh) + ")";
                return false;
            }
            return true;
        };
        if (!check_wait(::ge::kVirtSobBitMme, 0,
                        static_cast<uint16_t>((op.wait_vsob_ids.mme_raw >> 13u) & 0x03u),
                        static_cast<uint16_t>(op.wait_vsob_ids.mme_raw & 0x1FFFu))) {
            return rpt;
        }
        if (!check_wait(::ge::kVirtSobBitTpc, 1,
                        static_cast<uint16_t>(op.wait_vsob_ids.tpc_raw & 0x1Fu),
                        static_cast<uint16_t>((op.wait_vsob_ids.tpc_raw >> 5u) & 0x3FFu))) {
            return rpt;
        }
        if (!check_wait(::ge::kVirtSobBitEdma, 2,
                        static_cast<uint16_t>((op.wait_vsob_ids.edma_raw >> 15u) & 0x01u),
                        static_cast<uint16_t>(op.wait_vsob_ids.edma_raw & 0x7FFFu))) {
            return rpt;
        }

        // [W12-Audit P1-6] Verify EVERY `op.deps` edge is satisfied by an explicit wait
        // >= producer threshold (same or newer slot) on the producer's engine group (unless
        // an explicit epoch drain barrier already synchronized the producer's earlier epoch).
        for (const uint32_t dep_id : op.deps) {
            const auto it = produced_by_id.find(dep_id);
            if (it == produced_by_id.end()) {
                rpt.error = "Unresolved or forward dependency dep=" + std::to_string(dep_id) +
                            " at op " + std::to_string(op.op_id);
                return rpt;
            }
            const ProducedOpInfo& prod = it->second;
            if (prod.epoch < cur_epoch) continue; // Drained across explicit ALLOC_BARRIER epoch reset.
            uint8_t prod_bit = 0u;
            uint16_t w_slot = 0u, w_thr = 0u;
            decode_wait_for_group(op, prod.engine_group, prod_bit, w_slot, w_thr);
            const bool has_wait = (op.wait_vsob_bitmap & prod_bit) != 0u;
            const bool satisfies = has_wait &&
                                   (w_slot > prod.slot || (w_slot == prod.slot && w_thr >= prod.thresh));
            if (!satisfies) {
                rpt.error = "Unsatisfied op.deps edge " + std::to_string(dep_id) + " -> " +
                            std::to_string(op.op_id) + " (requires wait >= slot=" +
                            std::to_string(prod.slot) + " thr=" + std::to_string(prod.thresh) +
                            " on producer group " + std::to_string(prod.engine_group) + ")";
                return rpt;
            }
        }

        // Check per-consumer-group wait monotonicity within the same epoch.
        auto check_mono = [&](uint8_t bit, int src_g, uint16_t w_slot, uint16_t w_thr) -> bool {
            if ((op.wait_vsob_bitmap & bit) == 0u) return true;
            auto& sc = dispatch_cur[static_cast<size_t>(src_g)];
            if (sc.has_wait && (w_slot < sc.last_w_sl || (w_slot == sc.last_w_sl && w_thr < sc.last_w_th))) {
                rpt.error = "Non-monotonic vSOB wait regression at op " + std::to_string(op.op_id);
                return false;
            }
            sc.last_w_sl = w_slot;
            sc.last_w_th = w_thr;
            sc.has_wait  = true;
            return true;
        };
        if (!check_mono(::ge::kVirtSobBitMme, 0,
                        static_cast<uint16_t>((op.wait_vsob_ids.mme_raw >> 13u) & 0x03u),
                        static_cast<uint16_t>(op.wait_vsob_ids.mme_raw & 0x1FFFu)) ||
            !check_mono(::ge::kVirtSobBitTpc, 1,
                        static_cast<uint16_t>(op.wait_vsob_ids.tpc_raw & 0x1Fu),
                        static_cast<uint16_t>((op.wait_vsob_ids.tpc_raw >> 5u) & 0x3FFu)) ||
            !check_mono(::ge::kVirtSobBitEdma, 2,
                        static_cast<uint16_t>((op.wait_vsob_ids.edma_raw >> 15u) & 0x01u),
                        static_cast<uint16_t>(op.wait_vsob_ids.edma_raw & 0x7FFFu))) {
            return rpt;
        }

        // Advance hardware producer cursor for this op.
        uint16_t inc = op.sig_inc_value;
        if (g == 1) {
            const auto u = compute_tpc_vsob_threshold_units(op.num_engines, op.sig_inc_value);
            if (!u.has_value()) {
                rpt.error = "Unaligned TPC vSOB signal units at op " + std::to_string(op.op_id) +
                            " (num_engines * sig_inc_value must be a positive multiple of 32)";
                return rpt;
            }
            inc = *u;
        } else if (inc == 0u || inc > dispatch_cur[static_cast<size_t>(g)].max_thr) {
            rpt.error = "Invalid sig_inc_value at op " + std::to_string(op.op_id);
            return rpt;
        }
        auto& pc = dispatch_cur[static_cast<size_t>(g)];
        // [W12-Audit P1-6] Fail closed on virtual SOB slot rollover without explicit ALLOC_BARRIER
        // (`epoch_drain_barrier == true`, which resets the SO set cleanly above).
        if (static_cast<uint32_t>(pc.thresh) + inc > pc.max_thr) {
            rpt.error = "Virtual SOB slot rollover without explicit ALLOC_BARRIER (epoch_drain_barrier) at op " +
                        std::to_string(op.op_id);
            return rpt;
        }
        pc.thresh = static_cast<uint16_t>(pc.thresh + inc);
        produced_by_id.emplace(op.op_id, ProducedOpInfo{g, cur_epoch, pc.slot, pc.thresh});
    }
    rpt.monotonic_ok           = true;
    rpt.zero_unreachable_slots = true;

    // Pass 2: Hardware FIFO execution simulation across independent MME / TPC / EDMA queues.
    std::array<std::vector<size_t>, 3> queues{};
    for (size_t i = 0u; i < ops.size(); ++i) {
        queues[static_cast<size_t>(eng_idx(ops[i].engine))].push_back(i);
    }
    std::array<size_t, 3> head = {0u, 0u, 0u};
    auto hw_cur = make_cursors();
    uint32_t active_epoch = 0u;
    uint32_t done_cnt = 0u;
    const uint32_t max_ticks = static_cast<uint32_t>(ops.size()) * 4u + 16u;

    auto wait_ready = [&](const MonotonicSobOp& op) noexcept -> bool {
        if ((op.wait_vsob_bitmap & ::ge::kVirtSobBitMme) != 0u) {
            const uint16_t sl = static_cast<uint16_t>((op.wait_vsob_ids.mme_raw >> 13u) & 0x03u);
            const uint16_t th = static_cast<uint16_t>(op.wait_vsob_ids.mme_raw & 0x1FFFu);
            if (!(hw_cur[0].slot > sl || (hw_cur[0].slot == sl && hw_cur[0].thresh >= th))) return false;
        }
        if ((op.wait_vsob_bitmap & ::ge::kVirtSobBitTpc) != 0u) {
            const uint16_t sl = static_cast<uint16_t>(op.wait_vsob_ids.tpc_raw & 0x1Fu);
            const uint16_t th = static_cast<uint16_t>((op.wait_vsob_ids.tpc_raw >> 5u) & 0x3FFu);
            if (!(hw_cur[1].slot > sl || (hw_cur[1].slot == sl && hw_cur[1].thresh >= th))) return false;
        }
        if ((op.wait_vsob_bitmap & ::ge::kVirtSobBitEdma) != 0u) {
            const uint16_t sl = static_cast<uint16_t>((op.wait_vsob_ids.edma_raw >> 15u) & 0x01u);
            const uint16_t th = static_cast<uint16_t>(op.wait_vsob_ids.edma_raw & 0x7FFFu);
            if (!(hw_cur[2].slot > sl || (hw_cur[2].slot == sl && hw_cur[2].thresh >= th))) return false;
        }
        return true;
    };

    while (done_cnt < ops.size() && rpt.sim_ticks < max_ticks) {
        // Check if all queues have drained `active_epoch` and can advance across epoch barrier.
        bool any_in_active_epoch = false;
        for (size_t g = 0u; g < 3u; ++g) {
            if (head[g] < queues[g].size() && op_epoch[queues[g][head[g]]] == active_epoch) {
                any_in_active_epoch = true;
                break;
            }
        }
        if (!any_in_active_epoch) {
            ++active_epoch;
            hw_cur = make_cursors();
            continue;
        }

        // Snapshot runnable head op per engine group (all runnable groups execute concurrently in 1 tick).
        bool fired[3] = {false, false, false};
        for (size_t g = 0u; g < 3u; ++g) {
            if (head[g] < queues[g].size()) {
                const size_t idx = queues[g][head[g]];
                if (op_epoch[idx] == active_epoch && wait_ready(ops[idx])) {
                    fired[g] = true;
                }
            }
        }
        if (!fired[0] && !fired[1] && !fired[2]) {
            rpt.error = "Simulated hardware deadlock at tick " + std::to_string(rpt.sim_ticks) +
                        " (completed " + std::to_string(done_cnt) + "/" + std::to_string(ops.size()) + ")";
            return rpt;
        }
        ++rpt.sim_ticks;
        if (fired[0] && fired[1]) ++rpt.concurrent_mme_tpc_ticks;
        for (size_t g = 0u; g < 3u; ++g) {
            if (!fired[g]) continue;
            const auto& op = ops[queues[g][head[g]]];
            const uint16_t inc = (g == 1u)
                                     ? *compute_tpc_vsob_threshold_units(op.num_engines, op.sig_inc_value)
                                     : op.sig_inc_value;
            if (static_cast<uint32_t>(hw_cur[g].thresh) + inc > hw_cur[g].max_thr) {
                ++hw_cur[g].slot;
                hw_cur[g].thresh = inc;
            } else {
                hw_cur[g].thresh = static_cast<uint16_t>(hw_cur[g].thresh + inc);
            }
            ++head[g];
            ++done_cnt;
        }
    }

    rpt.ops_executed  = done_cnt;
    rpt.zero_deadlock = (done_cnt == ops.size());
    rpt.valid         = rpt.monotonic_ok && rpt.zero_unreachable_slots && rpt.zero_deadlock;
    if (!rpt.valid && rpt.error.empty()) {
        rpt.error = "Dual-stream monotonic SOB schedule did not drain within tick cap";
    }
    return rpt;
}

// ============================================================================
// 7. SCAL ARC Address Window & Recipe-Base Ownership Tracking (P1-T1-2, P1-T1-5)
// ============================================================================

// Ties a 64-bit HBM device VA (`recipe_base_dev_va`) strictly to the 32-bit SCAL ARC core
// address (`dynamic_ecb_core_base`) obtained from `scal_buffer_get_info`.
struct ScalArcAddressWindow {
    uint64_t hbm_base_va   = 0ull; // Non-zero, 256B-aligned device address
    uint32_t arc_core_base = 0u;   // Non-zero, 256B-aligned 32-bit ARC core address
    uint64_t window_bytes  = 0ull; // Non-zero multiple of 256B; fits inside 32-bit ARC space

    [[nodiscard]] bool valid() const noexcept;

    [[nodiscard]] std::optional<uint32_t> translate_to_core_addr(
        uint64_t dev_va, uint64_t span_bytes) const noexcept;

    [[nodiscard]] bool contains_mapping(
        uint64_t dev_va, uint32_t core_addr, uint64_t span_bytes) const noexcept;
};

// Tracks which persistent image currently owns scheduler `recipe_base[0]` so steady-state
// CCB submissions never omit `UPDATE_RECIPE_BASE_V2` after another recipe overwrites it.
struct RecipeBaseTracker {
    uint64_t active_recipe_base_gen = 0ull;
    uint64_t active_recipe_base_va  = 0ull;

    [[nodiscard]] constexpr bool matches(uint64_t expected_gen,
                                         uint64_t expected_va) const noexcept {
        return expected_gen != 0ull && expected_va != 0ull &&
               active_recipe_base_gen == expected_gen &&
               active_recipe_base_va == expected_va;
    }

    constexpr void latch(uint64_t gen, uint64_t va) noexcept {
        active_recipe_base_gen = gen;
        active_recipe_base_va  = va;
    }

    constexpr void invalidate() noexcept {
        active_recipe_base_gen = 0ull;
        active_recipe_base_va  = 0ull;
    }
};

// ============================================================================
// 8. Whole-Step Single-Doorbell Chained ARC ECB Builder & Persistent Image
// ============================================================================

enum class ChainOpKind : uint8_t {
    TPC        = 0u,
    MME        = 1u,
    EDMA       = 2u,
    MTP_VERIFY = 3u, // Dispatched on kScalGroupTpc (mtp_verify_advance_bf16)
};

[[nodiscard]] const char* chain_op_kind_name(ChainOpKind kind) noexcept;

enum class PatchKind : uint8_t {
    TokenIds     = 0u,
    Positions    = 1u,
    KvCursor     = 2u,
    KvBlockTable = 3u,
    EngramRow    = 4u,
    OutputLogits = 5u,
    CustomTensor = 6u,
};

[[nodiscard]] const char* patch_kind_name(PatchKind kind) noexcept;

struct PendingPatch {
    uint32_t  local_byte_offset = 0u; // 8B-aligned byte offset inside payload/WD buffer
    PatchKind kind              = PatchKind::CustomTensor;
    uint32_t  tag               = 0u;
};

struct StepPatchSlot {
    uint32_t  byte_offset = 0u; // Strictly 8B-aligned byte offset inside ChainedStepImage::hbm_image
    PatchKind kind        = PatchKind::CustomTensor;
    uint8_t   lane_id     = 0u;
    uint8_t   reserved[2] = {0u, 0u};
    int32_t   layer_idx   = -1;
    uint32_t  op_index    = 0u;
    uint32_t  tag         = 0u;
    uint64_t  initial_val = 0ull;
};

struct StepPatchUpdate {
    PatchKind kind            = PatchKind::CustomTensor;
    uint8_t   lane_id         = 0u;
    bool      match_all_lanes = false;
    int32_t   layer_idx       = kPatchAnyLayer;
    uint32_t  tag             = kPatchAnyTag;
    uint64_t  value           = 0ull;
    bool      allow_zero      = false;
};

struct ChainGroupSlice {
    uint8_t  engine_group_type        = 0u; // ge::kScalGroupMme / Tpc / Edma
    bool     active                   = false;
    uint32_t op_count                 = 0u;
    uint32_t dyn_offset               = 0u; // 256B aligned
    uint32_t dyn_bytes                = 0u; // Multiple of 256B
    uint32_t static_offset            = 0u; // 256B aligned, >= dyn_offset
    uint32_t static_bytes             = 0u; // Multiple of 256B
    uint32_t dyn_core_addr            = 0u; // dynamic_ecb_core_base + dyn_offset
    uint16_t static_offset_chunks     = 0u; // (static_offset - dyn_offset) / 256
    uint16_t static_eng_offset_chunks = 0u;
    bool     single_dynamic_chunk     = false;
    bool     single_static_chunk      = false;
};

struct ChainedOpRecord {
    uint32_t              op_index              = 0u;
    int32_t               layer_idx             = -1;
    ChainOpKind           kind                  = ChainOpKind::TPC;
    uint8_t               engine_group_type     = ::ge::kScalGroupTpc;
    uint8_t               lane_id               = 0u;
    uint8_t               wd_ctxt_id            = 0u;
    uint8_t               cpu_index             = ::ge::kCpuIndexAll;
    uint8_t               wait_vsob_bitmap      = 0u;
    ::ge::VirtSobIds      wait_vsob_ids{};
    uint32_t              wd_ctxt_image_offset  = 0u;
    uint16_t              wd_ctxt_bytes         = 0u;
    uint32_t              payload_image_offset  = 0u;
    uint32_t              payload_bytes         = 0u;
    uint32_t              static_desc_chunks    = 0u; // >= 1; whole QMAN packets <= 8191 B
    std::vector<uint32_t> deps;
    bool                  explicit_sync_barrier = false;
    bool                  dual_output_mme       = false;
    // internal Delta Re-Vet N-2: cumulative producer signal ordinal within (engine_group, lane_parity).
    uint32_t              prod_signal_ordinal   = 0u;
    uint16_t              prod_sob_slot_idx     = 0u;
    uint16_t              prod_sob_threshold    = 0u;
};

struct ChainedStepBuildConfig {
    // Explicit SCAL-mapped HBM <-> ARC core window (P1-T1-2: NO blind hardcoded default!).
    uint64_t             recipe_base_dev_va    = 0ull; // MUST be set explicitly (256B aligned)
    uint32_t             dynamic_ecb_core_base = 0u;   // MUST be set explicitly (256B aligned)
    ScalArcAddressWindow arc_window{};                 // MUST cover [recipe_base_dev_va, +image_bytes)

    uint8_t  comp_group_index         = 0u;            // 0..15
    uint8_t  cmpt_stream_index        = 0u;            // 0..3
    uint16_t watch_dog_sig_value      = 1u;            // 1..32767
    uint16_t tpc_completions          = kDefaultTpcCompletions;
    uint16_t mme_completions          = kDefaultMmeCompletions;
    uint16_t edma_completions         = kDefaultEdmaCompletions;
    uint32_t ccb_command_alignment    = kCcbAlignBytes; // Power of 2 in [4, 256]

    // P1-T1-1: Default `false` to prevent in-place patch race on single-buffered images.
    // Setting `b2b_exec_with_no_fence = true` REQUIRES `flight_slot_count >= 2` (double-buffered!).
    bool     b2b_exec_with_no_fence   = false;
    uint8_t  flight_slot_count        = 1u;            // 1 (single-buffered) or 2 (double-buffered A/B)
    uint8_t  flight_slot_index        = 0u;            // 0 or 1 (< flight_slot_count)

    bool     emit_update_recipe_base  = true;
    bool     allocate_so_set          = true;
    bool     release_so_set           = true;

    // P2-1: Intel MIT `gaudi2_arc_eng_packets.h:1080-1082` marks `EngCmdStaticDescV2::reserved:3`
    // as "Reserved, unused" (0). Legacy `banz/engine/src/scal_packets.cpp:266` sets `reserved = yield`
    // (producing byte 0x35 on yield=1) for Synapse 1.24.2 static ECB parity; opt in only if a live
    // firmware capture confirms 0x35 is required.
    bool     emit_synapse_1242_static_reserved_bit = false;

    // P1-T1-4 & P1-T1-5: Both MUST be non-zero for fail-closed epoch and ownership validation!
    uint64_t kernel_epoch             = 0ull;          // MUST be > 0 in finalize()
    uint64_t recipe_base_gen          = 1ull;          // MUST be > 0; ownership token for recipe_base[0]
    std::string model_tag;

    // Convenience helper binding a `scal_buffer_get_info` window and image base consistently.
    constexpr void bind_scal_window(uint64_t window_hbm_base,
                                    uint32_t window_arc_core_base,
                                    uint64_t window_bytes,
                                    uint64_t image_offset_in_window = 0ull) noexcept {
        arc_window.hbm_base_va   = window_hbm_base;
        arc_window.arc_core_base = window_arc_core_base;
        arc_window.window_bytes  = window_bytes;
        recipe_base_dev_va       = window_hbm_base + image_offset_in_window;
        dynamic_ecb_core_base    = static_cast<uint32_t>(
            static_cast<uint64_t>(window_arc_core_base) + image_offset_in_window);
    }
};

struct ChainedStepImage {
    bool        valid_flag                 = false;
    std::string model_tag;
    uint32_t    layer_count                = 0u;
    uint32_t    total_ops                  = 0u;
    uint32_t    tpc_ops                    = 0u;
    uint32_t    mme_ops                    = 0u;
    uint32_t    edma_ops                   = 0u;
    uint32_t    mtp_verify_ops             = 0u;

    // Single-doorbell submission metadata
    uint32_t             ccb_submission_count     = 0u; // Always 1 on valid image
    uint16_t             barrier_target_value     = 0u;
    bool                 b2b_exec_with_no_fence   = false;
    uint8_t              flight_slot_count        = 1u;
    uint8_t              flight_slot_index        = 0u;
    bool                 emits_update_recipe_base = false;
    bool                 allocate_so_set          = true;  // Preserved from build config (P1-T1-5)
    bool                 release_so_set           = true;  // Preserved from build config (P1-T1-5)
    uint8_t              comp_group_index         = 0u;
    uint8_t              cmpt_stream_index        = 0u;
    uint16_t             watch_dog_sig_value      = 1u;
    uint32_t             ccb_command_alignment    = kCcbAlignBytes;
    uint64_t             recipe_base_dev_va       = 0ull;
    uint32_t             dynamic_ecb_core_base    = 0u;
    ScalArcAddressWindow arc_window{};
    uint64_t             recipe_base_gen          = 0ull;  // Ownership generation token (P1-T1-5)

    // Anti-stale hot-swap stamping (P1-T1-4)
    uint64_t kernel_epoch               = 0ull;
    uint64_t combined_code_hash         = 0ull;
    uint32_t referenced_kernel_count    = 0u;

    // Static descriptor 13-bit guard statistics (P0-2)
    uint32_t static_desc_cmd_count      = 0u;
    uint32_t static_desc_split_count    = 0u;
    uint32_t max_static_desc_bytes_seen = 0u;

    // Contiguous 256B-aligned layout inside `hbm_image`
    uint32_t dynamic_ecb_offset         = 0u;
    uint32_t dynamic_ecb_size           = 0u;
    uint32_t static_ecb_offset          = 0u;
    uint32_t static_ecb_size            = 0u;
    uint32_t payload_offset             = 0u;
    uint32_t payload_size               = 0u;

    std::array<ChainGroupSlice, 3> groups{}; // [0]=MME, [1]=TPC, [2]=EDMA
    std::vector<uint8_t>           active_engine_groups;
    std::vector<uint8_t>           hbm_image;   // ONE contiguous 256B-aligned persistent HBM image
    std::vector<uint8_t>           ccb_bytes;   // ONE 256B-aligned CCB submission (1 doorbell)
    std::vector<StepPatchSlot>     patch_slots; // Strictly 8B-aligned 64-bit delta patch list
    std::vector<ChainedOpRecord>   op_records;

    [[nodiscard]] bool valid() const noexcept { return valid_flag; }

    [[nodiscard]] std::span<const uint8_t> dynamic_ecb() const noexcept {
        if (!valid_flag ||
            static_cast<uint64_t>(dynamic_ecb_offset) + dynamic_ecb_size > hbm_image.size()) {
            return {};
        }
        return std::span<const uint8_t>(hbm_image.data() + dynamic_ecb_offset, dynamic_ecb_size);
    }

    [[nodiscard]] std::span<const uint8_t> static_ecb() const noexcept {
        if (!valid_flag ||
            static_cast<uint64_t>(static_ecb_offset) + static_ecb_size > hbm_image.size()) {
            return {};
        }
        return std::span<const uint8_t>(hbm_image.data() + static_ecb_offset, static_ecb_size);
    }

    [[nodiscard]] std::span<const uint8_t> payload_blob() const noexcept {
        if (!valid_flag ||
            static_cast<uint64_t>(payload_offset) + payload_size > hbm_image.size()) {
            return {};
        }
        return std::span<const uint8_t>(hbm_image.data() + payload_offset, payload_size);
    }

    // Fail-closed anti-stale hot-swap verification (P1-T1-4).
    // Rejects invalid image, `current_epoch == 0`, epoch mismatch, missing kernel hashes, or hash mismatch.
    [[nodiscard]] bool validate_epoch_and_hashes(uint64_t current_epoch,
                                                 uint64_t current_hash,
                                                 std::string* out_reason = nullptr) const noexcept;

    [[nodiscard]] bool validate_epoch_and_hashes(uint64_t current_epoch,
                                                 const uint64_t* current_kernel_hashes,
                                                 size_t kernel_count,
                                                 std::string* out_reason = nullptr) const noexcept;

    // Builds a steady-state single-doorbell CCB stream preserving `allocate_so_set` & `release_so_set`
    // (P1-T1-5). When `include_recipe_base == false`, requires `expected_recipe_base_gen != 0`,
    // `expected_recipe_base_gen == recipe_base_gen`, and `active_recipe_base_gen == expected_recipe_base_gen`;
    // fails closed on ownership mismatch so `recipe_base[0]` can never be stale!
    [[nodiscard]] bool build_steady_state_ccb(std::vector<uint8_t>& out_ccb,
                                              uint64_t expected_recipe_base_gen,
                                              uint64_t active_recipe_base_gen,
                                              bool include_recipe_base = false,
                                              std::string* out_error = nullptr) const;

    // Helper using `RecipeBaseTracker`: automatically re-emits `UPDATE_RECIPE_BASE_V2` and latches
    // ownership when another recipe changed/invalidated `recipe_base[0]`.
    [[nodiscard]] bool build_ccb_with_tracker(std::vector<uint8_t>& out_ccb,
                                              RecipeBaseTracker& tracker,
                                              bool* out_emitted_recipe_base = nullptr,
                                              std::string* out_error = nullptr) const;
};

// High-level op specs for `ChainedStepBuilder`.
struct ChainedTpcOpSpec {
    int32_t                                    layer_idx             = 0;
    ChainOpKind                                kind                  = ChainOpKind::TPC; // TPC or MTP_VERIFY
    uint8_t                                    lane_id               = 0u;
    uint8_t                                    cpu_index             = ::ge::kCpuIndexAll;
    uint8_t                                    wd_ctxt_id            = kAutoWdCtxtId;
    uint8_t                                    wait_vsob_bitmap      = 0u;
    ::ge::VirtSobIds                           wait_vsob_ids{};
    uint16_t                                   sig_inc_value         = 1u;
    bool                                       switch_bit            = true;
    uint64_t                                   kernel_text_va        = 0ull;
    uint64_t                                   kernel_code_hash      = 0ull; // REQUIRED non-zero (P1-T1-4)!
    bool                                       small_vlm             = false;
    uint32_t                                   grid_size[5]          = {24u, 1u, 1u, 1u, 1u};
    uint32_t                                   box_size[5]           = {1u, 1u, 1u, 1u, 1u};
    bool                                       enable_two_boxes      = false;
    uint8_t                                    two_box_dim_index     = 0u;
    uint8_t                                    two_box_tpc_index     = 0u;
    uint8_t                                    shuffle_index         = 0u;
    uint32_t                                   icache_cmd_flags      = 0u;
    std::vector<::ge::BlockTpcTensor>          tensors;                    // Up to 16 tensor descriptors
    std::vector<std::optional<PatchKind>>      tensor_patch_kinds;
    std::vector<uint32_t>                      tensor_patch_tags;
    std::vector<uint32_t>                      srfs;                       // Up to 32 SRFs
    std::vector<std::pair<uint8_t, PatchKind>> srf64_patches;              // Even srf_lo_idx in {0,2,..,30} ONLY (P2-7)!
    std::vector<uint8_t>                       raw_qman_override;          // Must be valid whole QMAN packets
    std::vector<PendingPatch>                  raw_patches;                // local_byte_offset MUST be 8B aligned
    std::vector<uint32_t>                      deps;
    bool                                       explicit_sync_barrier = false;
};

struct ChainedMmeOpSpec {
    int32_t                                          layer_idx             = 0;
    uint8_t                                          lane_id               = 0u;
    uint8_t                                          cpu_index             = ::ge::kCpuIndexAll;
    uint8_t                                          wd_ctxt_id            = kAutoWdCtxtId;
    uint8_t                                          wait_vsob_bitmap      = 0u;
    ::ge::VirtSobIds                                 wait_vsob_ids{};
    uint16_t                                         sig_inc_value         = 1u;
    bool                                             switch_bit            = true;
    uint64_t                                         addr_a                = 0ull;
    uint64_t                                         addr_b                = 0ull;
    uint64_t                                         addr_cout0            = 0ull;
    uint64_t                                         addr_cout1            = 0ull;
    bool                                             enable_dual_output    = false;
    bool                                             alias_agu_out1        = false; // Gate D2: 0x03FF, NOT 0x63FF!
    bool                                             enable_rmw_bf16_add   = false;
    uint32_t                                         mme_commit_reg        = ::ge::kMmeCommitAllMask;
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> desc_dwords{};
    std::optional<PatchKind>                         patch_a;
    std::optional<PatchKind>                         patch_b;
    std::optional<PatchKind>                         patch_cout0;
    std::optional<PatchKind>                         patch_cout1;
    uint32_t                                         patch_tag             = 0u;
    std::vector<uint8_t>                             raw_qman_override;    // Must be valid whole QMAN packets
    std::vector<PendingPatch>                        raw_patches;          // local_byte_offset MUST be 8B aligned
    std::vector<uint32_t>                            deps;
    bool                                             explicit_sync_barrier = false;
};

struct ChainedEdmaOpSpec {
    int32_t                   layer_idx             = 0;
    uint8_t                   lane_id               = 0u;
    uint8_t                   cpu_index             = ::ge::kCpuIndexAll;
    uint8_t                   wd_ctxt_id            = kAutoWdCtxtId;
    uint8_t                   wait_vsob_bitmap      = 0u;
    ::ge::VirtSobIds          wait_vsob_ids{};
    uint16_t                  sig_inc_value         = 1u;
    bool                      switch_bit            = true;
    ::ge::EdmaWdCtxt          wd_ctxt{};            // Must not have Gaudi-1 bit 3 (0x8); linear must be 0x80000001u
    // Note: Because Intel `sizeof(edma_tensor_t) == 68` (4 mod 8), `dst_tensor.addr_offset` (off 48)
    // and `src_tensor.addr_offset` (off 116) cannot both be 8B-aligned simultaneously inside one
    // `EdmaWdCtxt`. Patching either one alone IS 8B-aligned; requesting both fails closed (use
    // `EdmaWdPatchCtxt` via SCHED_DMA_V2 when both need dynamic patching).
    std::optional<PatchKind>  patch_src_va;
    std::optional<PatchKind>  patch_dst_va;
    uint32_t                  patch_tag             = 0u;
    std::vector<uint8_t>      static_qman_payload;  // Defaults to 8B QMAN NOP w/ SWTC
    std::vector<PendingPatch> raw_patches;          // local_byte_offset MUST be 8B aligned
    std::vector<uint32_t>     deps;
    bool                      explicit_sync_barrier = false;
};

class ChainedStepBuilder {
public:
    explicit ChainedStepBuilder(const ChainedStepBuildConfig& cfg = {});

    void reset(const ChainedStepBuildConfig& cfg);
    void set_kernel_epoch(uint64_t epoch) noexcept { cfg_.kernel_epoch = epoch; }

    // Register extra referenced kernel `.text` buffers or precomputed FNV-1a-64 hashes.
    // Note: each `add_tpc_op` / `add_mtp_verify_op` also requires non-zero `spec.kernel_code_hash`
    // and automatically folds it into `combined_code_hash` (P1-T1-4).
    void register_kernel_text(const uint8_t* text_bytes, size_t len);
    void register_kernel_hash(uint64_t code_hash);

    [[nodiscard]] std::optional<uint32_t> add_tpc_op(const ChainedTpcOpSpec& spec);
    [[nodiscard]] std::optional<uint32_t> add_mtp_verify_op(ChainedTpcOpSpec spec);
    [[nodiscard]] std::optional<uint32_t> add_mme_op(const ChainedMmeOpSpec& spec);
    [[nodiscard]] std::optional<uint32_t> add_edma_op(const ChainedEdmaOpSpec& spec);

    [[nodiscard]] bool finalize(ChainedStepImage& out_image,
                                std::string* out_error = nullptr) const;

    [[nodiscard]] uint32_t op_count() const noexcept { return static_cast<uint32_t>(staged_.size()); }
    [[nodiscard]] bool     has_error() const noexcept { return !last_error_.empty(); }
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

private:
    struct StagedOp {
        uint32_t                  op_index              = 0u;
        int32_t                   layer_idx             = 0;
        ChainOpKind               kind                  = ChainOpKind::TPC;
        uint8_t                   engine_group_type     = ::ge::kScalGroupTpc;
        uint8_t                   lane_id               = 0u;
        uint8_t                   cpu_index             = ::ge::kCpuIndexAll;
        uint8_t                   wd_ctxt_id            = 0u;
        uint16_t                  wd_dccm_offset        = 0u;
        bool                      wd_align_4_mod_8      = false; // True only for EDMA patch_src_va (off 116 -> 0 mod 8)
        uint8_t                   wait_vsob_bitmap      = 0u;
        ::ge::VirtSobIds          wait_vsob_ids{};
        std::vector<uint8_t>      wd_ctxt_bytes;
        std::vector<PendingPatch> wd_patches;
        std::vector<uint8_t>      static_payload;
        std::vector<PendingPatch> payload_patches;
        std::vector<uint32_t>     deps;
        bool                      explicit_sync_barrier = false;
        bool                      dual_output_mme       = false;
        uint32_t                  prod_signal_ordinal   = 0u;
        uint16_t                  prod_sob_slot_idx     = 0u;
        uint16_t                  prod_sob_threshold    = 0u;
    };

    struct SignalOrdinalCursor {
        uint32_t total    = 0u; // Cumulative signal ordinal across rollovers
        uint16_t slot_idx = 0u; // Rollover slot index within lane parity
        uint16_t thresh   = 0u; // Threshold within current slot
    };

    void advance_signal_ordinal(uint8_t group_idx,
                                uint8_t lane_id,
                                uint32_t sig_units,
                                uint32_t& out_ordinal,
                                uint16_t& out_slot_idx,
                                uint16_t& out_thresh) noexcept;

    // P2-4: Rejects back-to-back reuse of explicit slot and advances auto cursor past explicit slots.
    [[nodiscard]] std::optional<uint8_t> alloc_wd_ctxt_id(uint8_t group_idx,
                                                          uint8_t requested) noexcept;

    ChainedStepBuildConfig cfg_{};
    std::vector<StagedOp>  staged_;
    std::vector<uint64_t>  kernel_hashes_;
    uint8_t                auto_wd_cursor_[3]      = {0u, 0u, 0u};
    uint8_t                last_wd_ctxt_id_[3]     = {0xFFu, 0xFFu, 0xFFu};
    SignalOrdinalCursor    signal_cursors_[3][2]{};
    std::string            last_error_;
};

// ============================================================================
// 9. Double-Buffered Flight-Slot Wrapper (P1-T1-1: Race-Free Patching)
// ============================================================================

class DoubleBufferedStepImage {
public:
    static constexpr uint8_t kSlots = 2u; // Matches ge::kAsyncFlightDepth

    // Validates both images are valid, belong to flight_slot 0 and 1, share matching
    // `layer_count`, `kernel_epoch`, and `combined_code_hash`, and occupy strictly disjoint
    // HBM VA and ARC core-address ranges.
    [[nodiscard]] bool init(ChainedStepImage slot0,
                            ChainedStepImage slot1,
                            std::string* out_error = nullptr);

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] bool is_in_flight(uint8_t flight_slot) const noexcept {
        return flight_slot < kSlots && in_flight_[flight_slot];
    }
    [[nodiscard]] uint64_t active_step_id(uint8_t flight_slot) const noexcept {
        return (flight_slot < kSlots) ? step_id_[flight_slot] : 0ull;
    }

    [[nodiscard]] const ChainedStepImage* slot_image(uint8_t flight_slot) const noexcept {
        return (valid_ && flight_slot < kSlots) ? &slots_[flight_slot] : nullptr;
    }

    // Fails closed if `flight_slot` is currently in flight on device (prevents b2b patch race!).
    [[nodiscard]] bool patch_idle_slot(uint8_t flight_slot,
                                       std::span<const StepPatchUpdate> updates,
                                       uint32_t* out_words_patched = nullptr,
                                       std::string* out_error = nullptr) noexcept;

    [[nodiscard]] bool mark_submitted(uint8_t flight_slot, uint64_t step_id) noexcept;
    [[nodiscard]] bool mark_completed(uint8_t flight_slot) noexcept;

private:
    bool             valid_ = false;
    ChainedStepImage slots_[kSlots]{};
    bool             in_flight_[kSlots] = {false, false};
    uint64_t         step_id_[kSlots]   = {0ull, 0ull};
};

// ============================================================================
// 10. Minimal Per-Step Delta Patching & Raw Binary Integrity / DAG Verifiers
// ============================================================================

// Atomically validates all updates first (including 8B alignment, payload-region bounds,
// non-zero unless `allow_zero`, non-empty matches, AND zero duplicate updates hitting the
// same slot [P2-6]), then writes each matched 64-bit LE word via a single aligned 64-bit store
// followed by a release memory fence (P1-T1-1).
[[nodiscard]] bool apply_step_patches(ChainedStepImage& image,
                                      const StepPatchUpdate* updates,
                                      size_t num_updates,
                                      uint32_t* out_words_patched = nullptr,
                                      std::string* out_error = nullptr) noexcept;

[[nodiscard]] bool apply_step_patches(ChainedStepImage& image,
                                      std::span<const StepPatchUpdate> updates,
                                      uint32_t* out_words_patched = nullptr,
                                      std::string* out_error = nullptr) noexcept;

// Zero-copy live overload for an 8B-aligned host-mapped `hbm_shared` BAR/WC buffer.
[[nodiscard]] bool apply_step_patches_to_buffer(const ChainedStepImage& image,
                                                uint8_t* mapped_hbm_base,
                                                size_t mapped_hbm_bytes,
                                                const StepPatchUpdate* updates,
                                                size_t num_updates,
                                                uint32_t* out_words_patched = nullptr,
                                                std::string* out_error = nullptr) noexcept;

[[nodiscard]] std::optional<uint64_t> read_patch_slot_u64(const ChainedStepImage& image,
                                                          size_t slot_index) noexcept;

// Hardened raw binary verifier (P0-2, P1-T1-2, P1-T1-3, P2-3):
//   - Validates `ccb_command_alignment` pow2 in [4, 256] up front (zero div-by-zero)
//   - All offset+size bounds math in 64-bit unsigned arithmetic (zero 32-bit wrap)
//   - Bounds-checks `pos + sizeof(cmd) <= size` BEFORE every `memcpy`
//   - Validates SCAL ARC window mapping covers `hbm_image`
//   - Checks `EngCmdStaticDescV2` size in [1, 8191], `addr_index == 0`, `addr_offset >= payload_offset`,
//     and parses every static chunk as whole valid Gaudi 2 QMAN packets
//   - Checks `EngCmdSchedDma` and `EngCmdSchedDmaV2` size, `addr_index == 0`, `addr_offset >= payload_offset`
//   - Checks every `StepPatchSlot` is 8B-aligned inside `payload_blob`
//   - Verifies exact single-doorbell CCB sequence including `allocate_so_set`/`release_so_set`
[[nodiscard]] bool verify_ecb_image_integrity(const ChainedStepImage& image,
                                              std::string* out_error = nullptr);

[[nodiscard]] DualStreamDagReport verify_dual_stream_dag(const ChainedStepImage& image);

} // namespace banz
