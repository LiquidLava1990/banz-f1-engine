// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Gaudi 2 Silicon-Only Turbo Primitives.
//
// Clean-room Apache-2.0 implementation of 4 Gaudi 2 hardware-only speedups derived
// directly from Intel's MIT-licensed `gaudi2_arc_eng_packets.h` and
// `gaudi2_arc_common_packets.h`:
//   #5 Hardware ARC `conditional_activation` + `expert_mapping_ctxt` MoE Zero-CPU Dispatch
//   #6 Split-Half MME + AVX-512 `FastArShm` Overlapped AllReduce Micro-Pipeline Planner
//   #7 5-EDMA (`SCAL_EDMA_COMPUTE_GROUP`) HBM -> 48 MiB SRAM Ping-Pong Double-Buffer Builder
//   #8 On-the-Fly INT4 Weight Unpack (24 TPCs -> 48 MiB SRAM -> MME) Descriptor & Grid Helper

#pragma once

#include "banz/contracts.hpp"
#include "banz/scal_packets.hpp"
#include "banz/sram_arena.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ge {

// ============================================================================
// Gaudi 2 Hardware ARC / EDMA Constants (MIT gaudi2_arc_{eng,common}_packets.h)
// ============================================================================

inline constexpr uint32_t kWdCtxtCount               = 8u;
inline constexpr uint32_t kExpertMappingCtxtCount    = 2u;
inline constexpr uint32_t kExpertMappingEntryCount   = 32u;
inline constexpr uint32_t kExpertMappingTotalEntries = kExpertMappingCtxtCount * kExpertMappingEntryCount;
inline constexpr uint16_t kInvalidExpertMappingEntry = 0xFFFFu;

inline constexpr uint32_t kEdmaComputeEngines        = 5u; // GAUDI2_MAX_EDMA_COUNT / ENG_EDMA_COMPUTE_COUNT
inline constexpr uint32_t kEdmaMaxDimensions         = 5u;
inline constexpr uint32_t kTpcComputeEngines         = 24u;
inline constexpr uint64_t kSramPingPongBankBytes     = 18ULL * 1024ULL * 1024ULL; // 18 MiB x 2 = 36 MiB inside 48 MiB SRAM

// Virtual SOB bitmap indices (sched_cmpt_sync_scheme_bitmap)
enum VirtSobBitmapBit : uint8_t {
    kVirtSobBitTpc   = 1u << 0,
    kVirtSobBitMme   = 1u << 1,
    kVirtSobBitEdma  = 1u << 2,
    kVirtSobBitRot   = 1u << 3,
    kVirtSobBitDebug = 1u << 4,
};

// SCHED_DMA_V2 dma_type_t (gaudi2_arc_eng_packets.h:1216)
enum SchedDmaV2Type : uint32_t {
    kSchedDmaExpertMappingTable = 0u, // DMA_EXPERT_MAPPING_TABLE
    kSchedDmaHbmTensorAddr      = 1u, // DMA_HBM_TENSOR_ADDR
};

// EDMA operation types (edma_op_type_t, gaudi2_arc_eng_packets.h:639)
enum EdmaOpType : uint32_t {
    kEdmaOpMemsetTensor = 0u,
    kEdmaOpMemsetLinear = 1u,
    kEdmaOpMemcpyTensor = 2u,
    kEdmaOpMemcpyLinear = 3u,
    kEdmaOpTranspose    = 4u,
    kEdmaOpNoWd         = 5u,
};

// EDMA operand types (edma_operand_type_t, gaudi2_arc_eng_packets.h:649)
enum EdmaOperandType : uint32_t {
    kEdmaOperandSrc = 0u,
    kEdmaOperandDst = 1u,
};

// Default EDMA commit register flags for linear / tensor copy with write-completion enabled.
// Ground truth (Gaudi 2 `dma_core_ctx_regs.h:501-532`, `arc_farm_kdma_ctx_masks.h:218`):
//   bit 0:  wr_comp_en
//   bit 31: lin (1 = linear 1D DMA on Gaudi 2; note Gaudi 1 used bit 3 which is undefined on G2!)
inline constexpr uint32_t kEdmaCommitTensorWrCompEn = 0x00000001u;
inline constexpr uint32_t kEdmaCommitLinearWrCompEn = 0x80000001u; // (1u << 31) | (1u << 0)

// Feature gate (internal A P1-6): 5-EDMA SRAM ping-pong remains OFF until a live 2-engine
// silicon gate validates `edma_tensor_t::box_offset` unit semantics (bytes vs elements).
inline constexpr bool kEdmaPingPongSiliconValidated = false;

// Virtual SOB raw packers (exact bit layouts from gaudi2_arc_eng_packets.h:245-346)
constexpr uint16_t pack_tpc_virt_sob(uint8_t sob_offset, uint16_t threshold_div32) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(sob_offset) & 0x1Fu) |
                                 ((threshold_div32 & 0x3FFu) << 5));
}

constexpr uint16_t pack_mme_virt_sob(uint16_t threshold, uint8_t sob_pair_id) noexcept {
    return static_cast<uint16_t>((threshold & 0x1FFFu) |
                                 ((static_cast<uint16_t>(sob_pair_id) & 0x03u) << 13));
}

constexpr uint16_t pack_edma_virt_sob(uint16_t threshold, uint8_t sub_soset_id) noexcept {
    return static_cast<uint16_t>((threshold & 0x7FFFu) |
                                 ((static_cast<uint16_t>(sub_soset_id) & 0x01u) << 15));
}

// ============================================================================
// Packed Hardware ARC Packets & DCCM Contexts (4-byte aligned, bit-exact)
// ============================================================================

#pragma pack(push, 4)

// Exact bit-for-bit layout of `eng_arc_cmd_sched_dma_v2_t` (gaudi2_arc_eng_packets.h:1227-1276)
struct EngCmdSchedDmaV2 {
    uint32_t cmd_type           : 4; // kEcbSchedDmaV2 (4)
    uint32_t yield              : 1; // Yield ARC control to other ECB list
    uint32_t dma_completion     : 3; // Number of DMAs to complete before starting this DMA
    uint32_t addr_index         : 3; // Recipe base register index (0 for clean-device PMMU safety)
    uint32_t size               : 8; // Transfer size in bytes (64B for 32-entry expert table)
    uint32_t dma_type           : 1; // SchedDmaV2Type (0=EXPERT_MAPPING_TABLE, 1=HBM_TENSOR_ADDR)
    uint32_t wait_for_eng       : 1; // 1 = wait for engine signal (e.g. router TPC) before DMA
    uint32_t expert_mapping_idx : 6; // 0..63 index into expert_mapping_ctxt[2 * 32]
    uint32_t reserved           : 2; // Reserved
    uint32_t wd_ctxt_id         : 3; // GC WD context ID (0..7)
    uint32_t addr_offset;            // 32-bit byte offset from recipe_base[addr_index]
};
static_assert(sizeof(EngCmdSchedDmaV2) == 8, "EngCmdSchedDmaV2 must be 8 bytes");
static_assert(std::is_standard_layout_v<EngCmdSchedDmaV2>, "EngCmdSchedDmaV2 must be standard-layout");

// Single 32-entry expert mapping table (64 bytes, one bank of expert_mapping_ctxt)
struct ExpertMappingTable {
    uint16_t entries[kExpertMappingEntryCount];
};
static_assert(sizeof(ExpertMappingTable) == 64, "ExpertMappingTable must be 64 bytes");

// Full 2-bank engine ARC DCCM expert mapping table (64 entries = 128 bytes)
struct ExpertMappingContextPair {
    ExpertMappingTable banks[kExpertMappingCtxtCount];
};
static_assert(sizeof(ExpertMappingContextPair) == 128, "ExpertMappingContextPair must be 128 bytes");

// Exact layout of `edma_tensor_t` (gaudi2_arc_eng_packets.h:665-694)
struct EdmaTensor {
    uint32_t grid_size[kEdmaMaxDimensions]; // DIM0 in bytes, DIM1..4 in elements
    uint32_t box_size[kEdmaMaxDimensions];  // DIM0 in bytes, DIM1..4 in elements
    uint64_t addr_offset;                   // Main tensor address offset
    uint32_t box_offset[kEdmaComputeEngines]; // Per-engine box offset for EDMA0..EDMA4
};
static_assert(sizeof(EdmaTensor) == 68, "EdmaTensor must be 68 bytes");

// Exact layout of `edma_wd_ctxt_t` (gaudi2_arc_eng_packets.h:701-761)
struct EdmaWdCtxt {
    uint32_t dma_commit_reg;
    uint32_t dma_op             : 3; // EdmaOpType
    uint32_t switch_bit         : 1;
    uint32_t shuffle_index      : 3; // 0..4 starting compute EDMA index
    uint32_t use_alternate_addr : 1; // WA SW-138366
    uint32_t dma_operand        : 1; // EdmaOperandType
    uint32_t sig_inc_value      : 16;
    uint32_t virtual_sob_bitmap : 7;
    EdmaTensor dst_tensor;
    EdmaTensor src_tensor;
    VirtSobIds virt_sob_ids;
    uint64_t weight_offset[kEdmaComputeEngines];
};
static_assert(sizeof(EdmaWdCtxt) == 196, "EdmaWdCtxt must be 196 bytes");
static_assert(std::is_standard_layout_v<EdmaWdCtxt>, "EdmaWdCtxt must be standard-layout");

// Exact layout of `edma_wd_patch_ctxts_t` (gaudi2_arc_eng_packets.h:768-770)
struct EdmaWdPatchCtxt {
    uint64_t weight_base_address;
};
static_assert(sizeof(EdmaWdPatchCtxt) == 8, "EdmaWdPatchCtxt must be 8 bytes");

// Exact layout of `edma_wd_ctxts_t` (gaudi2_arc_eng_packets.h:777-789)
struct EdmaWdCtxts {
    EdmaWdCtxt      edma_ctxt[kWdCtxtCount];
    EdmaWdPatchCtxt patch_ctxt[kWdCtxtCount];
    uint16_t        expert_mapping_ctxt[kExpertMappingTotalEntries];
};
static_assert(sizeof(EdmaWdCtxts) == 1760, "EdmaWdCtxts must be 1760 bytes");
static_assert(offsetof(EdmaWdCtxts, expert_mapping_ctxt) == 1632,
              "EdmaWdCtxts::expert_mapping_ctxt DCCM offset mismatch");

// Exact layout of `mme_wd_patch_ctxts_t` & `mme_wd_ctxts_t` (gaudi2_arc_eng_packets.h:608-630)
struct MmeWdPatchCtxt {
    uint64_t weight_base_address;
    uint32_t fp8_bias_value;
};
static_assert(sizeof(MmeWdPatchCtxt) == 12, "MmeWdPatchCtxt must be 12 bytes");

struct MmeWdCtxts {
    MmeWdCtxt      mme_ctxt[kWdCtxtCount];
    MmeWdPatchCtxt patch_ctxt[kWdCtxtCount];
    uint16_t       expert_mapping_ctxt[kExpertMappingTotalEntries];
};
static_assert(sizeof(MmeWdCtxts) == 512, "MmeWdCtxts must be 512 bytes");
static_assert(offsetof(MmeWdCtxts, expert_mapping_ctxt) == 384,
              "MmeWdCtxts::expert_mapping_ctxt DCCM offset mismatch");

// Exact layout of `tpc_wd_patch_ctxts_t` & `tpc_wd_ctxts_t` (gaudi2_arc_eng_packets.h:984-1005)
struct TpcWdPatchCtxt {
    uint64_t weight_base_address;
};
static_assert(sizeof(TpcWdPatchCtxt) == 8, "TpcWdPatchCtxt must be 8 bytes");

struct TpcWdCtxts {
    TpcWdCtxt      tpc_ctxt[kWdCtxtCount];
    TpcWdPatchCtxt patch_ctxt[kWdCtxtCount];
    uint16_t       expert_mapping_ctxt[kExpertMappingTotalEntries];
};
static_assert(sizeof(TpcWdCtxts) == 896, "TpcWdCtxts must be 896 bytes");
static_assert(offsetof(TpcWdCtxts, expert_mapping_ctxt) == 768,
              "TpcWdCtxts::expert_mapping_ctxt DCCM offset mismatch");

#pragma pack(pop)

// ============================================================================
// #5 Hardware ARC `conditional_activation` + `expert_mapping_ctxt` MoE Dispatch
// ============================================================================

struct MoeDispatchExpertOp {
    uint8_t  slot_index         = 0u;    // 0..31 within selected mapping bank
    uint8_t  wd_ctxt_id         = 0u;    // 0..7 engine DCCM WD context slot
    uint16_t wd_ctxt_size_bytes = 0u;    // sizeof(MmeWdCtxt) or sizeof(TpcWdCtxt)
    uint16_t wd_ctxt_dccm_off   = 0u;    // byte offset in engine DCCM wd_ctxts
    uint32_t wd_ctxt_src_off    = 0u;    // recipe_base[addr_index] byte offset of WD context
    uint8_t  wd_ctxt2_id        = 0u;    // optional weight_base_address patch context (0..7)
    uint32_t weight_addr_off    = 0u;    // optional recipe offset of 12B MmeWdPatchCtxt (or 8B TPC/EDMA)
    bool     patch_address      = false; // true = emit DMA_HBM_TENSOR_ADDR + patch_address=1
    bool     yield              = true;  // yield to static ECB after conditional exec
    uint8_t  patch_addr_bytes   = static_cast<uint8_t>(sizeof(MmeWdPatchCtxt)); // 12B default (8B ptr + 4B fp8_bias)
};

// Explicit logical slot -> physical expert ID mapping entry (internal A P1-5).
struct ExpertSlotMapping {
    uint16_t slot               = 0u;                         // 0..31 within mapping bank
    uint16_t physical_expert_id = kInvalidExpertMappingEntry; // 0xFFFF = cold / skipped
};

// Builds 256B-chunk-aligned Gaudi 2 Dynamic ECB lists that DMA a 32-entry uint16_t
// `expert_mapping_ctxt` (0xFFFF for cold experts) into engine ARC DCCM and emit
// conditional `WD_FENCE_AND_EXE` commands so MME/TPC skip cold experts in ~20 ns
// directly on the ARC microcontroller with ZERO host CPU round-trip.
class MoeArcDispatchBuilder {
public:
    // Helper: create a 32-entry mapping table initialized to all cold (0xFFFF).
    static ExpertMappingTable make_cold_table() noexcept;

    // Preferred helper (internal A P1-5): populate a 32-entry mapping table from explicit
    // `(slot, physical_expert_id)` pairs so DMA_HBM_TENSOR_ADDR fetches expert-indexed weights.
    static ExpertMappingTable make_table_from_pairs(const ExpertSlotMapping* mappings,
                                                    size_t count) noexcept;

    // Overload taking parallel `active_slot_ids[i] -> physical_expert_ids[i]` arrays.
    static ExpertMappingTable make_table_from_active(const uint16_t* active_slot_ids,
                                                     const uint16_t* physical_expert_ids,
                                                     size_t count) noexcept;

    // Legacy backward-compatible overload (identity `slot -> slot` mapping ONLY;
    // prefer `make_table_from_pairs` for real physical expert routing!).
    static ExpertMappingTable make_table_from_active(const uint16_t* active_slot_ids,
                                                     size_t count) noexcept;

    // Build a no-op MME WD context that waits on the router TPC virtual SOB (`kVirtSobBitTpc`)
    // before `SCHED_DMA_V2(DMA_EXPERT_MAPPING_TABLE)` executes (internal A P1-5 race guard).
    static MmeWdCtxt make_router_wait_mme_wd_ctxt(uint8_t  tpc_sob_offset,
                                                  uint16_t tpc_threshold_div32) noexcept;

    // Helper: count active (non-0xFFFF) entries in a 32-entry mapping table.
    static uint32_t count_active_experts(const ExpertMappingTable& tbl) noexcept;

    // Start a new Dynamic ECB list (emits EngCmdListSize header).
    void begin(bool topology_start = true);

    // Emit an unconditional `WD_FENCE_AND_EXE` barrier waiting on `kVirtSobBitTpc`
    // via a pre-loaded router-wait WD context before DMAing the expert mapping table.
    void emit_router_vsob_wait(uint8_t barrier_wd_ctxt_id = 0u,
                               uint8_t dma_completion = 0u,
                               bool    yield = false);

    // Emit SCHED_DMA_V2 (DMA_EXPERT_MAPPING_TABLE) to DMA a 32-entry table (64B)
    // from HBM/SRAM into engine ARC DCCM `expert_mapping_ctxt[bank_index * 32]`.
    // Note (internal A P1-5): `emit_moe_layer_dispatch` inserts an explicit preceding
    // `WD_FENCE_AND_EXE` virtual-SOB wait (`kVirtSobBitTpc`) before this DMA so it
    // cannot race the router TPC even if `wait_for_eng` only waits on local engine idle.
    void emit_load_expert_mapping_table(uint8_t  addr_index,
                                        uint32_t table_addr_offset,
                                        uint8_t  bank_index,
                                        bool     wait_for_eng = true,
                                        uint8_t  dma_completion = 0u,
                                        uint8_t  wd_ctxt_id = 0u,
                                        bool     yield = false,
                                        uint8_t  size_bytes = static_cast<uint8_t>(sizeof(ExpertMappingTable)));

    // Emit SCHED_DMA_V2 (DMA_HBM_TENSOR_ADDR) for dynamic expert weight pointer patching.
    // Defaults to 12 bytes (`sizeof(MmeWdPatchCtxt)`) to patch BOTH 8B `weight_base_address`
    // and 4B `fp8_bias_value` (H1 Tier 2 #2). Pass `8u` for TPC/EDMA 8B patch contexts.
    void emit_load_hbm_tensor_addr(uint8_t  addr_index,
                                   uint32_t addr_offset,
                                   uint8_t  wd_ctxt_id,
                                   uint8_t  expert_mapping_idx,
                                   bool     wait_for_eng = false,
                                   uint8_t  dma_completion = 0u,
                                   bool     yield = false,
                                   uint8_t  size_bytes = static_cast<uint8_t>(sizeof(MmeWdPatchCtxt)));

    // Emit standard SCHED_DMA to load an MME/TPC WD context into engine DCCM.
    void emit_sched_dma_wd_ctxt(uint8_t  addr_index,
                                uint32_t addr_offset,
                                uint16_t size_bytes,
                                uint16_t gc_ctxt_offset,
                                bool     yield = false);

    // Emit conditional WD_FENCE_AND_EXE (`conditional_activation = 1`).
    // If `expert_mapping_ctxt[expert_mapping_idx] == 0xFFFF`, engine ARC skips
    // execution on-chip in ~20 ns without dispatching work to MME/TPC.
    void emit_conditional_exec(uint8_t wd_ctxt_id,
                               uint8_t expert_mapping_idx,
                               uint8_t dma_completion = 1u,
                               uint8_t dma2_completion = 0u,
                               uint8_t wd_ctxt2_id = 0u,
                               bool    patch_address = false,
                               bool    patch_address2 = false,
                               bool    signal_arc = false,
                               bool    yield = true);

    // High-level builder: emits optional router virtual-SOB `WD_FENCE_AND_EXE` wait +
    // table load + per-expert conditional dispatch sequence.
    // Automatically inserts chunk-boundary NOPs so no command crosses a 256B DCCM boundary.
    void emit_moe_layer_dispatch(uint8_t  addr_index,
                                 uint32_t mapping_table_offset,
                                 uint8_t  bank_index,
                                 const MoeDispatchExpertOp* ops,
                                 size_t   num_ops,
                                 bool     wait_for_router_eng = true,
                                 uint8_t  router_wait_wd_ctxt_id = 0u);

    // Pad final chunk to 256B multiple and patch EngCmdListSize::list_size.
    void finish_256();

    const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    size_t   size() const noexcept { return buf_.size(); }
    uint32_t num_chunks_256() const noexcept { return static_cast<uint32_t>(buf_.size() / kEcbChunkBytes); }
    bool     is_single_dynamic_chunk() const noexcept { return buf_.size() <= kEcbChunkBytes; }
    uint32_t conditional_exec_count() const noexcept { return cond_exec_count_; }
    bool     has_router_vsob_barrier() const noexcept { return router_barrier_emitted_; }

private:
    void ensure_chunk_fit(size_t cmd_bytes);
    void append_raw(const void* data, size_t len);
    void emit_nop_dwords(uint32_t total_dwords, bool switch_cq = false, bool yield = false);

    std::vector<uint8_t> buf_;
    uint32_t cond_exec_count_ = 0u;
    bool     router_barrier_emitted_ = false;
};

// ============================================================================
// #6 Split-Half MME + AVX-512 `FastArShm` Overlapped Micro-Pipeline Planner
// ============================================================================

enum class PipelineEngine : uint8_t {
    kMme       = 0u,
    kSobSync   = 1u,
    kPdmaRxD2H = 2u,
    kCpuFastAr = 3u,
    kPdmaTxH2D = 4u,
};

enum class PipelineOpKind : uint8_t {
    kMmeHalf0 = 0u,
    kSobSignalHalf0,
    kMmeHalf1,
    kSobSignalHalf1,
    kPdmaD2hHalf0,
    kCpuReduceHalf0,
    kPdmaH2dHalf0,
    kPdmaD2hHalf1,
    kCpuReduceHalf1,
    kPdmaH2dHalf1,
    kSobSignalAllReduceDone,
};

struct SplitHalfSlice {
    uint32_t col_offset    = 0u;
    uint32_t cols          = 0u;
    uint32_t rows          = 0u;
    uint32_t elem_bytes    = sizeof(uint16_t);
    uint64_t bytes         = 0u;
    uint64_t dev_addr      = 0u; // 128B aligned HBM/SRAM address for this half
    uint64_t host_shm_addr = 0u; // 128B aligned PMMU-mapped POSIX SHM address for this half
};

struct PipelineStageOp {
    static constexpr uint32_t kNoDep = 0xFFFFFFFFu;

    uint32_t       stage_id = 0u;
    PipelineOpKind kind     = PipelineOpKind::kMmeHalf0;
    PipelineEngine engine   = PipelineEngine::kMme;
    uint8_t        half_id  = 0u;
    uint32_t       dep0     = kNoDep;
    uint32_t       dep1     = kNoDep;
    uint64_t       bytes    = 0u;
    double         start_us = 0.0;
    double         end_us   = 0.0;
    const char*    label    = "";
};

// Calibrated against Gate 1A live Gaudi 2 receipt (internal A P1-7):
//   - Default 4 KiB PMMU host mappings (`0xfff0_0000..0xfff0_8000`): 11.2 GB/s H2D, 12.0 GB/s D2H.
//   - 2 MiB hugepage PMMU mappings (`MAP_HUGETLB`): use `SplitHalfHardwareModel::hugepage_2m()` (~22 GB/s).
struct SplitHalfHardwareModel {
    double mme_effective_tflops = 180.0;  // Effective BF16 MME throughput (TFLOPS)
    double hbm_effective_gbps   = 2100.0; // Effective HBM2E BW for weight-bound decode (GB/s)
    double pcie_d2h_gbps        = 12.0;   // Gate 1A measured 4 KiB PMMU D2H (vs 22 GB/s w/ 2 MiB hugepages)
    double pcie_h2d_gbps        = 11.2;   // Gate 1A measured 4 KiB PMMU H2D (vs 22 GB/s w/ 2 MiB hugepages)
    double pdma_launch_us       = 1.2;    // Direct-SCAL PDMA doorbell + SOB latency (us)
    double cpu_reduce_gbps      = 160.0;  // L2/L3-hot AVX-512 FastArShmReducer BW (<=512 KiB/rank)
    double shm_barrier_base_us  = 0.6;    // POSIX SHM spin barrier base latency (us)
    double shm_barrier_per_rank_us = 0.20;// Additional barrier cost per TP rank (us)
    double mme_half_launch_us   = 0.8;    // Back-to-back MME half descriptor switch overhead (us)
    double sob_signal_us        = 0.05;   // Hardware SOB increment + monitor trigger (~50 ns)

    static constexpr SplitHalfHardwareModel gate1a_4k_pmmu() noexcept {
        return SplitHalfHardwareModel{};
    }
    static constexpr SplitHalfHardwareModel hugepage_2m() noexcept {
        SplitHalfHardwareModel m{};
        m.pcie_d2h_gbps = 22.0;
        m.pcie_h2d_gbps = 22.0;
        return m;
    }
};

struct SplitHalfConfig {
    uint32_t world_size      = 4u;            // TP2, TP4, or TP8
    uint32_t rows            = 32u;           // R (verify / decode batch rows)
    uint32_t hidden_dim      = 4096u;         // H (output width, BF16)
    uint32_t gemm_k          = 4096u;         // K (reduction dim for O_proj / MoE_down)
    uint32_t elem_bytes      = sizeof(uint16_t);
    uint64_t dev_base_addr   = 0u;            // 128B-aligned device output tensor base
    uint64_t host_shm_base   = 0u;            // 128B-aligned PMMU-mapped SHM base
    double   mme_override_us = 0.0;           // Optional measured MME [R,K]x[K,H] duration (us)
};

struct SplitHalfLatencyEstimate {
    double mme_total_us       = 0.0;
    double serial_d2h_us      = 0.0;
    double serial_reduce_us   = 0.0;
    double serial_h2d_us      = 0.0;
    double serial_ar_us       = 0.0;
    double serial_total_us    = 0.0;
    double pipelined_total_us = 0.0;
    double hidden_ar_us       = 0.0;
    double ar_hidden_fraction = 0.0; // hidden_ar_us / serial_ar_us (~0.40 - 0.50 for TP2/4/8)
};

// Plans a 128B-aligned Split-Half [R, H/2] + [R, H/2] MME + FastArShm micro-pipeline:
//   Half 0 MME -> SOB -> pdma_rx0 D2H + AVX-512 FastArShm overlaps Half 1 MME,
//   then Half 1 D2H + AVX-512 FastArShm overlaps Half 0 pdma_tx0 H2D!
class SplitHalfAllReducePlan {
public:
    static bool build(const SplitHalfConfig& cfg,
                      SplitHalfAllReducePlan& out_plan,
                      const SplitHalfHardwareModel& hw = {}) noexcept;

    bool valid() const noexcept { return valid_; }
    uint32_t world_size() const noexcept { return world_size_; }

    const SplitHalfSlice& half0() const noexcept { return half0_; }
    const SplitHalfSlice& half1() const noexcept { return half1_; }
    const std::vector<PipelineStageOp>& timeline() const noexcept { return timeline_; }
    const SplitHalfLatencyEstimate& estimate() const noexcept { return estimate_; }

    // Emit Direct-SCAL PDMA D2H / H2D batch commands for a chosen half (0 or 1).
    // NOTE (internal A P1-7):
    //   - `half0` and `half1` MUST be separate contiguous [R, H/2] MME output tensors.
    //   - Pass `wait_mme_fence = true` ONLY when a SCAL SO monitor has been programmed to
    //     increment `pdma_rx0`'s `fenceCounterAddress` for `fence_id`; otherwise pass `false`
    //     and chain via completion group to avoid blocking until watchdog!
    bool emit_pdma_d2h_half(CommandStreamBuilder& ccb,
                            uint8_t half_id,
                            bool signal_to_cg,
                            uint32_t pay_addr_or_cg,
                            uint32_t pay_data = 1u,
                            bool wait_mme_fence = true,
                            uint8_t fence_id = static_cast<uint8_t>(kChainFenceId)) const;

    bool emit_pdma_h2d_half(CommandStreamBuilder& ccb,
                            uint8_t half_id,
                            bool signal_to_cg,
                            uint32_t pay_addr_or_cg,
                            uint32_t pay_data = 1u,
                            uint8_t engine_group = kScalGroupPdmaTxData,
                            PdmaReductionOpt reduction = {}) const;

private:
    bool valid_ = false;
    uint32_t world_size_ = 0u;
    SplitHalfSlice half0_{};
    SplitHalfSlice half1_{};
    std::vector<PipelineStageOp> timeline_;
    SplitHalfLatencyEstimate estimate_{};
};

// ============================================================================
// #7 5-EDMA (`SCAL_EDMA_COMPUTE_GROUP`) HBM -> 48 MiB SRAM Ping-Pong Builder
// ============================================================================

struct EdmaPingPongPrefetchSpec {
    uint64_t hbm_src_va         = 0u;    // Source HBM address (weights or paged KV slab)
    uint64_t bytes              = 0u;    // Total linear bytes to prefetch (<= bank_bytes)
    uint8_t  bank_idx           = 0u;    // Target SRAM bank: 0 (Bank A) or 1 (Bank B)
    uint8_t  wd_ctxt_id         = 0u;    // EDMA WD context slot (0..7)
    uint8_t  shuffle_index      = 0u;    // Starting compute EDMA (0..4)
    uint16_t wait_mme_threshold = 0u;    // If >0, wait for MME SOB threshold before overwriting bank
    uint8_t  wait_mme_sob_pair  = 0u;    // MME SOB pair ID (0..3)
    uint16_t sig_inc_value      = 1u;    // Completion increment per EDMA engine
    bool     switch_bit         = true;
};

struct EdmaPagedKvSpec {
    uint64_t hbm_kv_base_va     = 0u;    // Base HBM address of paged INT4 KV pool
    uint32_t block_row_bytes    = 0u;    // DIM0 in bytes per KV block (128B aligned)
    uint32_t num_blocks         = 0u;    // Total KV blocks to stream into SRAM bank
    uint8_t  bank_idx           = 0u;    // Target SRAM bank (0 or 1)
    uint8_t  wd_ctxt_id         = 0u;    // EDMA WD context slot (0..7)
    uint16_t wait_mme_threshold = 0u;    // Optional MME completion dependency
    uint8_t  wait_mme_sob_pair  = 0u;
    uint16_t sig_inc_value      = 1u;
};

// Exact per-engine linear byte-slice layout for EDMA0..EDMA4 (internal A P1-6).
// Guarantees disjoint coverage with `offset[4] + size[4] == total_bytes` (zero overrun into Bank B).
struct EdmaLinearSlicePlan {
    uint64_t total_bytes = 0u;
    uint64_t offset[kEdmaComputeEngines] = {};
    uint64_t size[kEdmaComputeEngines]   = {};
    uint64_t last_box_bytes = 0u; // Exact tail bytes for engine 4
};

// Manages two 18 MiB ping-pong banks inside our SramArena (strictly above
// the 64 KiB SCAL/ARC bottom guard, 128B aligned) and builds exact 5-EDMA
// (`SCAL_EDMA_COMPUTE_GROUP`) work-distribution contexts and 256B Dynamic ECB chunks
// to stream Layer L+1 weights or paged INT4 KV blocks from HBM -> SRAM while MME
// computes Layer L.
// FEATURE FLAG (internal A P1-6): Keep disabled on live Phase 1 serving until
// `kEdmaPingPongSiliconValidated` is verified by a 2-engine silicon gate confirming
// `edma_tensor_t::box_offset` unit semantics.
class EdmaSramPingPong {
public:
    bool init(SramArena& arena, uint64_t bank_bytes = kSramPingPongBankBytes) noexcept;

    bool valid() const noexcept { return valid_; }
    uint64_t bank_bytes() const noexcept { return bank_bytes_; }
    uint64_t bank_addr(uint8_t bank_idx) const noexcept { return bank_addrs_[bank_idx & 1u]; }
    uint64_t bank_a_addr() const noexcept { return bank_addrs_[0]; }
    uint64_t bank_b_addr() const noexcept { return bank_addrs_[1]; }

    uint8_t  active_compute_bank() const noexcept { return active_bank_; }
    uint8_t  prefetch_bank() const noexcept { return static_cast<uint8_t>(1u - active_bank_); }
    uint64_t active_compute_addr() const noexcept { return bank_addrs_[active_bank_]; }
    uint64_t prefetch_addr() const noexcept { return bank_addrs_[1u - active_bank_]; }

    void swap_banks() noexcept { active_bank_ = static_cast<uint8_t>(1u - active_bank_); }

    // Build a 5-EDMA linear HBM -> SRAM WD context (splits transfer across EDMA0..EDMA4).
    // Strictly guarantees `box_offset[e] + box_size[0] <= spec.bytes` for every engine `e`
    // (zero bytes overrun past Bank A into Bank B!) and optionally writes the exact disjoint
    // per-engine `last_box` slice table into `out_slices`.
    bool build_linear_prefetch_ctxt(const EdmaPingPongPrefetchSpec& spec,
                                    EdmaWdCtxt& out_ctxt,
                                    EdmaLinearSlicePlan* out_slices = nullptr) const noexcept;

    // Build a 5-EDMA 2D tensor HBM -> SRAM WD context for paged INT4 KV blocks.
    // Note: splits along DIM1 (blocks); verify `box_offset` unit semantics on silicon before enabling!
    bool build_paged_kv_prefetch_ctxt(const EdmaPagedKvSpec& spec,
                                      EdmaWdCtxt& out_ctxt) const noexcept;

    // Build a 256B-aligned Dynamic ECB chunk that DMAs `EdmaWdCtxt` into EDMA ARC DCCM
    // and fires `WD_FENCE_AND_EXE` across all 5 compute EDMAs.
    static std::vector<uint8_t> build_prefetch_ecb(uint8_t  addr_index,
                                                   uint32_t edma_wd_ctxt_src_offset,
                                                   uint8_t  wd_ctxt_id,
                                                   bool     topology_start = false,
                                                   bool     yield = true);

    // Append concurrent Layer L+1 EDMA prefetch + Layer L MME compute dispatches
    // to a Compute Scheduler CCB stream.
    // Sets `single_dynamic_chunk = 1` ONLY when the corresponding dynamic ECB list is <= 256 B
    // (internal A P1-5: prevents silent truncation of multi-chunk MoE lists).
    static void emit_layer_overlap_dispatch(CommandStreamBuilder& ccb,
                                            uint32_t edma_dyn_ecb_core_addr,
                                            uint16_t edma_static_ecb_chunks,
                                            uint32_t mme_dyn_ecb_core_addr,
                                            uint16_t mme_static_ecb_chunks,
                                            uint32_t edma_dyn_ecb_bytes = kEcbChunkBytes,
                                            uint32_t mme_dyn_ecb_bytes  = kEcbChunkBytes);

private:
    bool     valid_ = false;
    uint64_t bank_bytes_ = 0u;
    uint64_t bank_addrs_[2] = {0u, 0u};
    uint8_t  active_bank_ = 0u;
};

// ============================================================================
// #8 On-the-Fly INT4 Weight Unpack (24 TPCs -> 48 MiB SRAM -> MME) Host Helper
// ============================================================================

struct Int4WeightUnpackSramParams {
    uint64_t hbm_packed_w_va   = 0u;   // [K/2, N] uint8 packed INT4 weights in HBM
    uint64_t hbm_scales_va     = 0u;   // [K/group_size, N] float32 symmetric per-group scales
    uint64_t sram_out_bf16_va  = 0u;   // [K, N] bfloat16 destination tile in 48 MiB SRAM (128B aligned)
    uint32_t k_dim             = 0u;   // K (must be a multiple of 256)
    uint32_t n_dim             = 0u;   // N (number of weight columns/rows in tile)
    uint32_t group_size        = 128u; // 128 or 256 elements per FP32 scale
};

struct Int4WeightUnpackPlan {
    BlockTpcTensor in_packed_desc{};
    BlockTpcTensor in_scales_desc{};
    BlockTpcTensor out_sram_desc{};
    std::array<uint32_t, 3> srfs{}; // {num_tiles_k, n_dim, group_shift}
    uint32_t grid_size[5] = {1u, 1u, 1u, 1u, 1u};
    uint32_t box_size[5]  = {1u, 1u, 1u, 1u, 1u};
};

// Builds streaming `l0cd=1` HBM input descriptors, SRAM output descriptor, SRFs,
// and 24-TPC work-distribution grid for `banz_int4_weight_unpack_sram.c`.
bool build_int4_weight_unpack_sram_plan(const Int4WeightUnpackSramParams& params,
                                        Int4WeightUnpackPlan& out_plan) noexcept;

} // namespace ge
