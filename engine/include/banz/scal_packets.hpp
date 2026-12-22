// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ge {

// Clean-room bit-exact Gaudi 2 Compute Scheduler ARC + Engine ARC + QMAN packet definitions
// derived directly from Intel's MIT-licensed `gaudi2_arc_sched_packets.h`,
// `gaudi2_arc_eng_packets.h`, `gaudi2_packets.h`, and `tpc_*_regs.h`.
// Used by Banz F1 Direct-SCAL to emit raw Host-ECB/CCB commands with ZERO `synLaunch`.

enum SchedComputeOpcode : uint32_t {
    kOpFenceWait                = 0u,
    kOpLbwWrite                 = 1u,
    kOpLbwBurstWrite            = 2u,
    kOpDispatchBarrier          = 3u,
    kOpFenceIncImmediate        = 4u,
    kOpNop                      = 5u,
    kOpAllocBarrierV2           = 6u,
    kOpDispatchComputeEcbListV3 = 7u,
    kOpPdmaBatchTransfer        = 8u,
    kOpUpdateRecipeBaseV2       = 9u,
    kOpWaitForExtSignal         = 10u,
};

enum ScalComputeGroupId : uint8_t {
    kScalGroupMme        = 0u,
    kScalGroupTpc        = 1u,
    kScalGroupEdma       = 2u,
    kScalGroupRtr        = 3u,
    kScalGroupPdmaTxCmd  = 4u,
    kScalGroupPdmaTxData = 5u,
    kScalGroupPdmaRx     = 6u,
};

enum SchedPdmaDir : uint32_t {
    kPdmaDev2Host = 0u,
    kPdmaHost2Dev = 1u,
    kPdmaDev2Dev  = 2u,
};

enum EngEcbCmdType : uint32_t {
    kEcbListSize       = 0u,
    kEcbNop            = 1u,
    kEcbWdFenceAndExec = 2u,
    kEcbSchedDma       = 3u,
    kEcbSchedDmaV2     = 4u,
    kEcbStaticDescV2   = 5u,
    kEcbSfg            = 6u,
    kEcbResetSoset     = 7u,
};

enum QmanPacketId : uint32_t {
    kQmanWreg32   = 0x1u,
    kQmanWregBulk = 0x2u,
    kQmanMsgLong  = 0x3u,
    kQmanMsgShort = 0x4u,
    kQmanFence    = 0x8u,
    kQmanNop      = 0xAu,
};

enum TpcTensorDataType : uint32_t {
    kTpcDtInt8    = 0u,
    kTpcDtInt16   = 1u,
    kTpcDtInt32   = 2u,
    kTpcDtUint8   = 3u,
    kTpcDtUint16  = 4u,
    kTpcDtUint32  = 5u,
    kTpcDtBf16    = 6u,
    kTpcDtFp32    = 7u,
    kTpcDtFp16    = 8u,
    kTpcDtFp8_152 = 9u,
    kTpcDtFp8_143 = 10u,
};

inline constexpr uint32_t kCcbAlignBytes         = 256u;
inline constexpr uint32_t kEcbChunkBytes         = 256u;
inline constexpr uint32_t kMaxEngStaticDescBytes = 8191u;       // EngCmdStaticDescV2::size is 13 bits
inline constexpr uint32_t kMaxEngEcbListBytes    = 0x00FFFF00u; // 24-bit list_size, 256B aligned
inline constexpr uint32_t kChainFenceId          = 63u;
inline constexpr uint8_t  kCpuIndexAll           = 0xFEu;
inline constexpr uint8_t  kCpuIndexInvalid       = 0xFFu;

// Lower 16-bit QMAN register offsets (verified from Gaudi 2 ASIC reg headers).
inline constexpr uint16_t kRegMmeCtrlLoCmd       = 0xB004u; // MME_CTRL_LO_CMD commit register
inline constexpr uint16_t kRegMmeBaseAddrCout1Lo = 0xB008u; // 182 DW = 91 QW WREG_BULK
inline constexpr uint16_t kRegTpcTensor0Base     = 0xB5DCu; // 16 x 80B (10 QW each)
inline constexpr uint16_t kRegTpcSyncObjMessage  = 0xBADCu; // QM_SYNC_OBJECT_MESSAGE (0x80000001)
inline constexpr uint16_t kRegTpcSyncObjAddr     = 0xBAE0u; // QM_SYNC_OBJECT_ADDR
inline constexpr uint16_t kRegTpcNonTensorBase   = 0xBAE4u; // 53 DW (26 QW + 1 WREG_32 @ 0xBBB4)
inline constexpr uint16_t kRegTpcNonTensorLast   = 0xBBB4u;
inline constexpr uint16_t kRegTpcCmd             = 0xBD94u; // icache/dcache/lcache/tcache invalidate + prefetch
inline constexpr uint16_t kRegTpcExecute         = 0xBD98u; // TPC_EXECUTE (bit 0 = launch)
inline constexpr uint16_t kRegTpcIcacheBaseLo    = 0xBDA0u; // ICACHE_BASE_ADDERESS_LOW (unsecured, gaudi2_security.c:1559)
inline constexpr uint16_t kRegTpcIcacheBaseHi    = 0xBDA4u; // ICACHE_BASE_ADDERESS_HIGH (unsecured, gaudi2_security.c:1560)
inline constexpr uint32_t kTpcCmdIcachePref64Kb  = 0x10u;   // TPC_CMD bit 4: ICACHE_PREFETCH_64KB
inline constexpr uint32_t kTpcCmdIcachePref32Kb  = 0x20u;   // TPC_CMD bit 5: ICACHE_PREFETCH_32KB
inline constexpr uint32_t kMmeCommitAllMask      = 0x000003FFu; // AGU_IN[4:0]|EU|AP|AGU_COUT[8:7]|COPY_AND_INC

#pragma pack(push, 4)

struct SchedCmdNop {
    uint32_t opcode : 5;
    uint32_t padding_count : 27;
};
static_assert(sizeof(SchedCmdNop) == 4, "SchedCmdNop must be 4 bytes");

struct SchedCmdFenceWait {
    uint32_t opcode : 5;
    uint32_t fence_id : 6;
    uint32_t rsvd0 : 1;
    uint32_t target : 6;
    uint32_t reserved : 14;
};
static_assert(sizeof(SchedCmdFenceWait) == 4, "SchedCmdFenceWait must be 4 bytes");

struct SchedCmdLbwWrite {
    uint32_t opcode : 5;   // kOpLbwWrite (1)
    uint32_t fence : 1;    // 1 = wait on scheduler fence_id before write
    uint32_t fence_id : 6;
    uint32_t target : 6;
    uint32_t reserved : 14;
    uint32_t dst_addr;     // 32-bit LBU address (0xFxxxxxxx)
    uint32_t src_data;
};
static_assert(sizeof(SchedCmdLbwWrite) == 12, "SchedCmdLbwWrite must be 12 bytes");

struct SchedMonExpFenceUpdate {
    uint32_t opcode : 2;
    uint32_t fence_id : 6;
    uint32_t reserved : 24;
};
static_assert(sizeof(SchedMonExpFenceUpdate) == 4, "SchedMonExpFenceUpdate must be 4 bytes");

struct SchedCmdAllocBarrierV2 {
    uint32_t opcode : 5;                // kOpAllocBarrierV2 (6)
    uint32_t comp_group_index : 4;      // cg_info.index_in_scheduler
    uint32_t target_value : 14;         // SOB target increment
    uint32_t rel_so_set : 1;            // 1 = release SO set after barrier
    uint32_t allocate_so_set : 1;       // 1 = allocate SO set
    uint32_t b2b_exec_with_no_fence : 1;
    uint32_t reserved : 2;
    uint32_t num_engine_group_type : 4; // 1..4
    uint8_t  engine_group_type[4];
    uint32_t watch_dog_sig_value : 15;
    uint32_t reserved2 : 17;
};
static_assert(sizeof(SchedCmdAllocBarrierV2) == 12, "AllocBarrierV2 must be 12 bytes");

struct SchedCmdDispatchBarrier {
    uint32_t opcode : 5;                // kOpDispatchBarrier (3)
    uint32_t watch_dog_sig_value : 15;
    uint32_t reserved : 4;
    uint32_t num_engine_group_type : 8; // 1..4
    uint8_t  engine_group_type[4];
};
static_assert(sizeof(SchedCmdDispatchBarrier) == 8, "DispatchBarrier must be 8 bytes");

struct SchedCmdUpdateRecipeBaseV2Hdr {
    uint32_t opcode : 5;                // kOpUpdateRecipeBaseV2 (9)
    uint32_t num_recipe_addrs : 3;      // 1..4
    uint32_t num_engine_group_type : 8; // 1..4
    uint16_t recipe_base_index0 : 4;    // MUST be 0 on clean device (avoids PMMU fault!)
    uint16_t recipe_base_index1 : 4;
    uint16_t recipe_base_index2 : 4;
    uint16_t recipe_base_index3 : 4;
    uint8_t  engine_group_type[4];
};
static_assert(sizeof(SchedCmdUpdateRecipeBaseV2Hdr) == 8, "UpdateRecipeBaseV2Hdr must be 8 bytes");

struct SchedCmdDispatchComputeEcbV3 {
    uint32_t opcode : 5;                // kOpDispatchComputeEcbListV3 (7)
    uint32_t reserved0 : 2;
    uint32_t cmpt_stream_index : 2;
    uint32_t use_gc_nop : 1;
    uint32_t engine_group_type : 4;
    uint32_t single_static_chunk : 1;
    uint32_t single_dynamic_chunk : 1;
    uint32_t reserved1 : 16;
    uint32_t static_ecb_list_offset : 16;
    uint32_t static_ecb_list_eng_offset : 16;
    uint32_t reserved2 : 8;
    uint32_t dynamic_ecb_list_addr_256 : 24;
};
static_assert(sizeof(SchedCmdDispatchComputeEcbV3) == 12, "DispatchComputeEcbV3 must be 12 bytes");

struct SchedPdmaTransferParams {
    uint32_t transfer_size;
    uint64_t src_addr;
    uint64_t dst_addr;
};
static_assert(sizeof(SchedPdmaTransferParams) == 20, "SchedPdmaTransferParams must be 20 bytes");

struct SchedCmdPdmaBatchTransferHdr {
    uint32_t opcode : 5;                // kOpPdmaBatchTransfer (8)
    uint32_t engine_group_type : 4;
    uint32_t watch_dog_sig_value : 1;
    uint32_t signal_to_cg : 1;
    uint32_t rsvd0 : 21;

    uint32_t workload_type : 4;         // eng_pdma_arc_cmd_t (0 = with frag, 1 = no frag)
    uint32_t stream_ctxt_id : 8;        // [1:0] = SchedPdmaDir
    uint32_t api_id : 5;
    uint32_t has_payload : 1;
    uint32_t batch_count : 3;           // 1..4
    uint32_t memset : 1;
    uint32_t reduction_ind : 1;
    uint32_t reduction_op : 2;
    uint32_t reduction_dtype : 4;
    uint32_t rsvd1 : 3;

    uint32_t pay_data;
    uint32_t pay_addr;                  // When signal_to_cg==1, 4-bit CG index in scheduler
};
static_assert(sizeof(SchedCmdPdmaBatchTransferHdr) == 16, "PdmaBatchTransferHdr must be 16 bytes");

// ---- Engine ARC ECB Commands (gaudi2_arc_eng_packets.h) ----

struct EngCmdListSize {
    uint32_t cmd_type : 4;       // kEcbListSize (0)
    uint32_t yield : 1;
    uint32_t topology_start : 1;
    uint32_t reserved : 2;
    uint32_t list_size : 24;     // bytes incl. header
};
static_assert(sizeof(EngCmdListSize) == 4, "EngCmdListSize must be 4 bytes");

struct EngCmdNop {
    uint32_t cmd_type : 4;       // kEcbNop (1)
    uint32_t yield : 1;
    uint32_t dma_completion : 3;
    uint32_t switch_cq : 1;
    uint32_t padding : 23;       // DWORDS after this header
};
static_assert(sizeof(EngCmdNop) == 4, "EngCmdNop must be 4 bytes");

struct EngCmdStaticDescV2 {
    uint32_t cmd_type : 4;       // kEcbStaticDescV2 (5)
    uint32_t yield : 1;
    uint32_t reserved : 3;
    uint32_t cpu_index : 8;      // kCpuIndexAll (0xFE) or 0..N-1
    uint32_t size : 13;          // bytes
    uint32_t addr_index : 3;     // recipe base reg index (0..6)
    uint32_t addr_offset;        // byte offset from recipe_base[addr_index]
};
static_assert(sizeof(EngCmdStaticDescV2) == 8, "EngCmdStaticDescV2 must be 8 bytes");

struct EngCmdSfg {
    uint32_t cmd_type : 4;       // kEcbSfg (6)
    uint32_t yield : 1;
    uint32_t switch_cq : 1;
    uint32_t reserved : 11;
    uint32_t sob_inc_value : 15;
};
static_assert(sizeof(EngCmdSfg) == 4, "EngCmdSfg must be 4 bytes");

struct EngCmdSchedDma {
    uint32_t cmd_type : 4;       // kEcbSchedDma (3)
    uint32_t yield : 1;
    uint32_t addr_index : 3;     // recipe base reg index
    uint32_t size : 10;          // bytes
    uint32_t gc_ctxt_offset : 14;// byte offset in engine DCCM wd_ctxts
    uint32_t addr_offset;        // byte offset from recipe_base[addr_index]
};
static_assert(sizeof(EngCmdSchedDma) == 8, "EngCmdSchedDma must be 8 bytes");

struct EngCmdWdFenceAndExec {
    uint32_t cmd_type : 4;       // kEcbWdFenceAndExec (2)
    uint32_t yield : 1;
    uint32_t dma_completion : 3;
    uint32_t dma2_completion : 3;
    uint32_t wd_ctxt_id : 3;
    uint32_t wd_ctxt2_id : 3;
    uint32_t patch_address : 1;
    uint32_t signal_arc : 1;
    uint32_t expert_mapping_idx : 6;
    uint32_t conditional_activation : 1;
    uint32_t patch_address2 : 1;
    uint32_t reserved : 5;
};
static_assert(sizeof(EngCmdWdFenceAndExec) == 4, "EngCmdWdFenceAndExec must be 4 bytes");

struct VirtSobIds {
    uint16_t tpc_raw;
    uint16_t mme_raw;
    uint16_t edma_raw;
    uint16_t rot_raw;
    uint32_t dbg_raw;
};
static_assert(sizeof(VirtSobIds) == 12, "VirtSobIds must be 12 bytes");

struct TpcWdCtxt {
    uint32_t base_cord[5];
    uint32_t grid_size[5];
    uint32_t box_size[5];
    uint8_t  shuffle_index;
    uint8_t  switch_bit : 1;
    uint8_t  reserved0 : 3;
    uint8_t  enable_two_boxes : 1;
    uint8_t  two_box_dim_index : 3;
    uint8_t  virtual_sob_bitmap;
    uint8_t  two_box_tpc_index;
    uint16_t tensor_id : 4;
    uint16_t tensor_id2 : 4;
    uint16_t reserved1 : 8;
    uint16_t sig_inc_value;
    VirtSobIds virt_sob_ids;
    uint64_t weight_offset;
};
static_assert(sizeof(TpcWdCtxt) == 88, "TpcWdCtxt must be 88 bytes");

struct MmeWdCtxt {
    uint32_t mme_commit_reg;
    uint32_t switch_bit : 1;
    uint32_t mme_operand : 2;
    uint32_t reserved : 5;
    uint32_t sig_inc_value : 16;
    uint32_t virtual_sob_bitmap : 8;
    VirtSobIds virt_sob_ids;
    uint64_t weight_offset[2]; // GAUDI2_MAX_MME_COUNT = 2
};
static_assert(sizeof(MmeWdCtxt) == 36, "MmeWdCtxt must be 36 bytes");

// ---- QMAN Hardware Packets (gaudi2_packets.h) ----

struct QmanPacketWreg32 {
    uint32_t value;
    uint32_t pred : 5;
    uint32_t reg : 1;
    uint32_t rsvd0 : 2;
    uint32_t reg_offset : 16;
    uint32_t opcode : 5;         // kQmanWreg32 (1)
    uint32_t eng_barrier : 1;
    uint32_t swtc : 1;
    uint32_t msg_barrier : 1;
};
static_assert(sizeof(QmanPacketWreg32) == 8, "QmanPacketWreg32 must be 8 bytes");

struct QmanPacketWregBulkHdr {
    uint32_t size64 : 16;        // number of 64-bit qwords following header
    uint32_t rsvd0 : 16;
    uint32_t pred : 5;
    uint32_t rsvd1 : 3;
    uint32_t reg_offset : 16;
    uint32_t opcode : 5;         // kQmanWregBulk (2)
    uint32_t eng_barrier : 1;
    uint32_t swtc : 1;
    uint32_t msg_barrier : 1;
};
static_assert(sizeof(QmanPacketWregBulkHdr) == 8, "QmanPacketWregBulkHdr must be 8 bytes");

struct QmanPacketMsgLong {
    uint32_t value;
    uint32_t pred : 5;
    uint32_t rsvd0 : 11;
    uint32_t weakly_ordered : 1;
    uint32_t no_snoop : 1;
    uint32_t rsvd1 : 2;
    uint32_t op : 2;             // 0 = write value, 1 = write timestamp
    uint32_t rsvd2 : 2;
    uint32_t opcode : 5;         // kQmanMsgLong (3)
    uint32_t eng_barrier : 1;
    uint32_t swtc : 1;
    uint32_t msg_barrier : 1;
    uint64_t addr;
};
static_assert(sizeof(QmanPacketMsgLong) == 16, "QmanPacketMsgLong must be 16 bytes");

struct QmanPacketFence {
    uint32_t dec_val : 4;
    uint32_t rsvd0 : 12;
    uint32_t target_val : 8;
    uint32_t rsvd1 : 6;
    uint32_t id : 2;             // QMAN fence counter ID 0..3
    uint32_t pred : 5;
    uint32_t rsvd2 : 19;
    uint32_t opcode : 5;         // kQmanFence (8)
    uint32_t eng_barrier : 1;
    uint32_t swtc : 1;
    uint32_t msg_barrier : 1;
};
static_assert(sizeof(QmanPacketFence) == 8, "QmanPacketFence must be 8 bytes");

struct QmanPacketNop {
    uint32_t reserved;
    uint32_t rsvd0 : 24;
    uint32_t opcode : 5;         // kQmanNop (0xA)
    uint32_t eng_barrier : 1;
    uint32_t swtc : 1;
    uint32_t msg_barrier : 1;
};
static_assert(sizeof(QmanPacketNop) == 8, "QmanPacketNop must be 8 bytes");

// ---- Gaudi 2 TPC Tensor & Non-Tensor Descriptors ----

struct BlockTpcTensor {
    uint32_t base_addr_low;
    uint32_t base_addr_high;
    uint32_t padding_value;
    uint32_t tensor_config;
    uint32_t dim_0_size;
    uint32_t dim_0_stride;
    uint32_t dim_1_size;
    uint32_t dim_1_stride;
    uint32_t dim_2_size;
    uint32_t dim_2_stride;
    uint32_t dim_3_size;
    uint32_t dim_3_stride;
    uint32_t dim_4_size;
    uint32_t dim_4_stride;
    uint32_t pref_stride;
    uint32_t dim_0_size_stride_high;
    uint32_t dim_1_size_stride_high;
    uint32_t dim_2_size_stride_high;
    uint32_t dim_3_size_stride_high;
    uint32_t dim_4_size_stride_high;
};
static_assert(sizeof(BlockTpcTensor) == 80, "BlockTpcTensor must be 80 bytes");

struct BlockTpcNonTensorDesc {
    uint32_t kernel_base_address_low;
    uint32_t kernel_base_address_high;
    uint32_t tid_base_dim_0;
    uint32_t tid_size_dim_0;
    uint32_t tid_base_dim_1;
    uint32_t tid_size_dim_1;
    uint32_t tid_base_dim_2;
    uint32_t tid_size_dim_2;
    uint32_t tid_base_dim_3;
    uint32_t tid_size_dim_3;
    uint32_t tid_base_dim_4;
    uint32_t tid_size_dim_4;
    // Gaudi 2 QM_KERNEL_CONFIG (TPC_IO_REG_SPACE_GEN6.h:4492-4503):
    //   [0]     small_vlm (0 = 80 KiB VLM, 1 = 16 KiB VLM when SFU/LUT used)
    //   [1]     aso_evict_l0 (1)
    //   [7:2]   num_valid_srfs (0..32)
    //   [15:8]  rd_rate_limit_rst_token (default 0x20)
    //   [23:16] wr_rate_limit_rst_token (default 0x20; raised from throttled 0x06)
    //   [24]    irf_32bit_compatibility (1)
    // Formula: (small_vlm ? 1u : 0u) | (1u<<1) | (n<<2) | (rd_rl<<8) | (wr_rl<<16) | (1u<<24)
    // Default (small_vlm=0, rd_rl=0x20, wr_rl=0x20): 0x01202002u | (num_valid_srfs << 2)
    uint32_t kernel_config;
    uint32_t kernel_id;
    uint32_t power_loop;
    uint32_t srf[32];
    uint32_t kernel_id_inc;
    uint32_t tid_base_size_high[5];
};
static_assert(sizeof(BlockTpcNonTensorDesc) == 212, "BlockTpcNonTensorDesc must be 212 bytes");

#pragma pack(pop)

// Helper to construct a 1D/2D Gaudi 2 BlockTpcTensor descriptor.
BlockTpcTensor make_tpc_tensor_2d(uint64_t dev_va,
                                  TpcTensorDataType dt,
                                  uint32_t dim0_size,
                                  uint32_t dim1_size,
                                  bool bypass_l0_cache = false) noexcept;

// Default TPC rate-limit reset tokens (H1 Tier 1 #3: raise WR from 0x06 to 0x20).
inline constexpr uint8_t kTpcDefaultRdRateLimitRstToken = 0x20u;
inline constexpr uint8_t kTpcDefaultWrRateLimitRstToken = 0x20u;

// Helper to construct a Gaudi 2 BlockTpcNonTensorDesc descriptor for a `.text` ELF VA.
BlockTpcNonTensorDesc make_tpc_non_tensor_desc(
    uint64_t kernel_text_va,
    const uint32_t* srfs,
    uint32_t num_srfs,
    bool small_vlm = false,
    uint8_t wr_rate_limit_rst_token = kTpcDefaultWrRateLimitRstToken,
    uint8_t rd_rate_limit_rst_token = kTpcDefaultRdRateLimitRstToken) noexcept;

// Optional hardware PDMA H2D in-flight reduction configuration (Silicon Win #13 / P1-7).
// Note: PDMA reduction is valid ONLY for H2D (`kPdmaHost2Dev`). Intel HCL uses `has_payload=1`
// with SOB addressing (unproven with `signal_to_cg=1` on `pdma_tx0`).
struct PdmaReductionOpt {
    bool    enabled         = false;
    uint8_t reduction_op    = 0u; // 0 = ADD (gaudi2/types.h)
    uint8_t reduction_dtype = 0u; // 0x6 = BF16, 0xD = BF16->FP32 cast-up
};

// Builds a 256-byte-aligned Gaudi 2 Compute Scheduler CCB / Host-ECB stream.
// Automatically inserts SCHED NOP padding whenever a command would straddle a
// `cmd_align` FW buffer boundary (`scal.h` `scal_stream_info_t::command_alignment`).
class CommandStreamBuilder {
public:
    void clear() noexcept {
        buf_.clear();
        error_ = false;
    }

    void set_command_alignment(uint32_t cmd_align) noexcept {
        if (cmd_align >= 4u && (cmd_align & (cmd_align - 1u)) == 0u) {
            cmd_align_ = cmd_align;
        }
    }
    uint32_t command_alignment() const noexcept { return cmd_align_; }
    bool     has_error() const noexcept { return error_; }

    // Emits UPDATE_RECIPE_BASE_V2 setting recipe_base[0..2] = base_addr.
    void emit_update_recipe_base0(uint64_t base_addr, const uint8_t* eng_groups, uint8_t num_groups);

    // Emits UPDATE_RECIPE_BASE_V2 setting recipe_base[0] = base0, recipe_base[1] = base1,
    // and recipe_base[2] = base0 (binds an HBM-only dynamic QMAN buffer on addr_index=1;
    // base0 and base1 must share hi32 because Gaudi 2 MME ARC tracks one CQ_PTR_HI_4 shadow).
    void emit_update_recipe_base_pair(uint64_t base0,
                                      uint64_t base1,
                                      const uint8_t* eng_groups,
                                      uint8_t num_groups);
    void emit_update_recipe_base_pair(uint64_t base0, uint64_t base1, uint8_t eng_group) {
        emit_update_recipe_base_pair(base0, base1, &eng_group, 1u);
    }

    // Emits ALLOC_BARRIER_V2 for a completion group & engine group list.
    void emit_alloc_barrier_v2(uint8_t cg_index,
                               uint16_t target_value,
                               const uint8_t* eng_groups,
                               uint8_t num_groups,
                               bool alloc_so_set = true,
                               bool rel_so_set = true,
                               uint16_t watch_dog_sig_value = 1u,
                               bool b2b_exec_with_no_fence = false);

    // Emits DISPATCH_COMPUTE_ECB_LIST_V3 for an engine group (MME or TPC).
    void emit_dispatch_ecb_v3(uint8_t engine_group_type,
                              uint32_t dynamic_ecb_core_addr,
                              uint16_t static_ecb_offset_chunks,
                              bool single_static,
                              bool single_dynamic,
                              uint16_t static_ecb_eng_offset_chunks = 0u);

    // Emits DISPATCH_BARRIER for an engine group list (signals completion group).
    void emit_dispatch_barrier(const uint8_t* eng_groups, uint8_t num_groups);

    // Emits SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER (1..4 transfers).
    void emit_pdma_batch(uint8_t engine_group_type,
                         SchedPdmaDir dir,
                         const SchedPdmaTransferParams* xfers,
                         uint8_t count,
                         bool signal_to_cg,
                         uint32_t pay_addr_or_cg,
                         uint32_t pay_data,
                         uint8_t workload_type = 1u,
                         PdmaReductionOpt reduction = {});

    // Emits hardware SOB chain fence wait (typically fence_id = 63).
    void emit_fence_wait(uint8_t fence_id, uint8_t target);

    // Emits SCHED_COMPUTE_ARC_CMD_LBW_WRITE (32-bit LBU address 0xFxxxxxxx).
    void emit_lbw_write(uint32_t dst_lbu_addr,
                        uint32_t src_data,
                        bool wait_fence = false,
                        uint8_t fence_id = 0u,
                        uint8_t target = 0u);

    // Pads the command stream to a 256-byte CCB boundary using SCHED_COMPUTE_ARC_CMD_NOP.
    void pad_to_256();

    const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    size_t size() const noexcept { return buf_.size(); }

private:
    void emit_nop_padding_bytes(size_t pad_bytes);
    void append_raw(const void* data, size_t len);
    std::vector<uint8_t> buf_;
    uint32_t cmd_align_ = kCcbAlignBytes;
    bool     error_     = false;
};

// Builds a single- or multi-chunk (256-byte aligned) Engine ARC Static or Dynamic ECB list.
// Automatically inserts ECB_CMD_NOP padding so no command ever crosses a 256B DCCM DMA boundary.
class EngineEcbBuilder {
public:
    void begin(bool topology_start = true);
    void emit_static_desc(uint8_t cpu_index, uint8_t addr_index, uint32_t addr_offset, uint16_t size_bytes, bool yield = false);
    void emit_sched_dma(uint8_t addr_index, uint32_t addr_offset, uint16_t size_bytes, uint16_t gc_ctxt_offset, bool yield = false);
    void emit_wd_fence_and_exec(uint8_t wd_ctxt_id, uint8_t dma_completion = 1u, bool yield = true);
    void emit_sfg(uint16_t sob_inc_value, bool switch_cq = false, bool yield = false);
    void emit_nop(bool switch_cq = false, bool yield = false, uint32_t extra_dwords = 0u);
    void finish_256();
    // Pads the finished/unfinished list with whole 256B NOP chunks up to target_chunks * 256B.
    void pad_to_chunks(uint32_t target_chunks);

    const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    size_t   size() const noexcept { return buf_.size(); }
    uint32_t chunk_count() const noexcept {
        return static_cast<uint32_t>((buf_.size() + kEcbChunkBytes - 1u) / kEcbChunkBytes);
    }
    bool has_error() const noexcept { return error_; }

private:
    void ensure_chunk_fit(size_t cmd_bytes);
    void emit_nop_raw(bool switch_cq, bool yield, uint32_t extra_dwords);
    void append_raw(const void* data, size_t len);
    std::vector<uint8_t> buf_;
    bool                 error_ = false;
};

// Appends QMAN hardware packets into a descriptor payload buffer.
void append_qman_wreg_bulk(std::vector<uint8_t>& out,
                           uint16_t reg_offset,
                           const void* data,
                           uint16_t num_qwords,
                           bool swtc = false);

void append_qman_wreg32(std::vector<uint8_t>& out,
                        uint16_t reg_offset,
                        uint32_t value,
                        bool swtc = false);

void append_qman_msg_long(std::vector<uint8_t>& out,
                          uint64_t addr,
                          uint32_t value,
                          bool eng_barrier = false,
                          bool msg_barrier = true,
                          bool swtc = false);

void append_qman_fence(std::vector<uint8_t>& out,
                       uint8_t fence_id,
                       uint8_t target_val,
                       uint8_t dec_val,
                       bool eng_barrier = false,
                       bool msg_barrier = true,
                       bool swtc = false);

void append_qman_nop(std::vector<uint8_t>& out,
                     bool eng_barrier = false,
                     bool msg_barrier = true,
                     bool swtc = false);

// Gaudi 2 Sync Manager register value encoders (MIT sob_objs_regs.h / sob_common.h).
inline constexpr uint32_t make_g2_sob_inc(uint16_t delta) noexcept {
    return 0x80000000u | (static_cast<uint32_t>(delta) & 0x7FFFu);
}

inline constexpr uint32_t make_g2_mon_config(uint16_t sob_id,
                                             uint8_t wr_num = 0u,
                                             bool cq_en = false,
                                             bool lbw_en = false,
                                             bool long_sob = false) noexcept {
    return (long_sob ? 1u : 0u)
         | (cq_en ? (1u << 4) : 0u)
         | ((static_cast<uint32_t>(wr_num) & 0x3u) << 5)
         | (lbw_en ? (1u << 8) : 0u)
         | (((static_cast<uint32_t>(sob_id) >> 11) & 0xFu) << 16);
}

inline constexpr uint32_t make_g2_mon_arm(uint16_t sob_id,
                                          uint16_t target_val,
                                          bool equal_mode = false) noexcept {
    const uint32_t sid  = (static_cast<uint32_t>(sob_id) >> 3) & 0xFFu;
    const uint32_t mask = (~(1u << (static_cast<uint32_t>(sob_id) & 7u))) & 0xFFu;
    const uint32_t sop  = equal_mode ? 1u : 0u; // 0 = GREQ (>=), 1 = EQ (==)
    const uint32_t sod  = static_cast<uint32_t>(target_val) & 0x7FFFu;
    return sid | (mask << 8) | (sop << 16) | (sod << 17);
}

} // namespace ge
