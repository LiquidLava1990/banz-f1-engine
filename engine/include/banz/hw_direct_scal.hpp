// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz/abort_coordinator.hpp"
#include "banz/chain_slab_allocator.hpp"
#include "banz/device_plumbing.hpp"
#include "banz/launch_buffer_pool.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ge {

// Clean-room Gaudi 2 Direct-SCAL hardware execution context (Apache-2.0).
// Drives /dev/accel* directly through Intel's libhl-thunk.so + libscal.so C ABI
// with ZERO synLaunch, ZERO Synapse runtime, and <1us userspace spin-wait.

struct HbmAlloc {
    uint64_t handle   = 0;
    void*    scal_buf = nullptr;
    uint64_t dev_va   = 0;
    uint64_t bytes    = 0;
    bool valid() const noexcept { return dev_va != 0 && bytes != 0; }
};

struct SramWindow {
    uint64_t base  = 0ULL; // Live `hlthunk_get_hw_ip_info::sram_base_address` (0x1000FFFFFD000000 on G2)
    uint64_t bytes = 0ULL; // Live `scal_get_sram_size` usable bytes (50,329,600 B on G2)
    bool valid() const noexcept { return base != 0ULL && bytes != 0ULL; }
};

struct LaunchTimingUs {
    double submit_us = 0.0;
    double total_us  = 0.0; // Honest end-to-end time INCLUDING `stage_us` ECB H2D copy!
    double stage_us  = 0.0; // Synchronous ECB H2D staging PDMA time (0.0 for `launch_prepared_sync`)
};

struct TpcLaunchParams {
    uint64_t kernel_text_hbm_va = 0;
    std::vector<BlockTpcTensor> tensors;
    std::vector<uint32_t> srfs;
    uint32_t base_cord[5] = {0, 0, 0, 0, 0};
    uint32_t grid_size[5] = {1, 1, 1, 1, 1};
    uint32_t box_size[5]  = {1, 1, 1, 1, 1};
    bool     small_vlm    = false; // Set from `TpcKernelImage::small_vlm` (`.tpc_metadata[4]`)
    uint8_t  wr_rate_limit_rst_token = kTpcDefaultWrRateLimitRstToken; // Default 0x20 (must be non-zero; 0 deadlocks TPC)
    uint8_t  rd_rate_limit_rst_token = kTpcDefaultRdRateLimitRstToken; // Default 0x20 (must be non-zero; 0 deadlocks TPC)
    uint64_t code_hash    = 0ULL;  // Optional kernel ELF hash recorded on PreparedLaunch
};

// Persistent load-time built ECB + Static QMAN launch image living in HBM (`hbm_shared`).
// Enables ZERO per-step PDMA staging copies (`stage_us == 0.0`, internal A P0-1).
// Tracks `kernel_epoch` & `code_hash` so hot-swapped kernels fail closed against stale ECBs!
struct PreparedLaunch {
    void*    hbm_scal_buf            = nullptr; // Allocated from `hbm_shared` (or `host_shared` fallback)
    void*    owner_scal              = nullptr; // Owning `scal_` handle (guards against UB after close()/reopen, R4)
    uint64_t owner_instance_id       = 0ULL;    // Monotonic per-open instance ID (prevents ABA handle reuse, R4)
    uint64_t exec_dev_va             = 0ULL;    // Persistent base VA for `UPDATE_RECIPE_BASE_V2`
    uint32_t dyn_core_addr           = 0u;      // Core address of dynamic ECB chunk
    uint16_t static_chunks           = 0u;      // Cold static ECB offset `(stat_off - dyn_off) / 256`
    uint16_t warm_static_chunks      = 0u;      // Optional warm TPC static ECB offset (skips TPC_CMD bit 0 icache_inv)
    uint16_t eng_offset_chunks       = 0u;      // Per-engine static chunk stride (0 for shared static ECB, or max_chunks for per-engine MME)
    uint32_t image_bytes             = 0u;      // 256B-aligned persistent image size
    uint32_t tpc_cmd_dw_offset       = 0u;      // Byte offset of cold `TPC_CMD` WREG32 packet in image
    uint32_t warm_shared_delta       = 0u;      // Byte delta from cold shared payload to warm shared payload (if dual)
    uint8_t  engine_group            = 0u;      // `kScalGroupTpc` or `kScalGroupMme`
    bool     single_static           = true;
    bool     single_dynamic          = true;
    bool     has_cold_icache_variant = true;    // False when TPC image was prepared with `invalidate_icache=false`
    bool     in_host_pool            = false;   // True when allocated from `host_shared` fallback (never cached in HBM launch_pool_)
    uint64_t kernel_epoch            = 0ULL;    // Must match `DirectScalCard::kernel_epoch()` at launch!
    uint64_t code_hash               = 0ULL;    // Optional kernel binary content hash (FNV-1a-64)
    uint64_t tpc_kernel_va           = 0ULL;    // TPC `.text` HBM VA (for I-cache tracking)
    std::vector<uint32_t> patch_offsets;        // Byte offsets of patchable address DWs inside cold image

    bool valid() const noexcept { return exec_dev_va != 0ULL && image_bytes != 0u; }
};

// Direct QMAN hardware Sync Manager (SOB + Monitor + CP_FENCE3) dependency mode for PreparedChain.
// Eliminates Scheduler ARC ALLOC_BARRIER_V2 / DISPATCH_BARRIER round-trips inside a multi-op DAG.
enum class ChainBarrierMode : uint8_t {
    kNone    = 0u, // No cross-engine wait before this op (local-engine NOP EB=1 only)
    kWaitTpc = 1u, // Wait for all prior signaled TPC ops in chain
    kWaitMme = 2u, // Wait for all prior signaled MME ops in chain
    kWaitAll = 3u, // Wait for all prior signaled TPC and MME ops in chain
};

// Optional per-op PreparedChain flags (stored in existing padding byte of `ChainOpSpec`).
inline constexpr uint8_t kChainOpExplicitTpcStart = 1u << 0; // Pin TPC box 0 to exact `tpc_start_engine` (`< n_tpc`; out-of-range rejected fail-closed)
inline constexpr uint8_t kChainOpSameGroupAsPrev  = 1u << 1; // Explicit independent sibling in preceding barrier group (wait on group-entry SOB snapshot, preserve rotation cursor)
inline constexpr uint8_t kChainOpExplicitSobSlots = 1u << 2; // Wave 23 v2: use explicit 24-SOB `signal_sob_slot` + `wait_sob_mask` (eliminates shared-SOB spoofing)
inline constexpr uint8_t kChainOpSameTpcPartition = 1u << 3; // Wave 23 v2: optional hint that consecutive 24-TPC op shares exact per-TPC partition
inline constexpr uint8_t kChainOpSkipDltCacheInv  = 1u << 4; // Opt-in (`enable_smart_cache_inv`): skip D/L/T cache invalidate on non-first ops reading only immutable/already-fresh data (I-cache rule intact)
inline constexpr uint8_t kChainOpSkipDcacheInv    = 1u << 5; // Opt-in (`enable_smart_cache_inv`): skip D/L cache invalidate (keep T-cache 0x08 + I-cache rule) on non-first ops with no mutable scalar loads
inline constexpr uint8_t kChainOpDynHbmTpcTrigger = 1u << 6; // Device-generated HBM QMAN execute/skip trigger via TPC `recipe_base[1]` (`addr_index=1`, single-box per active TPC)

// Distinguishes standard TPC/MME ops, Custom MME ARC `op9` waves, and device-generated HBM QMAN
// MME stages inside `PreparedChain`.
enum class ChainOpKind : uint8_t {
    kNormal        = 0u, // Standard TPC or MME op selected by `engine_group`
    kWaveMmeOp9    = 1u, // Dynamic MoE MME wave via Custom ARC `ECB_CMD_BANZ_MOE_EXEC` (op9)
    kDynHbmQmanMme = 2u, // Device-generated MME QMAN stage in device HBM via `recipe_base[1]` (`addr_index=1`)
    kRoceInChainAr = 3u, // In-chain TPC0 QMAN MSG_LONG RoCEv2 NIC doorbells + SM1 kSob MON_ARM/FENCE3 wait + reset
};

// In-chain RoCEv2 AllReduce specification executed on TPC engine 0 inside a PreparedChain.
// Eliminates chain-exit/entry and Scheduler-ARC roundtrips by emitting strictly ordered
// 2x32-bit QMAN MSG_LONG NIC UMR doorbells, SM1 MON_ARM + QMAN FENCE(3) wait on an external
// NIC kSob, causal SOB_RX=0 reset, and a compute SOB wake signal inside the unbroken chain.
struct RoceInChainArOpSpec {
    static constexpr uint32_t kMaxDoorbells       = 12u; // Up to 3 peers x 3 links (+ margin)
    static constexpr uint32_t kDefaultDw0Sentinel = 0x5E7A0000u;

    uint32_t ar_index       = 0u; // Caller logical AR index within the chain
    uint32_t num_doorbells  = 0u; // Active (peer, link) endpoints in [1..kMaxDoorbells]
    uint32_t sm_dcore       = 1u; // Sync Manager DCORE (must match ChainSyncConfig::sm_index)
    uint16_t rx_sob_id      = 0u; // External NIC kSob ID on SM1 (same msb_sid, disjoint from compute SOBs)
    uint16_t wait_target    = 0u; // Expected kSob count (num_doorbells RX-only or 2*num_doorbells TX+RX)
    uint32_t dw0_sentinel   = kDefaultDw0Sentinel; // Upper 16b sentinel prefix stamped into dw0 for patching
    std::array<uint64_t, kMaxDoorbells> db_fifo_lbw64{}; // 8B-aligned NIC UMR doorbell LBW addresses
    std::array<uint32_t, kMaxDoorbells> db_dw1{};        // (hw_nic << 24) | qp_num
};

// Verified byte offsets inside `CompiledChainImages::tpc_img` for O(1) per-step patching of one
// `ChainOpKind::kRoceInChainAr` op in CPU-writable Host-ECB memory.
struct CompiledRoceInChainArBinding {
    uint32_t ar_index              = 0u;
    uint32_t num_doorbells         = 0u;
    uint16_t wait_target           = 0u;
    uint16_t initial_rx_sob_id     = 0u;
    std::array<uint32_t, RoceInChainArOpSpec::kMaxDoorbells> dw0_value_offsets{};
    uint32_t mon_arm_value_offset  = 0u; // Byte offset of MON_ARM QmanPacketMsgLong::value (32-bit)
    uint32_t sob_reset_addr_offset = 0u; // Byte offset of SOB reset QmanPacketMsgLong::addr (64-bit)
};

// Gaudi 2 virtual address space bounds (habanalabs gaudi2.h / gaudi2P.h):
//   - Device HBM (physical DRAM + DMMU + ARC-on-HBM window): [0x1001000000000000, 0x1002000000000000)
//   - Host PCIe / PMMU (`host_shared`, HostEcbArena, map_host): [0xFFF0000000000000, 0xFFF1000000000000)
inline constexpr uint64_t kG2HbmVaSpaceStart          = 0x1001000000000000ULL;
inline constexpr uint64_t kG2HbmVaSpaceEnd            = 0x1002000000000000ULL;
inline constexpr uint64_t kG2HostVaSpaceStart         = 0xFFF0000000000000ULL;
inline constexpr uint64_t kG2HostVaSpaceEnd           = 0xFFF1000000000000ULL;
inline constexpr uint8_t  kDynHbmQmanRecipeBaseIndex  = 1u;
inline constexpr uint32_t kDynHbmQmanOffsetAlignBytes = kCcbAlignBytes;         // 256 B
inline constexpr uint32_t kDynHbmQmanMaxStageBytes    = kMaxEngStaticDescBytes; // 8191 B (< 8192)

// Strict fail-closed HBM VA predicate for TPC-writable dynamic QMAN buffers (`recipe_base[1]`).
// Rejects 0, host_shared/PCIe VAs, SRAM/LBW VAs, low host-pool VAs, and unaligned (< 256B) bases.
inline constexpr bool is_valid_g2_hbm_qman_va(uint64_t dev_va) noexcept {
    return dev_va >= kG2HbmVaSpaceStart &&
           dev_va < kG2HbmVaSpaceEnd &&
           (dev_va & (kDynHbmQmanOffsetAlignBytes - 1u)) == 0ULL;
}

// Runtime validator for `mme_rw_qman_hbm_va` with optional host-pool overlap guard.
bool validate_dyn_hbm_qman_va(uint64_t dev_va,
                              std::string* err_msg = nullptr,
                              uint64_t host_ecb_va = 0ULL,
                              uint64_t host_ecb_bytes = 0ULL,
                              uint64_t host_scratch_va = 0ULL,
                              uint64_t host_scratch_bytes = 0ULL);

// Runtime validator for the `(mme_exec_dev_va, mme_rw_qman_hbm_va)` recipe_base[0]/[1] pair.
// Gaudi 2 MME Engine ARC firmware maintains one CQ_PTR_HI_4 shadow updated only from recipe_base[0],
// so both bases must reside in device HBM and share the exact same upper 32 bits.
bool validate_dyn_hbm_qman_pair(uint64_t mme_exec_dev_va,
                                uint64_t mme_rw_qman_hbm_va,
                                std::string* err_msg = nullptr,
                                uint64_t host_ecb_va = 0ULL,
                                uint64_t host_ecb_bytes = 0ULL,
                                uint64_t host_scratch_va = 0ULL,
                                uint64_t host_scratch_bytes = 0ULL);

// Gaudi 2 Custom MME ARC `op9` Static ECB constants (ABI v2 `fw_v1` silicon-verified; ABI v3 `fw_v1.1` extended bounds).
inline constexpr uint32_t kEcbCmdBanzMoeExec          = 9u;
inline constexpr uint32_t kBanzMoeW0YieldBit          = 1u << 4;
inline constexpr uint32_t kBanzMoeW0SwtcBit           = 1u << 5;
inline constexpr uint32_t kBanzMoeW0InterEbBit        = 1u << 6;
inline constexpr uint32_t kBanzMoeW0WaitSobBit        = 1u << 7;
inline constexpr uint32_t kBanzArcCoreAddrMinGlobal   = 0x40000000u;
inline constexpr uint32_t kBanzArcCoreAddrMaxGlobal   = 0x7FFFFFFFu;
inline constexpr uint32_t kBanzArcMaxSlots            = 256u;
inline constexpr uint32_t kBanzArcMaxSobDcore         = 3u;
inline constexpr uint32_t kBanzArcMaxSobIdV2          = 1023u;
inline constexpr uint32_t kBanzArcMaxSobIdV3          = 8191u;
inline constexpr uint32_t kBanzArcMaxSobTarget        = 32767u;
inline constexpr uint32_t kBanzArcMaxSobHalfRingStep  = 0x4000u; // Strict upper bound on (target - arc_waited) for 15-bit half-ring predicate
inline constexpr uint32_t kBanzArcCtrlBlockBytesV2    = 0x40u; // 64 B (`fw_v1`)
inline constexpr uint32_t kBanzArcCtrlBlockBytesV3    = 0x50u; // 80 B (`fw_v1.1` + b_min_va/b_max_va)
inline constexpr uint32_t kBanzArcCtrlBlockBytesV4    = 0x60u; // 96 B (`fw_v1.2` + b_base_va/expert_stride)
inline constexpr uint32_t kBanzArcCtrlBlockBytesV5    = 0x70u; // 112 B (`fw_v1.2b` ABI v5 exact wire struct_size)
inline constexpr uint32_t kBanzArcCtrlBlockStrideV5   = 0x80u; // 128 B aligned HBM control block slot (112 B + 16 B zero pad)
inline constexpr uint32_t kBanzMoeCtrlFlagTelem       = 1u << 0; // Write 52 B telemetry to HBM 0x4003c000
inline constexpr uint32_t kBanzMoeCtrlFlagV5EarlyNoop = 1u << 1; // ABI v5: skip NULL_DESC 0x83FF on slot >= active_slots
inline constexpr uint32_t kBanzMoeCtrlFlagV5DynPatch  = 1u << 2; // ABI v5: enable per-slot m_tier + dynamic A/C patching
inline constexpr uint32_t kBanzMoeCtrlFlagsV5Mask     =
    kBanzMoeCtrlFlagTelem | kBanzMoeCtrlFlagV5EarlyNoop | kBanzMoeCtrlFlagV5DynPatch;
// fw_v1.5 (arc_fw/fw_v15/banz_arc_abi_v5.h): bit 3 is BANZ_MOE_CTRL_FLAG_V5_DYN_PACKED, so the
// wave-loop bits are 4 and 5. fw_v1.4 rejects both bits fail-closed (err_code=2, NULL_DESC + terminal).
inline constexpr uint32_t kBanzMoeCtrlFlagV5WaveLoop  = 1u << 4; // ONE op9 per engine loops over all wave slots
inline constexpr uint32_t kBanzMoeCtrlFlagV5EvenOdd   = 1u << 5; // Wave loop step 2 (eng 0 even, eng 1 odd)
// Allowed ABI v5 flags when `WaveMmeOp9ChainSpec::wave_loop_single_op9 == true` (fw_v1.5 only).
inline constexpr uint32_t kBanzMoeCtrlFlagsV15Mask    =
    kBanzMoeCtrlFlagsV5Mask | kBanzMoeCtrlFlagV5WaveLoop | kBanzMoeCtrlFlagV5EvenOdd;
inline constexpr const char* kFwV12bSha256            =
    "17029ff02a398b0d21bbd08290bef62001d6b84a8e34e51a90f0cdac58e43de1";
inline constexpr const char* kFwV12bCaveSha256        =
    "06674b5da79e7be956b14588b8d406855d90a6e3c8ff1ed0f036228e83526331";
inline constexpr const char* kFwV13Sha256             =
    "c715d22ad5f3357c907acfa0c596a71ce3ce7f149fcc0a8390fa6c3e8366caf0";
inline constexpr const char* kFwV13CaveSha256         =
    "1b501aa701a4ac6357929bf4543e3eccc2dbc04445a25328c0b50ea9c48cabad";
inline constexpr const char* kFwV14Sha256             =
    "436c395c80aed8a3cf9b1b61518021da89aeab918ea2ed260f4f0421822c1506";
inline constexpr const char* kFwV14CaveSha256         =
    "b5bab181f6aa9b76ca82a57e2beeb99160c163fe4d80ba424e8baabf1a70b9ef";
// Stamped from arc_fw/fw_v15/patch_fw_v15.py (4084 B cave, 96 B max stack, 114/114 SIM, 396/396 verify).
inline constexpr const char* kFwV15Sha256             =
    "fc4b227fa104e6827bf87d38f088b4a7e468093dc212bafdae47eee49060dc90";
inline constexpr const char* kFwV15CaveSha256         =
    "75caf492b133db66abd836ed5ae334f3beae3c2a06cf85cffdcf61a1d47aa54e";
// Stamped from arc_fw/fw_v16/patch_fw_v16.py (4032 B cave, 64 B slack, 96 B max stack, F5+F1+F4).
inline constexpr const char* kFwV16Sha256             =
    "ffd2463beadde26a9365deabe043720d2fbcbe483e8862e6a729ae2c52ed7e65";
inline constexpr const char* kFwV16CaveSha256         =
    "a6596b6ec9a3fc511574a8d0e9365783a003d57fc496a90433e3ab55a80593c8";
// Stamped from arc_fw/fw_v17/patch_fw_v17.py (4092 B cave, 4 B slack, 96 B max stack, 51/51 SIM,
// 209/209 verify: F5+F1+F4 + T1 cached CQ4 CI + T2 pow2 stride + T3 local prod + zero-call hot path).
inline constexpr const char* kFwV17Sha256             =
    "0b9f5a950423829a71ffc0b08b09e73edf0c81e5a31ad34cd7fe836c26a5f927";
inline constexpr const char* kFwV17CaveSha256         =
    "d02649c08cc0036d6ac2b227913bb10e40eeb9e0fef0c35373ee743a115d28d0";
// fw_v1.7 T1 firmware-private DCCM halfword (cached lagging CQ4 CI in [3:0], valid in bit 8); the host never
// writes it. Mirrors BANZ_ARC_DCCM_CACHED_CI_VA in arc_fw/fw_v17/banz_arc_abi_v5.h.
inline constexpr uint32_t kBanzArcDccmCachedCiVaV17   = 0x80002324u;
// fw_v1.6 (arc_fw/fw_v16/banz_arc_abi_v5.h): ABI v5 +0x6c `v5_reserved` becomes `mid_wave_cfg`
// (0 = disabled, bit-exact fw_v1.5). [12:0] mid_sob_id, [13] MID_SIGNAL (MME SyncObject signal on the
// last slot below mid_split_slot, or the last active slot), [14] MID_WAIT (poll (sob_dcore, mid_sob_id)
// to sob_target once before slot >= mid_split_slot), [22:15] mid_split_slot (1..255), [31:23] MUST be 0.
// Only valid with ABI v5 + `wave_loop_single_op9`; fw_v1.5 and older reject any nonzero value.
inline constexpr uint32_t kBanzV5MidCfgSobMask        = 0x00001FFFu;
inline constexpr uint32_t kBanzV5MidCfgSignalBit      = 1u << 13;
inline constexpr uint32_t kBanzV5MidCfgWaitBit        = 1u << 14;
inline constexpr uint32_t kBanzV5MidCfgSplitShift     = 15u;
inline constexpr uint32_t kBanzV5MidCfgSplitMask      = 0xFFu;
inline constexpr uint32_t kBanzV5MidCfgRsvdMask       = 0xFF800000u;
// Returned by `pack_v5_mid_wave_cfg` for unencodable input; reserved bits set so the encoder rejects it.
inline constexpr uint32_t kBanzV5MidCfgInvalid        = 0xFFFFFFFFu;
static_assert(kBanzV5MidCfgSobMask == kBanzArcMaxSobIdV3, "13-bit mid_sob_id must cover exactly 0..8191");
static_assert((kBanzV5MidCfgSobMask | kBanzV5MidCfgSignalBit | kBanzV5MidCfgWaitBit |
               (kBanzV5MidCfgSplitMask << kBanzV5MidCfgSplitShift)) == ~kBanzV5MidCfgRsvdMask,
              "mid_wave_cfg fields must tile bits [22:0] exactly");

// Packs fw_v1.6 `mid_wave_cfg`. Returns 0 (disabled) when neither `signal` nor `wait` is set, and
// kBanzV5MidCfgInvalid when `mid_sob_id > 8191` or `mid_split_slot == 0` with signal/wait requested.
inline constexpr uint32_t pack_v5_mid_wave_cfg(uint16_t mid_sob_id, uint8_t mid_split_slot,
                                               bool signal, bool wait) noexcept {
    if (!signal && !wait) return 0u;
    if (mid_sob_id > kBanzArcMaxSobIdV3 || mid_split_slot == 0u) return kBanzV5MidCfgInvalid;
    return static_cast<uint32_t>(mid_sob_id) |
           (static_cast<uint32_t>(mid_split_slot) << kBanzV5MidCfgSplitShift) |
           (signal ? kBanzV5MidCfgSignalBit : 0u) | (wait ? kBanzV5MidCfgWaitBit : 0u);
}
inline constexpr uint32_t kBanzMmeRmwBf16AddUserData  = 0x03F0340Du;

// Wave 23 Exotic Lever 6A: PDMA workload_type selection (`0` = throughput/fragmentation >= 1 MiB,
// `1` = low-latency/no-fragmentation < 1 MiB) + direct 5 ns host_fence_counter atomic acquire load.
inline constexpr uint64_t kPdmaThroughputWorkloadThresholdBytes = 1024ULL * 1024ULL;
inline constexpr uint8_t  kPdmaWorkloadTypeThroughput           = 0u;
inline constexpr uint8_t  kPdmaWorkloadTypeLowLatency           = 1u;

inline constexpr uint8_t select_pdma_workload_type(uint64_t bytes) noexcept {
    return (bytes >= kPdmaThroughputWorkloadThresholdBytes) ? kPdmaWorkloadTypeThroughput
                                                            : kPdmaWorkloadTypeLowLatency;
}

// Pure helper reading the cached host-memory CG counter pointer with atomic acquire semantics.
// Returns `true` and writes `*out_val` when `counter_ptr != nullptr`; returns `false` when null
// so callers cleanly fall back to `scal_completion_group_get_infoV3`.
inline bool poll_host_fence_counter_acquire(const volatile uint64_t* counter_ptr,
                                            uint64_t& out_val) noexcept {
    if (!counter_ptr) return false;
#if defined(__GNUC__) || defined(__clang__)
    out_val = __atomic_load_n(counter_ptr, __ATOMIC_ACQUIRE);
#else
    out_val = *counter_ptr;
    std::atomic_thread_fence(std::memory_order_acquire);
#endif
    return true;
}

// Wire-format 96 B (`0x60`) `fw_v1.2a` ABI v4 control block.
struct WaveOp9CtrlBlockV4Raw {
    uint32_t abi_version          = 4u;
    uint32_t struct_size          = kBanzArcCtrlBlockBytesV4;
    uint32_t expert_ids_core_addr = 0u;
    uint32_t expert_tbl_core_addr = 0u;
    uint32_t num_experts          = 0u;
    uint32_t num_slots            = 0u;
    uint32_t hbm_min_core_addr    = kBanzArcCoreAddrMinGlobal;
    uint32_t hbm_max_core_addr    = kBanzArcCoreAddrMaxGlobal;
    uint8_t  sob_dcore            = 0u;
    uint8_t  wait_sob             = 0u;
    uint16_t sob_id               = 0u;
    uint16_t sob_target           = 0u;
    uint16_t flags                = 0u;
    uint32_t wave_nonce           = 0u;
    uint32_t reserved0            = 0u;
    int64_t  delta_b[2]           = {0, 0};
    uint64_t b_min_va             = 0ULL;
    uint64_t b_max_va             = 0ULL;
    uint64_t b_base_va            = 0ULL;
    uint64_t expert_stride        = 0ULL;
};
static_assert(sizeof(WaveOp9CtrlBlockV4Raw) == kBanzArcCtrlBlockBytesV4,
              "WaveOp9CtrlBlockV4Raw must be exactly 96 bytes (0x60)");

// Wire-format 128 B (`0x80`) aligned `fw_v1.2b` ABI v5 control block slot:
// bytes `[0x00..0x5f]` are bit-identical to ABI v4, `[0x60..0x6f]` hold the 16 B V5 extension
// (`struct_size == 112` matching `BANZ_ARC_CTRL_SIZE_V5`), and `[0x70..0x7f]` are zero padding.
struct WaveOp9CtrlBlockV5Raw {
    WaveOp9CtrlBlockV4Raw v4{};
    uint32_t active_slots_core_addr = 0u; // +0x60
    uint32_t slot_meta_core_addr    = 0u; // +0x64
    uint32_t dyn_cfg_core_addr      = 0u; // +0x68
    uint32_t v5_reserved            = 0u; // +0x6c (fw_v1.6 mid_wave_cfg; MUST be 0 for fw_v1.5 and older)
    uint32_t pad128[4]              = {0u, 0u, 0u, 0u}; // +0x70..+0x7f (128 B slot alignment pad)
};
static_assert(sizeof(WaveOp9CtrlBlockV5Raw) == kBanzArcCtrlBlockStrideV5,
              "WaveOp9CtrlBlockV5Raw must be exactly 128 bytes (0x80)");
static_assert(offsetof(WaveOp9CtrlBlockV5Raw, active_slots_core_addr) == 0x60u,
              "WaveOp9CtrlBlockV5Raw.active_slots_core_addr must be at +0x60");
static_assert(offsetof(WaveOp9CtrlBlockV5Raw, v5_reserved) == 0x6cu,
              "WaveOp9CtrlBlockV5Raw.v5_reserved must be at +0x6c");

struct WaveMmeOp9SlotBuf {
    uint64_t addr_a       = 0ULL;
    uint64_t addr_c       = 0ULL;
    uint64_t addr_cout1   = 0ULL;
    bool     rmw_bf16_add = false;
    // Wave 23 Zero-FW Heterogeneous-M (`fw_v1.2a` ABI v4): optional per-slot MME descriptor template
    // (e.g. M in {1, 2, 4, 8} deduplicated expert tiers). When non-null, overrides `mme_tmpl` for
    // this slot; validated fail-closed for `acts == 1` per engine and matching `delta_b[0..1]`.
    const MmeDescriptorTemplate* slot_tmpl = nullptr;
    uint32_t m_rows       = 0u;   // Optional explicit M-row annotation (when >0, verified == template key.m)
};

// Decoupled callback invoked by `compile_chain_images` / `prepare_chain` to stamp the exact
// compile-time constant `sm=1` (`dcore`) TPC SOB target (15-bit wrap-safe) into the caller's
// `BanzMoeCtrlBlock` in `WaveOp9CtrlArena` without coupling `engine/` to any model runner.
using WaveOp9SobPatchFn = std::function<bool(uint8_t sob_dcore,
                                             uint16_t sob_id,
                                             uint16_t sob_target,
                                             bool wait_sob)>;

struct WaveMmeOp9ChainSpec {
    const MmeDescriptorTemplate* mme_tmpl = nullptr;
    std::vector<WaveMmeOp9SlotBuf> slot_bufs;
    uint64_t fallback_b_va                = 0ULL; // If 0, skips 0xB020/0xB024 in STATIC_DESC_V2
    uint32_t ctrl_core_addr               = 0u;   // 8B-aligned ARC core_address in [0x40000000..0x7FFFFFFF]
    std::vector<uint32_t> act_ctrl_core_addrs;    // Optional per-activation ctrl_core_addrs (multi-activation shapes)
    uint8_t  wave_epoch                   = 0u;   // 0 for ABI v2 (`fw_v1`); 8-bit epoch for ABI v3 (`fw_v1.1`)
    uint8_t  abi_version                  = 3u;   // 2 = `fw_v1` (sob_id<=1023, epoch==0), 3 = `fw_v1.1` (sob_id<=8191), 4 = `fw_v1.2` (96B burst+stride)
    bool     inter_eb_all_slots           = false;// If true, sets INTER_EB on slots 0..U-2 (default: RMW boundaries only)
    WaveOp9SobPatchFn patch_ctrl_sob{};           // Optional callback stamped with exact (dcore, sob_id, target, wait_sob)
    // Wave 23 Zero-FW Heterogeneous-M optional parallel template array (non-owning; if non-null,
    // size() must equal slot_bufs.size(); used for slots where `slot_bufs[s].slot_tmpl == nullptr`).
    const std::vector<const MmeDescriptorTemplate*>* slot_tmpls = nullptr;
    // Wave 23 Stage 3A: `fw_v1.2b` ABI v5 opt-in fields (100% bit-exact ABI v4 untouched when false).
    bool     use_abi_v5          = false; // Promotes effective op9 ABI to v5 (`fw_v1.2b`)
    uint64_t active_slots_hbm_va = 0ULL;  // Optional 8B-aligned HBM VA or ARC core_addr of uint32_t active_slots
    uint64_t tier_tmpl_table_va  = 0ULL;  // Optional 8B-aligned HBM VA of pre-baked BanzV5TierEntry[4] table
    uint32_t v5_flags            = 0u;    // Bitmask of kBanzMoeCtrlFlag* (e.g. kBanzMoeCtrlFlagV5EarlyNoop)
    // Optional per-engine ARC ctrl block core addresses (eng 0 and eng 1) and Static ECB skip for
    // fw_v1.2b V5_DYN_PATCH tier-template dispatch (avoids U x 90-DW redundant STATIC_DESC_V2 QMAN writes).
    std::array<uint32_t, 2> eng_ctrl_core_addrs = {0u, 0u};
    bool     skip_static_desc_for_v5_dyn        = false;
    bool     even_odd_2mme                    = false; // fw_v1.4: eng 0 emits even slots (0,2,..), eng 1 emits odd slots (1,3,..)
    // fw_v1.5: emit ONE 8-byte op9 per engine per wave (slot_idx = even_odd_2mme ? e : 0) and let the
    // ARC firmware loop over every slot. Requires ABI v5 + skip_static_desc_for_v5_dyn (V5_DYN_PATCH
    // tier templates, no per-slot STATIC_DESC_V2), v5_flags with kBanzMoeCtrlFlagV5WaveLoop, the
    // kBanzMoeCtrlFlagV5EvenOdd bit set iff even_odd_2mme, and inter_eb_all_slots == false (the loop
    // emits INTER_EB / SWTC only on the final slot). false keeps fw_v1.4 output bit-identical.
    bool     wave_loop_single_op9             = false;
    // fw_v1.6 opt-in mid-wave MME SyncObject signal / wait (see pack_v5_mid_wave_cfg). 0 keeps the
    // encoded ctrl block bit-identical to fw_v1.5; nonzero requires use_abi_v5 + wave_loop_single_op9
    // and is written into WaveOp9CtrlBlockV5Raw::v5_reserved (+0x6c).
    uint32_t v5_mid_wave_cfg                  = 0u;
};

// Encodes either an exact 96 B ABI v4 control block (`!spec.use_abi_v5 && spec.abi_version != 5`)
// or a 128 B aligned `fw_v1.2b` ABI v5 control block (`abi_version=5, struct_size=112`, +16 B pad)
// into `out_bytes`. `hbm_shared_dev_va` and `hbm_shared_core_base` convert HBM device VAs to 32-bit
// ARC core addresses when `active_slots_hbm_va` is not already in `[0x40000000..0x7FFFFFFF]`.
bool encode_wave_op9_ctrl_block(const WaveOp9CtrlBlockV4Raw& base_v4,
                                const WaveMmeOp9ChainSpec& spec,
                                std::vector<uint8_t>& out_bytes,
                                uint64_t hbm_shared_dev_va = 0ULL,
                                uint32_t hbm_shared_core_base = 0u,
                                uint32_t slot_meta_core_addr = 0u,
                                uint32_t dyn_cfg_core_addr = 0u,
                                std::string* err_msg = nullptr);

// Builds the 704-byte (8 B header + 87 QW) WREG_BULK(0xB028, 87 QW) QMAN blob for fw_v1.2b
// V5_DYN_PATCH tier_tbl[m_tier] on engine `engine_id` (0 or 1), returning that engine's
// effective (delta_a, delta_c) offsets for A/C base VA adjustment. Fails closed if acts != 1.
bool build_v5_tier_qman_blob(const MmeDescriptorTemplate& tmpl,
                             uint32_t engine_id,
                             std::vector<uint8_t>& out_qman_bytes,
                             int64_t& out_eff_delta_a,
                             int64_t& out_eff_delta_c,
                             std::string* err_msg = nullptr);

// Gaudi 2 factory eFuse TPC binning topology (decoded from `HL_INFO_DEV_SIGNED`
// `cpucp_info.tpc_binning_mask`). Gaudi 2 exposes 24 logical TPCs across 4 DCOREs
// (6 per DCORE) plus 1 physical spare (`TPC24` on `DCORE0_TPC6`). Clean dies set
// bit 24 (`0x01000000`) with bits 0..23 clear (`binned_primary_tpc == -1`). When a
// single primary TPC `b in [6..23]` is fused off and spare `TPC24` is substituted,
// `DCORE0` runs 7 physical TPCs (`{0..5, b}`) while `DCORE(b/6)` runs 5.
struct TpcBinningInfo {
    uint64_t raw_tpc_binning_mask = 0ULL;
    uint32_t dcore0_lane_mask     = 0x3Fu; // Logical TPCs physically on DCORE0
    int8_t   binned_primary_tpc   = -1;    // 0..23 if single primary fused off with spare active, else -1
    int8_t   underloaded_dcore    = -1;    // 1..3 (`binned_primary_tpc / 6`) when DCORE imbalance exists, else -1
    uint8_t  preferred_tpc_start  = 0u;    // First non-DCORE0 logical TPC in under-loaded DCORE (0 on clean dies)
    bool     probed               = false; // True if live kernel ioctl succeeded

    constexpr bool has_dcore_asymmetry() const noexcept {
        return binned_primary_tpc >= 6 && binned_primary_tpc < 24 &&
               underloaded_dcore >= 1 && underloaded_dcore < 4;
    }
};

// Pure deterministic decoder for `cpucp_info.tpc_binning_mask` (unit-testable offline).
TpcBinningInfo decode_tpc_binning_mask(uint64_t raw_tpc_binning_mask) noexcept;

// Runtime toggle for automatic binning-aware TPC scheduling (`BANZ_BINNING_AWARE_TPC`, default ON).
bool binning_aware_tpc_env_enabled() noexcept;

// For independent output rows:
// - mode == 0 (legacy single-lane): shorten `lane` and give peers in its column `peer_rows`.
// - mode == 1 (DCORE-weighted 7-vs-5): rebalance every column for a Gaudi 2 card whose
//   primary `lane in [6..23]` is remapped to spare `TPC24` (`DCORE0_TPC6`), weighting
//   DCORE0 (7 TPCs) = 30, clean DCOREs (6 TPCs) = 35, and under-loaded DCORE (5 TPCs) = 42.
struct TpcRowBalance {
    uint8_t lane = 0;
    uint8_t peer_rows = 0;
    uint8_t mode = 0;

    static constexpr TpcRowBalance dcore_balanced(uint8_t binned_primary_tpc) noexcept {
        return TpcRowBalance{binned_primary_tpc, 0u, 1u};
    }

    static constexpr TpcRowBalance dcore_balanced_dim0(uint8_t binned_primary_tpc) noexcept {
        return TpcRowBalance{binned_primary_tpc, 0u, 2u};
    }

    constexpr bool active() const noexcept {
        return peer_rows != 0u || ((mode == 1u || mode == 2u) && lane >= 6u && lane < 24u);
    }

    constexpr bool slice_dim0(uint32_t total, uint32_t n_boxes,
                              uint32_t engines, uint32_t first, uint32_t box,
                              uint32_t& offset, uint32_t& count) const noexcept {
        if (mode != 2u || engines != 24u || lane >= 24u ||
            n_boxes < 2u || n_boxes > 24u || total < n_boxes ||
            first >= 24u || box >= n_boxes)
            return false;
        // Only rebalance when the remapped spare lane is actually inside this launch's span.
        // For partial-width launches (e.g. n_boxes <= 23), binning-aware placement already excludes `lane`.
        const uint32_t target = (static_cast<uint32_t>(lane) + 24u - first) % 24u;
        if (target >= n_boxes) return false;
        const uint32_t peers = n_boxes - 1u;
        const uint32_t denom = peers * 100u + 80u;
        uint32_t small = (total * 80u) / denom;
        if (small == 0u) small = 1u;
        const uint32_t rem_total = total - small;
        const uint32_t peer_base = rem_total / peers;
        const uint32_t peer_rem  = rem_total % peers;
        if (peer_base == 0u || small >= peer_base) return false;
        uint32_t off = 0u;
        uint32_t my_cnt = 0u;
        uint32_t peer_idx = 0u;
        for (uint32_t i = 0u; i < n_boxes; ++i) {
            const uint32_t cnt = (i == target)
                                     ? small
                                     : (peer_base + ((peer_idx++ < peer_rem) ? 1u : 0u));
            if (i < box) off += cnt;
            if (i == box) my_cnt = cnt;
        }
        offset = off;
        count  = my_cnt;
        return true;
    }

    constexpr bool slice(uint32_t columns, uint32_t rows, uint32_t height,
                         uint32_t engines, uint32_t first, uint32_t box,
                         uint32_t& offset, uint32_t& count) const noexcept {
        if (mode == 1u) {
            if (engines != 24u || lane >= 24u ||
                !columns || columns > 24u || (24u % columns) != 0u ||
                !height || !rows || first >= 24u || box >= 24u)
                return false;
            const uint32_t r_per_col = 24u / columns;
            if (r_per_col < 2u || (rows - 1u) / height + 1u != r_per_col || rows < r_per_col)
                return false;
            const uint32_t target = (static_cast<uint32_t>(lane) + 24u - first) % 24u;
            if (box % columns != target % columns) return false;
            const uint32_t target_y = target / columns;
            const uint32_t my_y = box / columns;
            const uint32_t peers = r_per_col - 1u;
            const uint32_t denom = peers * 100u + 82u;
            uint32_t small = (rows * 82u) / denom;
            if (small == 0u) small = 1u;
            const uint32_t rem_rows = rows - small;
            const uint32_t peer_base = rem_rows / peers;
            const uint32_t peer_rem  = rem_rows % peers;
            if (peer_base == 0u || small >= peer_base) return false;
            uint32_t off = 0u;
            uint32_t my_cnt = 0u;
            uint32_t peer_idx = 0u;
            for (uint32_t y = 0u; y < r_per_col; ++y) {
                const uint32_t cnt = (y == target_y)
                                         ? small
                                         : (peer_base + ((peer_idx++ < peer_rem) ? 1u : 0u));
                if (y < my_y) off += cnt;
                if (y == my_y) my_cnt = cnt;
            }
            offset = off;
            count  = my_cnt;
            return true;
        }
        if (!peer_rows || !columns || columns > engines || !height || !rows ||
            first >= engines || lane >= engines || box >= engines ||
            engines % columns || (rows - 1u) / height + 1u != engines / columns)
            return false;
        const uint32_t target = (lane + engines - first) % engines;
        if (box % columns != target % columns) return false;
        const uint32_t peers = engines / columns - 1u;
        if (!peers || peers * peer_rows >= rows) return false;
        const uint32_t small = rows - peers * peer_rows;
        if (small >= peer_rows) return false;
        const uint32_t y = box / columns;
        offset = y * peer_rows;
        if (box > target) offset -= peer_rows - small;
        count = box == target ? small : peer_rows;
        return true;
    }
};

struct ChainOpSpec {
    uint8_t          engine_group     = kScalGroupTpc; // kScalGroupTpc or kScalGroupMme
    ChainBarrierMode wait_before      = ChainBarrierMode::kWaitAll;
    bool             signal_after     = true;          // Increment group's hardware SOB on completion (false ops are invisible to later kWait* unless promoted under in_chain_sob_reset=true)
    uint8_t          tpc_start_engine = 0u;            // Start TPC engine index when `(flags & kChainOpExplicitTpcStart) != 0`
    uint8_t          flags            = 0u;            // Bitmask of `kChainOp*` (uses existing padding before `tpc`)
    ChainOpKind      kind             = ChainOpKind::kNormal; // kNormal or kWaveMmeOp9 (uses existing padding before `tpc`)
    uint8_t          signal_sob_slot  = 0u;            // Local SOB slot (TPC 0..15 or MME 0..7) when `(flags & kChainOpExplicitSobSlots) != 0`
    uint8_t          reserved_pad_    = 0u;            // Explicit zero pad before `tpc`

    // TPC fields (used when kind == kNormal && engine_group == kScalGroupTpc):
    TpcLaunchParams  tpc{};

    // MME fields (used when kind == kNormal && engine_group == kScalGroupMme):
    const MmeDescriptorTemplate* mme_tmpl = nullptr;
    uint64_t mme_addr_a     = 0ULL;
    uint64_t mme_addr_b     = 0ULL;
    uint64_t mme_addr_c     = 0ULL;
    uint64_t mme_addr_cout1 = 0ULL;

    // Custom MME ARC op9 dynamic MoE wave spec (non-owning; used when kind == ChainOpKind::kWaveMmeOp9):
    const WaveMmeOp9ChainSpec* wave_op9 = nullptr;

    // Explicit 24-SOB wait bitmask (bits [0..15] = TPC SOBs 0..15, bits [16..23] = MME SOBs 0..7).
    // Active when `(flags & kChainOpExplicitSobSlots) != 0`.
    uint32_t wait_sob_mask = 0u;

    // Optional exact MME memory footprint stamped by the PreparedChain planner. The engine may
    // omit a back-to-back MME EB only when both adjacent footprints are valid and prove that the
    // prior writes are disjoint from every current read/write range. Direct callers leave this
    // invalid and retain the legacy serialized behavior.
    struct MmeVaRange {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
    };
    std::array<MmeVaRange, 4> mme_b2b_reads{};
    std::array<MmeVaRange, 4> mme_b2b_writes{};
    uint8_t mme_b2b_read_count  = 0u;
    uint8_t mme_b2b_write_count = 0u;
    bool    mme_b2b_footprint_valid = false;
    TpcRowBalance row_balance{};

    // Dynamic HBM QMAN MME stage fields (used when kind == ChainOpKind::kDynHbmQmanMme):
    // Dispatches pre-allocated HBM QMAN stages via `EngCmdStaticDescV2(addr_index = 1)` relative
    // to `recipe_base[1] = mme_rw_qman_hbm_va`. Bits [0..1] select logical MME engines 0..1.
    uint32_t                mme_engine_mask = 0x3u;
    std::array<uint32_t, 2> dyn_qman_off    = {0u, 0u}; // 256B-aligned byte offset from recipe_base[1]
    std::array<uint32_t, 2> dyn_qman_size   = {0u, 0u}; // Stage byte size in [1..8191], 8B-aligned

    // Dynamic HBM QMAN TPC execute/skip trigger fields (used when `(flags & kChainOpDynHbmTpcTrigger) != 0`):
    // Shared across all active TPC engines via `EngCmdStaticDescV2(addr_index = 1)` relative to
    // `recipe_base[1] = tpc_rw_qman_hbm_va`.
    uint32_t                dyn_tpc_qman_off  = 0u;     // 256B-aligned byte offset from TPC recipe_base[1]
    uint32_t                dyn_tpc_qman_size = 0u;     // Stage byte size in [8..8184], 8B-aligned

    // In-chain RoCEv2 doorbell + kSob wait spec (used when kind == ChainOpKind::kRoceInChainAr):
    const RoceInChainArOpSpec* roce_inchain_ar = nullptr;
};

namespace detail {
struct ChainOpSpecLayoutProbe {
    uint8_t                      engine_group;
    ChainBarrierMode             wait_before;
    bool                         signal_after;
    uint8_t                      tpc_start_engine;
    uint8_t                      flags;
    ChainOpKind                  kind;
    uint8_t                      signal_sob_slot;
    uint8_t                      reserved_pad_;
    TpcLaunchParams              tpc;
    const MmeDescriptorTemplate* mme_tmpl;
    uint64_t                     mme_addr_a;
    uint64_t                     mme_addr_b;
    uint64_t                     mme_addr_c;
    uint64_t                     mme_addr_cout1;
    const WaveMmeOp9ChainSpec*   wave_op9;
    uint32_t                     wait_sob_mask;
    std::array<ChainOpSpec::MmeVaRange, 4> mme_b2b_reads;
    std::array<ChainOpSpec::MmeVaRange, 4> mme_b2b_writes;
    uint8_t                      mme_b2b_read_count;
    uint8_t                      mme_b2b_write_count;
    bool                         mme_b2b_footprint_valid;
    TpcRowBalance                row_balance;
    uint32_t                     mme_engine_mask;
    std::array<uint32_t, 2>      dyn_qman_off;
    std::array<uint32_t, 2>      dyn_qman_size;
    uint32_t                     dyn_tpc_qman_off;
    uint32_t                     dyn_tpc_qman_size;
    const RoceInChainArOpSpec*   roce_inchain_ar;
};
static_assert(sizeof(ChainOpSpec) == sizeof(ChainOpSpecLayoutProbe),
              "ChainOpSpec layout must match ChainOpSpecLayoutProbe (signal_sob_slot in padding; wait_sob_mask appended)");
// Variable 256B-aligned byte-offset ring allocator for asynchronous transient ECB images.
// Eliminates fixed-slot internal fragmentation (e.g. 120 KiB chains wasting 1 MiB slots) and
// tracks exact in-flight byte spans against monotonic compute0 completion group targets.
struct TempEcbRing {
    struct Span {
        uint32_t beg    = 0u;
        uint32_t end    = 0u;
        uint64_t target = 0ULL;
    };
    struct Reservation {
        uint32_t beg      = 0u;
        uint32_t end      = 0u;
        uint64_t wait_tgt = 0ULL;
    };

    uint32_t         cursor    = 0u;
    bool             monotonic = true;
    std::deque<Span> inflight;

    void clear() noexcept {
        cursor    = 0u;
        monotonic = true;
        inflight.clear();
    }
    bool empty() const noexcept { return inflight.empty(); }
    size_t size() const noexcept { return inflight.size(); }

    uint64_t max_target() const noexcept {
        if (inflight.empty()) return 0ULL;
        if (monotonic) return inflight.back().target;
        uint64_t t = 0ULL;
        for (const auto& sp : inflight) {
            if (sp.target > t) t = sp.target;
        }
        return t;
    }

    // Computes the next contiguous 256B-aligned span `[beg, end)` inside `[0, ring_bytes)` and
    // the highest in-flight completion target overlapping `[beg, end)` (0 if immediately free).
    // Does not mutate ring state so a failed wait/submit leaves the ring uncorrupted.
    Reservation reserve(uint32_t ring_bytes, uint32_t alloc_bytes) const noexcept {
        if (ring_bytes == 0u || alloc_bytes == 0u || alloc_bytes > ring_bytes) {
            return Reservation{0u, 0u, 0ULL};
        }
        uint32_t beg = cursor;
        if (beg > ring_bytes || beg + alloc_bytes > ring_bytes) {
            beg = 0u;
        }
        const uint32_t end = beg + alloc_bytes;
        uint64_t wait_tgt = 0ULL;
        for (const auto& sp : inflight) {
            if (sp.beg < end && beg < sp.end) {
                if (sp.target > wait_tgt) wait_tgt = sp.target;
            }
        }
        return Reservation{beg, end, wait_tgt};
    }

    void retire_up_to(uint64_t completed_target) noexcept {
        while (!inflight.empty() && inflight.front().target <= completed_target) {
            inflight.pop_front();
        }
        if (!monotonic) {
            for (auto it = inflight.begin(); it != inflight.end(); ) {
                if (it->target <= completed_target) {
                    it = inflight.erase(it);
                } else {
                    ++it;
                }
            }
            if (inflight.empty()) monotonic = true;
        }
    }

    void commit(uint32_t ring_bytes, uint32_t beg, uint32_t end, uint64_t target) {
        if (!inflight.empty() && target < inflight.back().target) {
            monotonic = false;
        }
        cursor = (end >= ring_bytes) ? 0u : end;
        inflight.push_back(Span{beg, end, target});
    }
};
} // namespace detail

struct ChainBuildOptions {
    bool use_tpc_auto_signal           = true;  // Use native TPC QM_SYNC_OBJECT_ADDR (+1) instead of MSG_LONG
    bool enable_shadow_preload         = true;  // Pre-load next op's registers before MON_ARM + FENCE
    bool omit_mme_qman_delay           = true;  // Skip redundant 16B CP_FENCE2 self-fence inside chained MME ops (verified bit-exact -12 ns/op on Card 4; set false to retain)
    bool in_chain_sob_reset            = true;  // Auto-zero touched SOBs inside chain tail (re-entrant safe)
    bool initial_cold_icache           = true;  // Invalidate TPC I-cache (0x0F) on each TPC's first op & ISA switch
    // Fable Wave 2 #12 (opt-in default false so direct callers relying on `kNone` local-engine
    // NOP EB=1 ordering on TPC 0, e.g. `step_executor.cpp`, never lose serialization!).
    // When true, auto-rotates single-box TPC ops explicitly tagged with `kChainOpSameGroupAsPrev`
    // (without `kChainOpExplicitTpcStart`) across idle TPC engines within the same barrier group.
    bool rotate_single_box_tpc         = false;
    // Wave 23 Pillar 1 opt-in QMAN shadow-preload, MME HW auto-signal, and packet compaction flags
    // (default false so all existing tests retain bit-exact legacy QMAN packets unless opted in):
    bool enable_tpc_shadow_preload_fix = false; // Omit spurious NOP(EB=1) after kRegTpcExecute when single_box_auto && enable_shadow_preload
    bool enable_mme_hw_autosignal      = false; // Restore native MME SyncObject auto-signal (dw[80..82]) instead of blocking MSG_LONG(EB=1)
    bool enable_qman_compaction        = false; // Collapse 10 TPC box WREG32s -> 3 pkts & 3 contiguous MME WREG_BULKs -> 1 WREG_BULK(0xB008, 91 QW)
    bool enable_qman_delta_compaction  = false; // Wave 24 T1-04: per-engine delta-register elision + shared broadcast TPC descriptors (2.5x-5x smaller ECB footprint)
    bool enable_mme_b2b_no_eb          = false; // Omit inter-op MME EB only for planner-verified disjoint VA footprints
    bool enable_tpc_icache_prefetch    = false; // Program unsecured ICACHE_BASE_ADDERESS + TPC_CMD prefetch bit on cold switch
    bool enable_smart_cache_inv        = false; // Honor per-op `kChainOpSkipDltCacheInv` / `kChainOpSkipDcacheInv` (never skips I-cache or first-op invalidates)
    // Minimum free bytes to preserve in the HBM chain slab when staging this chain (0 = always try HBM slab first).
    uint64_t min_hbm_slab_free_bytes   = 0ULL;
    // Device HBM base VA bound to MME `recipe_base[1]` whenever `ChainOpKind::kDynHbmQmanMme` is present.
    // MUST reside in `hbm_shared` sharing exact hi32 with `mme_exec_dev_va` (never host_shared / HostEcbArena).
    uint64_t mme_rw_qman_hbm_va        = 0ULL;
    // Device HBM base VA bound to TPC `recipe_base[1]` whenever `kChainOpDynHbmTpcTrigger` is present.
    // MUST reside in `hbm_shared` sharing exact hi32 with `tpc_exec_dev_va` (never host_shared / HostEcbArena).
    uint64_t tpc_rw_qman_hbm_va        = 0ULL;
};

// Deterministic TPC engine assignment result for a single `ChainOpSpec` (Fable Wave 2 #12).
// Shared verbatim between `DirectScalCard::prepare_chain`, `banz_pchain_adapter.hpp`, and CTests.
struct TpcChainBoxAssignment {
    uint32_t total_boxes    = 0u;    // Saturated at `n_tpc + 1` when > n_tpc
    uint32_t start_engine   = 0u;    // Assigned TPC index for box 0 (`0 <= start_engine < n_tpc`)
    uint32_t active_engines = 0u;    // Distinct TPCs occupied (`min(total_boxes, n_tpc)`)
    uint32_t engine_mask    = 0u;    // Exact bitmask of occupied TPC engines (bit `t` = TPC `t`)
    bool     rotated        = false; // True if single-box auto-rotation moved box 0 off TPC 0
    bool     out_of_range   = false; // True if `kChainOpExplicitTpcStart` had `tpc_start_engine >= n_tpc`
};

// Computes exact TPC start engine and occupied engine bitmask for `op`, updating `io_group_cursor`.
// - Resets `io_group_cursor` to 0 whenever `(op.flags & kChainOpSameGroupAsPrev) == 0`.
// - If `kChainOpExplicitTpcStart` is set, pins exact `tpc_start_engine` (sets `out_of_range = true`
//   with `active_engines = 0, engine_mask = 0` when `tpc_start_engine >= n_tpc`, fail-closed).
// - Else if `rotate_single_box_tpc && (flags & kChainOpSameGroupAsPrev) && total_boxes == 1`,
//   rotates box 0 to `io_group_cursor % n_tpc` and increments cursor.
// - Otherwise preserves legacy start engine 0 (safe for dependent `kNone` chains and multi-box ops).
TpcChainBoxAssignment assign_chain_tpc_engines(const ChainOpSpec& op,
                                               uint32_t n_tpc,
                                               bool rotate_single_box_tpc,
                                               uint32_t& io_group_cursor) noexcept;

// Persistent single-doorbell multi-op TPC/MME execution image built on Gaudi 2 hardware SOB+MON+FENCE.
// Opt-in companion to single-op PreparedLaunch; runs an entire DAG under ONE outer ALLOC_BARRIER_V2.
struct PreparedChain {
    void*    tpc_scal_buf       = nullptr;
    void*    mme_scal_buf       = nullptr;
    ChainSlabAllocator::Block tpc_slab_block{};  // set instead of tpc_scal_buf when the image lives in a chain slab
    ChainSlabAllocator::Block mme_slab_block{};
    void*    owner_scal         = nullptr;
    uint64_t owner_instance_id  = 0ULL;
    uint64_t kernel_epoch       = 0ULL;

    uint64_t tpc_exec_dev_va    = 0ULL;
    uint64_t tpc_rw_qman_hbm_va = 0ULL; // HBM-only base VA bound to TPC recipe_base[1] (0 = unused)
    uint32_t tpc_dyn_core_addr  = 0u;
    uint16_t tpc_stat_chunks    = 0u;
    uint16_t tpc_eng_off_chunks = 0u;
    uint32_t tpc_image_bytes    = 0u;
    bool     tpc_single_static  = true;

    uint64_t mme_exec_dev_va    = 0ULL;
    uint64_t mme_rw_qman_hbm_va = 0ULL; // HBM-only base VA bound to MME recipe_base[1] (0 = unused)
    uint32_t mme_dyn_core_addr  = 0u;
    uint16_t mme_stat_chunks    = 0u;
    uint16_t mme_eng_off_chunks = 0u;
    uint32_t mme_image_bytes    = 0u;
    bool     mme_single_static  = true;

    uint32_t op_count           = 0u;
    uint32_t tpc_op_count       = 0u;
    uint32_t mme_op_count       = 0u;
    uint32_t wave_op9_count     = 0u; // Number of ChainOpKind::kWaveMmeOp9 ops compiled into MME Static ECB
    uint32_t dyn_hbm_qman_count = 0u; // Number of ChainOpKind::kDynHbmQmanMme ops compiled into MME Static ECB
    uint32_t dyn_hbm_tpc_count  = 0u; // Number of kChainOpDynHbmTpcTrigger ops compiled into TPC Static ECB
    uint32_t barrier_count      = 0u; // Direct QMAN SOB+MON+FENCE waits + op9 hardware SOB waits inside chain
    bool     in_chain_sob_reset = true;
    std::vector<uint16_t> used_sobs;
    uint32_t mme_eb_emitted     = 0u; // Copied from CompiledChainImages (diagnostic)
    uint32_t mme_eb_elided      = 0u;
    uint32_t mme_eb_deferred    = 0u;

    bool has_tpc() const noexcept { return tpc_exec_dev_va != 0ULL && tpc_image_bytes != 0u; }
    bool has_mme() const noexcept { return mme_exec_dev_va != 0ULL && mme_image_bytes != 0u; }
    bool valid()   const noexcept { return op_count > 0u && (has_tpc() || has_mme()); }
};

// Pure-CPU hardware Sync Manager topology descriptor matching `DirectScalCard::ChainSyncState`.
// Powers both `DirectScalCard::prepare_chain` and standalone CPU compilation/unit tests.
// Wave 23 v2: 24-SOB pool (`16` TPC SOBs + `8` MME SOBs) inside one `msb_sid` group (`[2536..2559]`
// on SM1 `network_gp_sos_2`), preserving legacy top-6 IDs `tpc_sobs[0..3]=2554..2557`,
// `mme_sobs[0..1]=2558..2559` for 100% backwards compatibility with Wave 19/20 tests & EDMA/RoCE ranges.
struct ChainSyncConfig {
    static constexpr uint32_t kNumTpcSobs = 16u;
    static constexpr uint32_t kNumMmeSobs = 8u;
    static constexpr uint32_t kTotalSobs  = kNumTpcSobs + kNumMmeSobs; // 24
    uint32_t sm_index                 = 1u; // Gaudi 2 SM1 (`dcore = 1`)
    uint64_t sm_base_addr             = 0x1000007FFC300000ULL;
    uint32_t num_tpc                  = 24u;
    uint32_t num_mme                  = 2u;
    uint32_t tpc_sink_sob_lbw         = 0xFC107FC0u;
    uint16_t tpc_sobs[kNumTpcSobs]    = {
        2554u, 2555u, 2556u, 2557u, 2542u, 2543u, 2544u, 2545u,
        2546u, 2547u, 2548u, 2549u, 2550u, 2551u, 2552u, 2553u
    };
    uint16_t mme_sobs[kNumMmeSobs]    = {
        2558u, 2559u, 2536u, 2537u, 2538u, 2539u, 2540u, 2541u
    };
    uint16_t mon_tpc[24]              = {
        358u, 359u, 360u, 361u, 362u, 363u, 364u, 365u,
        366u, 367u, 368u, 369u, 370u, 371u, 372u, 373u,
        374u, 375u, 376u, 377u, 378u, 379u, 380u, 381u
    };
    uint16_t mon_mme[2]               = {382u, 383u};
};

// Compile-time SOB binding stamped for one `ChainOpKind::kWaveMmeOp9` op inside `PreparedChain`.
struct WaveOp9CompiledBinding {
    size_t   op_index            = 0u;
    uint32_t ctrl_core_addr      = 0u;
    uint8_t  sob_dcore           = 0u;
    uint16_t sob_id              = 0u;
    uint16_t sob_target          = 0u;
    bool     wait_sob            = false;
    uint8_t  wave_epoch          = 0u;
    uint8_t  abi_version         = 3u;
    uint32_t num_slots           = 0u;
    uint32_t v5_flags            = 0u;
    uint64_t active_slots_hbm_va = 0ULL;
    uint64_t tier_tmpl_table_va  = 0ULL;
};

// Pure-CPU compiled Static+Dynamic ECB images & metadata produced by `compile_chain_images()`.
struct CompiledChainImages {
    std::vector<uint8_t> tpc_img;
    uint16_t tpc_stat_chunks    = 0u;
    uint16_t tpc_eng_off_chunks = 0u;
    bool     tpc_single_static  = true;

    std::vector<uint8_t> mme_img;
    uint16_t mme_stat_chunks    = 0u;
    uint16_t mme_eng_off_chunks = 0u;
    bool     mme_single_static  = true;

    uint32_t op_count           = 0u;
    uint32_t tpc_op_count       = 0u;
    uint32_t mme_op_count       = 0u;
    uint32_t wave_op9_count     = 0u;
    uint32_t dyn_hbm_qman_count = 0u;
    uint64_t mme_rw_qman_hbm_va = 0ULL;
    uint32_t dyn_hbm_tpc_count  = 0u;
    uint64_t tpc_rw_qman_hbm_va = 0ULL;
    uint32_t barrier_count      = 0u;
    uint32_t tpc_sob_rollovers  = 0u;
    bool     in_chain_sob_reset = true;
    std::vector<uint16_t> used_sobs;
    std::vector<WaveOp9CompiledBinding> wave_op9_bindings;
    // MME engine-barrier accounting (diagnostic only; never alters emitted bytes).
    uint32_t mme_eb_emitted     = 0u; // MME QMAN control packets emitted with EB=1
    uint32_t mme_eb_elided      = 0u; // MME commits whose deferred EB was proven unnecessary
    uint32_t mme_eb_deferred    = 0u; // Non-signaling MME op ends deferred to the next commit
    uint32_t roce_inchain_ar_count = 0u; // Number of ChainOpKind::kRoceInChainAr ops compiled on TPC0
    std::vector<CompiledRoceInChainArBinding> roce_inchain_ar_bindings;
};

// Byte-level pre-flight verifier for any `PreparedChain` MME Static ECB image containing `op9`
// (`ECB_CMD_BANZ_MOE_EXEC`) commands. Proves:
//   - Dynamic ECB chunk 0 is `NOP(yield=0, switch_cq=1)` with valid 256B LIST_SIZE,
//   - Zero Static ECB commands straddle 256B chunk boundaries,
//   - Every `op9` has `SWTC=0, YIELD=0` (no mid-chain SWTC per internal P2-11), valid 8B-aligned
//     `ctrl_core_addr` in `[0x40000000..0x7FFFFFFF]`, exact `cpu_index == e`, and is immediately
//     preceded by a `STATIC_DESC_V2` with ZERO writes to `0xB004` (`MME_CTRL_LO_CMD`),
//   - QMAN `SWTC=1` appears ONLY on the very last QMAN packet of each MME engine!
bool verify_chain_mme_op9_ecb_image(const std::vector<uint8_t>& mme_img,
                                    uint16_t mme_stat_chunks,
                                    uint16_t mme_eng_off_chunks,
                                    uint32_t num_mme,
                                    uint32_t expected_op9_cmds_per_eng,
                                    uint8_t min_abi_version,
                                    std::string* err_msg = nullptr);
bool verify_chain_mme_op9_ecb_image(const std::vector<uint8_t>& mme_img,
                                    uint16_t mme_stat_chunks,
                                    uint16_t mme_eng_off_chunks,
                                    uint32_t num_mme,
                                    uint32_t expected_op9_cmds_per_eng,
                                    uint8_t min_abi_version,
                                    std::string* err_msg,
                                    bool allow_v5_dyn_standalone_op9);
bool verify_chain_mme_op9_ecb_image_per_eng(const std::vector<uint8_t>& mme_img,
                                            uint16_t mme_stat_chunks,
                                            uint16_t mme_eng_off_chunks,
                                            uint32_t num_mme,
                                            const std::array<uint32_t, 2>& expected_op9_cmds_per_eng,
                                            uint8_t min_abi_version,
                                            std::string* err_msg = nullptr,
                                            bool allow_v5_dyn_standalone_op9 = false,
                                            bool even_odd_2mme = false,
                                            bool wave_loop_single_op9 = false,
                                            bool has_dyn_hbm_qman = false);

// fw_v1.5 wave-loop spec gate shared by `compile_chain_images` and `encode_wave_op9_ctrl_block`.
// `ctrl_flags` is the merged ABI v5 ctrl flag word that will be written to the control block.
// Returns true when `spec.wave_loop_single_op9 == false` and no wave-loop bit is set, or when every
// wave-loop requirement holds; otherwise writes an actionable reason to `err_msg`.
bool validate_wave_loop_single_op9(const WaveMmeOp9ChainSpec& spec,
                                   uint32_t ctrl_flags,
                                   std::string* err_msg = nullptr);

// Pure-CPU `PreparedChain` compiler supporting interleaved normal TPC ops, normal MME ops,
// and `ChainOpKind::kWaveMmeOp9` dynamic MoE waves inside ONE unbroken single-barrier chain.
bool compile_chain_images(const std::vector<ChainOpSpec>& ops,
                          const ChainSyncConfig& sync_cfg,
                          const ChainBuildOptions& opts,
                          CompiledChainImages& out,
                          std::string* err_msg = nullptr);

// Builds the single outer-barrier (`outer_bar == 1`, `fences == 0`, `256 B`) Compute Scheduler CCB
// for a `PreparedChain` (`ALLOC_BARRIER_V2` -> `UPDATE_RECIPE_BASE_V2` + `DISPATCH_ECB_V3` for TPC
// and/or MME -> `DISPATCH_BARRIER` -> `pad_to_256`).
bool build_prepared_chain_single_ccb(const PreparedChain& ch,
                                     uint8_t cg_index,
                                     uint16_t barrier_target_all,
                                     uint32_t cmd_align,
                                     CommandStreamBuilder& out_ccb,
                                     std::string* err_msg = nullptr);

// Opaque reusable scratch buffers for `compile_chain_images` (defined in `hw_direct_scal.cpp`).
struct ChainCompileScratch;
struct ChainCompileScratchDeleter {
    void operator()(ChainCompileScratch* p) const noexcept;
};

// Thread-safety: single-owner-thread per DirectScalCard instance (except atomic poisoned_ reads/latches).
class DirectScalCard {
public:
    DirectScalCard() = default;
    ~DirectScalCard();

    DirectScalCard(const DirectScalCard&) = delete;
    DirectScalCard& operator=(const DirectScalCard&) = delete;

    // Default fail-closed module allowlist (internal A P1-11): Node A ONLY (`4,5,6,7`).
    // Modules 0..3 (live Node B) are refused unless `BANZ_ALLOWED_MODULES` overrides explicitly.
    static constexpr const char* kDefaultAllowedModules = "4,5,6,7";
    static bool is_module_allowed(uint32_t module_id,
                                  const char* allowlist_override = nullptr,
                                  std::string* reason = nullptr);

    bool open(uint32_t module_id, std::string* err_msg = nullptr);
    void close() noexcept;
    bool is_open() const noexcept { return fd_ >= 0 && scal_ != nullptr; }

    // Cross-rank abort & poison control (internal A P0-4).
    // Once a CG wait times out or observes peer abort, `poisoned_` latches true and all
    // subsequent `submit_*` / `launch_*` / `prepare_*` calls fail closed until `close()` + reopen.
    void set_abort(AbortCoordinator* ac, uint64_t epoch) noexcept {
        abort_ = ac;
        abort_epoch_ = epoch;
    }
    const AbortCoordinator* abort_coordinator() const noexcept { return abort_; }
    uint64_t abort_epoch() const noexcept { return abort_epoch_; }
    bool poisoned() const noexcept { return poisoned_.load(std::memory_order_acquire); }
    void mark_poisoned() noexcept { poisoned_.store(true, std::memory_order_release); }

    // Kernel hot-swap I-cache invalidation + stale `PreparedLaunch` epoch fence.
    // Forces `TPC_CMD` bit 0 (`icache_invalidate=1`) across all 24 TPCs on the next launch
    // and invalidates any previously prepared launch bound to an older `kernel_epoch_`.
    void invalidate_tpc_icache() noexcept {
        last_tpc_isa_va_ = 0ULL;
        ++kernel_epoch_;
    }
    uint64_t kernel_epoch() const noexcept { return kernel_epoch_; }
    uint64_t last_tpc_isa_va() const noexcept { return last_tpc_isa_va_; }
    uint64_t last_recipe_base0_tpc() const noexcept { return last_recipe_base0_tpc_; }
    uint64_t last_recipe_base0_mme() const noexcept { return last_recipe_base0_mme_; }
    uint64_t last_recipe_base1_mme() const noexcept { return last_recipe_base1_mme_; }
    uint64_t last_recipe_base2_mme() const noexcept { return last_recipe_base1_mme_; }
    // Kept intact for ABI/caller compatibility and intra-CCB `enqueue_prepared` / `enqueue_chain`
    // batching. Standalone sync launches (`launch_tpc_sync`, `launch_mme_sync`,
    // `launch_prepared_sync`, `launch_chain_sync`) emit `UPDATE_RECIPE_BASE_V2` unconditionally
    // (Pass-7 P0-1) and `submit_compute_ccb` clears these trackers automatically.
    void reset_recipe_base_trackers() noexcept {
        last_recipe_base0_tpc_ = 0ULL;
        last_recipe_base1_tpc_ = 0ULL;
        last_recipe_base0_mme_ = 0ULL;
        last_recipe_base1_mme_ = 0ULL;
    }

    uint32_t module_id() const noexcept { return module_id_; }
    uint64_t sram_base_addr() const noexcept { return sram_base_addr_; }
    // Kept `uint32_t` to match `scal_get_sram_size` ABI and preserve zero-warning `%u` format
    // compatibility in `tools/banz_gate_bench.cpp` (implicitly widens to `uint64_t`).
    uint32_t sram_size_bytes() const noexcept { return sram_size_bytes_; }
    std::optional<SramWindow> query_sram_window() const noexcept;
    int      fd() const noexcept { return fd_; }
    void*    scal_handle() const noexcept { return scal_; }
    uint64_t scal_instance_id() const noexcept { return scal_instance_id_; }
    ScalBgWorkV2Fn scal_bg_work_v2_fn() const noexcept;

    uint32_t tpc_completions() const noexcept { return tpc_completions_; }
    uint32_t mme_completions() const noexcept { return mme_completions_; }
    uint32_t edma_completions() const noexcept { return edma_completions_; }
    uint32_t rot_completions() const noexcept { return rot_completions_; }
    uint32_t tpc_sink_sob_lbw() const noexcept { return tpc_sink_sob_lbw_; }
    TpcBinningInfo tpc_binning() const noexcept { return tpc_binning_; }

    // Device HBM allocation & mapping via hlthunk
    HbmAlloc alloc_hbm(uint64_t bytes, std::string* err_msg = nullptr);
    void     free_hbm(HbmAlloc& alloc) noexcept;

    // Host memory PMMU mapping via hlthunk_host_memory_map (for Host-ECB & FastArShm POSIX SHM)
    uint64_t map_host(void* host_ptr, uint64_t bytes, std::string* err_msg = nullptr);
    void     unmap_host(uint64_t dev_va) noexcept;

    // Synchronous PDMA transfers (host_dev_va must come from map_host() or host_shared pool)
    bool memcpy_h2d(uint64_t dst_hbm_va, uint64_t src_host_dev_va, uint64_t bytes,
                    double* elapsed_us = nullptr, std::string* err_msg = nullptr);
    bool memcpy_d2h(uint64_t dst_host_dev_va, uint64_t src_hbm_va, uint64_t bytes,
                    double* elapsed_us = nullptr, std::string* err_msg = nullptr);

    // Non-blocking PDMA submit + explicit wait (used by 4-card FastArShm Gate 2)
    bool submit_pdma_async(SchedPdmaDir dir, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                           uint64_t* out_target, std::string* err_msg = nullptr);
    bool wait_pdma_cg(SchedPdmaDir dir, uint64_t target, double timeout_ms = 5000.0, std::string* err_msg = nullptr);
    // True once the PDMA stream of `dir` completed `target`. Never waits, and a miss does not poison the card, which a
    // timed out wait_pdma_cg does. compute_busy: compute0 still runs something. Owner thread only.
    bool pdma_cg_reached(SchedPdmaDir dir, uint64_t target) noexcept;
    bool compute_busy() noexcept;
    bool wait_compute_cg(uint64_t target, double timeout_ms = 5000.0, std::string* err_msg = nullptr);

    // Low-level compute0 CCB submission accessors (used by PreparedChain and custom batch builders).
    uint32_t compute_cg_index() const noexcept { return compute_.cg_index; }
    uint64_t compute_cg_target() const noexcept { return compute_.cg_target; }
    uint32_t compute_cmd_align() const noexcept { return compute_.cmd_align; }
    uint32_t compute_sub_align() const noexcept { return compute_.sub_align; }
    uint16_t compute_barrier_target_all() const noexcept { return compute_all_barrier_target(); }
    bool     compute_force_order() const noexcept { return compute_.force_order; }
    uint32_t compute_force_order_inc() const noexcept { return compute_.fo_inc; }
    // Submits a caller-built raw CCB on `compute0` and conservatively clears
    // `last_recipe_base0_*_` trackers (Pass-7 P0-1) so external recipe-base updates
    // inside custom CCBs cannot leave host trackers stale for later `enqueue_*` calls.
    bool     submit_compute_ccb(const std::vector<uint8_t>& pkt,
                                uint64_t* out_target,
                                double* submit_us = nullptr,
                                std::string* err_msg = nullptr);

    // Persistent launch images: stage ECB + Static QMAN payload ONCE into HBM at prepare time,
    // then dispatch repeatedly with ZERO per-step PDMA (`stage_us == 0.0`, internal A P0-1).
    bool prepare_tpc_launch(const TpcLaunchParams& params,
                            PreparedLaunch& out,
                            std::string* err_msg = nullptr,
                            bool invalidate_icache = true);
    bool prepare_mme_launch(const MmeDescriptorTemplate& tmpl,
                            uint64_t addr_a,
                            uint64_t addr_b,
                            uint64_t addr_c,
                            PreparedLaunch& out,
                            std::string* err_msg = nullptr,
                            uint64_t addr_cout1 = 0ULL);
    void free_prepared_launch(PreparedLaunch& pl) noexcept;

    // Gives every kept launch buffer back to SCAL and returns the released bytes. Call it before measuring or
    // coalescing the shared pool.
    uint64_t trim_launch_buffers() noexcept;

    // Sets aside `total_bytes` of the shared HBM pool for chain images, as slabs of at most `max_slab_bytes`
    // (one SCAL buffer each, so no slab crosses an ARC window). Later chains are placed by the engine instead of
    // SCAL's hole walk and fall back to their own SCAL buffer when the slabs are full. Call after open(); returns
    // false with `err_msg` when SCAL cannot give the memory (slabs already taken stay in use).
    bool reserve_chain_slabs(uint64_t total_bytes, uint64_t max_slab_bytes, std::string* err_msg = nullptr);
    ChainSlabAllocator::Stats chain_slab_stats() const noexcept { return chain_slab_.stats(); }

    // Appends optional `UPDATE_RECIPE_BASE_V2` + `DISPATCH_COMPUTE_ECB_LIST_V3` into `ccb`
    // (zero PDMA). Updates `last_recipe_base0_*` (and `last_tpc_isa_va_` for TPC) so a
    // following normal launch can never skip `UPDATE_RECIPE_BASE_V2` (internal A R1).
    // Fails closed if `poisoned_`, `pl.kernel_epoch != kernel_epoch_`, owning `scal_`
    // mismatch, cold launch on a warm-only TPC image, or non-zero `expected_code_hash` mismatch.
    bool enqueue_prepared(CommandStreamBuilder& ccb,
                          const PreparedLaunch& pl,
                          std::string* err_msg = nullptr,
                          uint64_t expected_code_hash = 0ULL);

    // Dispatches a persistent `PreparedLaunch` synchronously with ZERO per-step PDMA copy.
    // Automatically selects the warm static ECB variant (skipping `TPC_CMD` bit 0) on
    // repeated TPC launches of the same kernel VA within the same `kernel_epoch_`.
    bool launch_prepared_sync(const PreparedLaunch& pl,
                              LaunchTimingUs* timing = nullptr,
                              std::string* err_msg = nullptr,
                              uint64_t expected_code_hash = 0ULL);
    // Asynchronous variant of launch_prepared_sync on force-ordered compute0 (zero host wait;
    // falls back to launch_prepared_sync if !has_async_chain()).
    bool launch_prepared_async(const PreparedLaunch& pl,
                               std::string* err_msg = nullptr,
                               uint64_t expected_code_hash = 0ULL);

    // Opt-in multi-op hardware SOB+Monitor+FENCE chaining API (PreparedChain).
    // Packs N back-to-back TPC and/or MME ops into at most 2 multi-chunk per-engine Static ECBs
    // (1 TPC, 1 MME) synchronized via owned same-SM Sync Manager monitors and QMAN CP_FENCE3,
    // bypassing per-op Scheduler ARC ALLOC_BARRIER_V2 / DISPATCH_BARRIER round-trips.
    bool     has_qman_chain_sync() const noexcept { return chain_sync_.ready; }
    // Lazily initializes PreparedChain Sync Manager state (`chain_sync_.num_tpc` / `num_mme`).
    bool     init_chain_sync(std::string* err_msg = nullptr);
    // Lazily initializes and exports the active `ChainSyncConfig` for clean Host-ECB compilers.
    bool     get_chain_sync_config(ChainSyncConfig& out, std::string* err_msg = nullptr);
    // Compiles Static+Dynamic ECB images using this card's active `ChainSyncConfig` and scratch
    // buffers, arming any active device timestamp probe around compilation.
    bool     compile_chain_images(const std::vector<ChainOpSpec>& ops,
                                  const ChainBuildOptions& opts,
                                  CompiledChainImages& out,
                                  std::string* err_msg = nullptr);
    // Exact SCAL `numEngines` used by `prepare_chain` (falls back to `*_completions_` before init).
    uint32_t chain_num_tpc() const noexcept {
        return chain_sync_.ready ? chain_sync_.num_tpc : tpc_completions_;
    }
    uint32_t chain_num_mme() const noexcept {
        return chain_sync_.ready ? chain_sync_.num_mme : mme_completions_;
    }
    bool prepare_chain(const std::vector<ChainOpSpec>& ops,
                       PreparedChain& out,
                       const ChainBuildOptions& opts = {},
                       std::string* err_msg = nullptr);
    void free_prepared_chain(PreparedChain& ch) noexcept;
    // Allocates a 256B-aligned dynamic HBM QMAN buffer in `hbm_shared` (tries `hbm_shared_pool_`
    // first, falling back to `chain_slab_` so it always shares exact hi32 with `mme_exec_dev_va`).
    bool alloc_hbm_shared_qman(size_t bytes,
                               void*& out_scal_buf,
                               ChainSlabAllocator::Block& out_slab_blk,
                               uint64_t& out_dev_va,
                               uint32_t& out_core_addr,
                               std::string* err_msg = nullptr);
    void free_hbm_shared_qman(void*& scal_buf, ChainSlabAllocator::Block& slab_blk) noexcept;
    // Stages an MME chain image strictly in `hbm_shared` (host spill forbidden) so `mme_exec_dev_va`
    // shares exact hi32 with `mme_rw_qman_hbm_va` for `kDynHbmQmanMme` chains.
    bool stage_hbm_mme_chain_image(const std::vector<uint8_t>& mme_img,
                                   PreparedChain& out,
                                   std::string* err_msg = nullptr);
    // Stages a TPC chain image strictly in `hbm_shared` (host spill forbidden) so `tpc_exec_dev_va`
    // shares exact hi32 with `tpc_rw_qman_hbm_va` for `kChainOpDynHbmTpcTrigger` chains.
    bool stage_hbm_tpc_chain_image(const std::vector<uint8_t>& tpc_img,
                                   PreparedChain& out,
                                   std::string* err_msg = nullptr);
    // Emits UPDATE_RECIPE_BASE_V2 + DISPATCH_COMPUTE_ECB_LIST_V3 (TPC and/or MME) into `ccb`.
    // Requires `ch.in_chain_sob_reset == true` (rejects `false` fail-closed to prevent host LBW SOB
    // zeroing from racing with prior in-flight chains; use `launch_chain_sync` for `in_chain_sob_reset=false`).
    // Caller wraps this inside a single outer ALLOC_BARRIER_V2 / DISPATCH_BARRIER pair.
    bool enqueue_chain(CommandStreamBuilder& ccb,
                       const PreparedChain& ch,
                       std::string* err_msg = nullptr);
    bool launch_chain_sync(const PreparedChain& ch,
                           LaunchTimingUs* timing = nullptr,
                           std::string* err_msg = nullptr,
                           double timeout_ms = 5000.0);
    // Compiles and executes a transient multi-op chain synchronously using the pre-allocated
    // host_shared ECB staging buffer (`ecb_size_`, default 64 MiB via BANZ_TEMP_ECB_MIB in [4, 128] MiB
    // with graceful fallback down to 4 MiB) with zero SCAL pool allocations.
    bool launch_temp_chain_sync(const std::vector<ChainOpSpec>& ops,
                                const ChainBuildOptions& opts = {},
                                std::string* err_msg = nullptr,
                                double timeout_ms = 5000.0);
    // Compiles and submits a transient multi-op chain asynchronously on force-ordered compute0
    // using a 256B-aligned variable byte-offset ring in host_shared (`ecb_size_`, default 64 MiB via
    // BANZ_TEMP_ECB_MIB in [4, 128] MiB) with direct zero-PDMA host_shared execution
    // (BANZ_TEMP_ECB_HOST_DIRECT=0 opts back into H2D staging) and non-blocking CG completion polling
    // (zero SCAL pool allocs, zero fixed-slot waste).
    // Falls back cleanly to `launch_temp_chain_sync` if `total_bytes > ring_bytes/2` or `!has_async_chain()`.
    bool launch_temp_chain_async(const std::vector<ChainOpSpec>& ops,
                                 const ChainBuildOptions& opts = {},
                                 std::string* err_msg = nullptr,
                                 double timeout_ms = 5000.0);
    // The CCB of `launch_chain_sync` (its own ALLOC_BARRIER_V2 / DISPATCH_BARRIER pair, one CCB a chain so
    // `compute_.cg_target` stays exact and the 64 KiB ring's credit check backpressures a long run) submitted with no
    // host wait. Takes chains prepared with `in_chain_sob_reset=true` only, and needs `has_async_chain()`.
    bool launch_chain_async(const PreparedChain& ch, std::string* err_msg = nullptr);
    // Packs `count` in-chain-SOB-reset PreparedChains into one or more minimal-padding CCB submits
    // (each keeping its own ALLOC_BARRIER_V2 / DISPATCH_BARRIER pair, incrementing cg_target by count).
    bool launch_chains_batch_async(const PreparedChain* const* chains, size_t count, std::string* err_msg = nullptr);
    uint64_t last_async_chain_target() const noexcept { return async_chain_target_; }
    // Waits for the last `launch_chain_async` (a completion group only grows, so every earlier chain is done too);
    // true at once when none is pending.
    bool wait_chain(std::string* err_msg = nullptr, double timeout_ms = 5000.0);
    // Async chains need the chain sync state and a force-ordered compute0 completion group, so back to back chain
    // barriers never overlap on the shared SOB pool.
    bool has_async_chain() const noexcept { return chain_sync_.ready && compute_.force_order; }

    // Builds the 256B-padded synchronous single-op compute0 CCB used by `launch_tpc_sync`,
    // `launch_mme_sync`, and `launch_prepared_sync`.
    // Pass-7 P0-1 (internal #43): ALWAYS emits `UPDATE_RECIPE_BASE_V2` unconditionally before
    // `ALLOC_BARRIER_V2` / `DISPATCH_COMPUTE_ECB_LIST_V3` regardless of `last_recipe_base0_*_`
    // so external/async chains can never leave hardware `recipe_base0` pointing at another image.
    bool build_sync_launch_ccb(uint8_t engine_group,
                               uint64_t exec_dev_va,
                               uint32_t dyn_core_addr,
                               uint16_t static_chunks,
                               bool single_static,
                               bool single_dynamic,
                               uint16_t eng_offset_chunks,
                               CommandStreamBuilder& out_ccb,
                               std::string* err_msg = nullptr) const;

    // Appends final `DISPATCH_BARRIER` + `pad_to_256()` for `launch_chain_sync`; if `ccb.has_error()`
    // is set, resets `last_recipe_base0_*_` trackers fail-closed (internal #44a P1-1) so unsubmitted
    // chain addresses can never suppress a subsequent `UPDATE_RECIPE_BASE_V2`.
    bool finalize_chain_sync_ccb(CommandStreamBuilder& ccb,
                                 std::string* err_msg = nullptr);

    // Direct-SCAL TPC kernel launch (Static + Dynamic ECB -> compute0 -> spin-wait).
    // Always emits `UPDATE_RECIPE_BASE_V2` unconditionally (Pass-7 P0-1).
    // `timing->total_us` honestly starts BEFORE `memcpy_h2d` staging (`timing->stage_us`).
    bool launch_tpc_sync(const TpcLaunchParams& params,
                         LaunchTimingUs* timing = nullptr,
                         std::string* err_msg = nullptr);

    // Direct-SCAL MME GEMM launch using offline-cached 182-DW descriptor template.
    // Always emits `UPDATE_RECIPE_BASE_V2` unconditionally (Pass-7 P0-1).
    // `timing->total_us` honestly starts BEFORE `memcpy_h2d` staging (`timing->stage_us`).
    bool launch_mme_sync(const MmeDescriptorTemplate& tmpl,
                         uint64_t addr_a,
                         uint64_t addr_b,
                         uint64_t addr_c,
                         LaunchTimingUs* timing = nullptr,
                         std::string* err_msg = nullptr,
                         uint64_t addr_cout1 = 0ULL);

    // Convenience host staging buffer (already mapped to device VA via host_shared pool)
    void*    scratch_host_ptr() const noexcept { return scratch_host_; }
    uint64_t scratch_dev_va() const noexcept { return scratch_dev_va_; }
    uint64_t scratch_bytes() const noexcept { return scratch_bytes_; }

private:
    struct StreamCtx {
        static constexpr uint32_t kCcbRingSize = 65536u;
        static_assert(kCcbRingSize > 0u && (kCcbRingSize & (kCcbRingSize - 1u)) == 0u,
                      "CCB ring size must be power of 2");
        void*    stream    = nullptr;
        void*    cg        = nullptr;
        void*    ccb_buf   = nullptr;
        uint8_t* ccb_host  = nullptr;
        uint32_t ccb_size  = kCcbRingSize;
        uint32_t ccb_pi    = 0u;
        uint32_t sub_align = 256u;
        uint32_t cmd_align = 256u;
        uint32_t cg_index  = 0u;
        uint64_t cg_target = 0u;
        bool     force_order = false;
        uint32_t fo_inc    = 0u;
        // Direct ~5 ns host-memory completion counter pointer (null => clean fallback to get_infoV3).
        const volatile uint64_t* host_fence_counter  = nullptr;
        bool                     host_fence_verified = false;
        // CCB credit ring, queued (completion target, packet starting PI).
        std::deque<std::pair<uint64_t, uint32_t>> inflight;
    };

    bool init_stream(StreamCtx& ctx, const char* stream_name, const char* cg_name, std::string* err_msg);
    bool submit_stream_ccb(StreamCtx& ctx, const std::vector<uint8_t>& pkt,
                           uint64_t* out_target, double* submit_us, std::string* err_msg,
                           uint64_t cg_inc = 1ULL);
    bool wait_stream_cg(StreamCtx& ctx, uint64_t target, double timeout_ms, std::string* err_msg);
    bool cg_reached(const StreamCtx& ctx, uint64_t target) noexcept;
    bool try_poll_compute_cg(uint64_t target, uint64_t* out_cur_val = nullptr) noexcept;

    bool build_tpc_image(const TpcLaunchParams& params,
                         bool invalidate_icache,
                         std::vector<uint8_t>& out_img,
                         uint32_t& out_dyn_off,
                         uint32_t& out_stat_off,
                         std::vector<uint32_t>* out_patch_offsets,
                         std::string* err_msg,
                         bool include_warm_variant = false,
                         uint32_t* out_warm_stat_off = nullptr,
                         uint32_t* out_tpc_cmd_dw_off = nullptr,
                         uint32_t* out_warm_shared_delta = nullptr,
                         bool* out_single_static = nullptr) const;

    bool validate_and_select_prepared_chunks(const PreparedLaunch& pl,
                                             uint64_t expected_code_hash,
                                             uint16_t& out_static_chunks,
                                             std::string* err_msg) const;

    bool build_mme_image(const MmeDescriptorTemplate& tmpl,
                         uint64_t addr_a,
                         uint64_t addr_b,
                         uint64_t addr_c,
                         uint64_t addr_cout1,
                         std::vector<uint8_t>& out_img,
                         uint32_t& out_dyn_off,
                         uint32_t& out_stat_off,
                         uint16_t& out_eng_offset_chunks,
                         bool& out_single_static,
                         std::vector<uint32_t>* out_patch_offsets,
                         std::string* err_msg) const;

    bool stage_hbm_image(uint64_t dst_hbm_va, const uint8_t* data, size_t bytes, std::string* err_msg);
    bool drain_temp_ecb(std::string* err_msg, double timeout_ms = 5000.0);
    bool ensure_chain_sync_ready(std::string* err_msg);
    bool enqueue_chain_impl(CommandStreamBuilder& ccb,
                            const PreparedChain& ch,
                            bool allow_host_sob_reset,
                            std::string* err_msg);
    // The one-chain compute0 CCB of `launch_chain_sync` and `launch_chain_async`.
    bool build_chain_ccb(const PreparedChain& ch,
                         bool allow_host_sob_reset,
                         CommandStreamBuilder& ccb,
                         std::string* err_msg);

    struct ChainSyncState {
        static constexpr uint32_t kNumTpcSobs = ChainSyncConfig::kNumTpcSobs; // 16
        static constexpr uint32_t kNumMmeSobs = ChainSyncConfig::kNumMmeSobs; // 8
        static constexpr uint32_t kTotalSobs  = ChainSyncConfig::kTotalSobs;  // 24
        bool     ready          = false;
        uint32_t sm_index       = 0u;
        uint64_t sm_base_addr   = 0ULL;
        uint32_t num_tpc        = 0u;
        uint32_t num_mme        = 0u;
        uint16_t tpc_sobs[kNumTpcSobs]{};
        uint16_t mme_sobs[kNumMmeSobs]{};
        uint16_t mon_tpc[24]{};
        uint16_t mon_mme[2]{};
        uint64_t tpc_fence_addr[24]{};
        uint64_t mme_fence_addr[2]{};
    };

    uint16_t compute_all_barrier_target() const noexcept;
    uint16_t compute_mt_barrier_target() const noexcept;
    bool     check_not_poisoned(std::string* err_msg) const;
    void*    alloc_launch_buffer(void* scal_pool, uint64_t bytes) noexcept;

    enum class SlabStage { kPlaced, kNoRoom, kFailed };
    bool      stage_chain_image(const std::vector<uint8_t>& img, void*& out_buf, ChainSlabAllocator::Block& out_block,
                                uint64_t& out_va, uint32_t& out_ca, std::string* err_msg,
                                uint64_t min_hbm_slab_free_bytes = 0ULL,
                                bool allow_host_spill = true);
    SlabStage stage_chain_image_in_slab(const std::vector<uint8_t>& img, ChainSlabAllocator::Block& out_block,
                                        uint64_t& out_va, uint32_t& out_ca, std::string* err_msg,
                                        bool require_256b_align = false);
    void      release_chain_image(void* buf, const ChainSlabAllocator::Block& block) noexcept;
    void      drop_chain_slabs() noexcept;

    static constexpr uint64_t kLaunchPoolMaxBytes = 8ULL << 20;
    LaunchBufferPool launch_pool_{kLaunchPoolMaxBytes};
    ChainSlabAllocator chain_slab_;

    ScalApiTable    scal_api_{};
    HlThunkApiTable hlt_api_{};

    uint32_t module_id_        = 0;
    int      fd_               = -1;
    void*    scal_             = nullptr;
    uint64_t scal_instance_id_ = 0ULL;
    uint64_t sram_base_addr_   = 0ULL;
    uint32_t sram_size_bytes_  = 0u;
    uint32_t tpc_completions_  = 0u;
    uint32_t mme_completions_  = 0u;
    uint32_t edma_completions_ = 0u;
    uint32_t rot_completions_  = 0u;
    uint32_t tpc_sink_sob_idx_ = 0u;
    uint32_t tpc_sink_sob_lbw_ = 0u;
    TpcBinningInfo tpc_binning_{};
    ChainSyncState chain_sync_{};

    AbortCoordinator* abort_       = nullptr;
    uint64_t          abort_epoch_ = 0ULL;
    std::atomic<bool> poisoned_{false};

    uint64_t            kernel_epoch_            = 1ULL;
    uint64_t            async_chain_target_      = 0ULL;  // compute0 target of the last launch_chain_async not yet waited on
    detail::TempEcbRing temp_ecb_ring_{};                 // 256B-aligned variable byte-offset async temp ECB ring
    bool                chain_group_equal_waits_ = false; // cached BANZ_GROUP_EQUAL_WAITS at open()
    bool                chain_fold_box_          = false; // cached BANZ_INLINE_FIRST_BOX at open()
    uint64_t            last_tpc_isa_va_         = 0ULL;
    uint64_t            last_recipe_base0_tpc_   = 0ULL;
    uint64_t            last_recipe_base1_tpc_   = 0ULL;
    uint64_t            last_recipe_base0_mme_   = 0ULL;
    uint64_t            last_recipe_base1_mme_   = 0ULL;

    void*    host_pool_       = nullptr;
    void*    hbm_pool_        = nullptr;
    void*    hbm_shared_pool_ = nullptr;
    StreamCtx compute_{};
    StreamCtx pdma_tx_{};
    StreamCtx pdma_rx_{};

    void*    ecb_buf_         = nullptr;
    void*    ecb_hbm_buf_     = nullptr;
    void*    scratch_buf_     = nullptr;

    uint8_t* ecb_host_          = nullptr;
    uint64_t ecb_dev_va_        = 0u;
    uint32_t ecb_core_addr_     = 0u;
    uint64_t ecb_hbm_dev_va_    = 0u;
    uint32_t ecb_hbm_core_addr_ = 0u;
    uint32_t ecb_size_          = 64u * 1024u * 1024u;
    uint32_t ecb_hbm_size_      = 0u;

    CompiledChainImages temp_compiled_{};
    CommandStreamBuilder reusable_ccb_{};
    std::unique_ptr<ChainCompileScratch, ChainCompileScratchDeleter> compile_scratch_;

    void*    scratch_host_    = nullptr;
    uint64_t scratch_dev_va_  = 0u;
    uint64_t scratch_bytes_   = 16u * 1024u * 1024u;

    // Single-thread owner guard for shared `ecb_host_` / HBM sync staging buffer (internal P2-3).
    std::atomic<std::thread::id> owner_thread_{};
};

// Free helper matching internal A P0-2 snippet.
inline std::optional<SramWindow> query_sram_window(const DirectScalCard& card) noexcept {
    return card.query_sram_window();
}

} // namespace ge
