// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz/abort_coordinator.hpp"
#include "banz/device_plumbing.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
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
// Enables ZERO per-step PDMA staging copies (`stage_us == 0.0`).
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

// Distinguishes standard TPC/MME ops from Custom MME ARC `op9` dynamic MoE waves inside `PreparedChain`.
enum class ChainOpKind : uint8_t {
    kNormal     = 0u, // Standard TPC or MME op selected by `engine_group`
    kWaveMmeOp9 = 1u, // Dynamic MoE MME wave via Custom ARC `ECB_CMD_BANZ_MOE_EXEC` (op9)
};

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
inline constexpr uint32_t kBanzMmeRmwBf16AddUserData  = 0x03F0340Du;

struct WaveMmeOp9SlotBuf {
    uint64_t addr_a       = 0ULL;
    uint64_t addr_c       = 0ULL;
    uint64_t addr_cout1   = 0ULL;
    bool     rmw_bf16_add = false;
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
};

struct ChainOpSpec {
    uint8_t          engine_group     = kScalGroupTpc; // kScalGroupTpc or kScalGroupMme
    ChainBarrierMode wait_before      = ChainBarrierMode::kWaitAll;
    bool             signal_after     = true;          // Increment group's hardware SOB on completion (false ops are invisible to later kWait* unless promoted under in_chain_sob_reset=true)
    uint8_t          tpc_start_engine = 0u;            // Start TPC engine index when `(flags & kChainOpExplicitTpcStart) != 0`
    uint8_t          flags            = 0u;            // Bitmask of `kChainOp*` (uses existing padding before `tpc`)
    ChainOpKind      kind             = ChainOpKind::kNormal; // kNormal or kWaveMmeOp9 (uses existing padding before `tpc`)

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
};

namespace detail {
struct ChainOpSpecLayoutProbe {
    uint8_t                      engine_group;
    ChainBarrierMode             wait_before;
    bool                         signal_after;
    uint8_t                      tpc_start_engine;
    uint8_t                      flags;
    ChainOpKind                  kind;
    TpcLaunchParams              tpc;
    const MmeDescriptorTemplate* mme_tmpl;
    uint64_t                     mme_addr_a;
    uint64_t                     mme_addr_b;
    uint64_t                     mme_addr_c;
    uint64_t                     mme_addr_cout1;
    const WaveMmeOp9ChainSpec*   wave_op9;
};
static_assert(sizeof(ChainOpSpec) == sizeof(ChainOpSpecLayoutProbe),
              "ChainOpSpec layout must match ChainOpSpecLayoutProbe (tpc_start_engine/flags/kind in padding; wave_op9 appended)");
} // namespace detail

struct ChainBuildOptions {
    bool use_tpc_auto_signal    = true;  // Use native TPC QM_SYNC_OBJECT_ADDR (+1) instead of MSG_LONG
    bool enable_shadow_preload  = true;  // Pre-load next op's registers before MON_ARM + FENCE
    bool omit_mme_qman_delay    = true;  // Skip redundant 16B CP_FENCE2 self-fence inside chained MME ops (verified bit-exact -12 ns/op on Card 4; set false to retain)
    bool in_chain_sob_reset     = true;  // Auto-zero touched SOBs inside chain tail (re-entrant safe)
    bool initial_cold_icache    = true;  // Invalidate TPC I-cache (0x0F) on each TPC's first op & ISA switch
    // (opt-in default false so direct callers relying on `kNone` local-engine
    // NOP EB=1 ordering on TPC 0, e.g. `step_executor.cpp`, never lose serialization!).
    // When true, auto-rotates single-box TPC ops explicitly tagged with `kChainOpSameGroupAsPrev`
    // (without `kChainOpExplicitTpcStart`) across idle TPC engines within the same barrier group.
    // Note: appends 1 byte to `ChainBuildOptions` (5 -> 6 bytes); rebuild callers against matching headers.
    bool rotate_single_box_tpc  = false;
};

// Deterministic TPC engine assignment result for a single `ChainOpSpec`.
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
    void*    owner_scal         = nullptr;
    uint64_t owner_instance_id  = 0ULL;
    uint64_t kernel_epoch       = 0ULL;

    uint64_t tpc_exec_dev_va    = 0ULL;
    uint32_t tpc_dyn_core_addr  = 0u;
    uint16_t tpc_stat_chunks    = 0u;
    uint16_t tpc_eng_off_chunks = 0u;
    uint32_t tpc_image_bytes    = 0u;
    bool     tpc_single_static  = true;

    uint64_t mme_exec_dev_va    = 0ULL;
    uint32_t mme_dyn_core_addr  = 0u;
    uint16_t mme_stat_chunks    = 0u;
    uint16_t mme_eng_off_chunks = 0u;
    uint32_t mme_image_bytes    = 0u;
    bool     mme_single_static  = true;

    uint32_t op_count           = 0u;
    uint32_t tpc_op_count       = 0u;
    uint32_t mme_op_count       = 0u;
    uint32_t wave_op9_count     = 0u; // Number of ChainOpKind::kWaveMmeOp9 ops compiled into MME Static ECB
    uint32_t barrier_count      = 0u; // Direct QMAN SOB+MON+FENCE waits + op9 hardware SOB waits inside chain
    bool     in_chain_sob_reset = true;
    std::vector<uint16_t> used_sobs;

    bool has_tpc() const noexcept { return tpc_exec_dev_va != 0ULL && tpc_image_bytes != 0u; }
    bool has_mme() const noexcept { return mme_exec_dev_va != 0ULL && mme_image_bytes != 0u; }
    bool valid()   const noexcept { return op_count > 0u && (has_tpc() || has_mme()); }
};

// Pure-CPU hardware Sync Manager topology descriptor matching `DirectScalCard::ChainSyncState`.
// Powers both `DirectScalCard::prepare_chain` and standalone CPU compilation/unit tests.
struct ChainSyncConfig {
    static constexpr uint32_t kNumTpcSobs = 4u;
    static constexpr uint32_t kNumMmeSobs = 2u;
    uint32_t sm_index                 = 1u; // Gaudi 2 SM1 (`dcore = 1`)
    uint64_t sm_base_addr             = 0x1000007FFC300000ULL;
    uint32_t num_tpc                  = 24u;
    uint32_t num_mme                  = 2u;
    uint32_t tpc_sink_sob_lbw         = 0xFC107FC0u;
    uint16_t tpc_sobs[kNumTpcSobs]    = {2554u, 2555u, 2556u, 2557u};
    uint16_t mme_sobs[kNumMmeSobs]    = {2558u, 2559u};
    uint16_t mon_tpc[24]              = {
        358u, 359u, 360u, 361u, 362u, 363u, 364u, 365u,
        366u, 367u, 368u, 369u, 370u, 371u, 372u, 373u,
        374u, 375u, 376u, 377u, 378u, 379u, 380u, 381u
    };
    uint16_t mon_mme[2]               = {382u, 383u};
};

// Compile-time SOB binding stamped for one `ChainOpKind::kWaveMmeOp9` op inside `PreparedChain`.
struct WaveOp9CompiledBinding {
    size_t   op_index       = 0u;
    uint32_t ctrl_core_addr = 0u;
    uint8_t  sob_dcore      = 0u;
    uint16_t sob_id         = 0u;
    uint16_t sob_target     = 0u;
    bool     wait_sob       = false;
    uint8_t  wave_epoch     = 0u;
    uint8_t  abi_version    = 3u;
    uint32_t num_slots      = 0u;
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
    uint32_t barrier_count      = 0u;
    uint32_t tpc_sob_rollovers  = 0u;
    bool     in_chain_sob_reset = true;
    std::vector<uint16_t> used_sobs;
    std::vector<WaveOp9CompiledBinding> wave_op9_bindings;
};

// Byte-level pre-flight verifier for any `PreparedChain` MME Static ECB image containing `op9`
// (`ECB_CMD_BANZ_MOE_EXEC`) commands. Proves:
//   - Dynamic ECB chunk 0 is `NOP(yield=0, switch_cq=1)` with valid 256B LIST_SIZE,
//   - Zero Static ECB commands straddle 256B chunk boundaries,
//   - Every `op9` has `SWTC=0, YIELD=0` (no mid-chain SWTC per), valid 8B-aligned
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

// Thread-safety: single-owner-thread per DirectScalCard instance (except atomic poisoned_ reads/latches).
class DirectScalCard {
public:
    DirectScalCard() = default;
    ~DirectScalCard();

    DirectScalCard(const DirectScalCard&) = delete;
    DirectScalCard& operator=(const DirectScalCard&) = delete;

    // Default fail-closed module allowlist: Node A ONLY (`4,5,6,7`).
    // Modules 0..3 (live Node B) are refused unless `BANZ_ALLOWED_MODULES` overrides explicitly.
    static constexpr const char* kDefaultAllowedModules = "4,5,6,7";
    static bool is_module_allowed(uint32_t module_id,
                                  const char* allowlist_override = nullptr,
                                  std::string* reason = nullptr);

    bool open(uint32_t module_id, std::string* err_msg = nullptr);
    void close() noexcept;
    bool is_open() const noexcept { return fd_ >= 0 && scal_ != nullptr; }

    // Cross-rank abort & poison control.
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
    // Kept intact for ABI/caller compatibility and intra-CCB `enqueue_prepared` / `enqueue_chain`
    // batching. Standalone sync launches (`launch_tpc_sync`, `launch_mme_sync`,
    // `launch_prepared_sync`, `launch_chain_sync`) emit `UPDATE_RECIPE_BASE_V2` unconditionally
    // (Pass-7 P0-1) and `submit_compute_ccb` clears these trackers automatically.
    void reset_recipe_base_trackers() noexcept {
        last_recipe_base0_tpc_ = 0ULL;
        last_recipe_base0_mme_ = 0ULL;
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
    bool wait_compute_cg(uint64_t target, double timeout_ms = 5000.0, std::string* err_msg = nullptr);

    // Low-level compute0 CCB submission accessors (used by PreparedChain and custom batch builders).
    uint32_t compute_cg_index() const noexcept { return compute_.cg_index; }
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
    // then dispatch repeatedly with ZERO per-step PDMA (`stage_us == 0.0`).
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

    // Appends optional `UPDATE_RECIPE_BASE_V2` + `DISPATCH_COMPUTE_ECB_LIST_V3` into `ccb`
    // (zero PDMA). Updates `last_recipe_base0_*` (and `last_tpc_isa_va_` for TPC) so a
    // following normal launch can never skip `UPDATE_RECIPE_BASE_V2`.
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

    // Opt-in multi-op hardware SOB+Monitor+FENCE chaining API (PreparedChain).
    // Packs N back-to-back TPC and/or MME ops into at most 2 multi-chunk per-engine Static ECBs
    // (1 TPC, 1 MME) synchronized via owned same-SM Sync Manager monitors and QMAN CP_FENCE3,
    // bypassing per-op Scheduler ARC ALLOC_BARRIER_V2 / DISPATCH_BARRIER round-trips.
    bool     has_qman_chain_sync() const noexcept { return chain_sync_.ready; }
    // Lazily initializes PreparedChain Sync Manager state (`chain_sync_.num_tpc` / `num_mme`).
    bool     init_chain_sync(std::string* err_msg = nullptr);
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

    // Builds the 256B-padded synchronous single-op compute0 CCB used by `launch_tpc_sync`,
    // `launch_mme_sync`, and `launch_prepared_sync`.
    // Pass-7 P0-1: ALWAYS emits `UPDATE_RECIPE_BASE_V2` unconditionally before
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
    // is set, resets `last_recipe_base0_*_` trackers fail-closed so unsubmitted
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
        // CCB consumer credit ring: queued `(cg_target, submitted_bytes)`.
        std::deque<std::pair<uint64_t, uint32_t>> inflight;
    };

    bool init_stream(StreamCtx& ctx, const char* stream_name, const char* cg_name, std::string* err_msg);
    bool submit_stream_ccb(StreamCtx& ctx, const std::vector<uint8_t>& pkt,
                           uint64_t* out_target, double* submit_us, std::string* err_msg);
    bool wait_stream_cg(StreamCtx& ctx, uint64_t target, double timeout_ms, std::string* err_msg);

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
    bool ensure_chain_sync_ready(std::string* err_msg);
    bool enqueue_chain_impl(CommandStreamBuilder& ccb,
                            const PreparedChain& ch,
                            bool allow_host_sob_reset,
                            std::string* err_msg);

    struct ChainSyncState {
        static constexpr uint32_t kNumTpcSobs = 4u;
        static constexpr uint32_t kNumMmeSobs = 2u;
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
    bool     check_not_poisoned(std::string* err_msg) const;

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
    ChainSyncState chain_sync_{};

    AbortCoordinator* abort_       = nullptr;
    uint64_t          abort_epoch_ = 0ULL;
    std::atomic<bool> poisoned_{false};

    uint64_t kernel_epoch_          = 1ULL;
    uint64_t last_tpc_isa_va_       = 0ULL;
    uint64_t last_recipe_base0_tpc_ = 0ULL;
    uint64_t last_recipe_base0_mme_ = 0ULL;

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
    uint32_t ecb_size_          = 4u * 1024u * 1024u;

    void*    scratch_host_    = nullptr;
    uint64_t scratch_dev_va_  = 0u;
    uint64_t scratch_bytes_   = 16u * 1024u * 1024u;

    // Single-thread owner guard for shared `ecb_host_` / HBM sync staging buffer.
    std::atomic<std::thread::id> owner_thread_{};
};

// Free helper matching snippet.
inline std::optional<SramWindow> query_sram_window(const DirectScalCard& card) noexcept {
    return card.query_sram_window();
}

} // namespace ge
