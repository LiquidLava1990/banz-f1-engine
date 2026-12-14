// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Live StepExecutor & Zero-Bubble ARC Chain Planner.
//
// Clean-room Apache-2.0 C++20 runtime bridge (`namespace banz`) connecting:
//   - `ge::LayerGraph` (`CompiledModelGraph`)
//   - `ge::MmeDescriptorCache` (`MmeCache`)
//   - `ge::TpcKernelRegistry`
//   - `ge::SramArena` (48 MiB on-die SRAM above 64 KiB SCAL/ARC guard)
//   - `ge::PagedInt4KvPool`
//   - `ge::BnzwWeightMap` (`bnzw_loader.hpp`)
//   - `ge::DirectScalCard` (nullable for dry-run / compile-plan verification)
//   - `ge::AbortCoordinator` (wait-free cross-rank fault epoch gate)
//   - `banz::DualStepPlanner` (exact MME-ridge chunking, Split-K, 24-TPC alignment)
//   - `banz::HybridAllReduce` (TP1 bypass, Split-Half FastArShm, 2.1 Tbps RoCE NIC)

#pragma once

#include "banz/abort_coordinator.hpp"
#include "banz/async_mtp.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/contracts.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/hybrid_allreduce.hpp"
#include "banz/kv_int4.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/silicon_turbo.hpp"
#include "banz/sram_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz {

// Type aliases bridging `namespace ge` core modules cleanly into `namespace banz`.
using CompiledModelGraph = ::ge::LayerGraph;
using MmeCache           = ::ge::MmeDescriptorCache;
using TpcKernelRegistry  = ::ge::TpcKernelRegistry;
using SramArena          = ::ge::SramArena;
using DirectScalCard     = ::ge::DirectScalCard;
using PagedInt4KvPool    = ::ge::PagedInt4KvPool;
using AbortCoordinator   = ::ge::AbortCoordinator;
using BnzwWeightMap      = ::ge::BnzwWeightMap;

// ============================================================================
// Gaudi 2 Hardware Roofline Peak Constants
// ============================================================================

inline constexpr double   kGaudi2PeakHbmDecodeTbs  = 2.45;  // 2.45 TB/s HBM2E decode peak
inline constexpr double   kGaudi2PeakMmeFp8Tflops  = 865.0; // 865 TFLOPS FP8 MME peak
inline constexpr double   kGaudi2PeakMmeBf16Tflops = 432.0; // 432 TFLOPS BF16 MME peak
inline constexpr uint32_t kMmeRmwBf16AddUserData   = ::ge::kGaudi2MmeUserDataRmwBf16Add; // 0x03F0340Du
inline constexpr uint32_t kDefaultDualStepMinRows  = 32u;   // Avoid doubling decode weight reads for R<=16

// ============================================================================
// Configuration, Request & Dispatch Trace Records
// ============================================================================

enum class StepOpKind : uint8_t {
    TPC = 0u,
    MME,
    EDMA_SRAM,
    PDMA_ENGRAM,
    ALLREDUCE_SHM,
    ALLREDUCE_NIC,
    MTP_VERIFY,
};

const char* step_op_kind_name(StepOpKind kind) noexcept;

enum class StepBatchMode : uint8_t {
    PureDecode     = 0u, // Exact non-padded 1..64+ decode rows (zero 9->16 padding)
    PurePrefill    = 1u, // Exact MME-ridge prefill chunk (e.g. 64..2048)
    MixedPiggyback = 2u, // Fused decode_rows + prefill_chunk in ONE unified MME GEMM
};

const char* step_batch_mode_name(StepBatchMode mode) noexcept;

struct StepExecConfig {
    uint32_t world_size                      = 0u;   // 0 => inherit compiled graph world_size
    uint32_t rank                            = 0u;
    bool     enable_b2b_no_fence             = false; // HwFaultGated: unfenced ALLOC_BARRIER_V2 disabled forever
    bool     enable_mme_rmw_residual         = true; // MME RMW USER_DATA = 0x03F0340Du (Win #9)
    bool     enable_mme_fp8_out              = true; // FP8 output when not using BF16 RMW
    bool     enable_sram_ping_pong           = ::ge::kEdmaPingPongSiliconValidated; // Off until 2-engine EDMA silicon gate passes (Audit A R2)
    bool     use_prepared_launches           = true; // Persistent HBM ECB images (0 PDMA staging/step when card != nullptr, Audit A P0-1)
    bool     enable_engram_async_prefetch    = true; // PDMA_ENGRAM(L+1) during layer L (Win #3)
    bool     enable_dual_step_ab             = true; // Interleave Lane A MME with Lane B TPC/EDMA/PDMA/AR
    bool     enable_layer_timing             = false;// Default false; true records per-layer us
    bool     enable_split_k_mme              = true; // Skinny decode Split-K (M<=16, K>=4096)
    bool     enable_pdma_h2d_residual_fusion = true; // PDMA_TX H2D BF16 ADD fusion metadata (Win #13)
    uint32_t max_layers_override             = 0u;   // 2 = Tier 1/2 2s test, 0 = all compiled layers
    uint32_t dual_step_min_rows              = kDefaultDualStepMinRows;
    uint32_t moe_sram_mme_min_rows           = ::ge::kMoeSramMmeRowThreshold;
    uint64_t shm_max_bytes_per_rank          = kDefaultShmMaxBytesPerRank; // 512 KiB/rank
};

struct StepRequest {
    uint64_t step_id                  = 0ull;
    uint32_t decode_rows              = 0u;    // Exact non-padded decode rows (0 for pure prefill)
    uint32_t prefill_chunk_tokens     = 0u;    // Explicit prefill chunk (0 => use remaining_prefill_tokens)
    uint32_t remaining_prefill_tokens = 0u;    // Optional auto-chunk via DualStepPlanner when chunk==0
    uint32_t max_ridge_tokens         = 1024u; // Ridge cap for auto-chunking {256, 512, 1024, 2048}
    uint32_t active_context_len       = 4096u; // Active KV tokens for attention roofline sizing
    uint32_t max_concurrent_seqs      = 0u;    // 0 => derive from decode_rows / graph options
    uint32_t num_draft_k              = 0u;    // Speculative draft width K (>0 enables MTP_VERIFY)
    bool     enable_mtp_verify        = true;  // Emit MTP_VERIFY on speculative decode steps
    uint32_t max_layers_override      = 0u;    // >0 overrides StepExecConfig::max_layers_override
    bool     allow_dual_step_ab       = true;  // Set false for single unified GEMM without A/B split
    bool     force_dual_step_ab       = false; // Force A/B split whenever total_rows >= 2
    uint64_t expected_abort_epoch     = 0ull;  // Checked against AbortCoordinator before dispatch
};

struct OpDispatchRecord {
    uint32_t          dispatch_idx            = 0u;
    int32_t           layer_idx               = -1; // -1 = prologue, -2 = epilogue, >=0 = logical layer
    int32_t           target_layer_idx        = -1; // Target layer L+1 for async EDMA/PDMA prefetch
    StepOpKind        op_kind                 = StepOpKind::TPC;
    uint8_t           microbatch_lane         = 0u; // 0 = Lane A, 1 = Lane B
    uint16_t          arc_sync_tag            = 0u; // Disjoint per-lane ARC SOB sync tag
    std::string       op_name;
    std::string       mme_shape_name;
    ::ge::MmeShapeKey mme_shape{};
    bool              mme_fp8_out             = false;
    std::string       tpc_kernel_name;
    bool              rmw_fused               = false;
    uint32_t          rmw_user_data           = 0u; // 0x03F0340Du when rmw_fused
    bool              b2b_no_fence            = false;
    uint32_t          tpc_grid_x              = 0u; // Strictly aligned via align_tpc_grid_24
    uint32_t          tpc_raw_work_units      = 0u; // Original work units before 24-TPC alignment
    uint32_t          split_k                 = 1u; // {1, 2, 4} for skinny decode MME GEMMs
    uint32_t          rows                    = 0u; // Exact non-padded rows processed by this op
    uint8_t           sram_bank               = 0u; // 0 = Bank A, 1 = Bank B
    uint64_t          sram_va                 = 0ull;
    bool              pdma_h2d_residual_fused = false; // Silicon Win #13 on ALLREDUCE_SHM
    bool              nic_wide_accum          = false; // Silicon Win #10 on ALLREDUCE_NIC
    bool              async_prefetch          = false; // True when hidden behind preceding layer
    uint64_t          est_hbm_bytes           = 0ull;
    double            est_flops               = 0.0;
    double            est_us                  = 0.0;
    double            elapsed_us              = 0.0;
};

struct StepExecTrace {
    bool                          ok                     = false;
    bool                          aborted                = false;
    bool                          dry_run                = true;
    uint64_t                      step_id                = 0ull;
    std::string                   model_id;
    StepBatchMode                 batch_mode             = StepBatchMode::PureDecode;
    uint32_t                      world_size             = 1u;
    uint32_t                      rank                   = 0u;
    uint32_t                      decode_rows            = 0u;
    uint32_t                      prefill_chunk_tokens   = 0u;
    uint32_t                      total_rows             = 0u; // Exact non-padded rows
    bool                          unified_piggyback_gemm = false;
    bool                          dual_step_ab_active    = false;
    uint32_t                      lane_a_rows            = 0u;
    uint32_t                      lane_b_rows            = 0u;
    uint32_t                      active_layers          = 0u;
    uint32_t                      total_model_layers     = 0u;
    uint32_t                      max_layers_override    = 0u;
    std::vector<uint32_t>         executed_layer_ids;
    std::vector<OpDispatchRecord> ops;
    uint64_t                      total_est_hbm_bytes    = 0ull;
    double                        total_est_flops        = 0.0;
    double                        total_est_us           = 0.0;
    double                        total_elapsed_us       = 0.0;
    std::map<int32_t, double>     layer_elapsed_us;
    std::vector<std::string>      errors;

    uint32_t count_ops(StepOpKind kind) const noexcept;
    uint32_t count_lane_ops(uint8_t lane) const noexcept;
    uint32_t count_rmw_fused() const noexcept;
    uint32_t count_split_k_ops() const noexcept;
    bool     all_tpc_grids_aligned_24() const noexcept;
};

// ============================================================================
// Per-Layer & Aggregate Roofline Audit Report
// ============================================================================

struct LayerRooflineEntry {
    int32_t  layer_idx            = 0;
    uint32_t op_count             = 0u;
    uint64_t hbm_bytes            = 0ull;
    double   flops                = 0.0;
    double   mme_flops            = 0.0;
    double   elapsed_us           = 0.0;
    double   effective_hbm_tbs    = 0.0; // bytes / (elapsed_us * 1e6)
    double   effective_mme_tflops = 0.0; // mme_flops / (elapsed_us * 1e6)
    double   pct_hbm_decode_peak  = 0.0; // % of 2.45 TB/s
    double   pct_mme_fp8_peak     = 0.0; // % of 865 TFLOPS
};

struct RooflineSummary {
    bool                            valid                     = false;
    uint32_t                        active_layers             = 0u;
    uint32_t                        total_model_layers        = 0u;
    double                          extrapolation_factor      = 1.0;
    uint64_t                        total_hbm_bytes           = 0ull;
    double                          total_flops               = 0.0;
    double                          total_mme_flops           = 0.0;
    double                          total_wall_us             = 0.0;
    double                          extrapolated_full_wall_us = 0.0;
    double                          effective_hbm_tbs         = 0.0; // bytes / (wall_us * 1e6)
    double                          effective_mme_tflops      = 0.0; // mme_flops / (wall_us * 1e6)
    double                          effective_total_tflops    = 0.0; // total_flops / (wall_us * 1e6)
    double                          pct_hbm_decode_peak       = 0.0; // % of 2.45 TB/s peak
    double                          pct_mme_fp8_peak          = 0.0; // % of 865 TFLOPS FP8 peak
    int32_t                         bottleneck_layer_idx      = -1;  // Slowest logical layer >= 0
    double                          bottleneck_layer_us       = 0.0;
    std::string                     bottleneck_regime;               // memory_bound | compute_bound | balanced
    std::vector<LayerRooflineEntry> per_layer;
};

// ============================================================================
// Live Device Buffer Bindings for `StepExecutor::execute_live_step`
// ============================================================================

struct LiveStepBuffers {
    const BnzwWeightMap*                       weights           = nullptr;
    std::unordered_map<std::string, uint64_t>  op_weight_vas; // Key: "L<id>.<op_name>" or "<op_name>"
    uint64_t                                   act_in_va         = 0ull;
    uint64_t                                   act_out_va        = 0ull;
    uint64_t                                   residual_va       = 0ull;
    uint64_t                                   scratch_hbm_va    = 0ull;
    uint64_t                                   engram_host_dev_va = 0ull; // PMMU-mapped host DDR VA
    uint64_t                                   engram_dst_hbm_va  = 0ull; // Device VA for Engram H2D
    uint64_t                                   kv_pool_base_va    = 0ull;
    uint64_t                                   mtp_state_hbm_va   = 0ull; // 128B aligned MtpState VA
    void*                                      hccl_stream        = nullptr;

    // Optional per-op customization hooks for live Direct-SCAL launch.
    std::function<bool(const OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)> tpc_params_cb;
    std::function<bool(const OpDispatchRecord&, uint64_t act_va, std::string*)>        collective_cb;
    std::function<bool(const OpDispatchRecord&, std::string*)>                         edma_cb;
};

// ============================================================================
// StepExecutor
// ============================================================================

class StepExecutor {
public:
    StepExecutor(const CompiledModelGraph& graph,
                 const MmeCache& mme_cache,
                 const TpcKernelRegistry& tpc_registry,
                 SramArena& sram_arena,
                 const StepExecConfig& config = {},
                 DirectScalCard* card = nullptr,
                 AbortCoordinator* abort_coord = nullptr);
    ~StepExecutor();

    StepExecutor(const StepExecutor&) = delete;
    StepExecutor& operator=(const StepExecutor&) = delete;

    const CompiledModelGraph& graph() const noexcept { return graph_; }
    const MmeCache&           mme_cache() const noexcept { return mme_cache_; }
    const TpcKernelRegistry&  tpc_registry() const noexcept { return tpc_registry_; }
    SramArena&                sram_arena() noexcept { return sram_arena_; }
    const SramArena&          sram_arena() const noexcept { return sram_arena_; }
    const StepExecConfig&     config() const noexcept { return config_; }
    const HybridAllReduce&    hybrid_allreduce() const noexcept { return hybrid_ar_; }
    DirectScalCard*           card() const noexcept { return card_; }
    PagedInt4KvPool*          kv_pool() const noexcept { return kv_pool_; }
    bool                      is_dry_run_mode() const noexcept { return card_ == nullptr; }
    size_t                    prepared_cache_size() const noexcept { return prepared_cache_.size(); }
    void                      clear_prepared_cache() const noexcept;

    void set_card(DirectScalCard* card) noexcept;
    void set_abort_coordinator(AbortCoordinator* coord) noexcept;
    void set_kv_pool(PagedInt4KvPool* kv_pool) noexcept { kv_pool_ = kv_pool; }
    void set_hccl_api(const HcclApi* hccl_api, void* hccl_comm = nullptr) noexcept {
        hybrid_ar_.attach_hccl_api(hccl_api, hccl_comm);
    }

    // Strict 24-TPC wavefront alignment helper (`DualStepPlanner::align_tpc_grid_24`).
    // Returns 0 for 0, 1..24 verbatim, and an exact multiple of 24 for > 24 (zero 25-WG tail waves).
    static uint32_t compute_aligned_tpc_grid(uint32_t raw_work_units) noexcept;

    // Canonical human-readable shape key name, e.g. "m9_k4096_n2048_fp8_143".
    static std::string format_mme_shape_name(const ::ge::MmeShapeKey& key);

    // Compiles a single zero-bubble step execution plan (supports pure decode with exact
    // non-padded rows, pure/chunked prefill, mixed fused prefill+decode piggyback,
    // Dual-Step A/B overlap, async Engram prefetch, and 3-tier `max_layers_override`).
    StepExecTrace compile_step_plan(const StepRequest& req) const;

    // Compiles a full sequence of chunked-prefill steps piggybacked onto continuous decode.
    std::vector<StepExecTrace> compile_chunked_prefill_plans(uint32_t decode_rows,
                                                             uint32_t total_prefill_tokens,
                                                             uint32_t max_ridge_tokens = 1024u,
                                                             uint32_t active_context_len = 4096u,
                                                             uint32_t max_layers_override = 0u,
                                                             bool allow_dual_step_ab = true) const;

    // Dry-run execution populating simulated `elapsed_us` and optional `layer_elapsed_us`.
    // Also honors `AbortCoordinator` epoch checks when attached.
    StepExecTrace execute_dry_run_step(const StepRequest& req) const;

    // Atomic fail-closed pre-flight check verifying every referenced TPC kernel, MME
    // template, weight/activation/Engram VA, SRAM guard bound, and collective binding.
    bool validate_live_readiness(const StepExecTrace& plan,
                                 const LiveStepBuffers& bufs,
                                 std::vector<std::string>& out_errors) const;

    // Executes a single step on live Gaudi 2 silicon via `DirectScalCard`
    // (`launch_tpc_sync` / `launch_mme_sync` / `memcpy_h2d`). Strictly fail-closed on
    // null/closed card, tripped `AbortCoordinator` epoch, or missing kernels/shapes/buffers.
    StepExecTrace execute_live_step(const StepRequest& req, const LiveStepBuffers& bufs) const;

    // Computes per-layer and aggregate Gaudi 2 roofline utilization:
    //   - effective HBM TB/s (`bytes / wall_us` in SI TB/s) & % of 2.45 TB/s decode peak
    //   - effective MME TFLOPS (`flops / wall_us` in SI TFLOPS) & % of 865 TFLOPS FP8 peak
    //   - flags slowest logical bottleneck layer (`bottleneck_layer_idx`)
    static RooflineSummary compute_roofline_summary(const StepExecTrace& trace,
                                                    double wall_us_override = 0.0);

private:
    struct PreparedCacheKey {
        uint32_t op_index     = 0u;
        uint64_t kernel_epoch = 0ull;
        bool operator==(const PreparedCacheKey& other) const noexcept {
            return op_index == other.op_index && kernel_epoch == other.kernel_epoch;
        }
    };

    struct PreparedCacheKeyHash {
        size_t operator()(const PreparedCacheKey& k) const noexcept {
            return std::hash<uint64_t>{}(
                (static_cast<uint64_t>(k.op_index) << 32u) ^ k.kernel_epoch);
        }
    };

    struct PreparedCacheEntry {
        ::ge::PreparedLaunch launch{};
        uint64_t             signature = 0ull;
    };

    void sync_card_abort_binding() const noexcept;
    static uint64_t resolve_weight_va(const OpDispatchRecord& rec,
                                      const LiveStepBuffers& bufs) noexcept;

    const CompiledModelGraph& graph_;
    const MmeCache&           mme_cache_;
    const TpcKernelRegistry&  tpc_registry_;
    SramArena&                sram_arena_;
    StepExecConfig            config_{};
    HybridAllReduce           hybrid_ar_{};
    DirectScalCard*           card_        = nullptr;
    AbortCoordinator*         abort_coord_ = nullptr;
    PagedInt4KvPool*          kv_pool_     = nullptr;

    mutable uint64_t cached_kernel_epoch_ = 0ull;
    mutable std::unordered_map<PreparedCacheKey, PreparedCacheEntry, PreparedCacheKeyHash> prepared_cache_;
};

} // namespace banz
