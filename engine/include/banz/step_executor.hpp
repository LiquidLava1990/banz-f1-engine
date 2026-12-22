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
#include "banz/launch_port.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/silicon_turbo.hpp"
#include "banz/sram_arena.hpp"

#include <array>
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
    bool     enable_sram_ping_pong           = ::ge::kEdmaPingPongSiliconValidated; // Off until 2-engine EDMA silicon gate passes (R2)
    bool     use_prepared_launches           = true; // Persistent HBM ECB images (0 PDMA staging/step when card != nullptr, P0-1)
    bool     enable_engram_async_prefetch    = true; // PDMA_ENGRAM(L+1) during layer L (Win #3)
    bool     enable_dual_step_ab             = true; // Interleave Lane A MME with Lane B TPC/EDMA/PDMA/AR
    bool     enable_layer_timing             = false;// Default false; true records per-layer us
    bool     enable_split_k_mme              = true; // Skinny decode Split-K (M<=16, K>=4096)
    bool     enable_pdma_h2d_residual_fusion = true; // PDMA_TX H2D BF16 ADD fusion metadata (Win #13)
    uint32_t max_layers_override             = 0u;   // 2 = Tier 1/2 2s test, 0 = all compiled layers
    uint32_t dual_step_min_rows              = kDefaultDualStepMinRows;
    uint32_t moe_sram_mme_min_rows           = ::ge::kMoeSramMmeRowThreshold;
    uint64_t shm_max_bytes_per_rank          = kDefaultShmMaxBytesPerRank; // 512 KiB/rank
    bool     reuse_step_plan                 = false; // replay the plan of a request already seen (set_reuse_step_plan)
    bool     force_chained_launches          = false; // chains on any chain sync port (set_chained_launches)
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

// A pipelined tile record's chain barrier (dsv41_tile_records.hpp TilePipeOptions). kOff: the serial barrier (wait for
// the engine group of the op right before). The others hold only past a segment's first op:
//   kExpandLead:    the first expand of tile i >= 1 waits for every prior MME (its bank's last reader), no TPC op.
//   kExpandSibling: a further expand of the same tile: its lead's wait in the lead's barrier group (disjoint columns).
//   kMmeSibling:    a tile MME in the barrier group of the op before it: it waits for the TPC ops before that group.
//   kMmeLead:       the run's last tile MME: waits for every prior TPC op.
enum class TilePipe : uint8_t { kOff = 0u, kExpandLead, kExpandSibling, kMmeSibling, kMmeLead };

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
    uint8_t           tile_bank               = 0u; // pipelined tile record's SRAM tile buffer: 0 none, 1 or 2 (slot + 1)
    TilePipe          tile_pipe               = TilePipe::kOff;
    uint64_t          sram_va                 = 0ull;
    bool              pdma_h2d_residual_fused = false; // Silicon Win #13 on ALLREDUCE_SHM
    bool              nic_wide_accum          = false; // Silicon Win #10 on ALLREDUCE_NIC
    bool              async_prefetch          = false; // True when hidden behind preceding layer
    uint64_t          est_hbm_bytes           = 0ull;
    double            est_flops               = 0.0;
    double            est_us                  = 0.0;
    double            elapsed_us              = 0.0;
};

// A chain op's barrier (StepExecutor's chained launches): the serial one, waiting for the engine group `prev_group`
// of the op right before (none for a segment's first op, prev_group 0xFF), or past a segment's first op a pipelined
// tile record's (TilePipe). A sibling joins the barrier group of the op before it (ge::kChainOpSameGroupAsPrev: it
// waits on the SOB counts at that group's lead, whose own wait is `lead_wait`), so a tile MME never waits for the next
// tile's expands. Every other op leads a new group.
struct ChainBarrier {
    ::ge::ChainBarrierMode wait       = ::ge::ChainBarrierMode::kNone;
    bool                   same_group = false;
};
ChainBarrier chain_barrier(const OpDispatchRecord& op, uint8_t prev_group, ::ge::ChainBarrierMode lead_wait) noexcept;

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
    uint64_t                      sync_flush_count       = 0ull;
    uint64_t                      async_flush_count      = 0ull;
    uint64_t                      chain_host_spill_count = 0ull;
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

// Optional per-op hooks of a live step (the 1214's sparse routed experts, dsv41_driver.hpp). `skip` drops an op before
// it launches; `sync_after` ends any chain segment right after the op, and `after` then runs once that op completed,
// so the host may read what it wrote. Unset members: every op runs and nothing is read back mid-step.
// `block` (optional, with skip) gives the ops from this one to the end of its skip block, 0 outside one: the records
// the hooks skip or run together (one sparse expert's tile loads and MMEs). A skipped block is passed over whole, and
// a chain never crosses a block edge, so chain segments are the same whatever a step skips.
// `expand_pred`/`expand_fn` expand an op inline into zero or more `ChainOpSpec`s inside the surrounding chain segment
// without breaking the chain. `async_collective_pred` marks a lone collective op that submits asynchronously onto the
// force-ordered compute stream, flushing pending chains without a host drain beforehand.
// `replace_is_async` / `replace_async_pred` mark `replace_fn` hooks that submit asynchronously onto the same compute
// stream FIFO: when `BANZ_STEP_ZERO_DRAIN_REPLACE != 0` and the port supports async chains, pending chains flush via
// `launch_chain_async` / `launch_chains_batch_async` with zero host drain before invoking `replace_fn`.
struct StepOpHooks {
    std::function<bool(const OpDispatchRecord&)>               skip;
    std::function<bool(const OpDispatchRecord&)>               sync_after;
    std::function<bool(const OpDispatchRecord&)>               async_after;
    std::function<bool(const OpDispatchRecord&, std::string*)> after;
    std::function<uint32_t(const OpDispatchRecord&)>           block;
    std::function<bool(const OpDispatchRecord&)>               replace_pred;
    std::function<bool(const OpDispatchRecord&, std::string*)> replace_fn;
    std::function<bool(const OpDispatchRecord&)>               expand_pred;
    std::function<bool(const OpDispatchRecord&,
                       uint8_t prev_group,
                       std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                       std::vector<::ge::ChainOpSpec>& out_ops,
                       uint64_t& seg_sig,
                       uint8_t& out_last_group,
                       std::string*)>                          expand_fn;
    std::function<bool(const OpDispatchRecord&)>               async_collective_pred;
    bool                                                       replace_is_async = false;
    std::function<bool(const OpDispatchRecord&)>               replace_async_pred;
    // Optional half-open op index range [op_range_begin, op_range_end) within the compiled plan.
    // When op_range_end == 0, runs to ops.size() (full plan, zero change for existing callers).
    size_t                                                     op_range_begin = 0u;
    size_t                                                     op_range_end   = 0u;
};

// Fixed padded decode row buckets of reused plans, prepared launches and chains: the smallest bucket in
// kPaddedRowBuckets that holds `rows`; 0 for 0 and `rows` itself above 4096 (no bucket; a caller that wanted one notes a fallback).
inline constexpr std::array<uint32_t, 18> kPaddedRowBuckets{1u, 4u, 5u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 256u, 512u, 1024u, 2048u, 4096u};
uint32_t padded_row_bucket(uint32_t rows) noexcept;

// Process-wide count of slower paths taken than the ones asked for (staged launches in place of prepared ones, no
// chain sync on a port asked to chain, dense routed experts, rows past the largest bucket). note_fallback adds one
// and prints a one line stderr warning the first time each `site` falls back; a harness asserts fallback_count() == 0.
uint64_t fallback_count() noexcept;
void     note_fallback(const char* site, const std::string& why) noexcept;

// The kept chain cache (StepExecutor's prepared chains, one a chain segment) is least recently used first out:
//   BANZ_CHAIN_CACHE_CAP  the chains one executor keeps at most (a whole count; unset, empty or 0: no cap). Past the
//                         cap the executor's least recently launched chain goes first.
//   out of room           a prepare_chain the card refuses for want of chain image room (chain_out_of_room) drains the
//                         step's async chains, frees the least recently launched chains no step holds (every executor's
//                         on the same card, oldest first, a sixteenth of them at a time) and tries again, until it
//                         succeeds or none is left to free (then the card's error stands).
//   eviction tiers        out of room frees the lowest chain_evict_tier first: chains of a row bucket of
//                         kChainEvictFirstRows or more (prefill chunks) go before any 1, 4, 5, 6 or 8 row decode chain, so a
//                         long prompt never evicts the hot decode chains while a prefill chain is left to free.
// A chain in flight is never freed: an async chain's entry stays alive until the wait that drains it. chain_evictions
// counts every chain let go this way, process wide; the count goes to stderr as scal_evictions=<n> at 1, 2, 4, 8 ...
uint64_t chain_evictions() noexcept;
// Chains prepared on a port, process wide; at 1, 2, 4, 8 ... stderr gets one [STATS] line with the chains kept.
uint64_t chain_prepares() noexcept;
// Prepared chain images that spilled outside an active HBM chain slab (e.g. to host_shared), process wide.
uint64_t chain_host_spill_count() noexcept;
// The smallest row bucket whose chains are evicted first (tier 0); smaller buckets are tier 1.
inline constexpr uint32_t kChainEvictFirstRows = 16u;
uint32_t chain_evict_tier(uint32_t row_bucket) noexcept;
// The cap BANZ_CHAIN_CACHE_CAP gives (0: none); anything but a whole count is refused once on stderr and means none.
uint32_t chain_cache_cap() noexcept;
// True when a prepare_chain error says the card ran out of chain image room (scal_allocate_buffer refused).
bool chain_out_of_room(const std::string& err) noexcept;
// BANZ_CHAIN_DELTA_COMPACTION=1 (off unless exactly 1, read at each chained step's start): chains are prepared with
// ChainBuildOptions::enable_qman_delta_compaction, per engine register deltas and shared TPC descriptors. The same ops
// in smaller images: the DeepSeek V4.1 1214's whole 16 row step measured 347.7 MiB of chain images packed as before
// and 54.7 MiB delta packed on the CPU, the one row step 37.8 and 11.4 MiB, so every 16 row expert block fits the
// card's chain room beside the decode chains. Opt in until a live run checks it token for token on this path.
bool chain_delta_compaction() noexcept;
// BANZ_STEP_ZERO_DRAIN_REPLACE (default 1 when unset or != "0"): flushes preceding chain segments asynchronously
// without a host drain before async-capable replace_fn hooks when the port supports async chains.
bool step_zero_drain_replace() noexcept;

// The dual-step (two micro-batch overlap) gate: on only when `env_on` and at least two active rows. One row never
// splits, whatever the flag says.
bool dual_step_active(uint32_t active_batch, bool env_on) noexcept;
// `req`'s A/B split from that gate with BANZ_DSV41_DUAL_STEP=1 as the flag: forced on when active, refused otherwise.
void apply_dual_step_gate(StepRequest& req, uint32_t active_batch) noexcept;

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

    // Per-op hooks for live Direct-SCAL launch. tpc_params_cb (the kernel binder, kernel_binders.hpp) is required
    // whenever the plan has a TPC op: a live step refuses unbound kernels before anything launches.
    std::function<bool(const OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)> tpc_params_cb;
    bool tpc_params_exact_grid = false; // true: tpc_params_cb grids are exact kernel index spaces (kernel binders)
    // Optional: the same binder without the launch refusals tpc_params_cb may carry (a record the plan sizes that
    // no kernel can run as bound). For an overlay that reads a record's tensor addresses and takes the record
    // over: a launch built from it is never sent as it is. Unset: tpc_params_cb serves both.
    std::function<bool(const OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)> tpc_plan_bind_cb;
    std::function<bool(const OpDispatchRecord&, uint64_t act_va, std::string*)>        collective_cb;
    std::function<bool(const OpDispatchRecord&, std::string*)>                         edma_cb;
    // A and C of each MME launch, from the step's activation plan (activation_plan.hpp, act::plan_mme_addrs). Unset:
    // act_in_va and act_out_va (the residual for a fused RMW add). When set it owns C, a fused RMW add's included.
    std::function<bool(const OpDispatchRecord&, uint64_t& a_va, uint64_t& c_va, std::string*)> mme_addrs_cb;
    StepOpHooks op_hooks;
    // 0: every TPC launch is bound before the step's first launch, each step, so a refusing binder launches nothing.
    // Nonzero: the caller vouches that tpc_params_cb binds each op as in any earlier step with the same key (same
    // plan, arena, weights and views), and that mme_addrs_cb and the weight VAs give every MME the same A, B and C.
    // Each TPC op is then bound the first time it launches and kept for later steps of that plan; an op the hooks
    // skip is never bound, and a refusal ends the step at the op that refused. A chain segment prepared under the key
    // is launched again as it is (no template copy, address callback or hash), and the plan's pre-flight is kept
    // while the key, the port, its kernel epoch, the registry's reload epoch and these buffers' VAs and callbacks hold.
    uint64_t tpc_bind_key = 0ull;
};

// The outcome of one live step without its per-op records (StepExecutor::execute_live_step_status): the plan the
// step ran is the executor's kept one, never copied.
struct LiveStepStatus {
    bool        ok                     = false;
    bool        aborted                = false;
    std::string error;                      // the step's first error; empty when ok
    double      elapsed_us             = 0.0; // the dispatch loop's wall time
    uint64_t    sync_flush_count       = 0ull;
    uint64_t    async_flush_count      = 0ull;
    uint64_t    chain_host_spill_count = 0ull;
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
    bool                      is_dry_run_mode() const noexcept { return live_port() == nullptr; }
    size_t                    prepared_cache_size() const noexcept { return prepared_cache_.size(); }
    size_t                    kept_chain_count() const noexcept;  // chains in this executor's chain cache
    void                      clear_prepared_cache() const noexcept;

    void set_card(DirectScalCard* card) noexcept;
    // Runs live steps through `port` instead of the card (a recording port in tests); nullptr goes back to the card.
    // Frees what the previous port prepared first. The port must outlive this executor or the next set_launch_port.
    void set_launch_port(LaunchPort* port) noexcept;
    void set_abort_coordinator(AbortCoordinator* coord) noexcept;
    void set_kv_pool(PagedInt4KvPool* kv_pool) noexcept { kv_pool_ = kv_pool; }
    // A pass over each compiled step's records before they are numbered (the 1214's tile records,
    // dsv41_tile_records.hpp), so planned, dry run and live steps see the same records. Unset: none. A refusal fails
    // the step plan with the pass's reason.
    using RecordPass = std::function<bool(StepExecTrace& trace, std::string* err)>;
    void set_record_pass(RecordPass pass) {
        record_pass_ = std::move(pass);
        plan_cache_.clear();
        kept_binds_.clear();
        plan_epoch_ += 1u;  // chains kept under the old records never launch unchecked again
    }
    // Prepared launches (and with them the chain cache) on or off; a change drops what was prepared.
    void set_prepared_launches(bool on) noexcept;
    // Replays the compiled plan of a request already seen (same fields, step id and abort epoch aside; the caller pads
    // rows to a padded_row_bucket) instead of compiling it every step; turning it off drops the kept plans.
    void set_reuse_step_plan(bool on) noexcept;
    size_t reused_plan_count() const noexcept { return plan_cache_.size(); }
    // Chained launches whenever the port has QMAN chain sync (and prepared launches are on, layer timing off), whether
    // or not the chained_step_ecb lever asks; a port without chain sync runs single launches with no fallback counted
    // (only the lever's own ask counts no_chain_sync).
    void set_chained_launches(bool on) noexcept { config_.force_chained_launches = on; }
    // Binder calls of the last live step (0 when every launch came from kept bindings, LiveStepBuffers::tpc_bind_key)
    // and the TPC launches kept across steps.
    uint64_t last_step_tpc_binds() const noexcept { return last_tpc_binds_; }
    uint64_t last_step_sync_flush_count() const noexcept { return last_sync_flush_count_; }
    uint64_t last_step_async_flush_count() const noexcept { return last_async_flush_count_; }
    uint64_t last_step_chain_host_spill_count() const noexcept { return last_chain_host_spill_count_; }
    size_t   kept_tpc_binding_count() const noexcept;
    void     clear_kept_bindings() const noexcept { kept_binds_.clear(); }
    void set_hccl_api(const HcclApi* hccl_api, void* hccl_comm = nullptr) noexcept {
        hybrid_ar_.attach_hccl_api(hccl_api, hccl_comm);
    }

    // Strict 24-TPC wavefront alignment helper (`DualStepPlanner::align_tpc_grid_24`).
    // Returns 0 for 0, 1..24 verbatim, and an exact multiple of 24 for > 24 (zero 25-WG tail waves).
    static uint32_t compute_aligned_tpc_grid(uint32_t raw_work_units) noexcept;

    // Tensors and grid of one TPC op launch from bufs.tpc_params_cb; false with a reason when no binder is set or it
    // refuses (never a placeholder pair). Callback grids are aligned to the 24-TPC grid unless
    // bufs.tpc_params_exact_grid marks them as exact kernel index spaces, which must keep the range the tensors cover.
    static bool bind_tpc_launch(const OpDispatchRecord& op, const LiveStepBuffers& bufs, ::ge::TpcLaunchParams& params,
                                std::string* err);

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

    // The same live step with no per-op trace: with reuse_step_plan on, the kept plan is dispatched in place (zero
    // copies of its records) and its pre-flight is kept under a nonzero LiveStepBuffers::tpc_bind_key. `out` (may be
    // nullptr) gets the outcome; returns out->ok. Per-op elapsed_us is not recorded (layer timing still sums).
    bool execute_live_step_status(const StepRequest& req, const LiveStepBuffers& bufs, LiveStepStatus* out) const;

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
        uint32_t row_bucket   = 0u;  // padded_row_bucket of the step's decode rows
        bool operator==(const PreparedCacheKey& other) const noexcept {
            return op_index == other.op_index && kernel_epoch == other.kernel_epoch &&
                   row_bucket == other.row_bucket;
        }
    };

    struct PreparedCacheKeyHash {
        size_t operator()(const PreparedCacheKey& k) const noexcept {
            return std::hash<uint64_t>{}(
                ((static_cast<uint64_t>(k.op_index) << 32u) ^ k.kernel_epoch) + (static_cast<uint64_t>(k.row_bucket) << 24u));
        }
    };

    struct PreparedCacheEntry {
        ::ge::PreparedLaunch launch{};
        uint64_t             signature = 0ull;
    };

    // The TPC launches of one plan, bound once and kept while the caller's bind key, the port's kernel epoch and the
    // registry's reload epoch hold (a reload without a card moves kernel text without bumping the port's epoch).
    struct KeptBindings {
        uint64_t                           bind_key       = 0ull;
        uint64_t                           kernel_epoch   = 0ull;
        uint64_t                           registry_epoch = 0ull;
        std::vector<::ge::TpcLaunchParams> params;  // by plan position
        std::vector<uint64_t>              sigs;    // hash_tpc_launch_sig of each bound launch
        std::vector<uint8_t>               bound;   // 1 once the position's launch is bound
        size_t                             count = 0u;
    };

    // What a kept plan's last passed pre-flight saw; a step that sees the same skips the pre-flight.
    struct ReadyStamp {
        bool              valid          = false;
        uint64_t          bind_key       = 0ull;
        uint64_t          kernel_epoch   = 0ull;
        uint64_t          registry_epoch = 0ull;
        uint64_t          bufs_sig       = 0ull;  // the buffers' VAs and which callbacks are set
        size_t            mme_templates  = 0u;
        const LaunchPort* port           = nullptr;
        bool operator==(const ReadyStamp& o) const noexcept {
            return valid == o.valid && bind_key == o.bind_key && kernel_epoch == o.kernel_epoch &&
                   registry_epoch == o.registry_epoch && bufs_sig == o.bufs_sig && mme_templates == o.mme_templates &&
                   port == o.port;
        }
    };

    // A reused plan (reuse_step_plan) and the pre-flight it last passed.
    struct KeptPlan {
        StepExecTrace trace;
        ReadyStamp    ready;
    };

    struct LiveReadiness;  // the pre-flight checks of a live plan (step_executor.cpp)
    struct LiveDispatch;   // one live step's dispatch through the port (step_executor.cpp)

    // The injected port, else the card's port when a card is set, else nullptr (dry run).
    LaunchPort* live_port() const noexcept;
    StepExecTrace compile_records(const StepRequest& req) const; // compile_step_plan before the record pass
    // The kept plan of `req` in place (compiled and kept on a miss), or `scratch` compiled when reuse is off or the
    // plan failed. `stamp` gets the kept plan's pre-flight stamp, nullptr for scratch.
    const StepExecTrace* plan_ref(const StepRequest& req, StepExecTrace& scratch, ReadyStamp** stamp) const;
    // Steps 1 to 5 of a live step into `trace`; `copy_ops` copies the plan's records into it (execute_live_step).
    void run_live_step(const StepRequest& req, const LiveStepBuffers& bufs, StepExecTrace& trace,
                       bool copy_ops) const;
    void        forget_prepared_cache() const noexcept;          // drops what was prepared without freeing it
    void        sync_abort_binding() const noexcept;
    static uint64_t resolve_weight_va(const OpDispatchRecord& rec,
                                      const LiveStepBuffers& bufs) noexcept;

    const CompiledModelGraph& graph_;
    const MmeCache&           mme_cache_;
    const TpcKernelRegistry&  tpc_registry_;
    SramArena&                sram_arena_;
    StepExecConfig            config_{};
    HybridAllReduce           hybrid_ar_{};
    DirectScalCard*           card_        = nullptr;
    mutable DirectScalLaunchPort card_port_{};    // forwards to card_; mutable so const steps can hand it out
    LaunchPort*               injected_port_ = nullptr;
    AbortCoordinator*         abort_coord_ = nullptr;
    PagedInt4KvPool*          kv_pool_     = nullptr;
    RecordPass                record_pass_{};

    DirectScalCard*           prepared_card_ = nullptr;  // the card the prepared launches and chains were made on

    mutable uint64_t cached_kernel_epoch_ = 0ull;
    mutable std::unordered_map<PreparedCacheKey, PreparedCacheEntry, PreparedCacheKeyHash> prepared_cache_;
    // reuse_step_plan: request key to its plan. Node based, so a step may hold a pointer to its plan; only a miss
    // inserts (and may clear), never while a step dispatches.
    mutable std::unordered_map<uint64_t, KeptPlan> plan_cache_;
    uint64_t plan_epoch_ = 0ull;  // bumped by set_record_pass: the records a request key compiles to changed
    // Request key to its kept TPC launches. Like the other mutable caches, one executor serves one rank thread (no
    // lock). Dropped on a card or port change and set_record_pass, never inside a step (a step holds its entry).
    mutable std::unordered_map<uint64_t, KeptBindings>  kept_binds_;
    mutable uint64_t                                    last_tpc_binds_              = 0ull;
    mutable uint64_t                                    last_sync_flush_count_       = 0ull;
    mutable uint64_t                                    last_async_flush_count_      = 0ull;
    mutable uint64_t                                    last_chain_host_spill_count_ = 0ull;
};

} // namespace banz
