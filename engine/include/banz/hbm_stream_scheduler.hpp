// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: model-agnostic decode-chain IR, chain census analyzer,
// HBM-never-idle EDMA->SRAM prefetch planner, and calibrated analytic step-time
// simulator (`engine/include/banz/hbm_stream_scheduler.hpp`).
//
// Pure CPU, no device, no Synapse, no engine runtime dependency. The IR is a
// flat per-step op list (`OpRecord`) that any runner can emit, either from a
// model template (`tools/banz_layer_fusion_planner.hpp`) or from a real
// `ge::ChainOpSpec` dump (see `docs/E2E_80PCT_COMPILER_DESIGN.md`, hook H1).
//
// Design rules learned from the busted `edma_sram_prefetch` (BUST-12) attempt:
//   R1. EDMA moves bytes ONLY inside TPC-only windows (HBM otherwise idle);
//       never concurrently with an MME weight stream (shared HBM crossbar, the
//       old path measured 651 GB/s contended vs 1,329 GB/s direct MME).
//   R2. EDMA transfers live in the SAME single-doorbell PreparedChain (EDMA
//       queue self-sequenced with MON_ARM + FENCE on chain SOBs), never in
//       per-layer outer barriers (the old path shattered 40L into 81 outer bars).
//   R3. Only compile-time-static weights are prefetched (dynamic EDMA WD
//       context is a known HW fault); routed experts stay on direct HBM / op9.
//   R4. The ring is bounded and carved from SRAM pins that measured worth
//       ~0.022 ms at B=1; base pins + op9 scratch + auto-SRAM activations stay.
//   R5. An op is prefetched only when its predicted saving beats the extra
//       MME-wait barrier cost (net-positive rule), so the pass can never
//       regress the chain in the model.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::hbmsched {

// --------------------------------------------------------------------------
// 1. IR
// --------------------------------------------------------------------------

enum class Engine : uint8_t {
    kTpc       = 0u,
    kMme       = 1u, // Static dense MME GEMM (weights known at compile time)
    kOp9       = 2u, // Dynamic routed-expert MME wave (expert ids known on device only)
    kEdma      = 3u, // Planner-inserted EDMA prefetch (never present in input traces)
    kAllReduce = 4u, // Tensor-parallel all-reduce (host or in-chain)
    kHost      = 5u, // Host-side work on the step critical path
};

enum class OpRole : uint8_t {
    kOther = 0u,
    kNorm,          // RMSNorm / LayerNorm / group norm
    kResidual,      // Residual add
    kQuantFp8,      // Standalone activation FP8 quantization
    kDequant,       // Weight or output scale dequant
    kActivation,    // SiLU / SwiGLU / sigmoid gate
    kRope,          // Rotary embedding / KV scatter
    kAttention,     // Decode attention core
    kRecurrent,     // GDN / KDA recurrence, conv1d
    kRouter,        // MoE router score + top-k
    kMoeGather,     // MoE gather / pack / dedup
    kMoeScatter,    // MoE weighted scatter / combine
    kHyperConn,     // Hyper-connection / mHC stream mixing
    kKvCache,       // KV quant / dequant / index
    kSampler,       // Top-k / sampling / penalties
    kEmbed,         // Embedding lookup
    kGemm,          // Dense GEMM (MME)
    kMoeGemm,       // Routed-expert GEMM (op9 / MME / TPC f8mac)
    kCollective,    // All-reduce
};

inline const char* engine_name(Engine e) noexcept {
    switch (e) {
        case Engine::kTpc:       return "TPC";
        case Engine::kMme:       return "MME";
        case Engine::kOp9:       return "OP9";
        case Engine::kEdma:      return "EDMA";
        case Engine::kAllReduce: return "AR";
        case Engine::kHost:      return "HOST";
    }
    return "?";
}
const char* role_name(OpRole r) noexcept;

inline constexpr uint32_t kNoLayer = 0xFFFFFFFFu;
inline constexpr uint32_t kNumTpc  = 24u;

struct OpRecord {
    std::string name;                 // Kernel ELF / GEMM name (plain, stable)
    Engine      engine        = Engine::kTpc;
    OpRole      role          = OpRole::kOther;
    uint32_t    layer         = kNoLayer;
    uint32_t    tpc_boxes     = 1u;   // Active TPC engines (1..24) for TPC ops
    uint32_t    parallel_units = 1u;  // Independent work units the op could split into (grid sizing input)
    uint64_t    weight_bytes  = 0u;   // Weight bytes read from HBM per step
    uint64_t    act_bytes     = 0u;   // Activation / state / KV bytes R+W per step (includes write_bytes)
    uint64_t    write_bytes   = 0u;   // Portion of act_bytes that are HBM writes (state rewrite, outputs, appends)
    uint64_t    weight_id     = 0u;   // Stable weight tensor ID (0 = unknown); dequant->MME matching uses it
    uint64_t    in_value      = 0u;   // Primary input value ID (0 = unknown)
    uint64_t    out_value     = 0u;   // Primary output value ID (0 = unknown)
    bool        weight_static = true; // Weight address fixed at compile time (prefetchable)
    bool        barrier_before = true;// Inner barrier (MON_ARM + FENCE) before this op
    bool        sibling_of_prev = false; // Independent of previous op (same DAG level)
    bool        fp8_out       = false;// Produces an FP8 activation (epilogue present)
    double      compute_us    = 0.0;  // Optional per-op engine-busy estimate (0 = cost model default)
    uint32_t    fused_from    = 1u;   // Number of original ops this op replaces (planner output)
    bool        weight_in_sram = false; // Planner output: B operand rewritten to SRAM ring
    bool        sram_native   = false; // Weights already SRAM-resident (dequant scratch / pins); not HBM bytes
    bool        local_fence_only = false; // Planner output: same-partition TPC->TPC, local EB instead of MON_ARM+FENCE
};

struct ModelTrace {
    std::string           model;      // e.g. "qwen4-35b-a3b"
    std::string           config;     // e.g. "tp1 b1 decode"
    uint32_t              num_layers = 0u;
    uint32_t              batch      = 1u;
    double                e2e_active_bytes = 0.0; // READ bytes R for the E2E % metric (0 = sum of modeled op reads)
    std::vector<OpRecord> ops;
};

// --------------------------------------------------------------------------
// 2. Chain census analyzer
// --------------------------------------------------------------------------

struct LayerCensus {
    uint32_t layer          = kNoLayer;
    uint32_t ops            = 0u;
    uint32_t tpc_ops        = 0u;
    uint32_t mme_ops        = 0u; // Static MME + op9
    uint32_t other_ops      = 0u; // AR / host
    uint32_t barriers       = 0u;
    uint32_t engine_switches = 0u; // TPC<->MME handoffs inside the layer
    uint32_t tpc_under_24   = 0u; // TPC ops using < 24 TPCs
    uint32_t standalone_fp8 = 0u; // Standalone FP8 quant ops
    double   avg_tpc_boxes  = 0.0;
    uint64_t weight_bytes   = 0u;
    uint64_t act_bytes      = 0u;
    double   bytes_per_op   = 0.0;
    uint32_t ideal_ops      = 4u;  // "about 4 big ops per layer" target
    int32_t  excess_ops     = 0;   // ops - ideal_ops
};

struct ChainCensus {
    std::string              model;
    std::string              config;
    std::vector<LayerCensus> layers;   // One entry per distinct layer id (pre/post = kNoLayer bucket last)
    LayerCensus              total{};
    uint32_t                 distinct_kernels = 0u; // Unique TPC kernel names (I-cache churn proxy)
    uint32_t                 tpc_mme_transitions = 0u;
};

ChainCensus analyze_chain(const ModelTrace& trace, uint32_t ideal_ops_per_layer = 4u);

// --------------------------------------------------------------------------
// 3. Calibrated cost model + simulator
// --------------------------------------------------------------------------

// All constants are documented in docs/E2E_80PCT_COMPILER_DESIGN.md section 4.
struct CostModel {
    double hbm_peak_gbps         = 2450.0;
    // MME direct-HBM streaming: bytes / mme_hbm_gbps + mme_fix_hbm_us per op.
    double mme_hbm_gbps          = 2273.0; // Static grouped-MME image best measured
    double mme_fix_hbm_us        = 1.5;    // Descriptor + SB fill + first-byte latency per MME op
    // MME reading weights from SRAM.
    double mme_sram_gbps         = 2625.0; // SRAM read half of 5,250.8 GB/s full duplex
    double mme_fix_sram_us       = 0.9;    // Lower first-byte latency, same descriptor cost
    // Routed-expert op9 waves (per wave): fixed + bytes / rate.
    double op9_gbps              = 1329.0; // Measured 8-expert direct MME (25.2-27.7 us for 32 MiB)
    double op9_fix_us            = 3.0;
    // TPC per-op costs (B=1 calibration: 4.32 us marginal = 1.08 barrier + 3.24 rest).
    double tpc_dispatch_us       = 2.2;    // ARC dispatch + QMAN descriptor + pipeline fill
    double tpc_compute_default_us = 1.04;  // Engine busy at the op's current grid (B=1 default)
    double tpc_parallel_fraction = 0.7;    // Fraction of compute that scales with 1/boxes
    double barrier_us            = 1.08;   // MON_ARM + FENCE3 per inner barrier
    double local_fence_us        = 0.25;   // Same-engine NOP(EB=1) ordering when partitions match
    double tpc_weight_gbps_24    = 1000.0; // TPC f8mac weight streaming cap at 24 TPCs (Lane A TPC-path fit)
    double tpc_weight_gbps_box   = 75.0;   // Per-TPC weight streaming rate below the cap
    double handoff_us            = 1.3;    // Idle gap per TPC<->MME transition (0.75 ms forensic / ~570 transitions)
    double tpc_act_gbps          = 1800.0; // TPC activation/state streaming rate
    double allreduce_us          = 37.75;  // Host AR: 24.75 us FastArShm + 13 us submit (GLM TP4)
    double host_us               = 120.0;  // Host submit + poll per step
    // EDMA prefetch engine (5 compute EDMAs).
    double edma_gbps             = 1048.6; // Measured 5-EDMA pure wire rate
    double edma_contended_gbps   = 651.0;  // Measured 5-EDMA rate while an MME streams from HBM
    double edma_issue_us         = 0.8;    // Per-transfer QMAN launch
    double edma_wait_barrier_us  = 1.08;   // Extra MME wait on EDMA-done SOB (0 with compound monitor)
    double edma_window_safety    = 0.8;    // Fraction of a predicted TPC window the plan may fill
    // Residual (unexplained) time per step, absorbed by calibration. Scaled per op in
    // the optimistic scenario (per-op I-cache/ARC stalls), held fixed in the pessimistic one.
    double residual_us           = 0.0;
    double residual_per_op_frac  = 0.0;    // 0 = fixed, 1 = fully proportional to op count
    uint32_t residual_ref_ops    = 0u;     // Op count the residual was calibrated against
    // Batch scaling of TPC compute (B=1 -> 1.0, forensic: ~7.8/3.24 at B=16).
    double tpc_compute_batch_scale = 1.0;
};


// --------------------------------------------------------------------------
// 4. HBM-never-idle prefetch plan types
// --------------------------------------------------------------------------

struct SramBudget {
    uint64_t sram_usable_bytes   = 50329600ULL; // 48 MiB - 2 KiB (live scal_get_sram_size)
    uint64_t base_pin_bytes      = 8800000ULL;  // Base hot pins kept (8.8 MiB tier)
    uint64_t op9_scratch_bytes   = 3700000ULL;  // op9 dedup scratch
    uint64_t auto_sram_act_bytes = 4000000ULL;  // Auto-SRAM activation webs at this batch
    uint64_t ring_cap_bytes      = 0ULL;        // 0 = all remaining SRAM
};

uint64_t ring_capacity(const SramBudget& b) noexcept;

inline constexpr uint32_t kStepStart = 0xFFFFFFFFu; // "issue at step start" sentinel

struct PrefetchChunk {
    uint32_t issue_after_op = kStepStart; // EDMA waits on completion SOB of this op (window opener)
    uint64_t bytes          = 0u;
};

struct PrefetchItem {
    uint32_t mme_op_index     = 0u; // Consuming static MME op (index into the trace)
    uint32_t release_after_op = 0u; // Ring bytes reusable after this op completes (== mme_op_index)
    uint64_t bytes            = 0u;
    uint64_t ring_offset      = 0u;
    double   pred_saving_us   = 0.0;
    std::vector<PrefetchChunk> chunks; // FIFO on the EDMA queue, each gated on a window opener
};

struct PrefetchPlan {
    std::vector<PrefetchItem> items;
    uint64_t ring_bytes            = 0u;
    uint64_t peak_ring_use         = 0u;
    uint64_t prefetched_bytes      = 0u;
    uint64_t prefetchable_bytes    = 0u; // Static MME bytes in the trace
    uint32_t candidate_ops         = 0u;
    uint32_t rejected_net_negative = 0u;
    uint32_t rejected_no_window    = 0u;
    uint32_t rejected_ring_full    = 0u;
    double   predicted_saving_us   = 0.0;
};

struct PrefetchConfig {
    SramBudget budget{};
    uint64_t   min_op_bytes = 1ULL << 20; // Skip tiny ops (barrier would dominate)
    uint32_t   edma_engines = 5u;
};

// --------------------------------------------------------------------------
// 5. Simulator + passes
// --------------------------------------------------------------------------

struct OpTiming {
    double start_us  = 0.0;
    double end_us    = 0.0;
    double busy_us   = 0.0;  // Engine-busy part
    double over_us   = 0.0;  // Dispatch + barrier + handoff part
    bool   hbm_mme   = false;// True when this op streams MME weights from HBM
};

struct SimBreakdown {
    double step_us          = 0.0;
    double mme_stream_us    = 0.0;
    double mme_fix_us       = 0.0;
    double op9_us           = 0.0;
    double tpc_compute_us   = 0.0;
    double tpc_dispatch_us  = 0.0;
    double barrier_us       = 0.0;
    double handoff_us       = 0.0;
    double act_us           = 0.0;
    double allreduce_us     = 0.0;
    double host_us          = 0.0;
    double residual_us      = 0.0;
    double edma_stall_us    = 0.0; // MME waited for an unfinished EDMA transfer
    double edma_contention_us = 0.0; // MME slowed by an EDMA chunk spilling into its stream
    double active_bytes     = 0.0; // Physical HBM READ bytes R counted for the E2E read % (writes excluded)
    double write_bytes      = 0.0; // Modeled HBM write bytes W (state rewrites, outputs, appends)
    double bus_pct          = 0.0; // (R + W) / step / peak: bus feasibility, not the requested metric
    double prefetched_bytes = 0.0;
    double e2e_pct          = 0.0; // Read %: R / step / peak (internal metric; writes never in the numerator)
    uint32_t ops            = 0u;
    uint32_t barriers       = 0u;
};

// Serial-chain discrete simulation (B=1 decode is a dependency chain; `sibling_of_prev` ops on
// a different engine overlap their predecessor). When `plan` is non-null the EDMA queue runs as a
// background resource: full rate while no MME streams from HBM, contended rate otherwise (and the
// MME pays for the shared bytes), and each SRAM-sourced MME op waits for its last chunk.
SimBreakdown simulate(const ModelTrace& trace, const CostModel& cm,
                      const PrefetchPlan* plan = nullptr,
                      std::vector<OpTiming>* timeline = nullptr);

// Calibrates `cm.residual_us` so simulate(trace) reproduces `measured_step_us` and records
// `residual_ref_ops`. Returns the residual (negative means the model over-predicts).
double calibrate_residual(const ModelTrace& trace, CostModel& cm, double measured_step_us,
                          double residual_per_op_frac);

// Predicted per-op saving of sourcing `bytes` from SRAM instead of HBM (net of the extra wait).
double prefetch_saving_us(const CostModel& cm, uint64_t bytes) noexcept;

// Plans prefetches against the simulated timeline of `in` and returns the rewritten trace
// (static MME ops marked `weight_in_sram`) in `out_trace`. Indices are preserved.
PrefetchPlan plan_prefetch(const ModelTrace& in, const CostModel& cm, const PrefetchConfig& cfg,
                           ModelTrace& out_trace);

// Verifies ring bounds, address/time non-overlap of live ring intervals (FIFO offsets), chunk
// gating strictly before the consumer, FIFO window order, and static-MME-only consumers.
// Returns an empty string when valid, else the first violation.
std::string verify_prefetch_plan(const PrefetchPlan& plan, const ModelTrace& out_trace);

} // namespace banz::hbmsched
