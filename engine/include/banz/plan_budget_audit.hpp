#pragma once
// Static plan budget audit (port plan V11-18): a compiled step plan must fit the Gaudi 2 sync budgets of the
// PreparedChain it runs in (16 TPC and 8 MME owned SOBs with 15-bit counters, one monitor per engine, every id
// inside the sync manager and the SOBs in one 2,048 monitor group) and, at TP 2 or more, the in-chain all-reduce
// plan (SOB peak, monitor and SOB ids, one group, one scale-up NIC per peer link). Pure CPU; no card.
//
// Bound used: the whole step as ONE chain with every engine signalling on every launch. The executor splits a
// step into shorter chains at collectives, so a plan that fits this bound fits any split.

#include "banz/hw_direct_scal.hpp"
#include "banz/layer_graph.hpp"
#include "banz/roce_inchain_doorbell.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::plan_audit {

struct StepLaunchCount {
    uint32_t tpc_launches = 0u;  // one per TPC kernel an op references
    uint32_t mme_launches = 0u;  // one per GEMM op, two per MoE dispatch (gate-up and down)
    uint32_t collectives  = 0u;  // all-reduce calls per step
    uint32_t edma_ops     = 0u;  // SRAM prefetches (own EDMA SOBs, outside the chain budget)
};

struct ChainBudgetReport {
    StepLaunchCount launches;
    uint32_t tpc_launches_per_slot = 0u;  // launches one 15-bit TPC SOB counts before it rolls to the next slot
    uint32_t mme_launches_per_slot = 0u;
    uint32_t tpc_slots_needed      = 0u;
    uint32_t mme_slots_needed      = 0u;
    uint32_t monitors_needed       = 0u;  // one per TPC and MME engine
    uint32_t monitors_owned        = 0u;
    std::vector<std::string> problems;    // empty when the plan fits
    bool fits() const noexcept { return problems.empty(); }
};

struct AllReduceBudgetReport {
    bool        built          = false;
    uint32_t    calls_per_step = 0u;
    uint64_t    payload_bytes  = 0u;  // rows x hidden x 2 in checked 64-bit math (UINT64_MAX: overflow)
    uint32_t    max_sob_value  = 0u;
    std::vector<std::string> problems;
    bool fits() const noexcept { return problems.empty(); }
};

// Counts the TPC, MME, collective and EDMA launches of one compiled step (prologue, layers, epilogue).
StepLaunchCount count_step_launches(const ::ge::LayerGraph& graph);

// Checks the step against the PreparedChain sync config (default: the engine's own 24 SOB, 26 monitor layout)
// with every SOB counter capped at the public safe ceiling `kG2SafeMaxSobValue` (stricter than the chain
// compiler's internal 32,700).
ChainBudgetReport audit_chain_budget(const ::ge::LayerGraph& graph,
                                     const ::ge::ChainSyncConfig& cfg = ::ge::ChainSyncConfig{});

// Builds the in-chain all-reduce plan for `world` ranks (2, 4 or 8) at `rows` BF16 rows of `hidden` and checks
// it against the sync manager and NIC budgets. `self` is the rank (and module) whose plan is built.
AllReduceBudgetReport audit_allreduce_budget(uint32_t world, uint32_t self, uint32_t rows, uint32_t hidden,
                                             uint32_t calls_per_step);

}  // namespace banz::plan_audit
