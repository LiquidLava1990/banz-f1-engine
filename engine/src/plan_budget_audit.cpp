// Static plan budget audit (V11-18); see banz/plan_budget_audit.hpp.
#include "banz/plan_budget_audit.hpp"

#include "banz/direct_roce_nic.hpp"

#include <algorithm>
#include <iterator>
#include <set>

namespace banz::plan_audit {
namespace {

using namespace ::banz::inchain_roce;

constexpr uint32_t kScaleUpNicsPerCard = 21u;  // HLS-2: 24 NIC ports per card, 3 scale-out, 7 peers x 3 links
constexpr uint32_t kArRxSlotBytes = 1024u * 1024u;  // one peer receive slot of the in-chain all-reduce

// rows x hidden BF16 bytes in checked 64-bit math; false when the product does not fit 64 bits.
bool ar_payload_bytes(uint32_t rows, uint32_t hidden, uint64_t& bytes) {
    return !__builtin_mul_overflow(uint64_t{rows}, uint64_t{hidden}, &bytes) &&
           !__builtin_mul_overflow(bytes, uint64_t{2u}, &bytes);
}

void count_op(const ::ge::LayerOpNode& op, StepLaunchCount& c) {
    c.tpc_launches += static_cast<uint32_t>(op.referenced_kernels().size());
    switch (op.kind) {
        case ::ge::LayerOpKind::OpMmeGemm:      c.mme_launches += 1u; break;
        case ::ge::LayerOpKind::OpMoeDispatch:  c.mme_launches += 2u; break;
        case ::ge::LayerOpKind::OpCollective:   c.collectives += 1u; break;
        case ::ge::LayerOpKind::OpEdmaPrefetch: c.edma_ops += 1u; break;
        default: break;
    }
}

uint32_t ceil_div(uint64_t a, uint64_t b) noexcept {
    return b == 0u ? 0u : static_cast<uint32_t>((a + b - 1u) / b);
}

template <typename Ids>
bool distinct_and_below(const Ids& ids, uint32_t max_id) {
    const std::set<uint32_t> seen(std::begin(ids), std::end(ids));
    const bool below = std::all_of(std::begin(ids), std::end(ids), [&](uint32_t id) { return id <= max_id; });
    return below && seen.size() == static_cast<size_t>(std::size(ids));
}

template <typename Ids>
bool one_monitor_group(const Ids& ids) {
    const uint32_t group = static_cast<uint32_t>(*std::begin(ids)) >> kG2SobBankGroupShift;
    return std::all_of(std::begin(ids), std::end(ids),
                       [&](uint32_t id) { return (id >> kG2SobBankGroupShift) == group; });
}

void check_chain_ids(const ::ge::ChainSyncConfig& cfg, ChainBudgetReport& r) {
    std::vector<uint32_t> sobs(std::begin(cfg.tpc_sobs), std::end(cfg.tpc_sobs));
    sobs.insert(sobs.end(), std::begin(cfg.mme_sobs), std::end(cfg.mme_sobs));
    std::vector<uint32_t> mons(std::begin(cfg.mon_tpc), std::begin(cfg.mon_tpc) + std::min(cfg.num_tpc, 24u));
    mons.insert(mons.end(), std::begin(cfg.mon_mme), std::begin(cfg.mon_mme) + std::min(cfg.num_mme, 2u));
    if (!distinct_and_below(sobs, kG2MaxSobId)) r.problems.push_back("chain SOB ids repeat or exceed 8191");
    if (!one_monitor_group(sobs)) r.problems.push_back("chain SOBs span two 2,048 monitor groups");
    if (!distinct_and_below(mons, kG2MaxMonId)) r.problems.push_back("chain monitor ids repeat or exceed 2047");
}

std::vector<InChainPeerLinkEndpoint> make_endpoints(uint32_t world, uint32_t self, uint32_t links, uint64_t rx_base) {
    uint64_t lbw64 = 0u;
    uint32_t lbu = 0u, sob0 = 0u, sob1 = 0u;
    compute_sm_sob_addrs(1u, 2560u, lbw64, sob0, lbu);
    compute_sm_sob_addrs(1u, 2561u, lbw64, sob1, lbu);
    std::vector<InChainPeerLinkEndpoint> eps;
    for (uint32_t p = 0u; p < world; ++p) {
        const auto hw = ::banz::hls2_scaleup_links(self, p);
        for (uint32_t li = 0u; p != self && li < links; ++li) {
            InChainPeerLinkEndpoint ep{};
            ep.peer_rank = p;
            ep.link_idx = li;
            ep.hw_nic = hw[li].valid() ? hw[li].local_nic : ::banz::kG2InvalidNic;
            ep.usr_fifo_num = 1u + li % 2u;
            ep.regs_offset = (li % 2u == 0u) ? kG2NicDoorbell0SubOffset : kG2NicDoorbell1SubOffset;
            ep.qp_handle = 0xCAFE0000ULL + eps.size() + 1u;
            ep.qp_num = 1000u + self * 64u + static_cast<uint32_t>(eps.size());
            ep.wq_depth = 1024u;
            ep.peer_rx_scratch_va[0] = rx_base + uint64_t(p) * 0x10000000ULL + uint64_t(self) * 0x00200000ULL;
            ep.peer_rx_scratch_va[1] = ep.peer_rx_scratch_va[0] + 0x01000000ULL;
            ep.peer_sob_rx_lbw27[0] = sob0;
            ep.peer_sob_rx_lbw27[1] = sob1;
            eps.push_back(ep);
        }
    }
    return eps;
}

// Ranks are modules: world 8 spans both nodes (explicit opt-in), world 2 and 4 stay on modules 0 to 3.
InChainDoorbellConfig ar_config(uint32_t world, uint32_t self, uint32_t payload, uint32_t calls,
                                SobResetPolicy policy) {
    InChainDoorbellConfig cfg{};
    cfg.enabled = true;
    cfg.allow_node_b = true;
    cfg.allow_cross_node_tp8 = world == 8u;
    cfg.allowed_peer_mask = world == 8u ? kAllNodesModuleMask : kNodeBModuleMask;
    cfg.world_size = world;
    cfg.self_rank = self;
    cfg.local_module = self;
    cfg.calls_per_step = calls;
    cfg.payload_bytes = payload;
    cfg.rx_slot_bytes = kArRxSlotBytes;
    cfg.sob_reset_policy = policy;
    cfg.local_src_va = 0x100100000000ULL + uint64_t(self) * 0x10000000ULL;
    for (uint32_t b = 0u; b < kNumPingPongBanks; ++b) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            cfg.local_rx_scratch_va[b][r] = r == self ? 0u : 0x100200000000ULL + uint64_t(self) * 0x10000000ULL +
                                                             uint64_t(b) * 0x01000000ULL + uint64_t(r) * 0x00200000ULL;
        }
    }
    cfg.sync.engine_fence_rdata_addr = gaudi2_tpc_fence3_rdata_lbw(0u);
    cfg.sync.reserved_compute_sobs = {2554u, 2555u, 2556u, 2557u, 2558u, 2559u};
    cfg.endpoints = make_endpoints(world, self, select_adaptive_links_per_peer(payload), 0x100200000000ULL);
    return cfg;
}

template <typename Endpoints>
bool distinct_nics(const Endpoints& eps) {
    std::set<uint32_t> nics;
    for (const auto& e : eps) nics.insert(e.hw_nic);
    return nics.size() == eps.size() && eps.size() <= kScaleUpNicsPerCard;
}

void check_ar_plan(const InChainAllReduceStepPlan& plan, uint32_t world, uint32_t calls, AllReduceBudgetReport& r) {
    r.max_sob_value = std::max<uint32_t>(r.max_sob_value, plan.max_sob_value_reached);
    if (plan.expected_signals_per_call != (world - 1u) * plan.active_links_per_peer) {
        r.problems.push_back("a call does not wait on every peer link");
    }
    if (plan.max_sob_value_reached > kG2SafeMaxSobValue) r.problems.push_back("SOB peak above 28,000");
    if (plan.mon_id > kG2MaxMonId || plan.sob_rx[0] > kG2MaxSobId || plan.sob_rx[1] > kG2MaxSobId) {
        r.problems.push_back("monitor or SOB id outside the sync manager");
    }
    if ((plan.sob_rx[0] >> kG2SobBankGroupShift) != (plan.sob_rx[1] >> kG2SobBankGroupShift)) {
        r.problems.push_back("receive SOBs span two monitor groups");
    }
    if (!distinct_nics(plan.endpoints)) r.problems.push_back("NIC reused or more than 21 scale-up links");
    if (plan.per_call_doorbell_qman.size() != calls) r.problems.push_back("doorbell streams differ from calls");
}

}  // namespace

StepLaunchCount count_step_launches(const ::ge::LayerGraph& graph) {
    StepLaunchCount c;
    for (const auto& op : graph.prologue_ops()) count_op(op, c);
    for (const auto& lp : graph.layers()) {
        for (const auto& op : lp.ops) count_op(op, c);
    }
    for (const auto& op : graph.epilogue_ops()) count_op(op, c);
    return c;
}

ChainBudgetReport audit_chain_budget(const ::ge::LayerGraph& graph, const ::ge::ChainSyncConfig& cfg) {
    ChainBudgetReport r;
    r.launches = count_step_launches(graph);
    r.tpc_launches_per_slot = kG2SafeMaxSobValue / std::max(1u, cfg.num_tpc);
    r.mme_launches_per_slot = kG2SafeMaxSobValue / std::max(1u, cfg.num_mme);
    r.tpc_slots_needed = ceil_div(r.launches.tpc_launches, r.tpc_launches_per_slot);
    r.mme_slots_needed = ceil_div(r.launches.mme_launches, r.mme_launches_per_slot);
    r.monitors_needed = cfg.num_tpc + cfg.num_mme;
    r.monitors_owned = static_cast<uint32_t>(std::size(cfg.mon_tpc) + std::size(cfg.mon_mme));
    if (r.tpc_slots_needed > ::ge::ChainSyncConfig::kNumTpcSobs) {
        r.problems.push_back("TPC signals overflow the 16 owned TPC SOBs");
    }
    if (r.mme_slots_needed > ::ge::ChainSyncConfig::kNumMmeSobs) {
        r.problems.push_back("MME signals overflow the 8 owned MME SOBs");
    }
    if (r.monitors_needed > r.monitors_owned) r.problems.push_back("more engines than owned monitors");
    check_chain_ids(cfg, r);
    return r;
}

AllReduceBudgetReport audit_allreduce_budget(uint32_t world, uint32_t self, uint32_t rows, uint32_t hidden,
                                             uint32_t calls_per_step) {
    AllReduceBudgetReport r;
    r.calls_per_step = calls_per_step;
    if (!ar_payload_bytes(rows, hidden, r.payload_bytes)) {
        r.payload_bytes = UINT64_MAX;
        r.problems.push_back("all-reduce payload rows x hidden x 2 overflows 64 bits");
        return r;
    }
    if (r.payload_bytes > kArRxSlotBytes) {
        r.problems.push_back("all-reduce payload of " + std::to_string(r.payload_bytes) + " bytes (" +
                             std::to_string(rows) + " rows x " + std::to_string(hidden) +
                             " x 2) exceeds the 1 MiB peer receive slot");
        return r;
    }
    if (calls_per_step % 2u != 0u) {
        r.problems.push_back("odd all-reduce calls per step (ping-pong banks need an even count)");
        return r;
    }
    const auto payload = static_cast<uint32_t>(r.payload_bytes);  // at most the 1 MiB slot: narrowing is exact
    for (const SobResetPolicy policy : {SobResetPolicy::kCausalPerCall, SobResetPolicy::kMonotonicStepTail}) {
        InChainAllReduceStepPlan plan;
        if (!build_inchain_allreduce_step_plan(ar_config(world, self, payload, calls_per_step, policy), plan) ||
            !plan.valid) {
            r.problems.push_back("all-reduce plan does not build: " + plan.error_detail);
            return r;
        }
        check_ar_plan(plan, world, calls_per_step, r);
    }
    r.built = true;
    return r;
}

}  // namespace banz::plan_audit
