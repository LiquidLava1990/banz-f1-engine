// SPDX-License-Identifier: Apache-2.0
// Banz F1: CPU-only E2E compiler report (census + calibrated pass simulator + fusion ranking).
// Usage: banz_e2e_compiler_report [--section census|sim|fusion|all]
// Prints markdown. No device, no network.
#include "banz/hbm_stream_scheduler.hpp"
#include "banz_layer_fusion_planner.hpp"
#include "banz_model_op_templates.hpp"
#include "banz_chain_trace_export.hpp"
#include "banz_hbm_window.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace banz;
using hbmsched::ChainCensus;
using hbmsched::CostModel;
using hbmsched::ModelTrace;
using hbmsched::SimBreakdown;

namespace {

struct Config {
    std::string name;     // plain name
    std::string runner;   // "qwen4" | "glm53"
    uint32_t    batch;
    double      measured_ms;
    std::string measured_src;
};

ModelTrace build(const Config& c) {
    if (c.runner == "qwen4") return optemplates::qwen4_decode_trace(c.batch);
    const double ar = (c.batch == 1u) ? 37.75 : 45.0;
    return optemplates::glm53_tp4_decode_trace(c.batch, 2u, ar);
}

CostModel base_cost(const Config& c) {
    CostModel cm{};
    cm.tpc_compute_batch_scale = optemplates::tpc_batch_scale(c.batch);
    return cm;
}

hbmsched::PrefetchConfig prefetch_cfg(const Config& c, bool dequant_removed) {
    hbmsched::PrefetchConfig pc{};
    pc.budget.auto_sram_act_bytes = (c.batch == 1u) ? 0ULL : 8000000ULL;
    if (c.runner == "glm53") {
        // GLM keeps ~14 MB pins; MLA/MoE dequant scratch occupies ~32 MB until dequant elimination.
        pc.budget.base_pin_bytes = 14000000ULL;
        pc.budget.op9_scratch_bytes = dequant_removed ? 0ULL : 33554432ULL;
    }
    return pc;
}

fusion::MoeBatchModel moe_model_for(const Config& c) {
    fusion::MoeBatchModel m{};
    if (c.runner == "glm53") {
        m.experts = 288.0;
        m.expert_bytes = 6.0 * 1048576.0; // TP4 per-rank slice of gate_up + down FP8
        m.layers = 42.0;
    }
    return m;
}

void print_census(const ChainCensus& cc) {
    std::printf("\n### Census: %s (%s)\n\n", cc.model.c_str(), cc.config.c_str());
    std::printf("| Layer group | Layers | Ops/layer | TPC | MME | Barriers | TPC<24 boxes | Avg TPC boxes | Std-alone FP8 | MB/layer | KB/op | Excess vs 4 |\n");
    std::printf("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n");
    // Group identical per-layer signatures.
    struct Key { uint32_t ops, tpc, mme, bar; uint64_t mb; bool operator<(const Key& o) const {
        return std::tie(ops, tpc, mme, bar, mb) < std::tie(o.ops, o.tpc, o.mme, o.bar, o.mb); } };
    std::map<Key, std::vector<const hbmsched::LayerCensus*>> groups;
    const hbmsched::LayerCensus* post = nullptr;
    for (const auto& l : cc.layers) {
        if (l.layer == hbmsched::kNoLayer) { post = &l; continue; }
        groups[{l.ops, l.tpc_ops, l.mme_ops, l.barriers, (l.weight_bytes + l.act_bytes) / 1000000u}].push_back(&l);
    }
    for (const auto& g : groups) {
        const auto& l = *g.second.front();
        std::string ids;
        for (size_t i = 0; i < g.second.size() && i < 4; ++i) ids += (i ? "," : "") + std::to_string(g.second[i]->layer);
        if (g.second.size() > 4) ids += ",...";
        std::printf("| L%s | %zu | %u | %u | %u | %u | %u | %.1f | %u | %.1f | %.0f | %d |\n", ids.c_str(),
                    g.second.size(), l.ops, l.tpc_ops, l.mme_ops, l.barriers, l.tpc_under_24, l.avg_tpc_boxes,
                    l.standalone_fp8, double(l.weight_bytes + l.act_bytes) / 1e6, l.bytes_per_op / 1e3,
                    l.excess_ops);
    }
    if (post) {
        std::printf("| pre/post | 1 | %u | %u | %u | %u | %u | %.1f | %u | %.1f | %.0f | %d |\n", post->ops,
                    post->tpc_ops, post->mme_ops, post->barriers, post->tpc_under_24, post->avg_tpc_boxes,
                    post->standalone_fp8, double(post->weight_bytes + post->act_bytes) / 1e6,
                    post->bytes_per_op / 1e3, post->excess_ops);
    }
    const auto& t = cc.total;
    std::printf("| **Total** | %u | %u | %u | %u | %u | %u | %.1f | %u | %.1f | %.0f | %d |\n", cc.layers.size() ? uint32_t(cc.layers.size() - (post ? 1 : 0)) : 0u,
                t.ops, t.tpc_ops, t.mme_ops, t.barriers, t.tpc_under_24, t.avg_tpc_boxes, t.standalone_fp8,
                double(t.weight_bytes + t.act_bytes) / 1e6, t.bytes_per_op / 1e3, t.excess_ops);
    std::printf("\nTotals: %u ops (%u TPC, %u MME/op9, %u AR/host), %u barriers, %u TPC<->MME transitions, "
                "%u distinct TPC kernels, ideal ~%u ops.\n",
                t.ops, t.tpc_ops, t.mme_ops, t.other_ops, t.barriers, cc.tpc_mme_transitions,
                cc.distinct_kernels, t.ideal_ops);
}

struct PassRow {
    std::string name;
    double step_fixed = 0.0, step_perop = 0.0;
    double pct_fixed = 0.0, pct_perop = 0.0;
    uint32_t ops = 0u;
    std::string note;
};

double ideal_four_ops_ms(const ModelTrace& t, const CostModel& cm, double active_bytes) {
    const double layers = double(t.num_layers);
    const double over = layers * 4.0 * (cm.tpc_dispatch_us + cm.barrier_us) + layers * 2.0 * cm.handoff_us;
    const double stream = active_bytes / (cm.mme_hbm_gbps * 1e3);
    return (stream + over + cm.host_us) / 1e3;
}

void run_sim(const Config& c) {
    ModelTrace base = build(c);
    CostModel cm_fixed = base_cost(c), cm_perop = base_cost(c);
    const double r_fixed = hbmsched::calibrate_residual(base, cm_fixed, c.measured_ms * 1e3, 0.0);
    (void)hbmsched::calibrate_residual(base, cm_perop, c.measured_ms * 1e3, 1.0);
    const SimBreakdown b0 = hbmsched::simulate(base, cm_fixed);

    std::printf("\n### Simulator: %s, %u user(s) (measured %.2f ms, %s)\n\n", c.name.c_str(), c.batch,
                c.measured_ms, c.measured_src.c_str());
    std::printf("Modeled components before residual (ms): MME stream %.2f, MME fixed %.2f, op9 %.2f, TPC busy %.2f, "
                "TPC dispatch %.2f, barriers %.2f, handoffs %.2f, all-reduce %.2f, host %.2f; residual %.2f "
                "(%.0f%% of step); reads R %.2f GB, writes W %.2f GB (W/R %.1f%%), bus (R+W) %.1f%% of peak.\n\n",
                b0.mme_stream_us / 1e3, b0.mme_fix_us / 1e3, b0.op9_us / 1e3, b0.tpc_compute_us / 1e3,
                b0.tpc_dispatch_us / 1e3, b0.barrier_us / 1e3, b0.handoff_us / 1e3, b0.allreduce_us / 1e3,
                b0.host_us / 1e3, r_fixed / 1e3, 100.0 * r_fixed / (c.measured_ms * 1e3), b0.active_bytes / 1e9,
                b0.write_bytes / 1e9, 100.0 * b0.write_bytes / b0.active_bytes, b0.bus_pct);

    auto eval = [&](const std::string& name, const ModelTrace& t, const hbmsched::PrefetchPlan* plan,
                    const std::string& note) {
        PassRow r{};
        r.name = name;
        const SimBreakdown f = hbmsched::simulate(t, cm_fixed, plan);
        const SimBreakdown p = hbmsched::simulate(t, cm_perop, plan);
        // E2E % always uses the baseline active bytes (same tokens, same weights).
        r.step_fixed = f.step_us / 1e3;
        r.step_perop = p.step_us / 1e3;
        r.pct_fixed = 100.0 * b0.active_bytes / (f.step_us * cm_fixed.hbm_peak_gbps * 1e3);
        r.pct_perop = 100.0 * b0.active_bytes / (p.step_us * cm_fixed.hbm_peak_gbps * 1e3);
        r.ops = f.ops;
        r.note = note;
        return r;
    };

    std::vector<PassRow> rows;
    rows.push_back(eval("Today (calibrated)", base, nullptr, "residual held fixed / scaled per op"));

    const std::string rn = c.runner;
    const auto mb = moe_model_for(c);
    const auto mo = fusion::moe_batch_options(c.batch, mb);

    // Single passes on today's chain.
    fusion::HorizontalMmeReport hr{};
    auto hm = fusion::fuse_horizontal_mme(base, &hr);
    rows.push_back(eval("P0 horizontal MME fusion (T1-02)", hm, nullptr, std::to_string(hr.ops_removed) + " MME ops merged"));
    auto fus_exist = fusion::apply_fusions(base, rn, fusion::kAllowExisting);
    rows.push_back(eval("P1a TPC fusion, existing kernels", fus_exist.trace, nullptr,
                        std::to_string(fus_exist.ops_before - fus_exist.ops_after) + " ops removed"));
    auto fus_all = fusion::apply_fusions(base, rn, fusion::kAllowAll);
    rows.push_back(eval("P1b TPC fusion, incl. missing kernels", fus_all.trace, nullptr,
                        std::to_string(fus_all.ops_before - fus_all.ops_after) + " ops removed"));
    fusion::EpilogueReport er{};
    auto epi = fusion::place_fp8_epilogues(base, &er);
    rows.push_back(eval("P2 FP8 epilogue placement", epi, nullptr,
                        std::to_string(er.folded) + " folded, " + std::to_string(er.kept_hidden) + " already hidden"));
    fusion::GridReport gr{};
    auto grid = fusion::size_tpc_grids(base, cm_fixed, &gr);
    rows.push_back(eval("P3 24-TPC grid sizing", grid, nullptr,
                        std::to_string(gr.widened) + " widened (" + std::to_string(gr.widened_redundant_reduce) +
                            " redundant-reduce)"));
    fusion::BarrierReport bar{};
    auto barp = fusion::prune_barriers(fusion::size_tpc_grids(fus_all.trace, cm_fixed), &bar);
    rows.push_back(eval("P4 barrier pruning (on P1b+P3)", barp, nullptr,
                        std::to_string(bar.downgraded) + " barriers -> local fence"));
    fusion::DequantReport dr{};
    auto deq = fusion::eliminate_dequant(base, &dr);
    rows.push_back(eval("P5 dequant elimination (FP8 MME)", deq, nullptr, std::to_string(dr.removed) + " TPC dequants removed"));

    // MoE engine options (first-class batch item). op9 per-op fixed cost carries the per-layer model.
    auto moe_eval = [&](const std::string& name, double fix_per_op_us, double rate, double tpc_cap,
                        bool switch_engine, const std::string& note) {
        CostModel sf = cm_fixed, sp = cm_perop;
        cm_fixed.op9_fix_us = cm_perop.op9_fix_us = fix_per_op_us;
        cm_fixed.op9_gbps = cm_perop.op9_gbps = rate;
        cm_fixed.tpc_weight_gbps_24 = cm_perop.tpc_weight_gbps_24 = tpc_cap;
        ModelTrace t = switch_engine ? fusion::select_moe_engine(base, cm_fixed, nullptr, rate) : base;
        rows.push_back(eval(name, t, nullptr, note));
        cm_fixed = sf; cm_perop = sp;
    };
    const double fix_a = (mb.op9_fixed_layer_fix_us + 2.0 * mo.unique_experts * mb.op9_slot_us) / 2.0;
    const double fix_b = (mb.padded_layer_fix_us + 2.0 * mo.unique_experts * mb.padded_expert_us) / 2.0;
    const double fix_t = (mb.op9_layer_fix_us + 2.0 * mo.routes * mb.op9_slot_us) / 2.0;
    moe_eval("P6 MoE on op9 today (fitted)", fix_t, mb.op9_gbps, cm_fixed.tpc_weight_gbps_24, true, "309 us/layer drains + slots");
    moe_eval("P6a MoE on op9, slots+drains fixed", fix_a, mb.op9_gbps, cm_fixed.tpc_weight_gbps_24, true, "(a)");
    moe_eval("P6b MoE padded prebuilt descriptors", fix_b, mb.grouped_gbps, cm_fixed.tpc_weight_gbps_24, true, "(b) grouped-MME rate");
    moe_eval("P6c MoE stays TPC, long-burst repack", fix_b, mb.grouped_gbps, mb.tpc_repack_gbps, false, "(c2) 1,600 GB/s band");

    hbmsched::PrefetchConfig pc = prefetch_cfg(c, false);
    ModelTrace pf_trace;
    auto plan = hbmsched::plan_prefetch(base, cm_fixed, pc, pf_trace);
    const std::string verr = hbmsched::verify_prefetch_plan(plan, pf_trace);
    rows.push_back(eval("P7 HBM-never-idle prefetch", pf_trace, &plan,
                        std::to_string(plan.items.size()) + " ops, " + std::to_string(plan.prefetched_bytes / 1000000u) +
                            " MB, ring " + std::to_string(plan.ring_bytes / 1000000u) + " MB" +
                            (verr.empty() ? "" : (" VERIFY FAIL: " + verr))));
    if (rn == "glm53") {
        rows.push_back(eval("P8 in-chain AR (Lane B, kSob)", fusion::inchain_allreduce(base, 11.0), nullptr,
                            "11 us per AR (R4-03 8 KiB)"));
    }

    // Cumulative stack: engine choice first, then MME and TPC fusion, then the per-op rules.
    auto build_stack = [&](bool moe_switch, double moe_rate) {
        ModelTrace s = moe_switch ? fusion::select_moe_engine(base, cm_fixed, nullptr, moe_rate) : base;
        s = fusion::fuse_horizontal_mme(s);
        s = fusion::apply_fusions(s, rn, fusion::kAllowAll).trace;
        s = fusion::place_fp8_epilogues(s);
        s = fusion::size_tpc_grids(s, cm_fixed);
        s = fusion::prune_barriers(s);
        s = fusion::eliminate_dequant(s);
        if (rn == "glm53") s = fusion::inchain_allreduce(s, 11.0);
        return s;
    };
    const bool batch = c.batch > 1u;
    {
        CostModel sf = cm_fixed, sp = cm_perop;
        if (batch) {
            cm_fixed.op9_fix_us = cm_perop.op9_fix_us = fix_b;
            cm_fixed.op9_gbps = cm_perop.op9_gbps = mb.grouped_gbps;
        }
        ModelTrace s = build_stack(batch, mb.grouped_gbps);
        rows.push_back(eval("All passes except prefetch", s, nullptr, batch ? "MoE via (b)" : "MoE stays TPC (B=1)"));
        ModelTrace s_pf;
        auto plan_all = hbmsched::plan_prefetch(s, cm_fixed, prefetch_cfg(c, true), s_pf);
        const std::string verr2 = hbmsched::verify_prefetch_plan(plan_all, s_pf);
        rows.push_back(eval("All passes + prefetch", s_pf, &plan_all,
                            std::to_string(plan_all.items.size()) + " prefetched ops" + (verr2.empty() ? "" : " VERIFY FAIL")));
        // Same, with the compound monitor (EDMA wait merged into the existing MME wait).
        cm_fixed.edma_wait_barrier_us = cm_perop.edma_wait_barrier_us = 0.0;
        ModelTrace s_pf2;
        auto plan2 = hbmsched::plan_prefetch(s, cm_fixed, prefetch_cfg(c, true), s_pf2);
        rows.push_back(eval("All passes + prefetch, compound monitor", s_pf2, &plan2,
                            std::to_string(plan2.items.size()) + " prefetched ops, EDMA wait 0 us"));
        // Requirement probes (hypothetical engine changes, NOT planner passes): what the remaining
        // per-op cost would have to become for the stack to approach 80%.
        auto scale_overhead = [](CostModel& m, double f) {
            m.tpc_dispatch_us *= f; m.barrier_us *= f; m.local_fence_us *= f; m.handoff_us *= f;
            m.mme_fix_hbm_us *= f; m.mme_fix_sram_us *= f; m.op9_fix_us *= f; m.edma_issue_us *= f;
        };
        scale_overhead(cm_fixed, 0.25); scale_overhead(cm_perop, 0.25);
        ModelTrace s_pf3;
        auto plan3 = hbmsched::plan_prefetch(s, cm_fixed, prefetch_cfg(c, true), s_pf3);
        rows.push_back(eval("Probe: + per-op overhead 4x cheaper", s_pf3, &plan3, "hypothetical engine change"));
        cm_fixed.residual_us = 0.0; cm_perop.residual_us = 0.0;
        cm_fixed.tpc_compute_batch_scale *= 0.5; cm_perop.tpc_compute_batch_scale *= 0.5;
        ModelTrace s_pf4;
        auto plan4 = hbmsched::plan_prefetch(s, cm_fixed, prefetch_cfg(c, true), s_pf4);
        rows.push_back(eval("Probe: + no residual + TPC compute /2", s_pf4, &plan4, "hypothetical"));
        cm_fixed = sf; cm_perop = sp;
    }

    std::printf("| Pass | Ops | Step ms (residual fixed) | Read %% | Step ms (residual per op) | Read %% | Note |\n");
    std::printf("|---|--:|--:|--:|--:|--:|---|\n");
    for (const auto& r : rows) {
        std::printf("| %s | %u | %.2f | %.1f | %.2f | %.1f | %s |\n", r.name.c_str(), r.ops, r.step_fixed,
                    r.pct_fixed, r.step_perop, r.pct_perop, r.note.c_str());
    }
    const double ideal = ideal_four_ops_ms(base, cm_fixed, b0.active_bytes);
    std::printf("\nIdeal 4 ops/layer bound (all bytes at %.0f GB/s, 4 ops/layer overhead, no residual): %.2f ms = %.1f%% E2E.\n",
                cm_fixed.mme_hbm_gbps, ideal, 100.0 * b0.active_bytes / (ideal * 1e3 * cm_fixed.hbm_peak_gbps * 1e3));
    std::printf("Prefetch plan (on today's chain): candidates %u, accepted %zu, rejected: net-negative %u, no window %u, ring %u; "
                "prefetchable static MME bytes %.2f GB; predicted saving %.3f ms.\n",
                plan.candidate_ops, plan.items.size(), plan.rejected_net_negative, plan.rejected_no_window,
                plan.rejected_ring_full, double(plan.prefetchable_bytes) / 1e9, plan.predicted_saving_us / 1e3);

    // Prefetch sensitivity on today's chain.
    std::printf("\nPrefetch sensitivity (today's chain, residual fixed):\n\n| MME from HBM GB/s | MME fixed HBM/SRAM us | EDMA wait barrier us | Saving ms |\n|--:|--:|--:|--:|\n");
    const double hbm_rates[] = {2273.0, 1800.0, 1329.0};
    const double waits[] = {1.08, 0.0};
    const double fixes[][2] = {{2.6, 1.4}, {4.0, 1.0}};
    for (double hr : hbm_rates) for (double w : waits) for (const auto& fx : fixes) {
        CostModel cm = base_cost(c);
        cm.mme_hbm_gbps = hr; cm.edma_wait_barrier_us = w; cm.mme_fix_hbm_us = fx[0]; cm.mme_fix_sram_us = fx[1];
        hbmsched::calibrate_residual(base, cm, c.measured_ms * 1e3, 0.0);
        ModelTrace o;
        auto pl = hbmsched::plan_prefetch(base, cm, prefetch_cfg(c, false), o);
        std::printf("| %.0f | %.1f / %.1f | %.2f | %.3f |\n", hr, fx[0], fx[1], w, pl.predicted_saving_us / 1e3);
    }
}

void run_fusion(const Config& c) {
    ModelTrace base = build(c);
    CostModel cm = base_cost(c);
    hbmsched::calibrate_residual(base, cm, c.measured_ms * 1e3, 0.0);
    std::printf("\n### Fusion ranking: %s, %u user(s)\n\n| Rule | Kernel | Status | Matches/step | Ops removed | ms saved (alone) |\n|---|---|---|--:|--:|--:|\n",
                c.name.c_str(), c.batch);
    for (const auto& a : fusion::rank_fusions(base, c.runner, cm)) {
        std::printf("| %s | %s | %s | %u | %u | %.3f |\n", a.rule_id.c_str(), a.kernel.c_str(),
                    fusion::status_name(a.status), a.matches, a.ops_removed, a.saved_us / 1e3);
    }
    auto fused = fusion::apply_fusions(base, c.runner, fusion::kAllowAll);
    auto missing = fusion::find_missing_pairs(fused.trace, cm);
    std::printf("\nRemaining adjacent TPC->TPC pairs with a barrier after all fusions (new-kernel candidates):\n\n| Role pair | Count/step | Est. ms saved if fused |\n|---|--:|--:|\n");
    for (size_t i = 0; i < missing.size() && i < 8; ++i) {
        std::printf("| %s | %u | %.3f |\n", missing[i].pair.c_str(), missing[i].count, missing[i].est_saved_us / 1e3);
    }
    fusion::EpilogueReport er{};
    (void)fusion::place_fp8_epilogues(base, &er);
    std::map<std::string, int> into;
    for (const auto& s : er.folded_into) into[s]++;
    std::printf("\nFP8 epilogue placement: %u folded, %u kept (MME producer), %u kept (no producer).", er.folded,
                er.kept_mme_producer, er.kept_no_producer);
    for (const auto& kv : into) std::printf(" %s x%d;", kv.first.c_str(), kv.second);
    std::printf("\n");
    fusion::GridReport gr{};
    (void)fusion::size_tpc_grids(base, cm, &gr);
    std::printf("24-TPC grid sizing: %u ops widened (%u by redundant reduction), %u kept, est %.3f ms busy saved.\n",
                gr.widened, gr.widened_redundant_reduce, gr.kept_sequential, gr.est_saved_us / 1e3);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--hbm-window") == 0) {
        std::ifstream input(argv[2]);
        hbm::Window w;
        if (!hbm::load_window(input,w)) {
            std::fprintf(stderr,"Invalid or incomplete HBM window. Check ranks, units, resets and interval.\n");
            return 2;
        }
        for (size_t i=0; i<w.ranks.size(); ++i) {
            const auto& r=w.ranks[i];
            std::printf("rank=%zu read_bytes=%.0f write_bytes=%.0f useful_bytes=%.0f read_pct=%.4f "
                        "finish_ms=%.6f over_read90_budget_bytes=%.0f "
                        "over_useful70_budget_bytes=%.0f over_useful90_budget_bytes=%.0f\n",
                i,r.reads,r.writes,r.useful,100*r.reads/(w.wall_ms*1e6*hbm::peak_gbs),r.elapsed_ms,
                std::ceil(w.excess_bytes(r)), std::ceil(w.useful_excess_bytes(r,0.70)),
                std::ceil(w.useful_excess_bytes(r,0.90)));
        }
        std::printf("input counters ranks=%zu wall_ms=%.6f slowest_ms=%.6f read_pct=%.4f bus_pct=%.4f R/U=%.5f\n",
            w.ranks.size(),w.wall_ms,w.slowest_ms,w.read_pct(),w.bus_pct(),w.reads/w.useful);
        std::printf("fixed traffic useful_pct=%.4f read90_budget_ms=%.6f busiest_rank_floor_ms=%.6f "
                    "read90_excluded_by_traffic=%s\n", w.useful_pct(), w.read_target_ms(),
                    w.traffic_floor_ms(), w.reads == 0 || w.traffic_floor_ms()>w.read_target_ms() ? "yes" : "no");
        std::printf("read_ceiling_pct=%.4f rank_budget_bytes=%.0f wall_reduction_ms=%.6f\n",
            w.read_ceiling_pct(), std::floor(w.rank_budget_bytes()), std::max(0.0,w.wall_ms-w.read_target_ms()));
        for (double fraction : {0.70, 0.90}) {
            const double budget = w.useful_target_ms(fraction);
            std::printf("useful%.0f_budget_ms=%.6f wall_reduction_ms=%.6f excluded_by_fixed_traffic=%s\n",
                100*fraction, budget, std::max(0.0,w.wall_ms-budget),
                w.traffic_floor_ms()>budget ? "yes" : "no");
        }
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--trace") == 0) {
        ModelTrace trace{};
        uint32_t skipped = 0;
        if (argc != 3 || !chaintrace::load_chain_csv_file(argv[2], trace, &skipped) || skipped) {
            std::fprintf(stderr, "Expected --trace FILE with valid prepared operations (bad rows %u)\n", skipped);
            return 2;
        }
        const auto c = hbmsched::analyze_chain(trace);
        std::printf("Prepared operations across all captured segments: %zu rows, %u TPC, "
                    "%u MME/op9, %u barriers, %u distinct TPC kernels.\n"
                    "Compile-time counts only. No measured traffic or timing.\n",
                    trace.ops.size(), c.total.tpc_ops, c.total.mme_ops, c.total.barriers, c.distinct_kernels);
        return 0;
    }
    std::string section = "all";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--section") == 0 && i + 1 < argc) section = argv[++i];
        else return 2;
    }
    const std::vector<Config> cfgs = {
        {"Qwen4-35B-A3B TP1", "qwen4", 1u, 8.03, "internal forensic waterfall / parent 8.0 ms"},
        {"Qwen4-35B-A3B TP1", "qwen4", 16u, 22.767, "R2 receipt (internal audit S1/F2)"},
        {"Qwen4-35B-A3B TP1", "qwen4", 32u, 38.659, "R2 receipt (internal audit S1/F2)"},
        {"GLM-5.3-Flash TP4", "glm53", 1u, 15.658, "O2 receipt (internal audit)"},
        {"GLM-5.3-Flash TP4", "glm53", 16u, 44.441, "O3 receipt (internal audit)"},
    };
    if (section == "census" || section == "all") {
        std::printf("## Chain census (CPU reconstruction of production-default decode chains)\n");
        for (const auto& c : cfgs) {
            if (c.batch != 1u) continue;
            print_census(hbmsched::analyze_chain(build(c)));
        }
    }
    if (section == "fusion" || section == "all") {
        std::printf("\n## Fusion planner\n");
        run_fusion(cfgs[0]);
        run_fusion(cfgs[3]);
    }
    if (section == "sim" || section == "all") {
        std::printf("\n## Simulator predictions\n");
        for (const auto& c : cfgs) run_sim(c);
    }
    if (section == "moe" || section == "all") {
        std::printf("\n## Batch MoE on the matrix units inside one chain\n\n");
        std::printf("| Model | Users | Unique experts/layer | P(overflow cap 8) | MoE ms today (TPC) | (a) op9 fixed | (b) padded prebuilt descriptors | (c) TPC widened | (c2) TPC widened + long-burst repack | op9 today (check) | Step ms today | Step (a) | Step (b) | Step (c2) |\n");
        std::printf("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n");
        struct M { const char* name; uint32_t B; double step; fusion::MoeBatchModel m; };
        fusion::MoeBatchModel q{};
        fusion::MoeBatchModel g{};
        g.experts = 288.0; g.expert_bytes = 6.0 * 1048576.0; g.layers = 42.0;
        const M ms[] = {{"Qwen4 TP1", 8u, 15.5, q}, {"Qwen4 TP1", 16u, 22.8, q}, {"Qwen4 TP1", 32u, 38.7, q},
                        {"GLM TP4 (per rank)", 16u, 44.441, g}};
        for (const auto& x : ms) {
            const auto o = fusion::moe_batch_options(x.B, x.m);
            std::printf("| %s | %u | %.0f | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
                        x.name, x.B, o.unique_experts, o.p_overflow, o.tpc_ms, o.op9_fixed_ms, o.padded_ms,
                        o.tpc_wide_ms, o.tpc_repack_ms, o.op9_today_ms, x.step, x.step - (o.tpc_ms - o.op9_fixed_ms),
                        x.step - (o.tpc_ms - o.padded_ms), x.step - (o.tpc_ms - o.tpc_repack_ms));
        }
    }
    return 0;
}
