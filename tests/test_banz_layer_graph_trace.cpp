// SPDX-License-Identifier: Apache-2.0
// CPU test: typed layer graph (ge::LayerPlan) drives the census, planner and prefetch pass with no
// runner and no hand template (internal F2 "one authoritative graph"; F4 gate 1 direction).
#include "banz/hbm_stream_scheduler.hpp"
#include "banz_layer_fusion_planner.hpp"
#include "banz_layer_graph_trace.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace banz;
using hbmsched::Engine;
using hbmsched::OpRole;

static int g_fail = 0;
static int g_pass = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (cond) { ++g_pass; }                                                       \
        else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static ge::LayerOpNode node(uint32_t id, int32_t layer, ge::LayerOpKind kind, ge::LayerOpPayload p,
                            const char* name) {
    ge::LayerOpNode n{};
    n.node_id = id;
    n.layer_id = layer;
    n.kind = kind;
    n.name = name;
    n.payload = std::move(p);
    return n;
}

static ge::MmeShapeKey shape(uint32_t k, uint32_t n, ge::MmeDType d) {
    ge::MmeShapeKey s{};
    s.m = 1; s.k = k; s.n = n; s.dtype = d;
    return s;
}

static std::vector<ge::LayerPlan> synthetic_new_model(uint32_t layers) {
    // A model no runner knows: dense attention with FP8 projections + TPC-path MoE, 128 experts top-4.
    std::vector<ge::LayerPlan> plans;
    uint32_t id = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        ge::LayerPlan lp{};
        lp.logical_layer_id = l;
        ge::OpNormPayload norm{};
        norm.rows = 1; norm.hidden_size = 4096;
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpNorm, norm, "input_norm"));
        ge::OpMmeGemmPayload qkv{};
        qkv.role = "attn.qkv";
        qkv.shape = shape(4096, 6144, ge::MmeDType::BF16);
        qkv.aux_dequant_kernel = "fp8_dequant_bf16";
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpMmeGemm, qkv, "qkv"));
        ge::OpAttentionPayload at{};
        at.num_q_heads_local = 32;
        at.kernels = {"rope_neox_head_bf16", "banz_int4_kv_quant_bf16", "mla_dsa_attn_decode_bf16"};
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpAttention, at, "attn"));
        ge::OpMmeGemmPayload o{};
        o.role = "attn.o";
        o.shape = shape(4096, 4096, ge::MmeDType::FP8_143);
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpMmeGemm, o, "o_proj"));
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpNorm, norm, "post_norm"));
        ge::OpMoeDispatchPayload moe{};
        moe.exec_path = ge::MoeExecutionPath::TpcStreamingGemv;
        moe.n_routed_experts = 128; moe.top_k = 4;
        moe.gate_up_shape = shape(4096, 2048, ge::MmeDType::FP8_143);
        moe.down_shape = shape(1024, 4096, ge::MmeDType::FP8_143);
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpMoeDispatch, moe, "moe"));
        ge::OpEdmaPrefetchPayload ed{};
        lp.ops.push_back(node(id++, int32_t(l), ge::LayerOpKind::OpEdmaPrefetch, ed, "legacy_edma"));
        plans.push_back(lp);
    }
    return plans;
}

int main() {
    const auto plans = synthetic_new_model(8);
    graphtrace::BridgeOptions opt{};
    graphtrace::BridgeReport rep{};
    const auto t = graphtrace::trace_from_layer_plans(plans, opt, "synthetic-moe", &rep);
    CHECK(rep.nodes == 8u * 7u);
    CHECK(rep.skipped_nodes == 8u);           // legacy EDMA nodes are the planner's job
    CHECK(t.num_layers == 8u);
    // Per layer: norm, deq, qkv, rope, kvq, attn, o, norm, router, gu, act, dn = 12 ops.
    CHECK(t.ops.size() == 8u * 12u);
    const auto cc = hbmsched::analyze_chain(t);
    CHECK(cc.total.mme_ops == 16u);
    CHECK(cc.layers[0].ops == 12u);
    // Value edges exist for every op (heuristic order edges, flagged in the report).
    bool ids = true;
    for (const auto& op : t.ops) ids = ids && op.out_value != 0u;
    CHECK(ids && rep.heuristic_edges);
    // Planner passes apply by role with no model-specific code.
    const auto fz = fusion::apply_fusions(t, "", fusion::kAllowExisting);
    bool nrk = false;
    for (const auto& a : fz.applied) nrk = nrk || (a.rule_id == "F-NRK" && a.matches == 8u);
    CHECK(nrk);
    fusion::DequantReport dr{};
    const auto dq = fusion::eliminate_dequant(t, &dr);
    CHECK(dr.removed == 8u && dr.unmatched == 0u);   // matched by weight_id, never by position
    hbmsched::CostModel cm{};
    CHECK(hbmsched::simulate(dq, cm).step_us < hbmsched::simulate(t, cm).step_us);
    hbmsched::ModelTrace out;
    const auto plan = hbmsched::plan_prefetch(t, cm, hbmsched::PrefetchConfig{}, out);
    CHECK(hbmsched::verify_prefetch_plan(plan, out).empty());
    CHECK(plan.predicted_saving_us >= -1e-6);
    // Reads and writes are separate: the read % never includes writes.
    const auto s = hbmsched::simulate(t, cm);
    CHECK(s.write_bytes > 0.0 && s.bus_pct > s.e2e_pct);
    // Uniform global top-4 across four expert shards touches one expert
    // per rank on average, not four. Cover shards smaller than top-k too.
    auto shard = synthetic_new_model(1);
    auto& moe = std::get<ge::OpMoeDispatchPayload>(shard[0].ops[5].payload);
    moe.n_local_experts = 32;
    auto local_bytes = [&]() {
        uint64_t sum = 0;
        for (const auto& op : graphtrace::trace_from_layer_plans(shard, opt, "shard").ops)
            if (op.role == OpRole::kMoeGemm) sum += op.weight_bytes;
        return sum;
    };
    const uint64_t expert = 4096ULL * 2048 + 1024ULL * 4096;
    CHECK(local_bytes() == expert);
    moe.n_local_experts = 2;
    CHECK(local_bytes() == expert / 16);
    opt.batch = 2;
    CHECK(local_bytes() == expert * 2 * 63 / 1024);
    opt.unique_experts = 2;
    CHECK(local_bytes() == 2 * expert);
    std::printf("test_banz_layer_graph_trace: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
