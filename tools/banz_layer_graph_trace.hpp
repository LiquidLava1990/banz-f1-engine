// SPDX-License-Identifier: Apache-2.0
// Banz F1: typed layer graph (ge::LayerPlan) -> hbmsched::ModelTrace bridge
// (`tools/banz_layer_graph_trace.hpp`).
//
// internal F2 asks for ONE authoritative graph with the analyzer as a view of it. This header makes
// the compiler passes consume the schema-driven `ge::LayerGraph` plan directly (spec-only path,
// no runner, no hand template): every LayerOpNode expands into the chain ops its payload names,
// with weight IDs, stable value IDs and roles taken from the payload kind (not from code names).
// Limits (honest): LayerOpNode carries no tensor-level use/def lists yet, so value edges are the
// node order inside a layer (marked `heuristic_edges`), and op9/TPC MoE bytes use the payload's
// shapes with a caller-supplied unique-expert count.
#pragma once

#include "banz/hbm_stream_scheduler.hpp"
#include "banz/layer_graph.hpp"
#include "banz_chain_trace_export.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::graphtrace {

using hbmsched::Engine;
using hbmsched::ModelTrace;
using hbmsched::OpRecord;
using hbmsched::OpRole;

inline double mme_elem_bytes(ge::MmeDType d) {
    switch (d) {
        case ge::MmeDType::FP8_143:
        case ge::MmeDType::FP8_152: return 1.0;
        case ge::MmeDType::FP32:    return 4.0;
        default:                    return 2.0;
    }
}

struct BridgeOptions {
    uint32_t batch = 1u;               // live rows (one token each)
    double   unique_experts = 0.0;     // rank-local observed count; 0 = uniform global routing
    bool     tp_rank_local = true;     // payload shapes are already rank-local
};

struct BridgeReport {
    uint32_t nodes = 0u;
    uint32_t ops = 0u;
    uint32_t skipped_nodes = 0u;       // OpEdmaPrefetch (owned by the planner) and unknown kinds
    bool     heuristic_edges = true;   // value edges follow node order (no use/def lists yet)
};

namespace detail {

inline uint64_t vid(uint32_t node, uint32_t sub) {
    return (uint64_t(node + 1u) << 8) | uint64_t(sub + 1u);
}

class Emitter {
public:
    Emitter(ModelTrace& t, uint32_t layer, uint64_t& last_out) : t_(t), layer_(layer), last_out_(last_out) {}
    OpRecord& push(OpRecord op, uint32_t node, uint32_t sub) {
        op.layer = layer_;
        op.in_value = last_out_;   // heuristic edge: node order inside the layer
        op.out_value = vid(node, sub);
        op.sibling_of_prev = false;
        op.barrier_before = true;  // conservative: every op orders after its predecessor
        last_out_ = op.out_value;
        t_.ops.push_back(op);
        return t_.ops.back();
    }
private:
    ModelTrace& t_;
    uint32_t layer_;
    uint64_t& last_out_;
};

inline OpRecord tpc(const std::string& name, OpRole role, uint32_t boxes, uint32_t units) {
    OpRecord o{};
    o.name = name;
    o.engine = Engine::kTpc;
    o.role = role;
    o.tpc_boxes = boxes;
    o.parallel_units = units;
    return o;
}

inline OpRecord mme(const std::string& name, const ge::MmeShapeKey& s, uint32_t rows) {
    OpRecord o{};
    o.name = name;
    o.engine = Engine::kMme;
    o.role = OpRole::kGemm;
    o.weight_bytes = uint64_t(double(s.k) * double(s.n) * double(s.batch ? s.batch : 1u) * mme_elem_bytes(s.dtype));
    o.act_bytes = uint64_t(double(rows) * (double(s.k) + double(s.n)) * 2.0);
    o.write_bytes = uint64_t(double(rows) * double(s.n) * 2.0);
    o.weight_static = true;
    return o;
}

// The role of one attention-side TPC kernel: what the chain trace infers from its name, else kAttention.
inline OpRole attention_tpc_role(const std::string& kernel) {
    const OpRole role = chaintrace::infer_role(kernel, Engine::kTpc);
    return role == OpRole::kOther ? OpRole::kAttention : role;
}

inline uint64_t name_id(const std::string& n, uint32_t layer) {
    uint64_t h = 1469598103934665603ULL;
    for (char c : n) { h ^= uint64_t(uint8_t(c)); h *= 1099511628211ULL; }
    h ^= uint64_t(layer) * 0x9E3779B97F4A7C15ULL;
    return h ? h : 1u;
}

} // namespace detail

inline ModelTrace trace_from_layer_plans(const std::vector<ge::LayerPlan>& plans, const BridgeOptions& opt,
                                         const std::string& model, BridgeReport* rep = nullptr) {
    ModelTrace t{};
    t.model = model;
    t.config = "layer_graph b" + std::to_string(opt.batch);
    t.batch = opt.batch;
    BridgeReport r{};
    uint32_t max_layer = 0u;
    bool any_layer = false;
    const uint32_t rows = opt.batch;
    uint64_t last_out = 0u;
    uint32_t last_layer = hbmsched::kNoLayer - 1u;
    for (const auto& lp : plans) {
        for (const auto& node : lp.ops) {
            ++r.nodes;
            const uint32_t layer = (node.layer_id < 0) ? hbmsched::kNoLayer : uint32_t(node.layer_id);
            if (node.layer_id >= 0) { any_layer = true; max_layer = std::max(max_layer, uint32_t(node.layer_id)); }
            if (layer != last_layer) { last_out = 0u; last_layer = layer; }
            detail::Emitter em(t, layer, last_out);
            const size_t before = t.ops.size();
            switch (node.kind) {
                case ge::LayerOpKind::OpEmbed: {
                    const auto& p = std::get<ge::OpEmbedPayload>(node.payload);
                    auto o = detail::tpc(p.kernel_name, OpRole::kEmbed, 24, 24);
                    o.act_bytes = uint64_t(p.hidden_size) * 2u * rows;
                    em.push(o, node.node_id, 0);
                    break;
                }
                case ge::LayerOpKind::OpNorm: {
                    const auto& p = std::get<ge::OpNormPayload>(node.payload);
                    em.push(detail::tpc(p.kernel_name, p.fused_residual_add ? OpRole::kResidual : OpRole::kNorm,
                                        1, std::max<uint32_t>(1u, p.rows)), node.node_id, 0);
                    break;
                }
                case ge::LayerOpKind::OpMmeGemm: {
                    const auto& p = std::get<ge::OpMmeGemmPayload>(node.payload);
                    const std::string wname = p.role.empty() ? node.name : p.role;
                    const uint64_t wid = detail::name_id(wname, layer);
                    if (!p.aux_dequant_kernel.empty()) {
                        auto d = detail::tpc(p.aux_dequant_kernel, OpRole::kDequant, 24, 24);
                        d.weight_bytes = uint64_t(double(p.shape.k) * double(p.shape.n)); // FP8/INT4 source, upper bound
                        d.weight_id = wid;
                        em.push(d, node.node_id, 0);
                    }
                    auto m = detail::mme(wname, p.shape, rows);
                    m.weight_id = wid;
                    m.sram_native = !p.aux_dequant_kernel.empty();
                    em.push(m, node.node_id, 1);
                    if (!p.post_act_kernel.empty()) {
                        em.push(detail::tpc(p.post_act_kernel, OpRole::kActivation, 24, 24), node.node_id, 2);
                    }
                    break;
                }
                case ge::LayerOpKind::OpRecurrent: {
                    const auto& p = std::get<ge::OpRecurrentPayload>(node.payload);
                    const uint32_t vhd = p.value_head_dim ? p.value_head_dim : p.head_dim;
                    const uint64_t state = uint64_t(p.num_heads_local) * p.head_dim * vhd * 4u * rows;
                    em.push(detail::tpc(p.conv_kernel, OpRole::kRecurrent, 16, 24), node.node_id, 0);
                    auto rec = detail::tpc(p.recur_kernel, OpRole::kRecurrent,
                                           std::min<uint32_t>(24u, std::max<uint32_t>(1u, p.num_heads_local)),
                                           std::max<uint32_t>(1u, p.num_heads_local));
                    rec.act_bytes = 2u * state;   // read + rewrite
                    rec.write_bytes = state;
                    em.push(rec, node.node_id, 1);
                    break;
                }
                case ge::LayerOpKind::OpAttention: {
                    const auto& p = std::get<ge::OpAttentionPayload>(node.payload);
                    uint32_t sub = 0;
                    for (const auto& k : p.kernels) {
                        em.push(detail::tpc(k, detail::attention_tpc_role(k), 16,
                                            std::max<uint32_t>(1u, p.num_q_heads_local)), node.node_id, sub++);
                    }
                    if (p.kernels.empty()) em.push(detail::tpc(node.name, OpRole::kAttention, 16, 16), node.node_id, 0);
                    break;
                }
                case ge::LayerOpKind::OpRope:
                case ge::LayerOpKind::OpActQuant:
                case ge::LayerOpKind::OpCompressor:
                case ge::LayerOpKind::OpKvWrite:
                case ge::LayerOpKind::OpIndexer:
                    for (const auto& k : node.referenced_kernels()) {
                        em.push(detail::tpc(k, detail::attention_tpc_role(k), 16, 16), node.node_id, 0);
                    }
                    break;
                case ge::LayerOpKind::OpMoeDispatch: {
                    const auto& p = std::get<ge::OpMoeDispatchPayload>(node.payload);
                    // Routing samples the global population. Only locally owned
                    // experts contribute to this rank's weight traffic.
                    const double global = p.n_routed_experts ? p.n_routed_experts : p.n_local_experts;
                    const double local = p.n_local_experts ? std::min<double>(global, p.n_local_experts) : global;
                    const double k = std::min<double>(global, p.top_k);
                    const double u = (opt.unique_experts > 0.0)
                                         ? std::min(opt.unique_experts, local)
                                         : (global > 0.0 ? local * (1.0 - std::pow(1.0 - k / global, double(rows))) : 0.0);
                    const double gu = double(p.gate_up_shape.k) * double(p.gate_up_shape.n) * mme_elem_bytes(p.gate_up_shape.dtype);
                    const double dn = double(p.down_shape.k) * double(p.down_shape.n) * mme_elem_bytes(p.down_shape.dtype);
                    em.push(detail::tpc(p.router_kernel, OpRole::kRouter, 1, 1), node.node_id, 0);
                    const bool tpc_path = p.exec_path == ge::MoeExecutionPath::TpcStreamingGemv;
                    OpRecord g{};
                    g.name = tpc_path ? "moe_gate_up_gemv" : "op9.gate_up";
                    g.engine = tpc_path ? Engine::kTpc : Engine::kOp9;
                    g.role = OpRole::kMoeGemm;
                    g.tpc_boxes = 24; g.parallel_units = 24;
                    g.weight_bytes = uint64_t(u * gu);
                    g.weight_static = false;
                    em.push(g, node.node_id, 1);
                    em.push(detail::tpc(p.act_kernel, OpRole::kActivation, 24, 24), node.node_id, 2);
                    OpRecord d = g;
                    d.name = tpc_path ? "moe_down_gemv" : "op9.down";
                    d.weight_bytes = uint64_t(u * dn);
                    em.push(d, node.node_id, 3);
                    break;
                }
                case ge::LayerOpKind::OpMhcResidual: {
                    const auto& p = std::get<ge::OpMhcResidualPayload>(node.payload);
                    uint32_t sub = 0;
                    for (const auto& k : p.kernels) {
                        OpRole role = chaintrace::infer_role(k, Engine::kTpc);
                        if (role == OpRole::kOther) role = OpRole::kHyperConn;
                        em.push(detail::tpc(k, role, 1, 4), node.node_id, sub++);
                    }
                    break;
                }
                case ge::LayerOpKind::OpCollective: {
                    const auto& p = std::get<ge::OpCollectivePayload>(node.payload);
                    OpRecord a{};
                    a.name = "all_reduce";
                    a.engine = Engine::kAllReduce;
                    a.role = OpRole::kCollective;
                    a.compute_us = p.estimated_ar_us > 0.0 ? p.estimated_ar_us : 37.75;
                    a.tpc_boxes = 0;
                    em.push(a, node.node_id, 0);
                    break;
                }
                case ge::LayerOpKind::OpSampleOrUnmask: {
                    const auto& p = std::get<ge::OpSampleOrUnmaskPayload>(node.payload);
                    uint32_t sub = 0;
                    for (const auto& k : p.kernels) em.push(detail::tpc(k, OpRole::kSampler, 1, 24), node.node_id, sub++);
                    break;
                }
                case ge::LayerOpKind::OpEngramPrefetchAndFuse: {
                    const auto& p = std::get<ge::OpEngramPayload>(node.payload);
                    em.push(detail::tpc(p.fuse_kernel, OpRole::kResidual, 1, 24), node.node_id, 0);
                    break;
                }
                case ge::LayerOpKind::OpEdmaPrefetch:
                default:
                    ++r.skipped_nodes;
                    break;
            }
            r.ops += uint32_t(t.ops.size() - before);
        }
    }
    if (any_layer) t.num_layers = max_layer + 1u;
    if (rep) *rep = r;
    return t;
}

} // namespace banz::graphtrace
