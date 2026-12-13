// SPDX-License-Identifier: Apache-2.0
// Banz F1: PreparedChain trace export / import for the model-agnostic compiler passes
// (`tools/banz_chain_trace_export.hpp`).
//
// Part 1 (always compiled, pure CPU): CSV <-> `hbmsched::ModelTrace` and name -> role inference,
// so a real chain dump from any runner feeds the census, simulator and planner directly.
// Part 2 (banz_prepared_trace.hpp) provides append_chain_csv to convert the exact
// `ge::ChainOpSpec` list the runner hands to `prepare_chain`. Hook H1 calls it from
// `tools/banz_pchain_adapter.hpp` when BANZ_CHAIN_TRACE=<path> is set (see the design doc).
//
// CSV columns: segment,index,engine,name,layer,boxes,weight_bytes,act_bytes,static,barrier,sibling[,write_bytes]
// Boxes are written uncapped (the simulator clamps to 24); op9 rows carry weight_bytes = 0 because the
// executed expert set is only known on device: fill it from measured route histograms before use.
#pragma once

#include "banz/hbm_stream_scheduler.hpp"

#include <cstdint>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace banz::chaintrace {

using hbmsched::Engine;
using hbmsched::ModelTrace;
using hbmsched::OpRecord;
using hbmsched::OpRole;

// Model-agnostic role inference from kernel / GEMM names (lowercase substring rules, first hit).
inline OpRole infer_role(const std::string& raw, Engine e) {
    std::string n;
    n.reserve(raw.size());
    for (char c : raw) n.push_back(char((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c));
    auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    if (e == Engine::kAllReduce) return OpRole::kCollective;
    if (e == Engine::kMme || e == Engine::kOp9) {
        if (has("expert") || has("op9") || has("moe.gu") || has("moe.dn")) return OpRole::kMoeGemm;
        if (has("hc_") || has("hc.")) return OpRole::kHyperConn;
        return OpRole::kGemm;
    }
    if (has("sampler") || has("topk64") || has("argmax") || has("penalt")) return OpRole::kSampler;
    if (has("router") || has("topk")) return OpRole::kRouter;
    if (has("prmoe") || has("f8mac") || has("per_route_moe")) return OpRole::kMoeGemm;
    if (has("scatter") && has("moe")) return OpRole::kMoeScatter;
    if (has("epilogue")) return OpRole::kMoeScatter;
    if (has("dedup_pack") || has("gather")) return OpRole::kMoeGather;
    if (has("deq") && (has("moe_mme_ops") || has("weight"))) return OpRole::kDequant;
    if (has("kv_quant") || has("kv_dequant") || has("kv_q") || has("kvq")) return OpRole::kKvCache;
    if (has("attn") || has("attention")) return OpRole::kAttention;
    if (has("rope") || has("fwht")) return OpRole::kRope;
    if (has("gdn") || has("kda") || has("conv1d") || has("recurren")) return OpRole::kRecurrent;
    if (has("f8q") || has("quant")) return OpRole::kQuantFp8;
    if (has("norm") || has("ln")) return OpRole::kNorm;
    if (has("mhc") || has("hc_") || has("sinkhorn")) return OpRole::kHyperConn;
    if (has("swiglu") || has("silu") || has("sigmoid") || has("gelu") || has("gate")) return OpRole::kActivation;
    if (has("residual") || has("add")) return OpRole::kResidual;
    if (has("embed")) return OpRole::kEmbed;
    return OpRole::kOther;
}

inline const char* engine_token(Engine e) { return hbmsched::engine_name(e); }

inline bool parse_engine(const std::string& s, Engine& e) {
    if (s == "TPC") { e = Engine::kTpc; return true; }
    if (s == "MME") { e = Engine::kMme; return true; }
    if (s == "OP9") { e = Engine::kOp9; return true; }
    if (s == "EDMA") { e = Engine::kEdma; return true; }
    if (s == "AR")  { e = Engine::kAllReduce; return true; }
    if (s == "HOST") { e = Engine::kHost; return true; }
    return false;
}

inline std::string to_csv_line(uint32_t segment, uint32_t index, const OpRecord& op) {
    std::ostringstream o;
    o << segment << ',' << index << ',' << engine_token(op.engine) << ',' << op.name << ','
      << (op.layer == hbmsched::kNoLayer ? -1 : int64_t(op.layer)) << ',' << op.tpc_boxes << ','
      << op.weight_bytes << ',' << op.act_bytes << ',' << (op.weight_static ? 1 : 0) << ','
      << (op.barrier_before ? 1 : 0) << ',' << (op.sibling_of_prev ? 1 : 0) << ',' << op.write_bytes;
    return o.str();
}

// Loads a CSV produced by `append_chain_csv` / `to_csv_line`. Unknown rows are skipped and counted.
inline bool load_chain_csv(std::istream& in, ModelTrace& out, uint32_t* skipped = nullptr) {
    std::string line;
    uint32_t bad = 0u;
    uint32_t max_layer = 0u;
    bool any_layer = false;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("segment", 0) == 0) continue;
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) f.push_back(cell);
        if (f.size() != 11u && f.size() != 12u) { ++bad; continue; }
        auto number = [&](size_t i, auto& value) {
            const auto end = f[i].data() + f[i].size();
            auto result = std::from_chars(f[i].data(), end, value);
            return result.ec == std::errc{} && result.ptr == end;
        };
        OpRecord op{};
        uint32_t segment{}, index{}, weight{}, barrier{}, sibling{};
        int64_t layer{};
        if (!number(0, segment) || !number(1, index) || !parse_engine(f[2], op.engine) ||
            !number(4, layer) || layer < -1 || layer >= int64_t(hbmsched::kNoLayer) ||
            !number(5, op.tpc_boxes) || !number(6, op.weight_bytes) || !number(7, op.act_bytes) ||
            !number(8, weight) || !number(9, barrier) || !number(10, sibling) ||
            weight > 1 || barrier > 1 || sibling > 1 ||
            (f.size() == 12u && !number(11, op.write_bytes))) { ++bad; continue; }
        op.name = f[3];
        op.layer = (layer < 0) ? hbmsched::kNoLayer : uint32_t(layer);
        if (layer >= 0) { any_layer = true; max_layer = std::max(max_layer, uint32_t(layer)); }
        op.parallel_units = op.tpc_boxes;
        op.weight_static = weight;
        op.barrier_before = barrier;
        op.sibling_of_prev = sibling;
        op.role = infer_role(op.name, op.engine);
        out.ops.push_back(op);
    }
    if (any_layer) out.num_layers = max_layer + 1u;
    if (skipped) *skipped = bad;
    return !out.ops.empty();
}

inline bool load_chain_csv_file(const std::string& path, ModelTrace& out, uint32_t* skipped = nullptr) {
    std::ifstream f(path);
    if (!f) return false;
    return load_chain_csv(f, out, skipped);
}

} // namespace banz::chaintrace

#if defined(BANZ_CHAIN_TRACE_WITH_ENGINE)
#include "banz_prepared_trace.hpp"
#endif

