#include "banz/compile_report.hpp"

#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace banz {
namespace {

constexpr const char* kSchema = "banz.engine_compile.v1";

std::string json_str(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

std::string json_list(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) out += (i ? ", " : "") + json_str(items[i]);
    return out + "]";
}

std::string field(const std::string& key, const std::string& raw) { return json_str(key) + ": " + raw; }

std::string json_bool(bool b) { return b ? "true" : "false"; }

std::string json_object(const std::vector<std::string>& fields) {
    std::string out = "{";
    for (size_t i = 0; i < fields.size(); ++i) out += (i ? ", " : "") + fields[i];
    return out + "}";
}

std::string hbm_json(const ::ge::HbmBudgetBreakdown& h) {
    return json_object({field("weights_bytes", std::to_string(h.weights_bytes)),
                        field("kv_cache_bytes", std::to_string(h.kv_cache_bytes)),
                        field("recurrent_cow_bytes", std::to_string(h.recurrent_cow_bytes)),
                        field("activations_bytes", std::to_string(h.activations_bytes)),
                        field("workspaces_bytes", std::to_string(h.workspaces_bytes)),
                        field("engram_host_ram_bytes", std::to_string(h.engram_host_ram_bytes)),
                        field("total_bytes", std::to_string(h.total_hbm_bytes)),
                        field("budget_bytes", std::to_string(h.budget_limit_bytes)),
                        field("fits", json_bool(h.fits_in_hbm))});
}

std::string sram_json(const ::ge::SramBudgetBreakdown& s) {
    return json_object({field("peak_bytes", std::to_string(s.peak_used_bytes)),
                        field("peak_with_guard_bytes", std::to_string(s.peak_total_with_guard_bytes)),
                        field("usable_bytes", std::to_string(s.usable_sram_bytes)),
                        field("fits", json_bool(s.fits_in_sram))});
}

void count_ops(const std::vector<::ge::LayerOpNode>& ops, std::map<std::string, uint32_t>& kinds,
               std::set<std::string>& names) {
    for (const auto& op : ops) {
        ++kinds[::ge::layer_op_kind_name(op.kind)];
        names.insert(op.name);
    }
}

std::string ops_json(const ::ge::LayerGraph& g) {
    std::map<std::string, uint32_t> kinds;
    std::set<std::string> names;
    count_ops(g.prologue_ops(), kinds, names);
    for (const auto& layer : g.layers()) count_ops(layer.ops, kinds, names);
    count_ops(g.epilogue_ops(), kinds, names);
    std::vector<std::string> kind_fields;
    for (const auto& [kind, n] : kinds) kind_fields.push_back(field(kind, std::to_string(n)));
    return json_object({field("total", std::to_string(g.total_op_count())),
                        field("collective", std::to_string(g.collective_op_count())),
                        field("layers", std::to_string(g.layers().size())),
                        field("by_kind", json_object(kind_fields)),
                        field("op_names", json_list({names.begin(), names.end()}))});
}

std::string mme_json(const ::ge::LayerGraph& g) {
    std::vector<std::string> names;
    for (const auto& key : g.required_mme_shapes()) names.push_back(StepExecutor::format_mme_shape_name(key));
    return json_list(names);
}

std::string report_json(const CompileReportRequest& req, const ::ge::ModelGraphSpec& spec,
                        const ::ge::LayerGraph& g, const ::ge::CompileVerificationReport& rep) {
    const uint32_t tp = req.tp != 0u ? req.tp : spec.sharding.default_tp;
    return json_object({field("schema", json_str(kSchema)), field("spec", json_str(req.spec_path)),
                        field("model_id", json_str(spec.model_id)), field("tp", std::to_string(tp)),
                        field("rank", std::to_string(req.rank)), field("strict_spec", json_bool(req.strict_spec)),
                        field("ok", json_bool(rep.ok)), field("errors", json_list(rep.errors)),
                        field("unhandled_spec_keys", json_list(rep.unhandled_spec_keys)),
                        field("referenced_kernels", json_list(rep.referenced_kernels)),
                        field("missing_kernels", json_list(rep.missing_kernels)),
                        field("pending_optional_kernels", json_list(rep.pending_optional_kernels)),
                        field("required_mme_shapes", mme_json(g)), field("hbm", hbm_json(rep.hbm)),
                        field("sram", sram_json(rep.sram)), field("ops", ops_json(g))});
}

std::string unreadable_json(const CompileReportRequest& req, const std::string& err) {
    return json_object({field("schema", json_str(kSchema)), field("spec", json_str(req.spec_path)),
                        field("ok", json_bool(false)), field("errors", json_list({err}))});
}

} // namespace

CompileReportResult build_compile_report(const CompileReportRequest& req) {
    ::ge::ModelGraphSpec spec{};
    std::string err;
    if (!::ge::ModelGraphSpec::load_file(req.spec_path, spec, &err)) {
        return CompileReportResult{2, unreadable_json(req, err)};
    }
    ::ge::CompileOptions opts = ::ge::CompileOptions::for_cpu_dry_run(req.tp, req.rank);
    opts.batch_rows  = req.batch_rows;
    opts.context_len = req.context_len;
    opts.strict_spec = req.strict_spec;
    ::ge::LayerGraph graph{};
    ::ge::CompileVerificationReport rep{};
    const bool ok = ::ge::LayerGraph::compile(spec, opts, graph, &rep);
    return CompileReportResult{ok ? 0 : 1, report_json(req, spec, graph, rep)};
}

} // namespace banz
