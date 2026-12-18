// Banz F1 Engine: record passes over a compiled step (record_passes.hpp).
#include "banz/record_passes.hpp"

#include <algorithm>
#include <utility>

namespace banz::passes {
namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

std::string base_name(const std::string& op_name) {
    return op_name.substr(0u, op_name.find('/'));
}

} // namespace

StepExecutor::RecordPass compose(std::vector<StepExecutor::RecordPass> passes) {
    return [passes = std::move(passes)](StepExecTrace& trace, std::string* err) {
        for (const auto& pass : passes) {
            if (pass && !pass(trace, err)) return false;
        }
        return true;
    };
}

StepExecutor::RecordPass drop_named(std::vector<std::string> parts) {
    return [parts = std::move(parts)](StepExecTrace& trace, std::string*) {
        const auto named = [&parts](const OpDispatchRecord& r) {
            return std::any_of(parts.begin(), parts.end(),
                               [&r](const std::string& p) { return r.op_name.find(p) != std::string::npos; });
        };
        trace.ops.erase(std::remove_if(trace.ops.begin(), trace.ops.end(), named), trace.ops.end());
        return true;
    };
}

StepExecutor::RecordPass keep_layer_ops(int32_t layer, std::vector<std::string> ops) {
    return [layer, ops = std::move(ops)](StepExecTrace& trace, std::string* err) {
        std::vector<OpDispatchRecord> kept;
        std::vector<bool>             seen(ops.size(), false);
        for (auto& rec : trace.ops) {
            const auto it = rec.layer_idx == layer ? std::find(ops.begin(), ops.end(), base_name(rec.op_name)) : ops.end();
            if (it == ops.end()) continue;
            seen[static_cast<size_t>(it - ops.begin())] = true;
            kept.push_back(std::move(rec));
        }
        const auto miss = std::find(seen.begin(), seen.end(), false);
        if (miss != seen.end()) {
            return fail(err, "keep_layer_ops: layer " + std::to_string(layer) + " records no " +
                                 ops[static_cast<size_t>(miss - seen.begin())]);
        }
        trace.ops                = std::move(kept);
        trace.executed_layer_ids = {static_cast<uint32_t>(layer)};
        trace.active_layers      = 1u;
        return true;
    };
}


namespace {

bool names_op(const OpDispatchRecord& r, const std::string& op) {
    return r.op_name == op || base_name(r.op_name) == op;
}

} // namespace

StepExecutor::RecordPass keep_layer_span(int32_t layer, std::string first, std::string last) {
    return [layer, first = std::move(first), last = std::move(last)](StepExecTrace& trace, std::string* err) {
        std::vector<OpDispatchRecord> kept;
        for (auto& rec : trace.ops) {
            if (rec.layer_idx == layer) kept.push_back(std::move(rec));
        }
        const auto from = first.empty() ? kept.begin() : std::find_if(kept.begin(), kept.end(), [&first](const auto& r) {
            return names_op(r, first);
        });
        const auto to = last.empty() ? kept.rbegin() : std::find_if(kept.rbegin(), kept.rend(), [&last](const auto& r) {
            return names_op(r, last);
        });
        if (from == kept.end() || to == kept.rend() || to.base() <= from) {
            return fail(err, "keep_layer_span: layer " + std::to_string(layer) + " records no window from '" + first +
                                 "' through '" + last + "'");
        }
        kept = std::vector<OpDispatchRecord>(std::make_move_iterator(from), std::make_move_iterator(to.base()));
        trace.ops                = std::move(kept);
        trace.executed_layer_ids = {static_cast<uint32_t>(layer)};
        trace.active_layers      = 1u;
        return true;
    };
}

} // namespace banz::passes
