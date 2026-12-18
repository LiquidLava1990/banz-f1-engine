// banz::binders layer 3: tensor table, bind_op, dispatch-record lookup and the executor callback.
#include "tpc_arg_bind_rule.hpp"

#include "banz/step_executor.hpp"

namespace banz::binders {
namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

std::string_view plain_kernel(std::string_view k) {
    return (k.size() > 2u && k.substr(k.size() - 2u) == ".o") ? k.substr(0, k.size() - 2u) : k;
}

// Every fact must name a scalar argument of the kernel, so a misspelt fact cannot be dropped silently.
bool facts_are_srfs(const KernelArgLayout& layout, const TensorTable& table, std::string* err) {
    for (const auto& [name, s] : table.scalars()) {
        const bool known = std::any_of(layout.args.begin(), layout.args.end(), [&](const KernelArg& a) {
            return a.name == name && a.type != ArgType::Tensor;
        });
        if (!known) return fail(err, "fact '" + name + "' is not a scalar argument of " + layout.kernel);
    }
    return true;
}

const ge::LayerOpNode* by_name_or_kernel(const std::vector<ge::LayerOpNode>& ops, std::string_view name,
                                         std::string_view kernel) {
    for (const auto& n : ops) {
        if (n.name == name) return &n;
    }
    for (const auto& n : ops) {
        const auto ks = n.referenced_kernels();
        if (std::find(ks.begin(), ks.end(), kernel) != ks.end()) return &n;
    }
    return nullptr;
}

} // namespace

namespace detail {
const std::map<std::string, RuleFn, std::less<>>& rule_table() {
    static const std::map<std::string, RuleFn, std::less<>> table = [] {
        std::map<std::string, RuleFn, std::less<>> t;
        register_core_rules(t);
        register_attention_rules(t);
        register_sampling_rules(t);
        register_mixer_rules(t);
        register_dsv4_rules(t);
        register_dsv4_moe_rules(t);
        register_dsv41_indexer_rules(t);
        return t;
    }();
    return table;
}
} // namespace detail

TensorTable& TensorTable::va(const std::string& name, uint64_t v) {
    vas_[name] = v;
    return *this;
}
TensorTable& TensorTable::view(const std::string& name, const TensorArg& t) {
    views_[name] = t;
    return *this;
}
TensorTable& TensorTable::i32(const std::string& name, int32_t v) {
    scalars_[name] = ScalarArg{ArgType::Int, static_cast<uint32_t>(v)};
    return *this;
}
TensorTable& TensorTable::u32(const std::string& name, uint32_t v) {
    scalars_[name] = ScalarArg{ArgType::Uint, v};
    return *this;
}
TensorTable& TensorTable::f32(const std::string& name, float v) {
    scalars_[name] = ScalarArg{ArgType::Float, f2u(v)};
    return *this;
}
const uint64_t* TensorTable::find_va(std::string_view name) const {
    const auto it = vas_.find(name);
    return it == vas_.end() ? nullptr : &it->second;
}
const TensorArg* TensorTable::find_view(std::string_view name) const {
    const auto it = views_.find(name);
    return it == views_.end() ? nullptr : &it->second;
}
const ScalarArg* TensorTable::find_scalar(std::string_view name) const {
    const auto it = scalars_.find(name);
    return it == scalars_.end() ? nullptr : &it->second;
}

bool bind_op(const OpBindInput& in, const KernelImage& image, ge::TpcLaunchParams& out, std::string* err,
             const LayoutRegistry* registry) {
    const std::string_view kernel = plain_kernel(in.kernel);
    const std::string where = "op '" + (in.node ? in.node->name : std::string("?")) + "' kernel '" +
                              std::string(kernel) + "'";
    if (!in.node || !in.tensors) return fail(err, where + ": a graph node and a tensor table are required");
    const auto& rules = detail::rule_table();
    const auto  rule  = rules.find(kernel);
    if (rule == rules.end()) return fail(err, where + ": no op rule; bind it with bind_named and an ArgTable");
    const LayoutRegistry&  reg    = registry ? *registry : LayoutRegistry::builtin();
    const KernelArgLayout* layout = reg.find(kernel);
    if (!layout) return fail(err, where + ": no argument layout (kernel source not scanned)");
    std::string why;
    if (!facts_are_srfs(*layout, *in.tensors, &why)) return fail(err, where + ": " + why);
    ArgTable     args;
    detail::Rule r(in, args);
    rule->second(r);
    if (!r.error.empty()) return fail(err, where + ": " + r.error);
    if (!pack_launch(*layout, args, image, out, &why)) return fail(err, where + ": " + why);
    return true;
}

std::vector<std::string> op_rule_kernels() {
    std::vector<std::string> out;
    for (const auto& [k, fn] : detail::rule_table()) out.push_back(k);
    return out;
}

const ge::LayerOpNode* find_record_node(const ge::LayerGraph& graph, int32_t layer_idx, std::string_view op_name,
                                        std::string_view kernel) {
    const std::string_view base = op_name.substr(0, op_name.find('/'));
    const std::string_view k    = plain_kernel(kernel);
    if (layer_idx == -1) return by_name_or_kernel(graph.prologue_ops(), base, k);
    if (layer_idx == -2) return by_name_or_kernel(graph.epilogue_ops(), base, k);
    for (const auto& lp : graph.layers()) {
        if (static_cast<int32_t>(lp.logical_layer_id) == layer_idx) return by_name_or_kernel(lp.ops, base, k);
    }
    return nullptr;
}

TpcParamsCallback make_tpc_params_cb(const ge::LayerGraph& graph, TensorProvider provider, LaunchFamily family) {
    return [&graph, provider = std::move(provider), family](const banz::OpDispatchRecord& rec,
                                                            ge::TpcLaunchParams& params, std::string* err) {
        const ge::LayerOpNode* node = find_record_node(graph, rec.layer_idx, rec.op_name, rec.tpc_kernel_name);
        if (!node) return fail(err, "dispatch '" + rec.op_name + "' (layer " + std::to_string(rec.layer_idx) +
                                        "): no graph node references " + rec.tpc_kernel_name);
        TensorTable table;
        OpBindInput in;
        in.node    = node;
        in.kernel  = rec.tpc_kernel_name;
        in.rows    = std::max(1u, rec.rows);
        in.family  = family;
        in.tensors = &table;
        if (!provider) return fail(err, "make_tpc_params_cb: no tensor provider");
        if (!provider(rec, *node, in, table, err)) return false;
        const KernelImage image{params.kernel_text_hbm_va, params.code_hash, params.small_vlm};
        return bind_op(in, image, params, err);
    };
}

} // namespace banz::binders
