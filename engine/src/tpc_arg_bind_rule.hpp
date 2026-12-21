// Internal to the op binders: the per-launch rule context and the rule table.
#pragma once

#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <variant>

namespace banz::binders::detail {

inline constexpr ge::TpcTensorDataType kBf16 = ge::kTpcDtBf16;
inline constexpr ge::TpcTensorDataType kF32  = ge::kTpcDtFp32;
inline constexpr ge::TpcTensorDataType kI32  = ge::kTpcDtInt32;
inline constexpr ge::TpcTensorDataType kU8   = ge::kTpcDtUint8;
inline constexpr ge::TpcTensorDataType kF8   = ge::kTpcDtFp8_143;

// The runners' one-box-per-24-rows split of a row index space.
inline uint32_t row_box(uint32_t rows) noexcept {
    return std::max(1u, (rows + 23u) / 24u);
}

// One launch being bound: reads the node payload and the executor's tensor table, writes an ArgTable.
class Rule {
public:
    Rule(const OpBindInput& input, ArgTable& args) : in(input), args_(args) {}

    const OpBindInput& in;
    std::string        error;

    template <class P>
    const P* payload() const noexcept {
        return in.node ? std::get_if<P>(&in.node->payload) : nullptr;
    }
    bool op_name_has(const char* part) const {
        return in.node && in.node->name.find(part) != std::string::npos;
    }
    BoxPolicy boxes() const noexcept {
        return in.family == LaunchFamily::Qwen ? BoxPolicy::QwenFast : BoxPolicy::GlmDoubling;
    }

    // Dense descriptor `canon` at the table's VA, or the table's view as given.
    void t(const char* name, TensorArg canon) {
        if (const TensorArg* v = in.tensors->find_view(name)) {
            args_.tensor(name, *v);
            return;
        }
        if (const uint64_t* va = in.tensors->find_va(name)) {
            canon.va = *va;
            args_.tensor(name, canon);
            return;
        }
        fail(std::string("tensor '") + name + "' needs a VA or a view in the tensor table");
    }
    // A buffer whose layout the executor owns (paged cache, block table, SRAM tile, state slots).
    void view(const char* name) {
        if (const TensorArg* v = in.tensors->find_view(name)) {
            args_.tensor(name, *v);
            return;
        }
        fail(std::string("tensor '") + name + "' needs a view (its layout is owned by the executor)");
    }
    const TensorArg* peek(const char* name) const { return in.tensors->find_view(name); }
    // A descriptor the rule derived itself (another tensor's view for an argument the launch leaves unread).
    void t_fixed(const char* name, const TensorArg& t) { args_.tensor(name, t); }

    // Spec facts: the table's value for an SRF name when present, else the default.
    uint32_t fact_u32(const char* name, uint32_t def) const {
        const ScalarArg* s = in.tensors->find_scalar(name);
        return s ? s->bits : def;
    }
    float fact_f32(const char* name, float def) const {
        const ScalarArg* s = in.tensors->find_scalar(name);
        if (!s || s->type != ArgType::Float) return def;
        float f = 0.0f;
        std::memcpy(&f, &s->bits, sizeof(f));
        return f;
    }

    // SRF with a default the table's fact of the same name replaces.
    void i32(const char* name, int32_t def) {
        if (const ScalarArg* s = in.tensors->find_scalar(name)) {
            args_.scalar(name, *s);
            return;
        }
        args_.i32(name, def);
    }
    void f32(const char* name, float def) {
        if (const ScalarArg* s = in.tensors->find_scalar(name)) {
            args_.scalar(name, *s);
            return;
        }
        args_.f32(name, def);
    }
    // SRF the rule derived itself (already from facts); a fact of the same name does not replace it.
    void i32_fixed(const char* name, int32_t v) { args_.i32(name, v); }
    void f32_fixed(const char* name, float v) { args_.f32(name, v); }
    void max_tensors(uint32_t n) { args_.max_tensors(n); }
    void max_scalars(uint32_t n) { args_.max_scalars(n); }
    void space(std::array<uint32_t, 3> grid, std::array<uint32_t, 3> box = {1u, 1u, 1u}) {
        args_.space(space3(grid, box));
    }
    // 2D index space with the family's box chooser.
    void space2(uint32_t g0, uint32_t g1) {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes(boxes(), g0, g1, b0, b1);
        space({g0, g1, 1u}, {b0, b1, 1u});
    }
    // 2D index space packed to a single 24-TPC wave (BoxPolicy::QwenFast).
    void space2_1wave(uint32_t g0, uint32_t g1) {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes(BoxPolicy::QwenFast, g0, g1, b0, b1);
        space({g0, g1, 1u}, {b0, b1, 1u});
    }
    void fail(const std::string& msg) {
        if (error.empty()) error = msg;
    }

private:
    ArgTable& args_;
};

using RuleFn = void (*)(Rule&);
const std::map<std::string, RuleFn, std::less<>>& rule_table();
void register_core_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_attention_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_sampling_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_mixer_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_dsv4_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_dsv4_moe_rules(std::map<std::string, RuleFn, std::less<>>& t);
void register_dsv41_indexer_rules(std::map<std::string, RuleFn, std::less<>>& t);
void weight_kn_for(const Rule& r, const char* view_name, uint32_t& k, uint32_t& n);

} // namespace banz::binders::detail
