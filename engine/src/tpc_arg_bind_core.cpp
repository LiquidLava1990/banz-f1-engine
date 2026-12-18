// banz::binders op rules: one per TPC kernel LayerGraph::compile references. Each rule mirrors the
// hand-written launch in tools/banz_glm53_runner.cpp or tools/banz_qwen4_runner.cpp (cited per rule) or,
// for kernels no runner launches, the kernel source's own tensor and index-space contract.
#include "tpc_arg_bind_rule.hpp"

#include <cmath>

namespace banz::binders::detail {
namespace {

// GLM add_rms (banz_glm53_runner.cpp:17366), Qwen residual rmsnorm (banz_qwen4_runner.cpp:24144).
void norm_common(Rule& r) {
    const auto* np  = r.payload<ge::OpNormPayload>();
    const uint32_t w = np ? np->hidden_size : r.in.hidden;
    const uint32_t t = r.in.rows;
    r.t("gamma", tensor_1d(0, kBf16, w));
    r.t("norm_out", tensor_2d(0, kBf16, w, t));
    r.f32("epsilon", np ? np->eps : 1e-6f);
    r.f32("weight_offset", np && np->gemma_plus_one ? 1.0f : 0.0f);
    r.space({t, 1u, 1u}, {row_box(t), 1u, 1u});
}

void rule_rms_norm(Rule& r) {
    const auto* np = r.payload<ge::OpNormPayload>();
    r.t("x", tensor_2d(0, kBf16, np ? np->hidden_size : r.in.hidden, r.in.rows));
    norm_common(r);
}

void rule_residual_add_rms_norm(Rule& r) {
    const auto* np  = r.payload<ge::OpNormPayload>();
    const uint32_t w = np ? np->hidden_size : r.in.hidden;
    r.t("x", tensor_2d(0, kBf16, w, r.in.rows));
    r.t("residual", tensor_2d(0, kBf16, w, r.in.rows));
    r.t("residual_out", tensor_2d(0, kBf16, w, r.in.rows));
    norm_common(r);
}

// GLM emit_embed_expand (banz_glm53_runner.cpp:26566), Qwen MTP embed (banz_qwen4_runner.cpp:18512).
void rule_embedding_lookup(Rule& r) {
    const auto* ep = r.payload<ge::OpEmbedPayload>();
    if (!ep) return r.fail("embedding_lookup_bf16 needs an OpEmbed node");
    const uint32_t t = r.in.rows;
    uint32_t parts = 2u, items = 2u * t, box = 1u, unused = 1u;
    if (r.in.family == LaunchFamily::Glm) {
        parts = (t <= 4u) ? 8u : ((t <= 16u) ? 2u : 1u);
        items = t * parts;
        box   = (t > 24u) ? row_box(items) : 1u;
    } else {
        choose_boxes(BoxPolicy::QwenFast, items, 1u, box, unused);
    }
    r.t("emb_table", tensor_2d(0, kBf16, ep->hidden_size, ep->vocab_size));
    r.t("token_ids", tensor_1d(0, kI32, t));
    r.t("out", tensor_2d(0, kBf16, ep->hidden_size, t));
    r.i32("num_tokens", static_cast<int32_t>(t));
    r.i32("n_parts", static_cast<int32_t>(parts));
    r.i32("clamp_oob", 1);
    r.f32("embed_scale", ep->gemma_scale ? std::sqrt(static_cast<float>(ep->hidden_size)) : 1.0f);
    r.space({items, 1u, 1u}, {box, 1u, 1u});
}

// GLM dense swiglu (banz_glm53_runner.cpp:28443), Qwen expert swiglu (banz_qwen4_runner.cpp:18739).
void rule_swiglu(Rule& r) {
    uint32_t inter = 0u;
    if (const auto* mp = r.payload<ge::OpMoeDispatchPayload>()) inter = mp->moe_inter_local;
    if (const auto* gp = r.payload<ge::OpMmeGemmPayload>()) inter = gp->shape.n / 2u;
    if (const TensorArg* v = r.peek("output")) inter = v->size[0];
    if (inter == 0u) return r.fail("intermediate width unknown (payload or an 'output' view)");
    const uint32_t t = r.in.rows;
    r.t("gate_up", tensor_2d(0, kBf16, 2u * inter, t));
    r.t("output", tensor_2d(0, kBf16, inter, t));
    r.f32("alpha", 1.0f);
    r.f32("limit", 0.0f);
    r.f32("up_bias", 0.0f);
    r.i32("act_mode", 0);
    r.space2(ceil_div(inter, 128u), t);
}

// GLM block FP8 weight dequant (banz_glm53_runner.cpp:17357): K x N, 128 x 128 FP32 scale blocks.
// Weight tile K x N: the named view's first two dims, else the op's GEMM shape (MoE: gate_up).
void weight_kn(const Rule& r, const char* view_name, uint32_t& k, uint32_t& n) {
    ge::MmeShapeKey s{};
    if (const auto* gp = r.payload<ge::OpMmeGemmPayload>()) s = gp->shape;
    if (const auto* mp = r.payload<ge::OpMoeDispatchPayload>()) s = mp->gate_up_shape;
    k = s.k;
    n = s.n;
    if (const TensorArg* v = r.peek(view_name)) {
        k = v->size[0];
        n = v->size[1];
    }
}

void rule_fp8_dequant(Rule& r) {
    uint32_t k = 0u, n = 0u;
    weight_kn(r, "src", k, n);
    if (k == 0u || n == 0u) return r.fail("weight K x N unknown (payload shape or a 'src' view)");
    const uint32_t kb = ceil_div(k, 128u), nb = ceil_div(n, 128u);
    r.t("src", tensor_2d(0, kF8, k, n));
    r.t("scales", tensor_2d(0, kF32, kb, nb));
    r.t("dst", tensor_2d(0, kBf16, k, n));
    r.i32("mode", 0);
    r.f32("fp8_max", 240.0f);
    r.i32("fp8_fmt", 2);
    r.space2(kb, nb);
}

// The token count SRF carries the INT4 KV layout: negative = split-halves (swizzled) rows.
int32_t kv_tokens(const Rule& r, uint32_t rows) {
    const int32_t n = static_cast<int32_t>(rows);
    return r.in.int4_kv_swizzled ? -n : n;
}

uint32_t kv_width(const Rule& r) {
    if (r.in.kv_width) return r.in.kv_width;
    const auto* ap = r.payload<ge::OpAttentionPayload>();
    return ap ? ap->head_dim : 0u;
}

// GLM INT4 KV store (banz_glm53_runner.cpp:27317), Qwen (banz_qwen4_runner.cpp:13615).
void rule_int4_kv_quant(Rule& r) {
    const uint32_t w = kv_width(r), run = r.in.rows;
    if (w == 0u || w % 256u) return r.fail("INT4 KV width must be a non-zero multiple of 256");
    r.t("in_bf16", tensor_2d(0, kBf16, w, run));
    r.t("out_packed", tensor_2d(0, kU8, w / 2u, run));
    r.t("out_scales", tensor_2d(0, kF32, w / 256u, run));
    r.i32("num_tiles", static_cast<int32_t>(w / 256u));
    r.i32("num_tokens", kv_tokens(r, run));
    const uint32_t box1 = r.in.family == LaunchFamily::Glm ? row_box(run) : 1u;
    r.space({w / 256u, run, 1u}, {w / 256u, box1, 1u});
}

// GLM INT4 KV load (banz_glm53_runner.cpp:20378), Qwen (banz_qwen4_runner.cpp:13641).
void rule_int4_kv_dequant(Rule& r) {
    const uint32_t w = kv_width(r), run = r.in.rows;
    if (w == 0u || w % 256u) return r.fail("INT4 KV width must be a non-zero multiple of 256");
    r.t("in_packed", tensor_2d(0, kU8, w / 2u, run));
    r.t("in_scales", tensor_2d(0, kF32, w / 256u, run));
    r.t("out_bf16", tensor_2d(0, kBf16, w, run));
    r.i32("num_tiles", static_cast<int32_t>(w / 256u));
    r.i32("num_tokens", kv_tokens(r, run));
    r.space({w / 256u, run, 1u}, {w / 256u, row_box(run), 1u});
}

} // namespace

void register_core_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["rms_norm_bf16"]              = rule_rms_norm;
    t["residual_add_rms_norm_bf16"] = rule_residual_add_rms_norm;
    t["embedding_lookup_bf16"]      = rule_embedding_lookup;
    t["swiglu_bf16"]                = rule_swiglu;
    t["fp8_dequant_bf16"]           = rule_fp8_dequant;
    t["banz_int4_kv_quant_bf16"]    = rule_int4_kv_quant;
    t["banz_int4_kv_dequant_bf16"]  = rule_int4_kv_dequant;
}

void weight_kn_for(const Rule& r, const char* view_name, uint32_t& k, uint32_t& n) {
    weight_kn(r, view_name, k, n);
}

} // namespace banz::binders::detail
