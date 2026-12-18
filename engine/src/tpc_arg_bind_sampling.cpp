// banz::binders op rules for sampling, recurrent mixers, gates, RoPE tail, Engram and diffusion kernels.
#include "tpc_arg_bind_rule.hpp"

#include <cmath>

namespace banz::binders::detail {
namespace {

// Logits rows [vocab, rows] as the GLM p3 helpers build them (last_dim 1 even for one row).
TensorArg rows_nd(ge::TpcTensorDataType dt, uint32_t width, uint32_t rows) {
    return tensor_nd(0, dt, 1u, {width, rows, 1u, 1u, 1u}, {1u, width, 0u, 0u, 0u});
}

uint32_t vocab_of(const Rule& r, const char* view_name) {
    const TensorArg* v = r.peek(view_name);
    return v ? v->size[0] : r.in.vocab;
}

// banz_glm53_p3::make_vocab_bitmask_params (tools/banz_glm53_p3_helpers.hpp:1376).
void rule_apply_vocab_bitmask(Rule& r) {
    const uint32_t v = vocab_of(r, "logits_in"), rows = r.in.rows;
    if (v == 0u) return r.fail("vocab width unknown (OpBindInput::vocab or a 'logits_in' view)");
    const uint32_t cols  = r.fact_u32("active_cols", 0u);
    const uint32_t eff   = cols ? std::min(cols, v) : v;
    r.t("logits_in", rows_nd(kBf16, v, rows));
    r.t("bitmask", rows_nd(kI32, ceil_div(eff, 32u), rows));
    r.t("logits_out", rows_nd(kBf16, v, rows));
    r.i32_fixed("active_cols", static_cast<int32_t>(eff));
    r.i32("mask_tail", 0);
    r.i32("num_workers", 24);
    r.space({24u, 1u, 1u});
}

float finite_or(float v, float def, bool positive) {
    return (std::isfinite(v) && (!positive || v > 0.0f)) ? v : def;
}

// banz_glm53_p3::make_batched_sampler_10srf_params (tools/banz_glm53_p3_helpers.hpp:1284), with the
// helper's SamplingParams normalization applied to the facts.
void rule_batched_sampler(Rule& r) {
    const uint32_t v = vocab_of(r, "logits"), rows = r.in.rows;
    if (v == 0u) return r.fail("vocab width unknown (OpBindInput::vocab or a 'logits' view)");
    const float   inv_t = std::max(0.0f, r.fact_f32("inv_temp", 0.0f));
    const bool    samp  = inv_t > 0.0f;
    const int32_t top_k = static_cast<int32_t>(r.fact_u32("top_k", 0u));
    const float   top_p = r.fact_f32("top_p", 1.0f), min_p = r.fact_f32("min_p", 0.0f);
    r.t("logits", rows_nd(kBf16, v, rows));
    r.t("token_counts", rows_nd(kI32, v, r.in.seqs));
    r.t("row_to_seq", tensor_1d(0, kI32, rows));
    r.t("out_tokens", tensor_1d(0, kI32, rows));
    r.t("out_probs", tensor_1d(0, kF32, rows));
    r.i32_fixed("num_rows", static_cast<int32_t>(rows));
    r.f32_fixed("inv_temp", inv_t);
    r.f32_fixed("rep_penalty", finite_or(r.fact_f32("rep_penalty", 1.0f), 1.0f, true));
    r.f32_fixed("pres_penalty", finite_or(r.fact_f32("pres_penalty", 0.0f), 0.0f, false));
    r.f32_fixed("freq_penalty", finite_or(r.fact_f32("freq_penalty", 0.0f), 0.0f, false));
    r.i32("seed_lo", 0);
    r.i32("seed_hi", 0);
    r.i32_fixed("top_k", (samp && top_k > 0 && static_cast<uint32_t>(top_k) < v) ? top_k : 0);
    r.f32_fixed("top_p", (samp && std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f);
    r.f32_fixed("min_p", (samp && std::isfinite(min_p) && min_p > 0.0f) ? std::min(min_p, 1.0f) : 0.0f);
    r.f32_fixed("final_softcap", finite_or(r.fact_f32("final_softcap", 0.0f), 0.0f, true));
    r.space({rows, 1u, 1u}, {row_box(rows), 1u, 1u});
}

// kernels/src/argmax_finish_i32.c: one member per row merges `parts` partial maxima {1, parts, rows}.
void rule_argmax_finish(Rule& r) {
    const TensorArg* m = r.peek("maxima");
    const uint32_t rows = r.in.rows, parts = m ? m->size[1] : r.fact_u32("parts", 24u);
    r.t("maxima", tensor_3d(0, kF32, 1u, parts, rows));
    r.t("indices", tensor_3d(0, kI32, 1u, parts, rows));
    r.t("nan_indices", tensor_3d(0, kI32, 1u, parts, rows));
    r.t("result", tensor_1d(0, kI32, rows));
    r.i32_fixed("parts", static_cast<int32_t>(parts));
    r.space({rows, 1u, 1u}, {row_box(rows), 1u, 1u});
}

// kernels/src/vocab_seen_bitset_update.c:37: 24 workers stride the rows; sampler state is executor-owned.
void rule_vocab_seen(Rule& r) {
    const uint32_t v = vocab_of(r, "logits");
    const float    pen = r.fact_f32("penalty", 1.0f);
    r.view("bitset");
    r.view("token_ids");
    r.view("seq_offsets");
    r.view("seq_indices");
    r.view("logits");
    r.i32("mode", 2);
    r.i32("num_items", static_cast<int32_t>(r.in.rows));
    r.i32_fixed("vocab_size", static_cast<int32_t>(v));
    r.i32("logits_is_f32", 0);
    r.f32_fixed("penalty", pen);
    r.f32_fixed("inv_penalty", pen != 0.0f ? 1.0f / pen : 1.0f);
    r.i32("num_workers", 24);
    r.space({24u, 1u, 1u});
}

// kernels/src/diffusion_unmask_step.c:23: one member per block token.
void rule_diffusion_unmask(Rule& r) {
    const auto* sp = r.payload<ge::OpSampleOrUnmaskPayload>();
    const uint32_t rows = r.in.rows, v = vocab_of(r, "logits");
    if (!sp || v == 0u) return r.fail("needs an OpSampleOrUnmask node and the vocab width");
    r.t("logits", tensor_2d(0, kBf16, v, rows));
    r.t("cur_tokens", tensor_1d(0, kI32, rows));
    r.t("out_tokens", tensor_1d(0, kI32, rows));
    r.t("out_conf", tensor_1d(0, kF32, rows));
    r.i32("num_rows", static_cast<int32_t>(rows));
    r.i32("mask_token_id", sp->mask_token_id);
    r.f32("unmask_threshold", sp->confidence_threshold);
    r.f32("remask_threshold", sp->remask_threshold);
    r.f32("inv_temp", 1.0f);
    r.space({rows, 1u, 1u}, {row_box(rows), 1u, 1u});
}

// kernels/src/engram_gate_fuse_bf16.c:16: one member per token, all tensors [D, T].
void rule_engram_gate_fuse(Rule& r) {
    const uint32_t d = r.in.hidden, t = r.in.rows;
    if (d == 0u) return r.fail("hidden size unknown (OpBindInput::hidden)");
    for (const char* n : {"h_in", "k_engram", "v_engram", "h_out"}) r.t(n, tensor_2d(0, kBf16, d, t));
    r.i32("num_tokens", static_cast<int32_t>(t));
    r.f32("inv_sqrt_d", 1.0f / std::sqrt(static_cast<float>(d)));
    r.space({t, 1u, 1u}, {row_box(t), 1u, 1u});
}

} // namespace

void register_sampling_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["apply_vocab_bitmask"]          = rule_apply_vocab_bitmask;
    t["batched_sampler_penalty_bf16"] = rule_batched_sampler;
    t["argmax_finish_i32"]            = rule_argmax_finish;
    t["vocab_seen_bitset_update"]     = rule_vocab_seen;
    t["diffusion_unmask_step"]        = rule_diffusion_unmask;
    t["engram_gate_fuse_bf16"]        = rule_engram_gate_fuse;
}

} // namespace banz::binders::detail
