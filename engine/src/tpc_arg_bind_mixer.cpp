// banz::binders op rules for recurrent mixers (KDA, GDN), the short causal conv, output gates and RoPE tail.
// Recurrent state, slot and copy-on-write tables are executor-owned, so those tensors are views.
#include "tpc_arg_bind_rule.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

namespace banz::binders::detail {
namespace {

const char* const kRecurrentViews[] = {"q", "k", "v", "a_or_g", "b_or_beta", "A_log", "dt_bias",
                                       "query_start_loc", "cache_indices", "has_initial_state",
                                       "ssm_in", "ssm_out", "out", "cow_slot_table"};

uint32_t local_heads(const Rule& r) {
    const auto* rp = r.payload<ge::OpRecurrentPayload>();
    return rp ? rp->num_heads_local : 0u;
}

float default_q_scale(const Rule& r) {
    const auto* rp = r.payload<ge::OpRecurrentPayload>();
    const uint32_t hd = rp && rp->head_dim ? rp->head_dim : 128u;
    return 1.0f / std::sqrt(static_cast<float>(hd));
}

// GLM KDA decode (banz_glm53_runner.cpp:26990): one member per head.
void rule_kda_recurrent(Rule& r) {
    const uint32_t heads = local_heads(r);
    if (heads == 0u) return r.fail("needs an OpRecurrent node with num_heads_local");
    if (!r.in.tensors->find_scalar("lower_bound")) return r.fail("fact 'lower_bound' (spec KDA gate bound) needed");
    for (const char* n : kRecurrentViews) r.view(n);
    r.i32("batch_size", static_cast<int32_t>(r.in.seqs));
    r.i32("fuse_gating", 1);
    r.i32("pad_slot_id", -1);
    r.f32("q_scale", default_q_scale(r));
    r.i32("b_stride", 1);
    r.f32("lower_bound", 0.0f);
    r.i32("cow_mode", 0);
    r.space({1u, heads, 1u});
}

// Qwen GDN decode (banz_qwen4_runner.cpp:17142): one member per (head, sequence).
void rule_gdn_recurrent(Rule& r) {
    const uint32_t heads = local_heads(r), b = r.in.seqs;
    if (heads == 0u) return r.fail("needs an OpRecurrent node with num_heads_local");
    for (const char* n : kRecurrentViews) r.view(n);
    r.i32("batch_size", static_cast<int32_t>(b));
    r.i32("fuse_gating", 1);
    r.i32("pad_slot_id", -1);
    r.f32("q_scale", default_q_scale(r));
    r.i32("b_stride", static_cast<int32_t>(b));
    r.i32("cow_mode", 0);
    r.space({1u, heads, b});
}

// GLM KDA short conv (banz_glm53_runner.cpp:26813): channel tiles x sequences, packed varlen.
void rule_causal_conv1d(Rule& r) {
    const auto*      rp = r.payload<ge::OpRecurrentPayload>();
    const TensorArg* x  = r.peek("in_x");
    const uint32_t   c  = x ? x->size[0] : (rp ? rp->num_heads_local * rp->head_dim : 0u);
    const uint32_t   t = r.in.rows, b = r.in.seqs, taps = rp ? rp->conv_kernel_size : 4u;
    if (c == 0u) return r.fail("channel count unknown (OpRecurrent payload or an 'in_x' view)");
    r.t("in_x", tensor_3d(0, kBf16, c, t, 1u));
    r.t("weight", tensor_2d(0, kBf16, c, taps));
    r.t("bias", tensor_1d(0, kBf16, c));
    r.view("conv_state");
    r.t("out_y", tensor_3d(0, kBf16, c, t, 1u));
    r.view("conv_state_pos");
    r.view("cow_slot_table");
    r.t("query_start_loc", tensor_1d(0, kI32, b + 1u));
    r.i32("has_bias", 0);
    r.i32("apply_silu", 1);
    r.i32("has_init_state", 1);
    r.i32("cow_mode", 0);
    r.i32("use_varlen", 2);
    r.i32("batch_size", static_cast<int32_t>(b));
    r.space({ceil_div(c, 128u), b, 1u});
}

// kernels/src/kda_prefill_causal_bf16.c:25: (16-row block, head, sequence) members.
void rule_kda_prefill(Rule& r) {
    const TensorArg* q = r.peek("q");
    if (!q) return r.fail("tensor 'q' needs a view ([D, L, H, B] chunk queries)");
    const uint32_t d = q->size[0], l = q->size[1], h = q->size[2], b = q->size[3];
    r.view("q");
    r.view("k");
    r.t("g_cumsum", tensor_4d(0, kF32, d, l, h, b));
    r.t("beta", tensor_3d(0, kF32, l, h, b));
    r.t("out_attn", tensor_4d(0, kBf16, l, l, h, b));
    r.i32_fixed("chunk_len", static_cast<int32_t>(l));
    r.i32_fixed("head_dim", static_cast<int32_t>(d));
    r.f32("scale", 1.0f / std::sqrt(static_cast<float>(std::max(1u, d))));
    r.i32("strict_causal", 0);
    r.i32("use_beta", 1);
    r.i32("zero_upper", 1);
    r.space({ceil_div(l, 16u), h, b});
}

// GLM KDA output gate (banz_glm53_runner.cpp:27119, separate gate) and Qwen attention gate
// (banz_qwen4_runner.cpp:18705, gate_mode 2: per-head interleaved [q | gate]).
void rule_sigmoid_mul(Rule& r) {
    const auto* ap = r.payload<ge::OpAttentionPayload>();
    const auto* rp = r.payload<ge::OpRecurrentPayload>();
    uint32_t w = r.in.hidden, hd = 0u;
    if (ap) {
        w  = ap->num_q_heads_local * ap->head_dim;
        hd = ap->head_dim;
    }
    if (rp) w = rp->num_heads_local * (rp->value_head_dim ? rp->value_head_dim : rp->head_dim);
    const uint32_t mode = r.fact_u32("gate_mode", 0u), t = r.in.rows;
    if (w == 0u) return r.fail("gated width unknown");
    r.t("attn", tensor_2d(0, kBf16, w, t));
    r.t("gate", tensor_2d(0, kBf16, mode == 2u ? 2u * w : w, t));
    r.t("out", tensor_2d(0, kBf16, w, t));
    r.i32_fixed("gate_mode", static_cast<int32_t>(mode));
    r.i32("head_dim", static_cast<int32_t>(mode == 2u ? hd : 0u));
    r.space2(ceil_div(w, 128u), t);
}

bool refuse(Rule& r, const std::string& why) {
    r.fail(why);
    return false;
}

int32_t no_layout(Rule& r, const char* why) {
    r.fail(why);
    return -1;
}

// An SRF the node fixes when it carries the value (from_node), else a default that a table fact may replace.
void i32_from_node(Rule& r, const char* name, bool from_node, int32_t node_value, int32_t def) {
    if (from_node) {
        r.i32_fixed(name, node_value);
    } else {
        r.i32(name, def);
    }
}

// Bytes from a view's base to one past the last element it addresses, saturating; 0 for an empty view.
uint64_t view_span(const TensorArg& t, uint64_t elem_bytes) {
    uint64_t last = 0u, bytes = 0u;
    for (size_t d = 0; d < t.size.size(); ++d) {
        uint64_t step = 0u;
        if (t.size[d] == 0u) return 0u;
        if (__builtin_mul_overflow(uint64_t(t.size[d] - 1u), uint64_t(t.stride[d]), &step) ||
            __builtin_add_overflow(last, step, &last)) {
            return UINT64_MAX;
        }
    }
    if (last == UINT64_MAX || __builtin_mul_overflow(last + 1u, elem_bytes, &bytes)) return UINT64_MAX;
    return bytes;
}

// True when the two views share no byte (an empty view shares none).
bool disjoint(const TensorArg& a, const TensorArg& b, uint64_t elem_bytes) {
    const uint64_t sa = view_span(a, elem_bytes), sb = view_span(b, elem_bytes);
    uint64_t       a_end = 0u, b_end = 0u;
    if (sa == 0u || sb == 0u) return true;
    if (__builtin_add_overflow(a.va, sa, &a_end)) a_end = UINT64_MAX;
    if (__builtin_add_overflow(b.va, sb, &b_end)) b_end = UINT64_MAX;
    return a_end <= b.va || b_end <= a.va;
}

// True when both views address the same elements in the same order: one base, the same dims, and the same stride on
// every dim a kernel steps (size > 1).
bool same_view(const TensorArg& a, const TensorArg& b) {
    if (a.va != b.va || a.size != b.size) return false;
    for (size_t d = 0; d < a.size.size(); ++d) {
        if (a.size[d] > 1u && a.stride[d] != b.stride[d]) return false;
    }
    return true;
}

// True when no two coordinates of the view share an element: the stepped dims, ordered by stride, each stride at or
// past the reach of the smaller ones. A sufficient test that packed, padded and transposed layouts pass.
bool one_to_one(const TensorArg& t) {
    using StrideSize = std::pair<uint64_t, uint64_t>;
    std::array<StrideSize, 5> dims{}; // a dim that is never stepped (size 0 or 1) stays {0, 1} and is skipped
    for (size_t d = 0; d < dims.size(); ++d) {
        if (t.size[d] > 1u) dims[d] = {t.stride[d], t.size[d]};
    }
    std::sort(dims.begin(), dims.end());
    uint64_t reach = 1u; // one past the furthest element the smaller dims address
    for (const StrideSize& sd : dims) {
        uint64_t step = 0u;
        if (sd.second <= 1u) continue;
        if (sd.first < reach || __builtin_mul_overflow(sd.first, sd.second - 1u, &step) ||
            __builtin_add_overflow(reach, step, &reach)) {
            return false;
        }
    }
    return true;
}

// rope_tail (rope_tail_bf16.c:31-55) and fp8_fake_quant_b32 members load input elements and store output elements
// with no order between members. That is safe in place only on the identical view, and never on an output that maps
// two coordinates to one element. Both callers validated BF16 views. False after a refusal.
bool alias_ok(Rule& r, const char* kernel, const TensorArg& in, const TensorArg& out) {
    constexpr uint64_t kBf16Bytes = 2u;
    if (!one_to_one(out)) {
        return refuse(r, std::string(kernel) + ": the output view overlaps itself (two coordinates share an element)");
    }
    if (same_view(in, out) || disjoint(in, out, kBf16Bytes)) return true;
    return refuse(r, std::string(kernel) + ": the output overlaps the input without being the same view; in place "
                                           "needs the same base, dims and strides");
}

// The output layout rope_tail_bf16 writes (rope_tail_bf16.c:6): 0 keeps the input's {D, hpg, groups, T}, 1 is
// {D, hpg, T, groups}. Read off the validated views (alias_ok first): in place, the identical view, is 0, and when
// groups == T both fit, so the 'grouped' fact must decide. -1 after a refusal.
int32_t rope_tail_layout(Rule& r, const TensorArg& in, const TensorArg& out) {
    constexpr uint32_t kNoFact = UINT32_MAX;
    const auto&    a       = in.size;
    const auto&    b       = out.size;
    const bool     lead    = b[0] == a[0] && b[1] == a[1] && b[4] == a[4];
    const bool     same    = lead && b[2] == a[2] && b[3] == a[3];
    const bool     swapped = lead && a[2] > 1u && b[2] == a[3] && b[3] == a[2];
    const uint32_t fact    = r.fact_u32("grouped", kNoFact);
    if (!same && !swapped) {
        return no_layout(r, "rope_tail output view must be {head_dim, heads_per_group, groups, T} or "
                            "{head_dim, heads_per_group, T, groups}");
    }
    if (fact != kNoFact && fact > 1u) return no_layout(r, "rope_tail grouped fact must be 0 or 1");
    if (same_view(in, out)) {
        if (fact == 1u) return no_layout(r, "rope_tail in place writes the input layout: grouped=0 only");
        return 0;
    }
    if (same && swapped) {
        if (fact != kNoFact) return static_cast<int32_t>(fact);
        return no_layout(r, "rope_tail output layout is ambiguous (groups == T): set the grouped fact");
    }
    const int32_t derived = swapped ? 1 : 0;
    if (fact != kNoFact && static_cast<int32_t>(fact) != derived) {
        return no_layout(r, "rope_tail grouped fact contradicts the output view");
    }
    return derived;
}

// An OpRope node's rows are the input view's rows: head_dim values with 0 < rope_dim <= head_dim rotated at their
// end. True without an OpRope node (the attention node's query RoPE). False after a refusal.
bool rope_node_ok(Rule& r, const ge::OpRopePayload* rp, const TensorArg& in) {
    if (!rp || (rp->head_dim == in.size[0] && rp->rope_dim > 0u && rp->rope_dim <= rp->head_dim)) return true;
    return refuse(r, "rope_tail: the OpRope node rotates rope_dim " + std::to_string(rp->rope_dim) + " of head_dim " +
                         std::to_string(rp->head_dim) + ", the input view rows hold " + std::to_string(in.size[0]));
}

// kernels/src/rope_tail_bf16.c:2: input {head_dim, heads_per_group, groups, T} BF16; members (head, row, group).
// The output view fixes the layout (rope_tail_layout); a grouped fact may only confirm it. An OpRope node (the latent
// KV row, o's inverse rotation) fixes the direction and the rotated width; the attention node's query RoPE takes
// them from facts, default forward over 64.
void rule_rope_tail(Rule& r) {
    const TensorArg* in  = r.peek("input");
    const TensorArg* out = r.peek("output");
    if (!in) return r.fail("tensor 'input' needs a view ({head_dim, heads_per_group, groups, T})");
    if (!out) return r.fail("tensor 'output' needs a view (the input's dims, or T and groups swapped)");
    if (in->dtype != kBf16 || out->dtype != kBf16) return r.fail("rope_tail takes BF16 input and output views");
    const auto* rp = r.payload<ge::OpRopePayload>();
    if (!rope_node_ok(r, rp, *in) || !alias_ok(r, "rope_tail", *in, *out)) return;
    const int32_t grouped = rope_tail_layout(r, *in, *out);
    if (grouped < 0) return;
    r.view("input");
    r.t("positions", tensor_1d(0, kI32, r.in.rows));
    r.view("table");
    r.view("output");
    r.max_tensors(4u);
    i32_from_node(r, "inverse", rp != nullptr, rp && rp->inverse ? 1 : 0, 0);
    r.i32_fixed("grouped", grouped);
    i32_from_node(r, "rope_dim", rp != nullptr, rp ? static_cast<int32_t>(rp->rope_dim) : 0, 64);
    const uint32_t h  = std::max(1u, in->size[1]);
    const uint32_t nr = std::max(1u, r.in.rows);
    const uint32_t g  = std::max(1u, in->size[2]);
    uint32_t bh = 1u, br = 1u, bg = 1u;
    if (nr >= 24u) {
        bh = h;
        br = row_box(nr);
        bg = g;
    } else if (nr * g >= 24u) {
        bh = h;
        bg = ceil_div(g, std::max(1u, 24u / nr));
    } else {
        bh = ceil_div(h, std::max(1u, 24u / (nr * g)));
    }
    r.space({h, nr, g}, {bh, br, bg});
}

// fp8_fake_quant_b32_bf16.c:15 and banz_dsv4_fp4_fake_quant_bf16.c:19: BF16 input and output views of the same dims
// (in place on the same view only), 3 dims, width a multiple of 32. False after a refusal naming `kernel`.
bool fq_views_ok(Rule& r, const char* kernel, const TensorArg& in, const TensorArg* out) {
    const std::string k = kernel;
    if (!out) return refuse(r, "tensor 'output' needs a view (the input's dims, BF16)");
    if (in.dtype != kBf16 || out->dtype != kBf16) return refuse(r, k + " takes BF16 input and output views");
    if (in.size[0] == 0u || in.size[0] % 32u != 0u) return refuse(r, k + " needs a width that is a multiple of 32");
    if (in.size[3] > 1u || in.size[4] > 1u) return refuse(r, k + " takes 3 dims; fold the rest into d2");
    if (out->size != in.size) return refuse(r, k + " needs input and output views of the same dims");
    return alias_ok(r, kernel, in, *out);
}

// The OpActQuant node a launch serves carries the block (each rule checks its own) and the row width of the views.
// False after a refusal naming `kernel`.
bool fq_node_ok(Rule& r, const char* kernel, const ge::OpActQuantPayload* qp, const TensorArg& in) {
    if (!qp) return refuse(r, std::string(kernel) + " needs an OpActQuant node (the node carries the block)");
    if (in.size[0] != qp->width) {
        return refuse(r, std::string(kernel) + ": the input view width " + std::to_string(in.size[0]) +
                             " is not the node's width " + std::to_string(qp->width));
    }
    return true;
}

// Both fake quants: whole rows a member, {128-column chunks, d1, d2} with d2 in up to 24 boxes per d1 slice.
void fq_space(Rule& r, const TensorArg& in) {
    const uint32_t chunks = ceil_div(in.size[0], 128u);
    const uint32_t d1     = std::max(1u, in.size[1]);
    const uint32_t d2     = std::max(1u, in.size[2]);
    const uint32_t b1     = (d2 >= 24u) ? d1 : ((d1 > 24u) ? ceil_div(d1, std::max(1u, 24u / d2)) : 1u);
    r.space({chunks, d1, d2}, {chunks, b1, row_box(d2)});
}

// kernels/src/fp8_fake_quant_b32_bf16.c:1: act_quant(x, 32, "ue8m0") round trip of DeepSeek V4.1 1214 on an
// OpActQuant node (the latent KV row, model.py:708, and o before wo_a, model.py:785). Members take whole rows (every
// 128-column chunk), d2 in up to 24 boxes per d1 slice. The kernel computes ue8m0 scales only: a scale_fmt fact
// other than 0 is refused.
void rule_fp8_fake_quant_b32(Rule& r) {
    const TensorArg* in = r.peek("input");
    if (!in) return r.fail("tensor 'input' needs a view ({width, d1, d2} BF16)");
    constexpr const char* kName = "fp8_fake_quant_b32";
    const auto*           qp    = r.payload<ge::OpActQuantPayload>();
    if (!fq_views_ok(r, kName, *in, r.peek("output")) || !fq_node_ok(r, kName, qp, *in)) return;
    if (qp->block != 32u) {
        return r.fail("fp8_fake_quant_b32 serves act_quant block 32 only, the node asks for " +
                      std::to_string(qp->block));
    }
    if (r.fact_u32("scale_fmt", 0u) != 0u) {
        return r.fail("fp8_fake_quant_b32 computes ue8m0 scales only (scale_fmt 0); fp32 scales have no kernel");
    }
    r.view("input");
    r.view("output");
    r.max_tensors(2u);
    r.i32_fixed("scale_fmt", 0);
    fq_space(r, *in);
}

// kernels/src/banz_dsv4_fp4_fake_quant_bf16.c:1: fp4_act_quant(x, block, inplace=True) of DeepSeek V4.1 1214 on an
// OpActQuant node naming the kernel. The node's block picks the mode as model.py pairs them: 32 is the indexer's
// E8M0 mode 0 (model.py:546, :553), 16 the compressed latent's E4M3 mode 1 (model.py:761); other blocks are refused.
// Views and members as fp8_fake_quant_b32.
void rule_dsv4_fp4_fake_quant(Rule& r) {
    constexpr const char* kName = "banz_dsv4_fp4_fake_quant";
    const TensorArg*      in    = r.peek("input");
    if (!in) return r.fail("tensor 'input' needs a view ({width, d1, d2} BF16)");
    const auto* qp = r.payload<ge::OpActQuantPayload>();
    if (!fq_views_ok(r, kName, *in, r.peek("output")) || !fq_node_ok(r, kName, qp, *in)) return;
    if (qp->block != 32u && qp->block != 16u) {
        return r.fail("banz_dsv4_fp4_fake_quant serves block 32 (E8M0) or 16 (E4M3), the node asks for " +
                      std::to_string(qp->block));
    }
    r.view("input");
    r.view("output");
    r.i32_fixed("mode", qp->block == 32u ? 0 : 1);
    fq_space(r, *in);
}

} // namespace

void register_mixer_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["kda_recurrent"]           = rule_kda_recurrent;
    t["gdn_recurrent"]           = rule_gdn_recurrent;
    t["causal_conv1d_bf16"]      = rule_causal_conv1d;
    t["kda_prefill_causal_bf16"] = rule_kda_prefill;
    t["sigmoid_mul_bf16"]        = rule_sigmoid_mul;
    t["rope_tail_bf16"]          = rule_rope_tail;
    t["fp8_fake_quant_b32_bf16"] = rule_fp8_fake_quant_b32;
    t["banz_dsv4_fp4_fake_quant_bf16"] = rule_dsv4_fp4_fake_quant;
}

} // namespace banz::binders::detail

