// banz::binders op rules for attention, DSA, MoE, mHC, sampling, recurrent, Engram and diffusion kernels.
// Runner-launched kernels cite the hand-written launch they mirror; the others cite the kernel source.
#include "tpc_arg_bind_rule.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>

namespace banz::binders::detail {
namespace {

uint32_t hc_mult(const Rule& r) {
    const auto* p = r.payload<ge::OpMhcResidualPayload>();
    return p && p->hc_mult ? p->hc_mult : 4u;
}

int32_t kernel_mask_mode(ge::AttentionMaskMode m) noexcept {
    switch (m) {
        case ge::AttentionMaskMode::Sliding: return 1;
        case ge::AttentionMaskMode::TreeBitmask: return 2;
        case ge::AttentionMaskMode::DSASparse: return 3;
        default: return 0; // Causal; BlockDiffusion uses diff_block_size
    }
}

// The box the decode kernel stores (mla_dsa_attn_decode_bf16.c:272-282, :317-319): d_v columns, the launch's heads
// clipped by q's heads, and its rows clipped by the rows of q, the block table, seq_meta and (modes 2, 3) the mask.
struct DecodeBox {
    uint32_t width = 0u, heads = 0u, rows = 0u;
};

uint32_t dim_or(const TensorArg* t, size_t d, uint32_t fallback) {
    return t ? t->size[d] : fallback;
}

DecodeBox decode_box(Rule& r, int32_t mode, uint32_t v_width, uint32_t heads, uint32_t mb) {
    const TensorArg* q    = r.peek("q");
    uint32_t         rows = std::min({mb, dim_or(q, 2u, mb), dim_or(r.peek("block_tables"), 1u, mb),
                                      dim_or(r.peek("seq_meta"), 1u, mb)});
    if (mode == 2 || mode == 3) rows = std::min(rows, dim_or(r.peek("mask_or_indices"), 1u, mb));
    return {v_width, std::min(heads, dim_or(q, 1u, heads)), rows};
}

// False after refusing an explicit view of tensor `name` whose first dims cannot hold `want` (the stored box).
bool view_covers(Rule& r, const char* name, const TensorArg* t, std::initializer_list<uint32_t> want) {
    size_t d = 0;
    for (const uint32_t w : want) {
        if (t && t->size[d] < w) {
            r.fail(std::string("tensor '") + name + "' view dim " + std::to_string(d) + " holds " +
                   std::to_string(t->size[d]) + ", the kernel stores " + std::to_string(w) + ": it cannot cover them");
            return false;
        }
        ++d;
    }
    return true;
}

// The decode outputs (mla_dsa_attn_decode_bf16.c:1119-1172). Normalized, the kernel writes BF16 out {d_v, heads, rows};
// with emit_unnormalized it writes the FP32 accumulator, which only an executor-owned FP32 view can take. out_lse is
// FP32 {heads, rows} in both modes. An explicit view must cover the stored box. False after a refusal.
bool bind_decode_outputs(Rule& r, bool unnormalized, const DecodeBox& box, uint32_t heads, uint32_t mb) {
    const TensorArg* o   = r.peek("out");
    const TensorArg* lse = r.peek("out_lse");
    if (unnormalized && (!o || o->dtype != kF32)) {
        r.fail("tensor 'out' needs a view: FP32 {d_v, heads, rows}, emit_unnormalized=1 writes the FP32 accumulator");
        return false;
    }
    if (!unnormalized && o && o->dtype != kBf16) {
        r.fail("tensor 'out' must be BF16 when emit_unnormalized=0 (the kernel writes normalized BF16)");
        return false;
    }
    if (lse && lse->dtype != kF32) {
        r.fail("tensor 'out_lse' must be FP32 (the kernel writes the FP32 log-sum-exp, or l when unnormalized)");
        return false;
    }
    if (!view_covers(r, "out", o, {box.width, box.heads, box.rows}) ||
        !view_covers(r, "out_lse", lse, {box.heads, box.rows})) {
        return false;
    }
    r.t("out", tensor_3d(0, kBf16, box.width, heads, mb));
    r.t("out_lse", tensor_2d(0, kF32, heads, mb));
    return true;
}

// GLM MLA + DSA decode (banz_glm53_runner.cpp:21114), Qwen prefill attention (banz_qwen4_runner.cpp:18691).
// q is K-wide (d_qk); the output is V-wide (d_v) and its dtype follows the effective emit_unnormalized.
void rule_mla_dsa_attn_decode(Rule& r) {
    const auto* ap = r.payload<ge::OpAttentionPayload>();
    const TensorArg* kc = r.peek("k_cache");
    const TensorArg* vc = r.peek("v_cache");
    if (!ap) return r.fail("needs an OpAttention node");
    const uint32_t heads   = ap->num_q_heads_local, mb = r.in.seqs;
    const uint32_t width   = kc ? kc->size[0] : ap->head_dim;
    const uint32_t v_width = vc ? vc->size[0] : ap->head_dim;
    const int32_t  mode    = kernel_mask_mode(ap->mask_mode);
    const bool     unnorm  = r.fact_u32("emit_unnormalized", ap->emit_unnormalized ? 1u : 0u) != 0u;
    r.t("q", tensor_3d(0, kBf16, width, heads, mb));
    r.view("k_cache");
    r.view("v_cache");
    r.view("block_tables");
    r.t("seq_meta", tensor_2d(0, kI32, 4u, mb));
    r.t("mask_or_indices", tensor_2d(0, kI32, mode == 3 ? ap->sparse_topk : 4u, mb)); // a view sets width
    if (!bind_decode_outputs(r, unnorm, decode_box(r, mode, v_width, heads, mb), heads, mb)) return;
    r.f32("scale", 1.0f / std::sqrt(static_cast<float>(std::max(1u, ap->head_dim))));
    r.i32("mask_mode", mode);
    r.i32("sliding_window", static_cast<int32_t>(ap->sliding_window));
    r.i32("diff_block_size", static_cast<int32_t>(mode == 3 ? std::max(1u, ap->block_diffusion_size)
                                                            : ap->block_diffusion_size));
    r.i32("num_kv_heads", static_cast<int32_t>(std::max(1u, ap->num_kv_heads_local)));
    r.i32_fixed("emit_unnormalized", unnorm ? 1 : 0); // the output binding above follows the same value
    r.i32("flags", 0);
    r.f32("softcap", 0.0f);
    const bool quad = heads >= 4u && heads % 4u == 0u && uint64_t(mb) * (heads / 4u) >= 24u;
    r.space({heads, mb, 1u}, {quad ? 4u : 1u, 1u, 1u});
}

// False after refusing a win_cache view that cannot hold the ring the split reads: BF16 {>= head_dim, >= the list
// window rows, >= the local kv heads, >= 1 chat slot} (P8 INTERFACE.md section 3).
bool win_cache_fits(Rule& r, const TensorArg& w, const ge::OpAttentionPayload& ap) {
    const uint32_t heads = std::max(1u, ap.num_kv_heads_local);
    if (w.dtype == kBf16 && w.size[0] >= ap.head_dim && w.size[1] >= ap.list_window && w.size[2] >= heads &&
        w.size[3] >= 1u) {
        return true;
    }
    r.fail("tensor 'win_cache' must be a BF16 ring {>= " + std::to_string(ap.head_dim) + " values, >= " +
           std::to_string(ap.list_window) + " rows (the list window), >= " + std::to_string(heads) +
           " kv heads, >= 1 chat slot}, the view is {" + std::to_string(w.size[0]) + ", " + std::to_string(w.size[1]) +
           ", " + std::to_string(w.size[2]) + ", " + std::to_string(w.size[3]) + "}");
    return false;
}

// The sink kernel's read split (mla_dsa_attn_decode_bf16.c, MLA_ATTN_SINK; P8 INTERFACE.md section 1), tensors 9 and
// 10: a DSA mode 3 node with a list window W (OpAttentionPayload.list_window, model.py window_size) and a win_cache
// view reads its list entries below W from ring row p % R of the row's chat slot (row_slots, step.row_slots) and the
// rest through block_tables (the source's compressed blocks only); the SRF sliding_window carries W. Without the view,
// in mode 1 or with W = 0 the kernel reads neither tensor: win_cache binds as k_cache and the SRF stays the node's.
void bind_read_split(Rule& r, const ge::OpAttentionPayload& ap) {
    r.t("row_slots", tensor_1d(0, kI32, r.in.seqs));
    const TensorArg* win = r.peek("win_cache");
    if (kernel_mask_mode(ap.mask_mode) != 3 || ap.list_window == 0u || win == nullptr) {
        if (const TensorArg* kc = r.peek("k_cache")) r.t_fixed("win_cache", *kc);
        return;
    }
    if (!win_cache_fits(r, *win, ap)) return;
    r.t_fixed("win_cache", *win);
    r.i32_fixed("sliding_window", static_cast<int32_t>(ap.list_window));
}

// DeepSeek V4.1 1214 sparse attention with its per-head sink (kernels/src/mla_dsa_attn_decode_sink_bf16.c): the
// decode binding plus the layer's attn_sink weight, FP32 [local heads] (model.py:640), as tensor 8, and the read
// split's win_cache and row_slots as tensors 9 and 10 (bind_read_split).
void rule_mla_dsa_attn_decode_sink(Rule& r) {
    rule_mla_dsa_attn_decode(r);
    if (const auto* ap = r.payload<ge::OpAttentionPayload>()) {
        r.t("attn_sink", tensor_1d(0, kF32, ap->num_q_heads_local));
        bind_read_split(r, *ap);
    }
}

// GLM DSA indexer score tile (banz_glm53_runner.cpp:19578): one 2048-token tile per launch.
void rule_indexer_score(Rule& r) {
    const TensorArg* raw = r.peek("raw");
    const uint32_t   b   = r.in.seqs;
    if (!raw) return r.fail("tensor 'raw' needs a view ([tile, idx_heads, B] scores of one tile)");
    r.view("raw");
    r.t("weights", tensor_2d(0, kBf16, raw->size[1], b));
    r.t("limits", tensor_1d(0, kI32, b));
    r.view("scores");
    r.space2(ceil_div(raw->size[0], 128u), b);
}

// GLM DSA pool top-k (banz_glm53_runner.cpp:19588).
void rule_dsa_kpool_topk(Rule& r) {
    const auto*    ap   = r.payload<ge::OpAttentionPayload>();
    const uint32_t b    = r.in.seqs;
    const uint32_t topk = r.fact_u32("top_k", ap ? ap->sparse_topk : 0u);
    if (topk == 0u) return r.fail("top_k unknown (payload sparse_topk or a 'top_k' fact)");
    r.view("in_primary");
    r.t("limits", tensor_1d(0, kI32, b));
    r.t("out_primary", tensor_2d(0, kI32, topk, b));
    r.t("out_topk_scores", tensor_2d(0, kBf16, topk, b));
    r.i32("exec_mode", 1);
    r.i32("pool_mode", 0);
    r.i32_fixed("top_k", static_cast<int32_t>(topk));
    r.space2(b, 1u);
}

// GLM router (banz_glm53_runner.cpp:28625): sigmoid scoring, bias, renormalize, routed scale.
void rule_moe_router_topk(Rule& r) {
    const auto* mp = r.payload<ge::OpMoeDispatchPayload>();
    if (!mp) return r.fail("needs an OpMoeDispatch node");
    const uint32_t e = mp->n_routed_experts, k = mp->top_k, t = r.in.rows;
    r.t("logits", tensor_2d(0, kBf16, e, t));
    r.t("correction_bias", tensor_1d(0, kF32, e));
    r.t("topk_ids", tensor_2d(0, kI32, k, t));
    r.t("topk_weights", tensor_2d(0, kF32, k, t));
    r.t("expert_hist", tensor_1d(0, kI32, e));
    r.i32("top_k", static_cast<int32_t>(k));
    r.i32("scoring_mode", 1);
    r.i32("renormalize", 1);
    r.i32("has_bias", 1);
    r.f32("routed_scale", 1.0f);
    r.i32("exec_mode", 0);
    r.i32("n_group", 1);
    r.i32("topk_group", 1);
    r.space({t, 1u, 1u}, {row_box(t), 1u, 1u});
}

// MXFP4 expert unpack into SRAM (kernels/src/banz_mxfp4_weight_unpack_sram.c:35): K/256 tiles x N cols.
void rule_mxfp4_unpack(Rule& r) {
    uint32_t k = 0u, n = 0u;
    weight_kn_for(r, "out_sram_bf16", k, n);
    if (k == 0u || n == 0u || k % 256u) return r.fail("weight K x N unknown or K not a multiple of 256");
    r.t("in_packed_w", tensor_2d(0, kU8, k / 2u, n));
    r.t("in_scales", tensor_2d(0, kU8, k / 32u, n));
    r.t("out_sram_bf16", tensor_2d(0, kBf16, k, n));
    r.i32("num_tiles_k", static_cast<int32_t>(k / 256u));
    r.i32("num_cols_n", static_cast<int32_t>(n));
    r.i32("mode", 0);
    r.f32("global_scale", 1.0f);
    // Keep the full K-tile span inside each TPC box so banz_mxfp4_weight_unpack_sram stays on its
    // 16-tile pipelined / 4-tile vectorized hot loops in a single 24-TPC wave instead of splitting K.
    const uint32_t tk = k / 256u;
    const uint32_t b1 = std::max(1u, (n + 23u) / 24u);
    r.space({tk, n, 1u}, {tk, b1, 1u});
}

// GLM mHC Sinkhorn (banz_glm53_runner.cpp:17775): 64 tokens per member.
void rule_mhc_sinkhorn(Rule& r) {
    const auto* mp = r.payload<ge::OpMhcResidualPayload>();
    const uint32_t hc = hc_mult(r), t = r.in.rows, mix = hc * (hc + 2u);
    r.t("mixes_t", tensor_2d(0, kF32, t, mix));
    r.t("ms", tensor_1d(0, kF32, t));
    r.t("scale", tensor_1d(0, kF32, 3u));
    r.t("base", tensor_1d(0, kF32, mix));
    r.t("pre_t", tensor_2d(0, kF32, t, hc));
    r.t("post_t", tensor_2d(0, kF32, t, hc));
    r.t("comb_t", tensor_2d(0, kF32, t, hc * hc));
    r.f32("rms_eps", 1e-5f);
    r.f32("hc_pre_eps", 1e-6f);
    r.f32("hc_sinkhorn_eps", 1e-6f);
    r.f32("post_mult", 2.0f);
    r.i32("sinkhorn_iters", static_cast<int32_t>(mp ? mp->sinkhorn_iters : 20u));
    r.space({ceil_div(t, 64u), 1u, 1u});
}

// GLM mHC collapse (banz_glm53_runner.cpp:26551).
void rule_mhc_collapse(Rule& r) {
    const uint32_t hc = hc_mult(r), h = r.in.hidden, t = r.in.rows;
    r.t("x", tensor_3d(0, kBf16, h, hc, t));
    r.t("pre_t", tensor_2d(0, kF32, t, hc));
    r.t("y", tensor_2d(0, kBf16, h, t));
    r.space2(ceil_div(h, 128u), t);
}

// GLM mHC pre-collapse mode 1 (banz_glm53_runner.cpp:25789) and post scatter mode 0 (:25863).
void rule_mhc_ms_post(Rule& r) {
    const uint32_t hc = hc_mult(r), h = r.in.hidden, t = r.in.rows;
    const int32_t  mode = static_cast<int32_t>(r.fact_u32("mode", r.op_name_has("collapse") ? 1u : 0u));
    r.t("x_streams", tensor_3d(0, kBf16, h, hc, t));
    r.t("h_sub", tensor_2d(0, kBf16, h, t));
    r.t("h_res", tensor_2d(0, kF32, t, hc * hc));
    r.t("h_vec", tensor_2d(0, kF32, t, hc));
    r.t("y_streams", tensor_3d(0, kBf16, h, hc, t));
    if (mode == 3) {
        r.t("ms_out", tensor_1d(0, kF32, t));
    } else {
        r.max_tensors(5u);
    }
    r.i32_fixed("mode", mode);
    r.i32("also_mix_streams", 0);
    r.space2(ceil_div(h, 128u), t);
}

} // namespace

void register_attention_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["mla_dsa_attn_decode_bf16"]      = rule_mla_dsa_attn_decode;
    t["mla_dsa_attn_decode_sink_bf16"] = rule_mla_dsa_attn_decode_sink;
    t["indexer_score_bf16"]            = rule_indexer_score;
    t["dsa_kpool_topk_bf16"]           = rule_dsa_kpool_topk;
    t["moe_router_topk_bf16"]          = rule_moe_router_topk;
    t["banz_mxfp4_weight_unpack_sram"] = rule_mxfp4_unpack;
    t["mhc_sinkhorn_f32"]              = rule_mhc_sinkhorn;
    t["mhc_collapse_bf16"]             = rule_mhc_collapse;
    t["mhc_ms_post_bf16"]              = rule_mhc_ms_post;
}

} // namespace banz::binders::detail
