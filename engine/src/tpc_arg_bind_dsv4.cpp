// banz::binders op rules for the DeepSeek V4.1 kernels (kernels/src/banz_dsv4*_*.c). SRF defaults are the 1214
// config.json values; a tensor-table fact of the same SRF name replaces them (the generated layout checks names).
// Widths the SRFs do not carry come from executor views, else from OpBindInput. Every tensor binds through
// checked(): Rule::t passes a view through as given, so a view of another dtype or shape would bind silently.
#include "tpc_arg_bind_rule.hpp"

#include "banz/dsv41_kv_quant.hpp"

#include <cmath>
#include <cstddef>
#include <string>

namespace banz::binders::detail {
namespace {

constexpr uint32_t kSharedInter1214 = 2304u;      // config.json moe_inter_dim: one whole shared expert per rank
constexpr uint64_t kExactIdLimit    = 1ull << 24;  // ids ride in FP32 lanes, exact below 2^24

// Size `dim` of the named view when the executor gave one, else the default.
uint32_t view_dim(const Rule& r, const char* view, std::size_t dim, uint32_t def) {
    const TensorArg* v = r.peek(view);
    return v ? v->size[dim] : def;
}

const char* dtype_name(ge::TpcTensorDataType dt) {
    if (dt == kBf16) return "BF16";
    if (dt == kF32) return "F32";
    return dt == kI32 ? "I32" : "another dtype";
}

std::string shape_text(const TensorArg& t) {
    std::size_t n = t.size.size();
    while (n > 1u && t.size[n - 1u] == 1u) --n;
    std::string s = std::string(dtype_name(t.dtype)) + " [";
    for (std::size_t i = 0; i < n; ++i) s += (i ? ", " : "") + std::to_string(t.size[i]);
    return s + "]";
}

// The canonical descriptor at the table's VA, or the executor's view when its dtype and sizes equal it.
void checked(Rule& r, const char* name, const TensorArg& canon) {
    const TensorArg* v = r.peek(name);
    if (v != nullptr && !(v->dtype == canon.dtype && v->size == canon.size)) {
        return r.fail(std::string("view '") + name + "' is " + shape_text(*v) + "; the kernel needs " +
                      shape_text(canon));
    }
    r.t(name, canon);
}

void row_space(Rule& r, uint32_t rows) {
    r.space({rows, 1u, 1u}, {row_box(rows), 1u, 1u});
}

// banz_dsv4_swiglu_q32_bf16.c: one member per 128-value chunk of a row, {ceil(I/128), R}. Routed launches take I
// from the 'out' view or the MoE payload (and the two must agree). The shared expert (use_weight 0, route_w unread)
// is whole on every rank in model.py, so it binds only from an 'out' view of the replicated 1214 width.
// Rows per token of a routed launch: every local expert of this rank under dense local dispatch (the payload's
// dense_local_rows, banz_dsv4_moe_slots_f32), else one.
uint32_t dense_rows_per_token(const ge::OpMoeDispatchPayload* moe) {
    return (moe != nullptr && moe->dense_local_rows) ? moe->n_local_experts : 1u;
}

void rule_dsv4_swiglu_q32(Rule& r) {
    const bool shared = r.fact_u32("use_weight", 1u) == 0u;
    const auto* moe = r.payload<ge::OpMoeDispatchPayload>();
    const uint32_t inter = view_dim(r, "out", 0, (!shared && moe) ? moe->moe_inter_local : 0u);
    const uint32_t t     = r.in.rows * (shared ? 1u : dense_rows_per_token(moe));
    if (shared && inter != kSharedInter1214) {
        return r.fail("the shared expert (use_weight 0) binds from an 'out' view of the replicated width 2304 "
                      "(1214 moe_inter_dim), got " + std::to_string(inter));
    }
    if (!shared && moe && inter != moe->moe_inter_local) {
        return r.fail("routed SwiGLU 'out' width " + std::to_string(inter) + " differs from the MoE payload's " +
                      std::to_string(moe->moe_inter_local));
    }
    if (inter == 0u || inter % 32u != 0u)
        return r.fail("SwiGLU width unknown or not a multiple of 32 (give an 'out' view or a MoE payload)");
    checked(r, "gate_up", tensor_2d(0, kBf16, 2u * inter, t));
    checked(r, "route_w", tensor_1d(0, kF32, t));
    checked(r, "out", tensor_2d(0, kBf16, inter, t));
    r.f32("limit", 10.0f);
    r.i32("use_weight", 1);
    const uint32_t g0 = ceil_div(inter, 128u);
    const uint32_t d1 = std::min(t, 24u);
    const uint32_t d0 = std::max(1u, 24u / std::max(1u, d1));
    r.space({g0, t, 1u}, {ceil_div(g0, d0), ceil_div(t, std::max(1u, d1)), 1u});
}

// banz_dsv4_hc_norm_q32_bf16.c: one member per row. flags: bit 0 hc_pre over 4 copies (x [D, 4, R]),
// bit 1 writes out, bit 2 writes out_q.
// The norm width: a 'weight' view, else a norm payload's width (q_norm, kv_norm), else the model hidden size.
void rule_dsv4_hc_norm_q32(Rule& r) {
    const auto*    np  = r.payload<ge::OpNormPayload>();
    const uint32_t dim = view_dim(r, "weight", 0, (np && np->hidden_size) ? np->hidden_size : r.in.hidden);
    const uint32_t t   = r.in.rows;
    const uint32_t flags = r.fact_u32("flags", 7u);
    if (dim == 0u || dim % 128u != 0u)
        return r.fail("norm width unknown or not a multiple of 128 (give a 'weight' view or OpBindInput::hidden)");
    if ((flags & ~7u) != 0u || (flags & 6u) == 0u)
        return r.fail("flags must be 2..7: bit 1 (out) or bit 2 (out_q) set, bit 0 for the 4-copy hc_pre only");
    checked(r, "x", (flags & 1u) ? tensor_3d(0, kBf16, dim, 4u, t) : tensor_2d(0, kBf16, dim, t));
    checked(r, "pre", tensor_2d(0, kF32, t, 4u));  // pre_t of mhc_sinkhorn_f32, token fastest
    checked(r, "weight", tensor_1d(0, kBf16, dim));
    checked(r, "out", tensor_2d(0, kBf16, dim, t));
    checked(r, "out_q", tensor_2d(0, kBf16, dim, t));
    r.f32("eps", 1e-20f);
    r.i32_fixed("flags", static_cast<int32_t>(flags));
    r.max_tensors(5u);
    r.max_scalars(2u);
    row_space(r, t);
}

// banz_dsv4_router_f32.c: one member per row; FP32 logits [E, N], E <= 512, top_k <= min(16, E).
void rule_dsv4_router_f32(Rule& r) {
    const auto*    moe     = r.payload<ge::OpMoeDispatchPayload>();
    const uint32_t experts = view_dim(r, "logits", 0, moe ? moe->n_routed_experts : 384u);
    const uint32_t k = r.fact_u32("top_k", moe ? moe->top_k : 6u), t = r.in.rows;
    if (experts == 0u || experts > 512u || k == 0u || k > 16u || k > experts) {
        return r.fail("router needs 1..512 experts (a 'logits' view) and top_k 1..min(16, experts), got " +
                      std::to_string(experts) + " experts and top_k " + std::to_string(k));
    }
    checked(r, "logits", tensor_2d(0, kF32, experts, t));
    checked(r, "bias", tensor_1d(0, kF32, experts));
    checked(r, "bias_vl", tensor_1d(0, kF32, experts));
    checked(r, "is_image", tensor_1d(0, kI32, t));
    checked(r, "topk_ids", tensor_2d(0, kI32, k, t));
    checked(r, "topk_w", tensor_2d(0, kF32, k, t));
    r.i32_fixed("top_k", static_cast<int32_t>(k));
    r.f32("inv_temp", 1.0f);
    r.f32("route_scale", 1.5f);
    r.i32("use_vl", 1);
    r.i32("renorm", 1);
    row_space(r, t);
}

// banz_dsv4_engram_gate_bf16.c: one member per (hc copy, token), {C, T}.
void rule_dsv4_engram_gate(Rule& r) {
    const uint32_t dim = r.in.hidden, copies = view_dim(r, "x", 1, 4u), t = r.in.rows;
    if (dim == 0u || dim % 128u != 0u || copies == 0u)
        return r.fail("engram needs OpBindInput::hidden on the 128 grid and an 'x' view with at least one copy");
    checked(r, "x", tensor_3d(0, kBf16, dim, copies, t));
    checked(r, "kv", tensor_2d(0, kBf16, dim * (copies + 1u), t));
    checked(r, "qk_w", tensor_2d(0, kF32, dim, copies));
    checked(r, "mask", tensor_1d(0, kI32, t));
    checked(r, "out", tensor_3d(0, kBf16, dim, copies, t));
    r.f32("eps", 1e-20f);
    r.f32_fixed("inv_sqrt_d", static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim))));
    r.f32("clamp", 1e-6f);
    r.i32("use_mask", 1);
    r.space2_1wave(copies, t);
}

// banz_dsv4_moe_combine_f32.c: {ceil(D/128), N}. route_out is the expert GEMM output, a BF16 view [D, rows] whose
// row count the executor owns; mode 1 (after the FP32 all-reduce) leaves it and the slot tables unread.
// route_out is a BF16 [D, rows] view, or under dense local dispatch the dense [D, T x local experts] rows.
void rule_dsv4_moe_combine(Rule& r) {
    const auto*    moe = r.payload<ge::OpMoeDispatchPayload>();
    const uint32_t dim = r.in.hidden, k = r.fact_u32("top_k", moe ? moe->top_k : 6u), t = r.in.rows;
    if (dim == 0u || dim % 64u != 0u || k == 0u || k > 16u)
        return r.fail("combine needs OpBindInput::hidden on the 64 grid and top_k 1..16");
    const TensorArg* ro = r.peek("route_out");
    if (ro && (ro->dtype != kBf16 || ro->size[0] != dim)) {
        return r.fail("combine 'route_out' is " + shape_text(*ro) + "; it must be BF16 [" + std::to_string(dim) +
                      ", rows]");
    }
    const uint32_t dense = dense_rows_per_token(moe);
    if (ro == nullptr && dense > 1u) {
        r.t("route_out", tensor_2d(0, kBf16, dim, t * dense));
    } else {
        r.view("route_out");
    }
    checked(r, "slot_row", tensor_2d(0, kI32, k, t));
    checked(r, "slot_eid", tensor_2d(0, kI32, k, t));
    checked(r, "y", tensor_2d(0, kF32, dim, t));
    checked(r, "shared", tensor_2d(0, kBf16, dim, t));
    checked(r, "out", tensor_2d(0, kBf16, dim, t));
    const int32_t mode = static_cast<int32_t>(r.fact_u32("mode", 0u));
    if ((mode & 16) != 0) {
        checked(r, "rx0", tensor_2d(0, kF32, dim, t));
        checked(r, "rx1", tensor_2d(0, kF32, dim, t));
        checked(r, "rx2", tensor_2d(0, kF32, dim, t));
    } else {
        r.max_tensors(6u);
    }
    r.i32("mode", 0);
    r.i32_fixed("top_k", static_cast<int32_t>(k));
    const uint32_t g0 = ceil_div(dim, 128u);
    const uint32_t d1 = std::min(t, 24u);
    const uint32_t d0 = std::max(1u, 24u / std::max(1u, d1));
    r.space({g0, t, 1u}, {ceil_div(g0, d0), ceil_div(t, std::max(1u, d1)), 1u});
}

// Slots of the three partial buffers: the first of their views, else `parts` (a rank-local buffer).
uint32_t partial_slots(const Rule& r, uint32_t parts, bool& any_view) {
    for (const char* name : {"maxima", "indices", "nan_idx"}) {
        if (const TensorArg* v = r.peek(name)) {
            any_view = true;
            return v->size[1];
        }
    }
    any_view = false;
    return parts;
}

// banz_dsv4_argmax_part_f32.c: {P, R}; partials land at slots part_offset .. part_offset + P - 1 of [1, PT, R]
// buffers that argmax_finish_i32 merges (PT = 4 P after the TP4 all-gather, given as views; checked below).
void rule_dsv4_argmax_part(Rule& r) {
    const uint32_t vocab = view_dim(r, "logits", 0, r.in.vocab), rows = r.in.rows, parts = r.fact_u32("parts", 24u);
    const auto part_offset  = static_cast<int32_t>(r.fact_u32("part_offset", 0u));
    const auto vocab_offset = static_cast<int32_t>(r.fact_u32("vocab_offset", 0u));
    bool views = false;
    const uint32_t slots = partial_slots(r, parts, views);
    if (vocab == 0u || parts == 0u || parts > vocab)
        return r.fail("argmax needs a vocab shard (a 'logits' view or OpBindInput::vocab) and 1..vocab parts");
    if (part_offset < 0 || vocab_offset < 0) return r.fail("argmax part_offset and vocab_offset must be >= 0");
    if (static_cast<uint64_t>(vocab_offset) + vocab > kExactIdLimit)
        return r.fail("argmax ids end at vocab_offset + vocab, which must stay <= 2^24 (exact in FP32 lanes)");
    if (part_offset > 0 && !views)
        return r.fail("a rank part_offset needs 'maxima', 'indices' and 'nan_idx' views of the gathered buffer");
    if (static_cast<uint64_t>(part_offset) + parts > slots) {
        return r.fail("argmax part_offset " + std::to_string(part_offset) + " + parts " + std::to_string(parts) +
                      " exceeds the " + std::to_string(slots) + " slots of the partial buffers");
    }
    checked(r, "logits", tensor_2d(0, kF32, vocab, rows));
    checked(r, "maxima", tensor_3d(0, kF32, 1u, slots, rows));
    checked(r, "indices", tensor_3d(0, kI32, 1u, slots, rows));
    checked(r, "nan_idx", tensor_3d(0, kI32, 1u, slots, rows));
    r.i32_fixed("parts", static_cast<int32_t>(parts));
    r.i32_fixed("part_offset", part_offset);
    r.i32_fixed("vocab_offset", vocab_offset);
    r.space2(parts, rows);
}

// model.py Block.hc_mixes before its rsqrt: x is the flat stream of hc_mult copies, fn the FP32 hc_fn rows.
void rule_dsv4_hc_mixes(Rule& r) {
    const auto*    mhc   = r.payload<ge::OpMhcResidualPayload>();
    const uint32_t hc    = mhc ? mhc->hc_mult : 4u, t = r.in.rows;
    const uint32_t width = hc * r.in.hidden, mixes = (2u + hc) * hc;
    if (width == 0u || width % 128u != 0u || mixes % 8u != 0u) {
        return r.fail("hc mixes need OpBindInput::hidden with hc_mult x hidden on the 128 grid and (2 + hc_mult) x "
                      "hc_mult mixes on the 8 grid");
    }
    checked(r, "x", tensor_2d(0, kBf16, width, t));
    checked(r, "fn", tensor_2d(0, kF32, width, mixes));
    checked(r, "mixes", tensor_2d(0, kF32, t, mixes));
    checked(r, "ms", tensor_1d(0, kF32, t));
    if (t < 8u) {
        r.i32("flags", 3);
        r.space2_1wave(mixes, t);
    } else {
        r.i32("flags", 1);
        r.space2_1wave(mixes / 8u, t);
    }
}

// log2 of the expert parallel world when it is 1, 2, 4 or 8 ranks that own every expert e as e % world; else -1.
int slots_shift(const ge::OpMoeDispatchPayload& m) {
    if (m.n_local_experts == 0u || m.n_routed_experts % m.n_local_experts != 0u) return -1;
    const uint32_t world = m.n_routed_experts / m.n_local_experts;
    for (int s = 0; s <= 3; ++s) {
        if (world == (1u << s) && m.ep_rank < world) return s;
    }
    return -1;
}

// banz_dsv4_moe_slots_f32 writes route_w in 64 lane chunks up to this many local experts: 96 on an EP4 rank, all 384
// on a TP-sharded one (one owner world, ep_shift 0, local expert l is expert l).
constexpr uint32_t kMoeSlotsMaxLocal = 384u;

// This rank's dense local route weights and combine slot rows (banz_dsv4_moe_slots_f32).
void rule_dsv4_moe_slots(Rule& r) {
    const auto*    moe   = r.payload<ge::OpMoeDispatchPayload>();
    const int      shift = moe ? slots_shift(*moe) : -1;
    const uint32_t k = moe ? moe->top_k : 0u, local = moe ? moe->n_local_experts : 0u, t = r.in.rows;
    if (shift < 0 || k == 0u || k > 16u || local > kMoeSlotsMaxLocal) {
        return r.fail("moe slots need a MoE payload with top_k 1..16, at most " + std::to_string(kMoeSlotsMaxLocal) +
                      " local experts (got " + std::to_string(local) + "), and 1, 2, 4 or 8 ranks that own expert e "
                      "as e % world");
    }
    checked(r, "topk_ids", tensor_2d(0, kI32, k, t));
    checked(r, "topk_w", tensor_2d(0, kF32, k, t));
    checked(r, "route_w", tensor_2d(0, kF32, local, t));
    checked(r, "slot_row", tensor_2d(0, kI32, k, t));
    r.i32_fixed("top_k", static_cast<int32_t>(k));
    r.i32_fixed("ep_rank", static_cast<int32_t>(moe->ep_rank));
    r.i32_fixed("ep_shift", shift);
    row_space(r, t);
}

// The compressor pool's sizes: width and ratio from its node, ring rows and chat slots from its kv_state view.
struct PoolDims {
    uint32_t width = 0u, ratio = 0u, ring = 0u, slots = 0u;
};

// `d` from the launch's node and views; the refusal, else empty.
std::string csa_pool_dims(const Rule& r, PoolDims& d) {
    const auto*      cp = r.payload<ge::OpCompressorPayload>();
    const TensorArg* ks = r.peek("kv_state");
    if (cp == nullptr) return "the compressor pool binds OpCompressor nodes only (the node carries the ratio)";
    if (ks == nullptr) return "tensor 'kv_state' needs a view (F32 [W, S, 1, C] compressor tails)";
    d = PoolDims{cp->width, cp->ratio, ks->size[1], ks->size[3]};
    if (d.width == 0u || d.width % 128u != 0u) {
        return "compressor width " + std::to_string(d.width) + " is not a positive multiple of 128";
    }
    if (d.ratio < 2u || d.ratio > 8u || d.ratio > d.ring || d.slots == 0u) {
        return "compressor ratio " + std::to_string(d.ratio) + " must be 2 to 8 and at most the tails' " +
               std::to_string(d.ring) + " ring rows, over at least one chat slot";
    }
    return {};
}

// banz_dsv41_csa_pool_f32.c: the pool of an OpCompressor node, a member per 128-value chunk of a row ({W / 128, R}).
// kv and score are the FP32 GEMM rows, positions and row_slots one I32 per row, the tails kv_state and score_state
// the KV provider's F32 [W, S, 1, C] views (S ring rows of C chat slots), out the BF16 pooled rows. Refused: a width
// off the 128 grid, a ratio outside 2 to 8 or above S, any shape that is not the node's, another node.
void rule_dsv41_csa_pool(Rule& r) {
    PoolDims          d;
    const std::string why = csa_pool_dims(r, d);
    if (!why.empty()) return r.fail(why);
    const uint32_t t = r.in.rows;
    checked(r, "kv", tensor_2d(0, kF32, d.width, t));
    checked(r, "score", tensor_2d(0, kF32, d.width, t));
    checked(r, "positions", tensor_1d(0, kI32, t));
    checked(r, "row_slots", tensor_1d(0, kI32, t));
    checked(r, "kv_state", tensor_4d(0, kF32, d.width, d.ring, 1u, d.slots));
    checked(r, "score_state", tensor_4d(0, kF32, d.width, d.ring, 1u, d.slots));
    checked(r, "out", tensor_2d(0, kBf16, d.width, t));
    r.i32_fixed("ratio", static_cast<int32_t>(d.ratio));
    r.space2_1wave(d.width / 128u, t);
}

// The KV write's sizes: width, mode and ratio from its node; rows a ring or block and chat slots or blocks from dst.
// `fp4`: the compressed rows go into FP4 pages (dsv41_kv_quant.hpp), dst U8 [256, lines, 1, pages].
struct KvWriteDims {
    uint32_t width = 0u, mode = 0u, ratio = 0u, rows = 0u, blocks = 0u;
    bool     fp4 = false;
};

// The ring (mode 0) must hold the window; a compressed block (mode 1) holds 128 / ratio rows, a ratio of 1, 2, 4 or
// 8 (B12's token blocks). The refusal, else empty.
std::string kv_write_rows(const KvWriteDims& d, uint32_t window) {
    if (d.mode == 0u) {
        if (d.rows >= window) return {};
        return "the window ring view holds " + std::to_string(d.rows) + " rows, fewer than the window " +
               std::to_string(window);
    }
    if (d.mode != 1u) {
        return "KV write mode " + std::to_string(d.mode) + " is not 0 (window ring) or 1 (compressed rows)";
    }
    const bool ratio_ok = d.ratio >= 1u && d.ratio <= 8u && ge::kDsv41KvBlockTokens % d.ratio == 0u;
    if (ratio_ok && d.rows == ge::kDsv41KvBlockTokens / d.ratio) return {};
    return "compressed rows at ratio " + std::to_string(d.ratio) + " need a ratio of 1, 2, 4 or 8 and blocks of " +
           "128 / ratio rows (B12's token blocks); the dst view's blocks hold " + std::to_string(d.rows);
}

// `d` from the launch's node and dst view; the refusal, else empty.
std::string kv_write_dims(const Rule& r, KvWriteDims& d) {
    const auto*      kp  = r.payload<ge::OpKvWritePayload>();
    const TensorArg* dst = r.peek("dst");
    if (kp == nullptr) return "the KV write binds OpKvWrite nodes only (the node carries the mode and ratio)";
    if (dst == nullptr) return "tensor 'dst' needs a view (BF16 [W, B, 1, N]: the window ring or compressed blocks)";
    d = KvWriteDims{kp->width, kp->mode, kp->ratio, dst->size[1], dst->size[3]};
    if (d.width == 0u || d.width % 128u != 0u) {
        return "KV write width " + std::to_string(d.width) + " is not a positive multiple of 128";
    }
    d.fp4 = d.mode == 1u && dst->dtype == kU8 && (d.width == 512u || d.width == 128u);
    if (d.fp4) d.rows = d.width == 512u ? dsv41::kvq_latent_rows(d.rows) : dsv41::kvq_key_rows(d.rows);
    const uint32_t dim0 = d.fp4 ? dsv41::kKvqLine : d.width;
    if ((dst->dtype != kBf16 && !d.fp4) || dst->size[0] != dim0 || dst->size[2] != 1u || d.rows == 0u ||
        d.blocks == 0u) {
        return "view 'dst' is " + shape_text(*dst) + "; the kernel needs BF16 [" + std::to_string(d.width) +
               ", B, 1, N]";
    }
    return kv_write_rows(d, kp->window);
}

// Mode 1 reads each row's block table, the provider's I32 [max_blocks, at least R] view; mode 0 reads none, so its
// table binds unread as one entry a row.
void kv_write_table(Rule& r, const KvWriteDims& d, uint32_t t) {
    if (d.mode == 0u) return checked(r, "block_tables", tensor_2d(0, kI32, 1u, t));
    const TensorArg* bt = r.peek("block_tables");
    if (bt == nullptr) return r.fail("tensor 'block_tables' needs a view (I32 [max_blocks, rows] block table a row)");
    if (bt->dtype != kI32 || bt->size[0] == 0u || bt->size[1] < t) {
        return r.fail("view 'block_tables' is " + shape_text(*bt) +
                      "; the kernel needs I32 [max_blocks >= 1, rows >= " + std::to_string(t) + "]");
    }
    r.view("block_tables");
}

// banz_dsv41_kv_write_bf16.c: the KV write of an OpKvWrite node, a member per 128-value chunk of a row ({W / 128, R}).
// src the step's BF16 rows, positions and row_slots one I32 per row, dst the provider's BF16 [W, B, 1, N] view: the
// window ring (mode 0: B ring rows, at least the window; N chat slots) or the compressed blocks (mode 1: B = 128 /
// ratio rows a block, N blocks) with each row's block table. Refused: another node, a width off the 128 grid, a dst of
// another width or dim 2, a ring below the window, a ratio or block size off B12's token blocks, a short table.
void rule_dsv41_kv_write(Rule& r) {
    KvWriteDims       d;
    const std::string why = kv_write_dims(r, d);
    if (!why.empty()) return r.fail(why);
    const uint32_t t = r.in.rows;
    checked(r, "src", tensor_2d(0, kBf16, d.width, t));
    checked(r, "positions", tensor_1d(0, kI32, t));
    checked(r, "row_slots", tensor_1d(0, kI32, t));
    kv_write_table(r, d, t);
    r.view("dst");
    r.i32_fixed("mode", static_cast<int32_t>(d.mode));
    r.i32_fixed("ratio", static_cast<int32_t>(d.ratio));
    r.space2_1wave(d.fp4 ? 1u : d.width / 128u, t);  // an FP4 row packs whole
}

} // namespace

void register_dsv4_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["banz_dsv41_csa_pool_f32"]    = rule_dsv41_csa_pool;
    t["banz_dsv41_kv_write_bf16"]   = rule_dsv41_kv_write;
    t["banz_dsv4_hc_mixes_f32"]     = rule_dsv4_hc_mixes;
    t["banz_dsv4_moe_slots_f32"]    = rule_dsv4_moe_slots;
    t["banz_dsv4_swiglu_q32_bf16"]  = rule_dsv4_swiglu_q32;
    t["banz_dsv4_hc_norm_q32_bf16"] = rule_dsv4_hc_norm_q32;
    t["banz_dsv4_router_f32"]       = rule_dsv4_router_f32;
    t["banz_dsv4_engram_gate_bf16"] = rule_dsv4_engram_gate;
    t["banz_dsv4_moe_combine_f32"]  = rule_dsv4_moe_combine;
    t["banz_dsv4_argmax_part_f32"]  = rule_dsv4_argmax_part;
}

} // namespace banz::binders::detail
