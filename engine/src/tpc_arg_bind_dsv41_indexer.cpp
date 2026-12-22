// banz::binders op rules for the DeepSeek V4.1 1214 indexer kernels (P9 INTERFACE.md section 1): K1
// banz_dsv41_idx_score_bf16, K2 banz_dsv41_idx_select_bf16, K3 banz_dsv41_idx_emit_i32. Every launch binds an
// OpIndexer node, whose payload carries the score slots S, the heads, the ratio and the selection; plan buffers bind
// as dense descriptors of the kernel's shape, the provider's pools, lists and candidate blocks as checked views.
#include "tpc_arg_bind_rule.hpp"

#include "banz/dsv41_kv_quant.hpp"

#include <string>

namespace banz::binders::detail {
namespace {

std::string dims_text(const TensorArg& t) {
    std::string s = t.dtype == kBf16 ? "BF16 [" : (t.dtype == kI32 ? "I32 [" : "another dtype [");
    for (size_t i = 0; i < t.size.size(); ++i) s += (i ? ", " : "") + std::to_string(t.size[i]);
    return s + "]";
}

// The canonical descriptor at the table's VA, or the plan's view when its dtype and sizes equal it.
void dense(Rule& r, const char* name, const TensorArg& canon) {
    const TensorArg* v = r.peek(name);
    if (v != nullptr && !(v->dtype == canon.dtype && v->size == canon.size)) {
        return r.fail(std::string("view '") + name + "' is " + dims_text(*v) + "; the kernel needs " + dims_text(canon));
    }
    r.t(name, canon);
}

// A provider view of `dtype` with dim 0 at least `dim0` (exactly, when `exact`) and dim 1 at least `rows`.
void provided(Rule& r, const char* name, ge::TpcTensorDataType dtype, uint32_t dim0, bool exact, uint32_t rows) {
    const TensorArg* v = r.peek(name);
    if (v == nullptr) return r.fail(std::string("tensor '") + name + "' needs a view (the provider owns its layout)");
    const bool dim0_ok = exact ? v->size[0] == dim0 : v->size[0] >= dim0;
    if (v->dtype != dtype || !dim0_ok || v->size[1] < rows) {
        return r.fail(std::string("view '") + name + "' is " + dims_text(*v) + "; the kernel needs " +
                      (dtype == kI32 ? "I32 [" : "BF16 [") + (exact ? "" : ">= ") + std::to_string(dim0) +
                      ", rows >= " + std::to_string(rows) + "]");
    }
    r.view(name);
}

// The node's payload when it is an indexer node of a 128 slot grid and 1 to 32 heads of 128; else the refusal.
const ge::OpIndexerPayload* indexer(Rule& r) {
    const auto* ip = r.payload<ge::OpIndexerPayload>();
    if (ip == nullptr) {
        r.fail("the indexer binds OpIndexer nodes only (the node carries the slots, heads and ratio)");
    } else if (ip->slots == 0u || ip->slots % 128u != 0u || ip->ratio == 0u || ip->use_cand > 1u || ip->mode > 1u) {
        r.fail("indexer node: " + std::to_string(ip->slots) + " slots (a positive multiple of 128), ratio " +
               std::to_string(ip->ratio) + ", use_cand " + std::to_string(ip->use_cand) + ", mode " +
               std::to_string(ip->mode));
        ip = nullptr;
    }
    return ip;
}

// The index key pool of the layer's kv source (BF16 [128, B, 1, N], B a multiple of 8, or its FP4 pages, U8 [256,
// lines, 1, pages]: dsv41_kv_quant.hpp) and its block tables.
void key_views(Rule& r, uint32_t t) {
    const TensorArg* k = r.peek("keys");
    if (k == nullptr) return r.fail("tensor 'keys' needs a view (BF16 [128, B, 1, N] index key blocks)");
    const bool fp4  = k->dtype == kU8 && k->size[0] == dsv41::kKvqLine && dsv41::kvq_key_rows(k->size[1]) > 0u;
    const bool bf16 = k->dtype == kBf16 && k->size[0] == 128u && k->size[1] >= 8u && k->size[1] % 8u == 0u;
    if ((!fp4 && !bf16) || k->size[2] != 1u) {
        return r.fail("view 'keys' is " + dims_text(*k) + "; the kernel needs BF16 [128, B (a multiple of 8), 1, N]");
    }
    r.view("keys");
    provided(r, "block_tables", kI32, 1u, false, t);
}

// The candidate blocks: read past the candidate source (MC of the node, a multiple of 16), else bound unread.
void cand_view(Rule& r, const ge::OpIndexerPayload& ip, uint32_t t) {
    if (ip.use_cand == 0u) return provided(r, "cand", kI32, 1u, false, t);
    if (ip.cand == 0u || ip.cand % 16u != 0u) {
        return r.fail("candidate blocks " + std::to_string(ip.cand) + " are not a positive multiple of 16");
    }
    provided(r, "cand", kI32, ip.cand, true, t);
}

// K2's outputs and K3's inputs: bit words, summary words and the meta lanes of S slots a row.
void select_state(Rule& r, uint32_t slots, uint32_t t) {
    dense(r, "bits", tensor_2d(0, kI32, 64u * ceil_div(slots, 1024u), t));
    dense(r, "summ", tensor_2d(0, kI32, 64u * ceil_div(slots, 16384u), t));
    dense(r, "meta", tensor_2d(0, kI32, 64u, t));
}

// K1, {S / 128, R}: q BF16 [128, H, R], w BF16 [H, R], positions I32 [R], the kv source's keys and block tables,
// the candidate blocks and scores BF16 [S, R].
void rule_idx_score(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    if (ip->head_dim != 128u || ip->heads_local == 0u || ip->heads_local > 32u) {
        return r.fail("index heads " + std::to_string(ip->heads_local) + " of " + std::to_string(ip->head_dim) +
                      ": the kernel takes 1 to 32 heads of 128");
    }
    const uint32_t t = r.in.rows;
    dense(r, "q", tensor_3d(0, kBf16, 128u, ip->heads_local, t));
    dense(r, "w", tensor_2d(0, kBf16, ip->heads_local, t));
    dense(r, "positions", tensor_1d(0, kI32, t));
    key_views(r, t);
    cand_view(r, *ip, t);
    dense(r, "scores", tensor_2d(0, kBf16, ip->slots, t));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.f32_fixed("w_scale", ip->w_scale);
    r.space2(ip->slots / 128u, t);
}

// K2, {1, R}: the reduced scores BF16 [S, R] into the bit words, summaries and meta of its selection.
void rule_idx_select(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    if (ip->topk == 0u) return r.fail("the selection needs a top-k of at least 1");
    const uint32_t t = r.in.rows;
    dense(r, "scores", tensor_2d(0, kBf16, ip->slots, t));
    dense(r, "positions", tensor_1d(0, kI32, t));
    select_state(r, ip->slots, t);
    r.i32_fixed("mode", static_cast<int32_t>(ip->mode));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.i32_fixed("topk", static_cast<int32_t>(ip->topk));
    r.i32_fixed("mc", static_cast<int32_t>(ip->cand));
    r.space({1u, t, 1u}, {1u, row_box(t), 1u});
}

// K3, {1, R}: the picks in position order into the provider's list: mode 0 the mode 3 list I32 [L > entry0, R]
// from entry0 on, mode 1 the candidate blocks I32 [MC, R].
void rule_idx_emit(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    const uint32_t t = r.in.rows;
    dense(r, "positions", tensor_1d(0, kI32, t));
    select_state(r, ip->slots, t);
    cand_view(r, *ip, t);
    if (ip->mode == 1u) {
        provided(r, "list", kI32, ip->cand, true, t);
    } else {
        provided(r, "list", kI32, ip->entry0 + 1u, false, t);
    }
    r.i32_fixed("mode", static_cast<int32_t>(ip->mode));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.i32_fixed("entry0", static_cast<int32_t>(ip->entry0));
    r.i32_fixed("voff", static_cast<int32_t>(ip->voff));
    r.space({1u, t, 1u}, {1u, row_box(t), 1u});
}

} // namespace

void register_dsv41_indexer_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["banz_dsv41_idx_score_bf16"]  = rule_idx_score;
    t["banz_dsv41_idx_select_bf16"] = rule_idx_select;
    t["banz_dsv41_idx_emit_i32"]    = rule_idx_emit;
}

} // namespace banz::binders::detail

