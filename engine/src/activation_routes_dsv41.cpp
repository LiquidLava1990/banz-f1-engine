// Banz F1 Engine: DeepSeek V4.1 Flash 1214 routes of the activation plan (activation_plan.hpp): the dataflow of
// model.py Transformer.forward and Block.forward over the 1214 lowering (layer_graph.cpp, dsv41 parts).
//
// The mHC order follows model.py, not the lowering's pairing: a block's attention collapse uses the pre mix handed in
// by the block before (its FFN Sinkhorn pre; the identity mix for layer 0), and its FFN collapse uses this block's
// attention Sinkhorn pre. Every GEMM is BF16 (D1): the FP8 linears read BF16 values on the FP8 grid, written by the
// norm (out_q) or by a fake quant. Records left out are listed as unrouted by the plan: the INT4 KV round trip (B12's
// cache; a dense test KV first). The engram runs before the block, as model.py does (add_engram).
#include "banz/activation_plan.hpp"

namespace banz::act {
namespace {

using Routes = std::vector<OpRoute>;

ParamRoute in(const std::string& param, const std::string& buffer, uint32_t col = 0u, uint32_t width = 0u) {
    return ParamRoute{param, buffer, Role::In, col, width};
}
ParamRoute out(const std::string& param, const std::string& buffer, uint32_t width = 0u) {
    return ParamRoute{param, buffer, Role::Out, 0u, width};
}
ParamRoute io(const std::string& param, const std::string& buffer) {
    return ParamRoute{param, buffer, Role::InOut};
}
ParamRoute weight(const std::string& param) {
    return ParamRoute{param, "", Role::Weight};
}
ParamRoute ext(const std::string& param) {
    return ParamRoute{param, "", Role::External};
}
ParamRoute step_in(const std::string& param, const std::string& buffer) {
    return ParamRoute{param, buffer, Role::StepIn};
}
RouteFact u32(const char* name, uint32_t v) {
    return RouteFact{name, static_cast<double>(v), false};
}
RouteFact f32(const char* name, double v) {
    return RouteFact{name, v, true};
}

// One mHC pre stage, a kernel each (model.py hc_mixes, hc_split_sinkhorn, hc_pre and the norm): the FP32 mixes and
// mean square of `streams`, the Sinkhorn split (rsqrt eps = norm_eps 1e-20), then the collapse with the pre mix
// named by `pre`, normed once, into its BF16 rows and their FP8 grid copy (flags 7). The FP8 linears read the copy
// (qkv_a, the FFN's up GEMMs); the BF16 rows feed the compressor (model.py Compressor reads the unquantized x) and
// the router.
void add_mhc_pre(Routes& t, const std::string& stage, const std::string& streams, const std::string& pre) {
    const std::string op = "mhc_pre_" + stage + "_collapse/";
    t.push_back({op + "banz_dsv4_hc_mixes_f32", "banz_dsv4_hc_mixes_f32",
                 {in("x", streams), weight("fn"), out("mixes", stage + "_mixes"), out("ms", stage + "_ms")}});
    t.push_back({op + "mhc_sinkhorn_f32", "mhc_sinkhorn_f32",
                 {in("mixes_t", stage + "_mixes"), in("ms", stage + "_ms"), weight("scale"), weight("base"),
                  out("pre_t", stage + "_pre"), out("post_t", stage + "_post"), out("comb_t", stage + "_comb")},
                 {f32("rms_eps", 1e-20)}});
    t.push_back({op + "banz_dsv4_hc_norm_q32_bf16", "banz_dsv4_hc_norm_q32_bf16",
                 {in("x", streams), in("pre", pre), weight("weight"), out("out", stage + "_in"),
                  out("out_q", stage + "_in_q8")},
                 {u32("flags", 7u)}});
}

// hc_post: the stage output scattered onto `streams` with this stage's post and comb mixes.
void add_mhc_post(Routes& t, const std::string& stage, const std::string& streams, const std::string& result) {
    const std::string s = stage == "attn" ? "mixer" : "ffn";
    t.push_back({"mhc_post_" + s + "_scatter/mhc_ms_post_bf16", "mhc_ms_post_bf16",
                 {in("x_streams", streams), in("h_sub", stage + "_out"), in("h_res", stage + "_comb"),
                  in("h_vec", stage + "_post"), out("y_streams", result)}});
}

// model.py Attention._compress_kv on a kv source layer, over the attention stage's BF16 rows: the compressor
// (Compressor.forward) projects them straight into the latent rows at ratio 1 (csa_wkv_r1, BF16 as the checkpoint);
// above 1, wkv and wgate in FP32 and the pool over each completed group, with each row's chat slot (step.row_slots)
// and the slot's tails (External: the KV provider's comp_kv_state and comp_score_state). Then the latent's norm (its
// pre mix binds unread), its RoPE at its group's first position (csa_positions, the layer's own: ratios differ per
// source) and its FP4 fake quant in place, ready for the compressed cache write.
void add_compressed_kv(Routes& t) {
    t.push_back({"csa_wkv_r1", "", {in("A", "attn_in"), out("C", "csa_pooled")}});
    t.push_back({"csa_wkv", "", {in("A", "attn_in"), out("C", "csa_kv32")}});
    t.push_back({"csa_wgate", "", {in("A", "attn_in"), out("C", "csa_score32")}});
    t.push_back({"csa_pool", "banz_dsv41_csa_pool_f32",
                 {in("kv", "csa_kv32"), in("score", "csa_score32"), step_in("positions", "step.positions"),
                  step_in("row_slots", "step.row_slots"), ext("kv_state"), ext("score_state"),
                  out("out", "csa_pooled")}});
    t.push_back({"csa_norm", "banz_dsv4_hc_norm_q32_bf16",
                 {in("x", "csa_pooled"), in("pre", "attn_pre"), weight("weight"), out("out", "csa_lat"),
                  out("out_q", "csa_lat")},
                 {u32("flags", 2u)}});
    t.push_back({"csa_kv_rope", "rope_tail_bf16",
                 {in("input", "csa_lat"), step_in("positions", "csa_positions"), ext("table"),
                  out("output", "csa_lat")}});
    t.push_back({"csa_kv_fp4", "banz_dsv4_fp4_fake_quant_bf16", {in("input", "csa_lat"), out("output", "csa_lat")}});
}

// model.py's cache writes (Attention._window_kv :709-719, _compress_kv :762) into the KV provider's views (B12
// INTERFACE.md section 3), each row at its position in its chat slot: every layer's FP8 grid kv rows into its window
// ring (kv_win_write; a ring reads no block table, so the row slots bind there unread) and a kv source layer's FP4 grid
// latents of completed groups into its compressed rows (csa_kv_write, through the provider's per row block tables).
OpRoute kv_win_write() {
    return {"kv_win_write", "banz_dsv41_kv_write_bf16",
            {in("src", "kv"), step_in("positions", "step.positions"), step_in("row_slots", "step.row_slots"),
             step_in("block_tables", "step.row_slots"), ext("dst")}};
}

void add_kv_writes(Routes& t) {
    const ParamRoute pos = step_in("positions", "step.positions"), slots = step_in("row_slots", "step.row_slots");
    t.push_back(kv_win_write());
    t.push_back({"csa_kv_write", "banz_dsv41_kv_write_bf16",
                 {in("src", "csa_lat"), pos, slots, ext("block_tables"), ext("dst")}});
}

// The indexer (P9 INTERFACE.md section 2) on an index source. The index key of a completed group (kv sources): wk on
// the RoPE free latent, k_norm (pre binds unread), RoPE at the group's first position, the FP4 fake quant, and the
// write into the source's index key rows (External: the provider's pool and block tables). Then q from the q latent's
// FP8 grid copy and w from the BF16 attention input, K1's per rank scores (keys of the kv source, the candidate
// blocks read past the candidate source only), the BF16 rank order all-reduce, and K2 then K3: mode 1 the candidate
// blocks (External, a step wide buffer of the provider), mode 0 the top-k part of this layer's list (External).
void add_indexer(Routes& t) {
    const ParamRoute pos = step_in("positions", "step.positions");
    t.push_back({"idx_wk", "", {in("A", "csa_lat"), out("C", "idx_kr")}});
    t.push_back({"idx_k_norm", "banz_dsv4_hc_norm_q32_bf16",
                 {in("x", "idx_kr"), in("pre", "attn_pre"), weight("weight"), out("out", "idx_k"),
                  out("out_q", "idx_k")},
                 {u32("flags", 2u)}});
    t.push_back({"idx_k_rope", "rope_tail_bf16",
                 {in("input", "idx_k"), step_in("positions", "csa_positions"), ext("table"), out("output", "idx_k")}});
    t.push_back({"idx_k_fp4", "banz_dsv4_fp4_fake_quant_bf16", {in("input", "idx_k"), out("output", "idx_k")}});
    t.push_back({"idx_k_write", "banz_dsv41_kv_write_bf16",
                 {in("src", "idx_k"), pos, step_in("row_slots", "step.row_slots"), ext("block_tables"), ext("dst")}});
    t.push_back({"idx_wq_b", "", {in("A", "q_lat_q8"), out("C", "idx_q")}});
    t.push_back({"idx_q_rope", "rope_tail_bf16", {in("input", "idx_q"), pos, ext("table"), out("output", "idx_q")}});
    t.push_back({"idx_q_fp4", "banz_dsv4_fp4_fake_quant_bf16", {in("input", "idx_q"), out("output", "idx_q")}});
    t.push_back({"idx_wproj", "", {in("A", "attn_in"), out("C", "idx_w")}});
    t.push_back({"idx_score", "banz_dsv41_idx_score_bf16",
                 {in("q", "idx_q"), in("w", "idx_w"), pos, ext("block_tables"), ext("keys"), ext("cand"),
                  out("scores", "idx_scores")}});
    t.push_back({"idx_allreduce", "", {io("X", "idx_scores")}});
    for (const char* sel : {"idx_cand_", "idx_"}) {
        const std::string s = sel;
        t.push_back({s + "select", "banz_dsv41_idx_select_bf16",
                     {in("scores", "idx_scores"), pos, out("bits", "idx_bits"), out("summ", "idx_summ"),
                      out("meta", "idx_meta")}});
        t.push_back({s + "emit", "banz_dsv41_idx_emit_i32",
                     {pos, in("meta", "idx_meta"), in("bits", "idx_bits"), in("summ", "idx_summ"), ext("cand"),
                      ext("list")}});
    }
}

// q_norm and kv_norm over the column slices of the fused projection (q at column 0, 1,280 wide; kv at 1,280, 512
// wide): one stream, normed once; q keeps only its FP8 grid copy (q_b's input), kv only its BF16 rows. The pre mix
// binds unread, and an unwritten output shares the written one's buffer.
// kv_norm over the KV columns of qkv_a; `pre` binds unread (a buffer of the step's pre mix shape).
OpRoute kv_norm(const ParamRoute& pre) {
    return {"mla_kv_norm", "banz_dsv4_hc_norm_q32_bf16",
            {in("x", "qkv_a", 1280u, 512u), pre, weight("weight"), out("out", "kv"), out("out_q", "kv")},
            {u32("flags", 2u)}};
}

void add_latent_norms(Routes& t) {
    t.push_back({"mla_q_norm", "banz_dsv4_hc_norm_q32_bf16",
                 {in("x", "qkv_a", 0u, 1280u), in("pre", "attn_pre"), weight("weight"), out("out", "q_lat_q8"),
                  out("out_q", "q_lat_q8")},
                 {u32("flags", 4u)}});
    t.push_back(kv_norm(in("pre", "attn_pre")));
}

// The window KV row after its norm: RoPE at the row's position, then its FP8 block fake quant.
void add_window_kv(Routes& t) {
    t.push_back({"mla_kv_rope", "rope_tail_bf16",
                 {in("input", "kv"), step_in("positions", "step.positions"), ext("table"), out("output", "kv")}});
    t.push_back({"mla_kv_act_quant", "fp8_fake_quant_b32_bf16", {in("input", "kv"), out("output", "kv")}});
}

// model.py Attention.forward for the window layers: the sink attention, the inverse rope on o, the grouped wo_a,
// the fake quant of its output (wo_b's FP8 input), and wo_b.
void add_attention(Routes& t) {
    t.push_back({"mla_qkv_a_proj", "", {in("A", "attn_in_q8"), out("C", "qkv_a")}});
    add_latent_norms(t);
    add_window_kv(t);
    t.push_back({"mla_q_b_proj", "", {in("A", "q_lat_q8"), out("C", "q")}});
    add_compressed_kv(t);
    add_kv_writes(t);
    add_indexer(t);
    // The window layers' chain and the compressed layers' (a mode 3 list over the ring and the compressed rows) alike.
    for (const char* chain : {"attn_causal_paged/", "attn_mla_dsa_sparse/"}) {
        const std::string c = chain;
        t.push_back({c + "rope_tail_bf16", "rope_tail_bf16",
                     {in("input", "q"), step_in("positions", "step.positions"), ext("table"), out("output", "q")}});
        // P8's read split: win_cache (the layer's ring, from the provider) and each row's chat slot; unread unsplit.
        t.push_back({c + "mla_dsa_attn_decode_sink_bf16", "mla_dsa_attn_decode_sink_bf16",
                     {in("q", "q"), ext("k_cache"), ext("v_cache"), ext("block_tables"), ext("seq_meta"),
                      ext("mask_or_indices"), out("out", "attn_o"), out("out_lse", "attn_lse"), weight("attn_sink"),
                      ext("win_cache"), step_in("row_slots", "step.row_slots")}});
    }
    t.push_back({"attn_o_rope_inverse", "rope_tail_bf16",
                 {in("input", "attn_o"), step_in("positions", "step.positions"), ext("table"),
                  out("output", "attn_o")}});
    t.push_back({"attn_o_act_quant", "fp8_fake_quant_b32_bf16", {in("input", "attn_o"), out("output", "attn_o")}});
    t.push_back({"attn_o_a_proj", "", {in("A", "attn_o"), out("C", "attn_oa")}});
    t.push_back({"attn_oa_act_quant", "fp8_fake_quant_b32_bf16", {in("input", "attn_oa"), out("output", "attn_oa_q8")}});
    t.push_back({"attn_o_b_proj", "", {in("A", "attn_oa_q8"), out("C", "attn_out")}});
    t.push_back({"mixer_allreduce", "", {io("X", "attn_out")}});
}

// model.py MoE.forward on dense local experts: FP32 router logits of the BF16 normed rows, B11's router, this rank's
// dense route weights and slot rows, the routed SwiGLU (route weight before w2) over every (token, local expert)
// row, the batched down projection, and the FP32 combine in ascending expert id (mode 0 writes y only: its unread
// shared input and unwritten out bind to the router's BF16 input rows).
void add_routed_moe(Routes& t) {
    t.push_back({"dsv4_moe_gate", "", {in("A", "ffn_in"), out("C", "router_logits")}});
    t.push_back({"moe_route", "banz_dsv4_router_f32",
                 {in("logits", "router_logits"), weight("bias"), weight("bias_vl"), step_in("is_image", "step.is_image"),
                  out("topk_ids", "topk_ids"), out("topk_w", "topk_w")}});
    t.push_back({"moe_slots", "banz_dsv4_moe_slots_f32",
                 {in("topk_ids", "topk_ids"), in("topk_w", "topk_w"), out("route_w", "route_w"),
                  out("slot_row", "slot_row")}});
    t.push_back({"dsv4_moe_up", "", {in("A", "ffn_in_q8"), out("C", "moe_gu")}});
    t.push_back({"moe_act", "banz_dsv4_swiglu_q32_bf16",
                 {in("gate_up", "moe_gu"), in("route_w", "route_w"), out("out", "moe_act")}});
    t.push_back({"dsv4_moe_down", "", {in("A", "moe_act"), out("C", "moe_rout")}});
    t.push_back({"moe_combine", "banz_dsv4_moe_combine_f32",
                 {in("route_out", "moe_rout"), in("slot_row", "slot_row"), in("slot_eid", "topk_ids"),
                  out("y", "moe_y"), in("shared", "ffn_in"), in("out", "ffn_in")},
                 {u32("mode", 0u)}});
}

// The compact routed experts (BANZ_DSV41_KERNEL_MODE=rgemv; the graph then has these records instead of moe_slots and
// the two expert GEMMs, and keys by kernel keep both modes in one table). K3 packs this rank's picks into rows grouped
// by local expert: seg and row_tok for K2b, row_w the per row route weight the SwiGLU reads (the route_w buffer) and
// slot_row the combine reads. K2b runs up over the token rows (x_by_row 0) and down over the SwiGLU rows (x_by_row
// 1); owner is this rank's expert table (a weight), w and scale the stored expert window and the row count a view
// (rgemv_views, dsv41_tile_records.hpp), so moe_gu, moe_act and moe_rout keep the dense rows the SwiGLU and combine
// bind.
void add_compact_moe(Routes& t) {
    t.push_back({"moe_dispatch", "banz_dsv4_moe_dispatch_i32",
                 {in("topk_ids", "topk_ids"), in("topk_w", "topk_w"), weight("owner"), out("seg", "moe_seg"),
                  out("row_tok", "moe_row_tok"), out("row_w", "route_w"), out("slot_row", "slot_row")}});
    for (const bool up : {true, false}) {
        t.push_back({up ? "dsv4_moe_up" : "dsv4_moe_down", "banz_dsv4_fp4_rgemv_bf16",
                     {in("x", up ? "ffn_in_q8" : "moe_act"), ext("w"), ext("scale"), in("seg", "moe_seg"),
                      in("row_tok", "moe_row_tok"), out("out", up ? "moe_gu" : "moe_rout")},
                     {u32("x_by_row", up ? 0u : 1u)}});
    }
}

// The shared expert, whole on every rank (model.py Expert, not parallel), then the FP32 all-reduce of the routed
// partials and the shared output added after it.
void add_shared_moe(Routes& t) {
    t.push_back({"dsv4_shared_up", "", {in("A", "ffn_in_q8"), out("C", "sh_gu")}});
    t.push_back({"moe_shared_act", "banz_dsv4_swiglu_q32_bf16",
                 {in("gate_up", "sh_gu"), in("route_w", "topk_w"), out("out", "sh_act", 2304u)},
                 {u32("use_weight", 0u)}});
    t.push_back({"dsv4_shared_down", "", {in("A", "sh_act"), out("C", "sh_out")}});
    t.push_back({"ffn_allreduce", "", {io("X", "moe_y")}});
    t.push_back({"moe_combine_shared", "banz_dsv4_moe_combine_f32",
                 {in("route_out", "moe_rout"), in("slot_row", "slot_row"), in("slot_eid", "topk_ids"),
                  in("y", "moe_y"), in("shared", "sh_out"), out("out", "ffn_out")},
                 {u32("mode", 1u)}});
}

// model.py Engram.forward on an engram layer, before the block: wkv over the step's host gathered rows (L<n>.eg_rows,
// BF16 [rows, hash_cols x head_dim] from dsv41_engram.hpp, already on wkv's FP8 input grid), then the gate written in
// place into the block's input streams. step.eg_keep (I32 a row) is 1 on text rows and 0 on image rows (gate 0).
void add_engram(Routes& t) {
    t.push_back({"engram_wkv", "", {step_in("A", "eg_rows"), out("C", "eg_kv")}});
    t.push_back({"engram_gate", "banz_dsv4_engram_gate_bf16",
                 {in("x", "prev.hc"), in("kv", "eg_kv"), weight("qk_w"), step_in("mask", "step.eg_keep"),
                  out("out", "prev.hc")}});
}

// The final norm `op` of a head: the last block's streams collapsed with its FFN pre and normed once.
OpRoute head_norm(const char* op) {
    return {op, "banz_dsv4_hc_norm_q32_bf16",
            {in("x", "last.hc"), in("pre", "last.ffn_pre"), weight("weight"), out("out", "step.final"),
             out("out_q", "step.final")},
            {u32("flags", 3u)}};
}

// The embedding repeated into the hc_mult copies of the streams (one launch a copy), and the head: the final norm
// (the DSpark draft graph's is mtp_final_norm, the last stage's norm) then the FP32 logits of this rank's vocab shard.
void add_edges(Routes& t) {
    for (uint32_t c = 0u; c < 4u; ++c) {
        t.push_back({"embedding_lookup/hc" + std::to_string(c), "embedding_lookup_bf16",
                     {weight("emb_table"), step_in("token_ids", "step.token_ids"),
                      ParamRoute{"out", "step.hc", Role::Out, c * 5120u, 5120u, 20480u}}});
    }
    t.push_back(head_norm("final_norm"));
    t.push_back(head_norm("mtp_final_norm"));
    t.push_back({"lm_head_sram_shortlist", "", {in("A", "step.final"), out("C", "step.logits")}});
}

RouteTable build() {
    RouteTable t;
    add_edges(t.ops);
    add_engram(t.ops);
    add_mhc_pre(t.ops, "attn", "prev.hc", "prev.ffn_pre");
    add_attention(t.ops);
    add_mhc_post(t.ops, "attn", "prev.hc", "attn_hc");
    add_mhc_pre(t.ops, "ffn", "attn_hc", "attn_pre");
    add_routed_moe(t.ops);
    add_compact_moe(t.ops);
    add_shared_moe(t.ops);
    add_mhc_post(t.ops, "ffn", "attn_hc", "hc");
    // Read before any record writes them: model.py's identity pre mix (pre = 1 on copy 0, token fastest like the
    // Sinkhorn pre_t) and the image row flags of the router are step inputs the host fills.
    t.step_inputs = {step_in("pre", "step.ffn_pre"), step_in("is_image", "step.is_image")};
    return t;
}

// The DSpark commit graph (reference DSpark.commit): the hidden tap rows (step.tap, the host's {rows, 3 x hidden}
// BF16) on the FP8 grid, main_proj, then main_norm's FP8 grid copy (main_x as every stage's kv_a reads it, step-wide
// so each stage layer reads the one buffer); then each stage's window KV as a block makes it (kv_a, kv_norm, RoPE, FP8
// grid, the ring write). The norms' pre binds unread to the step's identity pre mix.
RouteTable build_commit() {
    RouteTable       t;
    const ParamRoute pre = step_in("pre", "step.ffn_pre");
    t.ops.push_back({"mtp_tap_act_quant", "fp8_fake_quant_b32_bf16",
                     {step_in("input", "step.tap"), out("output", "step.tap_q8")}});
    t.ops.push_back({"mtp_main_proj", "", {in("A", "step.tap_q8"), out("C", "step.main_h")}});
    t.ops.push_back({"mtp_main_norm", "banz_dsv4_hc_norm_q32_bf16",
                     {in("x", "step.main_h"), pre, weight("weight"), out("out", "step.main_q8"),
                      out("out_q", "step.main_q8")},
                     {u32("flags", 4u)}});
    t.ops.push_back({"mla_qkv_a_proj", "", {in("A", "step.main_q8"), out("C", "qkv_a")}});
    t.ops.push_back(kv_norm(pre));
    add_window_kv(t.ops);
    t.ops.push_back(kv_win_write());
    t.step_inputs = {pre};
    return t;
}

} // namespace

const RouteTable& dsv41_routes() {
    static const RouteTable table = build();
    return table;
}

const RouteTable& dsv41_mtp_commit_routes() {
    static const RouteTable table = build_commit();
    return table;
}

} // namespace banz::act
