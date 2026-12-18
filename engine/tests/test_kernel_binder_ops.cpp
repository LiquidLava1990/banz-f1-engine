// Op binders: kernel-contract unit tests for plan kernels no runner launches, refusals, and CPU plan coverage:
// every (op, kernel) of every compiled model plan binds, and every TPC dispatch record of a CPU step plan binds
// through make_tpc_params_cb (the LiveStepBuffers::tpc_params_cb hook).
// Use: test_kernel_binder_ops <tree root> [extra spec.json ...]   (writes <root>/../receipts/op_bind_coverage.tsv)
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace gb = banz::binders;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

const gb::KernelImage kImage{0x5000000000ull, 0xabcdull, false};

ge::LayerOpNode node_of(ge::LayerOpPayload p, const char* name = "op") {
    ge::LayerOpNode n;
    n.name    = name;
    n.payload = std::move(p);
    return n;
}

bool bind_k(const ge::LayerOpNode& node, const char* kernel, uint32_t rows, const gb::TensorTable& t,
          ge::TpcLaunchParams& out, std::string* err, uint32_t hidden = 0u, uint32_t vocab = 0u) {
    gb::OpBindInput in;
    in.node    = &node;
    in.kernel  = kernel;
    in.rows    = rows;
    in.seqs    = rows;
    in.hidden  = hidden;
    in.vocab   = vocab;
    in.tensors = &t;
    return gb::bind_op(in, kImage, out, err);
}

bool grid_is(const ge::TpcLaunchParams& p, uint32_t g0, uint32_t g1, uint32_t g2) {
    return p.grid_size[0] == g0 && p.grid_size[1] == g1 && p.grid_size[2] == g2;
}

// kernels/src/banz_mxfp4_weight_unpack_sram.c:35 and argmax_finish_i32.c (one member per row).
void test_mxfp4_and_argmax() {
    ge::OpMoeDispatchPayload mp;
    mp.gate_up_shape.k = 512u;
    mp.gate_up_shape.n = 384u;
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok = bind_k(node_of(mp), "banz_mxfp4_weight_unpack_sram", 4u,
                         gb::TensorTable().va("in_packed_w", 0x1000000ull).va("in_scales", 0x2000000ull)
                             .va("out_sram_bf16", 0x3000000ull), p, &err);
    check(ok, "mxfp4 unpack binds: " + err);
    check(ok && p.tensors[0].dim_0_size == 256u && p.tensors[1].dim_0_size == 16u && p.tensors[2].dim_0_size == 512u,
          "mxfp4: packed K/2, scales K/32, out K rows");
    check(ok && p.srfs == std::vector<uint32_t>{2u, 384u, 0u, gb::f2u(1.0f)}, "mxfp4 SRFs {K/256, N, mode, scale}");
    check(ok && grid_is(p, 2u, 384u, 1u), "mxfp4 grid {K/256, N}");
    const bool ok2 = bind_k(node_of(ge::OpSampleOrUnmaskPayload{}), "argmax_finish_i32", 5u,
                          gb::TensorTable().view("maxima", gb::tensor_3d(0x4000000ull, ge::kTpcDtFp32, 1u, 24u, 5u))
                              .va("indices", 0x5000000ull).va("nan_indices", 0x6000000ull).va("result", 0x7000000ull),
                          p, &err);
    check(ok2 && p.srfs == std::vector<uint32_t>{24u} && grid_is(p, 5u, 1u, 1u), "argmax_finish parts and rows");
    check(ok2 && p.tensors[1].dim_1_size == 24u && p.tensors[3].dim_0_size == 5u, "argmax_finish shapes");
}

// engram_gate_fuse_bf16.c:16, diffusion_unmask_step.c:23.
void test_engram_and_diffusion() {
    ge::TpcLaunchParams p;
    std::string err;
    gb::TensorTable t;
    t.va("h_in", 0x1000000ull).va("k_engram", 0x2000000ull).va("v_engram", 0x3000000ull).va("h_out", 0x1000000ull);
    const bool ok = bind_k(node_of(ge::OpEngramPayload{}), "engram_gate_fuse_bf16", 3u, t, p, &err, 4096u);
    check(ok && p.srfs == std::vector<uint32_t>{3u, gb::f2u(1.0f / 64.0f)} && grid_is(p, 3u, 1u, 1u),
          "engram SRFs {T, 1/sqrt(D)} and one member per token: " + err);
    ge::OpSampleOrUnmaskPayload sp;
    sp.mask_token_id        = 151669;
    sp.confidence_threshold = 0.9f;
    sp.remask_threshold     = 0.1f;
    gb::TensorTable d;
    d.va("logits", 0x1000000ull).va("cur_tokens", 0x2000000ull).va("out_tokens", 0x2000000ull);
    d.va("out_conf", 0x3000000ull);
    const bool ok2 = bind_k(node_of(sp), "diffusion_unmask_step", 6u, d, p, &err, 0u, 1000u);
    const std::vector<uint32_t> want{6u, 151669u, gb::f2u(0.9f), gb::f2u(0.1f), gb::f2u(1.0f)};
    check(ok2 && p.srfs == want && p.tensors[0].dim_0_size == 1000u, "diffusion SRFs and logits width: " + err);
}

// rope_tail_bf16.c:2, vocab_seen_bitset_update.c:37, kda_prefill_causal_bf16.c:25.
void test_view_driven_kernels() {
    ge::TpcLaunchParams p;
    std::string err;
    const auto in4 = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 128u, 8u, 2u, 5u);
    const bool ok = bind_k(node_of(ge::OpAttentionPayload{}), "rope_tail_bf16", 5u,
                         gb::TensorTable().view("input", in4).va("positions", 0x2000000ull)
                             .view("table", gb::tensor_2d(0x3000000ull, ge::kTpcDtFp32, 128u, 4096u))
                             .view("output", in4),
                         p, &err);
    check(ok && grid_is(p, 8u, 5u, 2u) && p.srfs == std::vector<uint32_t>{0u, 0u, 64u},
          "rope_tail in place: grid {h, T, g}, grouped=0");
    gb::TensorTable v;
    for (const char* n : {"bitset", "token_ids", "seq_offsets", "seq_indices"}) {
        v.view(n, gb::tensor_1d(0x4000000ull, ge::kTpcDtInt32, 64u));
    }
    v.view("logits", gb::tensor_2d(0x5000000ull, ge::kTpcDtBf16, 1000u, 3u)).f32("penalty", 1.25f);
    const bool ok2 = bind_k(node_of(ge::OpSampleOrUnmaskPayload{}), "vocab_seen_bitset_update", 3u, v, p, &err);
    const std::vector<uint32_t> want{2u, 3u, 1000u, 0u, gb::f2u(1.25f), gb::f2u(0.8f), 24u};
    check(ok2 && p.srfs == want && grid_is(p, 24u, 1u, 1u), "vocab_seen SRFs and 24 workers: " + err);
    const auto q = gb::tensor_4d(0x6000000ull, ge::kTpcDtBf16, 128u, 64u, 4u, 2u);
    gb::TensorTable k;
    k.view("q", q).view("k", q).va("g_cumsum", 0x7000000ull).va("beta", 0x8000000ull).va("out_attn", 0x9000000ull);
    const bool ok3 = bind_k(node_of(ge::OpRecurrentPayload{}), "kda_prefill_causal_bf16", 64u, k, p, &err);
    const std::vector<uint32_t> want3{64u, 128u, gb::f2u(1.0f / std::sqrt(128.0f)), 0u, 1u, 1u};
    check(ok3 && p.srfs == want3 && grid_is(p, 4u, 4u, 2u), "kda_prefill SRFs and (L/16, H, B): " + err);
}

bool refused_with(const ge::LayerOpNode& node, const char* kernel, const gb::TensorTable& t, const char* needle,
                  uint32_t rows = 4u) {
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok = bind_k(node, kernel, rows, t, p, &err, 4096u);
    return !ok && err.find(needle) != std::string::npos;
}

// DeepSeek V4.1 1214 sparse attention at TP4 (16 local heads x 512, DSA top-k): the decode table of a layer.
gb::TensorTable dsv41_decode_table() {
    const auto cache = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, 64u, 1u, 100u);
    gb::TensorTable a;
    a.va("q", 1ull << 32).view("k_cache", cache).view("v_cache", cache)
        .view("block_tables", gb::tensor_2d(0x2000000ull, ge::kTpcDtInt32, 4u, 16u))
        .va("seq_meta", 2ull << 32).va("mask_or_indices", 3ull << 32).va("out", 4ull << 32)
        .va("out_lse", 5ull << 32).va("row_slots", 7ull << 32);
    return a;
}

ge::OpAttentionPayload dsv41_attention() {
    ge::OpAttentionPayload ap;
    ap.num_q_heads_local = 16u;
    ap.head_dim          = 512u;
    ap.mask_mode         = ge::AttentionMaskMode::DSASparse;
    ap.sparse_topk       = 640u;
    return ap;
}

// P8's read split (mla_dsa_attn_decode_bf16.c MLA_ATTN_SINK; e2 HANDOFF C3e6b): a mode 3 node with list window 128
// and a win_cache view binds the ring as tensor 9 and SRF sliding_window 128 (SRF 2); a ring short of the window or
// not BF16 is refused; mode 1 ignores the view (win_cache = k_cache, its own sliding_window).
void test_dsv41_read_split() {
    ge::OpAttentionPayload ap = dsv41_attention();
    ap.list_window            = 128u;
    const auto ring = [](ge::TpcTensorDataType dt, uint32_t rows) {
        return gb::tensor_4d(8ull << 32, dt, 512u, rows, 1u, 1u);
    };
    gb::TensorTable a = dsv41_decode_table();
    a.va("attn_sink", 6ull << 32).view("win_cache", ring(ge::kTpcDtBf16, 128u));
    ge::TpcLaunchParams split, window;
    std::string err;
    const bool ok = bind_k(node_of(ap), "mla_dsa_attn_decode_sink_bf16", 16u, a, split, &err);
    check(ok && split.tensors.size() == 11u && split.tensors[9].base_addr_high == 8u &&
              split.tensors[9].dim_1_size == 128u && split.srfs.size() == 8u && split.srfs[2] == 128u &&
              split.tensors[10].base_addr_high == 7u,
          "the split binds the ring as win_cache and sliding_window 128: " + err);
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_sink_bf16",
                       gb::TensorTable(a).view("win_cache", ring(ge::kTpcDtBf16, 64u)), "must be a BF16 ring", 16u),
          "a ring of 64 rows cannot hold the 128 entry window");
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_sink_bf16",
                       gb::TensorTable(a).view("win_cache", ring(ge::kTpcDtFp32, 128u)), "must be a BF16 ring", 16u),
          "an FP32 ring is refused");
    ap.mask_mode      = ge::AttentionMaskMode::Sliding;
    ap.sliding_window = 64u;
    const bool ok_w   = bind_k(node_of(ap), "mla_dsa_attn_decode_sink_bf16", 16u, a, window, &err);
    check(ok_w && window.tensors[9].base_addr_low == window.tensors[1].base_addr_low &&
              window.tensors[9].base_addr_high == window.tensors[1].base_addr_high && window.srfs[1] == 1u &&
              window.srfs[2] == 64u,
          "mode 1 ignores the view: win_cache = k_cache, its own sliding_window: " + err);
}

// mla_dsa_attn_decode_sink_bf16.c: the decode binding plus attn_sink FP32 [heads] as tensor 8 (model.py:640); without
// the read split, win_cache binds as k_cache (unread) and row_slots as I32 [rows] (tensors 9 and 10).
void test_dsv41_attention_kernels() {
    const ge::OpAttentionPayload ap = dsv41_attention();
    gb::TensorTable a = dsv41_decode_table();
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_sink_bf16", a, "tensor 'attn_sink' needs a VA or a view"),
          "decode sink variant needs the attn_sink tensor");
    ge::TpcLaunchParams base, sink;
    std::string err;
    const bool ok_base = bind_k(node_of(ap), "mla_dsa_attn_decode_bf16", 16u, a, base, &err);
    a.va("attn_sink", 6ull << 32);
    const bool ok_sink = bind_k(node_of(ap), "mla_dsa_attn_decode_sink_bf16", 16u, a, sink, &err);
    check(ok_base && ok_sink && base.tensors.size() == 8u && sink.tensors.size() == 11u && sink.srfs == base.srfs &&
              sink.tensors[8].dim_0_size == 16u && sink.tensors[8].base_addr_high == 6u &&
              sink.tensors[9].base_addr_low == sink.tensors[1].base_addr_low &&
              sink.tensors[9].dim_1_size == sink.tensors[1].dim_1_size && sink.tensors[10].base_addr_high == 7u &&
              sink.tensors[10].dim_0_size == 16u &&
              grid_is(sink, base.grid_size[0], base.grid_size[1], base.grid_size[2]),
          "decode sink = the decode binding + attn_sink FP32 [16], win_cache = k_cache, row_slots I32 [16]: " + err);
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_sink_bf16", gb::TensorTable(a).va("row_slots", 0ull),
                       "null VA"),
          "the sink variant refuses a null row_slots");
    test_dsv41_read_split();
}

// fp8_fake_quant_b32_bf16.c on an act quant node (F-2 items 3 and 4: the KV row and o): view driven, {128-col
// chunks, d1, d2} with whole-row members, width % 32 == 0, and the block of its own node (32 only).
void test_act_quant_node() {
    ge::OpActQuantPayload qp;
    qp.width          = 4096u;
    qp.rows_per_token = 2u;
    qp.block          = 32u;
    const auto o   = gb::tensor_3d(0x7000000ull, ge::kTpcDtBf16, 4096u, 2u, 16u);
    const auto odd = gb::tensor_3d(0x7000000ull, ge::kTpcDtBf16, 4100u, 2u, 16u);
    const gb::TensorTable ot = gb::TensorTable().view("input", o).view("output", o);
    ge::TpcLaunchParams fq;
    std::string err;
    const bool ok_fq = bind_k(node_of(qp, "attn_o_act_quant"), "fp8_fake_quant_b32_bf16", 16u, ot, fq, &err);
    check(ok_fq && grid_is(fq, 32u, 2u, 16u) && fq.box_size[0] == 32u && fq.box_size[1] == 1u &&
              fq.srfs == std::vector<uint32_t>{0u} && fq.tensors.size() == 2u,
          "fp8 fake quant of o {4096, 2 groups, 16 lanes}: grid {32, 2, 16}, whole-row members, scale_fmt 0: " + err);
    check(refused_with(node_of(qp, "attn_o_act_quant"), "fp8_fake_quant_b32_bf16",
                       gb::TensorTable().view("input", odd).view("output", odd), "multiple of 32"),
          "fp8 fake quant refuses a width that is not a multiple of 32");
    check(refused_with(node_of(dsv41_attention()), "fp8_fake_quant_b32_bf16", ot, "needs an OpActQuant node"),
          "fp8 fake quant binds act quant nodes only (the block comes from the node)");
    qp.block = 64u;
    check(refused_with(node_of(qp, "attn_o_act_quant"), "fp8_fake_quant_b32_bf16", ot, "block 32 only"),
          "fp8 fake quant refuses an act quant node whose block is not 32");
}

// rope_tail_bf16.c on RoPE nodes (F-2 items 3 and 4): inverse and rope_dim come from the node, so o's inverse
// rotation binds inverse 1 by node, and the KV row rotates forward as one head row.
void test_rope_nodes() {
    ge::OpRopePayload rp;
    rp.heads_local = 16u;
    rp.head_dim    = 512u;
    rp.rope_dim    = 64u;
    rp.inverse     = true;
    const auto o  = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, 16u, 1u, 3u);
    const auto kv = gb::tensor_4d(0x4000000ull, ge::kTpcDtBf16, 512u, 1u, 1u, 3u);
    const auto table = gb::tensor_2d(0x3000000ull, ge::kTpcDtFp32, 128u, 4096u);
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok = bind_k(node_of(rp, "attn_o_rope_inverse"), "rope_tail_bf16", 3u,
                           gb::TensorTable().view("input", o).va("positions", 0x2000000ull).view("table", table)
                               .view("output", o), p, &err);
    check(ok && p.srfs == std::vector<uint32_t>{1u, 0u, 64u} && grid_is(p, 16u, 3u, 1u),
          "o inverse RoPE: SRFs {inverse 1, grouped 0, rope_dim 64}, grid {16 heads, 3 rows, 1}: " + err);
    rp.inverse     = false;
    rp.heads_local = 1u;
    rp.rope_dim    = 32u;  // not the 64 default: the SRF must come from the node
    const bool ok_kv = bind_k(node_of(rp, "mla_kv_rope"), "rope_tail_bf16", 3u,
                              gb::TensorTable().view("input", kv).va("positions", 0x2000000ull).view("table", table)
                                  .view("output", kv), p, &err);
    check(ok_kv && p.srfs == std::vector<uint32_t>{0u, 0u, 32u} && grid_is(p, 1u, 3u, 1u),
          "KV row RoPE: SRFs {inverse 0, grouped 0, rope_dim 32 from the node}, grid {1 row, 3 rows, 1}: " + err);
    const auto wide = gb::tensor_4d(0x4000000ull, ge::kTpcDtBf16, 576u, 1u, 1u, 3u);
    check(refused_with(node_of(rp, "mla_kv_rope"), "rope_tail_bf16",
                       gb::TensorTable().view("input", wide).va("positions", 0x2000000ull).view("table", table)
                           .view("output", wide),
                       "the OpRope node rotates rope_dim 32 of head_dim 512"),
          "RoPE node refuses input rows that are not its head_dim");
}

// banz_dsv4_fp4_fake_quant_bf16.c on act quant nodes naming it (e2 HANDOFF C3e): the node's block picks the mode as
// model.py pairs them (16: the compressed latent's E4M3 mode 1, 32: the indexer's E8M0 mode 0); views and members as
// the FP8 fake quant; another block, a view of another width or a non act quant node is refused.
void test_fp4_fake_quant_node() {
    ge::OpActQuantPayload qp;
    qp.kernel_name = "banz_dsv4_fp4_fake_quant_bf16";
    qp.width       = 512u;
    qp.block       = 16u;
    const auto            lat = gb::tensor_3d(0x7000000ull, ge::kTpcDtBf16, 512u, 1u, 1u);
    const auto            idx = gb::tensor_3d(0x7000000ull, ge::kTpcDtBf16, 128u, 8u, 1u);
    const gb::TensorTable lt  = gb::TensorTable().view("input", lat).view("output", lat);
    const gb::TensorTable it  = gb::TensorTable().view("input", idx).view("output", idx);
    ge::TpcLaunchParams   p;
    std::string           err;
    const bool ok1 = bind_k(node_of(qp, "csa_kv_fp4"), "banz_dsv4_fp4_fake_quant_bf16", 1u, lt, p, &err);
    check(ok1 && grid_is(p, 4u, 1u, 1u) && p.srfs == std::vector<uint32_t>{1u},
          "fp4 fake quant of one 512 latent row: block 16 binds E4M3 mode 1 over 4 chunks: " + err);
    qp.width       = 128u;
    qp.block       = 32u;
    const bool ok0 = bind_k(node_of(qp, "idx_q_fp4"), "banz_dsv4_fp4_fake_quant_bf16", 1u, it, p, &err);
    check(ok0 && grid_is(p, 1u, 8u, 1u) && p.srfs == std::vector<uint32_t>{0u},
          "fp4 fake quant of 8 index heads of 128: block 32 binds E8M0 mode 0: " + err);
    qp.block = 64u;
    check(refused_with(node_of(qp, "idx_q_fp4"), "banz_dsv4_fp4_fake_quant_bf16", it, "block 32 (E8M0) or 16"),
          "fp4 fake quant refuses a block other than 32 or 16");
    qp.block = 32u;
    qp.width = 256u;
    check(refused_with(node_of(qp, "idx_q_fp4"), "banz_dsv4_fp4_fake_quant_bf16", it, "not the node's width"),
          "fp4 fake quant refuses a view whose width is not the node's");
    check(refused_with(node_of(dsv41_attention()), "banz_dsv4_fp4_fake_quant_bf16", it, "needs an OpActQuant node"),
          "fp4 fake quant binds act quant nodes only (the block comes from the node)");
}

// fp8_fake_quant_b32_bf16.c:15: matching BF16 views of at most 3 dims, rows of the node's width and ue8m0 scales,
// checked before launch.
// banz_dsv41_csa_pool_f32.c on the compressor pool node (e2 HANDOFF C3e4): FP32 kv and score rows, I32 positions and
// row slots, the provider's F32 [W, S, 1, C] tails (B12's 18 ring rows), BF16 out; the ratio SRF from the node and
// {W / 128, R} members.
gb::TensorTable csa_pool_table(uint32_t width, uint32_t ring) {
    const auto tails = [width, ring](uint64_t va) { return gb::tensor_4d(va, ge::kTpcDtFp32, width, ring, 1u, 3u); };
    gb::TensorTable t;
    t.va("kv", 0x7000000ull).va("score", 0x7100000ull).va("positions", 0x7200000ull).va("row_slots", 0x7300000ull);
    t.view("kv_state", tails(0x7400000ull)).view("score_state", tails(0x7800000ull)).va("out", 0x7c00000ull);
    return t;
}

void test_csa_pool_node() {
    ge::OpCompressorPayload cp;
    cp.width = 512u;
    cp.ratio = 2u;
    ge::TpcLaunchParams p;
    std::string         err;
    const bool ok = bind_k(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", 3u, csa_pool_table(512u, 18u), p, &err);
    check(ok && grid_is(p, 4u, 3u, 1u) && p.srfs == std::vector<uint32_t>{2u} && p.tensors.size() == 7u,
          "compressor pool of 3 rows binds 7 tensors, ratio 2 and 4 chunks x 3 rows: " + err);
    check(ok && p.tensors[4].dim_1_size == 18u && p.tensors[4].dim_3_size == 3u &&
              (p.tensors[4].tensor_config & 0xFu) == ge::kTpcDtFp32,
          "the kv_state tail is the provider's F32 view of 18 ring rows over 3 slots");
    cp.ratio = 9u;
    check(refused_with(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", csa_pool_table(512u, 18u), "must be 2 to 8"),
          "a ratio above 8 is refused");
    cp.ratio = 4u;
    check(refused_with(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", csa_pool_table(512u, 3u), "ring rows"),
          "a ratio above the tails' ring rows is refused");
    cp.width = 320u;
    check(refused_with(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", csa_pool_table(320u, 18u), "multiple of 128"),
          "a width off the 128 grid is refused");
    cp.width = 512u;
    check(refused_with(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", csa_pool_table(256u, 18u),
                       "view 'kv_state' is F32 [256"),
          "tails of another width are refused");
    check(refused_with(node_of(cp, "csa_pool"), "banz_dsv41_csa_pool_f32", gb::TensorTable(), "'kv_state' needs a view"),
          "the tails must come as the provider's views");
    check(refused_with(node_of(dsv41_attention()), "banz_dsv41_csa_pool_f32", csa_pool_table(512u, 18u),
                       "OpCompressor nodes only"),
          "the pool binds compressor nodes only (the node carries the ratio)");
}

// banz_dsv41_kv_write_bf16.c on the KV write node (e2 HANDOFF C3e6a, P7 INTERFACE.md): BF16 src rows, I32 positions
// and row slots, the provider's BF16 dst view [W, B, 1, N] (mode 0 the window ring, B at least the window; mode 1
// blocks of 128 / ratio rows with each row's I32 block table view); mode and ratio SRFs from the node, {W / 128, R}
// members. A ring binds its unread block table at the row slots' VA (the route's alias), one entry a row.
ge::OpKvWritePayload kv_write_node(uint32_t mode, uint32_t ratio, uint32_t width = 512u) {
    ge::OpKvWritePayload kp;
    kp.width  = width;
    kp.mode   = mode;
    kp.ratio  = ratio;
    kp.window = 128u;
    return kp;
}

gb::TensorArg kv_dst(uint32_t width, uint32_t rows, uint32_t dim2 = 1u) {
    return gb::tensor_4d(0x7400000ull, ge::kTpcDtBf16, width, rows, dim2, 4u);
}

// bt_rows 0: the ring's table, the row slots' VA; else a provider view of 4 entries over `bt_rows` rows.
gb::TensorTable kv_write_table(const gb::TensorArg& dst, uint32_t bt_rows) {
    gb::TensorTable t;
    t.va("src", 0x7000000ull).va("positions", 0x7100000ull).va("row_slots", 0x7200000ull).view("dst", dst);
    if (bt_rows == 0u) {
        t.va("block_tables", 0x7200000ull);
    } else {
        t.view("block_tables", gb::tensor_2d(0x7300000ull, ge::kTpcDtInt32, 4u, bt_rows));
    }
    return t;
}

void test_kv_write_node() {
    constexpr const char* k = "banz_dsv41_kv_write_bf16";
    ge::TpcLaunchParams   p;
    std::string           err;
    const gb::TensorTable ring_t = kv_write_table(kv_dst(512u, 128u), 0u);
    const gb::TensorTable comp_t = kv_write_table(kv_dst(512u, 64u), 16u);
    const gb::TensorTable r1_t   = kv_write_table(kv_dst(512u, 128u), 3u);
    const bool ring = bind_k(node_of(kv_write_node(0u, 1u), "kv_win_write"), k, 3u, ring_t, p, &err);
    check(ring && grid_is(p, 4u, 3u, 1u) && p.srfs == std::vector<uint32_t>{0u, 1u} && p.tensors.size() == 5u,
          "the window write of 3 rows binds 5 tensors, mode 0 and 4 chunks x 3 rows: " + err);
    check(ring && p.tensors[3].dim_0_size == 1u && p.tensors[3].dim_1_size == 3u &&
              p.tensors[3].base_addr_low == p.tensors[2].base_addr_low,
          "the ring's unread block table is the row slots, one entry a row");
    check(ring && p.tensors[4].dim_1_size == 128u && p.tensors[4].dim_3_size == 4u,
          "dst is the provider's ring of 128 rows over 4 chat slots");
    const bool comp = bind_k(node_of(kv_write_node(1u, 2u), "csa_kv_write"), k, 3u, comp_t, p, &err);
    check(comp && p.srfs == std::vector<uint32_t>{1u, 2u} && p.tensors[3].dim_0_size == 4u &&
              p.tensors[3].dim_1_size == 16u && p.tensors[4].dim_1_size == 64u,
          "the compressed write at ratio 2 binds mode 1, ratio 2, blocks of 64 rows and the provider's tables: " + err);
    const bool r1 = bind_k(node_of(kv_write_node(1u, 1u), "csa_kv_write"), k, 3u, r1_t, p, &err);
    check(r1 && p.srfs == std::vector<uint32_t>{1u, 1u}, "ratio 1 writes blocks of 128 rows: " + err);
}

void test_kv_write_refusals() {
    constexpr const char* k    = "banz_dsv41_kv_write_bf16";
    const auto            ring = [](const ge::OpKvWritePayload& kp) { return node_of(kp, "kv_win_write"); };
    check(refused_with(node_of(dsv41_attention()), k, kv_write_table(kv_dst(512u, 128u), 0u), "OpKvWrite nodes only"),
          "the KV write binds KV write nodes only (the node carries mode and ratio)");
    check(refused_with(ring(kv_write_node(0u, 1u, 320u)), k, kv_write_table(kv_dst(320u, 128u), 0u), "multiple of 128"),
          "a width off the 128 grid is refused");
    check(refused_with(ring(kv_write_node(0u, 1u)), k, kv_write_table(kv_dst(256u, 128u), 0u), "needs BF16 [512, B"),
          "a dst of another width is refused");
    check(refused_with(ring(kv_write_node(0u, 1u)), k, kv_write_table(kv_dst(512u, 128u, 2u), 0u), "B, 1, N]"),
          "a dst with a dim 2 other than 1 is refused");
    check(refused_with(ring(kv_write_node(0u, 1u)), k, kv_write_table(kv_dst(512u, 64u), 0u), "fewer than the window"),
          "a ring below the window is refused");
    check(refused_with(ring(kv_write_node(2u, 1u)), k, kv_write_table(kv_dst(512u, 128u), 0u), "not 0 (window ring)"),
          "a mode other than 0 or 1 is refused");
    check(refused_with(ring(kv_write_node(1u, 3u)), k, kv_write_table(kv_dst(512u, 42u), 4u), "ratio of 1, 2, 4 or 8"),
          "a ratio off B12's token blocks is refused");
    check(refused_with(ring(kv_write_node(1u, 2u)), k, kv_write_table(kv_dst(512u, 32u), 4u), "blocks hold 32"),
          "blocks other than 128 / ratio rows are refused");
    check(refused_with(ring(kv_write_node(0u, 1u)), k, gb::TensorTable(), "'dst' needs a view"),
          "dst must come as the provider's view");
    check(refused_with(ring(kv_write_node(1u, 2u)), k, kv_write_table(kv_dst(512u, 64u), 0u), "'block_tables' needs"),
          "compressed rows need the provider's block table view");
    check(refused_with(ring(kv_write_node(1u, 2u)), k, kv_write_table(kv_dst(512u, 64u), 2u), "rows >= 4"),
          "a block table of fewer rows than the launch is refused");
}

void test_fp8_fake_quant_refusals() {
    ge::OpActQuantPayload qp;
    qp.width          = 4096u;
    qp.rows_per_token = 2u;
    qp.block          = 32u;
    const auto o  = gb::tensor_3d(0x7000000ull, ge::kTpcDtBf16, 4096u, 2u, 16u);
    const auto fq = [&](const gb::TensorArg& in, const gb::TensorArg& out, const char* needle, gb::TensorTable t) {
        t.view("input", in).view("output", out);
        return refused_with(node_of(qp, "attn_o_act_quant"), "fp8_fake_quant_b32_bf16", t, needle);
    };
    check(fq(o, gb::tensor_3d(0x8000000ull, ge::kTpcDtBf16, 4096u, 2u, 15u), "same dims", {}),
          "fp8 fake quant refuses {4096, 2, 16} in with {4096, 2, 15} out");
    check(fq(gb::tensor_3d(0x7000000ull, ge::kTpcDtFp32, 4096u, 2u, 16u), o, "BF16", {}),
          "fp8 fake quant refuses an FP32 input view");
    check(fq(o, gb::tensor_3d(0x8000000ull, ge::kTpcDtFp32, 4096u, 2u, 16u), "BF16", {}),
          "fp8 fake quant refuses an FP32 output view");
    gb::TensorTable fp32_scales;
    fp32_scales.i32("scale_fmt", 1);
    check(fq(o, o, "ue8m0", fp32_scales), "fp8 fake quant refuses scale_fmt 1 (fp32 scales) before launch");
    // fp8_fake_quant_b32_bf16.c: a member quantizes whole rows in place; only the identical view may alias.
    check(fq(o, gb::tensor_3d_strided(0x7000000ull, ge::kTpcDtBf16, 4096u, 2u, 16u, 4096u, 16384u), "overlaps", {}),
          "fp8 fake quant refuses the same base with a wider token stride as in place");
    check(fq(o, gb::tensor_3d(0x7004000ull, ge::kTpcDtBf16, 4096u, 2u, 16u), "overlaps", {}),
          "fp8 fake quant refuses an output overlapping the input one token on");
    check(fq(o, gb::tensor_3d_strided(0x8000000ull, ge::kTpcDtBf16, 4096u, 2u, 16u, 0u, 8192u), "overlaps itself", {}),
          "fp8 fake quant refuses an output whose groups share elements (stride 0)");
    qp.width = 2048u;
    check(fq(o, o, "is not the node's width 2048", {}), "fp8 fake quant refuses views wider than its node's rows");
}

uint32_t dtype_of(const ge::TpcLaunchParams& p, size_t i) {
    return i < p.tensors.size() ? (p.tensors[i].tensor_config & 0xFu) : 0xFFu;
}

// The GLM MLA decode launch: 16 heads, K 576, V 512, 16 rows; out and out_lse by VA, which a test may swap for a view.
ge::OpAttentionPayload glm_decode_attention() {
    ge::OpAttentionPayload ap;
    ap.num_q_heads_local = 16u;
    ap.head_dim          = 576u;
    return ap;
}

gb::TensorTable decode_out_table() {
    gb::TensorTable t;
    t.va("q", 1ull << 32).view("k_cache", gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 576u, 64u, 1u, 100u))
        .view("v_cache", gb::tensor_4d(0x1800000ull, ge::kTpcDtBf16, 512u, 64u, 1u, 100u))
        .view("block_tables", gb::tensor_2d(0x2000000ull, ge::kTpcDtInt32, 4u, 16u))
        .va("seq_meta", 2ull << 32).va("mask_or_indices", 3ull << 32).va("out", 4ull << 32).va("out_lse", 5ull << 32);
    return t;
}

// mla_dsa_attn_decode_bf16.c:1175: the normalized output is BF16 {d_v, heads, rows}; emit_unnormalized=1 writes the
// FP32 accumulator, so the binder needs an FP32 view. Widths follow V for the output and K for q (GLM MLA: 576/512).
void test_decode_output_binding() {
    ge::OpAttentionPayload ap = glm_decode_attention();
    const gb::TensorTable  t  = decode_out_table();
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok = bind_k(node_of(ap), "mla_dsa_attn_decode_bf16", 16u, t, p, &err);
    check(ok && p.tensors[0].dim_0_size == 576u && p.tensors[6].dim_0_size == 512u && dtype_of(p, 6) == ge::kTpcDtBf16,
          "decode normalized: q K-wide (576), out BF16 V-wide (512): " + err);
    ap.emit_unnormalized = true;
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_bf16", t, "FP32"),
          "decode accumulator mode refuses a BF16 out (the kernel writes FP32)");
    gb::TensorTable acc = t;
    acc.view("out", gb::tensor_3d(4ull << 32, ge::kTpcDtFp32, 512u, 16u, 16u));
    const bool ok2 = bind_k(node_of(ap), "mla_dsa_attn_decode_bf16", 16u, acc, p, &err);
    check(ok2 && dtype_of(p, 6) == ge::kTpcDtFp32 && p.tensors[6].dim_0_size == 512u && p.srfs.size() == 8u &&
              p.srfs[5] == 1u,
          "decode accumulator mode binds the FP32 view with emit_unnormalized=1: " + err);
    acc.va("attn_sink", 6ull << 32).va("row_slots", 7ull << 32);
    const bool ok3 = bind_k(node_of(ap), "mla_dsa_attn_decode_sink_bf16", 16u, acc, p, &err);
    check(ok3 && p.tensors.size() == 11u && dtype_of(p, 6) == ge::kTpcDtFp32,
          "decode sink variant inherits the FP32 accumulator binding: " + err);
    gb::TensorTable wrong = t;
    wrong.view("out", gb::tensor_3d(4ull << 32, ge::kTpcDtFp32, 512u, 16u, 16u));
    ap.emit_unnormalized = false;
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_bf16", wrong, "BF16"),
          "decode normalized mode refuses an FP32 out view (the kernel writes BF16)");
}

gb::TensorTable decode_with(const char* name, const gb::TensorArg& view) {
    gb::TensorTable t = decode_out_table();
    t.view(name, view);
    return t;
}

// mla_dsa_attn_decode_bf16.c:1119-1172 stores out {d_v, heads, rows} and out_lse {heads, rows} for every head and row
// the launch runs, clipped by the q view (:273-274, :317-319). An explicit view must cover that box.
void test_decode_output_cover() {
    ge::OpAttentionPayload ap = glm_decode_attention();
    const char*            k  = "mla_dsa_attn_decode_bf16";
    const auto out = [](ge::TpcTensorDataType dt, uint32_t w, uint32_t h, uint32_t rows) {
        return gb::tensor_3d(4ull << 32, dt, w, h, rows);
    };
    const auto lse = [](ge::TpcTensorDataType dt, uint32_t rows) { return gb::tensor_2d(5ull << 32, dt, 16u, rows); };
    const auto refused = [&](const char* name, const gb::TensorArg& view, const char* needle) { // a 16-row launch
        return refused_with(node_of(ap), k, decode_with(name, view), needle, 16u);
    };
    check(refused("out", out(ge::kTpcDtBf16, 256u, 16u, 16u), "cover"), "decode refuses a BF16 out 256 wide for V 512");
    check(refused("out", out(ge::kTpcDtBf16, 512u, 8u, 16u), "cover"), "decode refuses a BF16 out of 8 heads for 16");
    check(refused("out", out(ge::kTpcDtBf16, 512u, 16u, 15u), "cover"), "decode refuses a BF16 out of 15 rows for 16");
    check(refused("out_lse", lse(ge::kTpcDtFp32, 8u), "cover"), "decode refuses an out_lse view of 8 rows for 16");
    check(refused("out_lse", lse(ge::kTpcDtBf16, 16u), "FP32"), "decode refuses a BF16 out_lse view (it is FP32)");
    ge::TpcLaunchParams p;
    std::string         err;
    gb::TensorTable     q8 = decode_with("q", gb::tensor_3d(1ull << 32, ge::kTpcDtBf16, 576u, 16u, 8u));
    q8.view("out", out(ge::kTpcDtBf16, 512u, 16u, 8u));
    check(bind_k(node_of(ap), k, 16u, q8, p, &err), "decode takes an out view of the 8 rows a q view clips to: " + err);
    ap.emit_unnormalized = true;
    check(refused("out", out(ge::kTpcDtFp32, 256u, 16u, 16u), "cover"),
          "decode accumulator mode refuses an FP32 out view 256 wide for V 512");
    check(bind_k(node_of(ap), k, 16u, decode_with("out", out(ge::kTpcDtFp32, 640u, 16u, 16u)), p, &err),
          "decode accumulator mode takes a wider FP32 out view (row pitch 640): " + err);
}

// rope_tail_bf16.c:6: output {D, hpg, groups, T} (grouped=0) or {D, hpg, T, groups} (grouped=1). The binder
// reads the layout off the views; in place means grouped=0; when groups == T both fit and the fact decides.
bool bind_rope(const gb::TensorArg& in, const gb::TensorArg& out, gb::TensorTable t, ge::TpcLaunchParams& p,
               std::string* err) {
    t.view("input", in).va("positions", 0x2000000ull)
        .view("table", gb::tensor_2d(0x3000000ull, ge::kTpcDtFp32, 128u, 4096u)).view("output", out);
    return bind_k(node_of(ge::OpAttentionPayload{}), "rope_tail_bf16", 16u, t, p, err);
}

void test_rope_tail_layouts() {
    ge::TpcLaunchParams p;
    std::string err;
    const auto grouped = [&] { return p.srfs.size() == 3u ? int(p.srfs[1]) : -1; };
    const auto o       = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u); // 1214 o: 2 x 8 heads, 16 rows
    const auto same    = gb::tensor_4d(0x5000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u);
    const auto swapped = gb::tensor_4d(0x5000000ull, ge::kTpcDtBf16, 512u, 8u, 16u, 2u);
    check(bind_rope(o, o, {}, p, &err) && grouped() == 0, "rope_tail in place at 2 groups x 16 rows: grouped=0 " + err);
    check(bind_rope(o, same, {}, p, &err) && grouped() == 0, "rope_tail same-shape output: grouped=0 " + err);
    check(bind_rope(o, swapped, {}, p, &err) && grouped() == 1, "rope_tail {D, hpg, T, g} output: grouped=1 " + err);
    gb::TensorTable g1;
    g1.i32("grouped", 1);
    check(!bind_rope(o, o, g1, p, &err) && err.find("in place") != std::string::npos,
          "rope_tail in place refuses the grouped=1 fact");
    check(!bind_rope(o, same, g1, p, &err) && err.find("contradicts") != std::string::npos,
          "rope_tail refuses a grouped fact the output view contradicts");
    const auto two     = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 2u);
    const auto two_out = gb::tensor_4d(0x5000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 2u);
    check(!bind_rope(two, two_out, {}, p, &err) && err.find("ambiguous") != std::string::npos,
          "rope_tail with groups == T needs the grouped fact");
    check(bind_rope(two, two_out, g1, p, &err) && grouped() == 1, "rope_tail groups == T takes grouped=1 " + err);
    check(!bind_rope(o, gb::tensor_4d(0x5000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 15u), {}, p, &err) &&
              err.find("output view") != std::string::npos,
          "rope_tail refuses an output view of neither layout");
    check(!bind_rope(o, gb::tensor_4d(0x5000000ull, ge::kTpcDtFp32, 512u, 8u, 2u, 16u), {}, p, &err) &&
              err.find("BF16") != std::string::npos,
          "rope_tail refuses a non-BF16 output view");
}

// rope_tail_bf16.c:31-55: each member loads a head's 128-column chunks and stores them back. In place is safe only on
// the identical view; an output overlapping the input any other way, or overlapping itself, lets one member overwrite
// elements another member has yet to read.
void test_rope_tail_aliasing() {
    ge::TpcLaunchParams p;
    std::string         err;
    const auto o      = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u); // row stride 8192
    const auto wide   = gb::tensor_4d_strided(0x1000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u, 512u, 4096u, 16384u);
    const auto next   = gb::tensor_4d(0x1000400ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u); // one head row (1 KiB) on
    const auto shared = gb::tensor_4d_strided(0x5000000ull, ge::kTpcDtBf16, 512u, 8u, 2u, 16u, 512u, 4096u, 0u);
    const auto refused = [&](const gb::TensorArg& in, const gb::TensorArg& out, const char* needle) {
        return !bind_rope(in, out, {}, p, &err) && err.find(needle) != std::string::npos;
    };
    check(refused(o, wide, "overlaps"), "rope_tail refuses the same base with a wider row stride as in place");
    check(refused(wide, o, "overlaps"), "rope_tail refuses the same base with a narrower row stride as in place");
    check(refused(o, next, "overlaps"), "rope_tail refuses an output overlapping the input one head row on");
    check(refused(o, shared, "overlaps itself"), "rope_tail refuses an output whose rows share elements (stride 0)");
    check(bind_rope(o, o, {}, p, &err), "rope_tail still takes the identical view in place: " + err);
}

void test_refusals() {
    ge::OpNormPayload np;
    np.hidden_size = 4096u;
    const auto norm = node_of(np, "pre_mixer_norm");
    gb::TensorTable t;
    t.va("x", 1ull << 32).va("norm_out", 2ull << 32);
    check(refused_with(norm, "rms_norm_bf16", t, "tensor 'gamma' needs a VA or a view"), "missing tensor named");
    gb::TensorTable typo = t;
    typo.va("gamma", 3ull << 32).f32("epsilonn", 1e-5f);
    check(refused_with(norm, "rms_norm_bf16", typo, "fact 'epsilonn' is not a scalar argument"), "misspelt fact");
    gb::TensorTable wrong = t;
    wrong.va("gamma", 3ull << 32).i32("epsilon", 1);
    check(refused_with(norm, "rms_norm_bf16", wrong, "is float in the kernel but was set as int"), "fact type");
    check(refused_with(norm, "layer_norm_bf16", t, "no op rule"), "kernel without an op rule");
    ge::OpAttentionPayload ap;
    ap.num_q_heads_local = 16u;
    ap.head_dim          = 256u;
    gb::TensorTable a;
    a.va("q", 1ull << 32).va("k_cache", 2ull << 32);
    check(refused_with(node_of(ap), "mla_dsa_attn_decode_bf16", a, "'k_cache' needs a view"), "cache needs a view");
    ge::OpRecurrentPayload rp;
    rp.num_heads_local = 32u;
    check(refused_with(node_of(rp), "kda_recurrent", gb::TensorTable(), "lower_bound"), "KDA bound fact required");
}

// ---------------------------------------------------------------------------------------------------------
// CPU plan coverage. The table filler plays the executor: a VA for every tensor parameter, a view for each one
// the binder asked for (learned per op and kernel), the KDA gate bound fact. Model dims come from the graph.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kRows = 8u;
constexpr const char* kRank3 = "#rank3"; // learned fact: this op's kernel takes views of 3 dims

struct Coverage {
    std::map<std::string, std::set<std::string>> views; // "op|kernel" -> tensors the binder needs as views
    std::map<std::string, std::string>           pairs; // "op|kernel" -> "ok <views>", "PENDING ..." or the refusal
    int instances = 0, bound = 0, pending = 0, records = 0, records_bound = 0, records_pending = 0;
    std::set<std::string> record_errors;
};

// A pending kernel (ge::kOptionalTpcKernels: a plan may reference it, a live step refuses it until its ELF loads)
// has no source yet, so no argument layout: its launches are reported by name, not failed.
bool is_pending(const std::string& kernel, const std::string& err) {
    return ge::is_optional_tpc_kernel(kernel) && err.find("no argument layout for " + kernel) != std::string::npos;
}

std::string quoted_after(const std::string& s, const char* key) {
    const size_t p = s.find(key);
    if (p == std::string::npos) return "";
    const size_t b = p + std::char_traits<char>::length(key), e = s.find('\'', b);
    return e == std::string::npos ? "" : s.substr(b, e - b);
}

// The view the executor hands over: rows of the node's own width when its payload names one (RoPE and act quant
// nodes; a KV write's dst ring or blocks and its block table), else a generic {128, 4, 2, rows} (3 dims when the
// kernel takes 3).
gb::TensorArg harness_view(const ge::LayerOpNode& node, const std::string& name, bool rank3, uint64_t va) {
    if (const auto* kp = std::get_if<ge::OpKvWritePayload>(&node.payload)) {
        if (name == "block_tables") return gb::tensor_2d(va, ge::kTpcDtInt32, 4u, kRows);
        const uint32_t rows = kp->mode == 0u ? 128u : 128u / std::max(1u, kp->ratio);
        return gb::tensor_4d(va, ge::kTpcDtBf16, kp->width, rows, 1u, 4u);
    }
    if (const auto* rp = std::get_if<ge::OpRopePayload>(&node.payload)) {
        return gb::tensor_4d(va, ge::kTpcDtBf16, rp->head_dim, rp->heads_local, 1u, kRows);
    }
    if (const auto* qp = std::get_if<ge::OpActQuantPayload>(&node.payload)) {
        return gb::tensor_3d(va, ge::kTpcDtBf16, qp->width, qp->rows_per_token, kRows);
    }
    if (const auto* cp = std::get_if<ge::OpCompressorPayload>(&node.payload)) { // B12's tails: 18 rows, 4 slots
        return gb::tensor_4d(va, ge::kTpcDtFp32, cp->width, 18u, 1u, 4u);
    }
    return rank3 ? gb::tensor_3d(va, ge::kTpcDtBf16, 128u, 4u, 2u * kRows)
                 : gb::tensor_4d(va, ge::kTpcDtBf16, 128u, 4u, 2u, kRows);
}

void fill_table(const ge::LayerOpNode& node, const gb::KernelArgLayout& layout, const std::set<std::string>& views,
                gb::TensorTable& t) {
    uint64_t va = 0x100000000ull;
    for (const auto& a : layout.args) {
        if (a.type != gb::ArgType::Tensor) continue;
        va += 0x10000000ull;
        if (views.count(a.name)) {
            t.view(a.name, harness_view(node, a.name, views.count(kRank3) > 0u, va));
        } else {
            t.va(a.name, va);
        }
    }
    if (layout.kernel == "kda_recurrent") t.f32("lower_bound", -5.0f);
}

void step_facts(gb::OpBindInput& in) {
    in.seqs     = kRows;
    in.hidden   = 4096u;
    in.vocab    = 32000u;
    in.kv_width = 512u;
}

// What a refusal teaches: a tensor that needs a view, or that the kernel takes views of 3 dims. False when it
// teaches nothing new (the refusal stands).
bool learn_view_fact(const std::string& err, std::set<std::string>& views) {
    if (err.find("takes 3 dims") != std::string::npos) return views.insert(kRank3).second;
    const std::string name = quoted_after(err, "tensor '");
    if (name.empty() || err.find("needs a view") == std::string::npos) return false;
    return views.insert(name).second;
}

bool bind_learning(const ge::LayerOpNode& node, const std::string& kernel, std::set<std::string>& views,
                   std::string& err) {
    const gb::KernelArgLayout* layout = gb::LayoutRegistry::builtin().find(kernel);
    if (!layout) {
        err = "no argument layout for " + kernel;
        return false;
    }
    for (int attempt = 0; attempt < 16; ++attempt) {
        gb::TensorTable t;
        fill_table(node, *layout, views, t);
        gb::OpBindInput in;
        in.node    = &node;
        in.kernel  = kernel;
        in.rows    = kRows;
        in.tensors = &t;
        step_facts(in);
        ge::TpcLaunchParams p;
        if (gb::bind_op(in, kImage, p, &err)) return true;
        if (!learn_view_fact(err, views)) return false;
    }
    return false;
}

template <class Fn>
void for_each_node(const ge::LayerGraph& g, Fn fn) {
    for (const auto& n : g.prologue_ops()) fn(n);
    for (const auto& lp : g.layers()) {
        for (const auto& n : lp.ops) fn(n);
    }
    for (const auto& n : g.epilogue_ops()) fn(n);
}

void cover_graph(const ge::LayerGraph& graph, Coverage& cov) {
    for_each_node(graph, [&cov](const ge::LayerOpNode& node) {
        for (const auto& kernel : node.referenced_kernels()) {
            const std::string key = node.name + "|" + kernel;
            std::string       err;
            const bool        ok      = bind_learning(node, kernel, cov.views[key], err);
            const bool        pending = !ok && is_pending(kernel, err);
            ++cov.instances;
            cov.bound += ok ? 1 : 0;
            cov.pending += pending ? 1 : 0;
            std::string seen;
            for (const auto& v : cov.views[key]) seen += (seen.empty() ? "" : ",") + v;
            cov.pairs[key] = ok ? "ok\t" + (seen.empty() ? std::string("-") : seen)
                                : (pending ? "PENDING\t" : "REFUSED\t") + err;
        }
    });
}

// Every TPC dispatch record of a CPU step plan through the executor hook (record -> node lookup included).
void cover_records(const ge::LayerGraph& graph, Coverage& cov) {
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg;
    banz::StepExecutor     exec(graph, mme, reg, sram, cfg);
    banz::StepRequest      req;
    req.decode_rows = kRows;
    const banz::StepExecTrace trace = exec.compile_step_plan(req);
    auto provider = [&cov](const banz::OpDispatchRecord& rec, const ge::LayerOpNode& node, gb::OpBindInput& in,
                           gb::TensorTable& t, std::string* err) {
        const gb::KernelArgLayout* layout = gb::LayoutRegistry::builtin().find(rec.tpc_kernel_name);
        if (!layout && err) *err = "no argument layout for " + rec.tpc_kernel_name;
        if (!layout) return false;
        fill_table(node, *layout, cov.views[node.name + "|" + rec.tpc_kernel_name], t);
        step_facts(in);
        return true;
    };
    const gb::TpcParamsCallback cb = gb::make_tpc_params_cb(graph, provider);
    for (const auto& rec : trace.ops) {
        if (rec.op_kind != banz::StepOpKind::TPC || rec.tpc_kernel_name.empty()) continue;
        ++cov.records;
        ge::TpcLaunchParams p;
        p.kernel_text_hbm_va = kImage.text_va;
        std::string err;
        const bool ok      = cb(rec, p, &err);
        const bool pending = !ok && is_pending(rec.tpc_kernel_name, err);
        cov.records_bound += ok ? 1 : 0;
        cov.records_pending += pending ? 1 : 0;
        if (!ok && !pending) cov.record_errors.insert(rec.op_name + " [" + rec.tpc_kernel_name + "]: " + err);
    }
}

void report(const std::string& id, uint32_t tp, const Coverage& cov, std::ofstream& tsv) {
    std::set<std::string> kernels;
    for (const auto& [key, status] : cov.pairs) {
        kernels.insert(key.substr(key.find('|') + 1));
        tsv << id << '\t' << tp << '\t' << key.substr(0, key.find('|')) << '\t' << key.substr(key.find('|') + 1)
            << '\t' << status << '\n';
    }
    std::printf("%-34s tp%u: %zu kernels, %d op launches bound %d pending %d, step records %d bound %d pending %d\n",
                id.c_str(), tp, kernels.size(), cov.instances, cov.bound, cov.pending, cov.records, cov.records_bound,
                cov.records_pending);
    for (const auto& [key, status] : cov.pairs) {
        if (status.rfind("REFUSED", 0) == 0) std::printf("    refused %s: %s\n", key.c_str(), status.c_str() + 8);
        if (status.rfind("PENDING", 0) == 0) std::printf("    pending %s: %s\n", key.c_str(), status.c_str() + 8);
    }
    for (const auto& e : cov.record_errors) std::printf("    record %s\n", e.c_str());
    check(cov.bound + cov.pending == cov.instances && cov.instances > 0,
          id + ": every op launch of the plan binds, pending kernels excepted");
    check(cov.records_bound + cov.records_pending == cov.records,
          id + ": every TPC step record binds through the executor hook, pending kernels excepted");
}

void cover_spec(const std::string& path, std::ofstream& tsv) {
    ge::ModelGraphSpec spec;
    std::string        err;
    const std::string  id = std::filesystem::path(path).stem().string();
    if (!ge::ModelGraphSpec::load_file(path, spec, &err)) return check(false, "load " + id + ": " + err);
    std::vector<uint32_t> tps = spec.sharding.supported_tp; // TP4 first (cards 0 to 3), then what the spec lists
    std::stable_partition(tps.begin(), tps.end(), [](uint32_t t) { return t == 4u; });
    for (const uint32_t tp : tps) {
        ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(tp, 0u);
        opts.batch_rows         = kRows;
        ge::LayerGraph                graph;
        ge::CompileVerificationReport rep;
        if (!ge::LayerGraph::compile(spec, opts, graph, &rep)) {
            err += " tp" + std::to_string(tp) + ": " + (rep.errors.empty() ? "?" : rep.errors.front());
            continue;
        }
        Coverage cov;
        cover_graph(graph, cov);
        cover_records(graph, cov);
        return report(id, tp, cov, tsv);
    }
    std::printf("%-34s does not compile on this tree:%s\n", id.c_str(), err.c_str());
}

// A pending kernel that gains an argument layout (its source landed) belongs in the canonical list.
void test_pending_kernels_have_no_layout() {
    for (const char* k : ge::kOptionalTpcKernels) {
        check(gb::LayoutRegistry::builtin().find(k) == nullptr,
              std::string(k) + " is pending, so it has no argument layout yet (move it to kCanonicalTpcKernels)");
    }
}

void test_plan_coverage(const std::string& root, const std::vector<std::string>& extra) {
    std::vector<std::string> specs;
    for (const auto& e : std::filesystem::directory_iterator(root + "/models")) {
        const auto p = e.path();
        if (p.extension() == ".json" && p.stem() != "schema") specs.push_back(p.string());
    }
    std::sort(specs.begin(), specs.end());
    specs.insert(specs.end(), extra.begin(), extra.end());
    // The coverage table goes to BANZ_TEST_SCRATCH, never beside the tree; without it the run only checks.
    const char*   scratch = std::getenv("BANZ_TEST_SCRATCH");
    std::ofstream tsv;
    if (scratch != nullptr && *scratch != '\0') {
        std::filesystem::create_directories(scratch);
        tsv.open(std::string(scratch) + "/op_bind_coverage.tsv");
    }
    tsv << "spec\ttp\top\tkernel\tstatus\tviews_or_refusal\n";
    for (const auto& s : specs) cover_spec(s, tsv);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "use: test_kernel_binder_ops <tree root> [extra spec.json ...]\n");
        return 2;
    }
    test_mxfp4_and_argmax();
    test_engram_and_diffusion();
    test_view_driven_kernels();
    test_refusals();
    test_dsv41_attention_kernels();
    test_act_quant_node();
    test_rope_nodes();
    test_fp8_fake_quant_refusals();
    test_fp4_fake_quant_node();
    test_csa_pool_node();
    test_kv_write_node();
    test_kv_write_refusals();
    test_rope_tail_layouts();
    test_rope_tail_aliasing();
    test_decode_output_binding();
    test_decode_output_cover();
    test_pending_kernels_have_no_layout();
    test_plan_coverage(argv[1], std::vector<std::string>(argv + 2, argv + argc));
    std::printf("test_kernel_binder_ops: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
