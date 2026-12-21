// Op binders for the DeepSeek V4.1 kernels (kernels/src/banz_dsv4_*.c): shapes, SRFs and grids of the eight rules
// at 1214 sizes and 16-lane row counts, fact and view overrides, and refusals.
// Use: test_dsv4_binders
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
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
constexpr uint64_t kViewVa = 0x9000000ull;

bool bind_dsv4(const char* kernel, uint32_t rows, const gb::TensorTable& t, ge::TpcLaunchParams& p, std::string* err,
               uint32_t hidden = 0u, uint32_t vocab = 0u, const ge::OpMoeDispatchPayload* moe = nullptr) {
    ge::LayerOpNode node;
    node.name = "dsv4_op";
    if (moe != nullptr) node.payload = *moe;
    gb::OpBindInput in;
    in.node    = &node;
    in.kernel  = kernel;
    in.rows    = rows;
    in.seqs    = rows;
    in.hidden  = hidden;
    in.vocab   = vocab;
    in.tensors = &t;
    return gb::bind_op(in, kImage, p, err);
}

bool grid_is(const ge::TpcLaunchParams& p, uint32_t g0, uint32_t g1, uint32_t g2) {
    return p.grid_size[0] == g0 && p.grid_size[1] == g1 && p.grid_size[2] == g2;
}

gb::TensorTable vas(std::initializer_list<const char*> names) {
    gb::TensorTable t;
    uint64_t va = 0x1000000ull;
    for (const char* n : names) t.va(n, va += 0x1000000ull);
    return t;
}

void test_swiglu() {
    ge::TpcLaunchParams p;
    std::string err;
    gb::TensorTable t = vas({"gate_up", "route_w"});
    t.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 2304u, 80u));
    const bool ok = bind_dsv4("banz_dsv4_swiglu_q32_bf16", 80u, t, p, &err);
    check(ok && p.tensors[0].dim_0_size == 4608u && p.tensors[2].dim_0_size == 2304u && p.tensors[2].dim_1_size == 80u,
          "swiglu q32: gate_up [2I, R], out [I, R] from the 'out' view: " + err);
    check(ok && p.srfs == std::vector<uint32_t>{gb::f2u(10.0f), 1u} && grid_is(p, 18u, 80u, 1u),
          "swiglu q32: limit 10, routed rows, grid {I/128, R}");
    gb::TensorTable shared = vas({"gate_up", "route_w"});
    shared.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 2304u, 16u)).i32("use_weight", 0);
    check(bind_dsv4("banz_dsv4_swiglu_q32_bf16", 16u, shared, p, &err) && p.srfs[1] == 0u,
          "swiglu q32: the use_weight fact turns the routing weight off (shared expert)");
    check(!bind_dsv4("banz_dsv4_swiglu_q32_bf16", 16u, vas({"gate_up", "route_w", "out"}), p, &err),
          "swiglu q32: no 'out' view and no MoE payload is refused");
}

void test_norm() {
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok =
        bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 16u, vas({"x", "pre", "weight", "out", "out_q"}), p, &err, 5120u);
    check(ok && p.tensors[0].dim_1_size == 4u && p.tensors[0].dim_2_size == 16u && p.tensors[4].dim_0_size == 5120u,
          "hc norm: x [D, 4, R] and out_q [D, R] at hidden 5120: " + err);
    check(ok && p.srfs == std::vector<uint32_t>{gb::f2u(1e-20f), 7u} && grid_is(p, 16u, 1u, 1u),
          "hc norm: eps 1e-20, flags 7, one member per row");
    gb::TensorTable one = vas({"x", "pre", "out", "out_q"});
    one.view("weight", gb::tensor_1d(kViewVa, ge::kTpcDtBf16, 1280u)).u32("flags", 6u);
    check(bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 5u, one, p, &err, 5120u) && p.tensors[0].dim_0_size == 1280u &&
              p.tensors[0].dim_1_size == 5u && p.srfs[1] == 6u,
          "hc norm: one stream at the 'weight' view width (q_norm 1280): " + err);
    gb::TensorTable odd = vas({"x", "pre", "out", "out_q"});
    odd.view("weight", gb::tensor_1d(kViewVa, ge::kTpcDtBf16, 1000u));
    check(!bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 5u, odd, p, &err), "hc norm: a width off the 128 grid is refused");
    gb::TensorTable none = vas({"x", "pre", "weight", "out", "out_q"});
    gb::TensorTable wild = vas({"x", "pre", "weight", "out", "out_q"});
    none.u32("flags", 1u);
    wild.u32("flags", 15u);
    check(!bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 5u, none, p, &err, 5120u) &&
              !bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 5u, wild, p, &err, 5120u),
          "hc norm: flags with no output bit (1) or an unknown bit (15) are refused");
}

void test_router() {
    ge::TpcLaunchParams p;
    std::string err;
    const auto table = [] { return vas({"logits", "bias", "bias_vl", "is_image", "topk_ids", "topk_w"}); };
    const bool ok = bind_dsv4("banz_dsv4_router_f32", 80u, table(), p, &err);
    check(ok && p.tensors[0].dim_0_size == 384u && p.tensors[4].dim_0_size == 6u && p.tensors[5].dim_1_size == 80u,
          "router: logits [384, N], ids and weights [6, N]: " + err);
    check(ok && p.srfs == std::vector<uint32_t>{6u, gb::f2u(1.0f), gb::f2u(1.5f), 1u, 1u} && grid_is(p, 80u, 1u, 1u),
          "router: top 6, temp 1, scale 1.5, bias_vl on, renorm on");
    gb::TensorTable dspark = vas({"bias", "bias_vl", "is_image", "topk_ids", "topk_w"});
    dspark.view("logits", gb::tensor_2d(kViewVa, ge::kTpcDtFp32, 128u, 7u)).u32("top_k", 3u);
    check(bind_dsv4("banz_dsv4_router_f32", 7u, dspark, p, &err) && p.tensors[0].dim_0_size == 128u &&
              p.srfs[0] == 3u,
          "router: DSpark 128 experts from the logits view, top 3 by fact: " + err);
    check(!bind_dsv4("banz_dsv4_router_f32", 7u, table().u32("top_k", 17u), p, &err),
          "router: top_k above 16 is refused");
}

void test_engram() {
    ge::TpcLaunchParams p;
    std::string err;
    const bool ok =
        bind_dsv4("banz_dsv4_engram_gate_bf16", 12u, vas({"x", "kv", "qk_w", "mask", "out"}), p, &err, 5120u);
    check(ok && p.tensors[1].dim_0_size == 25600u && p.tensors[2].dim_1_size == 4u && grid_is(p, 4u, 12u, 1u),
          "engram: kv [5 D, T], qk_w [D, 4], grid {4, T}: " + err);
    check(ok && p.srfs[1] == gb::f2u(static_cast<float>(1.0 / std::sqrt(5120.0))), "engram: inv_sqrt_d from hidden");
}

void test_combine() {
    ge::TpcLaunchParams p;
    std::string err;
    gb::TensorTable t = vas({"slot_row", "slot_eid", "y", "shared", "out"});
    t.view("route_out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 5120u, 480u));
    const bool ok = bind_dsv4("banz_dsv4_moe_combine_f32", 80u, t, p, &err, 5120u);
    check(ok && p.tensors[0].dim_1_size == 480u && p.tensors[3].dim_0_size == 5120u && grid_is(p, 40u, 80u, 1u),
          "combine: route_out view, y [D, N] F32, grid {D/128, N}: " + err);
    check(!bind_dsv4("banz_dsv4_moe_combine_f32", 80u, vas({"slot_row", "slot_eid", "y", "shared", "out"}), p, &err,
                     5120u),
          "combine: route_out without a view is refused (the executor owns its rows)");
    t.u32("top_k", 0u);
    check(!bind_dsv4("banz_dsv4_moe_combine_f32", 80u, t, p, &err, 5120u), "combine: top_k 0 is refused");
}

void test_argmax_part() {
    ge::TpcLaunchParams p;
    std::string err;
    gb::TensorTable t = vas({"logits", "indices", "nan_idx"});
    t.view("maxima", gb::tensor_3d(kViewVa, ge::kTpcDtFp32, 1u, 96u, 16u));
    t.i32("part_offset", 48).i32("vocab_offset", 64640);
    const bool ok = bind_dsv4("banz_dsv4_argmax_part_f32", 16u, t, p, &err, 0u, 32320u);
    check(ok && p.tensors[0].dim_0_size == 32320u && p.tensors[1].dim_1_size == 96u && grid_is(p, 24u, 16u, 1u),
          "argmax part: shard [32320, R], partials [1, 96, R], grid {24, R}: " + err);
    check(ok && p.srfs == std::vector<uint32_t>{24u, 48u, 64640u}, "argmax part: rank 2 offsets from facts");
    gb::TensorTable small = vas({"logits", "indices", "nan_idx"});
    small.view("maxima", gb::tensor_3d(kViewVa, ge::kTpcDtFp32, 1u, 16u, 16u));
    check(!bind_dsv4("banz_dsv4_argmax_part_f32", 16u, small, p, &err, 0u, 32320u),
          "argmax part: a 'maxima' view with fewer slots than parts is refused");
}

// The three partial buffers of one TP4 rank as executor views of the gathered [1, slots, 16] buffer.
gb::TensorTable argmax_views(uint32_t slots, int32_t part_offset, int32_t vocab_offset) {
    gb::TensorTable t = vas({"logits"});
    t.view("maxima", gb::tensor_3d(kViewVa, ge::kTpcDtFp32, 1u, slots, 16u));
    t.view("indices", gb::tensor_3d(kViewVa + 0x100000ull, ge::kTpcDtInt32, 1u, slots, 16u));
    t.view("nan_idx", gb::tensor_3d(kViewVa + 0x200000ull, ge::kTpcDtInt32, 1u, slots, 16u));
    t.i32("part_offset", part_offset).i32("vocab_offset", vocab_offset);
    return t;
}

void test_argmax_bounds() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k = "banz_dsv4_argmax_part_f32";
    const bool ok = bind_dsv4(k, 16u, argmax_views(96u, 72, 96960), p, &err, 0u, 32320u);
    check(ok && p.srfs == std::vector<uint32_t>{24u, 72u, 96960u} && p.tensors[2].dim_1_size == 96u,
          "argmax part: rank 3 binds into three 96-slot views: " + err);
    gb::TensorTable rank3 = vas({"logits", "maxima", "indices", "nan_idx"});
    rank3.i32("part_offset", 72).i32("vocab_offset", 96960);
    check(!bind_dsv4(k, 16u, rank3, p, &err, 0u, 32320u),
          "argmax part: rank 3 (part_offset 72) without views of the gathered buffer is refused");
    gb::TensorTable mixed = vas({"logits", "nan_idx"});
    mixed.view("maxima", gb::tensor_3d(kViewVa, ge::kTpcDtFp32, 1u, 96u, 16u));
    mixed.view("indices", gb::tensor_3d(kViewVa + 0x100000ull, ge::kTpcDtInt32, 1u, 24u, 16u));
    check(!bind_dsv4(k, 16u, mixed, p, &err, 0u, 32320u),
          "argmax part: a 96-slot maxima view beside a 24-slot indices view is refused");
    check(!bind_dsv4(k, 16u, argmax_views(96u, 80, 0), p, &err, 0u, 32320u),
          "argmax part: part_offset + parts above the slots is refused");
    check(!bind_dsv4(k, 16u, argmax_views(96u, -24, 0), p, &err, 0u, 32320u) &&
              !bind_dsv4(k, 16u, argmax_views(96u, 0, -1), p, &err, 0u, 32320u),
          "argmax part: negative part or vocab offsets are refused");
    check(!bind_dsv4(k, 16u, argmax_views(96u, 0, 16777000), p, &err, 0u, 32320u),
          "argmax part: vocab ids past 2^24 (inexact in FP32 lanes) are refused");
}

void test_shared_expert() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k = "banz_dsv4_swiglu_q32_bf16";
    ge::OpMoeDispatchPayload moe{};
    moe.moe_inter_local = 576u;
    gb::TensorTable raw = vas({"gate_up", "route_w", "out"});
    raw.i32("use_weight", 0);
    check(!bind_dsv4(k, 16u, raw, p, &err, 0u, 0u, &moe),
          "shared expert: raw addresses beside a 576-wide routed payload are refused (no payload width)");
    gb::TensorTable narrow = vas({"gate_up", "route_w"});
    narrow.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 576u, 16u)).i32("use_weight", 0);
    check(!bind_dsv4(k, 16u, narrow, p, &err), "shared expert: a 576-wide out view is refused (1214 replicates 2304)");
    gb::TensorTable wide = vas({"route_w"});
    wide.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 2304u, 16u)).i32("use_weight", 0);
    wide.view("gate_up", gb::tensor_2d(kViewVa + 0x1000000ull, ge::kTpcDtBf16, 4608u, 16u));
    check(bind_dsv4(k, 16u, wide, p, &err), "shared expert: out 2304 and gate_up 4608 views bind: " + err);
    gb::TensorTable odd = vas({"route_w"});
    odd.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 2304u, 16u)).i32("use_weight", 0);
    odd.view("gate_up", gb::tensor_2d(kViewVa + 0x1000000ull, ge::kTpcDtBf16, 1152u, 16u));
    check(!bind_dsv4(k, 16u, odd, p, &err), "shared expert: a gate_up view off [2 I, R] is refused");
    gb::TensorTable routed = vas({"gate_up", "route_w"});
    routed.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 2304u, 16u));
    check(!bind_dsv4(k, 16u, routed, p, &err, 0u, 0u, &moe),
          "routed expert: an out view off the payload's 576 width is refused");
}

void test_view_checks() {
    ge::TpcLaunchParams p;
    std::string err;
    gb::TensorTable few = vas({"bias", "bias_vl", "is_image", "topk_ids", "topk_w"});
    few.view("logits", gb::tensor_2d(kViewVa, ge::kTpcDtFp32, 4u, 7u));
    check(!bind_dsv4("banz_dsv4_router_f32", 7u, few, p, &err), "router: top_k 6 above 4 experts is refused");
    gb::TensorTable norm = vas({"x", "pre", "weight", "out_q"});
    norm.view("out", gb::tensor_2d(kViewVa, ge::kTpcDtBf16, 1280u, 16u));
    check(!bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 16u, norm, p, &err, 5120u),
          "hc norm: an out view off [D, R] is refused");
    gb::TensorTable comb = vas({"slot_row", "slot_eid", "y", "shared", "out"});
    comb.view("route_out", gb::tensor_2d(kViewVa, ge::kTpcDtFp32, 5120u, 480u));
    check(!bind_dsv4("banz_dsv4_moe_combine_f32", 80u, comb, p, &err, 5120u),
          "combine: an F32 route_out view is refused (the kernel reads BF16 rows)");
    gb::TensorTable lg = vas({"maxima", "indices", "nan_idx"});
    lg.view("logits", gb::tensor_2d(kViewVa, ge::kTpcDtFp32, 32320u, 8u));
    check(!bind_dsv4("banz_dsv4_argmax_part_f32", 16u, lg, p, &err),
          "argmax part: an 8-row logits view at 16 rows is refused");
}

} // namespace

// Step 4 rules: the FP32 hc mixes, this rank's dense slots, the dense local rows of the routed SwiGLU and the
// combine, and the Sinkhorn pre_t layout the collapse norm reads.
ge::OpMoeDispatchPayload dense_moe(uint32_t local, uint32_t rank) {
    ge::OpMoeDispatchPayload moe{};
    moe.n_routed_experts = 384u;
    moe.n_local_experts  = local;
    moe.top_k            = 6u;
    moe.moe_inter_local  = 2304u;
    moe.ep_rank          = rank;
    moe.dense_local_rows = true;
    return moe;
}

void test_step4_rules() {
    ge::TpcLaunchParams p;
    std::string         err;
    check(bind_dsv4("banz_dsv4_hc_mixes_f32", 8u, vas({"x", "fn", "mixes", "ms"}), p, &err, 5120u) &&
              p.tensors[0].dim_0_size == 20480u && p.tensors[1].dim_1_size == 24u && p.tensors[2].dim_0_size == 8u &&
              p.tensors[2].dim_1_size == 24u && grid_is(p, 3u, 8u, 1u),
          "hc mixes: x [20480, 8], fn [20480, 24], mixes token fastest [8, 24], members {3, 8}: " + err);
    check(!bind_dsv4("banz_dsv4_hc_mixes_f32", 8u, vas({"x", "fn", "mixes", "ms"}), p, &err, 100u),
          "hc mixes: a stream width off the 128 grid is refused");
    const ge::OpMoeDispatchPayload rank3 = dense_moe(96u, 3u);
    check(bind_dsv4("banz_dsv4_moe_slots_f32", 5u, vas({"topk_ids", "topk_w", "route_w", "slot_row"}), p, &err, 0u,
                    0u, &rank3) &&
              p.tensors[2].dim_0_size == 96u && p.tensors[2].dim_1_size == 5u && p.tensors[3].dim_0_size == 6u,
          "moe slots: route_w [96, 5] and slot_row [6, 5] on rank 3 of 4: " + err);
    const ge::OpMoeDispatchPayload off = dense_moe(96u, 4u), odd = dense_moe(100u, 0u);
    check(!bind_dsv4("banz_dsv4_moe_slots_f32", 5u, vas({"topk_ids", "topk_w", "route_w", "slot_row"}), p, &err,
                     0u, 0u, &off) &&
              !bind_dsv4("banz_dsv4_moe_slots_f32", 5u, vas({"topk_ids", "topk_w", "route_w", "slot_row"}), p, &err,
                         0u, 0u, &odd),
          "moe slots: a rank outside the world and experts that do not split evenly are refused");
    // A TP-sharded rank holds all 384 experts under their own ids: one owner world, shift 0, rank 0.
    const ge::OpMoeDispatchPayload all = dense_moe(384u, 0u);
    check(bind_dsv4("banz_dsv4_moe_slots_f32", 5u, vas({"topk_ids", "topk_w", "route_w", "slot_row"}), p, &err, 0u,
                    0u, &all) &&
              p.tensors[2].dim_0_size == 384u && p.tensors[2].dim_1_size == 5u &&
              p.srfs == (std::vector<uint32_t>{6u, 0u, 0u}),
          "moe slots: route_w [384, 5] for a rank that holds every expert (top_k 6, rank 0, shift 0): " + err);
    ge::OpMoeDispatchPayload over = dense_moe(385u, 0u);
    over.n_routed_experts         = 385u;
    check(!bind_dsv4("banz_dsv4_moe_slots_f32", 5u, vas({"topk_ids", "topk_w", "route_w", "slot_row"}), p, &err,
                     0u, 0u, &over) &&
              err.find("at most 384 local experts") != std::string::npos,
          "moe slots: more local experts than the kernel's 384 are refused naming the bound: " + err);
    check(bind_dsv4("banz_dsv4_swiglu_q32_bf16", 5u, vas({"gate_up", "route_w", "out"}), p, &err, 0u, 0u, &rank3) &&
              p.tensors[0].dim_0_size == 4608u && p.tensors[0].dim_1_size == 480u && p.tensors[1].dim_0_size == 480u,
          "routed SwiGLU: 96 dense local rows a token, [4608, 480]: " + err);
    check(bind_dsv4("banz_dsv4_moe_combine_f32", 5u, vas({"route_out", "slot_row", "slot_eid", "y", "shared", "out"}),
                    p, &err, 5120u, 0u, &rank3) &&
              p.tensors[0].dim_0_size == 5120u && p.tensors[0].dim_1_size == 480u,
          "combine: the dense local route_out rows [5120, 480] bind without a view: " + err);
    check(bind_dsv4("banz_dsv4_hc_norm_q32_bf16", 5u, vas({"x", "pre", "weight", "out", "out_q"}), p, &err, 5120u) &&
              p.tensors[1].dim_0_size == 5u && p.tensors[1].dim_1_size == 4u,
          "hc norm: the pre mix is the Sinkhorn pre_t, token fastest [5, 4]: " + err);
}

int main() {
    test_swiglu();
    test_norm();
    test_router();
    test_engram();
    test_combine();
    test_argmax_part();
    test_argmax_bounds();
    test_shared_expert();
    test_view_checks();
    test_step4_rules();
    std::printf("test_dsv4_binders: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
