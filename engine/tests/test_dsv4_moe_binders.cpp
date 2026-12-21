// Op binders for the P1 kernels of the DeepSeek V4.1 1214 (tpc_arg_bind_dsv4_moe.cpp): the FP8 32 x 32 expand,
// the sparse top-6 dispatch and the decode FP4 routed GEMV at TP4 and TP8 sizes; every view checked for dtype, all
// five sizes, row coverage and aliasing; refusals.
// Use: test_dsv4_moe_binders
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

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

bool bind_p1(const char* kernel, uint32_t rows, const gb::TensorTable& t, ge::TpcLaunchParams& p, std::string* err,
          const ge::OpMoeDispatchPayload* moe = nullptr) {
    ge::LayerOpNode node;
    node.name = "dsv4_moe_op";
    if (moe != nullptr) node.payload = *moe;
    gb::OpBindInput in;
    in.node    = &node;
    in.kernel  = kernel;
    in.rows    = rows;
    in.seqs    = rows;
    in.tensors = &t;
    return gb::bind_op(in, kImage, p, err);
}

bool grid_is(const ge::TpcLaunchParams& p, uint32_t g0, uint32_t g1, uint32_t g2) {
    return p.grid_size[0] == g0 && p.grid_size[1] == g1 && p.grid_size[2] == g2;
}

// One FP8 tile: w and scale views at the tile's first row, out at row pitch `pitch` (>= K).
gb::TensorTable fp8_tile(uint32_t k, uint32_t n, uint32_t pitch, uint64_t out_va = 0x9000000000ull) {
    gb::TensorTable t;
    t.view("w", gb::tensor_2d(0x1000000000ull, ge::kTpcDtUint8, k, n));
    t.view("scale", gb::tensor_2d(0x2000000000ull, ge::kTpcDtUint8, k / 32u, n / 32u));
    t.view("out", gb::tensor_2d_strided(out_va, ge::kTpcDtBf16, k, n, pitch));
    return t;
}

gb::TensorTable fp4_tile(uint32_t k, uint32_t n, uint32_t pitch, uint64_t scale_va = 0x2000000000ull) {
    gb::TensorTable t;
    t.view("w", gb::tensor_2d(0x1000000000ull, ge::kTpcDtUint8, k / 2u, n));
    t.view("scale", gb::tensor_2d(scale_va, ge::kTpcDtUint8, k / 32u, n));
    t.view("out", gb::tensor_2d_strided(0x9000000000ull, ge::kTpcDtBf16, k, n, pitch));
    return t;
}

void test_fp4_expand() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k2 = "banz_dsv4_fp4b32_expand_bf16";
    struct Case { const char* what; uint32_t k, n, pitch; };
    const Case cases[] = {{"w1 whole expert", 5120u, 2304u, 5120u}, {"w3 32 row tile", 5120u, 32u, 5120u},
                          {"w2 whole expert", 2304u, 5120u, 2304u}, {"w2 tile at a wider pitch", 2304u, 512u, 2560u}};
    for (const Case& c : cases) {
        const bool ok = bind_p1(k2, 1u, fp4_tile(c.k, c.n, c.pitch), p, &err);
        check(ok && p.tensors[0].dim_0_size == c.k / 2u && p.tensors[1].dim_0_size == c.k / 32u &&
                  p.tensors[2].dim_1_stride == c.pitch && p.srfs.empty() && grid_is(p, c.k / 256u, c.n / 32u, 1u),
              std::string("fp4 expand ") + c.what + ": views as given, no SRF, grid {K/256, n/32}: " + err);
    }
    check(!bind_p1(k2, 1u, fp4_tile(1000u, 64u, 1000u), p, &err), "fp4 expand: K off the 256 grid is refused");
    check(!bind_p1(k2, 1u, fp4_tile(5120u, 48u, 5120u), p, &err), "fp4 expand: n off the 32 grid is refused");
    check(!bind_p1(k2, 1u, fp4_tile(2304u, 64u, 2048u), p, &err), "fp4 expand: an out pitch below K is refused");
    check(!bind_p1(k2, 1u, fp4_tile(5120u, 64u, 5120u, 0x2000000002ull), p, &err),
          "fp4 expand: a scale view off 4 bytes is refused (word loads)");
    gb::TensorTable alias = fp4_tile(5120u, 64u, 5120u);
    alias.view("out", gb::tensor_2d(0x1000000000ull, ge::kTpcDtBf16, 5120u, 64u));
    check(!bind_p1(k2, 1u, alias, p, &err), "fp4 expand: out over the packed weights is refused");
}

void test_fp8_expand_shapes() {
    ge::TpcLaunchParams p;
    std::string err;
    struct Case { const char* what; uint32_t k, n, pitch; };
    const Case cases[] = {{"TP4 wq_a", 5120u, 1280u, 5120u}, {"TP4 wq_b", 1280u, 8192u, 1280u},
                          {"TP4 wo_b", 2048u, 5120u, 2048u}, {"TP4 shared w2 piece K 576", 576u, 5120u, 2304u},
                          {"TP8 wq_b", 1280u, 4096u, 1280u}, {"TP8 wo_b", 1024u, 5120u, 1024u},
                          {"TP8 shared w1 piece", 5120u, 288u, 5120u}, {"TP8 shared w2 piece K 288", 288u, 5120u, 2304u}};
    for (const Case& c : cases) {
        const bool ok = bind_p1("banz_dsv4_fp8b32_expand_bf16", 1u, fp8_tile(c.k, c.n, c.pitch), p, &err);
        check(ok && p.tensors[0].dim_0_size == c.k && p.tensors[1].dim_0_size == c.k / 32u &&
                  p.tensors[1].dim_1_size == c.n / 32u && p.tensors[2].dim_1_stride == c.pitch,
              std::string("fp8 expand ") + c.what + ": views bound as given: " + err);
        check(ok && p.srfs.empty() && grid_is(p, (c.k + 127u) / 128u, c.n / 32u, 1u),
              std::string("fp8 expand ") + c.what + ": no SRF, grid {ceil(K/128), n/32}");
    }
}

void test_fp8_expand_refusals() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k1 = "banz_dsv4_fp8b32_expand_bf16";
    gb::TensorTable fast = fp8_tile(5120u, 1280u, 5120u);
    fast.u32("mode", 1u);
    check(!bind_p1(k1, 1u, fast, p, &err), "fp8 expand: mode 1 (FP8 subnormals flushed on the card) is refused");
    check(!bind_p1(k1, 1u, fp8_tile(1000u, 1280u, 1000u), p, &err), "fp8 expand: K off the 32 grid is refused");
    check(!bind_p1(k1, 1u, fp8_tile(5120u, 1000u, 5120u), p, &err), "fp8 expand: n off the 32 grid is refused");
    check(!bind_p1(k1, 1u, fp8_tile(576u, 5120u, 512u), p, &err), "fp8 expand: an out row pitch below K is refused");
    check(!bind_p1(k1, 1u, fp8_tile(5120u, 1280u, 5120u, 0x1000100000ull), p, &err),
          "fp8 expand: an out view overlapping w is refused");
    gb::TensorTable bad_scale = fp8_tile(5120u, 1280u, 5120u);
    bad_scale.view("scale", gb::tensor_2d(0x2000000000ull, ge::kTpcDtUint8, 160u, 1280u));
    check(!bind_p1(k1, 1u, bad_scale, p, &err), "fp8 expand: a per-row scale view (FP4 layout) is refused");
    gb::TensorTable bf16_w = fp8_tile(5120u, 1280u, 5120u);
    bf16_w.view("w", gb::tensor_2d(0x1000000000ull, ge::kTpcDtBf16, 5120u, 1280u));
    check(!bind_p1(k1, 1u, bf16_w, p, &err), "fp8 expand: a BF16 weight view (a BF16 copy) is refused");
    gb::TensorTable no_view;
    no_view.va("w", 0x1000000000ull).va("scale", 0x2000000000ull).va("out", 0x9000000000ull);
    check(!bind_p1(k1, 1u, no_view, p, &err), "fp8 expand: VAs without tile views are refused");
}

ge::OpMoeDispatchPayload moe_payload(uint32_t tp, uint32_t rank) {
    ge::OpMoeDispatchPayload m;
    m.n_routed_experts = 384u;
    m.n_local_experts  = 384u / tp;
    m.top_k            = 6u;
    m.moe_inter_local  = 2304u;
    m.ep_rank          = rank;
    return m;
}

gb::TensorTable dispatch_vas() {
    gb::TensorTable t;
    uint64_t va = 0x1000000ull;
    for (const char* n : {"topk_ids", "topk_w", "owner", "seg", "row_tok", "row_w", "slot_row"})
        t.va(n, va += 0x1000000ull);
    return t;
}

void test_dispatch() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k3 = "banz_dsv4_moe_dispatch_i32";
    for (uint32_t tp : {4u, 8u}) {
        const ge::OpMoeDispatchPayload m = moe_payload(tp, tp - 1u);
        const bool ok = bind_p1(k3, 16u, dispatch_vas(), p, &err, &m);
        check(ok && p.tensors[2].dim_0_size == 384u && p.tensors[3].dim_0_size == 384u / tp + 1u &&
                  p.tensors[4].dim_0_size == 96u && p.tensors[6].dim_1_size == 16u,
              "dispatch TP" + std::to_string(tp) + ": owner {384}, seg {L + 1}, rows {6 x 16}: " + err);
        check(ok && p.srfs == std::vector<uint32_t>{6u, 384u / tp} && grid_is(p, 1u, 1u, 1u),
              "dispatch TP" + std::to_string(tp) + ": top_k 6, n_local 384 / tp, one member");
    }
    const ge::OpMoeDispatchPayload tp4 = moe_payload(4u, 0u);
    gb::TensorTable bucket = dispatch_vas();
    bucket.view("row_tok", gb::tensor_1d(0x7000000000ull, ge::kTpcDtInt32, 128u));
    bucket.view("row_w", gb::tensor_1d(0x7100000000ull, ge::kTpcDtFp32, 128u));
    check(bind_p1(k3, 16u, bucket, p, &err, &tp4) && p.tensors[4].dim_0_size == 128u && p.tensors[5].dim_0_size == 128u,
          "dispatch: a padded row bucket (128 >= 6 x 16) binds from the row views: " + err);
    gb::TensorTable short_rows = dispatch_vas();
    short_rows.view("row_tok", gb::tensor_1d(0x7000000000ull, ge::kTpcDtInt32, 64u));
    check(!bind_p1(k3, 16u, short_rows, p, &err, &tp4), "dispatch: row_tok below top_k x rows is refused");
    gb::TensorTable alias = dispatch_vas();
    alias.va("row_w", 0x4000000ull);  // the seg buffer
    check(!bind_p1(k3, 16u, alias, p, &err, &tp4), "dispatch: row_w aliasing seg is refused");
    gb::TensorTable owner8 = dispatch_vas();
    owner8.view("owner", gb::tensor_1d(0x7200000000ull, ge::kTpcDtInt32, 48u));
    check(!bind_p1(k3, 16u, owner8, p, &err, &tp4), "dispatch: an owner view not covering all 384 experts is refused");
    check(!bind_p1(k3, 16u, dispatch_vas(), p, &err), "dispatch: no MoE payload is refused");
    ge::OpMoeDispatchPayload wide = moe_payload(1u, 0u);
    check(!bind_p1(k3, 16u, dispatch_vas(), p, &err, &wide) && err.find("unpack_sram") != std::string::npos,
          "dispatch: 384 local experts (a TP-sharded pack) is refused, naming the kernel mode that runs it: " + err);
}

// The pack's expert window spacing (rank 0 TOC: one local expert every 18,800,640 bytes, w3 12,533,760 after w1).
constexpr uint32_t kExpertStride = 18800640u, kW3Offset = 12533760u;

gb::TensorTable gemv_table(uint32_t k, uint32_t nh, uint32_t parts, uint32_t slots) {
    gb::TensorTable t;
    t.va("x", 0x100000000ull).va("seg", 0x200000000ull).va("row_tok", 0x300000000ull).va("out", 0x400000000ull);
    t.view("w", gb::tensor_4d_strided(0x1000000000ull, ge::kTpcDtUint8, k / 2u, nh, parts, slots, k / 2u, kW3Offset,
                                      kExpertStride));
    t.view("scale", gb::tensor_4d_strided(0x1000000000ull - 368640ull, ge::kTpcDtUint8, k / 32u, nh, parts, slots,
                                          k / 32u, kW3Offset, kExpertStride));
    return t;
}

void test_gemv() {
    ge::TpcLaunchParams p;
    std::string err;
    const char* k2b = "banz_dsv4_fp4_rgemv_bf16";
    const ge::OpMoeDispatchPayload tp4 = moe_payload(4u, 0u), tp8 = moe_payload(8u, 7u);
    const bool w13 = bind_p1(k2b, 16u, gemv_table(5120u, 2304u, 2u, 96u), p, &err, &tp4);
    check(w13 && p.tensors[0].dim_1_size == 16u && p.tensors[1].dim_3_size == 96u &&
              p.tensors[1].dim_3_stride == kExpertStride && p.tensors[5].dim_0_size == 4608u &&
              p.tensors[5].dim_1_size == 96u && p.srfs == std::vector<uint32_t>{0u} && grid_is(p, 144u, 1u, 1u),
          "fp4 GEMV TP4 w13: w1 and w3 of 96 local experts at the pack spacing, out {4608, 6 x 16}: " + err);
    gb::TensorTable w2 = gemv_table(2304u, 5120u, 1u, 48u);
    w2.u32("x_by_row", 1u);
    const bool down = bind_p1(k2b, 16u, w2, p, &err, &tp8);
    check(down && p.tensors[0].dim_0_size == 2304u && p.tensors[0].dim_1_size == 96u && p.srfs[0] == 1u &&
              grid_is(p, 160u, 1u, 1u),
          "fp4 GEMV TP8 w2: 48 local experts, x by routed row {2304, 96}, grid 5120 / 32: " + err);
    check(!bind_p1(k2b, 16u, gemv_table(5120u, 2304u, 2u, 96u), p, &err, &tp8),
          "fp4 GEMV: a 96 slot window under a TP8 payload (48 local experts) is refused");
    gb::TensorTable packed = gemv_table(5120u, 2304u, 2u, 96u);
    packed.view("w", gb::tensor_4d_strided(0x1000000000ull, ge::kTpcDtUint8, 2560u, 2304u, 2u, 96u, 2560u, kW3Offset,
                                           kW3Offset));
    check(!bind_p1(k2b, 16u, packed, p, &err, &tp4), "fp4 GEMV: an expert stride that overlaps w3 is refused");
    gb::TensorTable alias = gemv_table(5120u, 2304u, 2u, 96u);
    alias.va("out", 0x1000000000ull + 4096ull);
    check(!bind_p1(k2b, 16u, alias, p, &err, &tp4), "fp4 GEMV: out aliasing the expert window is refused");
    check(!bind_p1(k2b, 16u, gemv_table(5000u, 2304u, 2u, 96u), p, &err, &tp4), "fp4 GEMV: K off the 256 grid is refused");
    check(!bind_p1(k2b, 16u, gemv_table(5120u, 2304u, 2u, 96u), p, &err), "fp4 GEMV: no MoE payload is refused");
}

} // namespace

int main() {
    test_fp8_expand_shapes();
    test_fp8_expand_refusals();
    test_fp4_expand();
    test_dispatch();
    test_gemv();
    std::printf("test_dsv4_moe_binders: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
