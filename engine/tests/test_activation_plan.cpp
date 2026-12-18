// CTest test_activation_plan (docs/plans/dsv41-step-driver.md steps 2 and 4): the activation plan of the DeepSeek V4.1 Flash
// 1214 TP4 two-layer step over today's lowering, decode 8 and a split prefill of 37, with no card. The gap and
// unrouted lists are exact, so a lowering change that adds a producer or a record shows up here first.
#include "banz/activation_plan.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace bd  = banz::binders;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr uint64_t kArenaVa  = 0x0000004000000000ull;
constexpr uint64_t kWeightVa = 0x0000006000000000ull;

struct Step {
    ge::LayerGraph      graph;
    banz::StepExecTrace trace;
    uint32_t            seqs = 1u;
};

// DeepSeek's FP8 linears return BF16 (model.py), so its step turns the GLM FP8 GEMM output off; `fp8_out` keeps it.
bool compile_step(const std::string& root, uint32_t decode, uint32_t prefill, Step& s, bool fp8_out = false) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) {
        std::printf("FAIL load: %s\n", err.c_str());
        return false;
    }
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(4u, 0u);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.batch_rows         = 32u;
    opts.context_len        = 4096u;
    ge::CompileVerificationReport rep{};
    if (!ge::LayerGraph::compile(spec, opts, s.graph, &rep) || !rep.ok) return false;
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size         = 4u;
    cfg.enable_mme_fp8_out = fp8_out;
    banz::StepExecutor planner(s.graph, mme, reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows          = decode;
    req.prefill_chunk_tokens = prefill;
    s.trace = planner.compile_step_plan(req);
    s.seqs  = decode > 0u ? decode : 1u;
    return s.trace.ok;
}

// The caller-owned layouts: a dense test KV, its block table, the decode metadata and a RoPE table, outside the arena.
// The KV owner makes every row of a launch one query with its own metadata (decode, MTP verify and a split prefill
// alike), so it sets the attention's query count to the launch's rows.
bd::TensorProvider test_external() {
    return [](const banz::OpDispatchRecord& rec, const ge::LayerOpNode&, bd::OpBindInput& in, bd::TensorTable& t,
              std::string*) {
        if (rec.tpc_kernel_name == "rope_tail_bf16") {
            t.view("table", bd::tensor_2d(0x0000007000000000ull, ge::kTpcDtFp32, 64u, 4096u));
        }
        if (rec.tpc_kernel_name == ge::kDsv41KvWriteKernel) { // the window ring of 128 rows, one chat slot
            t.view("dst", bd::tensor_4d(0x0000007600000000ull, ge::kTpcDtBf16, 512u, 128u, 1u, 1u));
        }
        if (rec.tpc_kernel_name != "mla_dsa_attn_decode_sink_bf16") return true;
        const uint32_t rows = std::max(1u, rec.rows);
        in.seqs             = rows;
        t.view("k_cache", bd::tensor_3d(0x0000007100000000ull, ge::kTpcDtBf16, 512u, 256u, rows));
        t.view("v_cache", bd::tensor_3d(0x0000007200000000ull, ge::kTpcDtBf16, 512u, 256u, rows));
        t.view("block_tables", bd::tensor_2d(0x0000007300000000ull, ge::kTpcDtInt32, 1u, rows));
        t.va("seq_meta", 0x0000007400000000ull);
        t.va("mask_or_indices", 0x0000007500000000ull);
        return true;
    };
}

bool build(const Step& s, const act::RouteTable& routes, act::ActivationPlan& plan, std::string& err,
           bool complete = false) {
    act::PlanInput in;
    in.graph            = &s.graph;
    in.trace            = &s.trace;
    in.routes           = &routes;
    in.external         = test_external();
    in.seqs             = s.seqs;
    in.hidden           = 5120u;
    in.require_complete = complete;
    return act::build_activation_plan(in, plan, &err);
}

const act::ParamBinding* binding(const Step& s, const act::ActivationPlan& p, int32_t layer, const std::string& op,
                                 const std::string& param, uint8_t lane = 0u) {
    for (const auto& rec : s.trace.ops) {
        if (rec.layer_idx != layer || rec.op_name != op || rec.microbatch_lane != lane) continue;
        for (const auto& pb : p.records[rec.dispatch_idx].params) {
            if (pb.param == param) return &pb;
        }
    }
    return nullptr;
}

std::string buffer_of(const Step& s, const act::ActivationPlan& p, int32_t layer, const std::string& op,
                      const std::string& param, uint8_t lane = 0u) {
    const act::ParamBinding* pb = binding(s, p, layer, op, param, lane);
    return pb != nullptr ? p.buffers[pb->buffer].name : std::string("<none>");
}

uint64_t bytes_of(const act::ActivationPlan& p, const std::string& name) {
    const act::PlannedBuffer* b = p.find(name);
    return b != nullptr ? b->bytes : 0u;
}

// Placement: 256 B aligned, inside the arena, and no two buffers live at one position share a byte.
void check_placement(const act::ActivationPlan& p, const std::string& tag) {
    for (size_t i = 0; i < p.buffers.size(); ++i) {
        const act::PlannedBuffer& a = p.buffers[i];
        check(a.bytes > 0u && a.offset % 256u == 0u && a.offset + a.bytes <= p.arena_bytes, tag + " placed " + a.name);
        for (size_t j = i + 1; j < p.buffers.size(); ++j) {
            const act::PlannedBuffer& b     = p.buffers[j];
            const bool                live  = a.first <= b.last && b.first <= a.last;
            const bool                share = a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
            check(!(live && share), tag + " " + a.name + " and " + b.name + " are live together and share bytes");
        }
    }
}

// Every unrouted record belongs to a family that waits on a later step.
void check_unrouted_families(const act::ActivationPlan& p, size_t expected, const std::string& tag) {
    static const char* kFamilies[] = {" attn_causal_paged/banz_int4_kv_"};  // B12's paged 4-bit KV
    check(p.unrouted.size() == expected, tag + " unrouted count " + std::to_string(p.unrouted.size()) + " (expected " +
                                             std::to_string(expected) + ")");
    for (const auto& u : p.unrouted) {
        const bool known = std::any_of(std::begin(kFamilies), std::end(kFamilies),
                                       [&u](const char* f) { return u.find(f) != std::string::npos; });
        check(known, tag + " unrouted record outside the deferred families: " + u);
    }
}

void print_list(const char* what, const std::vector<std::string>& v) {
    std::printf("  %s (%zu):", what, v.size());
    for (const auto& s : v) std::printf(" %s", s.c_str());
    std::printf("\n");
}

// model.py's mHC order, the q and kv column slices of the fused projection, and the in-place inverse rope.
void check_decode_wiring(const Step& s, const act::ActivationPlan& p) {
    const std::string attn = "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16";
    const std::string ffn  = "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16";
    const act::PlannedBuffer* id = p.find("step.ffn_pre");
    check(buffer_of(s, p, 0, attn, "pre") == "step.ffn_pre", "layer 0's attention collapse takes the identity pre");
    check(id != nullptr && id->kind == act::Role::StepIn, "the identity pre mix is a step input");
    check(buffer_of(s, p, 1, attn, "pre") == "L0.ffn_pre", "layer 1's attention collapse takes layer 0's FFN pre");
    check(buffer_of(s, p, 1, attn, "x") == "L0.hc", "layer 1 collapses layer 0's streams");
    check(buffer_of(s, p, 0, ffn, "pre") == "L0.attn_pre", "the FFN collapse takes this layer's attention pre");
    check(buffer_of(s, p, 0, "mhc_post_ffn_scatter/mhc_ms_post_bf16", "x_streams") == "L0.attn_hc",
          "the FFN scatter adds onto the streams after attention");
    const act::ParamBinding* q  = binding(s, p, 0, "mla_q_norm", "x");
    const act::ParamBinding* kv = binding(s, p, 0, "mla_kv_norm", "x");
    check(q != nullptr && q->view && q->view->va == 0u && q->view->size[0] == 1280u && q->view->stride[1] == 1792u,
          "the q latent is columns 0 to 1,279 of qkv_a");
    check(kv != nullptr && kv->view && kv->view->va == 2560u && kv->view->size[0] == 512u &&
              kv->view->stride[1] == 1792u,
          "the kv latent is columns 1,280 to 1,791 of qkv_a");
    const act::ParamBinding* ri = binding(s, p, 0, "attn_o_rope_inverse", "input");
    const act::ParamBinding* ro = binding(s, p, 0, "attn_o_rope_inverse", "output");
    check(ri != nullptr && ro != nullptr && ri->view && ro->view && ri->buffer == ro->buffer &&
              ri->view->size == ro->view->size && ri->view->stride == ro->view->stride && ri->view->va == ro->view->va,
          "the inverse rope runs in place on o through one view");
}

void check_decode_sizes(const act::ActivationPlan& p) {
    check(bytes_of(p, "step.hc") == 8u * 4u * 5120u * 2u, "the streams hold 4 copies of 5,120 BF16 a row");
    check(bytes_of(p, "L0.qkv_a") == 8u * 1792u * 2u, "qkv_a holds 1,792 BF16 a row");
    check(bytes_of(p, "L0.q") == 8u * 8192u * 2u, "q holds 16 local heads of 512");
    check(bytes_of(p, "L0.attn_oa") == 8u * 2048u * 2u, "wo_a writes 2 local groups of 1,024");
    check(bytes_of(p, "L0.attn_in_q8") == 8u * 5120u * 2u, "the FP8 grid input of the BF16 qkv_a GEMM is BF16 (D1)");
    check(bytes_of(p, "L0.attn_pre") == 8u * 4u * 4u && bytes_of(p, "L0.attn_comb") == 8u * 16u * 4u,
          "the Sinkhorn pre and comb mixes are FP32");
    check(bytes_of(p, "L0.attn_mixes") == 8u * 24u * 4u && bytes_of(p, "L0.attn_ms") == 8u * 4u,
          "the hc mixes (24 a row) and the mean square are FP32");
    check(bytes_of(p, "L0.route_w") == 8u * 96u * 4u && bytes_of(p, "L0.moe_rout") == 8u * 96u * 5120u * 2u,
          "the routed experts run on 96 dense local rows a token");
    check(bytes_of(p, "L0.moe_y") == 8u * 5120u * 4u, "the routed sum is FP32");
    check(p.arena_bytes > 0u && p.arena_bytes < 32u * 1024u * 1024u,
          "the decode 8 arena is under 32 MiB: " + std::to_string(p.arena_bytes));
}

// The 1214 chain of model.py: the embedding's 4 copies, the FP32 mixes, the fake quant before wo_b, the dense local
// MoE whose FP32 partials are all-reduced before the replicated shared expert is added, and the head's collapse.
void check_dsv41_chain(const Step& s, const act::ActivationPlan& p) {
    for (uint32_t c = 0u; c < 4u; ++c) {
        const std::string        op = "embedding_lookup/hc" + std::to_string(c);
        const act::ParamBinding* e  = binding(s, p, -1, op, "out");
        check(e != nullptr && e->view && e->view->va == c * 5120u * 2u && e->view->stride[1] == 20480u &&
                  p.buffers[e->buffer].name == "step.hc",
              "embedding copy " + std::to_string(c) + " writes its 5,120 columns of step.hc");
    }
    check(buffer_of(s, p, 0, "mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32", "x") == "step.hc" &&
              buffer_of(s, p, 0, "mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32", "mixes") == "L0.attn_mixes",
          "layer 0's mixes read the embedded streams");
    check(buffer_of(s, p, 0, "mla_qkv_a_proj", "A") == "L0.attn_in_q8" &&
              buffer_of(s, p, 0, "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16", "out_q") == "L0.attn_in_q8",
          "qkv_a reads the collapse norm's FP8 grid output");
    check(buffer_of(s, p, 0, "mla_q_b_proj", "A") == "L0.q_lat_q8", "q_b reads q_norm's FP8 grid output");
    check(buffer_of(s, p, 0, "attn_o_b_proj", "A") == "L0.attn_oa_q8", "wo_b reads wo_a's fake-quantized output");
    check(buffer_of(s, p, 0, "moe_combine", "route_out") == "L0.moe_rout" &&
              buffer_of(s, p, 0, "ffn_allreduce", "X") == "L0.moe_y",
          "the combine sums the routed rows into the FP32 partial the FFN all-reduce sums");
    check(buffer_of(s, p, 0, "moe_combine_shared", "y") == "L0.moe_y" &&
              buffer_of(s, p, 0, "moe_combine_shared", "shared") == "L0.sh_out" &&
              buffer_of(s, p, 0, "moe_combine_shared", "out") == "L0.ffn_out",
          "the shared expert is added to the all-reduced sum");
    check(buffer_of(s, p, -2, "final_norm", "x") == "L1.hc" && buffer_of(s, p, -2, "final_norm", "pre") == "L1.ffn_pre",
          "the head collapses the last layer's streams with its FFN pre");
}

void test_decode_plan(const Step& s, const act::ActivationPlan& p) {
    check(p.gaps.empty(), "decode 8 has no lowering gaps");
    if (!p.gaps.empty()) print_list("gaps", p.gaps);
    check_unrouted_families(p, 4u, "decode 8");
    if (p.unrouted.size() != 4u) print_list("unrouted", p.unrouted);
    check(!p.complete(), "the decode 8 plan is not complete (B12 KV), so it never runs live");
    check_placement(p, "decode 8");
    check_decode_wiring(s, p);
    check_decode_sizes(p);
    check_dsv41_chain(s, p);
    check(buffer_of(s, p, 1, "engram_wkv", "A") == "L1.eg_rows" && buffer_of(s, p, 1, "engram_wkv", "C") == "L1.eg_kv" &&
              buffer_of(s, p, 1, "engram_gate", "x") == "L0.hc" && buffer_of(s, p, 1, "engram_gate", "out") == "L0.hc" &&
              buffer_of(s, p, 1, "engram_gate", "kv") == "L1.eg_kv" &&
              buffer_of(s, p, 1, "engram_gate", "mask") == "step.eg_keep" && p.find("L0.eg_rows") == nullptr,
          "layer 1's engram: wkv over its step rows, then the gate on layer 0's streams in place (P6)");
}

int tensor_slot(const bd::KernelArgLayout& layout, const std::string& param) {
    int idx = 0;
    for (const auto& a : layout.args) {
        if (a.type != bd::ArgType::Tensor) continue;
        if (a.name == param) return idx;
        ++idx;
    }
    return -1;
}

// Bytes a bound descriptor addresses from its base.
uint64_t block_span(const ge::BlockTpcTensor& t) {
    const uint32_t dt   = t.tensor_config & 0xFu;
    const uint64_t elem = (dt == ge::kTpcDtInt8 || dt == ge::kTpcDtUint8 || dt == ge::kTpcDtFp8_143) ? 1u
                          : (dt == ge::kTpcDtBf16 || dt == ge::kTpcDtFp16 || dt == ge::kTpcDtInt16) ? 2u
                                                                                                     : 4u;
    const uint64_t last = uint64_t(t.dim_0_size - 1u) * t.dim_0_stride + uint64_t(t.dim_1_size - 1u) * t.dim_1_stride +
                          uint64_t(t.dim_2_size - 1u) * t.dim_2_stride + uint64_t(t.dim_3_size - 1u) * t.dim_3_stride +
                          uint64_t(t.dim_4_size - 1u) * t.dim_4_stride;
    return (last + 1u) * elem;
}

// Each planned tensor of a bound launch lies inside its own buffer of the arena.
bool addresses_in_buffers(const act::ActivationPlan& p, const banz::OpDispatchRecord& rec,
                          const ge::TpcLaunchParams& params) {
    const bd::KernelArgLayout* layout = bd::LayoutRegistry::builtin().find(rec.tpc_kernel_name);
    if (layout == nullptr) return false;
    for (const auto& pb : p.records[rec.dispatch_idx].params) {
        const int idx = pb.role == act::Role::Weight ? -2 : tensor_slot(*layout, pb.param);
        if (idx == -2) continue;
        if (idx < 0 || static_cast<size_t>(idx) >= params.tensors.size()) return false;
        const ge::BlockTpcTensor& t    = params.tensors[static_cast<size_t>(idx)];
        const uint64_t            va   = (static_cast<uint64_t>(t.base_addr_high) << 32u) | t.base_addr_low;
        const uint64_t            base = kArenaVa + p.buffers[pb.buffer].offset;
        if (va < base || va + block_span(t) > base + p.buffers[pb.buffer].bytes) return false;
    }
    return true;
}

// Every routed TPC launch binds through the binders with the plan's addresses; a launch reading a gap is refused.
void test_provider(const Step& s, const act::ActivationPlan& p) {
    const bd::TpcParamsCallback cb = bd::make_tpc_params_cb(
        s.graph, act::make_plan_provider(
                     p, kArenaVa, [](const banz::OpDispatchRecord&, const std::string&) { return kWeightVa; },
                     test_external()));
    uint32_t bound = 0u;
    uint32_t gaps  = 0u;
    for (const auto& rec : s.trace.ops) {
        if (rec.tpc_kernel_name.empty() || !p.records[rec.dispatch_idx].routed) continue;
        ge::TpcLaunchParams params{};
        params.kernel_text_hbm_va = 0x0000008000000000ull; // the executor fills the kernel image before the binder
        std::string why;
        if (!cb(rec, params, &why)) {
            gaps += why.find("a lowering gap") != std::string::npos ? 1u : 0u;
            check(why.find("a lowering gap") != std::string::npos, "only gap reads are refused: " + why);
            continue;
        }
        ++bound;
        check(addresses_in_buffers(p, rec, params), "launch addresses lie in their buffers: " + rec.op_name);
    }
    // 4 embedding copies, 24 TPC launches a layer (14 attention side with the window write, 10 FFN side), layer 1's
    // engram gate and the head norm.
    check(bound == 54u && gaps == 0u, "decode 8: 54 launches bind and none reads a gap (" + std::to_string(bound) +
                                          ", " + std::to_string(gaps) + ")");
}

// MME A and C come from the plan; a GEMM whose input is a gap is refused.
void test_mme_addrs(const Step& s, const act::ActivationPlan& p) {
    uint32_t placed = 0u;
    uint32_t gaps   = 0u;
    for (const auto& rec : s.trace.ops) {
        if (rec.op_kind != banz::StepOpKind::MME || !rec.tpc_kernel_name.empty()) continue;
        if (!p.records[rec.dispatch_idx].routed) continue;
        act::MmeAddrs a{};
        std::string   why;
        if (!act::plan_mme_addrs(p, kArenaVa, rec, a, &why)) {
            gaps += why.find("a lowering gap") != std::string::npos ? 1u : 0u;
            continue;
        }
        ++placed;
        if (rec.layer_idx != 0 || rec.op_name != "attn_o_a_proj") continue;
        check(a.a == kArenaVa + p.find("L0.attn_o")->offset && a.c == kArenaVa + p.find("L0.attn_oa")->offset,
              "wo_a reads o and writes attn_oa");
    }
    check(placed == 20u && gaps == 0u, "decode 8: all 20 GEMMs placed, layer 1's engram wkv too (" + std::to_string(placed) + ", " +
                                           std::to_string(gaps) + ")");
}

act::RouteTable one_layer(std::vector<act::OpRoute> ops) {
    act::RouteTable t;
    t.ops = std::move(ops);
    return t;
}

// The plan refuses to build, with `needle` in its message.
void check_refused(const Step& s, const act::RouteTable& t, const std::string& needle, const std::string& what,
                   bool complete = false) {
    act::ActivationPlan p;
    std::string         err;
    const bool          built = build(s, t, p, err, complete);
    check(!built && err.find(needle) != std::string::npos, what + ": " + err);
}

// Refusals name the op and the buffer: a read with no producer, a slice past the row, a BF16 GEMM fed FP32, and a
// live plan with unrouted records.
void test_refusals(const Step& s) {
    const act::ParamRoute weight{"weight", "", act::Role::Weight};
    const act::OpRoute    qkv{"mla_qkv_a_proj", "", {{"A", "a8", act::Role::Gap}, {"C", "qkv_a", act::Role::Out}}};
    const char*           norm = "banz_dsv4_hc_norm_q32_bf16";
    const auto            missing =
        one_layer({{"mla_q_norm", norm,
                    {{"x", "nowhere"}, {"pre", "p4", act::Role::Gap}, weight, {"out", "q_n", act::Role::Out},
                     {"out_q", "q_lat_q8", act::Role::Out}}}});
    check_refused(s, missing,
                  "op 'mla_q_norm' (layer 0) kernel 'banz_dsv4_hc_norm_q32_bf16' parameter 'x': reads buffer "
                  "L0.nowhere",
                  "a read with no producer is refused");
    const auto past = one_layer({qkv, {"mla_kv_norm", norm,
                                       {{"x", "qkv_a", act::Role::In, 1500u, 512u}, {"pre", "p4", act::Role::Gap},
                                        weight, {"out", "kv", act::Role::Out}, {"out_q", "kv_q", act::Role::Out}},
                                       {{"flags", 2.0}}}});
    check_refused(s, past, "reads 29112 bytes of buffer L0.qkv_a, of which earlier records write 28672",
                  "a slice past the row is refused");
    const auto f32 = one_layer({{"mhc_pre_attn_collapse/mhc_sinkhorn_f32", "mhc_sinkhorn_f32",
                                 {{"mixes_t", "m", act::Role::Gap}, {"ms", "ms", act::Role::Gap},
                                  {"scale", "", act::Role::Weight}, {"base", "", act::Role::Weight},
                                  {"pre_t", "attn_pre", act::Role::Out}, {"post_t", "post", act::Role::Out},
                                  {"comb_t", "comb", act::Role::Out}}},
                                {"mla_qkv_a_proj", "", {{"A", "attn_pre"}, {"C", "qkv_a", act::Role::Out}}}});
    check_refused(s, f32, "parameter 'A': dtype 6 on buffer L0.attn_pre of dtype",
                  "a BF16 GEMM input written as FP32 is refused");
    check_refused(s, act::dsv41_routes(), "no route for L0 attn_causal_paged/banz_int4_kv_",
                  "a live plan refuses unrouted records", true);
}

// Every 1214 GEMM is BF16 under D1 (BF16 values on the FP8 grid), so the GLM FP8 GEMM output flag changes nothing.
void test_fp8_out_moot(const std::string& root) {
    Step fp8;
    check(compile_step(root, 8u, 0u, fp8, true), "the decode 8 step compiles with FP8 GEMM output");
    act::ActivationPlan p;
    std::string         err;
    check(build(fp8, act::dsv41_routes(), p, err) && p.gaps.empty() && p.find("L0.q") != nullptr &&
              p.find("L0.q")->dtype == ge::kTpcDtBf16,
          "with FP8 GEMM output on, q stays BF16: " + err);
}

// A split prefill: lane A (19 rows) and lane B (18 rows) keep their own buffers, embedding copies included.
void test_prefill_plan(const Step& s) {
    act::ActivationPlan p;
    std::string         err;
    const bool built = build(s, act::dsv41_routes(), p, err);
    check(built, "the prefill 37 plan builds: " + err);
    check_unrouted_families(p, 8u, "prefill 37");
    if (p.unrouted.size() != 8u) print_list("unrouted", p.unrouted);
    check(p.gaps.empty(), "prefill 37 has no lowering gaps");
    if (!p.gaps.empty()) print_list("gaps", p.gaps);
    check(bytes_of(p, "L0.qkv_a") == 19u * 1792u * 2u && bytes_of(p, "L0.qkv_a@b") == 18u * 1792u * 2u,
          "lane A holds 19 rows of qkv_a and lane B 18");
    const act::ParamBinding* kv = binding(s, p, 0, "mla_kv_norm", "x", 1u);
    check(kv != nullptr && kv->view && kv->view->va == 2560u && kv->view->size[1] == 18u,
          "lane B's kv slice covers its 18 rows");
    check(bytes_of(p, "step.hc") == 19u * 20480u * 2u && bytes_of(p, "step.hc@b") == 18u * 20480u * 2u,
          "each lane's embedding copies fill its own streams");
    check(bytes_of(p, "L0.moe_rout@b") == 18u * 96u * 5120u * 2u, "lane B's routed rows are its own");
    check_placement(p, "prefill 37");
}

} // namespace

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    Step              decode;
    Step              prefill;
    check(compile_step(root, 8u, 0u, decode), "the 1214 TP4 decode 8 step compiles");
    check(compile_step(root, 0u, 37u, prefill), "the 1214 TP4 prefill 37 step compiles");
    if (g_failures == 0) {
        act::ActivationPlan p;
        std::string         err;
        const bool built = build(decode, act::dsv41_routes(), p, err);
        check(built, "the decode 8 plan builds: " + err);
        std::printf("decode 8: %zu buffers in a %llu byte arena, %zu gaps, %zu unrouted records\n", p.buffers.size(),
                    static_cast<unsigned long long>(p.arena_bytes), p.gaps.size(), p.unrouted.size());
        test_decode_plan(decode, p);
        test_provider(decode, p);
        test_mme_addrs(decode, p);
        test_refusals(decode);
        test_fp8_out_moot(root);
        test_prefill_plan(prefill);
    }
    std::printf("test_activation_plan: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
