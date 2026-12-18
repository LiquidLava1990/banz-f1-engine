// Golden check: for each kernel the GLM and Qwen runners launch by hand, the op binder's launch bytes equal
// the runner's own bytes for the same op and shapes. The runner snippets are copied verbatim into
// runner_golden_calls.inc by tools/banz_binder_golden_extract.py (cases in kernel_binder_golden_cases.txt).
// Also: the runners' p3 helper launches (sampler, vocab bitmask), box chooser sweeps, tensor helper parity.
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include "banz_glm53_p3_helpers.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace gold {
namespace gb = banz::binders;
using Table                         = gb::TensorTable;
constexpr gb::LaunchFamily kGlm     = gb::LaunchFamily::Glm;
constexpr gb::LaunchFamily kQwen    = gb::LaunchFamily::Qwen;

struct Opt {
    uint32_t hidden   = 0u;
    uint32_t kv_width = 0u;
    uint32_t vocab    = 0u;
    bool     swizzled = true;
};

ge::LayerOpNode node_of(ge::LayerOpPayload p, const char* name = "op") {
    ge::LayerOpNode n;
    n.name    = name;
    n.payload = std::move(p);
    return n;
}
ge::OpNormPayload norm(uint32_t w, float eps, bool fused, bool gemma) {
    ge::OpNormPayload p;
    p.hidden_size        = w;
    p.eps                = eps;
    p.fused_residual_add = fused;
    p.gemma_plus_one     = gemma;
    p.kernel_name        = fused ? "residual_add_rms_norm_bf16" : "rms_norm_bf16";
    return p;
}
ge::OpEmbedPayload embed(uint32_t hidden, uint32_t vocab) {
    ge::OpEmbedPayload p;
    p.hidden_size = hidden;
    p.vocab_size  = vocab;
    return p;
}
ge::OpMmeGemmPayload gemm(uint32_t k, uint32_t n) {
    ge::OpMmeGemmPayload p;
    p.shape.k = k;
    p.shape.n = n;
    return p;
}
ge::OpMoeDispatchPayload moe(uint32_t experts, uint32_t top_k, uint32_t inter) {
    ge::OpMoeDispatchPayload p;
    p.n_routed_experts = experts;
    p.top_k            = top_k;
    p.moe_inter_local  = inter;
    return p;
}
ge::OpAttentionPayload attn(ge::AttentionMaskMode m, uint32_t heads, uint32_t kv_heads, uint32_t head_dim,
                            uint32_t topk) {
    ge::OpAttentionPayload p;
    p.mask_mode          = m;
    p.num_q_heads_local  = heads;
    p.num_kv_heads_local = kv_heads;
    p.head_dim           = head_dim;
    p.sparse_topk        = topk;
    return p;
}
ge::OpRecurrentPayload recur(uint32_t heads, uint32_t head_dim, uint32_t taps) {
    ge::OpRecurrentPayload p;
    p.num_heads_local     = heads;
    p.num_key_heads_local = heads;
    p.head_dim            = head_dim;
    p.value_head_dim      = head_dim;
    p.conv_kernel_size    = taps;
    return p;
}
ge::OpMhcResidualPayload mhc(uint32_t iters) {
    ge::OpMhcResidualPayload p;
    p.sinkhorn_iters = iters;
    return p;
}

bool bind(const ge::LayerOpNode& node, const char* kernel, uint32_t rows, uint32_t seqs, gb::LaunchFamily fam,
          const Table& table, const gb::KernelImage& img, ge::TpcLaunchParams& out, std::string* err,
          Opt opt = {}) {
    gb::OpBindInput in;
    in.node             = &node;
    in.kernel           = kernel;
    in.rows             = rows;
    in.seqs             = seqs;
    in.hidden           = opt.hidden;
    in.kv_width         = opt.kv_width;
    in.vocab            = opt.vocab;
    in.int4_kv_swizzled = opt.swizzled;
    in.family           = fam;
    in.tensors          = &table;
    return gb::bind_op(in, img, out, err);
}

const char* const kRecNames[] = {"q", "k", "v", "a_or_g", "b_or_beta", "A_log", "dt_bias", "query_start_loc",
                                 "cache_indices", "has_initial_state", "ssm_in", "ssm_out", "out",
                                 "cow_slot_table"};

std::vector<gb::TensorArg> rec_views() {
    std::vector<gb::TensorArg> v;
    for (uint32_t i = 0; i < 14u; ++i) {
        v.push_back(gb::tensor_3d(0x9000000000ull + i * 0x1000000ull, ge::kTpcDtBf16, 128u, 3u + i, 2u));
    }
    return v;
}
std::vector<ge::BlockTpcTensor> blocks(const std::vector<gb::TensorArg>& v) {
    std::vector<ge::BlockTpcTensor> out;
    for (const auto& t : v) out.push_back(gb::to_block(t));
    return out;
}
Table rec_table(const std::vector<gb::TensorArg>& v) {
    Table t;
    for (size_t i = 0; i < v.size(); ++i) t.view(kRecNames[i], v[i]);
    return t;
}

void describe_first_diff(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b, std::string& diff) {
    if (a.tensors.size() != b.tensors.size() || a.srfs.size() != b.srfs.size()) {
        diff = "runner " + std::to_string(a.tensors.size()) + " tensors " + std::to_string(a.srfs.size()) +
               " SRFs, binder " + std::to_string(b.tensors.size()) + " tensors " + std::to_string(b.srfs.size()) +
               " SRFs";
        return;
    }
    for (size_t i = 0; i < a.tensors.size(); ++i) {
        if (std::memcmp(&a.tensors[i], &b.tensors[i], sizeof(a.tensors[i])) != 0) {
            diff = "tensor " + std::to_string(i) + " differs";
            return;
        }
    }
    for (size_t i = 0; i < a.srfs.size(); ++i) {
        if (a.srfs[i] != b.srfs[i]) {
            diff = "SRF " + std::to_string(i) + ": runner " + std::to_string(a.srfs[i]) + " binder " +
                   std::to_string(b.srfs[i]);
            return;
        }
    }
    diff = "grid/box/image: runner grid {" + std::to_string(a.grid_size[0]) + "," + std::to_string(a.grid_size[1]) +
           "," + std::to_string(a.grid_size[2]) + "} box {" + std::to_string(a.box_size[0]) + "," +
           std::to_string(a.box_size[1]) + "}, binder grid {" + std::to_string(b.grid_size[0]) + "," +
           std::to_string(b.grid_size[1]) + "," + std::to_string(b.grid_size[2]) + "} box {" +
           std::to_string(b.box_size[0]) + "," + std::to_string(b.box_size[1]) + "}";
}

bool same_launch(const ge::TpcLaunchParams& want, const ge::TpcLaunchParams& got, std::string& diff) {
    const bool same = gb::packed_blob(want) == gb::packed_blob(got) && want.code_hash == got.code_hash;
    if (!same) describe_first_diff(want, got, diff);
    return same;
}

} // namespace gold

struct GoldenCase {
    const char* id;
    const char* kernel;
    const char* where;
    bool        typed;
    bool (*run)(std::string& diff);
};

template <class C>
bool run_case(std::string& diff) {
    C c;
    c.init_kernels();
    const ge::TpcLaunchParams want = c.runner();
    ge::TpcLaunchParams got{};
    std::string err;
    if (!c.binder(got, &err)) {
        diff = "binder refused: " + err;
        return false;
    }
    return gold::same_launch(want, got, diff);
}

#include "runner_golden_calls.inc"

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

void test_runner_cases() {
    for (const auto& c : kGoldenCases) {
        std::string diff;
        const bool ok = c.run(diff);
        std::printf("[%s] %-22s %-30s %s%s%s\n", ok ? "SAME" : "DIFF", c.id, c.kernel, c.where, ok ? "" : "  ",
                    diff.c_str());
        check(ok, std::string("golden ") + c.id);
    }
}

// banz_glm53_p3::make_vocab_bitmask_params (tools/banz_glm53_p3_helpers.hpp:1376).
void test_vocab_bitmask_helper() {
    ge::TpcLaunchParams want{}, got{};
    const bool built = banz_glm53_p3::make_vocab_bitmask_params(0x9a00000000ull, 0x77ull, 0x9b00000000ull,
                                                                0x9c00000000ull, 151552u, 6u, 151000u, true, want);
    const auto node = gold::node_of(ge::OpSampleOrUnmaskPayload{});
    std::string err, diff;
    const bool ok = gold::bind(node, "apply_vocab_bitmask", 6u, 6u, gold::kGlm,
                               gold::Table().va("logits_in", 0x9b00000000ull).va("bitmask", 0x9c00000000ull)
                                   .va("logits_out", 0x9b00000000ull).u32("active_cols", 151000u)
                                   .i32("mask_tail", 1),
                               {0x9a00000000ull, 0x77ull, false}, got, &err, gold::Opt{.vocab = 151552u});
    const bool same = built && ok && gold::same_launch(want, got, diff);
    std::printf("[%s] %-22s %-30s %s %s%s\n", same ? "SAME" : "DIFF", "glm_p3_vocab_bitmask", "apply_vocab_bitmask",
                "tools/banz_glm53_p3_helpers.hpp:1376", err.c_str(), diff.c_str());
    check(same, "golden glm_p3_vocab_bitmask");
}

// banz_glm53_p3::make_batched_sampler_10srf_params (tools/banz_glm53_p3_helpers.hpp:1284).
void test_sampler_helper() {
    banz_glm53_p3::SamplingParams sp;
    sp.temperature        = 0.7f;
    sp.top_k              = 40;
    sp.top_p              = 0.9f;
    sp.min_p              = 0.05f;
    sp.repetition_penalty = 1.1f;
    sp.presence_penalty   = 0.2f;
    sp.frequency_penalty  = 0.1f;
    sp.seed               = 0x0000000123456789ull;
    sp.has_seed           = true;
    sp.do_sample          = true;
    sp.final_softcap      = 30.0f;
    ge::TpcLaunchParams want{}, got{};
    const bool built = banz_glm53_p3::make_batched_sampler_10srf_params(
        0x9d00000000ull, 0x99ull, 0x9e00000000ull, 0x9e10000000ull, 0x9e20000000ull, 0x9e30000000ull,
        0x9e40000000ull, 151552u, 5u, 4u, sp, want);
    gold::Table t;
    t.va("logits", 0x9e00000000ull).va("token_counts", 0x9e10000000ull).va("row_to_seq", 0x9e20000000ull);
    t.va("out_tokens", 0x9e30000000ull).va("out_probs", 0x9e40000000ull);
    t.f32("inv_temp", sp.effective_inv_temp()).u32("top_k", 40u).f32("top_p", 0.9f).f32("min_p", 0.05f);
    t.f32("rep_penalty", 1.1f).f32("pres_penalty", 0.2f).f32("freq_penalty", 0.1f).f32("final_softcap", 30.0f);
    t.u32("seed_lo", 0x23456789u).u32("seed_hi", 0x1u);
    std::string err, diff;
    const bool ok   = gold::bind(gold::node_of(ge::OpSampleOrUnmaskPayload{}), "batched_sampler_penalty_bf16", 5u,
                                 4u, gold::kGlm, t, {0x9d00000000ull, 0x99ull, false}, got, &err,
                                 gold::Opt{.vocab = 151552u});
    const bool same = built && ok && gold::same_launch(want, got, diff);
    std::printf("[%s] %-22s %-30s %s %s%s\n", same ? "SAME" : "DIFF", "glm_p3_sampler", "batched_sampler_penalty_bf16",
                "tools/banz_glm53_p3_helpers.hpp:1284", err.c_str(), diff.c_str());
    check(same, "golden glm_p3_sampler");
}

// The binders' box choosers equal the runners' own over a wide grid sweep.
void test_box_sweep() {
    uint32_t bad_glm = 0u, bad_qwen = 0u;
    for (uint32_t g0 = 1u; g0 <= 400u; ++g0) {
        for (uint32_t g1 = 1u; g1 <= 140u; ++g1) {
            uint32_t a0 = 1u, a1 = 1u, b0 = 1u, b1 = 1u, c0 = 1u, c1 = 1u, d0 = 1u, d1 = 1u;
            glm_shim::choose_boxes_2d(g0, g1, a0, a1, 24u);
            gold::gb::choose_boxes(gold::gb::BoxPolicy::GlmDoubling, g0, g1, b0, b1);
            qwen_shim::choose_boxes_2d(g0, g1, c0, c1, 24u);
            gold::gb::choose_boxes(gold::gb::BoxPolicy::QwenFast, g0, g1, d0, d1);
            bad_glm += (a0 != b0 || a1 != b1) ? 1u : 0u;
            bad_qwen += (c0 != d0 || c1 != d1) ? 1u : 0u;
        }
    }
    std::printf("box sweep 400 x 140: GLM chooser mismatches %u, Qwen chooser mismatches %u\n", bad_glm, bad_qwen);
    check(bad_glm == 0u, "GLM box chooser equals choose_boxes_2d");
    check(bad_qwen == 0u, "Qwen box chooser equals choose_boxes_2d_fast");
}

bool same_desc(const ge::BlockTpcTensor& a, const gold::gb::TensorArg& b) {
    const ge::BlockTpcTensor bb = gold::gb::to_block(b);
    return std::memcmp(&a, &bb, sizeof(a)) == 0;
}

// The binders' tensor helpers encode exactly like the runners' make_tpc_* helpers.
void test_tensor_helpers() {
    namespace gb = gold::gb;
    const uint64_t va = 0x1234567890ull;
    const auto     dt = ge::kTpcDtBf16;
    check(same_desc(glm_shim::make_tpc_1d(va, dt, 96u, true), gb::tensor_1d(va, dt, 96u, true)), "1d bypass");
    check(same_desc(glm_shim::make_tpc_2d(va, dt, 96u, 1u), gb::tensor_2d(va, dt, 96u, 1u)), "2d one row");
    check(same_desc(glm_shim::make_tpc_2d(va, dt, 96u, 7u), gb::tensor_2d(va, dt, 96u, 7u)), "2d");
    check(same_desc(glm_shim::make_tpc_2d_strided(va, dt, 96u, 7u, 200u),
                    gb::tensor_2d_strided(va, dt, 96u, 7u, 200u)), "2d strided");
    check(same_desc(glm_shim::make_tpc_3d(va, dt, 96u, 7u, 3u), gb::tensor_3d(va, dt, 96u, 7u, 3u)), "3d");
    check(same_desc(glm_shim::make_tpc_3d_strided(va, dt, 96u, 7u, 3u, 100u, 900u),
                    gb::tensor_3d_strided(va, dt, 96u, 7u, 3u, 100u, 900u)), "3d strided");
    check(same_desc(glm_shim::make_tpc_4d(va, dt, 96u, 7u, 3u, 2u), gb::tensor_4d(va, dt, 96u, 7u, 3u, 2u)), "4d");
    check(same_desc(glm_shim::make_tpc_4d_strided(va, dt, 96u, 7u, 3u, 2u, 100u, 900u, 3000u),
                    gb::tensor_4d_strided(va, dt, 96u, 7u, 3u, 2u, 100u, 900u, 3000u)), "4d strided");
    check(same_desc(ge::make_tpc_tensor_2d(va, dt, 96u, 7u, false), gb::tensor_2d(va, dt, 96u, 7u)), "ge 2d");
    check(same_desc(qwen_shim::make_tpc_1d(va, dt, 96u), gb::tensor_1d(va, dt, 96u)), "qwen 1d");
}

} // namespace

int main() {
    test_runner_cases();
    test_vocab_bitmask_helper();
    test_sampler_helper();
    test_box_sweep();
    test_tensor_helpers();
    const size_t n = sizeof(kGoldenCases) / sizeof(kGoldenCases[0]) + 2u;
    std::printf("test_kernel_binder_golden: %zu runner launches compared, %d checks, %d failures\n", n, g_checks,
                g_failures);
    return g_failures == 0 ? 0 : 1;
}
