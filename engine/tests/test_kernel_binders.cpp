// Host tests for banz::binders layers 1 and 2: the kernel signature parser, the generated layout table
// (fresh against the kernel sources, covering every plan and forge kernel) and the named-argument packer.
// Use: test_kernel_binders <tree root with kernels/src, tpc_kernels, CMakeLists.txt>. No card needed.
#include "banz/kernel_binders.hpp"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

namespace kb = banz::binders;

int g_failures = 0;
int g_checks   = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

kb::KernelArgLayout parse_or_empty(const std::string& text, std::vector<std::string> defines = {},
                                   std::string* err = nullptr) {
    kb::KernelArgLayout out;
    std::string local;
    const bool ok = kb::parse_kernel_source("k", "k.c", text, defines, {}, out, err ? err : &local);
    if (!ok) out.args.clear();
    return out;
}

void test_parse_plain_signature() {
    const auto l = parse_or_empty(
        "// rms\n#include \"tpc_math_safe.h\"\nvoid main(tensor x, tensor gamma, /* c */ tensor norm_out,\n"
        "          float epsilon, float weight_offset)\n{ int5 i = 0; }\n");
    check(l.args.size() == 5u, "plain: 5 arguments");
    check(l.tensor_count() == 3u && l.scalar_count() == 2u, "plain: 3 tensors, 2 scalars");
    check(l.args.size() == 5u && l.args[2].name == "norm_out" && l.args[3].type == kb::ArgType::Float,
          "plain: names and types in order");
    check(l.source == "k.c:3", "plain: source tag carries the main() line");
}

void test_parse_types_and_guards() {
    const std::string src =
        "void main(tensor a,\n#ifdef OPT_T\n tensor b,\n#else\n tensor c,\n#endif\n"
        "#ifndef NO_S\n unsigned int seed,\n#endif\n int n, uint32_t m)\n{}\n";
    const auto plain = parse_or_empty(src);
    const auto& act  = plain.args;
    check(act.size() == 5u && act[1].name == "c" && act[2].type == kb::ArgType::Uint,
          "guards: #else branch and #ifndef arg active without defines");
    const auto with_opt = parse_or_empty(src, {"OPT_T", "NO_S"});
    const auto& act2    = with_opt.args;
    check(act2.size() == 4u && act2[1].name == "b" && act2[2].name == "n",
          "guards: #ifdef branch active, #ifndef arg dropped when defined");
    check(act2.size() == 4u && act2[2].type == kb::ArgType::Int && plain.args.back().type == kb::ArgType::Uint,
          "types: int and uint32_t");
    const std::string split =
        "void main(tensor a,\n#ifdef ONE\n int x) {\n int y = 0;\n#else\n int z) {\n#endif\n}\n";
    check(parse_or_empty(split, {"ONE"}).args.size() == 2u && parse_or_empty(split).args.back().name == "z",
          "guards: a signature whose closing paren sits inside #ifdef/#else parses per define set");
}

void test_parse_include_follow() {
    kb::KernelArgLayout out;
    std::string err;
    const auto loader = [](const std::string& name, std::string& text) {
        if (name != "base.c") return false;
        text = "void main(tensor q,\n#ifdef GLM\n tensor extra,\n#endif\n float scale) {}\n";
        return true;
    };
    const bool ok = kb::parse_kernel_source("glm", "glm.c", "#define GLM\n#include \"base.c\"\n", {}, loader,
                                            out, &err);
    check(ok, "include: follows #include of a sibling source (" + err + ")");
    check(out.args.size() == 3u, "include: #define before #include reaches the guard");
    check(out.source == "base.c:1", "include: source tag names the included file");
}

void test_parse_errors() {
    std::string err;
    parse_or_empty("int helper(int a) { return a; }\n", {}, &err);
    check(err.find("no void main") != std::string::npos, "error: a source without main is refused by name");
    err.clear();
    parse_or_empty("void main(tensor a, double d) {}\n", {}, &err);
    check(err.find("double") != std::string::npos, "error: an unknown scalar type is refused by name");
}

void test_tree_scan_and_freshness(const std::string& root) {
    std::vector<kb::KernelArgLayout> scanned;
    std::vector<std::string> problems;
    const bool ok = kb::scan_kernel_tree(root, scanned, &problems);
    check(ok, "scan: kernel tree scanned");
    for (const auto& p : problems) check(false, "scan problem: " + p);
    check(scanned.size() >= 119u, "scan: at least 119 kernel layouts (112 kernels/src + 7 tpc_kernels)");
    const auto& reg = kb::LayoutRegistry::builtin();
    check(reg.size() == scanned.size(), "fresh: builtin table has every scanned kernel (rerun the generator)");
    for (const auto& l : scanned) {
        const auto* b = reg.find(l.kernel);
        const bool same = b && b->args.size() == l.args.size() && b->defines == l.defines;
        check(same, "fresh: builtin layout matches the source for " + l.kernel);
    }
    check(kb::render_layout_table(scanned).find("rms_norm_bf16") != std::string::npos,
          "render: generated table names the kernels");
}

void test_plan_and_forge_kernels_have_layouts() {
    const char* names[] = {
        // E2 compiled plans, 9 specs (27)
        "apply_vocab_bitmask", "argmax_finish_i32", "banz_int4_kv_dequant_bf16", "banz_int4_kv_quant_bf16",
        "banz_mxfp4_weight_unpack_sram", "batched_sampler_penalty_bf16", "causal_conv1d_bf16",
        "diffusion_unmask_step", "dsa_kpool_topk_bf16", "embedding_lookup_bf16", "engram_gate_fuse_bf16",
        "fp8_dequant_bf16", "gdn_recurrent", "indexer_score_bf16", "kda_prefill_causal_bf16", "kda_recurrent",
        "mhc_collapse_bf16", "mhc_ms_post_bf16", "mhc_sinkhorn_f32", "mla_dsa_attn_decode_bf16",
        "moe_router_topk_bf16", "residual_add_rms_norm_bf16", "rms_norm_bf16", "rope_tail_bf16",
        "sigmoid_mul_bf16", "swiglu_bf16", "vocab_seen_bitset_update",
        // forge DeepSeek list (39) beyond the plan set
        "attn_online_finalize_bf16", "banz_int4_kv_quant_idx_bf16", "banz_int4_kv_dequant_idx_bf16",
        "turboquant_fwht_bf16", "banz_mme_prefill_flash_bf16", "banz_splitkv_int4_attn_bf16",
        "banz_decode_slim_swiglu_f8", "banz_decode_slim_splitkv_bf16", "layer_norm_bf16",
        "banz_mme_dsa_softmax_bf16", "dsa_kpool_softmax_bf16", "banz_moe_mme_ops_bf16", "banz_prmoe_f8mac_fast",
        "banz_prmoe_f8mac_gu_swiglu_fp8", "banz_swiglu_f8quant_bf16", "mhc_ms_bf16", "banz_fused_norm_hc_f8",
        "banz_glm53_mhc_sink_norm_f8", "mtp_verify_advance_bf16", "banz_roce_reduce_bf16"};
    const auto& reg = kb::LayoutRegistry::builtin();
    for (const char* n : names) check(reg.find(n) != nullptr, std::string("layout exists for ") + n);
    check(reg.find("rms_norm_bf16.o") != nullptr, "find accepts the ELF file name");
    const auto* gu = reg.find("banz_moe_device_gu");
    check(gu && gu->tensor_count() == 7u, "variant ELF banz_moe_device_gu gets the REPAIR_MASK tensor t6");
    const auto* ops = reg.find("banz_moe_mme_ops_bf16");
    check(ops && ops->tensor_count() == 6u, "base banz_moe_mme_ops_bf16 has 6 tensors");
}

kb::ArgTable rms_args() {
    kb::ArgTable t;
    t.tensor("x", kb::tensor_2d(0x100000ull, ge::kTpcDtBf16, 4096u, 7u))
        .tensor("gamma", kb::tensor_1d(0x200000ull, ge::kTpcDtBf16, 4096u))
        .tensor("norm_out", kb::tensor_2d(0x300000ull, ge::kTpcDtBf16, 4096u, 7u))
        .f32("epsilon", 1e-5f)
        .f32("weight_offset", 0.0f)
        .space(kb::space3({7u, 1u, 1u}, {1u, 1u, 1u}));
    return t;
}

void test_packer_orders_and_refuses() {
    const kb::KernelImage img{0x7000000ull, 0x1234ull, false};
    ge::TpcLaunchParams p{};
    std::string err;
    const bool ok = kb::bind_named("rms_norm_bf16", rms_args(), img, p, &err);
    check(ok, "pack: rms_norm binds (" + err + ")");
    check(p.tensors.size() == 3u && p.srfs.size() == 2u, "pack: 3 tensors and 2 SRFs");
    check(p.tensors.size() == 3u && p.tensors[1].base_addr_low == 0x200000u, "pack: gamma is tensor 1");
    check(p.srfs.size() == 2u && p.srfs[0] == kb::f2u(1e-5f), "pack: epsilon is SRF 0");
    check(p.kernel_text_hbm_va == img.text_va && p.code_hash == img.code_hash, "pack: kernel image copied");
    check(kb::packed_blob(p).size() == 3u * 80u + 212u + 60u, "blob: 3 x 80 B tensors + 212 B desc + 60 B space");

    kb::ArgTable no_gamma;
    no_gamma.tensor("x", kb::tensor_2d(1u, ge::kTpcDtBf16, 8u, 1u)).tensor("norm_out",
                                                                        kb::tensor_2d(2u, ge::kTpcDtBf16, 8u, 1u));
    no_gamma.f32("epsilon", 1e-6f).f32("weight_offset", 0.0f);
    err.clear();
    check(!kb::bind_named("rms_norm_bf16", no_gamma, img, p, &err) && err.find("gamma") != std::string::npos,
          "pack: a missing tensor in the middle is refused by name");
    auto unknown = rms_args();
    unknown.u32("eps", 1u);
    err.clear();
    check(!kb::bind_named("rms_norm_bf16", unknown, img, p, &err) && err.find("eps") != std::string::npos,
          "pack: an argument the kernel does not have is refused by name");
    auto wrong = rms_args();
    wrong.u32("epsilon", 1u);
    err.clear();
    check(!kb::bind_named("rms_norm_bf16", wrong, img, p, &err) && err.find("float") != std::string::npos,
          "pack: an int value for a float scalar is refused");
    err.clear();
    check(!kb::bind_named("no_such_kernel", rms_args(), img, p, &err) && err.find("no_such_kernel") != std::string::npos,
          "pack: an unknown kernel is refused by name");
}

void test_packer_tail_drop() {
    const kb::KernelImage img{0x7000000ull, 0ull, false};
    ge::TpcLaunchParams p{};
    std::string err;
    kb::ArgTable t;
    t.tensor("x_streams", kb::tensor_3d(0x10000ull, ge::kTpcDtBf16, 4096u, 4u, 2u))
        .tensor("h_sub", kb::tensor_2d(0x20000ull, ge::kTpcDtBf16, 4096u, 2u))
        .tensor("h_res", kb::tensor_2d(0x30000ull, ge::kTpcDtFp32, 2u, 16u))
        .tensor("h_vec", kb::tensor_2d(0x40000ull, ge::kTpcDtFp32, 2u, 4u))
        .tensor("y_streams", kb::tensor_3d(0x50000ull, ge::kTpcDtBf16, 4096u, 4u, 2u))
        .u32("mode", 1u)
        .u32("also_mix_streams", 0u)
        .f32("norm_eps", 1e-6f)
        .max_tensors(5u);
    check(kb::bind_named("mhc_ms_post_bf16", t, img, p, &err) && p.tensors.size() == 5u,
          "tail: mhc_ms_post mode 1 binds 5 of 6 tensors (" + err + ")");
    kb::ArgTable hole = t;
    hole.max_tensors(4u);
    err.clear();
    check(!kb::bind_named("mhc_ms_post_bf16", hole, img, p, &err) && err.find("y_streams") != std::string::npos,
          "tail: a set argument past the limit is refused");
}

void test_box_choosers() {
    uint32_t b0 = 0u, b1 = 0u;
    kb::choose_boxes(kb::BoxPolicy::GlmDoubling, 32u, 7u, b0, b1);
    check(b0 >= 1u && b1 >= 1u, "boxes: GLM doubling returns positive boxes");
    kb::choose_boxes(kb::BoxPolicy::QwenFast, 4u, 3u, b0, b1);
    check(b0 == 1u && b1 == 1u, "boxes: Qwen fast keeps 1x1 when the grid fits one wave");
}

} // namespace

int main(int argc, char** argv) {
    const std::string root = (argc > 1) ? argv[1] : ".";
    test_parse_plain_signature();
    test_parse_types_and_guards();
    test_parse_include_follow();
    test_parse_errors();
    test_tree_scan_and_freshness(root);
    test_plan_and_forge_kernels_have_layouts();
    test_packer_orders_and_refuses();
    test_packer_tail_drop();
    test_box_choosers();
    std::printf("test_kernel_binders: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
