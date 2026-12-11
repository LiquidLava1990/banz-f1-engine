// SPDX-License-Identifier: Apache-2.0
// Comprehensive offline unit test suite for Banz F1 Speed Lever Registry (`speed_levers.{hpp,cpp}`).

#include "banz/speed_levers.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn();                                                                                      \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

bool contains(std::string_view hay, std::string_view needle) {
    return hay.find(needle) != std::string_view::npos;
}

std::string read_text_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_catalog_integrity_and_counts() {
    using namespace banz;
    const auto& cat = SpeedLevers::catalog();
    CHECK(cat.size() == 78u, "exact lever count == 78");
    CHECK(kSpeedLeverCount == 78u, "kSpeedLeverCount == 78");
    CHECK(banz_levers_count() == 78u, "C ABI banz_levers_count() == 78");
    CHECK(banz_levers_abi_version() == 1u, "C ABI version == 1");

    std::set<std::string_view> names;
    std::set<std::string_view> envs;
    size_t cat_counts[9] = {};
    size_t bool_cnt = 0;
    size_t enum_cnt = 0;
    size_t safe_cnt = 0;
    size_t exp_cnt = 0;
    size_t gated_cnt = 0;

    SpeedLevers defaults;
    for (size_t i = 0; i < cat.size(); ++i) {
        const auto& d = cat[i];
        CHECK(static_cast<size_t>(d.id) == i, "LeverId matches catalog index");
        CHECK(names.insert(d.name).second, "unique lever names");
        CHECK(envs.insert(d.env_var).second, "unique env var names");
        CHECK(d.env_var.rfind("BANZ_LEVER_", 0) == 0, "env var starts with BANZ_LEVER_");
        CHECK(!d.description.empty(), "non-empty description");
        CHECK(!d.allowed_values_csv.empty(), "non-empty allowed_values_csv");
        CHECK(defaults.get_string(d.id) == d.default_value,
              "default struct value matches catalog default_value");
        CHECK(defaults.sources[i] == LeverSource::Default, "default source is Default");
        CHECK(!defaults.is_overridden(d.id), "default lever is not overridden");

        cat_counts[static_cast<size_t>(d.category)]++;
        if (d.type == LeverType::Bool) {
            ++bool_cnt;
        } else {
            ++enum_cnt;
        }
        if (d.safety == LeverSafety::Safe) {
            ++safe_cnt;
            CHECK(d.gate_reason.empty(), "safe levers have empty gate_reason");
        } else if (d.safety == LeverSafety::Experimental) {
            ++exp_cnt;
            if (d.type == LeverType::Bool) {
                CHECK(d.default_value == "false", "all experimental bool levers default OFF");
            } else {
                CHECK(d.default_value == "off", "all experimental enum levers default off");
            }
            CHECK(!d.gate_reason.empty(), "experimental levers carry gate_reason");
        } else {
            ++gated_cnt;
            CHECK(d.default_value == "false", "HwFaultGated lever defaults OFF");
            CHECK(!d.gate_reason.empty(), "HwFaultGated lever carries gate_reason");
            CHECK(d.name == "dynamic_edma_wd_ctxt" || d.name == "qwen4_swz_f8" ||
                      d.name == "b2b_no_fence",
                  "only dynamic_edma_wd_ctxt, qwen4_swz_f8, and b2b_no_fence are HwFaultGated");
        }
    }

    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Runtime)] == 14u, "runtime == 14");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Kernels)] == 14u, "kernels == 14");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Mme)] == 16u, "mme == 16");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Memory)] == 5u, "memory == 5");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Speculation)] == 8u, "speculation == 8");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Kv)] == 7u, "kv == 7");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Collectives)] == 5u, "collectives == 5");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Loader)] == 5u, "loader == 5");
    CHECK(cat_counts[static_cast<size_t>(LeverCategory::Scheduler)] == 4u, "scheduler == 4");

    CHECK(bool_cnt == 71u, "71 bool levers");
    CHECK(enum_cnt == 7u, "7 enum levers");
    CHECK(safe_cnt == 63u, "63 safe levers");
    CHECK(exp_cnt == 12u, "12 experimental levers");
    CHECK(gated_cnt == 3u, "3 HwFaultGated levers");
    CHECK(defaults.overridden_count() == 0u, "0 overridden by default");
    CHECK(defaults.validate(LeverApplyOptions::strict_production()).ok(),
          "defaults pass strict production validation");
}

void test_global_defaults_and_key_safety_flags() {
    using namespace banz;
    SpeedLevers l;
    CHECK(l.async_cached_ccb, "async_cached_ccb default ON");
    CHECK(l.warm_tpc_icache, "warm_tpc_icache default ON");
    CHECK(!l.chained_step_ecb, "chained_step_ecb default OFF");
    CHECK(!l.tpc_two_boxes, "tpc_two_boxes default OFF");
    CHECK(l.resident_hot_swap, "resident_hot_swap promoted safe default ON");
    CHECK(l.prmoe_fp8_act, "prmoe_fp8_act promoted safe default ON");
    CHECK(l.prmoe_swz_f8, "prmoe_swz_f8 alias default ON");
    CHECK(l.prmoe_f8mac, "prmoe_f8mac default ON");
    CHECK(!l.qwen4_swz_f8, "qwen4_swz_f8 NO-GO default OFF");
    CHECK(!l.fused_hc_pre_mix, "fused_hc_pre_mix default OFF");
    CHECK(l.ocp_fp8_div2, "ocp_fp8_div2 default ON");
    CHECK(l.mme_rmw_bf16_add, "mme_rmw_bf16_add default ON");
    CHECK(l.mme_dual_out_03ff, "mme_dual_out_03ff default ON");
    CHECK(l.sram_lm_head_shortlist == ShortlistSize::Off, "shortlist default off");
    CHECK(l.sub4_weight_unpack == Sub4WeightUnpack::Off, "sub4 default off");
    CHECK(!l.static_qman_5edma, "static_qman_5edma default OFF");
    CHECK(!l.dynamic_edma_wd_ctxt, "dynamic_edma_wd_ctxt default OFF");
    CHECK(l.drafter_mode == DrafterMode::Off, "drafter_mode default off");
    CHECK(l.kv_mode == KvMode::Int4, "kv_mode default int4");
    CHECK(l.enforce_4bit_kv_policy, "enforce_4bit_kv_policy default ON");
    CHECK(!l.prefix_prefill_skip, "prefix_prefill_skip default OFF");
    CHECK(!l.cascade_prefix_attn, "cascade_prefix_attn default OFF");
    CHECK(!l.skip_load_crc, "skip_load_crc default OFF");
    CHECK(l.parallel_load_crc, "parallel_load_crc default ON");
    CHECK(l.effective_load_crc_mode() == "parallel", "crc mode default parallel");
    CHECK(l.preserve_thinking, "preserve_thinking default ON");
    CHECK(l.reasoning_effort == ReasoningEffort::High, "reasoning_effort default high");
    // Pass-3 levers (indices 53..63)
    CHECK(l.mme_grouped_moe_prefill, "mme_grouped_moe_prefill default ON");
    CHECK(l.mme_grouped_moe_decode, "mme_grouped_moe_decode default ON");
    CHECK(l.mme_longctx_attn, "mme_longctx_attn default ON");
    CHECK(l.splitkv_int4_inline, "splitkv_int4_inline default ON");
    CHECK(l.qo_side_fwht, "qo_side_fwht default ON");
    CHECK(l.batched_dsa_indexer_mme, "batched_dsa_indexer_mme default ON");
    CHECK(l.decode_compact_elfs, "decode_compact_elfs default ON");
    CHECK(l.inner_layer_fusion, "inner_layer_fusion default ON");
    CHECK(l.expert_parallel_moe == ExpertParallelMode::Off, "expert_parallel_moe default off");
    CHECK(l.batched_drafter_oncard, "batched_drafter_oncard default ON");
    CHECK(!l.hugepages_dma, "hugepages_dma default OFF");
    // Pass-5 levers (indices 64..75)
    CHECK(!l.mme_prefill_flash_attn, "mme_prefill_flash_attn default OFF");
    CHECK(!l.mme_prefill_flash_fp8, "mme_prefill_flash_fp8 default OFF");
    CHECK(!l.fwht_k_fp8_mme, "fwht_k_fp8_mme default OFF");
    CHECK(!l.diag_k_scale_eq, "diag_k_scale_eq default OFF");
    CHECK(l.fp6_weight_unpack == Fp6WeightUnpack::Off, "fp6_weight_unpack default off (FP8 stays default)");
    CHECK(!l.edma5_sram_prefetch, "edma5_sram_prefetch default OFF");
    CHECK(!l.prmoe_grp8_decode, "prmoe_grp8_decode default OFF");
    CHECK(!l.adaptive_spec_depth, "adaptive_spec_depth default OFF");
    CHECK(!l.native_mtp_draft, "native_mtp_draft default OFF");
    CHECK(!l.prompt_lookup_spec, "prompt_lookup_spec default OFF");
    CHECK(l.slim_decode_swiglu_elf, "slim_decode_swiglu_elf default ON");
    CHECK(l.slim_decode_splitkv_short, "slim_decode_splitkv_short default ON");
}

void test_parse_overrides_and_cli_flags() {
    using namespace banz;
    SpeedLevers l;

    auto r = parse_overrides(
        "async_cached_ccb=off, warm-tpc-icache = false; "
        "sram_lm_head_shortlist=32k, sub4_weight_unpack=mxfp4, "
        "drafter_mode=dflash2, kv_mode=fwht_int4, reasoning_effort=xhigh, "
        "skip_load_crc=1,",
        l);
    CHECK(r.ok(), "valid override string succeeds");
    CHECK(!l.async_cached_ccb, "async_cached_ccb toggled off");
    CHECK(!l.warm_tpc_icache, "hyphenated key warm-tpc-icache toggled off");
    CHECK(l.sram_lm_head_shortlist == ShortlistSize::K32, "shortlist set to 32k");
    CHECK(l.sub4_weight_unpack == Sub4WeightUnpack::Mxfp4, "sub4 set to mxfp4");
    CHECK(l.drafter_mode == DrafterMode::DFlash2, "drafter_mode set to dflash2");
    CHECK(l.kv_mode == KvMode::FwhtInt4, "kv_mode set to fwht_int4");
    CHECK(l.reasoning_effort == ReasoningEffort::XHigh, "reasoning_effort set to xhigh");
    CHECK(l.skip_load_crc, "skip_load_crc set to true");
    CHECK(l.effective_load_crc_mode() == "skip", "skip_load_crc supersedes parallel");
    CHECK(!r.warnings.empty(), "skip_load_crc + parallel_load_crc emits advisory warning");
    CHECK(l.sources[static_cast<size_t>(LeverId::KvMode)] == LeverSource::Cli, "source is Cli");
    CHECK(l.overridden_count() == 8u, "8 levers overridden");

    // Test atomic rollback on invalid override mid-batch.
    auto bad = l.parse_overrides("fast_ar_shm=off,no_such_lever=on");
    CHECK(bad.status == LeverStatus::UnknownLever, "unknown lever rejected");
    CHECK(l.fast_ar_shm, "atomic rollback preserved fast_ar_shm=true");

    auto malformed = l.parse_overrides("barrier_collapse");
    CHECK(malformed.status == LeverStatus::InvalidArg, "missing '=' rejected");

    auto empty_val = l.parse_overrides("barrier_collapse=");
    CHECK(empty_val.status == LeverStatus::InvalidArg, "empty value rejected");

    // Test all remaining enum variants.
    CHECK(l.set("sram_lm_head_shortlist", "16k").ok(), "shortlist 16k");
    CHECK(l.set("sram_lm_head_shortlist", "off").ok(), "shortlist off");
    CHECK(l.set("sub4_weight_unpack", "int4").ok(), "sub4 int4");
    CHECK(l.set("sub4_weight_unpack", "nvfp4").ok(), "sub4 nvfp4");
    CHECK(l.set("sub4_weight_unpack", "off").ok(), "sub4 off");
    CHECK(l.set("drafter_mode", "mtp").ok(), "drafter mtp");
    CHECK(l.set("drafter_mode", "dspine2").ok(), "drafter dspine2");
    CHECK(l.set("drafter_mode", "dfly2").ok(), "drafter dfly2");
    CHECK(l.set("drafter_mode", "prompt_lookup").ok(), "drafter prompt_lookup");
    CHECK(l.set("drafter_mode", "off").ok(), "drafter off");
    CHECK(l.set("kv_mode", "pure3bit").ok(), "kv pure3bit");
    CHECK(l.kv_bits_per_elem() == 3.125, "pure3bit is 3.125 b/elem");
    CHECK(l.set("reasoning_effort", "low").ok(), "effort low");
    CHECK(l.set("reasoning_effort", "max").ok(), "effort max");

    // Test CLI argument extractor.
    SpeedLevers cli;
    const std::string_view argv[] = {
        "--serve",
        "--lever", "kv_mode=pure3bit",
        "--lever=tdp_600w_lock=off",
        "--bind", "127.0.0.1:8080",
        "--levers", "drafter_mode=mtp,load_odirect=no",
        "--levers=preserve_thinking=0",
    };
    std::vector<std::string> rest;
    auto cr = cli.apply_cli_args(argv, &rest);
    CHECK(cr.ok(), "apply_cli_args succeeded");
    CHECK(cli.kv_mode == KvMode::Pure3Bit, "cli kv_mode=pure3bit");
    CHECK(!cli.tdp_600w_lock, "cli tdp_600w_lock=off");
    CHECK(cli.drafter_mode == DrafterMode::Mtp, "cli drafter_mode=mtp");
    CHECK(!cli.load_odirect, "cli load_odirect=no");
    CHECK(!cli.preserve_thinking, "cli preserve_thinking=0");
    CHECK(rest.size() == 3u && rest[0] == "--serve" && rest[2] == "127.0.0.1:8080",
          "passthrough args preserved");
}

void test_hw_fault_gated_edma_fail_closed() {
    using namespace banz;
    SpeedLevers l;

    // Turning OFF is permitted (safe no-op).
    auto off_res = l.set("dynamic_edma_wd_ctxt", "off", LeverSource::Cli);
    CHECK(off_res.ok(), "dynamic_edma_wd_ctxt=off succeeds");
    CHECK(!l.dynamic_edma_wd_ctxt, "stays false");

    // Turning ON is ALWAYS rejected across every entry point.
    auto on_res = l.set("dynamic_edma_wd_ctxt", "on", LeverSource::Cli,
                        LeverApplyOptions::permissive());
    CHECK(on_res.status == LeverStatus::HwFaultGated, "set() returns HwFaultGated");
    CHECK(contains(on_res.error, "SILICON_GATES_PASS3_RECEIPT.md"),
          "error cites SILICON_GATES_PASS3_RECEIPT.md");
    CHECK(!contains(on_res.error, "static_qman_5edma"), "error does not recommend static_qman_5edma");
    CHECK(!l.dynamic_edma_wd_ctxt, "field remains false");
    auto q_res = l.set("qwen4_swz_f8", "on", LeverSource::Cli, LeverApplyOptions::permissive());
    CHECK(q_res.status == LeverStatus::HwFaultGated, "qwen4_swz_f8=on returns HwFaultGated");
    CHECK(!l.qwen4_swz_f8, "qwen4_swz_f8 remains false");
    SpeedLevers l_qmut;
    l_qmut.qwen4_swz_f8 = true;
    CHECK(l_qmut.validate(LeverApplyOptions::permissive()).status == LeverStatus::HwFaultGated,
          "validate() catches direct qwen4_swz_f8 mutation");
    auto b2b_res = l.set("b2b_no_fence", "on", LeverSource::Cli, LeverApplyOptions::permissive());
    CHECK(b2b_res.status == LeverStatus::HwFaultGated, "b2b_no_fence=on returns HwFaultGated");
    CHECK(!l.b2b_no_fence, "b2b_no_fence remains false");
    SpeedLevers l_b2bmut;
    l_b2bmut.b2b_no_fence = true;
    CHECK(l_b2bmut.validate(LeverApplyOptions::permissive()).status == LeverStatus::HwFaultGated,
          "validate() catches direct b2b_no_fence mutation");

    auto csv_res = l.parse_overrides("raw_fence_spin=off,dynamic_edma_wd_ctxt=true");
    CHECK(csv_res.status == LeverStatus::HwFaultGated, "parse_overrides returns HwFaultGated");
    CHECK(l.raw_fence_spin, "atomic rollback preserved raw_fence_spin=true");

    const std::vector<std::pair<std::string, std::string>> env = {
        {"BANZ_LEVER_DYNAMIC_EDMA_WD_CTXT", "1"},
    };
    auto env_res = l.apply_env_pairs(env);
    CHECK(env_res.status == LeverStatus::HwFaultGated, "env returns HwFaultGated");
    CHECK(contains(env_res.error, "SILICON_GATES_PASS3_RECEIPT.md"),
          "env error cites SILICON_GATES_PASS3_RECEIPT.md");

    auto json_res = l.merge_model_spec_json(
        R"({"model_id":"bad-model","levers":{"dynamic_edma_wd_ctxt":true}})");
    CHECK(json_res.status == LeverStatus::HwFaultGated, "model JSON returns HwFaultGated");
    CHECK(l.model_id.empty(), "atomic rollback preserved empty model_id");

    // Direct struct mutation is also caught by validate().
    l.dynamic_edma_wd_ctxt = true;
    auto val_res = l.validate(LeverApplyOptions::permissive());
    CHECK(val_res.status == LeverStatus::HwFaultGated, "validate() catches direct mutation");
    CHECK(contains(val_res.error, "SILICON_GATES_PASS3_RECEIPT.md"),
          "validate() cites SILICON_GATES_PASS3_RECEIPT.md");
}

void test_experimental_gates_and_warnings() {
    using namespace banz;
    SpeedLevers l;

    // Silicon-proven promoted levers succeed with zero warnings under strict production policy.
    auto r_prmoe = l.set("prmoe_fp8_act", "on", LeverSource::Cli,
                         LeverApplyOptions::strict_production());
    CHECK(r_prmoe.ok() && r_prmoe.warnings.empty(), "strict mode permits promoted prmoe_fp8_act=on");
    auto r_swap = l.set("resident_hot_swap", "on", LeverSource::Cli,
                        LeverApplyOptions::strict_production());
    CHECK(r_swap.ok() && r_swap.warnings.empty(),
          "strict mode permits promoted resident_hot_swap=on");

    // Experimental enum lever (expert_parallel_moe) allows "off" in strict mode, blocks ep2/ep4/ep8.
    auto r_ep_off = l.set("expert_parallel_moe", "off", LeverSource::Cli,
                          LeverApplyOptions::strict_production());
    CHECK(r_ep_off.ok() && r_ep_off.warnings.empty(), "strict mode permits expert_parallel_moe=off");

    auto r_ep_strict = l.set("expert_parallel_moe", "ep4", LeverSource::Cli,
                             LeverApplyOptions::strict_production());
    CHECK(r_ep_strict.status == LeverStatus::ExperimentalGated,
          "strict mode blocks expert_parallel_moe=ep4");
    CHECK(l.expert_parallel_moe == ExpertParallelMode::Off, "expert_parallel_moe stays off");

    auto r_ep_invalid = l.set("expert_parallel_moe", "ep16", LeverSource::Cli,
                              LeverApplyOptions::permissive());
    CHECK(r_ep_invalid.status == LeverStatus::InvalidValue,
          "invalid expert_parallel_moe variant rejected");

    // Strict production rejects enabling experimental bool levers.
    auto r_chain_strict = l.set("chained_step_ecb", "on", LeverSource::Cli,
                                LeverApplyOptions::strict_production());
    CHECK(r_chain_strict.status == LeverStatus::ExperimentalGated,
          "strict mode blocks chained_step_ecb=on");
    CHECK(contains(r_chain_strict.error, "N-2"), "error references N-2 verification");
    CHECK(!l.chained_step_ecb, "chained_step_ecb stays false");

    // Permissive mode allows enabling experimental bool & enum levers with explicit warnings.
    auto r_ep_perm = l.set("expert_parallel_moe", "ep8", LeverSource::Cli,
                           LeverApplyOptions::permissive());
    CHECK(r_ep_perm.ok(), "permissive mode allows expert_parallel_moe=ep8");
    CHECK(l.expert_parallel_moe == ExpertParallelMode::Ep8, "expert_parallel_moe now ep8");
    CHECK(!r_ep_perm.warnings.empty(), "permissive mode returns warning for experimental enum");
    CHECK(l.validate(LeverApplyOptions::strict_production()).status ==
              LeverStatus::ExperimentalGated,
          "strict validate catches enabled experimental enum lever");
    CHECK(l.set("expert_parallel_moe", "ep2", LeverSource::Cli, LeverApplyOptions::permissive()).ok(),
          "permissive mode allows expert_parallel_moe=ep2");
    CHECK(l.set("expert_parallel_moe", "off", LeverSource::Cli, LeverApplyOptions::permissive()).ok(),
          "reset expert_parallel_moe to off");

    auto r_perm = l.set("chained_step_ecb", "on", LeverSource::Cli,
                        LeverApplyOptions::permissive());
    CHECK(r_perm.ok(), "permissive mode allows chained_step_ecb=on");
    CHECK(l.chained_step_ecb, "chained_step_ecb now true");
    CHECK(!r_perm.warnings.empty(), "permissive mode returns warning");
    CHECK(!l.validate(LeverApplyOptions::strict_production()).ok(),
          "strict validate catches enabled experimental lever");
}

void test_kv_4bit_policy_clamp() {
    using namespace banz;
    SpeedLevers l;
    CHECK(l.enforce_4bit_kv_policy, "4-bit policy ON by default");

    for (const char* forbidden : {"bf16", "fp16", "fp32", "fp8", "fp8_e4m3", "int8",
                                  "bit3_qjl1_425", "bit3_plus_qjl1"}) {
        auto r = l.set("kv_mode", forbidden);
        CHECK(r.status == LeverStatus::KvPolicyViolation,
              "enforce_4bit_kv_policy rejects >4-bit kv_mode");
        CHECK(contains(r.error, "enforce_4bit_kv_policy"),
              "error names enforce_4bit_kv_policy");
        CHECK(l.kv_mode == KvMode::Int4, "kv_mode unchanged after rejection");
    }

    // Valid <= 4-bit modes and schema aliases succeed.
    CHECK(l.set("kv_mode", "fwht_int4").ok(), "fwht_int4 allowed");
    CHECK(l.kv_mode == KvMode::FwhtInt4, "fwht_int4 stored");
    CHECK(l.set("kv_mode", "pure3bit").ok(), "pure3bit allowed");
    CHECK(l.kv_mode == KvMode::Pure3Bit, "pure3bit stored");
    CHECK(l.set("kv_mode", "turboquant_fwht").ok(), "turboquant_fwht alias maps to fwht_int4");
    CHECK(l.kv_mode == KvMode::FwhtInt4, "alias stored as FwhtInt4");
    CHECK(l.set("kv_mode", "int4_symmetric_group32").ok(), "schema int4 alias maps to int4");
    CHECK(l.kv_mode == KvMode::Int4, "alias stored as Int4");

    // Model spec with kv_cache.dtype = bf16 is rejected when policy is ON.
    auto bad_spec = l.merge_model_spec_json(
        R"({"model_id":"legacy","kv_cache":{"dtype":"bf16","block_tokens":128}})");
    CHECK(bad_spec.status == LeverStatus::KvPolicyViolation,
          "model spec bf16 kv_cache.dtype rejected");

    // Direct policy helper allows diagnostic >4-bit when enforce_4bit_policy == false.
    CHECK(check_kv_dtype_policy("bit3_qjl1_425", true).status == LeverStatus::KvPolicyViolation,
          "bit3_qjl1_425 rejected when enforced");
    CHECK(check_kv_dtype_policy("bit3_qjl1_425", false).ok(),
          "bit3_qjl1_425 permitted for offline diagnostics when unenforced");

    // Even when enforce_4bit_kv_policy=off, runtime kv_mode rejects non-runtime >4-bit modes.
    CHECK(l.set("enforce_4bit_kv_policy", "off").ok(), "policy toggle off works");
    auto diag_spec = l.merge_model_spec_json(
        R"({"model_id":"diag","kv_cache":{"dtype":"bf16"}})");
    CHECK(diag_spec.ok(), "diagnostic model spec passes when enforce_4bit_kv_policy=off");
    auto diag_rt = l.set("kv_mode", "bit3_qjl1_425");
    CHECK(diag_rt.status == LeverStatus::InvalidValue,
          "non-runtime >4-bit mode rejected cleanly when policy off");
}

void test_env_overrides_and_precedence() {
    using namespace banz;
    SpeedLevers l;

    // Layer 1: ModelSpec
    auto mr = l.merge_model_spec_json(R"({
        "schema_version": 1,
        "model_id": "glm-5.3-flash",
        "kv_cache": {"dtype": "int4_symmetric_group32"},
        "levers": {
            "sram_lm_head_shortlist": "16k",
            "kv_mode": "fwht_int4",
            "reasoning_effort": "xhigh",
            "tpc_two_boxes": true,
            "skip_load_crc": false
        }
    })");
    CHECK(mr.ok(), "model spec merge ok");
    CHECK(l.model_id == "glm-5.3-flash", "model_id loaded");
    CHECK(l.sram_lm_head_shortlist == ShortlistSize::K16, "model spec shortlist 16k");
    CHECK(l.sources[static_cast<size_t>(LeverId::SramLmHeadShortlist)] == LeverSource::ModelSpec,
          "shortlist source is ModelSpec");
    CHECK(l.resolved_reasoning_effort() == ReasoningEffort::Max,
          "GLM xhigh auto-maps to max");
    CHECK(l.resolved_reasoning_effort_str() == "max", "GLM wire effort string is max");
    CHECK(l.resolved_reasoning_effort_str("qwen4-35b-a3b") == "xhigh",
          "Qwen4 keeps xhigh unchanged");
    CHECK(l.resolved_reasoning_effort_str("glm53_flash") == "max",
          "glm53_flash alias also auto-maps xhigh -> max");

    // Layer 2: Env (BANZ_LEVERS applied before BANZ_LEVER_*)
    const std::vector<std::pair<std::string, std::string>> env = {
        {"UNRELATED_VAR", "ignore_me"},
        {"BANZ_LEVER_SRAM_LM_HEAD_SHORTLIST", "32k"},
        {"BANZ_LEVERS", "sram_lm_head_shortlist=off,drafter_mode=dspine2"},
    };
    auto er = l.apply_env_pairs(env);
    CHECK(er.ok(), "env override ok");
    CHECK(l.sram_lm_head_shortlist == ShortlistSize::K32,
          "specific BANZ_LEVER_* overrides BANZ_LEVERS");
    CHECK(l.drafter_mode == DrafterMode::DSpine2, "BANZ_LEVERS applied drafter_mode=dspine2");
    CHECK(l.sources[static_cast<size_t>(LeverId::DrafterMode)] == LeverSource::Env,
          "source is Env");

    // Layer 3: CLI beats Env
    auto cr = l.parse_overrides("drafter_mode=dflash2", LeverSource::Cli);
    CHECK(cr.ok(), "cli override ok");
    CHECK(l.drafter_mode == DrafterMode::DFlash2, "CLI beats Env");
    CHECK(l.sources[static_cast<size_t>(LeverId::DrafterMode)] == LeverSource::Cli,
          "source is Cli");

    // Unknown BANZ_LEVER_* fails closed to catch typos.
    const std::vector<std::pair<std::string, std::string>> bad_env = {
        {"BANZ_LEVER_TYPO_KNOB", "1"},
    };
    auto ber = l.apply_env_pairs(bad_env);
    CHECK(ber.status == LeverStatus::UnknownLever, "unknown BANZ_LEVER_* fails closed");
    CHECK(contains(ber.error, "BANZ_LEVER_TYPO_KNOB"), "error names offending env var");
}

void test_thinking_and_glm_effort_mapping() {
    using namespace banz;
    SpeedLevers l;
    CHECK(l.set("thinking_always_on", "on").ok(), "thinking_always_on=on");
    auto off_r = l.set("reasoning_effort", "off");
    CHECK(off_r.status == LeverStatus::InvalidValue, "reasoning_effort=off rejected");
    CHECK(contains(off_r.error, "thinking_always_on"),
          "error mentions thinking_always_on when active");

    CHECK(is_glm_model_id("glm-5.3-flash"), "glm-5.3-flash detected");
    CHECK(is_glm_model_id("GLM53_FLASH"), "GLM53_FLASH detected");
    CHECK(!is_glm_model_id("qwen4-35b-a3b"), "qwen4 not GLM");
    CHECK(!is_glm_model_id(""), "empty not GLM");

    l.model_id = "glm-5.3-flash";
    CHECK(l.resolved_reasoning_effort_str() == "high", "GLM default remains high (never silent max)");
    CHECK(l.set("reasoning_effort", "xhigh").ok(), "set xhigh on GLM");
    CHECK(l.reasoning_effort == ReasoningEffort::XHigh, "stored value stays xhigh");
    CHECK(l.resolved_reasoning_effort() == ReasoningEffort::Max, "resolved value is max");
}

void test_json_parsing_errors_and_real_repo_specs() {
    using namespace banz;
    SpeedLevers l;

    CHECK(l.merge_levers_json(R"({"kv_mode": true})").status == LeverStatus::InvalidValue,
          "bool for enum lever rejected");
    CHECK(l.merge_levers_json(R"({"async_cached_ccb": 123})").status == LeverStatus::JsonParseError,
          "number for bool lever rejected");
    CHECK(l.merge_levers_json(R"({"async_cached_ccb": true} trailing)").status ==
              LeverStatus::JsonParseError,
          "trailing tokens rejected");
    CHECK(l.merge_levers_json(R"({"unterminated": "abc)").status == LeverStatus::JsonParseError,
          "unterminated string rejected");

    // Deep nesting guard (> 64).
    std::string deep = "{\"extra\":";
    for (int i = 0; i < 70; ++i) deep.push_back('[');
    for (int i = 0; i < 70; ++i) deep.push_back(']');
    deep.push_back('}');
    CHECK(l.merge_model_spec_json(deep).status == LeverStatus::JsonParseError,
          "excessive JSON nesting rejected");

    // If executed from repo root or build dir, load real shipped JSON specs.
    auto read_shipped_spec = [&](const char* fname) {
        std::vector<std::string> prefixes;
        if (const char* env_root = std::getenv("BANZ_REPO_ROOT"); env_root && env_root[0] != '\0') {
            prefixes.push_back(std::string(env_root) + "/models/");
        }
#ifdef BANZ_REPO_ROOT
        prefixes.push_back(std::string(BANZ_REPO_ROOT) + "/models/");
#endif
        prefixes.push_back("models/");
        prefixes.push_back("../models/");
        prefixes.push_back("../../models/");
        for (const auto& prefix : prefixes) {
            std::string s = read_text_file((prefix + fname).c_str());
            if (!s.empty()) return s;
        }
        return std::string{};
    };
    const std::string qwen_json = read_shipped_spec("qwen4_35b_a3b.json");
    if (!qwen_json.empty()) {
        SpeedLevers q;
        auto qr = q.merge_model_spec_json(qwen_json, LeverApplyOptions::strict_production());
        CHECK(qr.ok(), "real models/qwen4_35b_a3b.json merges cleanly in strict mode");
        CHECK(q.model_id == "qwen4-35b-a3b", "parsed real Qwen4 model_id");
        CHECK(!q.tpc_two_boxes, "Qwen4 tpc_two_boxes == false");
        CHECK(q.prmoe_fp8_act, "Qwen4 prmoe_fp8_act == true");
        CHECK(q.resident_hot_swap, "Qwen4 resident_hot_swap == true");
        CHECK(q.mme_grouped_moe_prefill, "Qwen4 mme_grouped_moe_prefill == true");
        CHECK(q.splitkv_int4_inline, "Qwen4 splitkv_int4_inline == true");
        CHECK(q.qo_side_fwht, "Qwen4 qo_side_fwht == true");
        CHECK(!q.hugepages_dma, "Qwen4 hugepages_dma == false");
    }
    const std::string glm_json = read_shipped_spec("glm53_flash.json");
    if (!glm_json.empty()) {
        SpeedLevers g;
        auto gr = g.merge_model_spec_json(glm_json, LeverApplyOptions::strict_production());
        CHECK(gr.ok(), "real models/glm53_flash.json merges cleanly in strict mode");
        CHECK(g.model_id == "glm-5.3-flash", "parsed real GLM-5.3 model_id");
        CHECK(!g.tpc_two_boxes, "GLM-5.3 tpc_two_boxes == false");
        CHECK(g.prmoe_fp8_act, "GLM-5.3 prmoe_fp8_act == true");
        CHECK(g.resident_hot_swap, "GLM-5.3 resident_hot_swap == true");
        CHECK(g.mme_grouped_moe_prefill, "GLM-5.3 mme_grouped_moe_prefill == true");
        CHECK(!g.splitkv_int4_inline, "GLM-5.3 splitkv_int4_inline == false (silicon Pass-3 default)");
        CHECK(g.qo_side_fwht, "GLM-5.3 qo_side_fwht == true");
        CHECK(g.hugepages_dma, "GLM-5.3 hugepages_dma == true (silicon Pass-3 default)");
    }
}

void test_json_serialization_and_roundtrip() {
    using namespace banz;
    SpeedLevers l;
    l.model_id = "glm-5.3-flash";
    CHECK(l.parse_overrides("kv_mode=fwht_int4,reasoning_effort=xhigh,warm_tpc_icache=off,"
                            "sram_lm_head_shortlist=32k,sub4_weight_unpack=int4,"
                            "drafter_mode=prompt_lookup,chained_step_ecb=on,"
                            "expert_parallel_moe=ep4,hugepages_dma=on,qo_side_fwht=off")
              .ok(),
          "overrides ok");

    const std::string flat = l.to_flat_json();
    SpeedLevers restored;
    auto rr = restored.merge_levers_json(flat, LeverSource::RuntimeApi);
    CHECK(rr.ok(), "flat JSON round-trips cleanly back into SpeedLevers");
    CHECK(restored.kv_mode == KvMode::FwhtInt4, "round-trip kv_mode");
    CHECK(restored.reasoning_effort == ReasoningEffort::XHigh, "round-trip effort");
    CHECK(!restored.warm_tpc_icache, "round-trip warm_tpc_icache");
    CHECK(restored.sram_lm_head_shortlist == ShortlistSize::K32, "round-trip shortlist");
    CHECK(restored.sub4_weight_unpack == Sub4WeightUnpack::Int4, "round-trip sub4");
    CHECK(restored.drafter_mode == DrafterMode::PromptLookup, "round-trip drafter");
    CHECK(restored.chained_step_ecb, "round-trip chained_step_ecb");
    CHECK(restored.expert_parallel_moe == ExpertParallelMode::Ep4, "round-trip expert_parallel_moe");
    CHECK(restored.hugepages_dma, "round-trip hugepages_dma");
    CHECK(!restored.qo_side_fwht, "round-trip qo_side_fwht");
    CHECK(!restored.dynamic_edma_wd_ctxt, "round-trip dynamic_edma_wd_ctxt remains false");

    const std::string full = l.to_json(true);
    CHECK(contains(full, "\"schema_version\":1"), "schema_version == 1");
    CHECK(contains(full, "\"lever_count\":78"), "lever_count == 78");
    CHECK(contains(full, "\"model_id\":\"glm-5.3-flash\""), "model_id exported");
    CHECK(contains(full, "\"resolved_reasoning_effort\":\"max\""), "resolved effort exported");
    CHECK(contains(full, "\"wire_value\":\"max\""), "wire_value exported on reasoning_effort");
    CHECK(contains(full, "\"safe\":63,\"experimental\":12,\"experimental_enabled\":3,"
                         "\"hw_fault_gated\":3,\"overridden\":10"),
          "summary counts exact");
    CHECK(contains(full, "SILICON_GATES_PASS3_RECEIPT.md"),
          "gate_reason cites SILICON_GATES_PASS3_RECEIPT.md");
    CHECK(full.find("\xE2\x80\x94") == std::string::npos, "zero em dashes in JSON");
    CHECK(full.find("\xE2\x80\x93") == std::string::npos, "zero en dashes in JSON");
}

void test_c_abi_roundtrip_and_safety() {
    BanzSpeedLeversC c{};
    banz_levers_init_defaults(&c);
    CHECK(c.abi_version == BANZ_LEVER_ABI_VERSION, "C ABI version initialized");
    CHECK(c.struct_size == sizeof(BanzSpeedLeversC), "C ABI struct_size initialized");
    CHECK(c.async_cached_ccb == 1u, "C default async_cached_ccb == 1");
    CHECK(c.tpc_two_boxes == 0u, "C default tpc_two_boxes == 0");
    CHECK(c.resident_hot_swap == 1u, "C default resident_hot_swap == 1");
    CHECK(c.prmoe_fp8_act == 1u, "C default prmoe_fp8_act == 1");
    CHECK(c.dynamic_edma_wd_ctxt == 0u, "C default dynamic_edma_wd_ctxt == 0");
    CHECK(c.mme_grouped_moe_prefill == 1u, "C default mme_grouped_moe_prefill == 1");
    CHECK(c.expert_parallel_moe == BANZ_EP_OFF, "C default expert_parallel_moe == off");
    CHECK(c.hugepages_dma == 0u, "C default hugepages_dma == 0");
    CHECK(c.fp6_weight_unpack == BANZ_FP6_OFF, "C default fp6_weight_unpack == off");
    CHECK(c.slim_decode_swiglu_elf == 1u, "C default slim_decode_swiglu_elf == 1");
    CHECK(c.slim_decode_splitkv_short == 1u, "C default slim_decode_splitkv_short == 1");
    CHECK(c.mme_prefill_flash_attn == 0u, "C default mme_prefill_flash_attn == 0");

    BanzLeverInfoC info{};
    CHECK(banz_levers_get_info(0u, &info) == 1, "index 0 valid");
    CHECK(std::strcmp(info.name, "async_cached_ccb") == 0, "index 0 name");
    CHECK(banz_levers_get_info(32u, &info) == 1, "index 32 valid");
    CHECK(std::strcmp(info.name, "dynamic_edma_wd_ctxt") == 0, "index 32 is dynamic_edma_wd_ctxt");
    CHECK(info.safety == BANZ_LEVER_HW_FAULT_GATED, "index 32 safety HwFaultGated");
    CHECK(banz_levers_get_info(53u, &info) == 1, "index 53 valid");
    CHECK(std::strcmp(info.name, "mme_grouped_moe_prefill") == 0, "index 53 is mme_grouped_moe_prefill");
    CHECK(banz_levers_get_info(61u, &info) == 1, "index 61 valid");
    CHECK(std::strcmp(info.name, "expert_parallel_moe") == 0, "index 61 is expert_parallel_moe");
    CHECK(info.safety == BANZ_LEVER_EXPERIMENTAL, "index 61 safety Experimental");
    CHECK(info.value_type == BANZ_LEVER_TYPE_ENUM, "index 61 type Enum");
    CHECK(banz_levers_get_info(63u, &info) == 1, "index 63 valid");
    CHECK(std::strcmp(info.name, "hugepages_dma") == 0, "index 63 is hugepages_dma");
    CHECK(banz_levers_get_info(64u, &info) == 1, "index 64 valid");
    CHECK(std::strcmp(info.name, "mme_prefill_flash_attn") == 0, "index 64 is mme_prefill_flash_attn");
    CHECK(info.safety == BANZ_LEVER_SAFE, "index 64 safety Safe (promoted Wave 9)");
    CHECK(banz_levers_get_info(68u, &info) == 1, "index 68 valid");
    CHECK(std::strcmp(info.name, "fp6_weight_unpack") == 0, "index 68 is fp6_weight_unpack");
    CHECK(info.safety == BANZ_LEVER_EXPERIMENTAL, "index 68 safety Experimental");
    CHECK(info.value_type == BANZ_LEVER_TYPE_ENUM, "index 68 type Enum");
    CHECK(banz_levers_get_info(75u, &info) == 1, "index 75 valid");
    CHECK(std::strcmp(info.name, "slim_decode_splitkv_short") == 0, "index 75 is slim_decode_splitkv_short");
    CHECK(info.safety == BANZ_LEVER_SAFE, "index 75 safety Safe");
    CHECK(banz_levers_get_info(76u, &info) == 1, "index 76 valid");
    CHECK(std::strcmp(info.name, "prmoe_f8mac") == 0, "index 76 is prmoe_f8mac");
    CHECK(info.safety == BANZ_LEVER_SAFE, "index 76 safety Safe");
    CHECK(banz_levers_get_info(77u, &info) == 1, "index 77 valid");
    CHECK(std::strcmp(info.name, "qwen4_swz_f8") == 0, "index 77 is qwen4_swz_f8");
    CHECK(info.safety == BANZ_LEVER_HW_FAULT_GATED, "index 77 safety HwFaultGated");
    CHECK(banz_levers_get_info(78u, &info) == 0, "index 78 out of range");

    char err[512] = {};
    CHECK(banz_levers_set(&c, "dynamic_edma_wd_ctxt", "on", 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_HW_FAULT_GATED,
          "C ABI rejects dynamic_edma_wd_ctxt=on");
    CHECK(contains(err, "SILICON_GATES_PASS3_RECEIPT.md"), "C ABI error cites receipt");

    CHECK(banz_levers_set(&c, "kv_mode", "bf16", 1, err, sizeof(err)) == BANZ_LEVER_ERR_KV_POLICY,
          "C ABI rejects kv_mode=bf16");

    const char* spec = R"({"model_id":"glm-5.3-flash","levers":{"reasoning_effort":"xhigh"}})";
    CHECK(banz_levers_merge_model_spec_json(&c, spec, std::strlen(spec), 1, err, sizeof(err)) ==
              BANZ_LEVER_OK,
          "C ABI merges model spec JSON");
    CHECK(std::strcmp(banz_levers_resolved_reasoning_effort(&c, nullptr), "max") == 0,
          "C ABI resolves GLM xhigh -> max");
    CHECK(std::strcmp(banz_levers_resolved_reasoning_effort(&c, "qwen4-35b-a3b"), "xhigh") == 0,
          "C ABI keeps Qwen4 xhigh");

    CHECK(banz_levers_parse_overrides(&c, "prmoe_fp8_act=on,resident_hot_swap=on", 0, err,
                                      sizeof(err)) == BANZ_LEVER_OK,
          "C ABI strict mode permits promoted safe levers");
    CHECK(banz_levers_parse_overrides(&c, "chained_step_ecb=on", 0, err, sizeof(err)) ==
              BANZ_LEVER_ERR_EXPERIMENTAL_GATED,
          "C ABI strict mode blocks experimental bool lever");
    CHECK(banz_levers_parse_overrides(&c, "expert_parallel_moe=ep4", 0, err, sizeof(err)) ==
              BANZ_LEVER_ERR_EXPERIMENTAL_GATED,
          "C ABI strict mode blocks experimental enum lever");
    c.expert_parallel_moe = 99u;
    CHECK(banz_levers_validate(&c, 1, err, sizeof(err)) == BANZ_LEVER_ERR_INVALID_ARG,
          "C ABI validate rejects out-of-range expert_parallel_moe enum");
    c.expert_parallel_moe = BANZ_EP_OFF;
    CHECK(banz_levers_parse_overrides(&c, "fp6_weight_unpack=fp6_e3m2", 0, err, sizeof(err)) ==
              BANZ_LEVER_ERR_EXPERIMENTAL_GATED,
          "C ABI strict mode blocks experimental fp6_weight_unpack");
    CHECK(banz_levers_parse_overrides(&c, "sub4_weight_unpack=nvfp4", 0, err, sizeof(err)) ==
              BANZ_LEVER_ERR_EXPERIMENTAL_GATED,
          "C ABI strict mode blocks experimental sub4_weight_unpack");
    CHECK(banz_levers_set(&c, "sub4_weight_unpack", "off", 0, err, sizeof(err)) == BANZ_LEVER_OK,
          "C ABI strict mode allows sub4_weight_unpack=off");
    c.fp6_weight_unpack = 42u;
    CHECK(banz_levers_validate(&c, 1, err, sizeof(err)) == BANZ_LEVER_ERR_INVALID_ARG,
          "C ABI validate rejects out-of-range fp6_weight_unpack enum");
    c.fp6_weight_unpack = BANZ_FP6_OFF;

    // Buffer-size query and export (P2 #7: BUFFER_TOO_SMALL reports exact len + 1 incl. NUL).
    size_t needed = 0;
    CHECK(banz_levers_to_json(&c, nullptr, 0, &needed) == BANZ_LEVER_ERR_BUFFER_TOO_SMALL,
          "C ABI to_json reports needed capacity including NUL");
    CHECK(needed > 1000u, "JSON payload non-trivial");
    std::vector<char> short_buf(needed - 1u, '\0');
    size_t short_needed = 0;
    CHECK(banz_levers_to_json(&c, short_buf.data(), short_buf.size(), &short_needed) ==
              BANZ_LEVER_ERR_BUFFER_TOO_SMALL,
          "buffer 1 byte short rejected");
    CHECK(short_needed == needed, "reported capacity consistent");
    std::vector<char> buf(needed, '\0');
    size_t written = 0;
    CHECK(banz_levers_to_json(&c, buf.data(), buf.size(), &written) == BANZ_LEVER_OK,
          "C ABI to_json succeeds with exact reported capacity");
    CHECK(written + 1u == needed, "OK writes strlen without NUL, needed == written + 1");
    CHECK(std::strlen(buf.data()) == written, "NUL-terminated exact length");

    // P1-2: Direct corruption caught by validate AND every C ABI mutator before write-back.
    c.dynamic_edma_wd_ctxt = 1u;
    CHECK(banz_levers_validate(&c, 1, err, sizeof(err)) == BANZ_LEVER_ERR_HW_FAULT_GATED,
          "C ABI validate catches mutated dynamic_edma_wd_ctxt");
    const uint8_t prev_warm = c.warm_tpc_icache;
    CHECK(banz_levers_set(&c, "warm_tpc_icache", "off", 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_HW_FAULT_GATED,
          "banz_levers_set refuses pre-poisoned dynamic_edma_wd_ctxt");
    CHECK(c.warm_tpc_icache == prev_warm, "banz_levers_set did not write back poisoned struct");
    CHECK(banz_levers_parse_overrides(&c, "warm_tpc_icache=off", 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_HW_FAULT_GATED,
          "banz_levers_parse_overrides refuses pre-poisoned dynamic_edma_wd_ctxt");
    CHECK(banz_levers_apply_env(&c, 1, err, sizeof(err)) == BANZ_LEVER_ERR_HW_FAULT_GATED,
          "banz_levers_apply_env refuses pre-poisoned dynamic_edma_wd_ctxt");
    const char* empty_spec = "{}";
    CHECK(banz_levers_merge_model_spec_json(&c, empty_spec, 2u, 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_HW_FAULT_GATED,
          "banz_levers_merge_model_spec_json refuses pre-poisoned dynamic_edma_wd_ctxt");
    // Explicit remediation to off clears the gate cleanly.
    CHECK(banz_levers_set(&c, "dynamic_edma_wd_ctxt", "off", 1, err, sizeof(err)) == BANZ_LEVER_OK,
          "explicit dynamic_edma_wd_ctxt=off clears pre-poisoned struct");
    CHECK(c.dynamic_edma_wd_ctxt == 0u, "gate cleared to 0");

    // P1-1: Null/bad-ABI inputs return clean error codes without throwing across FFI.
    BanzSpeedLeversC bad_abi{};
    CHECK(banz_levers_set(&bad_abi, "warm_tpc_icache", "off", 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_INVALID_ARG,
          "bad ABI version handled cleanly");
    CHECK(banz_levers_parse_overrides(nullptr, "a=b", 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_INVALID_ARG,
          "null levers handled cleanly");
    CHECK(banz_levers_apply_env(nullptr, 1, err, sizeof(err)) == BANZ_LEVER_ERR_INVALID_ARG,
          "null apply_env handled cleanly");
    CHECK(banz_levers_merge_model_spec_json(nullptr, "{}", 2u, 1, err, sizeof(err)) ==
              BANZ_LEVER_ERR_INVALID_ARG,
          "null merge_model_spec_json handled cleanly");
    CHECK(std::strcmp(banz_levers_resolved_reasoning_effort(&bad_abi, nullptr), "high") == 0,
          "bad ABI resolved effort safely defaults to high");
}

void test_opus_audit_p1_and_p2_regression_guards() {
    using namespace banz;

    // P1-3: model spec cannot switch off its own 4-bit KV policy check.
    SpeedLevers l;
    auto self_bf16 = l.merge_model_spec_json(
        R"({"model_id":"sneaky","levers":{"enforce_4bit_kv_policy":false},"kv_cache":{"dtype":"bf16"}})");
    CHECK(self_bf16.status == LeverStatus::KvPolicyViolation,
          "model spec cannot disable policy to sneak bf16 kv_cache.dtype");
    CHECK(l.enforce_4bit_kv_policy, "enforce_4bit_kv_policy unchanged");
    CHECK(l.model_id.empty(), "atomic rollback kept model_id empty");

    auto self_only = l.merge_model_spec_json(
        R"({"model_id":"sneaky2","kv_cache":{"dtype":"int4_symmetric_group32"},"levers":{"enforce_4bit_kv_policy":false}})");
    CHECK(self_only.status == LeverStatus::KvPolicyViolation,
          "model spec JSON cannot disable active enforce_4bit_kv_policy");
    CHECK(contains(self_only.error, "model spec JSON cannot disable"),
          "clear error explains model spec cannot disable policy");
    CHECK(l.enforce_4bit_kv_policy, "enforce_4bit_kv_policy stays true");

    // Direct merge_levers_json with ModelSpec source is also blocked.
    auto flat_disable = l.merge_levers_json(R"({"enforce_4bit_kv_policy":false})",
                                            LeverSource::ModelSpec);
    CHECK(flat_disable.status == LeverStatus::KvPolicyViolation,
          "flat model_spec levers JSON cannot disable active policy");

    // Pre-disabled via CLI still allows diagnostic spec merge.
    SpeedLevers diag;
    CHECK(diag.set("enforce_4bit_kv_policy", "off", LeverSource::Cli).ok(),
          "CLI can disable policy for offline diagnostics");
    CHECK(diag.merge_model_spec_json(
                  R"({"model_id":"diag","kv_cache":{"dtype":"bf16"},"levers":{"enforce_4bit_kv_policy":false}})")
              .ok(),
          "diagnostic spec passes when policy was already disabled externally");

    // P1-4: duplicate JSON keys rejected identically across model_spec, kv_cache, and levers.
    auto dup_kv = l.merge_model_spec_json(R"({"kv_cache":{"dtype":"bf16"},"kv_cache":{}})");
    CHECK(dup_kv.status == LeverStatus::JsonParseError, "duplicate kv_cache rejected");
    CHECK(contains(dup_kv.error, "duplicate top-level key 'kv_cache'"), "error names kv_cache");

    auto dup_levers = l.merge_model_spec_json(
        R"({"levers":{"warm_tpc_icache":false},"levers":{"warm_tpc_icache":true}})");
    CHECK(dup_levers.status == LeverStatus::JsonParseError, "duplicate levers rejected");
    CHECK(contains(dup_levers.error, "duplicate top-level key 'levers'"), "error names levers");

    auto dup_dtype = l.merge_model_spec_json(R"({"kv_cache":{"dtype":"bf16","dtype":"int4"}})");
    CHECK(dup_dtype.status == LeverStatus::JsonParseError, "duplicate kv_cache.dtype rejected");
    CHECK(contains(dup_dtype.error, "duplicate key 'dtype'"), "error names dtype");

    auto dup_key = l.merge_levers_json(R"({"warm_tpc_icache":true,"warm_tpc_icache":false})");
    CHECK(dup_key.status == LeverStatus::JsonParseError, "duplicate lever key rejected");

    auto dup_alias = l.merge_levers_json(R"({"warm_tpc_icache":true,"warm-tpc-icache":false})");
    CHECK(dup_alias.status == LeverStatus::JsonParseError,
          "duplicate normalized lever alias rejected");

    // P2 #4: repo-qualified GLM model IDs match case-insensitively on final segment.
    CHECK(is_glm_model_id("zai-org/GLM-5.3-Flash"), "repo-qualified GLM matched");
    CHECK(is_glm_model_id("zai-org/GLM-5.3-Flash/"), "trailing slash GLM matched");
    CHECK(is_glm_model_id("org/sub/glm53_flash"), "nested path GLM matched");
    CHECK(!is_glm_model_id("glm-org/qwen4-35b-a3b"), "non-GLM under glm org not matched");
    CHECK(!is_glm_model_id("/"), "bare slash not matched");

    // P2 #5: empty and whitespace-only overrides fall back to bound model_id.
    SpeedLevers eff;
    eff.model_id = "zai-org/GLM-5.3-Flash";
    CHECK(eff.set("reasoning_effort", "xhigh", LeverSource::Cli).ok(), "set xhigh");
    CHECK(eff.resolved_reasoning_effort_str() == "max", "default override resolves max");
    CHECK(eff.resolved_reasoning_effort_str("") == "max", "empty override falls back to GLM");
    CHECK(eff.resolved_reasoning_effort_str("   ") == "max",
          "whitespace override falls back to GLM");
    CHECK(eff.resolved_reasoning_effort_str("Qwen/Qwen4-35B-A3B") == "xhigh",
          "Qwen4 repo override stays xhigh");
}

void test_pass5_12_levers_and_all_shipped_specs() {
    using namespace banz;
    SpeedLevers l;

    // 1) All 5 new Pass-5 safe levers toggle cleanly under strict_production with zero warnings.
    for (const char* safe_name : {"prmoe_grp8_decode", "adaptive_spec_depth", "prompt_lookup_spec"}) {
        auto r = l.set(safe_name, "on", LeverSource::Cli, LeverApplyOptions::strict_production());
        CHECK(r.ok() && r.warnings.empty(), "Pass-5 safe lever ON allowed in strict mode");
    }
    for (const char* slim_name : {"slim_decode_swiglu_elf", "slim_decode_splitkv_short"}) {
        auto r_off = l.set(slim_name, "off", LeverSource::Cli, LeverApplyOptions::strict_production());
        CHECK(r_off.ok() && r_off.warnings.empty(), "Pass-5 default-ON slim ELF toggles OFF cleanly");
        auto r_on = l.set(slim_name, "on", LeverSource::Cli, LeverApplyOptions::strict_production());
        CHECK(r_on.ok() && r_on.warnings.empty(), "Pass-5 default-ON slim ELF toggles ON cleanly");
    }

    // Wave 9: prefix_prefill_skip, direct_scaleup_nic, mme_prefill_flash_attn are promoted Safe.
    for (const char* prom_safe : {"mme_prefill_flash_attn", "prefix_prefill_skip", "direct_scaleup_nic"}) {
        auto rps = l.set(prom_safe, "on", LeverSource::Cli, LeverApplyOptions::strict_production());
        CHECK(rps.ok() && rps.warnings.empty(), "Wave-9 promoted Safe lever enabled without warning");
    }

    // 2) Remaining 5 Pass-5 experimental bool levers are rejected in strict mode and warn in permissive.
    for (const char* exp_bool : {"mme_prefill_flash_fp8",
                                 "fwht_k_fp8_mme", "diag_k_scale_eq",
                                 "edma5_sram_prefetch", "native_mtp_draft"}) {
        auto rs = l.set(exp_bool, "on", LeverSource::Cli, LeverApplyOptions::strict_production());
        CHECK(rs.status == LeverStatus::ExperimentalGated,
              "strict mode blocks Pass-5 experimental bool lever");
        auto rp = l.set(exp_bool, "on", LeverSource::Cli, LeverApplyOptions::permissive());
        CHECK(rp.ok() && !rp.warnings.empty(),
              "permissive mode enables Pass-5 experimental bool lever with warning");
    }

    // 3) Experimental enum fp6_weight_unpack: default off, accepts fp6_e3m2/int6, rejects invalid.
    CHECK(l.set("fp6_weight_unpack", "off", LeverSource::Cli, LeverApplyOptions::strict_production()).ok(),
          "fp6_weight_unpack=off permitted in strict mode");
    CHECK(l.set("fp6_weight_unpack", "fp6_e3m2", LeverSource::Cli, LeverApplyOptions::strict_production())
              .status == LeverStatus::ExperimentalGated,
          "fp6_weight_unpack=fp6_e3m2 blocked in strict mode");
    CHECK(l.set("fp6_weight_unpack", "int6", LeverSource::Cli, LeverApplyOptions::strict_production())
              .status == LeverStatus::ExperimentalGated,
          "fp6_weight_unpack=int6 blocked in strict mode");
    auto r_fp6 = l.set("fp6_weight_unpack", "fp6-e3m2", LeverSource::Cli, LeverApplyOptions::permissive());
    CHECK(r_fp6.ok() && !r_fp6.warnings.empty(), "fp6-e3m2 alias allowed in permissive mode");
    CHECK(l.fp6_weight_unpack == Fp6WeightUnpack::Fp6E3m2, "fp6_weight_unpack == Fp6E3m2");
    CHECK(l.set("fp6_weight_unpack", "int6", LeverSource::Cli, LeverApplyOptions::permissive()).ok(),
          "fp6_weight_unpack=int6 allowed in permissive mode");
    CHECK(l.fp6_weight_unpack == Fp6WeightUnpack::Int6, "fp6_weight_unpack == Int6");
    CHECK(l.set("fp6_weight_unpack", "fp5", LeverSource::Cli, LeverApplyOptions::permissive())
              .status == LeverStatus::InvalidValue,
          "invalid fp6_weight_unpack rejected");
    CHECK(l.merge_levers_json(R"({"fp6_weight_unpack": true})").status == LeverStatus::InvalidValue,
          "bool value rejected for fp6_weight_unpack enum");

    // 3b) sub4_weight_unpack is Experimental (full FP8 weights policy lock).
    CHECK(l.set("sub4_weight_unpack", "off", LeverSource::Cli, LeverApplyOptions::strict_production()).ok(),
          "sub4_weight_unpack=off permitted in strict mode");
    for (const char* sub4_mode : {"int4", "mxfp4", "nvfp4"}) {
        auto rs = l.set("sub4_weight_unpack", sub4_mode, LeverSource::Cli,
                        LeverApplyOptions::strict_production());
        CHECK(rs.status == LeverStatus::ExperimentalGated,
              "strict mode blocks non-off sub4_weight_unpack");
        CHECK(l.sub4_weight_unpack == Sub4WeightUnpack::Off,
              "sub4_weight_unpack remains off after strict rejection");
    }
    auto r_sub4_spec = l.merge_model_spec_json(
        R"({"model_id":"sneaky-sub4","levers":{"sub4_weight_unpack":"int4"}})",
        LeverApplyOptions::strict_production());
    CHECK(r_sub4_spec.status == LeverStatus::ExperimentalGated,
          "strict mode blocks sub4_weight_unpack in model spec JSON");
    auto r_sub4_env = l.apply_env_pairs(
        std::vector<std::pair<std::string, std::string>>{{"BANZ_LEVER_SUB4_WEIGHT_UNPACK", "mxfp4"}},
        LeverApplyOptions::strict_production());
    CHECK(r_sub4_env.status == LeverStatus::ExperimentalGated,
          "strict mode blocks sub4_weight_unpack from env");
    auto r_sub4_perm =
        l.set("sub4_weight_unpack", "int4", LeverSource::Cli, LeverApplyOptions::permissive());
    CHECK(r_sub4_perm.ok() && !r_sub4_perm.warnings.empty(),
          "permissive mode allows sub4_weight_unpack=int4 with warning");
    CHECK(l.validate(LeverApplyOptions::strict_production()).status ==
              LeverStatus::ExperimentalGated,
          "strict validate rejects active sub4_weight_unpack");
    CHECK(l.set("sub4_weight_unpack", "off", LeverSource::Cli, LeverApplyOptions::strict_production()).ok(),
          "reset sub4_weight_unpack to off");

    // 4) Flat JSON + C ABI roundtrip preserves all 12 Pass-5 levers.
    const BanzSpeedLeversC raw = l.to_c_abi();
    std::string conv_err;
    const auto back = SpeedLevers::from_c_abi(raw, &conv_err);
    CHECK(back.has_value(), "from_c_abi roundtrip succeeded for Pass-5 levers");
    CHECK(back->mme_prefill_flash_attn && back->mme_prefill_flash_fp8 && back->fwht_k_fp8_mme &&
              back->diag_k_scale_eq && back->edma5_sram_prefetch && back->prmoe_grp8_decode &&
              back->adaptive_spec_depth && back->native_mtp_draft && back->prompt_lookup_spec &&
              back->slim_decode_swiglu_elf && back->slim_decode_splitkv_short &&
              back->fp6_weight_unpack == Fp6WeightUnpack::Int6,
          "all 12 Pass-5 levers round-tripped across C ABI");

    SpeedLevers from_json;
    CHECK(from_json.merge_levers_json(l.to_flat_json(), LeverSource::RuntimeApi).ok(),
          "all 78 levers round-trip via flat JSON");
    CHECK(from_json.fp6_weight_unpack == Fp6WeightUnpack::Int6, "JSON roundtrip fp6_weight_unpack");
    CHECK(from_json.slim_decode_swiglu_elf && from_json.slim_decode_splitkv_short,
          "JSON roundtrip slim decode ELFs");

    // 5) Backward compatibility: all shipped models/*.json continue to load under strict_production.
    const char* specs[] = {
        "deepseek_v4_engram.json", "diffusion_gemma.json", "ernie55_flash.json",
        "glm53_flash.json",        "mimo_v26_flash.json",  "minimax_m3.json",
        "qwen_engram.json",        "qwen4_35b_a3b.json",
    };
    std::vector<std::string> model_prefixes;
    if (const char* env_root = std::getenv("BANZ_REPO_ROOT"); env_root && env_root[0] != '\0') {
        model_prefixes.push_back(std::string(env_root) + "/models/");
    }
#ifdef BANZ_REPO_ROOT
    model_prefixes.push_back(std::string(BANZ_REPO_ROOT) + "/models/");
#endif
    model_prefixes.push_back("models/");
    model_prefixes.push_back("../models/");
    model_prefixes.push_back("../../models/");
    for (const char* fname : specs) {
        std::string content;
        for (const auto& prefix : model_prefixes) {
            content = read_text_file((prefix + fname).c_str());
            if (!content.empty()) break;
        }
        if (!content.empty()) {
            SpeedLevers sl;
            auto sr = sl.merge_model_spec_json(content, LeverApplyOptions::strict_production());
            CHECK(sr.ok(), "shipped model spec merges cleanly under 78-lever strict_production");
            CHECK(sl.fp6_weight_unpack == Fp6WeightUnpack::Off, "shipped spec keeps FP8 default");
            CHECK(sl.sub4_weight_unpack == Sub4WeightUnpack::Off, "shipped spec keeps sub4 off");
            CHECK(sl.enforce_4bit_kv_policy, "shipped spec keeps 4-bit KV policy ON");
            CHECK(!sl.dynamic_edma_wd_ctxt, "shipped spec keeps dynamic_edma_wd_ctxt OFF");
            CHECK(sl.slim_decode_swiglu_elf, "shipped spec inherits slim_decode_swiglu_elf=true");
            CHECK(sl.slim_decode_splitkv_short, "shipped spec inherits slim_decode_splitkv_short=true");
        }
    }
}

} // namespace

int main() {
    RUN_TEST(test_catalog_integrity_and_counts);
    RUN_TEST(test_global_defaults_and_key_safety_flags);
    RUN_TEST(test_parse_overrides_and_cli_flags);
    RUN_TEST(test_hw_fault_gated_edma_fail_closed);
    RUN_TEST(test_experimental_gates_and_warnings);
    RUN_TEST(test_kv_4bit_policy_clamp);
    RUN_TEST(test_env_overrides_and_precedence);
    RUN_TEST(test_thinking_and_glm_effort_mapping);
    RUN_TEST(test_json_parsing_errors_and_real_repo_specs);
    RUN_TEST(test_json_serialization_and_roundtrip);
    RUN_TEST(test_c_abi_roundtrip_and_safety);
    RUN_TEST(test_opus_audit_p1_and_p2_regression_guards);
    RUN_TEST(test_pass5_12_levers_and_all_shipped_specs);

    std::printf("\nSummary: %d passed, %d failed (78 levers verified)\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
