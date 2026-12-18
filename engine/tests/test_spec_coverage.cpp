// Spec coverage of the engine compile front: every spec key the parser never reads is reported by its dotted path
// (ModelGraphSpec::unhandled_keys), a strict compile refuses such a spec, and the engine compile report (the
// `banz_unified_runner --engine-compile-json` body) carries the result as one JSON document.
#include "banz/compile_report.hpp"
#include "banz/layer_graph.hpp"

#include "spec_text_util.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace spec_text;

void test_unread_keys_are_named(const std::string& base_text) {
    std::string text = insert_after_brace(base_text, "", "\"zz_vision_tower\": {\"depth\": 32},");
    text = insert_after_brace(text, "\"dimensions\"", "\"compress_ratios\": [0, 2],");
    ge::ModelGraphSpec spec{};
    std::string err;
    check(ge::ModelGraphSpec::parse_json(text, spec, &err), "spec with extra keys still parses " + err);
    check(has(spec.unhandled_keys, "zz_vision_tower"), "an unread top-level block is named");
    check(has(spec.unhandled_keys, "dimensions.compress_ratios"), "an unread nested key is named by its path");
    check(!has(spec.unhandled_keys, "zz_vision_tower.depth"), "children of an unread block are not repeated");
    check(!has(spec.unhandled_keys, "architecture"), "a block the parser reads is not named");
    check(!has(spec.unhandled_keys, "architecture.hidden_size"), "a key the parser reads is not named");
}

void test_provenance_and_lever_keys_are_not_gaps(const std::string& base_text) {
    const std::string text = insert_after_brace(base_text, "\"hf_reference\"", "\"zz_repo_note\": \"x\",");
    ge::ModelGraphSpec spec{};
    std::string err;
    check(ge::ModelGraphSpec::parse_json(text, spec, &err), "spec parses " + err);
    check(!has(spec.unhandled_keys, "hf_reference.zz_repo_note"), "provenance under hf_reference is not a gap");
    check(!has(spec.unhandled_keys, "levers"), "levers belong to the engine lever merge, not a gap");
    check(has(spec.unhandled_keys, "runner_levers"), "runner_levers stays a gap (no engine module reads it)");
}

bool any_starts_with(const std::vector<std::string>& items, const std::string& prefix) {
    return std::any_of(items.begin(), items.end(), [&](const std::string& s) { return s.rfind(prefix, 0) == 0; });
}

// A map block (keys chosen by the spec author) is consumed whole by the parser, so none of its entries is a gap.
void test_map_entries_are_read(const std::string& base_text) {
    const std::string text = insert_after_brace(base_text, "\"adaptive_k_targets\"", "\"zz_c32\": 9,");
    ge::ModelGraphSpec spec{};
    std::string err;
    check(ge::ModelGraphSpec::parse_json(text, spec, &err), "spec with an extra map entry parses " + err);
    const auto& targets = spec.decode_loop.speculation.adaptive_k_targets;
    check(targets.size() == 4u && targets.count("zz_c32") == 1u && targets.at("zz_c32") == 9u,
          "every adaptive_k_targets entry is parsed, including an author-chosen key");
    check(!any_starts_with(spec.unhandled_keys, "decode_loop.speculation.adaptive_k_targets"),
          "entries of a parsed map are not named as gaps");
    check(has(spec.unhandled_keys, "decode_loop.speculation.cow_state_slots_formula"),
          "a real gap next to the map is still named");
}

void test_strict_compile_refuses_unread_keys(const std::string& base_text) {
    const std::string text = insert_after_brace(base_text, "\"dimensions\"", "\"compress_ratios\": [0, 2],");
    ge::ModelGraphSpec spec{};
    std::string err;
    check(ge::ModelGraphSpec::parse_json(text, spec, &err), "spec parses " + err);
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(1u, 0u);
    ge::LayerGraph planning{};
    ge::CompileVerificationReport planning_rep{};
    const bool planning_ok = ge::LayerGraph::compile(spec, opts, planning, &planning_rep);
    check(planning_ok, "a planning compile still passes");
    check(has(planning_rep.unhandled_spec_keys, "dimensions.compress_ratios"), "the compile report lists the key");
    opts.strict_spec = true;
    ge::LayerGraph strict{};
    ge::CompileVerificationReport strict_rep{};
    const bool strict_ok = ge::LayerGraph::compile(spec, opts, strict, &strict_rep);
    check(!strict_ok && !strict_rep.ok, "a strict compile refuses the spec");
    check(any_error_names(strict_rep.errors, "dimensions.compress_ratios"), "the strict error names the key");
}

void test_compile_report_json(const std::string& models_dir) {
    banz::CompileReportRequest req{};
    req.spec_path = models_dir + "/qwen4_35b_a3b.json";
    req.tp = 1u;
    const banz::CompileReportResult good = banz::build_compile_report(req);
    check(good.exit_code == 0, "qwen4 TP1 report exits 0");
    for (const char* field : {"\"schema\": \"banz.engine_compile.v1\"", "\"ok\": true", "\"tp\": 1",
                              "\"unhandled_spec_keys\": [", "\"missing_kernels\": [", "\"required_mme_shapes\": [",
                              "\"hbm\": {", "\"by_kind\": {"}) {
        check(good.json.find(field) != std::string::npos, std::string("report has ") + field);
    }
    banz::CompileReportRequest missing = req;
    missing.spec_path = models_dir + "/no_such_spec.json";
    const banz::CompileReportResult unreadable = banz::build_compile_report(missing);
    check(unreadable.exit_code == 2, "an unreadable spec exits 2");
    check(unreadable.json.find("\"ok\": false") != std::string::npos, "an unreadable spec reports ok false");
    banz::CompileReportRequest odd_tp = req;
    odd_tp.tp = 3u;
    const banz::CompileReportResult refused = banz::build_compile_report(odd_tp);
    check(refused.exit_code == 1, "an unsupported TP is a gate fail (exit 1)");
    check(refused.json.find("\"errors\": [\"") != std::string::npos, "the gate fail carries its errors");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_banz_spec_coverage <models dir>\n");
        return 2;
    }
    const std::string models_dir = argv[1];
    const std::string base_text = read_text(models_dir + "/qwen4_35b_a3b.json");
    if (base_text.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s/qwen4_35b_a3b.json\n", models_dir.c_str());
        return 2;
    }
    test_unread_keys_are_named(base_text);
    test_provenance_and_lever_keys_are_not_gaps(base_text);
    test_map_entries_are_read(base_text);
    test_strict_compile_refuses_unread_keys(base_text);
    test_compile_report_json(models_dir);
    std::printf("%s: %d failed\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
