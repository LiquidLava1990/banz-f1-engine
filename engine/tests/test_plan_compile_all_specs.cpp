// CPU only plan-compile test for every model spec (port plan V11-18; B3 test_tp8_shapes pattern). For each spec and
// each TP in {1, 2, 4, 8} the spec lists, every rank at rows 1, 8 and 32 must compile through ge::LayerGraph::compile
// with every kernel resolved, and the step must fit the PreparedChain sync budget and, at TP 2 or more, the in-chain
// all-reduce budget (banz/plan_budget_audit.hpp). A TP the spec does not list must be refused. Writes a JSON summary
// per spec (referenced kernels, launches, budgets, the engine's unread spec keys) with the E2 compile report
// (`banz::build_compile_report`, the body of `banz_unified_runner --engine-compile-json`) embedded per TP, so
// tools/banz_card_gap.py reads the same dropped-key list, errors and missing kernels the runner reports.
// Use: test_plan_compile_all_specs OUT_JSON SPEC_JSON...
#include "banz/compile_report.hpp"
#include "banz/layer_graph.hpp"
#include "banz/plan_budget_audit.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace pa = banz::plan_audit;

constexpr uint32_t kContextLen = 4096u;  // the E2 default, so both verdicts see the same HBM budget
constexpr uint32_t kReportRows = 32u;

int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& where, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL [%s]: %s\n", where.c_str(), what.c_str());
}

struct TpResult {
    uint32_t tp = 0u;
    bool listed = false;
    bool ok = true;
    std::set<std::string> errors;
    pa::StepLaunchCount launches{};  // rank 0, rows 32
    uint32_t tpc_slots = 0u, mme_slots = 0u, ar_max_sob = 0u;
    std::set<std::string> budget_problems;
};

struct SpecResult {
    std::string path, model_id;
    std::vector<TpResult> tps;
    std::set<std::string> kernels, missing_kernels;
    std::vector<std::string> unhandled_keys;          // ModelGraphSpec::unhandled_keys, as E2 reports them
    std::map<uint32_t, banz::CompileReportResult> e2;  // E2 document per TP (listed or not)
};

std::string esc(const std::string& s) {
    std::string o;
    for (const char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c == '\n' ? ' ' : c);
    }
    return o;
}

std::string json_list(const std::set<std::string>& items) {
    std::string o = "[";
    for (const auto& s : items) o += (o.size() > 1 ? ",\"" : "\"") + esc(s) + "\"";
    return o + "]";
}

void audit_step(const ge::LayerGraph& graph, const ge::ModelGraphSpec& spec, uint32_t rank, uint32_t rows,
                TpResult& t) {
    const pa::ChainBudgetReport chain = pa::audit_chain_budget(graph);
    for (const auto& p : chain.problems) t.budget_problems.insert("chain: " + p);
    if (t.tp >= 2u) {
        const pa::AllReduceBudgetReport ar =
            pa::audit_allreduce_budget(t.tp, rank, rows, spec.hidden_size, chain.launches.collectives);
        for (const auto& p : ar.problems) t.budget_problems.insert("all-reduce rows " + std::to_string(rows) + ": " + p);
        t.ar_max_sob = std::max(t.ar_max_sob, ar.max_sob_value);
    }
    if (rank == 0u && rows == 32u) {
        t.launches = chain.launches;
        t.tpc_slots = chain.tpc_slots_needed;
        t.mme_slots = chain.mme_slots_needed;
    }
}

void compile_one(const ge::ModelGraphSpec& spec, uint32_t rank, uint32_t rows, TpResult& t, SpecResult& s) {
    const std::string w = s.model_id + " tp" + std::to_string(t.tp) + " rank" + std::to_string(rank) + " rows" +
                          std::to_string(rows);
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(t.tp, rank);
    opts.batch_rows = rows;
    opts.context_len = kContextLen;
    ge::LayerGraph graph;
    ge::CompileVerificationReport rep;
    const bool ok = ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok;
    for (const auto& e : rep.errors) t.errors.insert(e);
    s.kernels.insert(rep.referenced_kernels.begin(), rep.referenced_kernels.end());
    s.missing_kernels.insert(rep.missing_kernels.begin(), rep.missing_kernels.end());
    t.ok = t.ok && ok;
    check(ok, w, "the engine compiles the plan with every kernel resolved");
    if (!ok) return;
    audit_step(graph, spec, rank, rows, t);
}

void run_tp(const ge::ModelGraphSpec& spec, uint32_t tp, SpecResult& s) {
    TpResult t;
    t.tp = tp;
    t.listed = spec.sharding.supported_tp.empty() ? tp == spec.sharding.default_tp : spec.supports_tp(tp);
    if (!t.listed) {
        ge::LayerGraph graph;
        ge::CompileVerificationReport rep;
        const bool ok = ge::LayerGraph::compile(spec, ge::CompileOptions::for_cpu_dry_run(tp, 0u), graph, &rep);
        check(!ok && !rep.tp_valid, s.model_id + " tp" + std::to_string(tp), "a TP the spec does not list is refused");
        s.tps.push_back(t);
        return;
    }
    for (uint32_t rows : {1u, 8u, 32u}) {
        for (uint32_t rank = 0u; rank < tp; ++rank) compile_one(spec, rank, rows, t, s);
    }
    check(t.budget_problems.empty(), s.model_id + " tp" + std::to_string(tp), "the step fits the sync budgets");
    for (const auto& p : t.budget_problems) std::fprintf(stderr, "  [%s tp%u] %s\n", s.model_id.c_str(), tp, p.c_str());
    s.tps.push_back(t);
}

std::string tp_json(const TpResult& t) {
    std::ostringstream o;
    o << "{\"tp\":" << t.tp << ",\"listed\":" << (t.listed ? "true" : "false") << ",\"ok\":"
      << (t.ok ? "true" : "false") << ",\"errors\":" << json_list(t.errors) << ",\"tpc_launches\":"
      << t.launches.tpc_launches << ",\"mme_launches\":" << t.launches.mme_launches << ",\"collectives\":"
      << t.launches.collectives << ",\"tpc_sob_slots\":" << t.tpc_slots << ",\"mme_sob_slots\":" << t.mme_slots
      << ",\"ar_max_sob\":" << t.ar_max_sob << ",\"budget_problems\":" << json_list(t.budget_problems) << "}";
    return o.str();
}

std::string e2_json(const SpecResult& s) {
    std::string o = "{";
    for (const auto& [tp, r] : s.e2) {
        o += (o.size() > 1 ? ",\"" : "\"") + std::to_string(tp) + "\":{\"exit_code\":" + std::to_string(r.exit_code) +
             ",\"report\":" + r.json + "}";
    }
    return o + "}";
}

std::string spec_json(const SpecResult& s) {
    std::string tps = "[";
    for (const auto& t : s.tps) tps += (tps.size() > 1 ? "," : "") + tp_json(t);
    return "{\"path\":\"" + esc(s.path) + "\",\"model_id\":\"" + esc(s.model_id) + "\",\"tps\":" + tps +
           "],\"referenced_kernels\":" + json_list(s.kernels) + ",\"missing_kernels\":" +
           json_list(s.missing_kernels) + ",\"unhandled_spec_keys\":" +
           json_list({s.unhandled_keys.begin(), s.unhandled_keys.end()}) + ",\"engine_compile\":" + e2_json(s) + "}";
}

// E2 (the runner's compile report) and this test must agree on every TP: same verdict, same unread keys.
void check_e2_agrees(const SpecResult& s) {
    for (const auto& t : s.tps) {
        const auto it = s.e2.find(t.tp);
        const bool e2_ok = it != s.e2.end() && it->second.exit_code == 0;
        check(e2_ok == (t.listed && t.ok), s.model_id + " tp" + std::to_string(t.tp),
              "the E2 compile report gives the same verdict as the per-rank compile");
    }
}

void print_row(const SpecResult& s) {
    for (const auto& t : s.tps) {
        if (!t.listed) continue;
        std::printf("%-28s tp%u %s  tpc %4u  mme %4u  ar %3u  sob slots %u/%u  ar sob peak %5u  unread keys %zu\n",
                    s.model_id.c_str(), t.tp, t.ok ? "ok  " : "FAIL", t.launches.tpc_launches,
                    t.launches.mme_launches, t.launches.collectives, t.tpc_slots, t.mme_slots, t.ar_max_sob,
                    s.unhandled_keys.size());
    }
}

// rows x hidden x 2 is computed in checked 64-bit math before it narrows to the 1 MiB receive slot: a payload
// that wraps 32 or 64 bits is flagged, never planned as a small one.
void self_test_payload_bounds() {
    const auto ar = [](uint32_t rows, uint32_t hidden) { return pa::audit_allreduce_budget(4u, 0u, rows, hidden, 2u); };
    const auto at_slot = ar(128u, 4096u);
    check(at_slot.fits() && at_slot.payload_bytes == (1u << 20), "auditor", "a payload of exactly the 1 MiB slot fits");
    check(!ar(1u, 524289u).fits(), "auditor", "a payload 2 bytes past the 1 MiB slot is flagged");
    const auto wrap32 = ar(0x80000008u, 1u); // 2^32 + 16 bytes: 16 in 32-bit math
    check(!wrap32.fits() && wrap32.payload_bytes == 0x100000010ull, "auditor", "a payload that wraps 32 bits is flagged");
    const auto wrap64 = ar(0xFFFFFFFFu, 0xFFFFFFFFu); // (2^32 - 1)^2 x 2 wraps 64 bits; 2 in 32-bit math
    check(!wrap64.fits(), "auditor", "a payload that wraps 64 bits is flagged");
}

// The auditor must be able to fail: a broken sync layout and an odd all-reduce count are both flagged.
void self_test_auditor(const std::string& any_spec_path) {
    ge::ModelGraphSpec spec;
    std::string err;
    if (!ge::ModelGraphSpec::load_file(any_spec_path, spec, &err)) return;
    ge::LayerGraph graph;
    const uint32_t tp = spec.sharding.default_tp;
    if (!ge::LayerGraph::compile(spec, ge::CompileOptions::for_cpu_dry_run(tp, 0u), graph, nullptr)) return;
    check(pa::audit_chain_budget(graph).fits(), "auditor", "the engine's own chain layout fits");
    ge::ChainSyncConfig dup;
    dup.mme_sobs[1] = dup.tpc_sobs[0];
    check(!pa::audit_chain_budget(graph, dup).fits(), "auditor", "a SOB shared by two slots is flagged");
    ge::ChainSyncConfig far;
    far.mon_mme[1] = 3000u;
    check(!pa::audit_chain_budget(graph, far).fits(), "auditor", "a monitor id above 2047 is flagged");
    check(!pa::audit_allreduce_budget(4u, 0u, 8u, spec.hidden_size, 3u).fits(), "auditor",
          "an odd all-reduce count per step is flagged");
}

bool run_spec(const std::string& path, SpecResult& s) {
    s.path = path;
    ge::ModelGraphSpec spec;
    std::string err;
    if (!ge::ModelGraphSpec::load_file(path, spec, &err)) {
        check(false, path, "spec loads: " + err);
        return false;
    }
    s.model_id = spec.model_id;
    s.unhandled_keys = spec.unhandled_keys;
    for (uint32_t tp : {1u, 2u, 4u, 8u}) {
        run_tp(spec, tp, s);
        s.e2[tp] = banz::build_compile_report({path, tp, 0u, kReportRows, kContextLen, false});
    }
    check_e2_agrees(s);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "use: test_plan_compile_all_specs OUT_JSON SPEC_JSON...\n");
        return 2;
    }
    self_test_payload_bounds();
    self_test_auditor(argv[2]);
    std::string out = "[";
    for (int i = 2; i < argc; ++i) {
        SpecResult s;
        if (!run_spec(argv[i], s)) continue;
        print_row(s);
        out += (out.size() > 1 ? ",\n" : "\n") + spec_json(s);
    }
    std::ofstream(argv[1]) << out << "\n]\n";
    std::printf("test_plan_compile_all_specs: %d specs, %d checks, %d failed\n", argc - 2, g_checks, g_failed);
    std::printf(g_failed == 0 ? "test_plan_compile_all_specs: PASS\n" : "test_plan_compile_all_specs: FAIL\n");
    return g_failed == 0 ? 0 : 1;
}
