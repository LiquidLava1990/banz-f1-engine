// Banz F1 Engine: the live step dispatch against a recording LaunchPort, with no card.
//
// The port writes every card call with its full arguments (launch params, MME template words, chain op specs, build
// options) to a byte log, so any change in what the dispatch sends shows as a changed log. With
// BANZ_LAUNCH_PORT_DUMP=<dir> each case's log goes to <dir>/<case>.bin for a byte compare across builds. The checks
// pin the paths: chains, prepared launches and their reuse, staged launches, timing, binder grids, the kernel epoch
// eviction, and the error and abort exits.

#include "banz/launch_port.hpp"
#include "banz/speed_levers.hpp"
#include "banz/step_executor.hpp"
#include "recording_port.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace banz {
bool     step_executor_set_levers(const StepExecutor& exec, const SpeedLevers& levers, std::string* err_out);
uint64_t step_executor_last_chain_launches(const StepExecutor& exec);
} // namespace banz

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using namespace banz::testing;

// ---------------------------------------------------------------------------------------------------------------
// Fixtures: a compiled graph with every kernel slot loaded and every MME template cached (no card, no ELF).
// ---------------------------------------------------------------------------------------------------------------

struct SpecCase {
    const char* file;
    const char* label;
    uint32_t    tp;
};

struct RequestCase {
    const char* name;
    uint32_t    decode;
    uint32_t    prefill;
    uint32_t    draft_k;
};

struct DispatchMode {
    const char* name;
    bool        prepared;
    bool        chain;
    bool        timing;
    int         cb;  // 1: callback grids exact, 2: callback grids aligned to 24 (0, no binder, only in the bind exits)
    bool        warm_icache;
};

constexpr RequestCase kRequests[] = {
    {"decode8", 8u, 0u, 0u}, {"prefill512", 0u, 512u, 0u}, {"mixed8p256", 8u, 256u, 0u}, {"mtp4k3", 4u, 0u, 3u}};

// Callback grids start far above any compiled TPC grid, so a grid seen in the log came from the callback.
constexpr uint32_t kCbGridBase = 100000u;

// Every live mode binds its TPC launches through a callback: a live kernel without a binder is refused.
constexpr DispatchMode kModes[] = {
    {"chain_aligned", true, true, false, 2, true},     {"chain_cb", true, true, false, 1, true},
    {"chain_cold_cb", true, true, false, 2, false},    {"prepared_cb", true, false, false, 1, true},
    {"prepared_timed_cb", true, false, true, 2, true}, {"staged_cb", false, false, false, 1, true},
    {"staged_chain_timed_cb", false, true, true, 2, true}};

struct Fixture {
    ge::LayerGraph                  graph;
    ge::MmeDescriptorCache          mme;
    ge::TpcKernelRegistry           tpc;
    ge::SramArena                   sram{0x0000001000000000ULL};
    ge::AbortCoordinator            abort;
    std::map<std::string, uint64_t> weight_vas;
    uint32_t                        tp = 1u;
};

bool compile_spec(const std::string& models, const SpecCase& sc, ge::LayerGraph& graph) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(models + "/" + sc.file, spec, &err)) {
        check(false, std::string("load ") + sc.file + ": " + err);
        return false;
    }
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(sc.tp, 0u);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.batch_rows         = 32u;
    opts.context_len        = 4096u;
    ge::CompileVerificationReport rep{};
    const bool ok = ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok;
    check(ok, std::string("compile ") + sc.file + (rep.errors.empty() ? "" : ": " + rep.errors.front()));
    return ok;
}

void register_kernels(ge::TpcKernelRegistry& reg) {
    uint64_t va = 0x0000001800000000ULL;
    auto add = [&reg, &va](const char* name) {
        ge::TpcKernelImage img{};
        img.name     = name;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        check(reg.register_image(img, va), std::string("register ") + name);
        va += 512ull;
    };
    for (const char* name : ge::kCanonicalTpcKernels) {
        add(name);
    }
    for (const char* name : ge::kOptionalTpcKernels) {
        add(name);
    }
}

banz::StepRequest make_request(const RequestCase& rq, uint64_t abort_epoch) {
    banz::StepRequest req{};
    req.decode_rows          = rq.decode;
    req.prefill_chunk_tokens = rq.prefill;
    req.num_draft_k          = rq.draft_k;
    req.enable_mtp_verify    = rq.draft_k > 0u;
    req.expected_abort_epoch = abort_epoch;
    return req;
}

// Caches a template and a weight VA for every MME op any request plans.
void cache_mme_shapes(Fixture& fx) {
    banz::StepExecConfig cfg{};
    cfg.world_size = fx.tp;
    banz::StepExecutor planner(fx.graph, fx.mme, fx.tpc, fx.sram, cfg);
    uint64_t           w_va = 0x0000002000000000ULL;
    for (const auto& rq : kRequests) {
        for (const auto& op : planner.compile_step_plan(make_request(rq, 0u)).ops) {
            if (op.op_kind != banz::StepOpKind::MME) {
                continue;
            }
            ge::MmeDescriptorTemplate tmpl{};
            tmpl.key = op.mme_shape;
            fx.mme.insert(tmpl);
            const std::string key = (op.layer_idx >= 0) ? ("L" + std::to_string(op.layer_idx) + "." + op.op_name)
                                                        : op.op_name;
            if (fx.weight_vas.emplace(key, w_va).second) {
                w_va += 4096ull;
            }
        }
    }
}

std::unique_ptr<Fixture> make_fixture(const std::string& models, const SpecCase& sc) {
    auto fx = std::make_unique<Fixture>();
    fx->tp  = sc.tp;
    if (!compile_spec(models, sc, fx->graph)) {
        return nullptr;
    }
    check(fx->abort.init_in_process(0u), "abort coordinator init");
    register_kernels(fx->tpc);
    cache_mme_shapes(*fx);
    return fx;
}

// The test binder gives each TPC launch one tensor and one SRF; with refuse_at >= 0 its call of that index refuses.
banz::LiveStepBuffers make_buffers(const Fixture& fx, RecordingPort& port, int cb, int refuse_at) {
    banz::LiveStepBuffers bufs{};
    bufs.op_weight_vas.insert(fx.weight_vas.begin(), fx.weight_vas.end());
    bufs.act_in_va          = 0x0000003000000000ULL;
    bufs.act_out_va         = 0x0000003001000000ULL;
    bufs.residual_va        = 0x0000003002000000ULL;
    bufs.engram_dst_hbm_va  = 0x0000003003000000ULL;
    bufs.mtp_state_hbm_va   = 0x0000003004000000ULL;
    bufs.engram_host_dev_va = 0x0000004000000000ULL;
    bufs.collective_cb      = [&port](const banz::OpDispatchRecord& op, uint64_t va, std::string* err) {
        return port.collective(op, va, err);
    };
    if (cb != 0) {
        auto calls         = std::make_shared<int>(0);
        bufs.tpc_params_cb = [calls, refuse_at](const banz::OpDispatchRecord& op, ge::TpcLaunchParams& p,
                                                std::string* err) {
            if ((*calls)++ == refuse_at) {
                *err = "test binder refuses";
                return false;
            }
            const uint32_t rows = std::max(1u, op.rows);
            p.tensors.push_back(ge::make_tpc_tensor_2d(0x0000005000000000ULL + 0x10000ULL * op.dispatch_idx,
                                                       ge::kTpcDtBf16, 128u, rows, false));
            p.srfs.push_back(op.dispatch_idx);
            p.grid_size[0] = kCbGridBase + rows + 1u;  // off the 24 grid, so exact and aligned grids differ
            return true;
        };
        bufs.tpc_params_exact_grid = (cb == 1);
    }
    return bufs;
}

void put_trace(CallLog& log, const banz::StepExecTrace& tr, uint64_t chain_launches) {
    log.tag("trace");
    log.pod(tr.ok);
    log.pod(tr.aborted);
    log.pod(tr.dry_run);
    log.pod(tr.step_id);
    log.pod(tr.errors.size());
    for (const auto& e : tr.errors) {
        log.text(e);
    }
    log.pod(tr.ops.size());
    for (const auto& op : tr.ops) {
        log.pod(op.dispatch_idx);
        log.pod(op.layer_idx);
        log.pod(op.op_kind);
        log.text(op.op_name);
        log.text(op.tpc_kernel_name);
        log.pod(op.rows);
        log.pod(op.tpc_grid_x);
    }
    log.pod(tr.layer_elapsed_us.size());
    log.pod(tr.total_elapsed_us > 0.0);
    log.pod(chain_launches);
}

// ---------------------------------------------------------------------------------------------------------------
// One case: three live steps (the second reuses every prepared image, the third follows a kernel epoch bump).
// ---------------------------------------------------------------------------------------------------------------

struct CaseRun {
    std::vector<banz::StepExecTrace> steps;
    std::vector<size_t>              marks;  // call index where each step starts, then the end
    std::string                      bytes;
    std::vector<std::string>         names;
    std::vector<uint32_t>            tpc_grids;
    std::vector<size_t>              tpc_tensor_counts;
    uint64_t                         chain_launches = 0u;
};

void set_levers(const banz::StepExecutor& exec, const DispatchMode& mode) {
    banz::SpeedLevers lv{};
    lv.chained_step_ecb = mode.chain;
    lv.warm_tpc_icache  = mode.warm_icache;
    std::string err;
    check(banz::step_executor_set_levers(exec, lv, &err), "set levers: " + err);
}

CaseRun run_case(Fixture& fx, const RequestCase& rq, const DispatchMode& mode, RecordingPort& port, int steps,
                 int refuse_at = -1, const std::function<void(banz::LiveStepBuffers&)>& tweak = {}) {
    CaseRun run;
    port.chain_sync = mode.chain;
    banz::StepExecConfig cfg{};
    cfg.world_size            = fx.tp;
    cfg.use_prepared_launches = mode.prepared;
    cfg.enable_layer_timing   = mode.timing;
    {
        banz::StepExecutor exec(fx.graph, fx.mme, fx.tpc, fx.sram, cfg, nullptr, &fx.abort);
        exec.set_launch_port(&port);
        set_levers(exec, mode);
        banz::LiveStepBuffers bufs = make_buffers(fx, port, mode.cb, refuse_at);
        if (tweak) {
            tweak(bufs);
        }
        for (int s = 0; s < steps; ++s) {
            port.epoch += (s == 2) ? 1u : 0u;
            run.marks.push_back(port.log.names().size());
            banz::StepRequest req = make_request(rq, fx.abort.current_epoch());
            req.step_id           = static_cast<uint64_t>(s + 1);
            run.steps.push_back(exec.execute_live_step(req, bufs));
            run.chain_launches = banz::step_executor_last_chain_launches(exec);
            put_trace(port.log, run.steps.back(), run.chain_launches);
        }
        run.marks.push_back(port.log.names().size());
    }
    run.bytes             = port.log.bytes();
    run.names             = port.log.names();
    run.tpc_grids         = port.tpc_grids;
    run.tpc_tensor_counts = port.tpc_tensor_counts;
    return run;
}

size_t step_calls(const CaseRun& run, int step, const std::string& prefix) {
    return count_calls(run.names, run.marks[static_cast<size_t>(step)], run.marks[static_cast<size_t>(step) + 1u],
                       prefix);
}

void check_paths(const CaseRun& run, const DispatchMode& mode, const std::string& id) {
    for (size_t s = 0; s < run.steps.size(); ++s) {
        check(run.steps[s].ok, id + " step " + std::to_string(s + 1) + " ok" +
                                   (run.steps[s].errors.empty() ? "" : ": " + run.steps[s].errors.front()));
    }
    const bool chains = mode.prepared && mode.chain && !mode.timing;
    check((step_calls(run, 0, "launch_chain") > 0u) == chains, id + " chains used exactly when enabled");
    if (mode.prepared) {
        check(step_calls(run, 1, "prepare_") == 0u, id + " second step reuses every prepared image");
        check(step_calls(run, 2, "prepare_") > 0u, id + " kernel epoch bump prepares again");
    } else {
        check(step_calls(run, 0, "prepare_") + step_calls(run, 0, "launch_prepared") == 0u,
              id + " staged launches only");
    }
    check(!mode.timing || !run.steps[0].layer_elapsed_us.empty(), id + " layer timing recorded");
}

void check_grids(const CaseRun& run, const DispatchMode& mode, const RequestCase& rq, const std::string& id) {
    const bool binder_only = std::all_of(run.tpc_tensor_counts.begin(), run.tpc_tensor_counts.end(),
                                         [](size_t n) { return n == 1u; });
    check(!run.tpc_tensor_counts.empty() && binder_only, id + " every TPC launch carries the binder's tensor only");
    // The 1214 lowering embeds per micro-batch lane (two of 256 rows), so none of its launches spans the 512 rows.
    if (rq.prefill != 512u || id.rfind("dsv41_1214_", 0) == 0u) {
        return;
    }
    const auto has = [&run](uint32_t g) {
        return std::find(run.tpc_grids.begin(), run.tpc_grids.end(), g) != run.tpc_grids.end();
    };
    // 512 rows: the callback asks for 100,513 = 4,188 waves of 24 plus 1, and the 24-TPC alignment folds a tail of
    // 12 or fewer into the full waves (DualStepPlanner::align_tpc_grid_24), so only the aligned mode shows 100,512.
    check(has(kCbGridBase + 513u) == (mode.cb == 1), id + " exact callback grid kept (100,513)");
    check(has(kCbGridBase + 512u) == (mode.cb == 2), id + " aligned callback grid folded to 100,512");
}

void dump_case(const std::string& id, const std::string& bytes) {
    const char* dir = std::getenv("BANZ_LAUNCH_PORT_DUMP");
    if (dir == nullptr || dir[0] == '\0') {
        return;
    }
    std::filesystem::create_directories(dir);
    std::ofstream out(std::filesystem::path(dir) / (id + ".bin"), std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    check(out.good(), "dump " + id);
}

uint64_t fnv1a(const std::string& bytes, uint64_t h = 14695981039346656037ULL) {
    for (const char c : bytes) {
        h = (h ^ static_cast<uint8_t>(c)) * 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------------------------------------------
// Error and abort exits: the failing call ends the step, its error names the op, nothing launches after it.
// ---------------------------------------------------------------------------------------------------------------

struct ExitCase {
    const char* name;
    int         mode;        // index into kModes
    const char* fail_name;   // port call that fails, or "" for the abort case
    const char* error_head;  // the trace error must start with this
};

constexpr ExitCase kExits[] = {
    {"fail_prepare_tpc", 3, "prepare_tpc", "prepare_tpc_launch failed for "},
    {"fail_prepare_mme", 3, "prepare_mme", "prepare_mme_launch failed for "},
    {"fail_launch_prepared", 3, "launch_prepared", "launch_prepared_sync("},
    {"fail_prepare_chain", 0, "prepare_chain", "prepare_chain failed at op "},
    {"fail_launch_chain", 0, "launch_chain", "launch_chain_sync failed at op "},
    {"fail_launch_tpc", 5, "launch_tpc", "launch_tpc_sync failed for "},
    {"fail_launch_mme", 5, "launch_mme", "launch_mme_sync failed for "},
    {"fail_collective", 5, "collective", "collective_cb("},
    {"abort_mid_step", 3, "", "StepExecutor: aborted mid-step before op "}};

// Nothing launches between the failing call and the step's trace.
bool silent_after_exit(const std::vector<std::string>& names, size_t fail_index) {
    if (fail_index >= names.size()) {
        return false;
    }
    const auto   trace = std::find(names.begin() + static_cast<std::ptrdiff_t>(fail_index), names.end(), "trace");
    const size_t to    = static_cast<size_t>(trace - names.begin());
    const size_t from  = fail_index + 1u;
    return count_calls(names, from, to, "prepare_") + count_calls(names, from, to, "launch_") +
               count_calls(names, from, to, "collective") == 0u;
}

void run_exit_case(Fixture& fx, const ExitCase& ec, const std::string& label) {
    const bool abort_case = ec.fail_name[0] == '\0';
    if (!abort_case && std::string(ec.fail_name) == "collective" && fx.tp == 1u) {
        return;  // one card: no collective to fail
    }
    RecordingPort port;
    port.fail_name = ec.fail_name;
    if (abort_case) {
        port.before_call = [&fx](int idx) {
            if (idx == 6) {
                fx.abort.trigger_abort(1u, 1, "test abort");
            }
        };
    }
    const CaseRun     run   = run_case(fx, kRequests[2], kModes[ec.mode], port, 1);
    const std::string id    = label + "_" + ec.name;
    const auto&       tr    = run.steps.front();
    const std::string got   = tr.errors.empty() ? std::string("no error") : tr.errors.back();
    const bool        named = got.rfind(ec.error_head, 0) == 0u;
    check(!tr.ok && named, id + " exits with \"" + ec.error_head + "...\", got \"" + got + "\"");
    check(tr.aborted == abort_case, id + " aborted flag");
    check(abort_case || silent_after_exit(run.names, port.fail_index), id + " nothing launches after the failure");
    dump_case(id, run.bytes);
}

// Launches, copies and collectives the port saw during one step of a run.
size_t launches_in_step(const CaseRun& run, int step) {
    return step_calls(run, step, "prepare_") + step_calls(run, step, "launch_") + step_calls(run, step, "memcpy_h2d") +
           step_calls(run, step, "collective");
}

// A live step binds every TPC launch before its first launch: with no binder, or a binder that refuses one kernel,
// the step ends with the error and nothing launched (Sol recheck g3).
void run_bind_exits(Fixture& fx, const std::string& label) {
    struct BindExit {
        const char* name;
        int         cb;
        int         refuse_at;
        const char* error_head;
    };
    const BindExit exits[] = {
        {"unbound_kernel", 0, -1, "Unbound TPC kernel (set LiveStepBuffers::tpc_params_cb to a kernel binder): "},
        {"bind_refused", 1, 2, "tpc_params_cb failed for "}};
    for (const auto& be : exits) {
        RecordingPort port;
        DispatchMode  mode = kModes[3];  // prepared launches, one per op
        mode.cb            = be.cb;
        const CaseRun     run = run_case(fx, kRequests[2], mode, port, 1, be.refuse_at);
        const std::string id  = label + "_" + be.name;
        const auto&       tr  = run.steps.front();
        const std::string got = tr.errors.empty() ? std::string("no error") : tr.errors.back();
        check(!tr.ok && got.rfind(be.error_head, 0) == 0u,
              id + " exits with \"" + be.error_head + "...\", got \"" + got + "\"");
        check(launches_in_step(run, 0) == 0u, id + " nothing launches before every kernel is bound");
        dump_case(id, run.bytes);
    }
}

// Step 3 (docs/plans/dsv41-step-driver.md): with LiveStepBuffers::mme_addrs_cb set, every MME launch, chained,
// prepared or staged, takes A and C from it (the step's activation plan) and keeps its weight as B; a refusing
// callback ends the step with the op named. These runs are checked, not dumped: the dumps stay those of the default.
void run_mme_addrs(Fixture& fx, const std::string& label) {
    constexpr uint64_t kPlanA = 0x0000006000000000ULL;
    const auto plan = [](banz::LiveStepBuffers& b) {
        b.mme_addrs_cb = [](const banz::OpDispatchRecord& op, uint64_t& a, uint64_t& c, std::string*) {
            a = kPlanA + 0x100000ULL * op.dispatch_idx;
            c = a + 0x80000ULL;
            return true;
        };
    };
    for (const int m : {1, 3, 5}) {
        RecordingPort     port;
        const CaseRun     run = run_case(fx, kRequests[2], kModes[m], port, 1, -1, plan);
        const std::string id  = label + "_mme_addrs_" + kModes[m].name;
        bool              all = !port.mme_abc.empty();
        for (const auto& abc : port.mme_abc) {
            all = all && abc[0] >= kPlanA && abc[0] < kPlanA + 0x100000000ULL && abc[2] == abc[0] + 0x80000ULL &&
                  abc[1] != 0u && abc[1] != abc[0];
        }
        check(run.steps.front().ok && all, id + " every MME launch takes A and C from the callback");
    }
    RecordingPort port;
    const CaseRun run = run_case(fx, kRequests[2], kModes[3], port, 1, -1, [](banz::LiveStepBuffers& b) {
        b.mme_addrs_cb = [](const banz::OpDispatchRecord&, uint64_t&, uint64_t&, std::string* err) {
            *err = "test plan refuses";
            return false;
        };
    });
    const auto&       tr  = run.steps.front();
    const std::string got = tr.errors.empty() ? std::string("no error") : tr.errors.back();
    check(!tr.ok && got.rfind("mme_addrs_cb failed for ", 0) == 0u && got.find("test plan refuses") != std::string::npos,
          label + "_mme_addrs_refused exits with the op named, got \"" + got + "\"");
}

std::string resolve_models(int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        return std::string(argv[1]) + "/models";
    }
    return "models";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string models = resolve_models(argc, argv);
    const SpecCase specs[] = {{"qwen4_35b_a3b.json", "qwen4_tp1", 1u},
                              {"glm53_flash.json", "glm53_tp4", 4u},
                              {"deepseek_v4_1_flash_1214.json", "dsv41_1214_tp4", 4u},
                              {"deepseek_v4_engram.json", "dsv4_engram_tp4", 4u}};
    for (const auto& sc : specs) {
        auto fx = make_fixture(models, sc);
        if (!fx) {
            continue;
        }
        uint64_t digest = 14695981039346656037ULL;
        int      cases  = 0;
        for (const auto& rq : kRequests) {
            for (const auto& mode : kModes) {
                RecordingPort port;
                const CaseRun run = run_case(*fx, rq, mode, port, 3);
                const std::string id = std::string(sc.label) + "_" + rq.name + "_" + mode.name;
                check_paths(run, mode, id);
                check_grids(run, mode, rq, id);
                dump_case(id, run.bytes);
                digest = fnv1a(run.bytes, digest);
                ++cases;
            }
        }
        for (const auto& ec : kExits) {
            run_exit_case(*fx, ec, sc.label);
        }
        run_bind_exits(*fx, sc.label);
        run_mme_addrs(*fx, sc.label);
        std::printf("launch_port %-16s %d cases, %zu exits, log digest %016llx\n", sc.label, cases,
                    sizeof(kExits) / sizeof(kExits[0]) + 2u, static_cast<unsigned long long>(digest));
    }
    std::printf("launch_port: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
    }
    return g_failures == 0 ? 0 : 1;
}
