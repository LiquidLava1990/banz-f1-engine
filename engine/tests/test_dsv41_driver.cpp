// CTest test_dsv41_driver (docs/plans/dsv41-step-driver.md step 3, e2 HANDOFF C1): the DeepSeek V4.1 1214 rank driver
// runs the first card probe (layer 0 from the attention collapse through q_b, the golden streams a step input) through
// the live dispatch on the recording port: every launch bound and issued, every MME tile at its plan's A and C and its
// slot's B. Every TP4 rank plans; misuse is refused; the engram layer's wkv and gate run first (P6). No card.
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/record_passes.hpp"
#include "recording_port.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t             kArenaVa  = 0x0000004000000000ull;
const std::vector<std::string> kProbeOps = {"mhc_pre_attn_collapse", "mla_qkv_a_proj", "mla_q_norm", "mla_kv_norm",
                                            "mla_q_b_proj"};

dw::DriverOptions probe_options(const std::string& repo, uint32_t rank) {
    dw::DriverOptions o;
    o.spec_path   = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.rank        = rank;
    o.window      = banz::passes::keep_layer_ops(0, kProbeOps);
    o.step_inputs = {"step.hc"};
    return o;
}

// Every slot at its own fake address, 256 MiB apart.
dw::WeightAddrs fake_addrs(const ge::LayerGraph& graph) {
    dw::WeightAddrs a;
    uint64_t        va = 0x0000005000000000ull;
    for (const dw::WeightSlot& s : dw::weight_slots(graph)) {
        auto& map = s.use == dw::SlotUse::GemmB ? a.op_weight_vas : (s.use == dw::SlotUse::Param ? a.params : a.sources);
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    return a;
}

// A fake image at its own address for every kernel the trace launches (the readiness check wants them loaded).
bool register_trace_kernels(const banz::StepExecTrace& t, ge::TpcKernelRegistry& reg) {
    uint64_t va = 0x0000001800000000ull;
    for (const auto& op : t.ops) {
        const ge::TpcKernelSlot* slot = reg.find(op.tpc_kernel_name);
        if (op.op_kind != banz::StepOpKind::TPC || (slot != nullptr && slot->loaded)) continue;
        ge::TpcKernelImage img{};
        img.name     = op.tpc_kernel_name;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        if (!reg.register_image(img, va)) return false;
        va += 512ull;
    }
    return true;
}

size_t count_kind(const banz::StepExecTrace& t, banz::StepOpKind kind) {
    size_t n = 0u;
    for (const auto& op : t.ops) n += op.op_kind == kind ? 1u : 0u;
    return n;
}

// The port's MME launches in trace order: A and C at the plan's addresses, B one of the two slot buffers.
size_t wrong_mme(const dw::RankDriver& d, const banz::testing::RecordingPort& port) {
    size_t bad = 0u, i = 0u;
    for (const auto& op : d.trace().ops) {
        if (op.op_kind != banz::StepOpKind::MME) continue;
        act::MmeAddrs m{};
        std::string   why;
        const bool    ok  = act::plan_mme_addrs(d.activation_plan(), kArenaVa, op, m, &why) && i < port.mme_abc.size();
        const auto    abc = ok ? port.mme_abc[i] : std::array<uint64_t, 3>{};
        bad += (ok && abc[0] == m.a && abc[2] == m.c && (abc[1] == d.slots()[0] || abc[1] == d.slots()[1])) ? 0u : 1u;
        ++i;
    }
    return bad + (i == port.mme_abc.size() ? 0u : 1u);
}

void check_probe_run(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     compiled = d.compile(probe_options(repo, 0u), &err);
    check(compiled, "the probe compiles at TP4 rank 0: " + err);
    if (!compiled) return;
    check(d.plan(fake_addrs(d.graph()), {}, &err), "the probe's plan is complete: " + err);
    check(d.trace().ops.size() == 17u, "the probe step is layer 0's 17 records (" + std::to_string(d.trace().ops.size()) + ")");
    const act::PlannedBuffer* hc = d.activation_plan().find("step.hc");
    check(hc != nullptr && hc->kind == act::Role::StepIn, "the golden streams are a step input");
    check(d.cache_mme(&err), "every MME tile has a template: " + err);
    check(register_trace_kernels(d.trace(), d.registry()), "the probe's kernels are registered");
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const banz::LiveStepBuffers bufs = d.buffers(kArenaVa);
    const banz::StepExecTrace   live = d.executor().execute_live_step(d.request(), bufs);
    check(live.ok, "the probe runs through the live dispatch: " + (live.errors.empty() ? std::string() : live.errors[0]));
    const size_t tpc = count_kind(d.trace(), banz::StepOpKind::TPC), mme = count_kind(d.trace(), banz::StepOpKind::MME);
    check(port.tpc_grids.size() == tpc && port.mme_abc.size() == mme && tpc > 0u && mme > 0u,
          "every record launches once (" + std::to_string(port.tpc_grids.size()) + " TPC of " + std::to_string(tpc) +
              ", " + std::to_string(port.mme_abc.size()) + " MME of " + std::to_string(mme) + ")");
    check(wrong_mme(d, port) == 0u, "every MME tile reads its A and slot B and writes its C columns");
    d.executor().set_launch_port(nullptr);
}

void check_every_rank(const std::string& repo) {
    for (uint32_t rank = 1u; rank < 4u; ++rank) {
        dw::RankDriver d;
        std::string    err;
        const bool     ok = d.compile(probe_options(repo, rank), &err) && d.plan(fake_addrs(d.graph()), {}, &err);
        check(ok && d.activation_plan().complete(), "the probe plans at TP4 rank " + std::to_string(rank) + ": " + err);
    }
}

void check_refusals(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    check(!d.plan({}, {}, &err) && !err.empty(), "a plan before compile is refused");
    dw::DriverOptions bad = probe_options(repo, 0u);
    bad.window            = banz::passes::keep_layer_ops(5, kProbeOps);
    check(d.compile(bad, &err), "a window over a layer the step lacks compiles: " + err);
    check(!d.plan({}, {}, &err) && err.find("layer 5") != std::string::npos, "its plan is refused naming it: " + err);
    check(!d.compile(probe_options(repo, 0u), &err), "a second compile of one driver is refused");
}

// The driver over explicit `layers` with the probe's front ops of `window` kept.
bool compile_layers(dw::RankDriver& d, const std::string& repo, std::vector<uint32_t> layers, int32_t window,
                    std::string& err) {
    dw::DriverOptions o = probe_options(repo, 0u);
    o.layers            = std::move(layers);
    o.window            = banz::passes::keep_layer_ops(window, kProbeOps);
    return d.compile(o, &err);
}

std::vector<uint32_t> graph_layers(const ge::LayerGraph& g) {
    std::vector<uint32_t> ids;
    for (const ge::LayerPlan& l : g.layers()) ids.push_back(l.logical_layer_id);
    return ids;
}

bool refused(const std::string& repo, std::vector<uint32_t> layers) {
    dw::RankDriver d;
    std::string    err;
    return !compile_layers(d, repo, std::move(layers), 2, err);
}

// Explicit layers (e2 HANDOFF C3e): the first compressed layer compiles alone and its front plans complete over its
// own slots; beside layer 0 it brings model.py's second rope class (compress_rope_theta 160,000 with YaRN 16, where
// the window layers keep theta 10,000 and no YaRN); no list keeps layers 0 and 1; a bad list is refused.
void check_layer_choice(const std::string& repo) {
    std::string err;
    {
        dw::RankDriver d;
        const bool     ok = compile_layers(d, repo, {2u}, 2, err);
        check(ok && graph_layers(d.graph()) == std::vector<uint32_t>{2u}, "layers {2} compile layer 2 alone: " + err);
        const bool planned = ok && d.plan(fake_addrs(d.graph()), {}, &err);
        check(planned && d.trace().ops.size() == 17u, "layer 2's front plans complete in 17 records: " + err);
    }
    {
        dw::RankDriver d;
        const bool     ok   = compile_layers(d, repo, {0u, 2u}, 0, err);
        const auto     keys = ok ? dw::rope_keys(d.graph()) : std::vector<ge::RopeTableKey>{};
        check(keys.size() == 2u && keys[0].theta == 10000.0 && keys[0].yarn.factor <= 1.0 &&
                  keys[1].theta == 160000.0 && keys[1].yarn.factor == 16.0,
              "layers {0, 2} carry the window and the compressed rope classes (" + std::to_string(keys.size()) + ")");
    }
    {
        dw::RankDriver d;
        const bool     ok = d.compile(probe_options(repo, 0u), &err);
        check(ok && graph_layers(d.graph()) == std::vector<uint32_t>{0u, 1u}, "no list keeps layers 0 and 1: " + err);
    }
    check(refused(repo, {2u, 2u}) && refused(repo, {3u, 2u}) && refused(repo, {40u}),
          "a repeated, falling or out of model layer list is refused");
}

// The engram before the block (P6): layer 1 compiles engram_wkv (tiled and expanded like every FP8 GEMM) then
// engram_gate as its first records, plans them over the step's host gathered rows (L1.eg_rows), the keep flags
// (step.eg_keep) and the input streams in place (step.hc), and runs them through the live dispatch; the layer keeps
// no PDMA prefetch or generic fuse.
// The probe's e1_engram window: layer 1 from its start through the gate, the older engram records dropped.
void check_engram_step(const std::string& repo) {
    namespace bp = banz::passes;
    dw::RankDriver    d;
    std::string       err;
    dw::DriverOptions o = probe_options(repo, 0u);
    o.layers            = {1u};
    o.window = bp::compose({bp::drop_named({"pdma_engram_prefetch", "engram_gate_fuse"}), bp::keep_layer_span(1, "", "engram_gate")});
    const bool ok       = d.compile(o, &err);
    check(ok, "layer 1 compiles with its engram: " + err);
    if (!ok) return;
    check(d.plan(fake_addrs(d.graph()), {}, &err), "the engram plans complete: " + err);
    const auto& ops = d.trace().ops;
    check(ops.size() > 2u && ops.front().op_name.rfind("engram_wkv/", 0) == 0u && ops.back().op_name == "engram_gate" &&
              ops.back().tpc_kernel_name == "banz_dsv4_engram_gate_bf16",
          "wkv's expand and MME tiles, then the gate (" + std::to_string(ops.size()) + " records)");
    const act::PlannedBuffer* rows = d.activation_plan().find("L1.eg_rows");
    const act::PlannedBuffer* keep = d.activation_plan().find("step.eg_keep");
    const act::PlannedBuffer* hc   = d.activation_plan().find("step.hc");
    check(rows != nullptr && rows->kind == act::Role::StepIn && rows->bytes == 6144u * 2u,
          "the rows are a step input of 24 x 256 BF16 a row");
    check(keep != nullptr && keep->kind == act::Role::StepIn && keep->bytes == 4u, "the keep flags are one I32 a row");
    check(hc != nullptr && hc->bytes == 4u * 5120u * 2u, "the gate writes the 4 input streams in place");
    size_t other = 0u;
    for (const act::PlannedBuffer& b : d.activation_plan().buffers) {
        const bool fed = b.name == "step.hc" || b.name == "L1.eg_rows" || b.name == "step.eg_keep";
        other += (b.kind == act::Role::StepIn && !fed) ? 1u : 0u;
    }
    check(other == 0u, "the step inputs are the streams, the rows and the keep flags only (" + std::to_string(other) + " more)");
    check(d.cache_mme(&err), "every wkv tile has an MME template: " + err);
    check(register_trace_kernels(d.trace(), d.registry()), "the engram kernels are registered");
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(live.ok, "the engram runs through the live dispatch: " + (live.errors.empty() ? std::string() : live.errors[0]));
    check(wrong_mme(d, port) == 0u, "every wkv tile reads the rows and its slot B and writes its kv columns");
    d.executor().set_launch_port(nullptr);
}

// The whole layer 1 step: no PDMA engram prefetch, no generic engram fuse, the engram first.
void check_engram_order(const std::string& repo) {
    dw::RankDriver    d;
    std::string       err;
    dw::DriverOptions o = probe_options(repo, 0u);
    o.layers            = {1u};
    o.window            = {};
    const bool ok       = d.compile(o, &err);
    check(ok, "layer 1 compiles whole: " + err);
    if (!ok) return;
    size_t gate = 0u, block = 0u, pdma = 0u, fuse = 0u, at = 0u;
    for (const auto& op : d.executor().compile_step_plan(d.request()).ops) {
        ++at;
        if (op.op_name == "engram_gate" && gate == 0u) gate = at;
        if (op.op_name.rfind("mhc_pre_attn_collapse", 0) == 0u && block == 0u) block = at;
        pdma += op.op_name.find("pdma_engram") != std::string::npos ? 1u : 0u;
        fuse += op.op_name.find("engram_gate_fuse") != std::string::npos ? 1u : 0u;
    }
    check(gate > 0u && block > gate && pdma == 0u && fuse == 0u,
          "layer 1 gates its streams before the block's first collapse, no PDMA or fuse (gate " + std::to_string(gate) +
              ", collapse " + std::to_string(block) + ")");
}

// Under BANZ_DSV41_KV_QUANT=1, backbone plans keep the FP4 sink attention kernel while MtpDraft and MtpCommit
// rebind ge::kAttnDecodeSinkKernel to the preserved BF16 MTP slot (DSpark rings stay BF16 with read_split=false).
void check_fp4_mtp_sink_preservation(const std::string& repo) {
    std::string err;
    dw::RankDriver backbone, backbone_b2, draft, commit;
    dw::DriverOptions ob = probe_options(repo, 0u);
    ob.layers            = {0u};
    ob.window            = {};
    check(backbone.compile(ob, &err), "fp4/mtp test backbone compiles: " + err);
    check(backbone_b2.compile(ob, &err), "fp4/mtp test backbone bucket 2 compiles: " + err);

    dw::DriverOptions od = probe_options(repo, 0u);
    od.graph             = dw::GraphKind::MtpDraft;
    od.rows              = 6u;
    od.layers.clear();
    od.window            = {};
    check(draft.compile(od, &err), "fp4/mtp test MtpDraft compiles: " + err);

    dw::DriverOptions oc = probe_options(repo, 0u);
    oc.graph             = dw::GraphKind::MtpCommit;
    oc.rows              = 4u;
    oc.layers.clear();
    oc.window            = {};
    check(commit.compile(oc, &err), "fp4/mtp test MtpCommit compiles: " + err);

    ge::TpcKernelImage bf16_img{};
    bf16_img.name       = ge::kAttnDecodeSinkBf16MtpKernel;
    bf16_img.text_bytes.assign(256u, 0xAAu);
    bf16_img.raw_size   = 256u;
    const uint64_t bf16_va   = 0x200000ull;
    const uint64_t bf16_hash = ge::TpcKernelRegistry::compute_code_hash(bf16_img);

    ge::TpcKernelImage fp4_img{};
    fp4_img.name       = ge::kAttnDecodeSinkKernel;
    fp4_img.text_bytes.assign(256u, 0x55u);
    fp4_img.raw_size   = 256u;
    const uint64_t fp4_va   = 0x300000ull;
    const uint64_t fp4_hash = ge::TpcKernelRegistry::compute_code_hash(fp4_img);

    check(backbone.registry().register_image(bf16_img, bf16_va, &err, nullptr),
          "register preserved BF16 MTP sink slot: " + err);
    check(backbone.registry().register_image(fp4_img, fp4_va, &err, nullptr),
          "register FP4 backbone sink slot: " + err);

    check(backbone_b2.share_kernels(backbone, &err), "backbone bucket 2 shares kernels: " + err);
    check(draft.share_kernels(backbone, &err), "MtpDraft shares kernels: " + err);
    check(commit.share_kernels(backbone, &err), "MtpCommit shares kernels: " + err);

    const auto* s_bb  = backbone.registry().find(ge::kAttnDecodeSinkKernel);
    const auto* s_bb2 = backbone_b2.registry().find(ge::kAttnDecodeSinkKernel);
    const auto* s_dr  = draft.registry().find(ge::kAttnDecodeSinkKernel);
    const auto* s_cm  = commit.registry().find(ge::kAttnDecodeSinkKernel);
    check(s_bb != nullptr && s_bb->hbm_va == fp4_va && s_bb->code_hash == fp4_hash,
          "backbone retains FP4 sink attention kernel");
    check(s_bb2 != nullptr && s_bb2->hbm_va == fp4_va && s_bb2->code_hash == fp4_hash,
          "backbone bucket 2 retains FP4 sink attention kernel");
    check(s_dr != nullptr && s_dr->hbm_va == bf16_va && s_dr->code_hash == bf16_hash,
          "MtpDraft rebinds kAttnDecodeSinkKernel to preserved BF16 MTP slot");
    check(s_cm != nullptr && s_cm->hbm_va == bf16_va && s_cm->code_hash == bf16_hash,
          "MtpCommit rebinds kAttnDecodeSinkKernel to preserved BF16 MTP slot");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_driver REPO_ROOT\n");
        return 2;
    }
    check_probe_run(argv[1]);
    check_every_rank(argv[1]);
    check_refusals(argv[1]);
    check_layer_choice(argv[1]);
    check_engram_step(argv[1]);
    check_engram_order(argv[1]);
    check_fp4_mtp_sink_preservation(argv[1]);
    std::printf("test_dsv41_driver: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
