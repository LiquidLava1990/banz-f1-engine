// CTest test_dsv41_tile_records (docs/plans/dsv41-step-driver.md step 5d part 2, B1): the DeepSeek V4.1 1214 TP4
// rank 0 two-layer decode step of one row with every expanded GEMM as tile records: the record pass, the tile routes,
// the activation plan over them, the expand launches bound through the binders and the MME tile addresses. No card.
#include "banz/dsv41_tile_records.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/record_passes.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace act = banz::act;
namespace bd  = banz::binders;
namespace dw  = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr uint64_t                kArenaVa  = 0x0000004000000000ull;
constexpr uint64_t                kWeightVa = 0x0000006000000000ull;
constexpr uint64_t                kPieceVa  = 0x0000005000000000ull; // stored pieces, 256 MiB apart
constexpr std::array<uint64_t, 2> kSlots{0x0000007E00000000ull, 0x0000007E00800000ull};
constexpr dw::TileBudget          kBudget{8ull << 20u, 32u};

// The GEMMs the tiles replace: op, A buffer, C buffer, C's row at TP4 (n times the batch) and a layer that has it.
struct GemmIo {
    const char* op;
    const char* a;
    const char* c;
    uint32_t    c_row;
    int32_t     layer = 0;
};
constexpr GemmIo kIo[] = {{"mla_qkv_a_proj", "attn_in_q8", "qkv_a", 1792u},  {"mla_q_b_proj", "q_lat_q8", "q", 8192u},
                          {"attn_o_b_proj", "attn_oa_q8", "attn_out", 5120u}, {"dsv4_shared_up", "ffn_in_q8", "sh_gu", 4608u},
                          {"dsv4_shared_down", "sh_act", "sh_out", 5120u},    {"dsv4_moe_up", "ffn_in_q8", "moe_gu", 442368u},
                          {"dsv4_moe_down", "moe_act", "moe_rout", 491520u},     {"engram_wkv", "eg_rows", "eg_kv", 25600u, 1}};

const GemmIo* io_of(const std::string& op) {
    for (const auto& g : kIo) {
        if (op == g.op) return &g;
    }
    return nullptr;
}

struct Step {
    ge::LayerGraph               graph;
    std::vector<dw::TiledGemm>   gemms;
    dw::TileVas                  vas;
};

bool compile_graph(const std::string& root, Step& s) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) return false;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(4u, 0u);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.batch_rows         = 32u;
    opts.context_len        = 4096u;
    ge::CompileVerificationReport rep{};
    return ge::LayerGraph::compile(spec, opts, s.graph, &rep) && rep.ok;
}

// Every stored piece at its own fake address, the two SRAM buffers at theirs.
void fake_vas(Step& s) {
    uint64_t next = kPieceVa;
    for (const auto& g : s.gemms) {
        for (const auto& p : g.source.pieces) {
            for (const std::string* name : {&p.weight, &p.scale}) {
                if (s.vas.sources.emplace(*name, next).second) next += 0x10000000ull;
            }
        }
    }
    s.vas.slots = kSlots;
}

// The 1214 runs plain GEMMs (model.py numerics); `plain` false keeps the GLM defaults (RMW add, split K). The record
// pass is the tile pass unless one is given.
banz::StepExecTrace compile_trace(const Step& s, uint32_t rows, bool plain, banz::StepExecutor::RecordPass pass = {}) {
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size              = 4u;
    cfg.enable_mme_fp8_out      = false;
    cfg.enable_mme_rmw_residual = !plain;
    cfg.enable_split_k_mme      = !plain;
    banz::StepExecutor planner(s.graph, mme, reg, sram, cfg);
    planner.set_record_pass(pass ? std::move(pass) : dw::tile_pass(s.gemms));
    banz::StepRequest req{};
    req.decode_rows = rows;
    return planner.compile_step_plan(req);
}

// The dense test KV, its block table, the decode metadata and a RoPE table (test_activation_plan.cpp).
bd::TensorProvider kv_external() {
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

bool build_plan(const Step& s, const banz::StepExecTrace& trace, act::RouteTable& routes, act::ActivationPlan& plan,
                std::string& err) {
    if (!dw::tile_routes(act::dsv41_routes(), s.gemms, routes, &err)) return false;
    act::PlanInput in;
    in.graph    = &s.graph;
    in.trace    = &trace;
    in.routes   = &routes;
    in.external = dw::tile_views(s.gemms, s.vas, kv_external());
    in.seqs     = 1u;
    in.hidden   = 5120u;
    return act::build_activation_plan(in, plan, &err);
}

using Positions = std::map<std::pair<int32_t, std::string>, uint32_t>;

Positions positions(const banz::StepExecTrace& t) {
    Positions out;
    for (const auto& r : t.ops) out[{r.layer_idx, r.op_name}] = r.dispatch_idx;
    return out;
}

// 7 expanded GEMMs a layer; layer 0's tile counts at 8 MiB (test_dsv41_tiles.cpp); the batched down GEMM has 96.
void check_gemms(const Step& s) {
    std::map<std::string, size_t> tiles;
    size_t                        batched = 0u;
    for (const auto& g : s.gemms) {
        if (g.layer == 0) tiles[g.op] = g.plan.tiles.size();
        if (g.batch != 1u) batched += (g.batch == 96u && g.op == "dsv4_moe_down") ? 1u : 100u;
    }
    check(s.gemms.size() == 15u, "14 expanded GEMMs over layers 0 and 1 and layer 1's engram wkv, got " +
                                     std::to_string(s.gemms.size()));
    check(batched == 2u, "only dsv4_moe_down is batched, 96 local experts, on both layers");
    check(tiles["mla_qkv_a_proj"] == 3u && tiles["mla_q_b_proj"] == 3u && tiles["attn_o_b_proj"] == 3u &&
              tiles["dsv4_shared_up"] == 8u && tiles["dsv4_shared_down"] == 3u && tiles["dsv4_moe_up"] == 576u &&
              tiles["dsv4_moe_down"] == 288u,
          "layer 0 tile counts 3 3 3 8 3 576 288");
}

// One tile: its loads right before its MME, each on the tile's slot, the MME m 1 over k by the tile's rows.
bool tile_in_order(const banz::StepExecTrace& t, const Positions& pos, const dw::TiledGemm& g, size_t i) {
    const dw::BTile& tile = g.plan.tiles[i];
    const auto       it   = pos.find({g.layer, dw::tile_mme_name(g.op, i)});
    if (it == pos.end() || it->second < tile.loads.size()) return false;
    const banz::OpDispatchRecord& m = t.ops[it->second];
    const bool shape = m.op_kind == banz::StepOpKind::MME && m.mme_shape.m == 1u && m.mme_shape.k == g.plan.k &&
                       m.mme_shape.n == tile.rows && m.mme_shape.batch == 1u && !m.rmw_fused &&
                       m.sram_bank == tile.slot;
    const char* kernel = g.plan.expand == dw::Expand::Fp8Block32 ? dw::kFp8ExpandKernel : dw::kFp4ExpandKernel;
    bool        loads  = true;
    for (size_t j = 0; j < tile.loads.size(); ++j) {
        const banz::OpDispatchRecord& x = t.ops[it->second - tile.loads.size() + j];
        loads = loads && x.op_name == dw::tile_expand_name(g.op, i, j) && x.layer_idx == g.layer &&
                x.tpc_kernel_name == kernel && x.sram_bank == tile.slot;
    }
    return shape && loads;
}

void check_records(const Step& s, const banz::StepExecTrace& t) {
    check(t.ok, "the one row decode step compiles with the tile pass");
    const Positions pos = positions(t);
    size_t          bad = 0u, plain = 0u, mme = 0u;
    for (const auto& g : s.gemms) {
        plain += pos.count({g.layer, g.op});
        for (size_t i = 0; i < g.plan.tiles.size(); ++i) bad += tile_in_order(t, pos, g, i) ? 0u : 1u;
        mme += g.plan.tiles.size();
    }
    size_t seq = 0u;
    for (size_t i = 0; i < t.ops.size(); ++i) seq += t.ops[i].dispatch_idx == i ? 0u : 1u;
    check(plain == 0u, "no expanded GEMM keeps its whole record");
    check(bad == 0u, "every tile: its expand launches then its MME, on its slot (" + std::to_string(bad) + " of " +
                         std::to_string(mme) + " wrong)");
    check(seq == 0u, "dispatch indices follow the records");
}

void check_rmw_refused(const Step& s) {
    const banz::StepExecTrace t   = compile_trace(s, 1u, false);
    bool                      why = false;
    for (const auto& e : t.errors) why = why || e.find("enable_mme_rmw_residual") != std::string::npos;
    check(!t.ok && why, "an RMW fused expanded GEMM is refused, naming the config to turn off");
}

void check_plan_rows(const act::ActivationPlan& p) {
    size_t bad = 0u;
    for (const auto& g : kIo) {
        const act::PlannedBuffer* b = p.find("L" + std::to_string(g.layer) + "." + g.c);
        bad += (b != nullptr && b->row_elems == g.c_row && b->bytes >= uint64_t(g.c_row) * 2u) ? 0u : 1u;
    }
    size_t tile_unrouted = 0u;
    for (const auto& u : p.unrouted) tile_unrouted += (u.find("/t") != std::string::npos || u.find("/x") != std::string::npos);
    check(bad == 0u, "each tiled GEMM's C keeps its whole row (" + std::to_string(bad) + " wrong)");
    check(tile_unrouted == 0u, "every tile record is routed");
}

// A and C of every MME tile: C at its first column, A the GEMM's A (its expert's slice for the batched down GEMM).
size_t wrong_mme_tiles(const Step& s, const banz::StepExecTrace& t, const act::ActivationPlan& p) {
    const Positions pos = positions(t);
    size_t          bad = 0u;
    for (const auto& g : s.gemms) {
        const GemmIo* io = io_of(g.op);
        const std::string L = "L" + std::to_string(g.layer) + ".";
        const act::PlannedBuffer* a = io ? p.find(L + io->a) : nullptr;
        const act::PlannedBuffer* c = io ? p.find(L + io->c) : nullptr;
        for (size_t i = 0; a != nullptr && c != nullptr && i < g.plan.tiles.size(); ++i) {
            const dw::BTile& tile = g.plan.tiles[i];
            const int64_t    nb   = g.plan.n / g.batch;
            act::MmeAddrs    m{};
            std::string      why;
            const bool ok = act::plan_mme_addrs(p, kArenaVa, t.ops[pos.at({g.layer, dw::tile_mme_name(g.op, i)})], m, &why);
            const uint64_t want_a = kArenaVa + a->offset + uint64_t(g.batch > 1u ? tile.row / nb * g.plan.k : 0) * 2u;
            bad += (ok && m.c == kArenaVa + c->offset + uint64_t(tile.row) * 2u && m.a == want_a) ? 0u : 1u;
        }
        bad += (a == nullptr || c == nullptr) ? 1u : 0u;
    }
    return bad;
}

int tensor_slot(const std::string& kernel, const std::string& param) {
    const bd::KernelArgLayout* layout = bd::LayoutRegistry::builtin().find(kernel);
    int                        idx    = 0;
    for (const auto& a : layout ? layout->args : std::vector<bd::KernelArg>{}) {
        if (a.type != bd::ArgType::Tensor) continue;
        if (a.name == param) return idx;
        ++idx;
    }
    return -1;
}

uint64_t base_of(const ge::TpcLaunchParams& p, int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= p.tensors.size()) return 0u;
    const ge::BlockTpcTensor& t = p.tensors[static_cast<size_t>(idx)];
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | t.base_addr_low;
}

// One bound expand launch: the piece's weight at the load's row offset, the slot at the load's K offset, pitch k.
bool expand_bound(const Step& s, const dw::TiledGemm& g, const dw::BTile& tile, const dw::TileLoad& load,
                  const ge::TpcLaunchParams& p) {
    const dw::BPiece& piece = g.source.pieces[load.piece];
    const bool        fp8   = g.plan.expand == dw::Expand::Fp8Block32;
    const char*       k     = fp8 ? dw::kFp8ExpandKernel : dw::kFp4ExpandKernel;
    const int         w     = tensor_slot(k, fp8 ? "w" : "in_packed_w");
    const int         out   = tensor_slot(k, fp8 ? "out" : "out_sram_bf16");
    const uint64_t    row_b = uint64_t(load.cols) / (fp8 ? 1u : 2u);
    const bool        w_ok  = base_of(p, w) == s.vas.sources.at(piece.weight) + uint64_t(load.piece_row) * row_b;
    const bool out_ok = base_of(p, out) == kSlots[tile.slot] + uint64_t(load.col) * 2u && out >= 0 &&
                        p.tensors[static_cast<size_t>(out)].dim_1_stride == uint32_t(g.plan.k);
    return w_ok && out_ok;
}

// Every expand launch of the step bound through the plan's provider with the tile views, as the live step binds it.
struct ExpandBinds {
    const Step&                s;
    const banz::StepExecTrace& t;
    bd::TpcParamsCallback      cb;
    Positions                  pos;
    size_t                     bound = 0u, bad = 0u;

    void tile(const dw::TiledGemm& g, size_t i) {
        for (size_t j = 0; j < g.plan.tiles[i].loads.size(); ++j) {
            ge::TpcLaunchParams params{};
            params.kernel_text_hbm_va = 0x0000008000000000ull; // the executor fills the kernel image first
            std::string why;
            const bool  ok = cb(t.ops[pos.at({g.layer, dw::tile_expand_name(g.op, i, j)})], params, &why);
            if (!ok && bad == 0u) std::printf("first refusal: %s\n", why.c_str());
            bound += ok ? 1u : 0u;
            bad += (ok && expand_bound(s, g, g.plan.tiles[i], g.plan.tiles[i].loads[j], params)) ? 0u : 1u;
        }
    }
};

size_t wrong_expands(const Step& s, const banz::StepExecTrace& t, const act::ActivationPlan& p, size_t& bound) {
    ExpandBinds b{s, t,
                  bd::make_tpc_params_cb(
                      s.graph, act::make_plan_provider(
                                   p, kArenaVa, [](const banz::OpDispatchRecord&, const std::string&) { return kWeightVa; },
                                   dw::tile_views(s.gemms, s.vas, kv_external()))),
                  positions(t)};
    for (const auto& g : s.gemms) {
        for (size_t i = 0; i < g.plan.tiles.size(); ++i) b.tile(g, i);
    }
    bound = b.bound;
    return b.bad;
}

void check_b_vas(const Step& s) {
    std::unordered_map<std::string, uint64_t> vas;
    dw::add_tile_b_vas(s.gemms, kSlots, vas);
    size_t bad = 0u, tiles = 0u;
    for (const auto& g : s.gemms) {
        for (size_t i = 0; i < g.plan.tiles.size(); ++i, ++tiles) {
            const auto it = vas.find("L" + std::to_string(g.layer) + "." + dw::tile_mme_name(g.op, i));
            bad += (it != vas.end() && it->second == kSlots[g.plan.tiles[i].slot]) ? 0u : 1u;
        }
    }
    check(bad == 0u && vas.size() == tiles, "every MME tile's B is its slot buffer");
}

struct EnvGuard {
    const char* name;
    bool        had = false;
    std::string prev;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had  = true;
            prev = v;
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void check_multi_row_strided_and_split(const Step& s) {
    EnvGuard guard("BANZ_DSV41_SPLIT_MOE_ROWS");

    // 1. Default (BANZ_DSV41_SPLIT_MOE_ROWS unset / 0): single strided m=rows MME per tile, no .r* records.
    unsetenv("BANZ_DSV41_SPLIT_MOE_ROWS");
    {
        Step sm = s;
        for (auto& g : sm.gemms) g.rows = 16u;
        for (const auto& g : sm.gemms) {
            check(!dw::splits_rows(g), "default splits_rows is false for " + g.op);
        }
        const banz::StepExecTrace t = compile_trace(sm, 16u, true);
        check(t.ok, "2-layer 16-row step compiles with strided A/C");
        size_t row_split_recs = 0u, down_mme_recs = 0u, down_bad_stride = 0u;
        for (const auto& op : t.ops) {
            if (op.op_name.find(".r") != std::string::npos) ++row_split_recs;
            if (op.op_kind == banz::StepOpKind::MME && op.op_name.rfind("dsv4_moe_down/t", 0u) == 0u) {
                ++down_mme_recs;
                if (op.mme_shape.m != 16u || op.mme_shape.batch != 1u || op.mme_shape.a_row_stride != 221184u ||
                    op.mme_shape.c_row_stride != 491520u || op.mme_shape_name.find("_ap221184") == std::string::npos ||
                    op.mme_shape_name.find("_cp491520") == std::string::npos) {
                    ++down_bad_stride;
                }
            }
        }
        size_t expected_down_tiles = 0u;
        for (const auto& g : sm.gemms) {
            if (g.op == dw::kMoeDownOp) expected_down_tiles += g.plan.tiles.size();
        }
        check(row_split_recs == 0u && down_mme_recs == expected_down_tiles && down_bad_stride == 0u,
              "default m=16 emits one strided MME per down tile (" + std::to_string(down_mme_recs) + " of " +
                  std::to_string(expected_down_tiles) + ", split=" + std::to_string(row_split_recs) +
                  ", bad=" + std::to_string(down_bad_stride) + ")");

        act::RouteTable     routes;
        act::ActivationPlan plan;
        std::string         err;
        const bool          built = build_plan(sm, t, routes, plan, err);
        check(built, "activation plan builds for m=16 strided A/C: " + err);
        if (built) {
            check(wrong_mme_tiles(sm, t, plan) == 0u, "every m=16 MME tile binds exact A/C column base addresses");
        }

        // Verify native MME descriptor synthesis succeeds for a strided dsv4_moe_down tile key.
        ge::MmeShapeKey dk{16u, 2304u, 1792u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        dk.a_row_stride = 221184u;
        dk.c_row_stride = 491520u;
        const auto compiled = ge::compile_gaudi2_mme_descriptor(dk, ge::NativeMmeOptions{});
        check(compiled.ok, "strided dsv4_moe_down descriptor compiles: " + compiled.error);

        // Verify moe_tile_index has tile entries and no .r* entries when unsplit.
        dw::MoeTileIndex idx;
        check(dw::moe_tile_index(sm.gemms, 96u, idx, &err), "moe_tile_index builds unsplit: " + err);
        size_t idx_row_entries = 0u;
        for (const auto& kv : idx) {
            if (kv.first.find(".r") != std::string::npos) ++idx_row_entries;
        }
        check(idx_row_entries == 0u && !idx.empty(), "moe_tile_index omits .r* entries when unsplit");

        // Verify mismatched a_row_stride (0 on multi-row sliced A) is still refused.
        banz::StepExecTrace bad_t = t;
        for (auto& op : bad_t.ops) {
            if (op.op_kind == banz::StepOpKind::MME && op.op_name.rfind("dsv4_moe_down/t", 0u) == 0u) {
                op.mme_shape.a_row_stride = 0u;
                break;
            }
        }
        act::RouteTable     bad_routes;
        act::ActivationPlan bad_plan;
        std::string         bad_err;
        check(!build_plan(sm, bad_t, bad_routes, bad_plan, bad_err) && bad_err.find("one row") != std::string::npos,
              "sliced A with mismatched a_row_stride=0 at m=16 is still refused: " + bad_err);
    }

    // 2. Legacy override (BANZ_DSV41_SPLIT_MOE_ROWS=1): restores m=1 per-row split records.
    setenv("BANZ_DSV41_SPLIT_MOE_ROWS", "1", 1);
    {
        Step sm = s;
        for (auto& g : sm.gemms) g.rows = 4u;
        size_t split_gemms = 0u;
        for (const auto& g : sm.gemms) {
            if (dw::splits_rows(g)) ++split_gemms;
        }
        check(split_gemms == 2u, "BANZ_DSV41_SPLIT_MOE_ROWS=1 enables splitting on both dsv4_moe_down layers");
        const banz::StepExecTrace t = compile_trace(sm, 4u, true);
        check(t.ok, "2-layer 4-row step compiles with SPLIT_MOE_ROWS=1");
        size_t row_recs = 0u, bad_row = 0u;
        for (const auto& op : t.ops) {
            if (op.op_kind == banz::StepOpKind::MME && op.op_name.find(".r") != std::string::npos) {
                ++row_recs;
                if (op.mme_shape.m != 1u || op.mme_shape.a_row_stride != 0u || op.mme_shape.c_row_stride != 0u) {
                    ++bad_row;
                }
            }
        }
        size_t expected_down_tiles = 0u;
        for (const auto& g : sm.gemms) {
            if (g.op == dw::kMoeDownOp) expected_down_tiles += g.plan.tiles.size();
        }
        check(row_recs == expected_down_tiles * 4u && bad_row == 0u,
              "SPLIT_MOE_ROWS=1 emits rows m=1 records per down tile (" + std::to_string(row_recs) + ")");
        act::RouteTable     routes;
        act::ActivationPlan plan;
        std::string         err;
        check(build_plan(sm, t, routes, plan, err), "activation plan builds with SPLIT_MOE_ROWS=1: " + err);
    }

    // 3. Report exact 2-layer record counts for SPLIT=0 vs SPLIT=1 across m = 1, 4, 8, 16, 32, 64, 128.
    for (const uint32_t rows : {1u, 4u, 8u, 16u, 32u, 64u, 128u}) {
        Step sm = s;
        for (auto& g : sm.gemms) g.rows = rows;
        unsetenv("BANZ_DSV41_SPLIT_MOE_ROWS");
        const size_t n0 = compile_trace(sm, rows, true).ops.size();
        setenv("BANZ_DSV41_SPLIT_MOE_ROWS", "1", 1);
        const size_t n1 = compile_trace(sm, rows, true).ops.size();
        std::printf("2-layer records m=%u: split=1 -> %zu, split=0 -> %zu (delta %+zd)\n",
                    rows, n1, n0, static_cast<ssize_t>(n0) - static_cast<ssize_t>(n1));
    }
}

const std::vector<std::string> kProbeOps = {"mhc_pre_attn_collapse", "mla_qkv_a_proj", "mla_q_norm", "mla_kv_norm",
                                            "mla_q_b_proj"};
constexpr const char*          kInt4Kv   = "attn_causal_paged/banz_int4_kv_";

banz::StepExecutor::RecordPass probe_pass(const Step& s, int32_t layer) {
    namespace bp = banz::passes;
    return bp::compose({dw::tile_pass(s.gemms), bp::drop_named({kInt4Kv}), bp::keep_layer_ops(layer, kProbeOps)});
}

bool probe_plan(const Step& s, const banz::StepExecTrace& t, act::ActivationPlan& plan, std::string& err) {
    act::RouteTable routes;
    if (!dw::tile_routes(act::dsv41_routes(), s.gemms, routes, &err)) return false;
    routes.step_inputs.push_back(act::ParamRoute{"x", "step.hc", act::Role::StepIn});
    act::PlanInput in;
    in.graph            = &s.graph;
    in.trace            = &t;
    in.routes           = &routes;
    in.external         = dw::tile_views(s.gemms, s.vas, kv_external());
    in.hidden           = 5120u;
    in.require_complete = true;
    return act::build_activation_plan(in, plan, &err);
}

// The first card probe (HANDOFF C2): layer 0 from the attention collapse through q_b, its streams a step input; the
// plan is complete, as a live step needs. A layer the step does not record is refused.
void check_probe(const Step& s) {
    const banz::StepExecTrace t       = compile_trace(s, 1u, true, probe_pass(s, 0));
    size_t                    outside = 0u;
    for (const auto& r : t.ops) {
        const std::string base = r.op_name.substr(0, r.op_name.find('/'));
        outside += (r.layer_idx == 0 && std::find(kProbeOps.begin(), kProbeOps.end(), base) != kProbeOps.end()) ? 0u : 1u;
    }
    check(t.ok && t.ops.size() == 17u && outside == 0u && t.executed_layer_ids == std::vector<uint32_t>{0u},
          "the probe keeps layer 0's 17 records from the collapse through q_b (" + std::to_string(t.ops.size()) + ")");
    act::ActivationPlan       plan;
    std::string               err;
    const bool                built = probe_plan(s, t, plan, err);
    const act::PlannedBuffer* hc    = plan.find("step.hc");
    check(built && hc != nullptr && hc->kind == act::Role::StepIn && hc->bytes == 20480u * 2u,
          "the probe's plan is complete, the golden streams a step input: " + err);
    check(!compile_trace(s, 1u, true, probe_pass(s, 5)).ok, "a probe of a layer the step does not record is refused");
}

// With the INT4 KV round trip dropped (the dense test KV stands in), every record is routed, the engram's too.
void check_dense_kv(const Step& s) {
    namespace bp = banz::passes;
    const banz::StepExecTrace t = compile_trace(s, 1u, true, bp::compose({dw::tile_pass(s.gemms), bp::drop_named({kInt4Kv})}));
    act::RouteTable     routes;
    act::ActivationPlan plan;
    std::string         err;
    const bool          built  = build_plan(s, t, routes, plan, err);
    check(built && plan.unrouted.empty() && plan.complete(),
          "without the INT4 KV round trip every record is routed (" + std::to_string(plan.unrouted.size()) + ", " +
              err + ")");
}

void check_step(Step& s) {
    std::string err;
    check(dw::tile_gemms(s.graph, kBudget, s.gemms, &err), "the 1214 GEMMs tile: " + err);
    fake_vas(s);
    check_gemms(s);
    const banz::StepExecTrace t = compile_trace(s, 1u, true);
    check_records(s, t);
    act::RouteTable     routes;
    act::ActivationPlan plan;
    const bool          built = build_plan(s, t, routes, plan, err);
    check(built, "the activation plan builds over the tile records: " + err);
    if (!built) return;
    check_plan_rows(plan);
    check(wrong_mme_tiles(s, t, plan) == 0u, "every MME tile reads its A and writes its C columns");
    size_t       bound = 0u;
    const size_t bad   = wrong_expands(s, t, plan, bound);
    check(bad == 0u, "every expand launch binds its piece row and slot column (" + std::to_string(bad) + " wrong, " +
                         std::to_string(bound) + " bound)");
    check_b_vas(s);
    std::printf("decode 1 at TP4 rank 0: %zu records, %zu expand launches bound, arena %llu bytes\n", t.ops.size(),
                bound, static_cast<unsigned long long>(plan.arena_bytes));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_tile_records REPO_ROOT\n");
        return 2;
    }
    Step s;
    const bool compiled = compile_graph(argv[1], s);
    check(compiled, "the 1214 compiles at TP4 rank 0");
    if (compiled) {
        check_step(s);
        check_rmw_refused(s);
        check_multi_row_strided_and_split(s);
        check_probe(s);
        check_dense_kv(s);
    }
    std::printf("test_dsv41_tile_records: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
