// The DeepSeek V4.1 1214 weight slots (docs/plans/dsv41-step-driver.md step 5, owner ruling 12-16 11:3x PM ET): every
// BF16 GEMM B matrix and TPC weight parameter of the 2 layer graph maps to one pack tensor of the right dtype and
// shape, and every FP8 or FP4 GEMM's B matrix is tiled exactly once by stored pieces (weight and E8M0 scale) that P1's
// kernels expand on chip; no BF16 copy is ever named. Binding an uploaded name map covers every weight the 1214
// routes read and every GEMM record of a decode step; refusals; the same at TP8 rank 5 (CPU only); compressed layer
// 2's sink slot keys on its attn_mla_dsa_sparse op (C3e3b); the engram gate's qk_w made at upload (P6) over a fake
// card. With B4's rank 0
// file as a second argument, every slot is checked against the TOC of its rank's file (pieces "@r<k>" in rank k's).
// Use: test_dsv41_weights REPO_ROOT [RANK0_BNZW]
#include "banz/activation_plan.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_upload.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"
#include "banz/weight_upload.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;
using DT      = ge::BnzwDType;
using Use     = dw::SlotUse;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

struct Step {
    ge::LayerGraph      graph;
    banz::StepExecTrace trace;
};

// Layers 0 and 1 of the 1214 (or `layers` alone) at TP `world` and `rank`, one decode step of 8 rows (as
// test_activation_plan).
bool compile_step(const std::string& root, uint32_t world, uint32_t rank, Step& s, std::vector<uint32_t> layers = {}) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) return false;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(world, rank);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.layer_ids          = std::move(layers);
    opts.batch_rows         = 32u;
    opts.context_len        = 4096u;
    ge::CompileVerificationReport rep{};
    if (!ge::LayerGraph::compile(spec, opts, s.graph, &rep) || !rep.ok) return false;
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size = world;
    cfg.rank       = rank;
    banz::StepExecutor planner(s.graph, mme, reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows = 8u;
    s.trace         = planner.compile_step_plan(req);
    return s.trace.ok;
}

const dw::WeightSlot* slot(const std::vector<dw::WeightSlot>& slots, const std::string& key) {
    for (const auto& s : slots) {
        if (s.key == key) return &s;
    }
    return nullptr;
}

bool is(const dw::WeightSlot* s, const std::string& tensor, DT dt, std::vector<int64_t> shape, Use use) {
    return s != nullptr && s->tensor == tensor && s->dtype == dt && s->shape == shape && s->use == use;
}

// A source slot is keyed by its tensor name.
bool src(const std::vector<dw::WeightSlot>& slots, const std::string& tensor, DT dt, std::vector<int64_t> shape) {
    return is(slot(slots, tensor), tensor, dt, std::move(shape), Use::Source);
}

size_t count_use(const std::vector<dw::WeightSlot>& slots, Use use) {
    return static_cast<size_t>(
        std::count_if(slots.begin(), slots.end(), [use](const dw::WeightSlot& s) { return s.use == use; }));
}

void check_stored(const std::vector<dw::WeightSlot>& slots) {
    // Per layer 2 BF16 GEMMs, 13 TPC parameters and 608 sources (qkv_a 2 pieces, q_b 1, wo_b 1, shared up 8 and
    // down 4, the 96 local experts 192 up and 96 down: a weight and a scale each); the embedding, final norm and head.
    check(count_use(slots, Use::GemmB) == 5u && count_use(slots, Use::Param) == 29u &&
              count_use(slots, Use::Source) == 1218u && slots.size() == 1252u,
          "5 BF16 GEMMs, 29 TPC parameters and 1,218 sources for layers 0 and 1 (" + std::to_string(slots.size()) +
              ")");
    check(is(slot(slots, "L0.attn_o_a_proj"), "layers.0.attn.wo_a.weight", DT::BF16, {2048, 4096}, Use::GemmB) &&
              is(slot(slots, "L1.dsv4_moe_gate"), "layers.1.ffn.gate.weight", DT::BF16, {384, 5120}, Use::GemmB) &&
              is(slot(slots, "lm_head_sram_shortlist"), "head.weight", DT::BF16, {32320, 5120}, Use::GemmB),
          "wo_a, the router gate and this rank's head shard read BF16 as stored");
    check(std::none_of(slots.begin(), slots.end(),
                       [](const dw::WeightSlot& s) { return s.tensor.find(".d1.") != std::string::npos; }),
          "no slot names a D1 sidecar tensor");
    check(is(slot(slots, "embedding_lookup|emb_table"), "embed.weight", DT::BF16, {129280, 5120}, Use::Param) &&
              is(slot(slots, "final_norm|weight"), "norm.weight", DT::BF16, {5120}, Use::Param),
          "the embedding reads the full table, the final norm its weight");
}

void check_params(const std::vector<dw::WeightSlot>& slots) {
    check(is(slot(slots, "L0.mhc_pre_attn_collapse|fn"), "layers.0.hc_attn_fn", DT::F32, {24, 20480}, Use::Param) &&
              is(slot(slots, "L0.mhc_pre_attn_collapse|scale"), "layers.0.hc_attn_scale", DT::F32, {3}, Use::Param) &&
              is(slot(slots, "L1.mhc_pre_ffn_collapse|base"), "layers.1.hc_ffn_base", DT::F32, {24}, Use::Param) &&
              is(slot(slots, "L1.mhc_pre_ffn_collapse|weight"), "layers.1.ffn_norm.weight", DT::BF16, {5120},
                 Use::Param),
          "the mHC stages read hc fn, scale and base in FP32 and the block norms in BF16");
    check(is(slot(slots, "L0.mla_q_norm|weight"), "layers.0.attn.q_norm.weight", DT::BF16, {1280}, Use::Param) &&
              is(slot(slots, "L0.mla_kv_norm|weight"), "layers.0.attn.kv_norm.weight", DT::BF16, {512}, Use::Param) &&
              is(slot(slots, "L0.attn_causal_paged|attn_sink"), "layers.0.attn.attn_sink", DT::F32, {16},
                 Use::Param) &&
              is(slot(slots, "L1.moe_route|bias_vl"), "layers.1.ffn.gate.bias_vl", DT::F32, {384}, Use::Param),
          "q and kv norms, the sinks and the router biases read the pack");
    check(is(slot(slots, "L1.engram_gate|qk_w"), "layers.1.engram.qk_w", DT::F32, {4, 5120}, Use::Param) &&
              slot(slots, "L0.engram_gate|qk_w") == nullptr,
          "the engram layer's gate reads qk_w, F32 [4, 5120], made at upload");
}

void check_source_slots(const std::vector<dw::WeightSlot>& slots) {
    check(src(slots, "layers.0.attn.wq_a.weight", DT::F8_E4M3, {1280, 5120}) &&
              src(slots, "layers.0.attn.wq_a.scale", DT::F8_E8M0, {40, 160}) &&
              src(slots, "layers.1.attn.wkv.scale", DT::F8_E8M0, {16, 160}) &&
              src(slots, "layers.1.attn.wq_b.weight", DT::F8_E4M3, {8192, 1280}) &&
              src(slots, "layers.0.attn.wo_b.scale", DT::F8_E8M0, {160, 64}),
          "the dense FP8 attention weights bind as stored with their 32 x 32 scales");
    check(src(slots, "layers.0.ffn.shared_experts.w1.weight@r3", DT::F8_E4M3, {576, 5120}) &&
              src(slots, "layers.1.ffn.shared_experts.w3.scale@r0", DT::F8_E8M0, {18, 160}) &&
              src(slots, "layers.0.ffn.shared_experts.w2.weight@r1", DT::F8_E4M3, {5120, 576}) &&
              src(slots, "layers.0.ffn.shared_experts.w2.scale@r2", DT::F8_E8M0, {160, 18}),
          "every rank's shared expert piece binds by its piece name");
    check(src(slots, "layers.0.ffn.experts.380.w3.weight", DT::I8, {2304, 2560}) &&
              src(slots, "layers.0.ffn.experts.380.w3.scale", DT::F8_E8M0, {2304, 160}) &&
              src(slots, "layers.1.ffn.experts.0.w2.weight", DT::I8, {5120, 1152}) &&
              src(slots, "layers.1.ffn.experts.0.w2.scale", DT::F8_E8M0, {5120, 72}) &&
              slot(slots, "layers.0.ffn.experts.1.w1.weight") == nullptr,
          "rank 0 reads its FP4 experts e = 4 l as stored, and no other rank's");
}

bool overlap(const dw::BPiece& a, const dw::BPiece& b) {
    return a.row < b.row + b.rows && b.row < a.row + a.rows && a.col < b.col + b.cols && b.col < a.col + a.cols;
}

// Each piece inside B, the areas sum to n x k and no two pieces overlap.
bool tiles_exactly(const dw::GemmSource& g) {
    int64_t area = 0;
    for (size_t i = 0; i < g.pieces.size(); ++i) {
        const dw::BPiece& p = g.pieces[i];
        if (p.rows <= 0 || p.cols <= 0 || p.row < 0 || p.col < 0 || p.row + p.rows > g.n || p.col + p.cols > g.k) {
            return false;
        }
        area += p.rows * p.cols;
        for (size_t j = 0; j < i; ++j) {
            if (overlap(p, g.pieces[j])) return false;
        }
    }
    return area == g.n * g.k;
}

bool all_tile(const std::vector<dw::GemmSource>& srcs) {
    return std::all_of(srcs.begin(), srcs.end(), [](const dw::GemmSource& g) { return tiles_exactly(g); });
}

const dw::GemmSource* source(const std::vector<dw::GemmSource>& srcs, const std::string& key) {
    for (const auto& g : srcs) {
        if (g.key == key) return &g;
    }
    return nullptr;
}

// Piece i of the source `key` is `stem` ("<stem>.weight" and "<stem>.scale", then `suffix`) at B rows and columns.
bool piece(const dw::GemmSource* g, size_t i, const std::string& stem, const std::string& suffix, int64_t row,
           int64_t col, int64_t rows, int64_t cols) {
    if (g == nullptr || i >= g->pieces.size()) return false;
    const dw::BPiece& p = g->pieces[i];
    return p.weight == stem + ".weight" + suffix && p.scale == stem + ".scale" + suffix && p.row == row &&
           p.col == col && p.rows == rows && p.cols == cols;
}

bool shape_is(const dw::GemmSource* g, dw::Expand e, int64_t n, int64_t k, size_t pieces) {
    return g != nullptr && g->expand == e && g->n == n && g->k == k && g->pieces.size() == pieces;
}

void check_attn_sources(const std::vector<dw::GemmSource>& srcs) {
    check(srcs.size() == 15u && all_tile(srcs),
          "7 expanded GEMMs a layer plus layer 1's engram wkv, each B tiled exactly once by its pieces");
    const dw::GemmSource* qkv = source(srcs, "L0.mla_qkv_a_proj");
    check(shape_is(qkv, dw::Expand::Fp8Block32, 1792, 5120, 2u) &&
              piece(qkv, 0u, "layers.0.attn.wq_a", "", 0, 0, 1280, 5120) &&
              piece(qkv, 1u, "layers.0.attn.wkv", "", 1280, 0, 512, 5120),
          "qkv_a: wq_a rows then wkv rows, FP8 32 x 32");
    check(shape_is(source(srcs, "L1.mla_q_b_proj"), dw::Expand::Fp8Block32, 8192, 1280, 1u) &&
              shape_is(source(srcs, "L0.attn_o_b_proj"), dw::Expand::Fp8Block32, 5120, 2048, 1u) &&
              piece(source(srcs, "L0.attn_o_b_proj"), 0u, "layers.0.attn.wo_b", "", 0, 0, 5120, 2048),
          "q_b (16 local heads) and wo_b: one stored piece each");
    check(shape_is(source(srcs, "L1.engram_wkv"), dw::Expand::Fp8Block32, 25600, 6144, 1u) &&
              piece(source(srcs, "L1.engram_wkv"), 0u, "layers.1.engram.wkv", "", 0, 0, 25600, 6144) &&
              source(srcs, "L0.engram_wkv") == nullptr,
          "the engram layer's wkv: one replicated stored piece, 4 keys and the value of 5,120 over 24 x 256 rows");
}

void check_ffn_sources(const std::vector<dw::GemmSource>& srcs) {
    const dw::GemmSource* up = source(srcs, "L1.dsv4_shared_up");
    check(shape_is(up, dw::Expand::Fp8Block32, 4608, 5120, 8u) &&
              piece(up, 3u, "layers.1.ffn.shared_experts.w1", "@r3", 1728, 0, 576, 5120) &&
              piece(up, 4u, "layers.1.ffn.shared_experts.w3", "@r0", 2304, 0, 576, 5120),
          "shared up: the 4 w1 pieces then the 4 w3 pieces, rows in rank order");
    const dw::GemmSource* down = source(srcs, "L0.dsv4_shared_down");
    check(shape_is(down, dw::Expand::Fp8Block32, 5120, 2304, 4u) &&
              piece(down, 2u, "layers.0.ffn.shared_experts.w2", "@r2", 0, 1152, 5120, 576),
          "shared down: the 4 w2 pieces by columns in rank order");
    const dw::GemmSource* eu = source(srcs, "L0.dsv4_moe_up");
    check(shape_is(eu, dw::Expand::Fp4K32, 96 * 4608, 5120, 192u) &&
              piece(eu, 0u, "layers.0.ffn.experts.0.w1", "", 0, 0, 2304, 5120) &&
              piece(eu, 191u, "layers.0.ffn.experts.380.w3", "", 95 * 4608 + 2304, 0, 2304, 5120),
          "experts up: per local expert l (e = 4 l) w1 rows then w3 rows, FP4");
    const dw::GemmSource* ed = source(srcs, "L1.dsv4_moe_down");
    check(shape_is(ed, dw::Expand::Fp4K32, 96 * 5120, 2304, 96u) &&
              piece(ed, 1u, "layers.1.ffn.experts.4.w2", "", 5120, 0, 5120, 2304),
          "experts down: w2 per local expert, FP4");
}

int64_t numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

// An uploaded name map holding every slot's tensor at its own address.
ge::BnzwWeightMap uploaded(const std::vector<dw::WeightSlot>& slots) {
    ge::BnzwWeightMap w;
    uint64_t          va = 0x0000006000000000ull;
    for (const auto& s : slots) {
        ge::BnzwTensorView& v = w.by_name[s.tensor];
        v.addr                = (va += 0x10000000ull);
        v.dtype               = s.dtype;
        v.shape               = s.shape;
        v.nbytes              = static_cast<uint64_t>(numel(s.shape)) * ge::bnzw_dtype_bytes(s.dtype);
    }
    return w;
}

// A GEMM record's B: a BF16 matrix as stored, or every piece of its expanded source bound.
bool gemm_bound(const std::string& key, const dw::WeightAddrs& addrs, const std::vector<dw::GemmSource>& srcs) {
    const auto it = addrs.op_weight_vas.find(key);
    if (it != addrs.op_weight_vas.end()) return it->second != 0u;
    const dw::GemmSource* g = source(srcs, key);
    if (g == nullptr || g->pieces.empty()) return false;
    return std::all_of(g->pieces.begin(), g->pieces.end(), [&addrs](const dw::BPiece& p) {
        return addrs.sources.count(p.weight) == 1u && addrs.sources.count(p.scale) == 1u;
    });
}

uint32_t tpc_weights_bound(const banz::OpDispatchRecord& rec, const act::WeightVa& va, std::string& missing) {
    uint32_t covered = 0u;
    for (const auto& route : act::dsv41_routes().ops) {
        if (route.op != rec.op_name || route.kernel != rec.tpc_kernel_name) continue;
        for (const auto& pr : route.params) {
            if (pr.role != act::Role::Weight) continue;
            const bool ok = va(rec, pr.param) != 0u;
            covered += ok ? 1u : 0u;
            if (!ok) missing += " L" + std::to_string(rec.layer_idx) + "." + rec.op_name + "|" + pr.param;
        }
    }
    return covered;
}

// Every GEMM record finds its B matrix and every weight parameter the 1214 routes read finds its address.
void check_coverage(const Step& s, const dw::WeightAddrs& addrs, const std::string& tag) {
    const act::WeightVa                va   = dw::weight_va(addrs);
    const std::vector<dw::GemmSource>  srcs = dw::gemm_sources(s.graph);
    uint32_t                           covered = 0u;
    std::string                        missing;
    for (const auto& rec : s.trace.ops) {
        if (rec.op_kind != banz::StepOpKind::MME) {
            covered += tpc_weights_bound(rec, va, missing);
            continue;
        }
        const std::string key = rec.layer_idx >= 0 ? "L" + std::to_string(rec.layer_idx) + "." + rec.op_name
                                                   : rec.op_name;  // StepExecutor::resolve_weight_va's key
        const bool        ok  = gemm_bound(key, addrs, srcs);
        covered += ok ? 1u : 0u;
        if (!ok) missing += " " + key;
    }
    // 20 GEMMs (layer 1's engram wkv among them); per layer 13 TPC weights, layer 1's engram qk_w; 4 embedding
    // copies and the final norm.
    check(missing.empty() && covered == 52u, tag + " decode 8: 20 GEMMs and 32 TPC weights resolve (" +
                                                 std::to_string(covered) + "; missing" + missing + ")");
}

bool refused_naming(const std::vector<dw::WeightSlot>& slots, const ge::BnzwWeightMap& w, const std::string& name) {
    dw::WeightAddrs addrs;
    std::string     err;
    return !dw::bind_slots(slots, w, addrs, &err) && err.find(name) != std::string::npos;
}

void check_bind(const Step& s, const std::vector<dw::WeightSlot>& slots) {
    dw::WeightAddrs   addrs;
    std::string       err;
    ge::BnzwWeightMap w  = uploaded(slots);
    const bool        ok = dw::bind_slots(slots, w, addrs, &err);
    check(ok && addrs.op_weight_vas.size() == 5u && addrs.params.size() == 29u && addrs.sources.size() == 1218u,
          "every slot binds: 5 BF16 GEMM B matrices, 29 TPC parameters, 1,218 sources: " + err);
    if (ok) check_coverage(s, addrs, "TP4");
    for (const std::string gone : {"layers.1.attn.wq_b.scale", "layers.0.ffn.shared_experts.w2.weight@r3"}) {
        ge::BnzwWeightMap less = w;
        less.by_name.erase(gone);
        check(refused_naming(slots, less, gone), "a missing tensor is refused by name: " + gone);
    }
    ge::BnzwWeightMap odd = w;
    odd.by_name["layers.0.hc_attn_fn"].shape = {20480, 24};
    check(refused_naming(slots, odd, "layers.0.hc_attn_fn"), "a tensor of another shape is refused");
    odd                                              = w;
    odd.by_name["layers.0.ffn.experts.8.w1.scale"].dtype = DT::F8_E4M3;
    check(refused_naming(slots, odd, "layers.0.ffn.experts.8.w1.scale"), "a tensor of another dtype is refused");
}

// e2 HANDOFF C3e4: a kv source layer's compressor reads its wkv (and at a ratio above 1 its wgate) as stored, BF16
// [512, 5120] replicated on every rank, and its norm weight BF16 [512]; every GEMM record of its decode step finds B.
void check_compressor_slots(const Step& s, const std::vector<dw::WeightSlot>& slots, const dw::WeightAddrs& addrs,
                            uint32_t layer) {
    const std::string key = "L" + std::to_string(layer) + ".", pfx = "layers." + std::to_string(layer) + ".";
    const bool        pooled = layer < 20u;  // the 1214's ratio 2 sources; layer 20 is ratio 1
    const std::string wkv    = pooled ? "csa_wkv" : "csa_wkv_r1";
    check(is(slot(slots, key + wkv), pfx + "attn.compressor.wkv.weight", DT::BF16, {512, 5120}, Use::GemmB) &&
              is(slot(slots, key + "csa_norm|weight"), pfx + "attn.compressor.norm.weight", DT::BF16, {512}, Use::Param),
          "layer " + std::to_string(layer) + "'s compressor wkv and norm weight are stored slots");
    const dw::WeightSlot* gate = slot(slots, key + "csa_wgate");
    check(pooled ? is(gate, pfx + "attn.compressor.wgate.weight", DT::BF16, {512, 5120}, Use::GemmB) : gate == nullptr,
          "only a pooling compressor reads its wgate");
    const std::vector<dw::GemmSource> srcs = dw::gemm_sources(s.graph);
    std::string                       unbound;
    for (const auto& rec : s.trace.ops) {
        const std::string k = key + rec.op_name;
        const bool mine = rec.layer_idx == static_cast<int32_t>(layer) && rec.op_kind == banz::StepOpKind::MME;
        if (mine && !gemm_bound(k, addrs, srcs)) unbound += " " + k;
    }
    check(unbound.empty(), "every GEMM of layer " + std::to_string(layer) + " finds its B (unbound" + unbound + ")");
}

// e2 HANDOFF C3e3b: a compressed layer's sink attention op is attn_mla_dsa_sparse, so its sink slot (the card's first
// layer 2 attention refused "attn_sink: no weight VA") keys on that op and every record of its decode step binds.
void check_compressed_sink(const std::string& root) {
    Step s;
    if (!compile_step(root, 4u, 0u, s, {2u})) return check(false, "layer 2 compiles alone at TP4");
    const std::vector<dw::WeightSlot> slots = dw::weight_slots(s.graph);
    check(is(slot(slots, "L2.attn_mla_dsa_sparse|attn_sink"), "layers.2.attn.attn_sink", DT::F32, {16}, Use::Param) &&
              slot(slots, "L2.attn_causal_paged|attn_sink") == nullptr,
          "layer 2's sink slot keys on its attn_mla_dsa_sparse op");
    dw::WeightAddrs   addrs;
    std::string       err;
    ge::BnzwWeightMap w = uploaded(slots);
    check(dw::bind_slots(slots, w, addrs, &err), "layer 2's slots bind: " + err);
    std::string missing;
    for (const auto& rec : s.trace.ops) {
        if (rec.op_kind != banz::StepOpKind::MME) tpc_weights_bound(rec, dw::weight_va(addrs), missing);
    }
    check(missing.empty(), "every TPC weight of layer 2's decode step resolves (missing" + missing + ")");
    check_compressor_slots(s, slots, addrs, 2u);
}

// Layer 20 (ratio 1) alone: its slots bind and its compressor projects without a wgate.
void check_ratio_one_slots(const std::string& root) {
    Step s;
    if (!compile_step(root, 4u, 0u, s, {20u})) return check(false, "layer 20 compiles alone at TP4");
    const std::vector<dw::WeightSlot> slots = dw::weight_slots(s.graph);
    dw::WeightAddrs                   addrs;
    std::string                       err;
    ge::BnzwWeightMap                 w = uploaded(slots);
    check(dw::bind_slots(slots, w, addrs, &err), "layer 20's slots bind: " + err);
    check_compressor_slots(s, slots, addrs, 20u);
}

// TP8 rank 5 (CPU only until the owner frees card 6): 48 local experts e = 8 l + 5, the shared expert from 8 pieces
// of 288 rows, a 16,160 row head shard, every B tiled exactly and every record of a decode step bound.
void check_tp8(const std::string& root) {
    Step       s;
    const bool compiled = compile_step(root, 8u, 5u, s);
    check(compiled, "the 1214 compiles at TP8 rank 5 and plans a decode 8 step");
    if (!compiled) return;
    const std::vector<dw::WeightSlot>  slots = dw::weight_slots(s.graph);
    const std::vector<dw::GemmSource>  srcs  = dw::gemm_sources(s.graph);
    check(srcs.size() == 15u && all_tile(srcs), "TP8: 7 expanded GEMMs a layer and the engram wkv, each tiled once");
    const dw::GemmSource* eu = source(srcs, "L0.dsv4_moe_up");
    check(shape_is(eu, dw::Expand::Fp4K32, 48 * 4608, 5120, 96u) &&
              piece(eu, 2u, "layers.0.ffn.experts.13.w1", "", 4608, 0, 2304, 5120),
          "TP8 rank 5: 48 local experts e = 8 l + 5");
    check(shape_is(source(srcs, "L0.dsv4_shared_up"), dw::Expand::Fp8Block32, 4608, 5120, 16u) &&
              piece(source(srcs, "L0.dsv4_shared_up"), 9u, "layers.0.ffn.shared_experts.w3", "@r1", 2592, 0, 288,
                    5120) &&
              piece(source(srcs, "L1.dsv4_shared_down"), 7u, "layers.1.ffn.shared_experts.w2", "@r7", 0, 2016, 5120,
                    288),
          "TP8: the shared expert gathers 8 pieces of 288 a w");
    check(is(slot(slots, "lm_head_sram_shortlist"), "head.weight", DT::BF16, {16160, 5120}, Use::GemmB),
          "TP8: the head reads a 16,160 row vocab shard");
    dw::WeightAddrs addrs;
    std::string     err;
    const bool      ok = dw::bind_slots(slots, uploaded(slots), addrs, &err);
    check(ok, "TP8: every slot binds: " + err);
    if (ok) check_coverage(s, addrs, "TP8");
}

// "<name>@r<k>" is rank k's "<name>"; any other name is the own (rank 0) file's.
std::pair<std::string, uint32_t> file_name(const std::string& tensor) {
    const size_t at = tensor.rfind("@r");
    if (at == std::string::npos) return {tensor, 0u};
    return {tensor.substr(0, at), static_cast<uint32_t>(std::stoul(tensor.substr(at + 2u)))};
}

// Every slot exists in the TOC of its rank's file (B4's pack, the folder of RANK0_BNZW) with the slot's dtype and
// shape.
void check_pack(const std::vector<dw::WeightSlot>& slots, const std::string& rank0) {
    const std::string                   dir = rank0.substr(0, rank0.rfind('/') + 1u);
    std::map<uint32_t, ge::BnzwWeightMap> files;
    for (uint32_t r = 0u; r < 4u; ++r) {
        ge::BnzwLoader ld;
        std::string    err;
        const bool     opened = ld.open(dir + "rank" + std::to_string(r) + ".bnzw", true, &err);
        check(opened, "open rank " + std::to_string(r) + ": " + err);
        if (!opened) return;
        files[r] = ld.build_weight_views(0x100000000ull);
    }
    uint32_t    found = 0u;
    std::string off;
    for (const auto& s : slots) {
        if (s.tensor.find(".engram.qk_w") != std::string::npos) continue;  // made at upload (derive_engram_qk)
        const auto [name, rank]    = file_name(s.tensor);
        const ge::BnzwTensorView* v = files[rank].find(name);
        const bool                ok = v != nullptr && v->dtype == s.dtype && v->shape == s.shape;
        found += ok ? 1u : 0u;
        if (!ok) off += " " + s.tensor;
    }
    check(off.empty() && found == 1251u, "B4's 4 rank files hold the 1,251 stored slots as typed (" + std::to_string(found) +
                                             "; off:" + off.substr(0, 400) + ")");
}

// A card's memory for derive_engram_qk: buffers by address, one staging buffer, copies that land at once.
struct FakeCard {
    std::map<uint64_t, std::vector<uint8_t>> mem;
    std::vector<uint8_t>                     staging = std::vector<uint8_t>(1u << 20u);
    uint64_t                                 next    = 0x0000007000000000ull;

    banz::weights::DmaOps ops() {
        banz::weights::DmaOps o;
        o.alloc = [this](uint64_t bytes, uint64_t& va, std::string*) {
            va = (next += 0x100000ull);
            mem[va].assign(bytes, 0u);
            return true;
        };
        o.staging    = [this](uint32_t) { return staging.data(); };
        o.submit_h2d = [this](uint32_t, uint64_t dst, uint64_t bytes, uint64_t& ticket, std::string*) {
            ticket = 1u;
            std::memcpy(mem.at(dst).data(), staging.data(), bytes);
            return true;
        };
        o.wait      = [](uint64_t, std::string*) { return true; };
        o.read_back = [this](uint64_t src, uint8_t* dst, uint64_t bytes, std::string* err) {
            const auto it = mem.find(src);
            if (it == mem.end() || it->second.size() < bytes) return (*err = "no fake buffer", false);
            std::memcpy(dst, it->second.data(), bytes);
            return true;
        };
        o.chunk_bytes = staging.size();
        return o;
    }
    // A BF16 [4, 5120] vector of `bits` at a new address, listed in `map` as `name`.
    void put(ge::BnzwWeightMap& map, const std::string& name, uint16_t bits) {
        const std::vector<uint16_t> v(4u * 5120u, bits);
        const uint64_t              va = (next += 0x100000ull);
        mem[va].assign(reinterpret_cast<const uint8_t*>(v.data()),
                       reinterpret_cast<const uint8_t*>(v.data()) + v.size() * 2u);
        map.by_name[name] = ge::BnzwTensorView{va, v.size() * 2u, DT::BF16, {4, 5120}};
    }
};

// The engram gate's qk_w (P6): q_weight * k_weight read back from the card, multiplied in FP32 and uploaded as
// layers.1.engram.qk_w (F32 [4, 5120]) for layer 1 only; a missing k_weight is refused by name.
void check_engram_qk(const Step& s) {
    FakeCard          card;
    ge::BnzwWeightMap map;
    card.put(map, "layers.1.engram.q_weight", 0x3F81u);  // 1.0078125
    card.put(map, "layers.1.engram.k_weight", 0xC000u);  // -2.0
    banz::weights::DmaOps ops = card.ops();
    std::vector<uint64_t> made;
    std::string           err;
    const bool            ok = dw::derive_engram_qk(s.graph, ops, map, made, &err);
    const ge::BnzwTensorView* qk = map.find(dw::engram_qk_name(1u));
    check(ok && made.size() == 1u && qk != nullptr && qk->addr == made[0] && qk->dtype == DT::F32 &&
              qk->shape == std::vector<int64_t>{4, 5120} && map.find(dw::engram_qk_name(0u)) == nullptr,
          "layer 1's qk_w is made once, F32 [4, 5120]: " + err);
    float first = 0.0f, last = 0.0f;
    if (ok && qk != nullptr) {
        std::memcpy(&first, card.mem.at(qk->addr).data(), 4u);
        std::memcpy(&last, card.mem.at(qk->addr).data() + qk->nbytes - 4u, 4u);
    }
    check(first == -2.015625f && last == -2.015625f, "qk_w holds the exact FP32 product q * k");
    ge::BnzwWeightMap less = map;
    less.by_name.erase("layers.1.engram.k_weight");
    made.clear();
    check(!dw::derive_engram_qk(s.graph, ops, less, made, &err) && err.find("layers.1.engram.k_weight") != std::string::npos,
          "a missing k_weight is refused by name: " + err);
    ops.submit_h2d = [](uint32_t, uint64_t, uint64_t, uint64_t&, std::string* e) { return (*e = "h2d down", false); };
    made.clear();
    const bool down = dw::derive_engram_qk(s.graph, ops, map, made, &err);
    check(!down && err == "h2d down" && made.size() == 1u && card.mem.count(made[0]) == 1u,
          "a failed qk_w upload still hands its buffer to the caller: " + err);
}

struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string prev;
    explicit ScopedEnv(const char* key) : name(key) {
        if (const char* v = std::getenv(key)) {
            had  = true;
            prev = v;
        }
    }
    void set(const char* val) const {
        if (val == nullptr) ::unsetenv(name.c_str());
        else ::setenv(name.c_str(), val, 1);
    }
    ~ScopedEnv() {
        if (had) ::setenv(name.c_str(), prev.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

bool matches_any_prefix(const std::string& name, const std::vector<std::string>& prefixes) {
    return std::any_of(prefixes.begin(), prefixes.end(),
                       [&](const std::string& p) { return name.rfind(p, 0u) == 0u; });
}

void check_mtp_upload() {
    using Strings = std::vector<std::string>;
    check(!dw::parse_nextn_enabled(nullptr) && !dw::parse_nextn_enabled("") && !dw::parse_nextn_enabled("   ") &&
              !dw::parse_nextn_enabled("0") && !dw::parse_nextn_enabled("00") && !dw::parse_nextn_enabled("off") &&
              !dw::parse_nextn_enabled("false") && !dw::parse_nextn_enabled("-1") && !dw::parse_nextn_enabled("3x") &&
              !dw::parse_nextn_enabled("99999999999999999999999"),
          "parse_nextn_enabled rejects null, empty, zero, negative, overflow and garbage");
    check(dw::parse_nextn_enabled("1") && dw::parse_nextn_enabled("3") && dw::parse_nextn_enabled("5") &&
              dw::parse_nextn_enabled("auto") && dw::parse_nextn_enabled("AUTO") && dw::parse_nextn_enabled(" Auto ") &&
              dw::parse_nextn_enabled(" 5 "),
          "parse_nextn_enabled accepts positive integers and auto (case-insensitive, trimmed)");
    check(dw::mtp_layer_prefixes(0u).empty() &&
              dw::mtp_layer_prefixes() == Strings{"mtp.0.", "mtp.1.", "mtp.2."},
          "mtp_layer_prefixes returns mtp.0..2 by default and empty for 0");
    check(dw::mtp_shared_prefixes(0u).empty() &&
              dw::mtp_shared_prefixes() ==
                  Strings{"mtp.0.ffn.shared_experts.", "mtp.1.ffn.shared_experts.", "mtp.2.ffn.shared_experts."},
          "mtp_shared_prefixes returns the 3 mtp shared_experts prefixes");
    ge::BnzwWeightMap empty_map;
    check(dw::count_mtp_tensors(empty_map) == 0u, "count_mtp_tensors is 0 on empty map");

    const ScopedEnv guard("BANZ_DSV41_NEXTN");
    const Strings   sample_names = {
        "layers.0.attn.wq_a.weight",        "embed.weight",
        "mtp.0.main_proj.weight",          "mtp.0.main_proj.scale",
        "mtp.0.main_norm.weight",          "mtp.2.norm.weight",
        "mtp.2.confidence_head.proj.weight", "mtp.2.markov_head.embed.weight",
        "mtp.2.markov_head.head.weight",
    };
    const Strings base_own    = {"layers.0.", "layers.1.", "embed.weight", "norm.weight", "head.weight"};
    const Strings base_shared = {"layers.0.ffn.shared_experts.", "layers.1.ffn.shared_experts."};
    for (const char* off_val : {static_cast<const char*>(nullptr), "0"}) {
        guard.set(off_val);
        check(!dw::mtp_upload_enabled() && dw::own_prefixes({0, 1}) == base_own &&
                  dw::shared_prefixes({0, 1}) == base_shared,
              "mtp.* prefixes excluded when BANZ_DSV41_NEXTN is off");
        const Strings own = dw::own_prefixes({0, 1});
        check(!matches_any_prefix("mtp.0.main_proj.weight", own) &&
                  !matches_any_prefix("mtp.2.confidence_head.proj.weight", own) &&
                  !matches_any_prefix("mtp.2.markov_head.embed.weight", own),
              "mtp.0.main_proj, mtp.2.confidence_head and mtp.2.markov_head excluded when off");
    }

    const Strings mtp_own = {"layers.0.", "layers.1.", "embed.weight", "norm.weight", "head.weight",
                             "mtp.0.",    "mtp.1.",    "mtp.2."};
    const Strings mtp_shared = {
        "layers.0.ffn.shared_experts.", "layers.1.ffn.shared_experts.", "mtp.0.ffn.shared_experts.",
        "mtp.1.ffn.shared_experts.",    "mtp.2.ffn.shared_experts.",
    };
    for (const char* on_val : {"3", "5", "auto"}) {
        guard.set(on_val);
        check(dw::mtp_upload_enabled() && dw::own_prefixes({0, 1}) == mtp_own &&
                  dw::shared_prefixes({0, 1}) == mtp_shared,
              std::string("mtp.* prefixes included when BANZ_DSV41_NEXTN=") + on_val);
        const Strings own = dw::own_prefixes({0, 1});
        for (const std::string& n : sample_names) {
            check(matches_any_prefix(n, own), std::string("own_prefixes matches ") + n);
        }
    }

    guard.set("5");
    dw::CardUpload up;
    up.pack   = "/packs/dsv41_tp4";
    up.rank   = 0u;
    up.world  = 4u;
    up.layers = {0, 1};
    const std::vector<banz::weights::PlanRequest> reqs = dw::card_requests(up);
    check(reqs.size() == 4u && reqs[0].only_prefixes == mtp_own && reqs[1].only_prefixes == mtp_shared,
          "card_requests carries mtp.0..2 and mtp shared_experts when BANZ_DSV41_NEXTN=5");

    const char* const kPieces[] = {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"};
    std::vector<banz::weights::UploadReport> reps(4u);
    uint64_t                                 addr = 0x100000u;
    for (size_t r = 0u; r < 4u; ++r) {
        for (const std::string& pfx : mtp_shared) {
            for (const char* t : kPieces) {
                reps[r].weights.by_name[pfx + t] = ge::BnzwTensorView{addr += 0x100u, 64u, DT::U8, {8, 8}};
            }
        }
    }
    for (const std::string& n : sample_names) {
        reps[0].weights.by_name[n] = ge::BnzwTensorView{addr += 0x100u, 64u, DT::BF16, {4, 8}};
    }
    ge::BnzwWeightMap merged;
    std::string       err;
    const bool        ok = dw::merge_card_weights(up, reps, merged, &err);
    check(ok && merged.find("mtp.0.main_proj.weight") != nullptr &&
              merged.find("mtp.2.confidence_head.proj.weight") != nullptr &&
              merged.find("mtp.2.markov_head.embed.weight") != nullptr &&
              merged.find("mtp.2.markov_head.head.weight") != nullptr &&
              merged.find("mtp.1.ffn.shared_experts.w2.weight@r3") != nullptr,
          "merge_card_weights retains mtp own tensors and all-rank mtp shared pieces: " + err);
    // 18 own mtp shared + 7 own mtp non-shared + 18 * 4 "@r<rank>" aliases = 97.
    check(dw::count_mtp_tensors(merged) == 97u, "count_mtp_tensors counts merged mtp entries");

    reps[1].weights.by_name.erase("mtp.2.ffn.shared_experts.w3.scale");
    ge::BnzwWeightMap bad;
    check(!dw::merge_card_weights(up, reps, bad, &err) &&
              err.find("mtp.2.ffn.shared_experts.w3.scale@r1") != std::string::npos,
          "merge_card_weights refuses missing mtp shared expert piece: " + err);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::printf("usage: test_dsv41_weights REPO_ROOT [RANK0_BNZW]\n");
        return 2;
    }
    Step       s;
    const bool compiled = compile_step(argv[1], 4u, 0u, s);
    check(compiled, "the 1214 compiles at TP4 and plans a decode 8 step");
    if (compiled) {
        const std::vector<dw::WeightSlot> slots = dw::weight_slots(s.graph);
        check_stored(slots);
        check_params(slots);
        check_source_slots(slots);
        check_attn_sources(dw::gemm_sources(s.graph));
        check_ffn_sources(dw::gemm_sources(s.graph));
        check_bind(s, slots);
        check_engram_qk(s);
        if (argc == 3) check_pack(slots, argv[2]);
    }
    check_tp8(argv[1]);
    check_compressed_sink(argv[1]);
    check_ratio_one_slots(argv[1]);
    check_mtp_upload();
    std::printf("test_dsv41_weights: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
