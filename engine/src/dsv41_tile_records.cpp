// Banz F1 Engine: the tile records of a DeepSeek V4.1 1214 step (dsv41_tile_records.hpp).
#include "banz/dsv41_tile_records.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <variant>

namespace banz::dsv41 {
namespace {

constexpr const char* kFp8Params[] = {"w", "scale", "out"};
constexpr const char* kFp4Params[] = {"in_packed_w", "in_scales", "out_sram_bf16"};

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

std::string record_key(int32_t layer, const std::string& op) {
    return "L" + std::to_string(layer) + "." + op;
}

const char* expand_kernel(Expand e) noexcept {
    return e == Expand::Fp8Block32 ? kFp8ExpandKernel : kFp4ExpandKernel;
}

// The layer and op of a GEMM key "L<n>.<op>".
bool split_key(const std::string& key, int32_t& layer, std::string& op) {
    const size_t dot = key.find('.');
    if (key.size() < 4u || key[0] != 'L' || dot == std::string::npos || dot < 2u) return false;
    const std::string digits = key.substr(1u, dot - 1u);
    if (!std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return false;
    layer = std::stoi(digits);
    op    = key.substr(dot + 1u);
    return true;
}

// The batch of layer `layer`'s GEMM `op`; 0 when the layer has no such GEMM.
uint32_t gemm_batch(const ge::LayerGraph& graph, int32_t layer, const std::string& op) {
    for (const ge::LayerPlan& lp : graph.layers()) {
        if (static_cast<int32_t>(lp.logical_layer_id) != layer) continue;
        for (const auto& node : lp.ops) {
            const auto* p = node.name == op ? std::get_if<ge::OpMmeGemmPayload>(&node.payload) : nullptr;
            if (p != nullptr) return std::max(1u, p->shape.batch);
        }
    }
    return 0u;
}

// Every tile lies inside one batch of B rows, so its MME reads one batch's A columns.
bool tiles_in_batches(const TiledGemm& g) {
    const int64_t nb = g.plan.n / g.batch;
    return std::all_of(g.plan.tiles.begin(), g.plan.tiles.end(),
                       [nb](const BTile& t) { return t.row / nb == (t.row + t.rows - 1) / nb; });
}

bool make_gemm(GemmSource src, TilePlan plan, const ge::LayerGraph& graph, TiledGemm& g, std::string* err) {
    if (!split_key(src.key, g.layer, g.op)) return fail(err, "tile_gemms: GEMM key " + src.key + " is not L<n>.<op>");
    g.batch = gemm_batch(graph, g.layer, g.op);
    if (g.batch == 0u || plan.n % g.batch != 0) {
        return fail(err, "tile_gemms: " + src.key + " has no GEMM node, or its B rows do not split into its batches");
    }
    g.source = std::move(src);
    g.plan   = std::move(plan);
    if (!tiles_in_batches(g)) return fail(err, "tile_gemms: a tile of " + g.source.key + " straddles two batches");
    return true;
}

// The expand launch of load j of tile i: a TPC record on the GEMM record's layer, lane and rows.
OpDispatchRecord expand_record(const OpDispatchRecord& gemm, const TiledGemm& g, size_t i, size_t j) {
    OpDispatchRecord r{};
    r.layer_idx       = gemm.layer_idx;
    r.op_kind         = StepOpKind::TPC;
    r.microbatch_lane = gemm.microbatch_lane;
    r.arc_sync_tag    = gemm.arc_sync_tag;
    r.op_name         = tile_expand_name(g.op, i, j);
    r.tpc_kernel_name = expand_kernel(g.plan.expand);
    r.rows            = gemm.rows;
    r.sram_bank       = static_cast<uint8_t>(g.plan.tiles[i].slot);
    return r;
}

// Tile i's MME: the GEMM record over the tile's rows of B (one batch), its estimates scaled to its share of B.
OpDispatchRecord tile_mme_record(const OpDispatchRecord& gemm, const TiledGemm& g, size_t i) {
    const BTile&     t     = g.plan.tiles[i];
    const double     share = static_cast<double>(t.rows) / static_cast<double>(g.plan.n);
    OpDispatchRecord r     = gemm;
    r.op_name              = tile_mme_name(g.op, i);
    r.mme_shape.n          = static_cast<uint32_t>(t.rows);
    r.mme_shape.batch      = 1u;
    // More rows than one of a batched GEMM read one batch's k columns of each A row of k * batch.
    r.mme_shape.a_row_stride = gemm.mme_shape.m > 1u && g.batch > 1u
                                   ? static_cast<uint32_t>(static_cast<uint64_t>(g.plan.k) * g.batch)
                                   : 0u;
    // More rows than one write C columns [row, row + rows) of each of the GEMM's C rows of n: n is the C row pitch.
    r.mme_shape.c_row_stride = gemm.mme_shape.m > 1u && t.rows != g.plan.n ? static_cast<uint32_t>(g.plan.n) : 0u;
    r.mme_shape_name       = StepExecutor::format_mme_shape_name(r.mme_shape);
    r.split_k              = 1u;
    r.sram_bank            = static_cast<uint8_t>(t.slot);
    r.est_flops            = gemm.est_flops * share;
    r.est_us               = gemm.est_us * share;
    r.est_hbm_bytes        = static_cast<uint64_t>(static_cast<double>(gemm.est_hbm_bytes) * share);
    return r;
}

// Row r of tile i's MME when the tile runs one MME a row: one row of A and C, its estimates a row's share.
OpDispatchRecord tile_row_record(const OpDispatchRecord& tile, const TiledGemm& g, size_t i, uint32_t r) {
    const double     share = 1.0 / static_cast<double>(g.rows);
    OpDispatchRecord x     = tile;
    x.op_name              = tile_row_name(g.op, i, r);
    x.mme_shape.m            = 1u;
    x.mme_shape.a_row_stride = 0u;
    x.mme_shape.c_row_stride = 0u;
    x.mme_shape_name       = StepExecutor::format_mme_shape_name(x.mme_shape);
    x.rows                 = 1u;
    x.est_flops            = tile.est_flops * share;
    x.est_us               = tile.est_us * share;
    x.est_hbm_bytes        = static_cast<uint64_t>(static_cast<double>(tile.est_hbm_bytes) * share);
    return x;
}

// Tile i's MME records: the tile's one MME, or one a row when the GEMM splits rows at the record's own rows.
void append_tile_mmes(const OpDispatchRecord& rec, const TiledGemm& g, size_t i, std::vector<OpDispatchRecord>& out) {
    const OpDispatchRecord tile = tile_mme_record(rec, g, i);
    if (!splits_rows(g) || rec.mme_shape.m != g.rows) {
        out.push_back(tile);
        return;
    }
    for (uint32_t r = 0; r < g.rows; ++r) out.push_back(tile_row_record(tile, g, i, r));
}

// A GEMM record the tiles can replace: plain (no RMW add) and of its tile plan's B.
bool tileable(const OpDispatchRecord& rec, const TiledGemm& g, std::string* err) {
    const std::string key = record_key(rec.layer_idx, rec.op_name);
    if (rec.rmw_fused) {
        return fail(err, "tile_records: " + key + " is RMW fused; the 1214 runs plain GEMMs (turn StepExecConfig::" +
                             "enable_mme_rmw_residual and enable_split_k_mme off)");
    }
    const int64_t n = static_cast<int64_t>(rec.mme_shape.n) * std::max(1u, rec.mme_shape.batch);
    if (rec.mme_shape.k != g.plan.k || n != g.plan.n || std::max(1u, rec.mme_shape.batch) != g.batch) {
        return fail(err, "tile_records: " + key + " records " + rec.mme_shape_name + ", not its tile plan's B");
    }
    return true;
}

bool append_tiles(const OpDispatchRecord& rec, const TiledGemm& g, std::vector<OpDispatchRecord>& out,
                  std::string* err) {
    if (!tileable(rec, g, err)) return false;
    for (size_t i = 0; i < g.plan.tiles.size(); ++i) {
        for (size_t j = 0; j < g.plan.tiles[i].loads.size(); ++j) out.push_back(expand_record(rec, g, i, j));
        append_tile_mmes(rec, g, i, out);
    }
    return true;
}

// ---- Ping-pong pipelining (TilePipeOptions) ----

// One tile's records: its expands, then its MME records; its SRAM slot and run key.
struct TileRecs {
    std::vector<OpDispatchRecord> x, t;
    uint32_t                      slot = 0u;
    uint64_t                      run  = 0u;
};

// Tiles with one key form a run: a routed expert GEMM's tile keys by its expert span (a skip block), so with no usable
// n_local each tile keys alone; every other GEMM's tiles share one key.
uint64_t run_key(const TiledGemm& g, size_t i, uint32_t n_local, bool merge_routed) {
    if (!is_routed_expert_gemm(g.op) || merge_routed) return 0u;
    if (n_local == 0u || g.plan.n % n_local != 0) return i;
    const int64_t per = g.plan.n / n_local;
    const BTile&  t   = g.plan.tiles[i];
    return (static_cast<uint64_t>(t.row / per) << 32u) | static_cast<uint64_t>((t.row + t.rows - 1) / per);
}

std::vector<TileRecs> tile_recs(const OpDispatchRecord& rec, const TiledGemm& g, uint32_t n_local, bool merge_routed) {
    std::vector<TileRecs> out(g.plan.tiles.size());
    for (size_t i = 0; i < out.size(); ++i) {
        for (size_t j = 0; j < g.plan.tiles[i].loads.size(); ++j) out[i].x.push_back(expand_record(rec, g, i, j));
        append_tile_mmes(rec, g, i, out[i].t);
        out[i].slot = g.plan.tiles[i].slot & 1u;
        out[i].run  = run_key(g, i, n_local, merge_routed);
    }
    return out;
}

// Tiles [s, e) can pipeline: two or more, each with expands and an MME, banks alternating.
bool pipelines(const std::vector<TileRecs>& tiles, size_t s, size_t e) {
    if (e < s + 2u) return false;
    for (size_t i = s; i < e; ++i) {
        if (tiles[i].x.empty() || tiles[i].t.empty() || (i > s && tiles[i].slot == tiles[i - 1u].slot)) return false;
    }
    return true;
}

// The bank and barrier tags of one tile of a pipelined run: its leads as given, the rest siblings of their lead.
void tag_tile(TileRecs& r, TilePipe x_lead, TilePipe t_lead) {
    const auto bank = static_cast<uint8_t>(r.slot + 1u);
    for (size_t j = 0; j < r.x.size(); ++j) {
        r.x[j].tile_bank = bank;
        r.x[j].tile_pipe = j == 0u ? x_lead : TilePipe::kExpandSibling;
    }
    for (size_t j = 0; j < r.t.size(); ++j) {
        r.t[j].tile_bank = bank;
        r.t[j].tile_pipe = j == 0u ? t_lead : TilePipe::kMmeSibling;
    }
}

void move_into(std::vector<OpDispatchRecord>& out, std::vector<OpDispatchRecord>& recs) {
    for (OpDispatchRecord& r : recs) out.push_back(std::move(r));
    recs.clear();
}

// Tiles [s, e) of one run: X0, X1, T0, X2, T1, ..., T(n-1) when they pipeline, else each tile's X then T.
void emit_run(std::vector<TileRecs>& tiles, size_t s, size_t e, std::vector<OpDispatchRecord>& out) {
    if (!pipelines(tiles, s, e)) {
        for (size_t i = s; i < e; ++i) {
            move_into(out, tiles[i].x);
            move_into(out, tiles[i].t);
        }
        return;
    }
    const size_t n = e - s;
    for (size_t i = 0; i < n; ++i) {
        tag_tile(tiles[s + i], i == 0u ? TilePipe::kOff : TilePipe::kExpandLead,
                 i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling);
    }
    move_into(out, tiles[s].x);
    move_into(out, tiles[s + 1u].x);
    for (size_t i = 0; i < n; ++i) {
        move_into(out, tiles[s + i].t);
        if (i + 2u < n) move_into(out, tiles[s + i + 2u].x);
    }
}

bool append_piped(const OpDispatchRecord& rec, const TiledGemm& g, uint32_t n_local, bool merge_routed,
                  std::vector<OpDispatchRecord>& out, std::string* err) {
    if (!tileable(rec, g, err)) return false;
    std::vector<TileRecs> tiles = tile_recs(rec, g, n_local, merge_routed);
    for (size_t s = 0; s < tiles.size();) {
        size_t e = s + 1u;
        while (e < tiles.size() && tiles[e].run == tiles[s].run) ++e;
        emit_run(tiles, s, e, out);
        s = e;
    }
    return true;
}

// The route of `op`'s MME record in `base` and its A and C params.
bool gemm_io(const act::RouteTable& base, const std::string& op, act::ParamRoute& a, act::ParamRoute& c) {
    const auto r = std::find_if(base.ops.begin(), base.ops.end(),
                                [&op](const act::OpRoute& x) { return x.op == op && x.kernel.empty(); });
    if (r == base.ops.end()) return false;
    const auto pa = std::find_if(r->params.begin(), r->params.end(), [](const auto& p) { return p.param == "A"; });
    const auto pc = std::find_if(r->params.begin(), r->params.end(), [](const auto& p) { return p.param == "C"; });
    if (pa == r->params.end() || pc == r->params.end()) return false;
    a = *pa;
    c = *pc;
    return true;
}

// Tile i's MME route: A whole (its batch's columns for a batched GEMM), C columns [row, row + rows) of rows of n.
act::OpRoute tile_mme_route(const TiledGemm& g, size_t i, act::ParamRoute a, act::ParamRoute c) {
    const BTile&   t  = g.plan.tiles[i];
    const auto     k  = static_cast<uint32_t>(g.plan.k);
    const auto     nb = static_cast<uint32_t>(g.plan.n / g.batch);
    if (g.batch > 1u) {
        a.col   = static_cast<uint32_t>(t.row) / nb * k;
        a.width = k;
        a.row   = k * g.batch;
    }
    c.col   = static_cast<uint32_t>(t.row);
    c.width = static_cast<uint32_t>(t.rows);
    c.row   = static_cast<uint32_t>(g.plan.n);
    return act::OpRoute{tile_mme_name(g.op, i), "", {a, c}, {}};
}

// Row r of a tile that runs one MME a row: the tile route's A and C slices moved r rows on. The step's rows of A and C
// are one long row to the slice (its row is the whole buffer), so each one row MME takes a contiguous slice.
act::OpRoute tile_row_route(const act::OpRoute& tile, const TiledGemm& g, size_t i, uint32_t r) {
    act::OpRoute out = tile;
    out.op           = tile_row_name(g.op, i, r);
    for (act::ParamRoute& p : out.params) {
        const uint32_t row = p.row;
        p.col += r * row;
        p.row = row * g.rows;
    }
    return out;
}

// The expand launches bind from views only (tile_views): every tensor External.
act::OpRoute expand_route(const TiledGemm& g, size_t i, size_t j, bool is_mtp_graph) {
    std::vector<act::ParamRoute> params;
    const bool                   fp8 = g.plan.expand == Expand::Fp8Block32;
    for (const char* p : fp8 ? kFp8Params : kFp4Params) params.push_back(act::ParamRoute{p, "", act::Role::External});
    std::vector<act::RouteFact> facts;
    if (!fp8 && (g.op == "dsv4_moe_up" || g.op == "dsv4_moe_down")) {
        const char* fast_lin = std::getenv("BANZ_DSV41_A2_SRAM_UNPACK");
        const char* v = std::getenv("BANZ_DSV41_SWZ_WEIGHTS");
        // Only backbone routed experts stay linear under BANZ_DSV41_A2_SRAM_UNPACK=1; MTP experts
        // remain SWZ-0x100 so DSpark MTP keeps its native SWZ contract.
        const bool keep_linear = !is_mtp_graph && (fast_lin != nullptr && std::strcmp(fast_lin, "1") == 0);
        if (!keep_linear && v != nullptr && std::strcmp(v, "1") == 0) {
            facts.push_back(act::RouteFact{"mode", 256.0, false});
        }
    }
    return act::OpRoute{tile_expand_name(g.op, i, j), expand_kernel(g.plan.expand), std::move(params), std::move(facts)};
}

// Two layers' tiles of one op agree on everything a route names: rows, loads and the expand kind.
bool same_tiles(const TiledGemm& x, const TiledGemm& y) {
    if (x.plan.expand != y.plan.expand || x.plan.n != y.plan.n || x.plan.k != y.plan.k || x.batch != y.batch ||
        x.rows != y.rows || x.plan.tiles.size() != y.plan.tiles.size()) {
        return false;
    }
    for (size_t i = 0; i < x.plan.tiles.size(); ++i) {
        const BTile& a = x.plan.tiles[i];
        const BTile& b = y.plan.tiles[i];
        if (a.row != b.row || a.rows != b.rows || a.loads.size() != b.loads.size()) return false;
    }
    return true;
}

bool add_gemm_routes(const act::RouteTable& base, const TiledGemm& g, bool is_mtp_graph,
                     act::RouteTable& out, std::string* err) {
    act::ParamRoute a, c;
    if (!gemm_io(base, g.op, a, c)) return fail(err, "tile_routes: the base routes give " + g.op + " no A and C");
    for (size_t i = 0; i < g.plan.tiles.size(); ++i) {
        for (size_t j = 0; j < g.plan.tiles[i].loads.size(); ++j) out.ops.push_back(expand_route(g, i, j, is_mtp_graph));
        const act::OpRoute tile = tile_mme_route(g, i, a, c);
        out.ops.push_back(tile);
        for (uint32_t r = 0; splits_rows(g) && r < g.rows; ++r) out.ops.push_back(tile_row_route(tile, g, i, r));
    }
    return true;
}

struct TileAt {
    const TiledGemm* gemm = nullptr;
    size_t           tile = 0u, load = 0u;
};
using ExpandIndex = std::unordered_map<std::string, TileAt>;

// Every expand record of `gemms`: "L<n>.<op>/x<tile>.<load>" to its tile and load.
ExpandIndex expand_index(const std::vector<TiledGemm>& gemms) {
    ExpandIndex idx;
    for (const auto& g : gemms) {
        for (size_t i = 0; i < g.plan.tiles.size(); ++i) {
            for (size_t j = 0; j < g.plan.tiles[i].loads.size(); ++j) {
                idx[record_key(g.layer, tile_expand_name(g.op, i, j))] = TileAt{&g, i, j};
            }
        }
    }
    return idx;
}

// One expand launch's views (P1 contract): the piece's weight and scale at the load's first row, the slot buffer at the
// load's K offset with the tile's row pitch k. K1: w U8 {K, n}, scale U8 {K/32, n/32}; K2 mode 0: packed U8 {K/2, n},
// scales U8 {K/32, n}; both out BF16 {K, n}.
bool expand_views(const TileAt& at, const TileVas& vas, binders::TensorTable& t, std::string* err) {
    const TiledGemm& g     = *at.gemm;
    const BTile&     tile  = g.plan.tiles[at.tile];
    const TileLoad&  load  = tile.loads[at.load];
    const BPiece&    piece = g.source.pieces[load.piece];
    const auto       w     = vas.sources.find(piece.weight);
    const auto       s     = vas.sources.find(piece.scale);
    if (w == vas.sources.end() || s == vas.sources.end() || vas.slots[tile.slot & 1u] == 0u) {
        return fail(err, "tile_views: no address for " + piece.weight + ", its scale or SRAM slot " +
                             std::to_string(tile.slot));
    }
    const auto     cols = static_cast<uint32_t>(load.cols), rows = static_cast<uint32_t>(tile.rows);
    const auto     k    = static_cast<uint32_t>(g.plan.k);
    const uint64_t row  = static_cast<uint64_t>(load.piece_row);
    const uint64_t out  = vas.slots[tile.slot & 1u] + static_cast<uint64_t>(load.col) * 2u;
    if (g.plan.expand == Expand::Fp8Block32) {
        t.view("w", binders::tensor_2d(w->second + row * cols, ge::kTpcDtUint8, cols, rows));
        t.view("scale", binders::tensor_2d(s->second + row / 32u * (cols / 32u), ge::kTpcDtUint8, cols / 32u, rows / 32u));
        t.view("out", binders::tensor_2d_strided(out, ge::kTpcDtBf16, cols, rows, k));
        return true;
    }
    t.view("in_packed_w", binders::tensor_2d(w->second + row * (cols / 2u), ge::kTpcDtUint8, cols / 2u, rows));
    t.view("in_scales", binders::tensor_2d(s->second + row * (cols / 32u), ge::kTpcDtUint8, cols / 32u, rows));
    t.view("out_sram_bf16", binders::tensor_2d_strided(out, ge::kTpcDtBf16, cols, rows, k));
    return true;
}

} // namespace

std::string tile_mme_name(const std::string& op, size_t tile) {
    return op + "/t" + std::to_string(tile);
}

std::string tile_row_name(const std::string& op, size_t tile, size_t row) {
    return tile_mme_name(op, tile) + ".r" + std::to_string(row);
}

bool splits_rows(const TiledGemm& g) noexcept {
    const char* v = std::getenv("BANZ_DSV41_SPLIT_MOE_ROWS");
    return v != nullptr && std::strcmp(v, "1") == 0 && g.batch > 1u && g.rows > 1u;
}

std::string tile_expand_name(const std::string& op, size_t tile, size_t load) {
    return op + "/x" + std::to_string(tile) + "." + std::to_string(load);
}

bool tile_gemms(const ge::LayerGraph& graph, const TileBudget& budget, std::vector<TiledGemm>& out, std::string* err) {
    out.clear();
    std::vector<GemmSource> srcs = gemm_sources(graph);
    std::vector<TilePlan>   plans;
    if (!plan_all_tiles(srcs, budget, plans, err)) return false;
    if (plans.size() != srcs.size()) return fail(err, "tile_gemms: the tile plan does not cover every expanded GEMM");
    out.resize(srcs.size());
    for (size_t i = 0; i < srcs.size(); ++i) {
        if (!make_gemm(std::move(srcs[i]), std::move(plans[i]), graph, out[i], err)) return false;
    }
    return true;
}

bool tile_records(StepExecTrace& trace, const std::vector<TiledGemm>& gemms, std::string* err,
                  TilePipeOptions pipe) {
    std::unordered_map<std::string, const TiledGemm*> by_key;
    for (const auto& g : gemms) by_key[record_key(g.layer, g.op)] = &g;
    std::vector<OpDispatchRecord> out;
    out.reserve(trace.ops.size());
    for (const auto& rec : trace.ops) {
        const auto it = rec.op_kind == StepOpKind::MME ? by_key.find(record_key(rec.layer_idx, rec.op_name))
                                                       : by_key.end();
        if (it == by_key.end()) {
            out.push_back(rec);
            continue;
        }
        const bool ok = pipe.on ? append_piped(rec, *it->second, pipe.n_local, pipe.merge_routed_runs, out, err)
                                : append_tiles(rec, *it->second, out, err);
        if (!ok) return false;
    }
    trace.ops = std::move(out);
    return true;
}

StepExecutor::RecordPass tile_pass(const std::vector<TiledGemm>& gemms, TilePipeOptions pipe) {
    auto own = std::make_shared<const std::vector<TiledGemm>>(gemms);
    return [own, pipe](StepExecTrace& trace, std::string* err) { return tile_records(trace, *own, err, pipe); };
}

bool tile_routes(const act::RouteTable& base, const std::vector<TiledGemm>& gemms, act::RouteTable& out,
                 std::string* err, bool is_mtp_graph) {
    out = base;
    std::unordered_map<std::string, const TiledGemm*> first;
    for (const auto& g : gemms) {
        const auto [it, fresh] = first.emplace(g.op, &g);
        if (fresh) {
            if (!add_gemm_routes(base, g, is_mtp_graph, out, err)) return false;
            continue;
        }
        if (!same_tiles(*it->second, g)) {
            return fail(err, "tile_routes: layers " + std::to_string(it->second->layer) + " and " +
                                 std::to_string(g.layer) + " tile " + g.op + " differently (routes key by op name)");
        }
    }
    return true;
}

binders::TensorProvider tile_views(const std::vector<TiledGemm>& gemms, TileVas vas, binders::TensorProvider next) {
    auto own = std::make_shared<const std::vector<TiledGemm>>(gemms);
    auto idx = std::make_shared<const ExpandIndex>(expand_index(*own));
    return [own, idx, vas = std::move(vas), next = std::move(next)](const OpDispatchRecord& rec,
                                                                    const ge::LayerOpNode& node, binders::OpBindInput& in,
                                                                    binders::TensorTable& t, std::string* err) {
        const auto it = rec.op_kind == StepOpKind::TPC ? idx->find(record_key(rec.layer_idx, rec.op_name)) : idx->end();
        if (it == idx->end()) return !next || next(rec, node, in, t, err);
        return expand_views(it->second, vas, t, err);
    };
}

bool is_routed_expert_gemm(const std::string& op) noexcept {
    return op == kMoeUpOp || op == kMoeDownOp;
}

// One routed expert GEMM's tiles: tile i covers B rows [row, row + rows), and local expert l owns rows
// [l * per, (l + 1) * per) of the n rows (up: w1 then w3 of the expert; down: one batch an expert).
bool add_expert_spans(const TiledGemm& g, uint32_t n_local, MoeTileIndex& out, std::string* err) {
    if (n_local == 0u || g.plan.n % n_local != 0) {
        return fail(err, "moe_tile_index: L" + std::to_string(g.layer) + "." + g.op + " B rows " +
                             std::to_string(g.plan.n) + " do not split into " + std::to_string(n_local) + " experts");
    }
    const int64_t per = g.plan.n / n_local;
    for (size_t i = 0; i < g.plan.tiles.size(); ++i) {
        const BTile&     t = g.plan.tiles[i];
        const ExpertSpan s{g.layer, static_cast<uint32_t>(t.row / per), static_cast<uint32_t>((t.row + t.rows - 1) / per)};
        out[record_key(g.layer, tile_mme_name(g.op, i))] = s;
        for (uint32_t r = 0; splits_rows(g) && r < g.rows; ++r) out[record_key(g.layer, tile_row_name(g.op, i, r))] = s;
        for (size_t j = 0; j < t.loads.size(); ++j) out[record_key(g.layer, tile_expand_name(g.op, i, j))] = s;
    }
    return true;
}

bool moe_tile_index(const std::vector<TiledGemm>& gemms, uint32_t n_local, MoeTileIndex& out, std::string* err) {
    out.clear();
    for (const auto& g : gemms) {
        if (is_routed_expert_gemm(g.op) && !add_expert_spans(g, n_local, out, err)) return false;
    }
    return true;
}

bool covers_active(const ExpertSpan& s, const ExpertMask& active) noexcept {
    for (uint32_t l = s.first; l <= s.last && l < active.size(); ++l) {
        if (active.test(l)) return true;
    }
    return false;
}

void add_tile_b_vas(const std::vector<TiledGemm>& gemms, const std::array<uint64_t, 2>& slots,
                    std::unordered_map<std::string, uint64_t>& op_weight_vas) {
    for (const auto& g : gemms) {
        for (size_t i = 0; i < g.plan.tiles.size(); ++i) {
            const uint64_t slot = slots[g.plan.tiles[i].slot & 1u];
            op_weight_vas[record_key(g.layer, tile_mme_name(g.op, i))] = slot;
            for (uint32_t r = 0; splits_rows(g) && r < g.rows; ++r) {
                op_weight_vas[record_key(g.layer, tile_row_name(g.op, i, r))] = slot;
            }
        }
    }
}

namespace {

using Sources = std::unordered_map<std::string, uint64_t>;

const ge::OpMoeDispatchPayload* compact_payload(const ge::LayerOpNode& node, const char* kernel) {
    const auto* mp = std::get_if<ge::OpMoeDispatchPayload>(&node.payload);
    return mp != nullptr && mp->router_kernel == kernel ? mp : nullptr;
}

// One compact GEMM's window: K inputs, Nh outputs a part, its parts (w1 and w3 for up, w2 for down), and whose
// experts: local expert l is global expert MoeRankShard::expert_id(l) (world * l + rank on an EP pack, l itself on a
// TP-sharded one, where the intermediate side of K or Nh is this rank's slice).
struct WindowGeom {
    int32_t                  layer = 0;
    uint32_t                 k = 0u, nh = 0u, local = 0u;
    MoeRankShard             shard;
    std::vector<const char*> parts;

    uint32_t expert_id(uint32_t l) const noexcept { return static_cast<uint32_t>(shard.expert_id(l)); }
};

WindowGeom window_geom(const ge::LayerGraph& graph, const ge::LayerOpNode& node, const ge::OpMoeDispatchPayload& mp) {
    const bool up = node.name == kMoeUpOp;
    WindowGeom g;
    g.shard = moe_rank_shard(graph);
    const auto hidden = graph.spec().hidden_size, inter = static_cast<uint32_t>(g.shard.moe_local_inter);
    g.layer = node.layer_id;
    g.k     = up ? hidden : inter;
    g.nh    = up ? inter : hidden;
    g.local = mp.n_local_experts;
    g.parts = up ? std::vector<const char*>{"w1", "w3"} : std::vector<const char*>{"w2"};
    return g;
}

std::string expert_tensor(int32_t layer, uint32_t expert, const char* part, const char* what) {
    return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + part + "." + what;
}

// Where local expert l's part p `what` ("weight" or "scale") was uploaded; 0 when it was not.
uint64_t part_va(const Sources& s, const WindowGeom& g, uint32_t l, size_t p, const char* what) {
    const auto it = s.find(expert_tensor(g.layer, g.expert_id(l), g.parts[p], what));
    return it == s.end() ? 0u : it->second;
}

// The byte grid of one tensor kind over the window: part p of local expert l at base + p * s2 + l * s3.
struct WindowGrid {
    uint64_t base = 0u, s2 = 0u, s3 = 0u;
};

std::string grid_text(const WindowGeom& g, const char* what) {
    return "rgemv views: layer " + std::to_string(g.layer) + " expert " + what + " window";
}

// The grid of `what` (each tensor `bytes` long) from experts 0 and 1, or the reason it has none: a missing tensor,
// parts or experts that overlap, or strides past 32 bits.
std::string grid_steps(const Sources& s, const WindowGeom& g, const char* what, uint64_t bytes, WindowGrid& w) {
    const uint64_t parts = g.parts.size();
    w.base               = part_va(s, g, 0u, 0u, what);
    const uint64_t p1    = parts > 1u ? part_va(s, g, 0u, 1u, what) : w.base + bytes;
    w.s2                 = p1 >= w.base ? p1 - w.base : 0u;
    const uint64_t l1    = g.local > 1u ? part_va(s, g, 1u, 0u, what) : w.base + w.s2 * parts;
    w.s3                 = l1 >= w.base ? l1 - w.base : 0u;
    if (w.base == 0u || p1 == 0u || l1 == 0u) return grid_text(g, what) + ": an expert tensor was not uploaded";
    if (w.s2 < bytes || w.s3 < w.s2 * (parts - 1u) + bytes) {
        return grid_text(g, what) + ": parts or experts overlap (" + std::to_string(w.s2) + " B part step, " +
               std::to_string(w.s3) + " B expert step, " + std::to_string(bytes) + " B a tensor)";
    }
    if (w.s3 > UINT32_MAX) return grid_text(g, what) + ": the expert step passes 32 bits";
    return {};
}

// Every part of every local expert on the grid; the reason, naming the first tensor off it, else empty.
std::string grid_check(const Sources& s, const WindowGeom& g, const char* what, const WindowGrid& w) {
    for (uint32_t l = 0; l < g.local; ++l) {
        for (size_t p = 0; p < g.parts.size(); ++p) {
            const uint64_t want = w.base + p * w.s2 + uint64_t(l) * w.s3;
            if (part_va(s, g, l, p, what) == want) continue;
            return grid_text(g, what) + ": " + expert_tensor(g.layer, g.expert_id(l), g.parts[p], what) +
                   " is not on one spacing (the upload must keep every local expert's w1, w2, w3 tensors at one " +
                   "spacing as B4's pack orders them; K2b reads the window as one view)";
        }
    }
    return {};
}

struct ExpertWindow {
    binders::TensorArg w, scale;
    uint32_t           rows_out = 0u;  // P x Nh
    std::string        error;
};

// K2b's w and scale views of one compact GEMM; the scale grid on 4 bytes for the kernel's word loads.
ExpertWindow expert_window(const Sources& s, const WindowGeom& g) {
    ExpertWindow   x;
    const uint32_t parts = static_cast<uint32_t>(g.parts.size()), wb = g.k / 2u, sb = g.k / 32u;
    WindowGrid     w, c;
    x.error = grid_steps(s, g, "weight", uint64_t(wb) * g.nh, w);
    if (x.error.empty()) x.error = grid_check(s, g, "weight", w);
    if (x.error.empty()) x.error = grid_steps(s, g, "scale", uint64_t(sb) * g.nh, c);
    if (x.error.empty()) x.error = grid_check(s, g, "scale", c);
    if (x.error.empty() && ((c.base | c.s2 | c.s3 | sb) & 3u) != 0u) {
        x.error = grid_text(g, "scale") + " is off 4 B (" + std::to_string(sb) + " scale bytes a row; " + kRgemvKernel +
                  " loads scales by 4 B words, so K must be a multiple of 128)";
    }
    if (!x.error.empty()) return x;
    const auto s2 = static_cast<uint32_t>(w.s2), s3 = static_cast<uint32_t>(w.s3);
    x.w        = binders::tensor_4d_strided(w.base, ge::kTpcDtUint8, wb, g.nh, parts, g.local, wb, s2, s3);
    x.scale    = binders::tensor_4d_strided(c.base, ge::kTpcDtUint8, sb, g.nh, parts, g.local, sb,
                                            static_cast<uint32_t>(c.s2), static_cast<uint32_t>(c.s3));
    x.rows_out = parts * g.nh;
    return x;
}

using WindowIndex = std::unordered_map<std::string, ExpertWindow>;

// Every compact GEMM's window by "L<n>.<op>".
WindowIndex window_index(const ge::LayerGraph& graph, const Sources& sources) {
    WindowIndex idx;
    for (const ge::LayerPlan& lp : graph.layers()) {
        for (const ge::LayerOpNode& node : lp.ops) {
            const ge::OpMoeDispatchPayload* mp = compact_payload(node, kRgemvKernel);
            if (mp == nullptr) continue;
            idx[record_key(node.layer_id, node.name)] = expert_window(sources, window_geom(graph, node, *mp));
        }
    }
    return idx;
}

// `name` at the compact row count: a view the plan already holds stays; else its plan VA takes `shape`.
bool compact_view(binders::TensorTable& t, const char* name, binders::TensorArg shape, std::string* err) {
    if (t.find_view(name) != nullptr) return true;
    const uint64_t* va = t.find_va(name);
    if (va == nullptr) return fail(err, std::string("rgemv views: no plan address for '") + name + "'");
    shape.va = *va;
    t.view(name, shape);
    return true;
}

bool provide_compact(const WindowIndex& idx, const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                     binders::TensorTable& t, std::string* err) {
    const auto* mp = std::get_if<ge::OpMoeDispatchPayload>(&node.payload);
    if (mp == nullptr) return fail(err, "rgemv views: " + rec.op_name + " is not on a MoE node");
    const uint32_t cap = std::max(1u, rec.rows) * mp->n_local_experts;
    if (rec.tpc_kernel_name == kDispatchKernel) {
        return compact_view(t, "row_tok", binders::tensor_1d(0u, ge::kTpcDtInt32, cap), err);
    }
    const auto it = idx.find(record_key(rec.layer_idx, rec.op_name));
    if (it == idx.end()) return fail(err, "rgemv views: no expert window for " + record_key(rec.layer_idx, rec.op_name));
    if (!it->second.error.empty()) return fail(err, it->second.error);
    t.view("w", it->second.w).view("scale", it->second.scale);
    return compact_view(t, "out", binders::tensor_2d(0u, ge::kTpcDtBf16, it->second.rows_out, cap), err);
}

// The compact layers' layer ids and local expert count (their K3 payload's).
std::vector<std::pair<int32_t, uint32_t>> compact_layers(const ge::LayerGraph& graph) {
    std::vector<std::pair<int32_t, uint32_t>> out;
    for (const ge::LayerPlan& lp : graph.layers()) {
        for (const ge::LayerOpNode& node : lp.ops) {
            if (const ge::OpMoeDispatchPayload* mp = compact_payload(node, kDispatchKernel)) {
                out.emplace_back(node.layer_id, mp->n_local_experts);
            }
        }
    }
    return out;
}

void add_part_slots(int32_t layer, uint32_t expert, const char* part, int64_t n, int64_t k, std::vector<WeightSlot>& out) {
    const std::string w = expert_tensor(layer, expert, part, "weight"), s = expert_tensor(layer, expert, part, "scale");
    out.push_back(WeightSlot{w, w, ge::BnzwDType::I8, {n, k / 2}, SlotUse::Source});
    out.push_back(WeightSlot{s, s, ge::BnzwDType::F8_E8M0, {n, k / 32}, SlotUse::Source});
}

} // namespace

bool uses_rgemv(const ge::LayerGraph& graph) noexcept {
    for (const ge::LayerPlan& lp : graph.layers()) {
        for (const ge::LayerOpNode& node : lp.ops) {
            if (compact_payload(node, kDispatchKernel) != nullptr) return true;
        }
    }
    return false;
}

std::vector<WeightSlot> expert_window_slots(const ge::LayerGraph& graph) {
    const MoeRankShard      shard = moe_rank_shard(graph);
    const int64_t           h     = graph.spec().hidden_size, inter = shard.moe_local_inter;
    std::vector<WeightSlot> out;
    for (const auto& [layer, local] : compact_layers(graph)) {
        for (uint32_t l = 0; l < local; ++l) {
            const auto expert = static_cast<uint32_t>(shard.expert_id(l));
            add_part_slots(layer, expert, "w1", inter, h, out);
            add_part_slots(layer, expert, "w2", h, inter, out);
            add_part_slots(layer, expert, "w3", inter, h, out);
        }
    }
    return out;
}

std::vector<int32_t> expert_owner_table(const ge::LayerGraph& graph) {
    const std::vector<std::pair<int32_t, uint32_t>> layers = compact_layers(graph);
    if (layers.empty()) return {};
    const MoeRankShard   shard = moe_rank_shard(graph);
    const int64_t        local = layers.front().second;
    std::vector<int32_t> owner(graph.spec().ffn.moe.n_routed_experts, -1);
    for (uint32_t e = 0; e < owner.size(); ++e) {
        const int64_t l = shard.local_of(e);
        if (l >= 0 && l < local) owner[e] = static_cast<int32_t>(l);
    }
    return owner;
}

void add_owner_vas(const ge::LayerGraph& graph, uint64_t va, std::unordered_map<std::string, uint64_t>& params) {
    for (const auto& layer : compact_layers(graph)) {
        params[record_key(layer.first, kMoeDispatchOp) + "|owner"] = va;
    }
}

binders::TensorProvider rgemv_views(const ge::LayerGraph& graph, const std::unordered_map<std::string, uint64_t>& sources,
                                    binders::TensorProvider next) {
    auto idx = std::make_shared<const WindowIndex>(window_index(graph, sources));
    return [idx, next = std::move(next)](const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                         binders::OpBindInput& in, binders::TensorTable& t, std::string* err) {
        const bool compact = rec.tpc_kernel_name == kDispatchKernel || rec.tpc_kernel_name == kRgemvKernel;
        if (!compact) return !next || next(rec, node, in, t, err);
        return provide_compact(*idx, rec, node, t, err);
    };
}

} // namespace banz::dsv41
