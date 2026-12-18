// N tiles of the DeepSeek V4.1 1214 expanded GEMMs (docs/plans/dsv41-step-driver.md step 5d part 2): every FP8 or FP4
// GEMM's B splits into SRAM tiles that fit one buffer, never straddle a stored piece's rows, start on 32 row
// boundaries (P1 contract) and hold every column of B once (the shared w2 pieces side by side); the two buffers
// alternate across the step. Synthetic sources pin the split and the refusals; the 2 layer graph at TP4 rank 0 and
// TP8 rank 5 checks every expanded GEMM (CPU only).
// Use: test_dsv41_tiles REPO_ROOT
#include "banz/dsv41_tiles.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/layer_graph.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dw = banz::dsv41;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint64_t kBuffer = 8ull * 1024ull * 1024ull;
const dw::TileBudget kBudget{kBuffer, 32u};

dw::BPiece piece(const std::string& stem, int64_t row, int64_t col, int64_t rows, int64_t cols) {
    return dw::BPiece{stem + ".weight", stem + ".scale", row, col, rows, cols};
}

dw::GemmSource source(const char* key, int64_t n, int64_t k, std::vector<dw::BPiece> pieces) {
    return dw::GemmSource{key, dw::Expand::Fp8Block32, n, k, std::move(pieces)};
}

dw::GemmSource qkv_a() {
    return source("L0.mla_qkv_a_proj", 1792, 5120,
                  {piece("wq_a", 0, 0, 1280, 5120), piece("wkv", 1280, 0, 512, 5120)});
}

dw::GemmSource shared_down(int64_t last_cols) {
    std::vector<dw::BPiece> w2;
    for (int64_t r = 0; r < 4; ++r) w2.push_back(piece("w2@r" + std::to_string(r), 0, 576 * r, 5120, r < 3 ? 576 : last_cols));
    return source("L0.dsv4_shared_down", 5120, 2304, w2);
}

// Tile i: B rows [row, row + rows) in buffer `slot`, one load per (piece index, first piece row).
bool tile_is(const dw::TilePlan& p, size_t i, int64_t row, int64_t rows, uint32_t slot,
             const std::vector<std::pair<uint32_t, int64_t>>& loads) {
    if (i >= p.tiles.size()) return false;
    const dw::BTile& t = p.tiles[i];
    if (t.row != row || t.rows != rows || t.slot != slot || t.loads.size() != loads.size()) return false;
    for (size_t j = 0; j < loads.size(); ++j) {
        if (t.loads[j].piece != loads[j].first || t.loads[j].piece_row != loads[j].second) return false;
    }
    return true;
}

void check_split() {
    dw::TilePlan p;
    std::string  err;
    check(dw::plan_tiles(qkv_a(), kBudget, 0u, p, &err) && p.tiles.size() == 3u &&
              tile_is(p, 0u, 0, 640, 0u, {{0u, 0}}) && tile_is(p, 1u, 640, 640, 1u, {{0u, 640}}) &&
              tile_is(p, 2u, 1280, 512, 0u, {{1u, 0}}) && p.tiles[2].loads[0].cols == 5120,
          "qkv_a: wq_a's 1,280 rows as 2 tiles of 640, wkv's 512 as 1, buffers alternating " + err);
    check(dw::plan_tiles(qkv_a(), kBudget, 1u, p, &err) && p.tiles.size() == 3u && p.tiles[0].slot == 1u &&
              p.tiles[1].slot == 0u && p.tiles[2].slot == 1u,
          "the first tile takes the caller's slot " + err);
    check(dw::plan_tiles(shared_down(576), kBudget, 0u, p, &err) && p.tiles.size() == 3u &&
              tile_is(p, 1u, 1728, 1728, 1u, {{0u, 1728}, {1u, 1728}, {2u, 1728}, {3u, 1728}}) &&
              p.tiles[2].rows == 1664 && p.tiles[1].loads[2].col == 1152 && p.tiles[1].loads[2].cols == 576,
          "shared down: 3 tiles (1,728, 1,728, 1,664 rows), each loads the 4 w2 pieces side by side " + err);
    check(dw::tile_bytes(p.tiles[0], 2304) == 1728ull * 2304ull * 2ull, "a tile's bytes are BF16 rows x k");
}

bool refused(const dw::GemmSource& g, uint64_t buffer) {
    dw::TilePlan p;
    std::string  err;
    return !dw::plan_tiles(g, dw::TileBudget{buffer, 32u}, 0u, p, &err) && err.find(g.key) != std::string::npos;
}

void check_refusals() {
    check(refused(shared_down(544), kBuffer), "refused: columns 2,272 to 2,304 held by no piece");
    check(refused(shared_down(608), kBuffer), "refused: a piece past B's k");
    dw::GemmSource twice = shared_down(576);
    twice.pieces[1].col  = 512;
    check(refused(twice, kBuffer), "refused: columns 512 to 576 held twice");
    dw::GemmSource dup = qkv_a();
    dup.pieces.push_back(dup.pieces[1]);
    check(refused(dup, kBuffer), "refused: a piece listed twice");
    check(refused(source("L0.q", 1800, 5120, {piece("a", 0, 0, 1280, 5120), piece("b", 1280, 0, 520, 5120)}), kBuffer),
          "refused: a band of 520 rows (not on 32 row boundaries)");
    check(refused(source("L0.q", 1792, 5120, {piece("a", 0, 0, 1280, 5120), piece("b", 1312, 0, 480, 5120)}), kBuffer),
          "refused: rows 1,280 to 1,312 held by no piece");
    check(refused(qkv_a(), 32ull * 5120ull * 2ull - 2ull), "refused: a buffer under 32 BF16 rows of k");
    check(!refused(qkv_a(), 32ull * 5120ull * 2ull), "32 BF16 rows of k is the smallest buffer");
}

void check_alternation() {
    std::vector<dw::TilePlan> plans;
    std::string               err;
    const std::vector<dw::GemmSource> srcs{qkv_a(), shared_down(576)};
    check(dw::plan_all_tiles(srcs, kBudget, plans, &err) && plans.size() == 2u && plans[1].tiles.size() == 3u &&
              plans[1].tiles[0].slot == 1u && plans[1].tiles[2].slot == 1u,
          "the next GEMM's first tile takes the buffer the last tile left free " + err);
}

// Every tile against its source: rows in order from 0 to n, each a multiple of 32 rows inside one buffer, its loads
// holding columns [0, k) once from pieces that contain the tile's rows.
bool tile_ok(const dw::GemmSource& g, const dw::BTile& t) {
    if (t.rows <= 0 || t.rows % 32 != 0 || dw::tile_bytes(t, g.k) > kBuffer) return false;
    int64_t next = 0;
    for (const dw::TileLoad& l : t.loads) {
        if (l.piece >= g.pieces.size()) return false;
        const dw::BPiece& p  = g.pieces[l.piece];
        const bool        in = p.row + l.piece_row == t.row && l.piece_row % 32 == 0 && l.piece_row + t.rows <= p.rows;
        if (!in || l.col != next || p.col != l.col || p.cols != l.cols) return false;
        next += l.cols;
    }
    return next == g.k;
}

bool plan_ok(const dw::GemmSource& g, const dw::TilePlan& p) {
    int64_t row = 0;
    for (const dw::BTile& t : p.tiles) {
        if (t.row != row || !tile_ok(g, t)) return false;
        row += t.rows;
    }
    return p.key == g.key && p.expand == g.expand && p.n == g.n && p.k == g.k && row == g.n;
}

bool slots_alternate(const std::vector<dw::TilePlan>& plans) {
    uint32_t want = 0u;
    for (const auto& p : plans) {
        for (const auto& t : p.tiles) {
            if (t.slot != want) return false;
            want ^= 1u;
        }
    }
    return true;
}

size_t tiles_of(const std::vector<dw::TilePlan>& plans, const std::string& key) {
    for (const auto& p : plans) {
        if (p.key == key) return p.tiles.size();
    }
    return 0u;
}

bool compile_graph(const std::string& root, uint32_t world, uint32_t rank, ge::LayerGraph& graph) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) return false;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(world, rank);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.batch_rows         = 32u;
    opts.context_len        = 4096u;
    ge::CompileVerificationReport rep{};
    return ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok;
}

// Tile counts of layer 0 at 8 MiB a buffer: qkv_a, q_b, wo_b, shared up and down, experts up and down.
struct Counts {
    size_t qkv_a, q_b, wo_b, shared_up, shared_down, moe_up, moe_down;
};

void check_graph(const std::string& root, uint32_t world, uint32_t rank, const Counts& want) {
    const std::string tag = "TP" + std::to_string(world) + " rank " + std::to_string(rank);
    ge::LayerGraph    graph;
    const bool        compiled = compile_graph(root, world, rank, graph);
    check(compiled, "the 1214 compiles at " + tag);
    if (!compiled) return;
    const std::vector<dw::GemmSource> srcs = dw::gemm_sources(graph);
    std::vector<dw::TilePlan>         plans;
    std::string                       err;
    check(dw::plan_all_tiles(srcs, kBudget, plans, &err), tag + ": every expanded GEMM tiles " + err);
    bool all = !srcs.empty() && plans.size() == srcs.size();
    for (size_t i = 0; all && i < srcs.size(); ++i) all = plan_ok(srcs[i], plans[i]);
    check(all, tag + ": each tile fits 8 MiB, starts on 32 rows, reads inside its pieces, holds all of k once");
    check(slots_alternate(plans), tag + ": the two SRAM buffers alternate across the step");
    const Counts got{tiles_of(plans, "L0.mla_qkv_a_proj"), tiles_of(plans, "L0.mla_q_b_proj"),
                     tiles_of(plans, "L0.attn_o_b_proj"),  tiles_of(plans, "L0.dsv4_shared_up"),
                     tiles_of(plans, "L0.dsv4_shared_down"), tiles_of(plans, "L0.dsv4_moe_up"),
                     tiles_of(plans, "L0.dsv4_moe_down")};
    check(got.qkv_a == want.qkv_a && got.q_b == want.q_b && got.wo_b == want.wo_b && got.shared_up == want.shared_up &&
              got.shared_down == want.shared_down && got.moe_up == want.moe_up && got.moe_down == want.moe_down,
          tag + ": layer 0 tile counts " + std::to_string(got.qkv_a) + " " + std::to_string(got.q_b) + " " +
              std::to_string(got.wo_b) + " " + std::to_string(got.shared_up) + " " + std::to_string(got.shared_down) +
              " " + std::to_string(got.moe_up) + " " + std::to_string(got.moe_down));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_tiles REPO_ROOT\n");
        return 2;
    }
    check_split();
    check_refusals();
    check_alternation();
    check_graph(argv[1], 4u, 0u, Counts{3u, 3u, 3u, 8u, 3u, 576u, 288u});
    check_graph(argv[1], 8u, 5u, Counts{3u, 2u, 2u, 16u, 3u, 288u, 144u}); // q_b 4,096 rows, wo_b k 1,024
    std::printf("test_dsv41_tiles: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
