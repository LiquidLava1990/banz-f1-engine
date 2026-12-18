// N tiles of the DeepSeek V4.1 1214 expanded GEMMs (dsv41_tiles.hpp): bands of B rows between stored piece
// boundaries, each split into near equal tiles that fit one SRAM buffer, with one expand load per piece over the band.
#include "banz/dsv41_tiles.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace banz::dsv41 {
namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

std::string rows_text(int64_t lo, int64_t hi) {
    return "B rows " + std::to_string(lo) + " to " + std::to_string(hi);
}

// Each piece a non-empty block inside B [n, k].
bool pieces_inside(const GemmSource& g, std::string* err) {
    for (const BPiece& p : g.pieces) {
        const bool inside = p.row >= 0 && p.col >= 0 && p.rows > 0 && p.cols > 0 && p.row + p.rows <= g.n &&
                            p.col + p.cols <= g.k;
        if (!inside) return fail(err, g.key + ": piece " + p.weight + " lies outside B [" + std::to_string(g.n) +
                                          ", " + std::to_string(g.k) + "]");
    }
    return true;
}

// The row boundaries of B: 0, n and every piece's first and end row, ascending.
std::vector<int64_t> row_bounds(const GemmSource& g) {
    std::set<int64_t> bounds{0, g.n};
    for (const BPiece& p : g.pieces) {
        bounds.insert(p.row);
        bounds.insert(p.row + p.rows);
    }
    return {bounds.begin(), bounds.end()};
}

// One load per piece over rows [lo, hi) (a band between boundaries, so a piece holds all of it or none), by K offset;
// together they must hold columns [0, k) once.
bool band_loads(const GemmSource& g, int64_t lo, int64_t hi, std::vector<TileLoad>& out, std::string* err) {
    out.clear();
    for (uint32_t i = 0; i < g.pieces.size(); ++i) {
        const BPiece& p = g.pieces[i];
        if (p.row <= lo && hi <= p.row + p.rows) out.push_back(TileLoad{i, lo - p.row, p.col, p.cols});
    }
    std::sort(out.begin(), out.end(), [](const TileLoad& a, const TileLoad& b) { return a.col < b.col; });
    int64_t next = 0;
    size_t  used = 0;
    while (used < out.size() && out[used].col == next) next += out[used++].cols;
    if (used == out.size() && next == g.k) return true;
    return fail(err, g.key + ": " + rows_text(lo, hi) + " do not hold columns 0 to " + std::to_string(g.k) +
                         " exactly once (a gap or an overlap at column " + std::to_string(next) + ")");
}

// Rows [lo, hi) as near equal tiles of at most max_rows, each a multiple of `align` (the last takes the rest).
std::vector<std::pair<int64_t, int64_t>> split_band(int64_t lo, int64_t hi, int64_t max_rows, int64_t align) {
    const int64_t total = hi - lo;
    const int64_t count = (total + max_rows - 1) / max_rows;
    const int64_t each  = ((total + count - 1) / count + align - 1) / align * align;
    std::vector<std::pair<int64_t, int64_t>> tiles;
    for (int64_t r = lo; r < hi; r += each) tiles.emplace_back(r, std::min(each, hi - r));
    return tiles;
}

// The tiles of band [lo, hi): each loads every piece of the band from the tile's own first row.
bool add_band(const GemmSource& g, int64_t lo, int64_t hi, int64_t max_rows, int64_t align, uint32_t& slot,
              TilePlan& out, std::string* err) {
    if ((hi - lo) % align != 0) {
        return fail(err, g.key + ": " + rows_text(lo, hi) + " are not a multiple of " + std::to_string(align) +
                             " rows (the expand views start on " + std::to_string(align) + " row boundaries)");
    }
    std::vector<TileLoad> loads;
    if (!band_loads(g, lo, hi, loads, err)) return false;
    for (const auto& [row, rows] : split_band(lo, hi, max_rows, align)) {
        BTile tile{row, rows, slot, loads};
        for (TileLoad& l : tile.loads) l.piece_row += row - lo;
        out.tiles.push_back(std::move(tile));
        slot ^= 1u;
    }
    return true;
}

} // namespace

bool plan_tiles(const GemmSource& g, const TileBudget& budget, uint32_t first_slot, TilePlan& out, std::string* err) {
    out                 = TilePlan{g.key, g.expand, g.n, g.k, {}};
    const int64_t align = budget.row_align;
    if (g.n <= 0 || g.k <= 0 || align <= 0) return fail(err, g.key + ": an empty B or a zero row alignment");
    const auto    fit      = static_cast<int64_t>(budget.buffer_bytes / (static_cast<uint64_t>(g.k) * 2u));
    const int64_t max_rows = fit / align * align;
    if (max_rows < align) {
        return fail(err, g.key + ": a tile buffer of " + std::to_string(budget.buffer_bytes) + " B holds fewer than " +
                             std::to_string(align) + " BF16 rows of k " + std::to_string(g.k));
    }
    if (!pieces_inside(g, err)) return false;
    const std::vector<int64_t> bounds = row_bounds(g);
    uint32_t                   slot   = first_slot & 1u;
    for (size_t b = 0; b + 1 < bounds.size(); ++b) {
        if (!add_band(g, bounds[b], bounds[b + 1], max_rows, align, slot, out, err)) return false;
    }
    return true;
}

bool plan_all_tiles(const std::vector<GemmSource>& srcs, const TileBudget& budget, std::vector<TilePlan>& out,
                    std::string* err) {
    out.clear();
    uint32_t slot = 0u;
    for (const GemmSource& g : srcs) {
        TilePlan plan;
        if (!plan_tiles(g, budget, slot, plan, err)) return false;
        slot ^= static_cast<uint32_t>(plan.tiles.size() & 1u);
        out.push_back(std::move(plan));
    }
    return true;
}

uint64_t tile_bytes(const BTile& tile, int64_t k) noexcept {
    if (tile.rows <= 0 || k <= 0) return 0u;
    return static_cast<uint64_t>(tile.rows) * static_cast<uint64_t>(k) * 2u;
}

} // namespace banz::dsv41
