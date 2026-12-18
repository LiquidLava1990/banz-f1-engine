#pragma once

// N tiles of the DeepSeek V4.1 1214 expanded GEMMs (docs/plans/dsv41-step-driver.md step 5d part 2; owner ruling
// 12-16 11:3x PM ET: no BF16 weight copy in HBM or on disk). A GEMM whose B matrix is stored in FP8 or FP4
// (`gemm_sources`) runs as N tiles. Per tile, one expand launch per stored piece writes B rows [row, row + rows) as
// BF16 [rows, k] into an SRAM tile buffer (P1 contract: views offset to the tile's first row, rows and row offsets on
// 32 row boundaries, column pieces side by side at their K offset with the tile's row pitch k), then one BF16 MME over
// that buffer writes C columns [row, row + rows) with its full K in FP32. Two buffers alternate, so the next tile's
// expand can overlap this tile's MME.
//
// MME note (12-17 12:2x AM ET): C [m, n] is row major, so a tile's C columns are contiguous only when m is 1. For more
// rows the MME must write through C's row pitch n, which neither `MmeShapeKey` nor the native synthesizer carries yet
// (its batch in a row layouts already write rows wider than N), and the activation plan routes MME C as whole buffers.
#include "banz/dsv41_weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::dsv41 {

// One expand launch of a tile: rows [piece_row, piece_row + tile rows) of a stored piece into the tile's columns
// [col, col + cols).
struct TileLoad {
    uint32_t piece     = 0u; // index into GemmSource::pieces
    int64_t  piece_row = 0;  // first piece row the launch reads (its view offset)
    int64_t  col       = 0;  // first tile column it writes (the piece's K offset)
    int64_t  cols      = 0;
};

// One N tile: B rows [row, row + rows), which are C columns [row, row + rows).
struct BTile {
    int64_t               row  = 0;
    int64_t               rows = 0;
    uint32_t              slot = 0u; // SRAM tile buffer, 0 or 1
    std::vector<TileLoad> loads;     // by K offset, holding columns [0, k) once
};

struct TileBudget {
    uint64_t buffer_bytes = 0u;  // one SRAM tile buffer; a tile's BF16 [rows, k] fits it
    uint32_t row_align    = 32u; // tile rows and piece row offsets (P1 contract: 32)
};

struct TilePlan {
    std::string        key; // GemmSource::key, "L<n>.<op>"
    Expand             expand = Expand::Fp8Block32;
    int64_t            n = 0, k = 0;
    std::vector<BTile> tiles; // by row
};

// Tiles never straddle a stored piece's rows, fit one buffer and split each band of rows into near equal tiles on
// row_align boundaries; slots alternate from `first_slot`. Refuses, naming the GEMM: a piece outside B, rows no piece
// holds or a column held twice or never, a band that is not a multiple of row_align, and a buffer smaller than
// row_align BF16 rows of k.
bool plan_tiles(const GemmSource& g, const TileBudget& budget, uint32_t first_slot, TilePlan& out, std::string* err);

// Every source in the order given (the lowering's record order), the slots alternating across GEMMs.
bool plan_all_tiles(const std::vector<GemmSource>& srcs, const TileBudget& budget, std::vector<TilePlan>& out,
                    std::string* err);

// Bytes of a tile's BF16 buffer.
uint64_t tile_bytes(const BTile& tile, int64_t k) noexcept;

} // namespace banz::dsv41
