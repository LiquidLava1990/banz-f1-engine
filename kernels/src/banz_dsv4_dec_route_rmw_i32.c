// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 1-TPC On-Device Decode MoE Ascending Expert Sort, Lossless Tile Split & `n_used` Publisher
// (`kernels/src/banz_dsv4_dec_route_rmw_i32.c`).
//
// Reads router `topk_ids [top_k, R]` + `topk_w [top_k, R]` for decode batches `b = 6..96` (up to
// arbitrary `R`), filters to this rank's local experts (contiguous `[rank*n_local .. (rank+1)*n_local)`
// by default, or strided `eid % world == rank, eid / world` when `ROUTE_FLAG_STRIDED_EP` is set),
// sorts active local experts in ascending local ID order via O(n_local) SLM counting sort
// (2 KiB SLM, 0 B VLM), packs `(local_eid, row_start, row_cnt, row_end)` + token/weight assignment
// tiles into HBM/SRAM, flushes scalar L0D, and publishes the tile counts to `dev_meta` (HBM) and,
// unless `ROUTE_FLAG_SKIP_HOST`, to `host_n_used`.
//
// Lossless tiles (2D layouts): a tile holds at most `cap` rows (`cap` = dim 0 of its slot tables). An
// expert routed more rows than `cap` takes `ceil(cnt / cap)` consecutive tiles that repeat its
// `local_eid`, so no routed row is ever dropped or clamped. Tile IDs are therefore non-decreasing,
// and strictly ascending whenever every expert fits one tile.
//
// Two tiers (`ROUTE_FLAG_TWO_TIER`): experts with `1 <= cnt <= cap_a` pack into tier A (tensors 3..5,
// `cap_a` = 8 on the decode path), experts with `cnt > cap_a` pack into tier B (tensors 8..10, `cap_b`
// = 32), splitting `cnt > cap_b` across several tier B tiles. Tier B tensors are never touched unless
// the flag is set, so 8-tensor single-tier launches keep working unchanged.
//
// Publish Protocol:
//   - `dev_meta[0..1]` = `{n_tiles_a, total_rows}` (single tier) or `{n_tiles_a, n_tiles_b}` (two tiers).
//   - Two tiers also publish `ROUTE_ABI_TWO_TIER` as a third word (`dev_meta[2]`, `host_n_used[2]`, when
//     those tensors have a third element). A host that asked for two tiers checks it, so an ELF built
//     before the split (which would publish `total_rows` where `n_tiles_b` is expected) is caught.
//   - Host resets `*host_n_used_ptr = -1` before submitting the command chain; the kernel flushes all
//     HBM/SRAM tables (`cache_flush(0)`), writes the second count to `host_n_used[1]` (two tiers, or
//     `ROUTE_FLAG_HOST_WRITE_TOTAL`), then writes `host_n_used[0]` last and flushes.
//   - A negative first count reports a refused launch: `-2` invalid parameters or tensor shapes, `-3` a
//     tile or row table too small for the routed rows (nothing is silently dropped).
//
// Tensors (11 tensors, dim 0 fastest; tensors 8..10 are read only with `ROUTE_FLAG_TWO_TIER`):
//   0 topk_ids     INT32 [top_k, R]        Router global expert IDs
//   1 topk_w       FP32  [top_k, R]        Router weights (> 0.0f kept, +inf included; <= 0 / NaN skipped)
//   2 positions    INT32 [R]               Optional row validity mask (< 0 skipped; unread unless bit 0)
//   3 exp_meta     INT32 [4, T_a]          Per-tile table:
//                                            [0, t] = local_eid (ascending; -1 inactive tail)
//                                            [1, t] = row_start (flat offset, or t*cap in 2D mode)
//                                            [2, t] = row_cnt   (routed rows; 0 inactive tail)
//                                            [3, t] = row_end   (row_start + row_cnt; written if dim 0 >= 4)
//   4 slot_tok     INT32 [rows_cap]        Packed token IDs (flat when bit 2 == 0)
//                  or    [cap_a, T_a]      (2D fixed-cap when bit 2 == 1, tail padded -1)
//   5 slot_w       FP32  [rows_cap]        Packed routing weights (flat when bit 2 == 0)
//                  or    [cap_a, T_a]      (2D fixed-cap when bit 2 == 1, tail padded 0.0f)
//   6 host_n_used  INT32 [1], [2] or [3]   Host mailbox receiving the published counts (unread if bit 5)
//   7 dev_meta     INT32 [2] or [3]        On-device HBM/SRAM published counts (unread if bit 4)
//   8 exp_meta_b   INT32 [4, T_b]          Tier B per-tile table (same rows as tensor 3)
//   9 slot_tok_b   INT32 [cap_b, T_b]      Tier B token IDs (tail padded -1)
//  10 slot_w_b     FP32  [cap_b, T_b]      Tier B routing weights (tail padded 0.0f)
//
// SRFs (6 scalar arguments):
//   0 num_tokens   int   Active decode batch rows R (clamped to `topk_ids` dim 1)
//   1 top_k        int   Router picks per token (clamped to `topk_ids` dim 0)
//   2 n_local      int   Local expert count per rank (1..128; 96 on TP4, 48 on TP8)
//   3 rank         int   EP/TP rank in `[0, world - 1]`
//   4 world        int   EP/TP world size (>= 1)
//   5 flags        int   bit 0 (1):  ROUTE_FLAG_CHECK_POS        Check `positions[r] >= 0`
//                        bit 1 (2):  ROUTE_FLAG_STRIDED_EP       Strided `eid % world == rank, eid / world`
//                                                                (default 0 = contiguous `[rank*n_local ..)`)
//                        bit 2 (4):  ROUTE_FLAG_LAYOUT_2D        2D `[cap, T]` tiles instead of flat rows
//                        bit 3 (8):  ROUTE_FLAG_HOST_WRITE_TOTAL Also write `total_rows` to `host_n_used[1]`
//                        bit 4 (16): ROUTE_FLAG_SKIP_DEV_META    Do not write `dev_meta`
//                        bit 5 (32): ROUTE_FLAG_SKIP_HOST        Do not write `host_n_used`
//                        bit 6 (64): ROUTE_FLAG_TWO_TIER         Split tiers A/B (implies the 2D layout)
//
// Index Space / Grid Geometry:
//   `grid = {1, 1, 1}`, `box = {1, 1, 1}` (single TPC, 2 KiB SLM, 0 B VLM).
//
// Hardware Hygiene:
//   - `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 0 B VLM (0 spills), strict scalar-store
//     coherence + explicit `cache_flush(0)` before/after the `host_n_used` write.

#pragma clang fp contract(off)

#include "tpc_math_safe.h"

#define ROUTE_MAX_LOCAL             384
#define ROUTE_FLAG_CHECK_POS        (1 << 0)
#define ROUTE_FLAG_STRIDED_EP       (1 << 1)
#define ROUTE_FLAG_LAYOUT_2D        (1 << 2)
#define ROUTE_FLAG_HOST_WRITE_TOTAL (1 << 3)
#define ROUTE_FLAG_SKIP_DEV_META    (1 << 4)
#define ROUTE_FLAG_SKIP_HOST        (1 << 5)
#define ROUTE_FLAG_TWO_TIER         (1 << 6)
#define ROUTE_ABI_TWO_TIER          0x52543254 // Third published word of a two-tier launch
#define ROUTE_ERR_BAD_PARAMS        (-2)
#define ROUTE_ERR_TILE_OVERFLOW     (-3)
#define ROUTE_TILE_INACTIVE         (-1)
#define ROUTE_UNBOUNDED_CAP         0x7FFFFFFF

// 2,048 B static SLM (0 B VLM, 0 VLM spills), all indexed by local expert ID.
static __local__ int g_rr_cnt[ROUTE_MAX_LOCAL];  // Routed rows
static __local__ int g_rr_tile[ROUTE_MAX_LOCAL]; // First tile: >= 0 tier A, <= -2 tier B (`-(tile + 2)`), -1 inactive
static __local__ int g_rr_at[ROUTE_MAX_LOCAL];   // Tile being filled (2D) or flat row_start
static __local__ int g_rr_cur[ROUTE_MAX_LOCAL];  // Rows placed in the tile being filled

// log2(world) when `world` is a power of two, else -1.
static inline int rr_pow2_shift(const int world) {
  if ((world & (world - 1)) != 0) return -1;
  int v = world;
  int s = 0;
  while (v > 1) {
    v >>= 1;
    ++s;
  }
  return s;
}

static inline int rr_map_local_eid(const int eid,
                                   const int n_local,
                                   const int rank,
                                   const int world,
                                   const int strided,
                                   const int w_shift) {
  if (eid < 0) return -1;
  int l;
  if (!strided) {
    l = eid - rank * n_local;
  } else if (w_shift >= 0) {
    if ((eid & (world - 1)) != rank) return -1;
    l = eid >> w_shift;
  } else {
    int rem = eid;
    int q   = 0;
    #pragma clang loop unroll(disable)
    while (rem >= world) {
      rem -= world;
      ++q;
    }
    if (rem != rank) return -1;
    l = q;
  }
  return ((unsigned int)l < (unsigned int)n_local) ? l : -1;
}

// Local expert of router pick `(k, r)`, or -1 when the pick is off-rank or its weight is <= 0.0f or NaN.
static inline int rr_pick_local(tensor topk_ids,
                                tensor topk_w,
                                const int k,
                                const int r,
                                const int n_local,
                                const int rank,
                                const int world,
                                const int strided,
                                const int w_shift) {
  const int5 at = {k, r, 0, 0, 0};
  const int l   = rr_map_local_eid(s_i32_ld_g(gen_addr(at, topk_ids)), n_local, rank, world, strided, w_shift);
  if (l < 0) return -1;
  const unsigned int wu = (unsigned int)s_i32_ld_g(gen_addr(at, topk_w));
  return ((wu - 1u) >= 0x7F800000u) ? -1 : l;
}

static inline int rr_row_masked(tensor positions, const int r, const int check_pos) {
  return (check_pos && s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) ? 1 : 0;
}

static inline void rr_publish_counts(tensor dev_meta,
                                     tensor host_n_used,
                                     const int first,
                                     const int second,
                                     const int flags) {
  if (!(flags & ROUTE_FLAG_SKIP_DEV_META)) {
    const int dm_d0 = (int)get_dim_size(dev_meta, 0);
    if (dm_d0 >= 1) {
      s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, dev_meta), first);
    }
    if (dm_d0 >= 2) {
      s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, dev_meta), second);
    }
    if (dm_d0 >= 3 && (flags & ROUTE_FLAG_TWO_TIER)) {
      s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, dev_meta), ROUTE_ABI_TWO_TIER);
    }
  }
  // Drain all HBM/SRAM metadata + slot writes before notifying the host.
  cache_flush(0);
  if (!(flags & ROUTE_FLAG_SKIP_HOST)) {
    const int h_d0 = (int)get_dim_size(host_n_used, 0);
    if (h_d0 >= 3 && (flags & ROUTE_FLAG_TWO_TIER)) {
      s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, host_n_used), ROUTE_ABI_TWO_TIER);
    }
    if ((flags & (ROUTE_FLAG_HOST_WRITE_TOTAL | ROUTE_FLAG_TWO_TIER)) && h_d0 >= 2) {
      s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, host_n_used), second);
      cache_flush(0);
    }
    if (h_d0 >= 1) {
      s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, host_n_used), first);
      cache_flush(0);
    }
  }
}

// Pass 1: per-local-expert routed row histogram in SLM.
static inline void rr_histogram(tensor topk_ids,
                                tensor topk_w,
                                tensor positions,
                                const int r_eff,
                                const int k_eff,
                                const int n_local,
                                const int rank,
                                const int world,
                                const int strided,
                                const int w_shift,
                                const int check_pos) {
  #pragma clang loop unroll(disable)
  for (int l = 0; l < n_local; ++l) {
    g_rr_cnt[l] = 0;
  }
  #pragma clang loop unroll(disable)
  for (int r = 0; r < r_eff; ++r) {
    if (rr_row_masked(positions, r, check_pos)) continue;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < k_eff; ++k) {
      const int l = rr_pick_local(topk_ids, topk_w, k, r, n_local, rank, world, strided, w_shift);
      if (l >= 0) g_rr_cnt[l] = g_rr_cnt[l] + 1;
    }
  }
}

// Writes the `ceil(cnt / cap)` tile rows of local expert `l` starting at tile `first` (flat layouts use one
// tile at row `row0`). Returns the tiles used, or -1 when the table has fewer than that left.
static inline int rr_plan_tiles(tensor meta,
                                const int l,
                                const int cnt,
                                const int first,
                                const int cap,
                                const int lim,
                                const int row0,
                                const int layout_2d) {
  const int write_end = ((int)get_dim_size(meta, 0) >= 4) ? 1 : 0;
  int left = cnt;
  int tile = first;
  int row  = row0;
  #pragma clang loop unroll(disable)
  while (left > 0) {
    if (tile >= lim) return -1;
    const int n     = s_i32_min(left, cap);
    const int start = layout_2d ? tile * cap : row;
    s_i32_st_g(gen_addr((int5){0, tile, 0, 0, 0}, meta), l);
    s_i32_st_g(gen_addr((int5){1, tile, 0, 0, 0}, meta), start);
    s_i32_st_g(gen_addr((int5){2, tile, 0, 0, 0}, meta), n);
    if (write_end) {
      s_i32_st_g(gen_addr((int5){3, tile, 0, 0, 0}, meta), start + n);
    }
    left -= n;
    row  += n;
    ++tile;
  }
  return tile - first;
}

// Marks the inactive tile tail `[n_used .. lim)` of one tier.
static inline void rr_pad_meta_tail(tensor meta, const int n_used, const int lim, const int rows) {
  const int write_end = ((int)get_dim_size(meta, 0) >= 4) ? 1 : 0;
  #pragma clang loop unroll(disable)
  for (int t = n_used; t < lim; ++t) {
    s_i32_st_g(gen_addr((int5){0, t, 0, 0, 0}, meta), ROUTE_TILE_INACTIVE);
    s_i32_st_g(gen_addr((int5){1, t, 0, 0, 0}, meta), rows);
    s_i32_st_g(gen_addr((int5){2, t, 0, 0, 0}, meta), 0);
    if (write_end) {
      s_i32_st_g(gen_addr((int5){3, t, 0, 0, 0}, meta), rows);
    }
  }
}

// Appends `(token r, weight bits wu)` to the tile local expert `l` is filling, moving on to its next tile when full.
static inline void rr_place(tensor slot_tok,
                            tensor slot_w,
                            const int l,
                            const int cap,
                            const int layout_2d,
                            const int r,
                            const int wu) {
  int p = g_rr_cur[l];
  if (p >= cap) {
    g_rr_at[l] = g_rr_at[l] + 1;
    p          = 0;
  }
  g_rr_cur[l] = p + 1;
  const int  at  = g_rr_at[l];
  const int5 dst = layout_2d ? (int5){p, at, 0, 0, 0} : (int5){at + p, 0, 0, 0, 0};
  s_i32_st_g(gen_addr(dst, slot_tok), r);
  s_i32_st_g(gen_addr(dst, slot_w), wu);
}

// Pads rows `[used .. cap)` of one 2D tile with token -1 / weight 0.0f.
static inline void rr_pad_tile(tensor slot_tok, tensor slot_w, const int tile, const int used, const int cap) {
  #pragma clang loop unroll(disable)
  for (int p = used; p < cap; ++p) {
    const int5 dst = {p, tile, 0, 0, 0};
    s_i32_st_g(gen_addr(dst, slot_tok), -1);
    s_f32_st_g(gen_addr(dst, slot_w), 0.0f);
  }
}

void main(tensor topk_ids,
          tensor topk_w,
          tensor positions,
          tensor exp_meta,
          tensor slot_tok,
          tensor slot_w,
          tensor host_n_used,
          tensor dev_meta,
          tensor exp_meta_b,
          tensor slot_tok_b,
          tensor slot_w_b,
          int num_tokens,
          int top_k,
          int n_local,
          int rank,
          int world,
          int flags) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0 || beg[1] != 0 || beg[2] != 0) return;

  const int two_tier  = (flags & ROUTE_FLAG_TWO_TIER) ? 1 : 0;
  const int layout_2d = (two_tier || (flags & ROUTE_FLAG_LAYOUT_2D)) ? 1 : 0;
  const int check_pos = (flags & ROUTE_FLAG_CHECK_POS) ? 1 : 0;
  const int strided   = (flags & ROUTE_FLAG_STRIDED_EP) ? 1 : 0;

  // Tier A geometry: `rows_cap` rows per tile (2D) or in total (flat), `lim_a` tiles.
  const int rows_cap = s_i32_min((int)get_dim_size(slot_tok, 0), (int)get_dim_size(slot_w, 0));
  const int cap_a    = layout_2d ? rows_cap : ROUTE_UNBOUNDED_CAP;
  int       lim_a    = (int)get_dim_size(exp_meta, 1);
  if (layout_2d) {
    lim_a = s_i32_min(lim_a, s_i32_min((int)get_dim_size(slot_tok, 1), (int)get_dim_size(slot_w, 1)));
  }
  int bad = (world <= 0 || rank < 0 || rank >= world || n_local <= 0 || n_local > ROUTE_MAX_LOCAL) ? 1 : 0;
  if ((int)get_dim_size(exp_meta, 0) < 3 || lim_a <= 0 || rows_cap <= 0) bad = 1;

  // Tier B geometry (two tiers only; its tensors stay untouched otherwise).
  int cap_b = 0;
  int lim_b = 0;
  if (two_tier) {
    cap_b = s_i32_min((int)get_dim_size(slot_tok_b, 0), (int)get_dim_size(slot_w_b, 0));
    lim_b = s_i32_min((int)get_dim_size(exp_meta_b, 1),
                      s_i32_min((int)get_dim_size(slot_tok_b, 1), (int)get_dim_size(slot_w_b, 1)));
    if ((int)get_dim_size(exp_meta_b, 0) < 3 || lim_b <= 0 || cap_b <= cap_a) bad = 1;
  }
  if (bad) {
    rr_publish_counts(dev_meta, host_n_used, ROUTE_ERR_BAD_PARAMS, 0, flags);
    return;
  }

  const int k_eff   = s_i32_min(top_k, s_i32_min((int)get_dim_size(topk_ids, 0), (int)get_dim_size(topk_w, 0)));
  const int r_eff   = s_i32_min(num_tokens, s_i32_min((int)get_dim_size(topk_ids, 1), (int)get_dim_size(topk_w, 1)));
  const int w_shift = rr_pow2_shift(world);

  rr_histogram(topk_ids, topk_w, positions, r_eff, k_eff, n_local, rank, world, strided, w_shift, check_pos);

  // Pass 2: plan tiles in ascending local_eid order (tier B takes every expert that overflows one tier A tile).
  int n_a      = 0;
  int n_b      = 0;
  int rows_a   = 0;
  int rows_b   = 0;
  int overflow = 0;
  #pragma clang loop unroll(disable)
  for (int l = 0; l < n_local; ++l) {
    const int c = g_rr_cnt[l];
    g_rr_cur[l]  = 0;
    g_rr_tile[l] = ROUTE_TILE_INACTIVE;
    if (c <= 0) continue;
    const int to_b = (two_tier && c > cap_a) ? 1 : 0;
    int used;
    if (to_b) {
      used = rr_plan_tiles(exp_meta_b, l, c, n_b, cap_b, lim_b, 0, 1);
    } else if (!layout_2d && rows_a + c > rows_cap) {
      used = -1;
    } else {
      used = rr_plan_tiles(exp_meta, l, c, n_a, cap_a, lim_a, rows_a, layout_2d);
    }
    if (used < 0) {
      overflow = 1;
      break;
    }
    g_rr_tile[l] = to_b ? -(n_b + 2) : n_a;
    g_rr_at[l]   = to_b ? n_b : (layout_2d ? n_a : rows_a);
    n_a          = to_b ? n_a : (n_a + used);
    n_b          = to_b ? (n_b + used) : n_b;
    rows_a       = to_b ? rows_a : (rows_a + c);
    rows_b       = to_b ? (rows_b + c) : rows_b;
  }
  if (overflow) {
    rr_publish_counts(dev_meta, host_n_used, ROUTE_ERR_TILE_OVERFLOW, 0, flags);
    return;
  }
  rr_pad_meta_tail(exp_meta, n_a, lim_a, rows_a);
  if (two_tier) {
    rr_pad_meta_tail(exp_meta_b, n_b, lim_b, rows_b);
  }

  // Pass 3: scatter (token_id, weight) in ascending token order into the planned tiles.
  #pragma clang loop unroll(disable)
  for (int r = 0; r < r_eff; ++r) {
    if (rr_row_masked(positions, r, check_pos)) continue;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < k_eff; ++k) {
      const int l = rr_pick_local(topk_ids, topk_w, k, r, n_local, rank, world, strided, w_shift);
      if (l < 0) continue;
      const int wu = s_i32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, topk_w));
      if (g_rr_tile[l] <= -2) {
        rr_place(slot_tok_b, slot_w_b, l, cap_b, 1, r, wu);
      } else {
        rr_place(slot_tok, slot_w, l, cap_a, layout_2d, r, wu);
      }
    }
  }

  // Pass 4: pad the tail of every expert's last 2D tile (its earlier tiles are full by construction).
  #pragma clang loop unroll(disable)
  for (int l = 0; layout_2d && l < n_local; ++l) {
    if (g_rr_tile[l] == ROUTE_TILE_INACTIVE) continue;
    if (g_rr_tile[l] <= -2) {
      rr_pad_tile(slot_tok_b, slot_w_b, g_rr_at[l], g_rr_cur[l], cap_b);
    } else {
      rr_pad_tile(slot_tok, slot_w, g_rr_at[l], g_rr_cur[l], cap_a);
    }
  }

  // Pass 5: drain HBM/SRAM stores and publish the tile counts.
  rr_publish_counts(dev_meta, host_n_used, n_a, two_tier ? n_b : rows_a, flags);
}
