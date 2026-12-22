// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 1214 KV write (model.py Attention._window_kv window ring, Attention._compress_kv
// compressed rows) for BF16 rows in B12's view names and index rules. Pure data movement: every written value is its
// source value's 16 bit pattern (no conversion, no rounding), so B12 adds only a 4-bit mode later. Row r of the launch
// is token p = positions[r] (below 0: a padding row, untouched).
//   mode 0, window ring (win_cache): dst row p % B of chat slot row_slots[r]. B = dst size[1], the ring rows of the
//     view (128 dense, 144 B12), never the window; N = dst size[3] chat slots; a slot outside 0 .. N - 1 is untouched.
//   mode 1, compressed rows (k_cache): only a row whose group completes, (p + 1) % ratio == 0, writes. Its compressed
//     row ci = p / ratio lands in block block_tables[ci / B][r] at row ci % B (B = 128 / ratio rows: blocks of 128
//     tokens; N = dst size[3] blocks). A table entry below 0 or from N on, or ci / B past the table, is untouched.
// Rows of one sequence in one launch (a prefill chunk, MTP drafts) hold consecutive positions in consecutive rows, and
// members run in no fixed order, so a ring row written twice in one launch goes to the newest token: row r skips its
// write when row r + B holds position p + B of the same slot (a chunk longer than the ring lands only its last B rows,
// as model.py's prefill keeps kv[:, -win:]). Compressed rows of distinct positions never share a destination. The
// kernel reads no row it writes.
//
// Tensors (dim 0 fastest):
//   0 src           BF16 [W, R]           the step's rows (mode 0: the layer's kv; mode 1: the pooled latent rows)
//   1 positions     I32  [R]              each row's token position
//   2 row_slots     I32  [R]              each row's chat slot (mode 0; B12's kv_slots[seq] per row)
//   3 block_tables  I32  [max_blocks, R]  each row's block table, -1 padded (mode 1)
//   4 dst           BF16 [W, B, 1, N]     win_cache (mode 0) or k_cache (mode 1), any dim 3 stride
// SRFs: mode (0 or 1) and ratio (mode 1: 1 to 8; mode 0 ignores it). A launch with W % 128 != 0, dst size[0] != W,
// dst size[2] != 1, an empty dst, positions shorter than R, row_slots (mode 0) or block_tables rows (mode 1) fewer than
// R, or a bad mode or ratio writes nothing (the binder refuses it). Index space {W / 128, R}: a member finds each row's
// destination once and copies the row's 128-value chunks of its box.

#define KW_DIM(t, i) ((int)get_dim_size(t, i))

// The I32 element {a, b} of t.
static inline int kw_i32(tensor t, int a, int b) {
  return s_i32_ld_g(gen_addr((int5){a, b, 0, 0, 0}, t));
}

// 1 when launch row `row` holds position q of chat slot `slot`.
static inline int kw_holds(tensor positions, tensor row_slots, int row, int rows, int q, int slot) {
  if (row >= rows) return 0;
  return (int)(kw_i32(positions, row, 0) == q) & (int)(kw_i32(row_slots, row, 0) == slot);
}

static inline int kw_ctz_pow2(int v) {
  int s = 0;
  while (v > 1) { v >>= 1; ++s; }
  return s;
}

// Mode 0: where row `row` lands in its slot's ring, {0, p % B, 0, slot, 0}; at[3] = -1 leaves the row untouched.
static inline int5 kw_ring_at(tensor positions, tensor row_slots, int row, int rows, int ring, int ring_pow2,
                              int n_slots) {
  int5      at   = {0, 0, 0, -1, 0};
  const int p    = kw_i32(positions, row, 0);
  const int slot = kw_i32(row_slots, row, 0);
  if (p < 0 || slot < 0 || slot >= n_slots) return at;
  if (kw_holds(positions, row_slots, row + ring, rows, p + ring, slot)) return at;
  at[1] = ring_pow2 ? (p & (ring - 1)) : (p % ring);
  at[3] = slot;
  return at;
}

// Mode 1: where row `row`'s compressed row lands, {0, ci % B, 0, block, 0}; at[3] = -1 leaves the row untouched.
static inline int5 kw_block_at(tensor positions, tensor block_tables, int row, int ratio, int ratio_pow2,
                               int ratio_sh, int per, int per_pow2, int per_sh, int max_blocks, int n_blocks) {
  int5      at  = {0, 0, 0, -1, 0};
  const int p   = kw_i32(positions, row, 0);
  if (p < 0) return at;
  const int rem = ratio_pow2 ? (p & (ratio - 1)) : (p % ratio);
  if (rem != ratio - 1) return at;
  const int ci    = ratio_pow2 ? (p >> ratio_sh) : (p / ratio);
  const int entry = per_pow2 ? (ci >> per_sh) : (ci / per);
  if (entry >= max_blocks) return at;
  const int block = kw_i32(block_tables, entry, row);
  if (block < 0 || block >= n_blocks) return at;
  at[1] = per_pow2 ? (ci & (per - 1)) : (ci % per);
  at[3] = block;
  return at;
}

// Copies the 128-value chunks c_begin .. c_end - 1 of src row `row` to dst at `to`, bit for bit (4-vec pipelined).
static inline void kw_copy_row(tensor src, tensor dst, int row, int5 to, int c_begin, int c_end) {
  int c = c_begin;
  for (; c + 4 <= c_end; c += 4) {
    const int x0 = c << 7;
    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){x0,       row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){x0 + 128, row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){x0 + 256, row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){x0 + 384, row, 0, 0, 0}, src, SW_L0CS);
    to[0] = x0;       v_bf16_st_tnsr(to, dst, v0);
    to[0] = x0 + 128; v_bf16_st_tnsr(to, dst, v1);
    to[0] = x0 + 256; v_bf16_st_tnsr(to, dst, v2);
    to[0] = x0 + 384; v_bf16_st_tnsr(to, dst, v3);
  }
  int5 from = {0, row, 0, 0, 0};
  for (; c < c_end; ++c) {
    from[0] = c << 7;
    to[0]   = c << 7;
    v_bf16_st_tnsr(to, dst, v_bf16_ld_tnsr_b(from, src, SW_L0CS));
  }
}

// 1 when the launch's shapes, mode or ratio disagree (it then writes nothing).
static inline int kw_bad(tensor src, tensor positions, tensor row_slots, tensor block_tables, tensor dst, int mode,
                         int ratio) {
  const int w     = KW_DIM(src, 0);
  const int r     = KW_DIM(src, 1);
  const int shape = (int)(w <= 0) + (int)((w & 127) != 0) + (int)(KW_DIM(positions, 0) < r) +
                    (int)(KW_DIM(dst, 0) != w) + (int)(KW_DIM(dst, 1) < 1) + (int)(KW_DIM(dst, 2) != 1) +
                    (int)(KW_DIM(dst, 3) < 1);
  const int ring  = (int)(mode == 0) & (int)(KW_DIM(row_slots, 0) < r);
  const int comp  = (int)(mode == 1) & ((int)(ratio < 1) | (int)(ratio > 8) | (int)(KW_DIM(block_tables, 0) < 1) |
                                       (int)(KW_DIM(block_tables, 1) < r));
  return shape + ring + comp + (int)((unsigned)mode > 1u) != 0;
}

#ifdef KW_FP4
// Mode 1 into FP4 pages (banz_dsv41_kv_fp4.h): src 512 wide holds latent rows, 128 wide index keys. The member that
// starts at chunk 0 packs its whole rows; any other has nothing to do (the binder gives one member a row).
static inline void kw_write_fp4(tensor src, tensor positions, tensor block_tables, tensor dst, int ratio) {
  const int w     = KW_DIM(src, 0);
  const int r     = KW_DIM(src, 1);
  const int per   = w == 512 ? kvq_latent_rows(dst) : (w == 128 ? kvq_key_rows(dst) : 0);
  const int bad   = (int)(per < 1) + (int)(per * ratio != 128) + (int)(KW_DIM(positions, 0) < r) +
                    (int)(KW_DIM(block_tables, 0) < 1) + (int)(KW_DIM(block_tables, 1) < r) +
                    (int)(KW_DIM(dst, 2) != 1);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int  r_end = s_i32_min(end[1], r);
  if (bad != 0 || begin[0] != 0 || begin[1] >= r_end) return;
  const int ratio_sh = kw_ctz_pow2(ratio), per_sh = kw_ctz_pow2(per);
  const int max_blk = KW_DIM(block_tables, 0), n_blk = KW_DIM(dst, 3);
#pragma clang loop unroll(disable)
  for (int row = begin[1]; row < r_end; ++row) {
    const int5 to = kw_block_at(positions, block_tables, row, ratio, 1, ratio_sh, per, 1, per_sh, max_blk, n_blk);
    if (to[3] < 0) continue;
    if (w == 512) {
      kvq_st_latent(src, row, dst, to[1], to[3], per);
    } else {
      kvq_st_key(src, row, dst, to[1], to[3], per);
    }
  }
}
#endif

void main(tensor src, tensor positions, tensor row_slots, tensor block_tables, tensor dst, int mode, int ratio) {
#ifdef KW_FP4
  if (mode == 1) {
    kw_write_fp4(src, positions, block_tables, dst, ratio);
    return;
  }
#endif
  if (kw_bad(src, positions, row_slots, block_tables, dst, mode, ratio)) return;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int  rows  = KW_DIM(src, 1);
  const int  c_end = s_i32_min(end[0], KW_DIM(src, 0) >> 7);
  const int  r_end = s_i32_min(end[1], rows);
  const int  d1    = KW_DIM(dst, 1);
  const int  d3    = KW_DIM(dst, 3);
  const int  d1_p2 = (d1 > 0) && ((d1 & (d1 - 1)) == 0);
  if (mode == 0) {
    #pragma clang loop unroll(disable)
    for (int row = begin[1]; row < r_end; ++row) {
      const int5 to = kw_ring_at(positions, row_slots, row, rows, d1, d1_p2, d3);
      if (to[3] >= 0) kw_copy_row(src, dst, row, to, begin[0], c_end);
    }
  } else {
    const int ratio_p2 = (ratio > 0) && ((ratio & (ratio - 1)) == 0);
    const int ratio_sh = ratio_p2 ? kw_ctz_pow2(ratio) : 0;
    const int d1_sh    = d1_p2 ? kw_ctz_pow2(d1) : 0;
    const int max_blk  = KW_DIM(block_tables, 0);
    #pragma clang loop unroll(disable)
    for (int row = begin[1]; row < r_end; ++row) {
      const int5 to = kw_block_at(positions, block_tables, row, ratio, ratio_p2, ratio_sh, d1, d1_p2, d1_sh, max_blk, d3);
      if (to[3] >= 0) kw_copy_row(src, dst, row, to, begin[0], c_end);
    }
  }
}
