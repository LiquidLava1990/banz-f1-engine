// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Gaudi 2 TPC-C DSA decode prep kernel (GLM-5.3 batched sparse decode, Wave-30 v1.9).
//
// Two modes selected by SRF 0, one row (sequence) per index-space step on dim 0 (grid {B}):
//
//   mode 0 (SRF0 == 0): indexer weight scale + per-row limits.
//     Tensor 0 in_w          FP32  [32, B]   indexer weights (raw MME output)
//     Tensor 1 lens          INT32 [B]       per-row KV length sl
//     Tensor 2 out_w         BF16  [32, B]   bf16(x * 1/64), RNE, bit-exact to the host
//                                            f32_to_bf16_rne(x * 0.015625f) (NaN -> 0x7FC0)
//     Tensor 3 out_lim       INT32 [B]       nf = sl >> 2
//     Tensor 4 out_tile_lims INT32 [B, n_tiles_max] or flat [n_tiles_max * B]
//                                            flat[ti * B + b] = clamp(nf - ti * tile_n, 0, tile_n)
//     SRF 1 n_tiles_max, SRF 2 tile_n (2048)
//
//   mode 1 (SRF0 == 1): pool-to-token expansion (closed form of build_dsa_sparse_token_indices
//                       for kpool = 4, always_select_tail = true, strictly ascending topk input).
//     Tensor 0 in_tk         INT32 [top_k_pools, B]  ascending unique pool ids (topk kernel output)
//     Tensor 1 lens          INT32 [B]
//     Tensor 2 out_sparse    INT32 [out_width, B]
//     Tensors 3, 4           unused (bind any valid descriptor)
//     SRF 1 out_width (2176), SRF 2 top_k_pools (512)
//     nf <= top_k_pools: out[j] = j < sl ? j : -1 (newest tail kept if sl > out_width)
//     nf >  top_k_pools: out[j] = 4 * tk[j >> 2] + (j & 3) for the pool tokens, then the
//                        incomplete tail tokens 4 * nf .. sl - 1, then -1 up to out_width.
//
// The scale is pure integer (no FP multiply), so TPC FTZ / denormal mode cannot change any bit.
// Scalar SPU only: zero SFU LUTs, zero global constant data (zero relocations).
// Uses a small intrinsic subset (gen_addr, s_i32_ld_g, s_i32_st_g, s_i16_st_g, get_dim_size,
// get_index_space_offset/size, cache_flush) so the CPU unit test can compile this file directly.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -c dsa_decode_prep_bf16.c

static inline int prep_imin(int a, int b) { return a < b ? a : b; }
static inline int prep_imax(int a, int b) { return a > b ? a : b; }

static inline int5 prep_coord(int x, int y) {
  int5 c = {x, y, 0, 0, 0};
  return c;
}

// Exact round-to-nearest-even right shift of a 24-bit significand by 1..31 bits.
static inline unsigned int prep_rne_shift(unsigned int sig, unsigned int sh) {
  const unsigned int q    = sig >> sh;
  const unsigned int rem  = sig & ((1u << sh) - 1u);
  const unsigned int half_bit = 1u << (sh - 1u);
  if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
    return q + 1u;
  }
  return q;
}

// FP32 bits of (x * 2^-6) with IEEE RNE and full subnormal support, pure integer.
static inline unsigned int prep_f32_scale64_bits(unsigned int u) {
  const unsigned int sign = u & 0x80000000u;
  const unsigned int expo = (u >> 23) & 0xFFu;
  const unsigned int mant = u & 0x007FFFFFu;
  if (expo == 0xFFu || expo > 6u) {
    // Inf/NaN pass through; normal results only lose 6 from the exponent (exact).
    return expo == 0xFFu ? u : u - (6u << 23);
  }
  // Result is subnormal (or rounds up to the smallest normal, which q == 0x800000 encodes).
  const unsigned int sig = (expo == 0u) ? mant : (mant | 0x00800000u);
  const unsigned int sh  = (expo == 0u) ? 6u : (7u - expo);
  return sign | prep_rne_shift(sig, sh);
}

// Mirrors f32_to_bf16_rne(x * 0.015625f) bit for bit across all 2^32 inputs.
static inline unsigned int prep_scale64_bf16_bits(unsigned int u) {
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return 0x7FC0u;
  }
  const unsigned int p   = prep_f32_scale64_bits(u);
  const unsigned int lsb = (p >> 16) & 1u;
  return ((p + 0x7FFFu + lsb) >> 16) & 0xFFFFu;
}

static inline int prep_row_nf(tensor lens, int row) {
  const int sl = s_i32_ld_g(gen_addr(prep_coord(row, 0), lens));
  return prep_imax(sl, 0) >> 2;
}

static inline void prep_store_tile_lims(tensor out_tile_lims, int row, int n_rows, int nf,
                                        int n_tiles, int tile_n) {
  const int d0 = get_dim_size(out_tile_lims, 0);
  const int d1 = get_dim_size(out_tile_lims, 1);
  // [B, n_tiles] when dim 0 == B, else flat [n_tiles * B]; both address ti * B + b (no division).
  const int is_2d = (d0 == n_rows) ? 1 : 0;
  for (int ti = 0; ti < n_tiles; ++ti) {
    const int flat = ti * n_rows + row;
    if (is_2d ? (ti >= d1) : (flat >= d0)) {
      break;
    }
    const int lim = prep_imin(prep_imax(nf - ti * tile_n, 0), tile_n);
    const int5 c = is_2d ? prep_coord(row, ti) : prep_coord(flat, 0);
    s_i32_st_g(gen_addr(c, out_tile_lims), lim);
  }
}

static inline void run_wscale_lims(tensor in_w, tensor lens, tensor out_w, tensor out_lim,
                                   tensor out_tile_lims, int n_tiles, int tile_n) {
  const int n_rows = get_dim_size(lens, 0);
  const int rows = prep_imin(prep_imin(n_rows, get_dim_size(in_w, 1)),
                             prep_imin(get_dim_size(out_w, 1), get_dim_size(out_lim, 0)));
  const int width = prep_imin(get_dim_size(in_w, 0), get_dim_size(out_w, 0));
  const int5 begin = get_index_space_offset();
  const int5 size  = get_index_space_size();
  const int r_end  = prep_imin(begin[0] + size[0], rows);
  for (int row = begin[0]; row < r_end; ++row) {
    for (int k = 0; k < width; ++k) {
      const unsigned int u = (unsigned int)s_i32_ld_g(gen_addr(prep_coord(k, row), in_w));
      s_i16_st_g(gen_addr(prep_coord(k, row), out_w), (short)prep_scale64_bf16_bits(u));
    }
    const int nf = prep_row_nf(lens, row);
    s_i32_st_g(gen_addr(prep_coord(row, 0), out_lim), nf);
    if (tile_n > 0) {
      prep_store_tile_lims(out_tile_lims, row, n_rows, nf, n_tiles, tile_n);
    }
  }
  cache_flush(0);
}

static inline int prep_fill_seq(tensor out_sparse, int row, int from, int to, int first_tok) {
  int w = from;
  for (int t = first_tok; w < to; ++t, ++w) {
    s_i32_st_g(gen_addr(prep_coord(w, row), out_sparse), t);
  }
  return w;
}

static inline void prep_fill_neg(tensor out_sparse, int row, int from, int out_width) {
  for (int w = from; w < out_width; ++w) {
    s_i32_st_g(gen_addr(prep_coord(w, row), out_sparse), -1);
  }
}

// nf <= top_k_pools: dense [0, sl), keeping the newest tail tokens if sl exceeds out_width.
static inline void prep_expand_dense(tensor out_sparse, int row, int sl, int tail, int out_width) {
  if (sl <= out_width) {
    const int w = prep_fill_seq(out_sparse, row, 0, sl, 0);
    prep_fill_neg(out_sparse, row, w, out_width);
    return;
  }
  const int keep_tail = prep_imin(tail, out_width);
  const int keep_head = out_width - keep_tail;
  const int w = prep_fill_seq(out_sparse, row, 0, keep_head, 0);
  prep_fill_seq(out_sparse, row, w, out_width, sl - keep_tail);
}

// nf > top_k_pools: 4 tokens per selected pool (4x unrolled), then tail, then -1.
static inline void prep_expand_pools(tensor in_tk, tensor out_sparse, int row, int sl, int tail,
                                     int top_k_pools, int out_width) {
  const int pool_toks = prep_imin(4 * top_k_pools, prep_imax(out_width - tail, 0));
  const int n_full = pool_toks >> 2;
  int w = 0;
  for (int i = 0; i < n_full; ++i, w += 4) {
    const int base = s_i32_ld_g(gen_addr(prep_coord(i, row), in_tk)) * 4;
    s_i32_st_g(gen_addr(prep_coord(w + 0, row), out_sparse), base + 0);
    s_i32_st_g(gen_addr(prep_coord(w + 1, row), out_sparse), base + 1);
    s_i32_st_g(gen_addr(prep_coord(w + 2, row), out_sparse), base + 2);
    s_i32_st_g(gen_addr(prep_coord(w + 3, row), out_sparse), base + 3);
  }
  if (w < pool_toks) {
    const int base = s_i32_ld_g(gen_addr(prep_coord(n_full, row), in_tk)) * 4;
    w = prep_fill_seq(out_sparse, row, w, pool_toks, base);
  }
  w = prep_fill_seq(out_sparse, row, w, prep_imin(w + tail, out_width), sl - tail);
  prep_fill_neg(out_sparse, row, w, out_width);
}

static inline void run_expand(tensor in_tk, tensor lens, tensor out_sparse, int out_width,
                              int top_k_pools) {
  out_width = prep_imin(out_width, get_dim_size(out_sparse, 0));
  top_k_pools = prep_imin(top_k_pools, get_dim_size(in_tk, 0));
  if (out_width <= 0 || top_k_pools <= 0) {
    return;
  }
  const int rows = prep_imin(get_dim_size(lens, 0),
                             prep_imin(get_dim_size(in_tk, 1), get_dim_size(out_sparse, 1)));
  const int5 begin = get_index_space_offset();
  const int5 size  = get_index_space_size();
  const int r_end  = prep_imin(begin[0] + size[0], rows);
  for (int row = begin[0]; row < r_end; ++row) {
    const int sl   = prep_imax(s_i32_ld_g(gen_addr(prep_coord(row, 0), lens)), 0);
    const int nf   = sl >> 2;
    const int tail = sl - (nf << 2);
    if (nf <= top_k_pools) {
      prep_expand_dense(out_sparse, row, sl, tail, out_width);
    } else {
      prep_expand_pools(in_tk, out_sparse, row, sl, tail, top_k_pools, out_width);
    }
  }
  cache_flush(0);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          int exec_mode, int srf1, int srf2) {
  if (exec_mode == 0) {
    run_wscale_lims(t0, t1, t2, t3, t4, srf1, srf2);
  } else {
    run_expand(t0, t1, t2, srf1, srf2);
  }
}
