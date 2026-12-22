// SPDX-License-Identifier: Apache-2.0
// On-Device Paged/Window KV Key-List & Bitmask Builder for DeepSeek V4.1 Direct Decode MME Attention
// (`kernels/src/banz_dsv4_dd_kv_keylist.c`).
//
// Replaces CPU key-list building, D2H sparse-index copies, and 3-buffer H2D uploads with a single
// on-device TPC launch that feeds `banz_dsv4_kv_gather_bf16` and `banz_mme_dsa_softmax_bf16`
// directly inside an unbroken Direct-SCAL chain.
//
// Grid Geometry:
//   `grid = {R, 1, 1}`, 1 row per grid item (up to 24 TPC cores).
//   Every row writes disjoint `out_pb [K, R]` and `out_sl [K, R]` (K % 128 == 0 => multiple of 512 B)
//   and scalar word-masked `out_mask [K / 32, R]` followed by `cache_flush(0)`.
//
// Tensors (7 tensors, dim 0 fastest):
//   0 row_slots    I32 [R]              Active chat slot per query row (for win_cache ring)
//   1 seq_meta     I32 [4, R]           [0]=kv_len, [1]=q_pos (<0 inactive), [2]=unused, [3]=sparse_count
//   2 sparse_list  I32 [list_width, R]  On-device sparse key indices from idx_emit (unread in mode 0)
//   3 block_table  I32 [max_blocks, R]  Per-row logical-block -> physical-block page table
//   4 out_pb       I32 [K_keys, R]      Output block IDs (>=0 paged block, <0 window ring ~slot, 0 pad)
//   5 out_sl       I32 [K_keys, R]      Output slot-in-block / ring row (>=0 live, -1 masked/zero row)
//   6 out_mask     U32 [K_keys / 32, R] Output 1-bit-per-key mask words for banz_mme_dsa_softmax_bf16
//
// SRFs (8 scalar arguments):
//   0 rows             int  Batch row count R (> 0)
//   1 k_keys           int  Padded keys per row K (multiple of 128, 128..8192, e.g. 256 or 640)
//   2 mode             int  0 = dense/short-context (0..kv_len-1), 1 = sparse (window + sparse_list)
//   3 win_size         int  Split window size W (e.g. 128; 0 = pure paged KV pool)
//   4 ring_rows        int  win_cache dim1 (ring height >= W, e.g. 128 or 136)
//   5 ring_slots       int  win_cache dim3 (valid chat slot bound, 0 <= slot < ring_slots)
//   6 block_tokens     int  k_cache dim1 (tokens per compressed KV page; 0 disables compressed pool)
//   7 num_cache_blocks int  k_cache dim3 (valid physical block bound, 0 <= phys < num_cache_blocks)
//
// Hardware Hygiene:
//   Scalar SPU only: < 16 KiB .text, 0 B .rodata, 0 B VLM (0 spills), 0 SFU LUTs (.tpc_metadata[4]==0),
//   0 SW_L0CS on stores, explicit `cache_invalidate(SW_D | SW_RST_D_PREF)` + `cache_flush(0)`.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c banz_dsv4_dd_kv_keylist.c -o banz_dsv4_dd_kv_keylist.o

#define KVKL_MODE_DENSE   0
#define KVKL_MODE_SPARSE  1
#define KVKL_KEY_STEP     128
#define KVKL_MAX_KEYS     8192

#if defined(__clang__)
#define KVKL_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define KVKL_NO_UNROLL
#endif

static inline int kvkl_imin(int a, int b) { return a < b ? a : b; }
static inline int kvkl_imax(int a, int b) { return a > b ? a : b; }

static inline int5 kvkl_c2(int d0, int d1) {
  int5 c = {d0, d1, 0, 0, 0};
  return c;
}

static inline int kvkl_pow2_shift(int v) {
#ifdef __TPC__
  return (int)s_u32_find_first((unsigned int)v, SW_FIND_ONE | SW_LSB);
#else
  int s = 0;
  unsigned int u = (unsigned int)v;
  while (u > 1u) {
    u >>= 1u;
    ++s;
  }
  return s;
#endif
}

static inline unsigned int kvkl_low_mask(int n) {
  if (n >= 32) return 0xFFFFFFFFu;
  if (n <= 0) return 0u;
  return (1u << (unsigned int)n) - 1u;
}

void main(tensor row_slots,
          tensor seq_meta,
          tensor sparse_list,
          tensor block_table,
          tensor out_pb,
          tensor out_sl,
          tensor out_mask,
          int rows,
          int k_keys,
          int mode,
          int win_size,
          int ring_rows,
          int ring_slots,
          int block_tokens,
          int num_cache_blocks) {
  if (rows <= 0 || k_keys < KVKL_KEY_STEP || (k_keys & (KVKL_KEY_STEP - 1)) != 0 || k_keys > KVKL_MAX_KEYS) {
    return;
  }
  if (mode != KVKL_MODE_DENSE && mode != KVKL_MODE_SPARSE) {
    return;
  }

  const int mask_words = k_keys >> 5;
  if ((int)get_dim_size(seq_meta, 0) < 4 || (int)get_dim_size(out_pb, 0) < k_keys ||
      (int)get_dim_size(out_sl, 0) < k_keys || (int)get_dim_size(out_mask, 0) < mask_words) {
    return;
  }

  int r_lim = rows;
  r_lim = kvkl_imin(r_lim, (int)get_dim_size(row_slots, 0));
  r_lim = kvkl_imin(r_lim, (int)get_dim_size(seq_meta, 1));
  r_lim = kvkl_imin(r_lim, (int)get_dim_size(out_pb, 1));
  r_lim = kvkl_imin(r_lim, (int)get_dim_size(out_sl, 1));
  r_lim = kvkl_imin(r_lim, (int)get_dim_size(out_mask, 1));
  if (r_lim <= 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = kvkl_imax(beg[0], 0);
  const int r_end = kvkl_imin(end[0], r_lim);
  if (r_beg >= r_end) return;

#ifdef __TPC__
  cache_invalidate(SW_D | SW_RST_D_PREF);
#endif

  const int w_eff      = (win_size > 0) ? win_size : 0;
  const int w_is_pow2  = (w_eff > 0 && (w_eff & (w_eff - 1)) == 0) ? 1 : 0;
  const int rr_is_pow2 = (ring_rows > 0 && (ring_rows & (ring_rows - 1)) == 0) ? 1 : 0;
  const int bt_is_pow2 = (block_tokens > 0 && (block_tokens & (block_tokens - 1)) == 0) ? 1 : 0;
  const int bt_shift   = bt_is_pow2 ? kvkl_pow2_shift(block_tokens) : 0;
  const int bt_mask    = block_tokens - 1;

  const int max_blocks = (int)get_dim_size(block_table, 0);
  const int bt_rows    = (int)get_dim_size(block_table, 1);
  const int list_width = (mode == KVKL_MODE_SPARSE) ? (int)get_dim_size(sparse_list, 0) : 0;
  const int lst_rows   = (mode == KVKL_MODE_SPARSE) ? (int)get_dim_size(sparse_list, 1) : 0;

  KVKL_NO_UNROLL
  for (int r = r_beg; r < r_end; ++r) {
    const int kv_len = s_i32_ld_g(gen_addr(kvkl_c2(0, r), seq_meta));
    const int q_pos  = s_i32_ld_g(gen_addr(kvkl_c2(1, r), seq_meta));
    const int sc_raw = s_i32_ld_g(gen_addr(kvkl_c2(3, r), seq_meta));
    const int slot   = s_i32_ld_g(gen_addr(kvkl_c2(r, 0), row_slots));

    const int sc = (mode == KVKL_MODE_SPARSE)
                       ? ((r < lst_rows) ? kvkl_imin(sc_raw, list_width) : 0)
                       : kv_len;

    int cnt = 0;
    if (q_pos >= 0 && kv_len > 0 && (mode == KVKL_MODE_DENSE || sc > 0)) {
      if (w_eff > 0 && ring_rows > 0 && slot >= 0 && slot < ring_slots) {
        const int qw = w_is_pow2 ? (q_pos & (w_eff - 1)) : (q_pos % w_eff);
        const int qr = (ring_rows == w_eff)
                           ? qw
                           : (rr_is_pow2 ? (q_pos & (ring_rows - 1)) : (q_pos % ring_rows));
        const int oldest  = qw + 1;
        const int ring_pb = ~slot;
        const int w_lim   = (mode == KVKL_MODE_DENSE) ? w_eff : kvkl_imin(w_eff, sc);

        KVKL_NO_UNROLL
        for (int s = 0; s < w_lim; ++s) {
          int e = oldest + s;
          if (e >= w_eff) e -= w_eff;
          if (e > q_pos || e >= kv_len) continue;
          int back = qw - e;
          if (back < 0) back += w_eff;
          int rrow = qr - back;
          if (rrow < 0) rrow += ring_rows;
          if (cnt >= k_keys) break;
          s_i32_st_g(gen_addr(kvkl_c2(cnt, r), out_pb), ring_pb);
          s_i32_st_g(gen_addr(kvkl_c2(cnt, r), out_sl), rrow);
          ++cnt;
        }
      }

      if (block_tokens > 0 && num_cache_blocks > 0 && max_blocks > 0 && r < bt_rows &&
          kv_len > w_eff && sc > w_eff && cnt < k_keys) {
        int cached_lb = -1;
        int cached_pb = -1;

        KVKL_NO_UNROLL
        for (int s = w_eff; s < sc; ++s) {
          const int e = (mode == KVKL_MODE_SPARSE)
                            ? s_i32_ld_g(gen_addr(kvkl_c2(s, r), sparse_list))
                            : s;
          if (e < w_eff || e >= kv_len) continue;
          const int ci = e - w_eff;
          const int lb = bt_is_pow2 ? (ci >> bt_shift) : (ci / block_tokens);
          if (lb < 0 || lb >= max_blocks) continue;
          if (lb != cached_lb) {
            cached_lb = lb;
            cached_pb = s_i32_ld_g(gen_addr(kvkl_c2(lb, r), block_table));
          }
          if (cached_pb < 0 || cached_pb >= num_cache_blocks) continue;
          if (cnt >= k_keys) break;
          const int sl_in_blk = bt_is_pow2 ? (ci & bt_mask) : (ci - lb * block_tokens);
          s_i32_st_g(gen_addr(kvkl_c2(cnt, r), out_pb), cached_pb);
          s_i32_st_g(gen_addr(kvkl_c2(cnt, r), out_sl), sl_in_blk);
          ++cnt;
        }
      }
    }

    KVKL_NO_UNROLL
    for (int i = cnt; i < k_keys; ++i) {
      s_i32_st_g(gen_addr(kvkl_c2(i, r), out_pb), 0);
      s_i32_st_g(gen_addr(kvkl_c2(i, r), out_sl), -1);
    }

    KVKL_NO_UNROLL
    for (int wi = 0; wi < mask_words; ++wi) {
      const unsigned int word = kvkl_low_mask(cnt - (wi << 5));
      s_u32_st_g(gen_addr(kvkl_c2(wi, r), out_mask), word);
    }
  }

  cache_flush(0);
}
