// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 24 Lane M2 — R57-06):
// Clean-Room Fast 24-TPC On-Device Top-64 BF16 Sampler Kernel (`banz_topk64_fast_bf16.c`).
//
// 100% Drop-In ABI Upgrade for `banz_topk64_bf16.c` (same 4 tensors, same 7 SRFs, 0-ULP bit-exact):
//   1. Vectorized Block-Max Threshold Guard:
//        Tracks exact K-th threshold `thresh_k = top_key[top_k - 1]` in VRF (3-op fast broadcast for
//        K == 64, 7-op general broadcast for K < 64) and filters out all lanes `key <= thresh_k`
//        (exact in Mode 0 because Mode 0 scans strictly ascending `token_id`, so ties never beat
//        existing top-K entries!).
//   2. 128-Wide Interleaved Single-Vector Packed Static-Stride Bitonic Core:
//        Replaces `banz_topk64_bf16.c`'s rolled dynamic-stride 2-vector `(key, id)` 27-stage loop
//        with:
//          - 128-wide BF16 load -> 23-bit packed `(key << 7) | (127 - local_idx)` (1 vector/half,
//            ZERO `id` permutes during candidate sort!)
//          - Rolled-outer (`blk = 2..64`), static-stride-inner paired sort of `p0` (asc) &
//            `p1` (desc) with ZERO dynamic permutation branches and ZERO VRF spills!
//          - Single `max(p0, p1)` Batcher 128->64 reduction + 6-stage ascending merge -> ONLY ONE
//            2-vector `(top_key, top_id)` 6-stage descending merge per 128 logits (instead of 2)!
//   3. Full 24-TPC Multi-Chunk Support (`B = 1..64`):
//        Mode 0 (`grid = {num_chunks, num_rows, 1}`) saturates all 24/24 TPCs for `B < 24`
//        (e.g. `B=1 -> C=24`, `B=8 -> C=3`, `B=16 -> C=3` = 48 boxes = 2 full 24-TPC waves!)
//        with arbitrary `chunk_size` and exact tail masking.
//
// Guaranteed Gaudi 2 Direct-SCAL Hardware Hygiene:
//   * `.tpc_metadata[4] == 0x00`, `.rodata == 0 B`, `0` relocs, `.text < 64 KiB`
//   * `0` SFU LUTs (`lookup_*`, `calc_fp_special`), `0` VRF spills (`st_l_v == 0, ld_l_v == 0`)
//   * `0` `SW_L0CS` on stores, explicit `0` offset on all `*_partial`, `0` VRF->SRF HBM roundtrips
//
// Tensor ABI (4 tensors — identical to `banz_topk64_bf16.c`):
//   t0 in_logits: BF16  [V_shard, num_rows]           (mode 0) OR [top_k, num_chunks*num_rows] (mode 1)
//   t1 in_ids:    INT32 [1] dummy                     (mode 0) OR [top_k, num_chunks*num_rows] (mode 1)
//   t2 out_vals:  BF16  [top_k, num_chunks*num_rows]  (mode 0) OR [top_k, num_rows]            (mode 1)
//   t3 out_ids:   INT32 [top_k, num_chunks*num_rows]  (mode 0) OR [top_k, num_rows]            (mode 1)
//
// SRF ABI (7 scalars — identical to `banz_topk64_bf16.c`):
//   SRF 0 mode:         int  0 = CHUNK_SCAN, 1 = MERGE
//   SRF 1 vocab_shard:  int  V_shard (> 0 in mode 0; ignored in mode 1)
//   SRF 2 num_rows:     int  R (> 0)
//   SRF 3 num_chunks:   int  C (>= 1; e.g. 24 for R=1, 3 for R=16)
//   SRF 4 chunk_size:   int  elements per chunk in mode 0 (recommended 128-aligned; >= 1)
//   SRF 5 top_k:        int  K in [1 .. 64]
//   SRF 6 vocab_offset: int  base global token_id added in mode 0 (>= 0)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c tpc_kernels/banz_topk64_fast_bf16.c -o banz_topk64_fast_bf16.o

#define TOPK64F_MAX_K     64
#define TOPK64F_INVALID_I 0x7FFFFFFFu
#define TOPK64F_GRP_ALL                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 128-wide branchless BF16 bits -> monotonic uint16 order key:
//   - NaN (`(bits & 0x7FFF) > 0x7F80`) and `-Inf` (`0xFF80`) -> 0x0000 (excluded).
//   - `-0.0bf` (`0x8000`) canonicalized to `+0.0bf` (`0x0000`) -> 0x8000.
//   - Negative finite (`0x8001..0xFF7F`) -> `~bits` in `[0x0080..0x7FFE]`.
//   - Positive finite + `+Inf` (`0x0000..0x7F80`) -> `bits ^ 0x8000` in `[0x8000..0xFF80]`.
static inline ushort128 topk64f_bf16_to_key_128(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 canon =
      v_u16_sel_eq_u16_b(bits, (unsigned short)0x8000u, (unsigned short)0x0000u, bits);
  const ushort128 neg_k = canon ^ (unsigned short)0xFFFFu;
  const ushort128 pos_k = canon ^ (unsigned short)0x8000u;
  const ushort128 ord =
      v_u16_sel_grt_u16_b(canon, (unsigned short)0x7FFFu, neg_k, pos_k);
  const ushort128 no_nan =
      v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0x0000u, ord);
  return v_u16_sel_eq_u16_b(bits, (unsigned short)0xFF80u, (unsigned short)0x0000u, no_nan);
}

// Strict-better predicate under (key desc, token_id asc): 1u iff (ka, ida) > (kb, idb).
static inline uint64 topk64f_is_better(uint64 ka, uint64 ida, uint64 kb, uint64 idb) {
  const uint64 id_lt = v_u32_sel_less_u32_b(ida, idb, 1u, 0u);
  const uint64 eq_bt = v_u32_sel_eq_u32_b(ka, kb, id_lt, 0u);
  return v_u32_sel_grt_u32_b(ka, kb, 1u, eq_bt);
}

// Constant-stride XOR-partner permutations (ZERO dynamic branches!).
static inline uint64 topk64f_perm32(uint64 x) {
  return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}
static inline uint64 topk64f_perm16(uint64 x) {
  return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
}
static inline uint64 topk64f_perm8(uint64 x) {
  return v_u32_mov_group_b(x, 0xFFFFFFFFu, TOPK64F_GRP_ALL, 0);
}
static inline uint64 topk64f_perm4(uint64 x, uchar256 m4) {
  return v_u32_shuffle_b(x, m4, 0, 0);
}
static inline uint64 topk64f_perm2(uint64 x, uchar256 m2) {
  return v_u32_shuffle_b(x, m2, 0, 0);
}
static inline uint64 topk64f_perm1(uint64 x, uchar256 m1) {
  return v_u32_shuffle_b(x, m1, 0, 0);
}

// Broadcast `top_key[top_k - 1]` to all 64 lanes (3-op fast path for top_k == 64).
static inline uint64 topk64f_bcast_thresh(uint64 top_key,
                                          int top_k,
                                          uint64 lid,
                                          uchar256 m4,
                                          uchar256 m2,
                                          uchar256 m1) {
  if (top_k == TOPK64F_MAX_K) {
    uint64 g = v_u32_mov_dual_group_all_b(top_key, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
    g = v_u32_mov_group_b(g, 0xFFFFFFFFu,
                          SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                              SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                          g);
    return v_u32_shuffle_b(g, (uchar256)((uint64)(0x87u * 0x01010101u)), 0, 0);
  }
  uint64 x = v_u32_sel_eq_u32_b(lid, (unsigned int)(top_k - 1), top_key, 0u);
  x = x | topk64f_perm16(x);
  x = x | topk64f_perm32(x);
  x = x | topk64f_perm8(x);
  x = x | topk64f_perm4(x, m4);
  x = x | topk64f_perm2(x, m2);
  return x | topk64f_perm1(x, m1);
}

// Lean 1-vector compare-exchange for paired `(P0 asc, P1 desc)` reusing temp VRFs (0 spills!).
#define TOPK64F_PAIR_STEP(P0, P1, PERM_EXPR0, PERM_EXPR1, IS_DESC, LID, ST)                    \
  do {                                                                                         \
    const uint64 _wm = (IS_DESC) ^ v_u32_sel_eq_u32_b((LID) & (ST), 0u, 0u, 1u);               \
    {                                                                                          \
      const uint64 _q  = (PERM_EXPR0);                                                         \
      const uint64 _lo = v_u32_min_b((P0), _q);                                                \
      const uint64 _hi = v_u32_max_b((P0), _q);                                                \
      (P0) = v_u32_sel_eq_u32_b(_wm, 0u, _lo, _hi);                                            \
    }                                                                                          \
    {                                                                                          \
      const uint64 _q  = (PERM_EXPR1);                                                         \
      const uint64 _lo = v_u32_min_b((P1), _q);                                                \
      const uint64 _hi = v_u32_max_b((P1), _q);                                                \
      (P1) = v_u32_sel_eq_u32_b(_wm, 0u, _hi, _lo);                                            \
    }                                                                                          \
  } while (0)

// Rolled-outer (`blk = 2..64`), static-stride-inner 21-stage paired bitonic sort:
// `P0` -> ascending, `P1` -> descending. Prevents LICM mask hoisting -> 0 VRF spills!
#define TOPK64F_SORT_PAIR_128(P0, P1, LID, M4, M2, M1)                                         \
  do {                                                                                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (unsigned int _blk = 2u; _blk <= 64u; _blk <<= 1u) {                                   \
      const uint64 _id = v_u32_sel_eq_u32_b((LID) & _blk, 0u, 0u, 1u);                         \
      if (_blk >= 64u) {                                                                       \
        TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm32((P0)), topk64f_perm32((P1)), _id, (LID), 32u); \
      }                                                                                        \
      if (_blk >= 32u) {                                                                       \
        TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm16((P0)), topk64f_perm16((P1)), _id, (LID), 16u); \
      }                                                                                        \
      if (_blk >= 16u) {                                                                       \
        TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm8((P0)),  topk64f_perm8((P1)),  _id, (LID),  8u); \
      }                                                                                        \
      if (_blk >= 8u) {                                                                        \
        TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm4((P0), (M4)), topk64f_perm4((P1), (M4)), _id, (LID), 4u); \
      }                                                                                        \
      if (_blk >= 4u) {                                                                        \
        TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm2((P0), (M2)), topk64f_perm2((P1), (M2)), _id, (LID), 2u); \
      }                                                                                        \
      TOPK64F_PAIR_STEP((P0), (P1), topk64f_perm1((P0), (M1)), topk64f_perm1((P1), (M1)), _id, (LID), 1u); \
    }                                                                                          \
  } while (0)

// Single-vector ascending bitonic merge step (`(LID & ST) == 0` -> MIN, else MAX).
#define TOPK64F_ASC_STEP(V, PERM_EXPR, LID, ST)                                                \
  do {                                                                                         \
    const uint64 _q  = (PERM_EXPR);                                                            \
    const uint64 _lo = v_u32_min_b((V), _q);                                                   \
    const uint64 _hi = v_u32_max_b((V), _q);                                                   \
    (V) = v_u32_sel_eq_u32_b((LID) & (ST), 0u, _lo, _hi);                                      \
  } while (0)

static inline uint64 topk64f_merge_asc_1v(uint64 v,
                                          uint64 lid,
                                          uchar256 m4,
                                          uchar256 m2,
                                          uchar256 m1) {
  TOPK64F_ASC_STEP(v, topk64f_perm32(v),    lid, 32u);
  TOPK64F_ASC_STEP(v, topk64f_perm16(v),    lid, 16u);
  TOPK64F_ASC_STEP(v, topk64f_perm8(v),     lid,  8u);
  TOPK64F_ASC_STEP(v, topk64f_perm4(v, m4), lid,  4u);
  TOPK64F_ASC_STEP(v, topk64f_perm2(v, m2), lid,  2u);
  TOPK64F_ASC_STEP(v, topk64f_perm1(v, m1), lid,  1u);
  return v;
}

// Dynamic-stride perm for rolled 2-vector merge/sort (tiny .text, 0 VRF spills!).
static inline uint64 topk64f_perm_dyn(uint64 x,
                                      unsigned int stride,
                                      uchar256 m4,
                                      uchar256 m2,
                                      uchar256 m1) {
  if (stride == 32u) return topk64f_perm32(x);
  if (stride == 16u) return topk64f_perm16(x);
  if (stride ==  8u) return topk64f_perm8(x);
  if (stride ==  4u) return topk64f_perm4(x, m4);
  if (stride ==  2u) return topk64f_perm2(x, m2);
  return topk64f_perm1(x, m1);
}

// 6-stage descending bitonic merge on 2 vectors `(K, ID)` (rolled -> 0 LICM spills!).
#define TOPK64F_MERGE_DESC_2V(K, ID, LID, M4, M2, M1)                                          \
  do {                                                                                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (unsigned int _st = 32u; _st >= 1u; _st >>= 1u) {                                      \
      const uint64 _pk = topk64f_perm_dyn((K),  _st, (M4), (M2), (M1));                        \
      const uint64 _pi = topk64f_perm_dyn((ID), _st, (M4), (M2), (M1));                        \
      const uint64 _cb = topk64f_is_better((K), (ID), _pk, _pi);                               \
      const uint64 _wb = v_u32_sel_eq_u32_b((LID) & _st, 0u, 1u, 0u);                          \
      (K)  = v_u32_sel_eq_u32_b(_cb, _wb, (K),  _pk);                                          \
      (ID) = v_u32_sel_eq_u32_b(_cb, _wb, (ID), _pi);                                          \
    }                                                                                          \
  } while (0)

#define TOPK64F_SORT_ASC_2V(K, ID, LID, M4, M2, M1)                                            \
  do {                                                                                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (unsigned int _blk = 2u; _blk <= 64u; _blk <<= 1u) {                                   \
      const uint64 _is_desc = v_u32_sel_eq_u32_b((LID) & _blk, 0u, 0u, 1u);                    \
      _Pragma("clang loop unroll(disable)")                                                    \
      for (unsigned int _st = _blk >> 1u; _st >= 1u; _st >>= 1u) {                             \
        const uint64 _pk = topk64f_perm_dyn((K),  _st, (M4), (M2), (M1));                      \
        const uint64 _pi = topk64f_perm_dyn((ID), _st, (M4), (M2), (M1));                      \
        const uint64 _cb = topk64f_is_better((K), (ID), _pk, _pi);                             \
        const uint64 _up = v_u32_sel_eq_u32_b((LID) & _st, 0u, 0u, 1u);                        \
        const uint64 _wb = _is_desc ^ _up;                                                     \
        (K)  = v_u32_sel_eq_u32_b(_cb, _wb, (K),  _pk);                                        \
        (ID) = v_u32_sel_eq_u32_b(_cb, _wb, (ID), _pi);                                        \
      }                                                                                        \
    }                                                                                          \
  } while (0)

// Emit final sorted top-K (bf16_val, int32_id) row to `out_vals` & `out_ids`.
static inline void topk64f_store_row(tensor out_vals,
                                     tensor out_ids,
                                     int out_row,
                                     int top_k,
                                     uint64 top_key,
                                     uint64 top_id) {
  const uint64 pos_bf     = top_key ^ 0x8000u;
  const uint64 neg_bf     = (top_key ^ 0xFFFFu) & 0xFFFFu;
  const uint64 valid_bf   = v_u32_sel_geq_u32_b(top_key, 0x8000u, pos_bf, neg_bf);
  const uint64 out_bf_u32 = v_u32_sel_eq_u32_b(top_key, 0u, 0xFF80u, valid_bf);
  const int64  out_id_i32 = (int64)v_u32_sel_eq_u32_b(top_key, 0u, 0xFFFFFFFFu, top_id);

  const uint128   bf_pair = {out_bf_u32, (uint64)0xFF80u};
  const ushort128 bf_vec  = convert_uint128_to_ushort128(bf_pair, SW_LINEAR);

  const int5 co  = {0, out_row, 0, 0, 0};
  const char cnt = (char)(top_k - 1);
  v_bf16_st_tnsr_partial(co, out_vals, (bfloat128)bf_vec, cnt, 0, 0);
  if (top_k == TOPK64F_MAX_K) {
    v_i32_st_tnsr(co, out_ids, out_id_i32);
  } else {
    v_i32_st_tnsr_partial(co, out_ids, out_id_i32, cnt, 0, 0);
  }
}

void main(tensor in_logits,
          tensor in_ids,
          tensor out_vals,
          tensor out_ids,
          int mode,
          int vocab_shard,
          int num_rows,
          int num_chunks,
          int chunk_size,
          int top_k,
          int vocab_offset) {
  // Fail-closed scalar & dimension validation (identical to `banz_topk64_bf16.c`).
  if ((unsigned int)mode > 1u || num_rows <= 0 || num_chunks <= 0 ||
      top_k <= 0 || top_k > TOPK64F_MAX_K) {
    return;
  }
  if ((float)num_rows * (float)num_chunks > 2147482624.0f) {
    return;
  }
  const int total_chunk_rows = num_rows * num_chunks;
  const unsigned int u_k  = (unsigned int)top_k;
  const unsigned int u_r  = (unsigned int)num_rows;
  const unsigned int u_rc = (unsigned int)total_chunk_rows;

  if (mode == 0) {
    if (vocab_shard <= 0 || chunk_size <= 0 || vocab_offset < 0) {
      return;
    }
    if ((unsigned int)vocab_offset + (unsigned int)vocab_shard > TOPK64F_INVALID_I) {
      return;
    }
    if (get_dim_size(in_logits, 0) < (unsigned int)vocab_shard ||
        get_dim_size(in_logits, 1) < u_r ||
        get_dim_size(out_vals, 0) < u_k ||
        get_dim_size(out_vals, 1) < u_rc ||
        get_dim_size(out_ids, 0) < u_k ||
        get_dim_size(out_ids, 1) < u_rc) {
      return;
    }
  } else {
    if (get_dim_size(in_logits, 0) < u_k ||
        get_dim_size(in_logits, 1) < u_rc ||
        get_dim_size(in_ids, 0) < u_k ||
        get_dim_size(in_ids, 1) < u_rc ||
        get_dim_size(out_vals, 0) < u_k ||
        get_dim_size(out_vals, 1) < u_r ||
        get_dim_size(out_ids, 0) < u_k ||
        get_dim_size(out_ids, 1) < u_r) {
      return;
    }
  }

  // Explicit intra-group shuffle masks (`grp_bit = (lid & 8) << 2`).
  const uint64 lid  = read_lane_id_4b_b();
  const uint64 gbit = (lid & 8u) << 2u;
  const uint64 l8   = lid & 7u;
  const uchar256 m4 = (uchar256)((0x80u | gbit | (l8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gbit | (l8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gbit | (l8 ^ 1u)) * 0x01010101u);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int r_begin   = (mode == 0) ? s_i32_max(beg[1], 0) : s_i32_max(beg[0], 0);
  const int r_end     = (mode == 0) ? s_i32_min(end[1], num_rows) : s_i32_min(end[0], num_rows);
  const int c_begin_w = (mode == 0) ? s_i32_max(beg[0], 0) : 0;
  const int c_end_w   = (mode == 0) ? s_i32_min(end[0], num_chunks) : 1;
  if (r_begin >= r_end || c_begin_w >= c_end_w) {
    return;
  }

  // =========================================================================
  // Mode 0: 128-Wide Packed Static-Stride Bitonic + Vectorized Block-Max Guard
  // =========================================================================
  if (mode == 0) {
    #pragma clang loop unroll(disable)
    for (int row = r_begin; row < r_end; ++row) {
      #pragma clang loop unroll(disable)
      for (int cw = c_begin_w; cw < c_end_w; ++cw) {
        uint64 top_key = (uint64)0u;
        uint64 top_id  = (uint64)TOPK64F_INVALID_I;

        int col_begin = 0;
        int col_end   = 0;
        if ((float)cw * (float)chunk_size < (float)vocab_shard) {
          col_begin = cw * chunk_size;
          const int rem = vocab_shard - col_begin;
          col_end = (rem < chunk_size) ? vocab_shard : (col_begin + chunk_size);
        }
        const int n_blocks128 = (col_end > col_begin) ? ((col_end - col_begin + 127) >> 7) : 0;

        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < n_blocks128; ++bi) {
          const int base = col_begin + (bi << 7);
          const bfloat128 raw = v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, in_logits, SW_L0CS);
          const uint128 wk = convert_ushort128_to_uint128(
              topk64f_bf16_to_key_128((ushort128)raw), SW_LINEAR);

          // Mask out-of-range tail lanes.
          const uint64 loc0 = (uint64)base + lid;
          const uint64 loc1 = loc0 + (uint64)64u;
          uint64 k0 = v_u32_sel_less_u32_b(loc0, (uint64)col_end, wk.v1, 0u);
          uint64 k1 = v_u32_sel_less_u32_b(loc1, (uint64)col_end, wk.v2, 0u);

          // Vectorized block-max threshold guard: filter out lanes <= current top-K min
          // (exact in Mode 0 because token_ids increase strictly with `bi`).
          const uint64 thresh_k = topk64f_bcast_thresh(top_key, top_k, lid, m4, m2, m1);
          k0 = v_u32_sel_grt_u32_b(k0, thresh_k, k0, 0u);
          k1 = v_u32_sel_grt_u32_b(k1, thresh_k, k1, 0u);

          // Pack into 23-bit `(key << 7) | (127 - local_idx)` (0u for filtered/invalid lanes).
          uint64 p0 = v_u32_sel_eq_u32_b(k0, 0u, 0u, (k0 << 7u) | ((uint64)127u - lid));
          uint64 p1 = v_u32_sel_eq_u32_b(k1, 0u, 0u, (k1 << 7u) | ((uint64)63u  - lid));

          // 21-stage paired bitonic sort (p0 asc, p1 desc) -> 128->64 max -> 6-stage asc merge.
          TOPK64F_SORT_PAIR_128(p0, p1, lid, m4, m2, m1);
          const uint64 best64 = topk64f_merge_asc_1v(v_u32_max_b(p0, p1), lid, m4, m2, m1);

          // Unpack top-64 candidates of this 128-logit block (sorted ascending).
          const uint64 cand_key = best64 >> 7u;
          const uint64 cand_loc = (uint64)127u - (best64 & 127u);
          const uint64 cand_id  = v_u32_sel_eq_u32_b(
              cand_key, 0u, TOPK64F_INVALID_I, (uint64)(base + vocab_offset) + cand_loc);

          // Element-wise better of descending `top` and ascending `cand` + 6-stage desc merge.
          const uint64 take_c = topk64f_is_better(cand_key, cand_id, top_key, top_id);
          top_key = v_u32_sel_eq_u32_b(take_c, 1u, cand_key, top_key);
          top_id  = v_u32_sel_eq_u32_b(take_c, 1u, cand_id,  top_id);
          TOPK64F_MERGE_DESC_2V(top_key, top_id, lid, m4, m2, m1);
        }

        topk64f_store_row(out_vals, out_ids, row * num_chunks + cw, top_k, top_key, top_id);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 1: Exact Multi-Chunk Top-64 Merge
  // =========================================================================
  #pragma clang loop unroll(disable)
  for (int row = r_begin; row < r_end; ++row) {
    uint64 top_key = (uint64)0u;
    uint64 top_id  = (uint64)TOPK64F_INVALID_I;
    const char cnt = (char)(top_k - 1);

    #pragma clang loop unroll(disable)
    for (int it = 0; it < num_chunks; ++it) {
      const int src_row = row * num_chunks + it;
      const bfloat128 raw_b = v_bf16_ld_tnsr_partial_b(
          (int5){0, src_row, 0, 0, 0}, in_logits, cnt, 0, SW_L0CS);
      const int64 raw_i = v_i32_ld_tnsr_partial_b(
          (int5){0, src_row, 0, 0, 0}, in_ids, cnt, 0, SW_L0CS);
      const uint128 wk = convert_ushort128_to_uint128(
          topk64f_bf16_to_key_128((ushort128)raw_b), SW_LINEAR);

      uint64 cand_key = v_u32_sel_less_u32_b(lid, u_k, wk.v1, 0u);
      cand_key = v_u32_sel_less_i32_b(raw_i, 0, 0u, cand_key);
      uint64 cand_id = v_u32_sel_eq_u32_b(cand_key, 0u, TOPK64F_INVALID_I, (uint64)raw_i);

      // Mode 1: strict `<` threshold guard (preserves lowest-ID tie-breaking even on unsorted IDs).
      const uint64 thresh_k = topk64f_bcast_thresh(top_key, top_k, lid, m4, m2, m1);
      cand_key = v_u32_sel_geq_u32_b(cand_key, thresh_k, cand_key, 0u);
      cand_id  = v_u32_sel_eq_u32_b(cand_key, 0u, TOPK64F_INVALID_I, cand_id);

      TOPK64F_SORT_ASC_2V(cand_key, cand_id, lid, m4, m2, m1);
      const uint64 take_c = topk64f_is_better(cand_key, cand_id, top_key, top_id);
      top_key = v_u32_sel_eq_u32_b(take_c, 1u, cand_key, top_key);
      top_id  = v_u32_sel_eq_u32_b(take_c, 1u, cand_id,  top_id);
      TOPK64F_MERGE_DESC_2V(top_key, top_id, lid, m4, m2, m1);
    }

    topk64f_store_row(out_vals, out_ids, row, top_k, top_key, top_id);
  }
}
