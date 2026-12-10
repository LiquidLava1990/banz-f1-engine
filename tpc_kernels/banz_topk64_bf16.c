// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C 24-TPC On-Device Top-64 BF16 Sampler Kernel.
//
// Pure-VPU 64-lane register-resident Batcher Bitonic Sort + Bitonic Top-64 Merge:
//   - ZERO SFU LUTs (`.tpc_metadata[4] == 0x00` -> full 64 KiB VLM unlocked & Direct-SCAL safe).
//   - ZERO `.rodata` (all masks & constants synthesized in registers).
//   - ZERO VRF/SLM spills (`st_l_v=0`, `ld_l_v=0`, `st_l=0`, `ld_l=0`).
//   - ZERO VRF->SRF HBM roundtrips, ZERO data-dependent branches on logit values.
//   - Tiny `.text` (< 8 KiB, well under 64 KiB TPC L1 I-cache).
//   - Handles NaN (any quiet/signaling +/-NaN) and `-Inf` (`0xFF80`) safely (excluded from top-K).
//   - Canonicalizes `-0.0bf` (`0x8000`) == `+0.0bf` (`0x0000`) with deterministic lowest-`token_id`
//     tie-breaking across all elements and chunks.
//   - Pads missing valid slots (when valid elements < top_k) with `val = 0xFF80` (`-Inf`), `id = -1`.
//
// Two unified modes (`mode` SRF) sharing ONE compact 64-lane VRF bitonic merge core:
//   - mode == 0 (TOPK64_MODE_CHUNK_SCAN):
//       Splits `V_shard` across `num_chunks` (e.g., 24 TPCs for B=1 decode, or 24/R for B=R).
//       Each `(chunk, row)` worker scans `[chunk * chunk_size, min(V_shard, (chunk+1)*chunk_size))`
//       using 128-wide BF16 vector loads (`256 B` cache-line aligned) and emits exact sorted top-K
//       (`1 <= top_k <= 64`) `(bf16_val, global_token_id)` pairs to row `row * num_chunks + chunk`
//       of `out_vals` and `out_ids`.
//       When `num_chunks == 1`, Mode 0 directly emits the final per-row top-K (384 B/row for K=64).
//   - mode == 1 (TOPK64_MODE_MERGE):
//       1 TPC per row merges `num_chunks` per-chunk top-K candidate rows into exact final per-row
//       top-K `(bf16_val, global_token_id)` pairs: 64*2B + 64*4B = 384 B/token instead of
//       ~309 KiB/token (>800x less PCIe D2H!).
//
// Tensor ABI (4 tensors):
//   Tensor 0 (in_logits): BF16  [V_shard, num_rows]           (mode 0) OR
//                         BF16  [top_k, num_chunks*num_rows]  (mode 1)
//   Tensor 1 (in_ids):    INT32 [1] dummy                     (mode 0) OR
//                         INT32 [top_k, num_chunks*num_rows]  (mode 1)
//   Tensor 2 (out_vals):  BF16  [top_k, num_chunks*num_rows]  (mode 0) OR
//                         BF16  [top_k, num_rows]             (mode 1)
//   Tensor 3 (out_ids):   INT32 [top_k, num_chunks*num_rows]  (mode 0) OR
//                         INT32 [top_k, num_rows]             (mode 1)
//
// SRF ABI (7 scalar arguments):
//   SRF 0 (mode):         int   0 = CHUNK_SCAN, 1 = MERGE
//   SRF 1 (vocab_shard):  int   V_shard (> 0 in mode 0; ignored in mode 1)
//   SRF 2 (num_rows):     int   R (> 0)
//   SRF 3 (num_chunks):   int   C (>= 1; typically 24 for R=1)
//   SRF 4 (chunk_size):   int   elements per chunk in mode 0 (recommended 128-aligned; >= 1)
//   SRF 5 (top_k):        int   K in [1 .. 64] (default 64)
//   SRF 6 (vocab_offset): int   base global token_id added in mode 0 (rank * V_shard, >= 0)
//
// Index space:
//   mode == 0: dim 0 = chunk in [0, num_chunks), dim 1 = row in [0, num_rows)
//   mode == 1: dim 0 = row in [0, num_rows)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_topk64_bf16.c -o banz_topk64_bf16.o

#define TOPK64_MAX_K     64
#define TOPK64_INVALID_I 0x7FFFFFFFu
#define TOPK64_GRP_ALL                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                        \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 128-wide branchless BF16 bits -> monotonic uint16 order key:
//   - NaN (`(bits & 0x7FFF) > 0x7F80`) and `-Inf` (`0xFF80`) -> 0x0000 (invalid / excluded).
//   - `-0.0bf` (`0x8000`) canonicalized to `+0.0bf` (`0x0000`) -> 0x8000.
//   - Negative finite (`0x8001..0xFF7F`) -> `~bits` in `[0x0080..0x7FFE]`.
//   - Positive finite + `+Inf` (`0x0000..0x7F80`) -> `bits ^ 0x8000` in `[0x8000..0xFF80]`.
static inline ushort128 topk64_bf16_to_key_128(ushort128 bits) {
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

// 64-lane strict-better predicate under (key desc, token_id asc):
// returns 1u where (ka, ida) is strictly better than (kb, idb), else 0u.
static inline uint64 topk64_is_better(uint64 ka, uint64 ida, uint64 kb, uint64 idb) {
  const uint64 id_lt = v_u32_sel_less_u32_b(ida, idb, 1u, 0u);
  const uint64 eq_bt = v_u32_sel_eq_u32_b(ka, kb, id_lt, 0u);
  return v_u32_sel_grt_u32_b(ka, kb, 1u, eq_bt);
}

// 64-lane XOR-partner permutation for dynamic stride in {32, 16, 8, 4, 2, 1}.
static inline uint64 topk64_perm_u32(uint64 x,
                                     unsigned int stride,
                                     uchar256 m4,
                                     uchar256 m2,
                                     uchar256 m1) {
  if (stride == 32u) {
    return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  }
  if (stride == 16u) {
    return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  }
  if (stride == 8u) {
    return v_u32_mov_group_b(x, 0xFFFFFFFFu, TOPK64_GRP_ALL, 0);
  }
  if (stride == 4u) {
    return v_u32_shuffle_b(x, m4, 0, 0);
  }
  if (stride == 2u) {
    return v_u32_shuffle_b(x, m2, 0, 0);
  }
  return v_u32_shuffle_b(x, m1, 0, 0);
}

// Rolled 6-step bitonic merge helper (zero VRF spills, tiny `.text`):
//   - `dir_mask`: if `force_desc == 1`, sorts descending (`want_better = (lid & stride) == 0`);
//                 else sorts per Batcher block `blk` (`want_better = ((lid & blk) != 0) ^ ((lid & stride) != 0)`).
#define TOPK64_BITONIC_STAGE(K, ID, START_STRIDE, BLK_MASK, FORCE_DESC, LID, M4, M2, M1)        \
  do {                                                                                          \
    const uint64 _is_desc = (FORCE_DESC)                                                        \
                                ? (uint64)1u                                                    \
                                : v_u32_sel_eq_u32_b((LID) & (BLK_MASK), 0u, 0u, 1u);           \
    _Pragma("clang loop unroll(disable)")                                                       \
    for (unsigned int _st = (START_STRIDE); _st >= 1u; _st >>= 1u) {                            \
      const uint64 _pk = topk64_perm_u32((K), _st, (M4), (M2), (M1));                           \
      const uint64 _pi = topk64_perm_u32((ID), _st, (M4), (M2), (M1));                          \
      const uint64 _cb = topk64_is_better((K), (ID), _pk, _pi);                                 \
      const uint64 _up = v_u32_sel_eq_u32_b((LID) & _st, 0u, 0u, 1u);                           \
      const uint64 _wb = _is_desc ^ _up;                                                        \
      (K)  = v_u32_sel_eq_u32_b(_cb, _wb, (K), _pk);                                            \
      (ID) = v_u32_sel_eq_u32_b(_cb, _wb, (ID), _pi);                                           \
    }                                                                                           \
  } while (0)

// Emit final sorted top-K (bf16_val, int32_id) row to `out_vals` & `out_ids`.
static inline void topk64_store_row(tensor out_vals,
                                    tensor out_ids,
                                    int out_row,
                                    int top_k,
                                    uint64 top_key,
                                    uint64 top_id) {
  const uint64 pos_bf = top_key ^ 0x8000u;
  const uint64 neg_bf = (top_key ^ 0xFFFFu) & 0xFFFFu;
  const uint64 valid_bf = v_u32_sel_geq_u32_b(top_key, 0x8000u, pos_bf, neg_bf);
  const uint64 out_bf_u32 = v_u32_sel_eq_u32_b(top_key, 0u, 0xFF80u, valid_bf);
  const int64 out_id_i32 = (int64)v_u32_sel_eq_u32_b(top_key, 0u, 0xFFFFFFFFu, top_id);

  const uint128 bf_pair = {out_bf_u32, (uint64)0xFF80u};
  const ushort128 bf_vec = convert_uint128_to_ushort128(bf_pair, SW_LINEAR);

  const int5 co = {0, out_row, 0, 0, 0};
  const char cnt = (char)(top_k - 1);
  v_bf16_st_tnsr_partial(co, out_vals, (bfloat128)bf_vec, cnt, 0, 0);
  if (top_k == TOPK64_MAX_K) {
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
  // Fail-closed scalar & dimension validation.
  if ((unsigned int)mode > 1u || num_rows <= 0 || num_chunks <= 0 ||
      top_k <= 0 || top_k > TOPK64_MAX_K) {
    return;
  }
  if ((float)num_rows * (float)num_chunks > 2147482624.0f) {
    return;
  }
  const int total_chunk_rows = num_rows * num_chunks;
  const unsigned int u_k = (unsigned int)top_k;
  const unsigned int u_r = (unsigned int)num_rows;
  const unsigned int u_rc = (unsigned int)total_chunk_rows;

  if (mode == 0) {
    if (vocab_shard <= 0 || chunk_size <= 0 || vocab_offset < 0) {
      return;
    }
    if ((unsigned int)vocab_offset + (unsigned int)vocab_shard > TOPK64_INVALID_I) {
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

  // Explicit intra-group shuffle masks matching P6-09 hygiene (grp_bit = (lid & 8) << 2).
  const uint64 lid = read_lane_id_4b_b();
  const uint64 gbit = (lid & 8u) << 2u;
  const uint64 l8 = lid & 7u;
  const uchar256 m4 = (uchar256)((0x80u | gbit | (l8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gbit | (l8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gbit | (l8 ^ 1u)) * 0x01010101u);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int r_begin = (mode == 0) ? s_i32_max(beg[1], 0) : s_i32_max(beg[0], 0);
  const int r_end   = (mode == 0) ? s_i32_min(end[1], num_rows) : s_i32_min(end[0], num_rows);
  const int c_begin_w = (mode == 0) ? s_i32_max(beg[0], 0) : 0;
  const int c_end_w   = (mode == 0) ? s_i32_min(end[0], num_chunks) : 1;
  if (r_begin >= r_end || c_begin_w >= c_end_w) {
    return;
  }

  #pragma clang loop unroll(disable)
  for (int row = r_begin; row < r_end; ++row) {
    #pragma clang loop unroll(disable)
    for (int cw = c_begin_w; cw < c_end_w; ++cw) {
      uint64 top_key = (uint64)0u;
      uint64 top_id  = (uint64)TOPK64_INVALID_I;

      int col_begin = 0;
      int col_end = 0;
      int n_iters = 0;
      if (mode == 0) {
        if ((float)cw * (float)chunk_size < (float)vocab_shard) {
          col_begin = cw * chunk_size;
          const int rem = vocab_shard - col_begin;
          col_end = (rem < chunk_size) ? vocab_shard : (col_begin + chunk_size);
          n_iters = (col_end - col_begin + 63) >> 6;
        }
      } else {
        n_iters = num_chunks;
      }

      uint64 cached_hi = (uint64)0u;

      #pragma clang loop unroll(disable)
      for (int it = 0; it < n_iters; ++it) {
        uint64 cand_key = (uint64)0u;
        uint64 cand_id  = (uint64)TOPK64_INVALID_I;

        if (mode == 0) {
          const int base = col_begin + (it << 6);
          if ((it & 1) == 0) {
            const bfloat128 raw = v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, in_logits, SW_L0CS);
            const uint128 wk = convert_ushort128_to_uint128(
                topk64_bf16_to_key_128((ushort128)raw), SW_LINEAR);
            cand_key = wk.v1;
            cached_hi = wk.v2;
          } else {
            cand_key = cached_hi;
          }
          const uint64 loc_idx = (uint64)base + lid;
          cand_key = v_u32_sel_less_u32_b(loc_idx, (uint64)col_end, cand_key, 0u);
          cand_id = v_u32_sel_eq_u32_b(
              cand_key, 0u, TOPK64_INVALID_I, loc_idx + (uint64)vocab_offset);
        } else {
          const int src_row = row * num_chunks + it;
          const char cnt = (char)(top_k - 1);
          const bfloat128 raw_b = v_bf16_ld_tnsr_partial_b(
              (int5){0, src_row, 0, 0, 0}, in_logits, cnt, 0, SW_L0CS);
          const int64 raw_i = v_i32_ld_tnsr_partial_b(
              (int5){0, src_row, 0, 0, 0}, in_ids, cnt, 0, SW_L0CS);
          const uint128 wk = convert_ushort128_to_uint128(
              topk64_bf16_to_key_128((ushort128)raw_b), SW_LINEAR);
          uint64 k0 = v_u32_sel_less_u32_b(lid, u_k, wk.v1, 0u);
          k0 = v_u32_sel_less_i32_b(raw_i, 0, 0u, k0);
          cand_key = k0;
          cand_id = v_u32_sel_eq_u32_b(cand_key, 0u, TOPK64_INVALID_I, (uint64)raw_i);
        }

        // 1) Sort 64-lane candidate batch ascending (lane 0 = worst, lane 63 = best).
        #pragma clang loop unroll(disable)
        for (unsigned int blk = 2u; blk <= 64u; blk <<= 1u) {
          TOPK64_BITONIC_STAGE(cand_key, cand_id, blk >> 1u, blk, 0, lid, m4, m2, m1);
        }

        // 2) Element-wise better of descending `top` and ascending `cand` -> exact Top-64 bitonic.
        const uint64 take_c = topk64_is_better(cand_key, cand_id, top_key, top_id);
        top_key = v_u32_sel_eq_u32_b(take_c, 1u, cand_key, top_key);
        top_id  = v_u32_sel_eq_u32_b(take_c, 1u, cand_id,  top_id);

        // 3) 6-stage bitonic merge -> descending (lane 0 = best, lane 63 = worst).
        TOPK64_BITONIC_STAGE(top_key, top_id, 32u, 0u, 1, lid, m4, m2, m1);
      }

      const int out_row = (mode == 0) ? (row * num_chunks + cw) : row;
      topk64_store_row(out_vals, out_ids, out_row, top_k, top_key, top_id);
    }
  }
}
