// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 2A): Single-Launch 2D-Grid DFlash2 Split-Shard Exact BF16 Top-K Kernel
// (`banz_qwen4_df2_split_topk_bf16.c`).
//
// Replaces 21 separate 1-TPC `dsa_kpool_topk_bf16` QMAN launches (`M_lm=7 x splits=3`) with ONE
// single 2D-grid `{splits, M_lm, 1}` (`box = {1, 1, 1}`) TPC launch (-20 TPC ops per step!),
// with 0-ULP bit-identical output to `dsa_kpool_topk_bf16.c` (same monotonic BF16 order key,
// same 4-pass 16-way pure-VPU radix threshold search, same lowest-local-index tie-breaking,
// and exact compatibility with `banz_df2_topk_merge_sel_bf16.c`!).
//
// Tensor ABI (3 tensors: t0 read-only, t1..t2 outputs -> write mask {1, 2}):
//   t0  in_scores   BF16  [active_vocab, m_lm]
//   t1  out_ids     INT32 [top_k, max_ops]  row si = r*splits + s (strided 256B = 64 i32 ok)
//   t2  out_scores  BF16  [top_k, max_ops]  row si = r*splits + s (strided 256B = 128 bf16 ok)
//
// SRF ABI (5 scalars):
//   SRF 0 splits           int  shards per row (>= 1, e.g. 3)
//   SRF 1 shard_chunk_128  int  128-aligned column width per shard (> 0, e.g. 82816)
//   SRF 2 active_vocab     int  total vocab columns (> 0, e.g. 248320)
//   SRF 3 top_k            int  winners per shard (64 for DFlash2, supported [1..512])
//   SRF 4 m_lm             int  number of logit rows (7 for K=8 DFlash2)
//
// Hardware hygiene: .text < 24 KiB, 0 B .rodata, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 SW_L0CS on stores, 2 KiB SLM (`slm_idx[512]`), 0 static VLM (`small_vlm=1` ok).

#define DF2TK_SLM_MAX_K 512

static inline unsigned short df2tk_order_key_scalar(unsigned short bits) {
  if ((bits & 0x7FFFu) > 0x7F80u) return (unsigned short)0x0000u;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? (unsigned short)(~bits) : (unsigned short)(bits ^ 0x8000u);
}

static inline ushort128 df2tk_order_key_128(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 canon =
      v_u16_sel_eq_u16_b(bits, (unsigned short)0x8000u, (unsigned short)0x0000u, bits);
  const ushort128 neg_k = canon ^ (unsigned short)0xFFFFu;
  const ushort128 pos_k = canon ^ (unsigned short)0x8000u;
  const ushort128 ord =
      v_u16_sel_grt_u16_b(canon, (unsigned short)0x7FFFu, neg_k, pos_k);
  return v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0x0000u, ord);
}

static inline int64 df2tk_reduce_add_i32(int64 x,
                                         const uchar256 m4,
                                         const uchar256 m2,
                                         const uchar256 m1) {
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_i32_shuffle_b(x, m4, 0, 0);
  x = x + v_i32_shuffle_b(x, m2, 0, 0);
  return x + v_i32_shuffle_b(x, m1, 0, 0);
}

static inline int64 df2tk_widen_sum_u16(const ushort128 c) {
  const uint128 w = convert_ushort128_to_uint128(c, 0);
  return (int64)(w.v1 + w.v2);
}

static inline uint64 df2tk_reduce_or_dg16(uint64 bits,
                                          const uchar256 m4,
                                          const uchar256 m2,
                                          const uchar256 m1) {
  bits = bits | v_u32_mov_group_b(bits, 0xFFFFFFFFu,
                                  SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                  0);
  bits = bits | v_u32_shuffle_b(bits, m4, 0, 0);
  bits = bits | v_u32_shuffle_b(bits, m2, 0, 0);
  return bits | v_u32_shuffle_b(bits, m1, 0, 0);
}

typedef struct {
  unsigned int val;
  int timed_out;
} Df2TkTagRead;

typedef struct {
  unsigned int tau_key;
  int ties_allowed;
} Df2TkTauRes;

static inline Df2TkTagRead df2tk_ld_tagged_u32(__global void* addr, unsigned int tag) {
  unsigned int v = (unsigned int)s_i32_ld_g(addr);
  #pragma clang loop unroll(disable)
  for (int sp = 0; sp < 4096 && (v & 0xFFFF0000u) != tag; ++sp) {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    v = (unsigned int)s_i32_ld_g(addr);
  }
  Df2TkTagRead res;
  res.val = v & 0xFFFFu;
  res.timed_out = ((v & 0xFFFF0000u) != tag) ? 1 : 0;
  return res;
}

static inline Df2TkTagRead df2tk_ld_hibits_u32(__global void* addr,
                                               unsigned int mask,
                                               unsigned int tag) {
  unsigned int v = (unsigned int)s_i32_ld_g(addr);
  #pragma clang loop unroll(disable)
  for (int sp = 0; sp < 4096 && (v & mask) != tag; ++sp) {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    v = (unsigned int)s_i32_ld_g(addr);
  }
  Df2TkTagRead res;
  res.val = v & ~mask;
  res.timed_out = ((v & mask) != tag) ? 1 : 0;
  return res;
}

static inline Df2TkTauRes df2tk_scalar_tau(tensor in_scores,
                                           int row,
                                           int col_start,
                                           int lim,
                                           int top_k) {
  unsigned int lo = 0u;
  unsigned int hi = 65535u;
  #pragma clang loop unroll(disable)
  for (int step = 0; step < 16 && lo < hi; ++step) {
    const unsigned int mid = (lo + hi + 1u) >> 1u;
    int cnt = 0;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < lim; ++i) {
      const short raw_i16 = s_i16_ld_g(gen_addr((int5){col_start + i, row, 0, 0, 0}, in_scores));
      if ((unsigned int)df2tk_order_key_scalar((unsigned short)raw_i16) >= mid) cnt += 1;
    }
    if (cnt >= top_k) lo = mid;
    else hi = mid - 1u;
  }
  int strictly_gt = 0;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < lim; ++i) {
    const short raw_i16 = s_i16_ld_g(gen_addr((int5){col_start + i, row, 0, 0, 0}, in_scores));
    if ((unsigned int)df2tk_order_key_scalar((unsigned short)raw_i16) > lo) strictly_gt += 1;
  }
  Df2TkTauRes res;
  res.tau_key = lo;
  res.ties_allowed = top_k - strictly_gt;
  return res;
}

#define DF2TK_INC_PIVOT(KEY, THR, CNT)                                                             \
  ((CNT) = v_u16_sel_geq_u16_b((KEY), (THR), (CNT) + (unsigned short)1u, (CNT)))

#define DF2TK_SEL_BIN(J, TJ, TNEXT)                                                                \
  do {                                                                                             \
    chosen_v   = v_i32_sel_geq_i32_b((TJ), top_k, (J), chosen_v);                                  \
    next_above = v_i32_sel_geq_i32_b((TJ), top_k, (TNEXT), next_above);                            \
  } while (0)

void main(tensor in_scores,
          tensor out_ids,
          tensor out_scores,
          int splits,
          int shard_chunk_128,
          int active_vocab,
          int top_k,
          int m_lm) {
  if (splits <= 0 || shard_chunk_128 <= 0 || (shard_chunk_128 & 127) != 0 ||
      active_vocab <= 0 || top_k <= 0 || m_lm <= 0) {
    return;
  }
  const int in_v   = (int)get_dim_size(in_scores, 0);
  const int in_r   = (int)get_dim_size(in_scores, 1);
  const int out_k  = s_i32_min((int)get_dim_size(out_ids, 0), (int)get_dim_size(out_scores, 0));
  const int out_op = s_i32_min((int)get_dim_size(out_ids, 1), (int)get_dim_size(out_scores, 1));
  if (active_vocab > in_v || m_lm > in_r || top_k > out_k || m_lm * splits > out_op) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int s_beg = s_i32_max(beg[0], 0);
  const int s_end = s_i32_min(end[0], splits);
  const int r_beg = s_i32_max(beg[1], 0);
  const int r_end = s_i32_min(end[1], m_lm);
  if (s_beg >= s_end || r_beg >= r_end) return;

  const bf16 neg_inf_bf = (bf16)(-1.0f / 0.0f);
  const bfloat128 neg_inf_v = (bfloat128)neg_inf_bf;
  const uint64 lanes_u = read_lane_id_4b_b();
  const int64 lanes32 = (int64)lanes_u;
  const ushort128 lanes16 = (ushort128)read_lane_id_2b_b();
  const uint64 g = lanes_u & 7u;
  const uint64 grp_bit = (lanes_u & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g ^ 1u)) * 0x01010101u);
  const uint64 bit_weight = (uint64)1u << (lanes_u & 15u);

  int slm_idx[DF2TK_SLM_MAX_K];

  #pragma clang loop unroll(disable)
  for (int row = r_beg; row < r_end; ++row) {
    #pragma clang loop unroll(disable)
    for (int sh = s_beg; sh < s_end; ++sh) {
      const int col_start = sh * shard_chunk_128;
      const int rem = active_vocab - col_start;
      const int lim = (rem > 0) ? s_i32_min(shard_chunk_128, rem) : 0;
      const int si = row * splits + sh;

      if (lim <= top_k) {
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i + 128 <= lim; i += 128) {
          const bfloat128 sc = v_bf16_ld_tnsr_b((int5){col_start + i, row, 0, 0, 0}, in_scores);
          v_bf16_st_tnsr((int5){i, si, 0, 0, 0}, out_scores, sc, 0);
          v_i32_st_tnsr((int5){i,      si, 0, 0, 0}, out_ids, lanes32 + i, 0);
          v_i32_st_tnsr((int5){i + 64, si, 0, 0, 0}, out_ids, lanes32 + (i + 64), 0);
        }
        #pragma clang loop unroll(disable)
        for (; i < lim; ++i) {
          const bf16 sc = s_bf16_ld_g(gen_addr((int5){col_start + i, row, 0, 0, 0}, in_scores));
          s_i32_st_g(gen_addr((int5){i, si, 0, 0, 0}, out_ids), i);
          s_bf16_st_g(gen_addr((int5){i, si, 0, 0, 0}, out_scores), sc);
        }
        int p = lim;
        #pragma clang loop unroll(disable)
        for (; p + 128 <= top_k; p += 128) {
          v_bf16_st_tnsr((int5){p, si, 0, 0, 0}, out_scores, neg_inf_v, 0);
          v_i32_st_tnsr((int5){p,      si, 0, 0, 0}, out_ids, (int64)-1, 0);
          v_i32_st_tnsr((int5){p + 64, si, 0, 0, 0}, out_ids, (int64)-1, 0);
        }
        #pragma clang loop unroll(disable)
        for (; p < top_k; ++p) {
          s_i32_st_g(gen_addr((int5){p, si, 0, 0, 0}, out_ids), -1);
          s_bf16_st_g(gen_addr((int5){p, si, 0, 0, 0}, out_scores), neg_inf_bf);
        }
        cache_flush(0);
        continue;
      }

      const int full_end = lim & ~127;
      const int tail = lim - full_end;

      if (top_k >= 64 && top_k <= DF2TK_SLM_MAX_K) {
        int cw = 0;
        #pragma clang loop unroll(disable)
        for (; cw + 64 <= top_k; cw += 64) {
          v_i32_st_tnsr((int5){cw, si, 0, 0, 0}, out_ids, (int64)0, 0);
        }
        if (cw < top_k) {
          v_i32_st_tnsr_partial((int5){cw, si, 0, 0, 0}, out_ids, (int64)0,
                                (char)(top_k - cw - 1), 0);
        }
      } else {
        v_i32_st_tnsr_partial((int5){0, si, 0, 0, 0}, out_ids, (int64)0,
                              (char)((top_k >= 2) ? 1 : 0), 0);
      }

      ushort128 lo_v = (unsigned short)0u;
      int64 above_hi_v = 0;

      #pragma clang loop unroll(disable)
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 12 - (pass << 2);
        const unsigned short step = (unsigned short)(1u << (unsigned int)shift);
        const ushort128 t1  = lo_v + (unsigned short)(step * 1u);
        const ushort128 t2  = lo_v + (unsigned short)(step * 2u);
        const ushort128 t3  = lo_v + (unsigned short)(step * 3u);
        const ushort128 t4  = lo_v + (unsigned short)(step * 4u);
        const ushort128 t5  = lo_v + (unsigned short)(step * 5u);
        const ushort128 t6  = lo_v + (unsigned short)(step * 6u);
        const ushort128 t7  = lo_v + (unsigned short)(step * 7u);
        const ushort128 t8  = lo_v + (unsigned short)(step * 8u);
        const ushort128 t9  = lo_v + (unsigned short)(step * 9u);
        const ushort128 t10 = lo_v + (unsigned short)(step * 10u);
        const ushort128 t11 = lo_v + (unsigned short)(step * 11u);
        const ushort128 t12 = lo_v + (unsigned short)(step * 12u);
        const ushort128 t13 = lo_v + (unsigned short)(step * 13u);
        const ushort128 t14 = lo_v + (unsigned short)(step * 14u);
        const ushort128 t15 = lo_v + (unsigned short)(step * 15u);

        int64 tot1  = 0, tot2  = 0, tot3  = 0, tot4  = 0, tot5  = 0;
        int64 tot6  = 0, tot7  = 0, tot8  = 0, tot9  = 0, tot10 = 0;
        int64 tot11 = 0, tot12 = 0, tot13 = 0, tot14 = 0, tot15 = 0;

        const int n_chunks_512k =
            (full_end > 0) ? (int)(((unsigned int)full_end + 524287u) >> 19u) : 0;
        #pragma clang loop unroll(disable)
        for (int ch = 0; ch < n_chunks_512k; ++ch) {
          const int blk_base = ch << 19;
          const int blk_end = ((unsigned int)(full_end - blk_base) < 524288u)
                                  ? full_end
                                  : (blk_base + 524288);
          ushort128 c1  = 0, c2  = 0, c3  = 0, c4  = 0, c5  = 0;
          ushort128 c6  = 0, c7  = 0, c8  = 0, c9  = 0, c10 = 0;
          ushort128 c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;

          int5 coord = {col_start + blk_base, row, 0, 0, 0};
          #pragma clang loop unroll(disable)
          for (int i = blk_base; i < blk_end; i += 128) {
            const ushort128 raw = (ushort128)v_bf16_ld_tnsr_b(coord, in_scores);
            coord[0] += 128;
            const ushort128 key = df2tk_order_key_128(raw);
            DF2TK_INC_PIVOT(key, t1,  c1);
            DF2TK_INC_PIVOT(key, t2,  c2);
            DF2TK_INC_PIVOT(key, t3,  c3);
            DF2TK_INC_PIVOT(key, t4,  c4);
            DF2TK_INC_PIVOT(key, t5,  c5);
            DF2TK_INC_PIVOT(key, t6,  c6);
            DF2TK_INC_PIVOT(key, t7,  c7);
            DF2TK_INC_PIVOT(key, t8,  c8);
            DF2TK_INC_PIVOT(key, t9,  c9);
            DF2TK_INC_PIVOT(key, t10, c10);
            DF2TK_INC_PIVOT(key, t11, c11);
            DF2TK_INC_PIVOT(key, t12, c12);
            DF2TK_INC_PIVOT(key, t13, c13);
            DF2TK_INC_PIVOT(key, t14, c14);
            DF2TK_INC_PIVOT(key, t15, c15);
          }

          tot1  += df2tk_widen_sum_u16(c1);
          tot2  += df2tk_widen_sum_u16(c2);
          tot3  += df2tk_widen_sum_u16(c3);
          tot4  += df2tk_widen_sum_u16(c4);
          tot5  += df2tk_widen_sum_u16(c5);
          tot6  += df2tk_widen_sum_u16(c6);
          tot7  += df2tk_widen_sum_u16(c7);
          tot8  += df2tk_widen_sum_u16(c8);
          tot9  += df2tk_widen_sum_u16(c9);
          tot10 += df2tk_widen_sum_u16(c10);
          tot11 += df2tk_widen_sum_u16(c11);
          tot12 += df2tk_widen_sum_u16(c12);
          tot13 += df2tk_widen_sum_u16(c13);
          tot14 += df2tk_widen_sum_u16(c14);
          tot15 += df2tk_widen_sum_u16(c15);
        }

        if (tail > 0) {
          const ushort128 raw = (ushort128)v_bf16_ld_tnsr_partial_b(
              (int5){col_start + full_end, row, 0, 0, 0}, in_scores, (char)(tail - 1), 0);
          const ushort128 key = v_u16_sel_less_u16_b(
              lanes16, (unsigned short)tail, df2tk_order_key_128(raw), (unsigned short)0u);
          ushort128 c1  = 0, c2  = 0, c3  = 0, c4  = 0, c5  = 0;
          ushort128 c6  = 0, c7  = 0, c8  = 0, c9  = 0, c10 = 0;
          ushort128 c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;
          DF2TK_INC_PIVOT(key, t1,  c1);
          DF2TK_INC_PIVOT(key, t2,  c2);
          DF2TK_INC_PIVOT(key, t3,  c3);
          DF2TK_INC_PIVOT(key, t4,  c4);
          DF2TK_INC_PIVOT(key, t5,  c5);
          DF2TK_INC_PIVOT(key, t6,  c6);
          DF2TK_INC_PIVOT(key, t7,  c7);
          DF2TK_INC_PIVOT(key, t8,  c8);
          DF2TK_INC_PIVOT(key, t9,  c9);
          DF2TK_INC_PIVOT(key, t10, c10);
          DF2TK_INC_PIVOT(key, t11, c11);
          DF2TK_INC_PIVOT(key, t12, c12);
          DF2TK_INC_PIVOT(key, t13, c13);
          DF2TK_INC_PIVOT(key, t14, c14);
          DF2TK_INC_PIVOT(key, t15, c15);
          tot1  += df2tk_widen_sum_u16(c1);
          tot2  += df2tk_widen_sum_u16(c2);
          tot3  += df2tk_widen_sum_u16(c3);
          tot4  += df2tk_widen_sum_u16(c4);
          tot5  += df2tk_widen_sum_u16(c5);
          tot6  += df2tk_widen_sum_u16(c6);
          tot7  += df2tk_widen_sum_u16(c7);
          tot8  += df2tk_widen_sum_u16(c8);
          tot9  += df2tk_widen_sum_u16(c9);
          tot10 += df2tk_widen_sum_u16(c10);
          tot11 += df2tk_widen_sum_u16(c11);
          tot12 += df2tk_widen_sum_u16(c12);
          tot13 += df2tk_widen_sum_u16(c13);
          tot14 += df2tk_widen_sum_u16(c14);
          tot15 += df2tk_widen_sum_u16(c15);
        }

        tot1  = df2tk_reduce_add_i32(tot1,  m4, m2, m1);
        tot2  = df2tk_reduce_add_i32(tot2,  m4, m2, m1);
        tot3  = df2tk_reduce_add_i32(tot3,  m4, m2, m1);
        tot4  = df2tk_reduce_add_i32(tot4,  m4, m2, m1);
        tot5  = df2tk_reduce_add_i32(tot5,  m4, m2, m1);
        tot6  = df2tk_reduce_add_i32(tot6,  m4, m2, m1);
        tot7  = df2tk_reduce_add_i32(tot7,  m4, m2, m1);
        tot8  = df2tk_reduce_add_i32(tot8,  m4, m2, m1);
        tot9  = df2tk_reduce_add_i32(tot9,  m4, m2, m1);
        tot10 = df2tk_reduce_add_i32(tot10, m4, m2, m1);
        tot11 = df2tk_reduce_add_i32(tot11, m4, m2, m1);
        tot12 = df2tk_reduce_add_i32(tot12, m4, m2, m1);
        tot13 = df2tk_reduce_add_i32(tot13, m4, m2, m1);
        tot14 = df2tk_reduce_add_i32(tot14, m4, m2, m1);
        tot15 = df2tk_reduce_add_i32(tot15, m4, m2, m1);

        int64 chosen_v = 0;
        int64 next_above = tot1;
        DF2TK_SEL_BIN(1,  tot1,  tot2);
        DF2TK_SEL_BIN(2,  tot2,  tot3);
        DF2TK_SEL_BIN(3,  tot3,  tot4);
        DF2TK_SEL_BIN(4,  tot4,  tot5);
        DF2TK_SEL_BIN(5,  tot5,  tot6);
        DF2TK_SEL_BIN(6,  tot6,  tot7);
        DF2TK_SEL_BIN(7,  tot7,  tot8);
        DF2TK_SEL_BIN(8,  tot8,  tot9);
        DF2TK_SEL_BIN(9,  tot9,  tot10);
        DF2TK_SEL_BIN(10, tot10, tot11);
        DF2TK_SEL_BIN(11, tot11, tot12);
        DF2TK_SEL_BIN(12, tot12, tot13);
        DF2TK_SEL_BIN(13, tot13, tot14);
        DF2TK_SEL_BIN(14, tot14, tot15);
        DF2TK_SEL_BIN(15, tot15, above_hi_v);

        above_hi_v = next_above;
        const ushort128 ch16 =
            (ushort128)convert_int128_to_short128((int128){chosen_v, chosen_v}, 0);
        lo_v = lo_v + (ch16 << (unsigned short)shift);
      }

      const ushort128 tau_key_v = lo_v;
      const int64 ties_v = (int64)top_k - above_hi_v;

      if (top_k >= 64 && top_k <= DF2TK_SLM_MAX_K) {
        const int win_words = top_k >> 1;
        const int win_elems = win_words << 4;
        const int num_wins = (lim + win_elems - 1) / win_elems;
        int out_pos = 0;
        int ties_allowed = top_k;
        int timed_out = 0;
        int last_n_words = 0;
        unsigned int last_tag = 0xA5A50000u;

        // Read `ties_v` via tagged single-word handoff (slot 0) before Pass 5 windows.
        const int64 ties_tag = (int64)(((uint64)ties_v & 0x0FFFFFFFu) | 0xC0000000u);
        v_i32_st_tnsr_partial((int5){0, si, 0, 0, 0}, out_ids, ties_tag, 0, 0);
        cache_invalidate(SW_D | SW_RST_D_PREF);
        const Df2TkTagRead tr0 = df2tk_ld_hibits_u32(
            gen_addr((int5){0, si, 0, 0, 0}, out_ids), 0xF0000000u, 0xC0000000u);
        if (tr0.timed_out) {
          timed_out = 1;
        } else {
          ties_allowed = (int)tr0.val;
        }

        #pragma clang loop unroll(disable)
        for (int wi = 0; wi < num_wins && out_pos < top_k && !timed_out; ++wi) {
          const int w_base = wi * win_elems;
          const int w_len = s_i32_min(win_elems, lim - w_base);
          const int n_words = (w_len + 15) >> 4;
          const unsigned int tag = ((wi & 1) == 0) ? 0xA5A50000u : 0x5A5A0000u;
          const uint64 tag_v = (uint64)tag;
          last_n_words = n_words;
          last_tag = tag;

          int pack_base_w = 0;
          uint64 gt_pack = tag_v;
          uint64 eq_pack = tag_v;
          #pragma clang loop unroll(disable)
          for (int w_off = 0; w_off < w_len; w_off += 128) {
            const int valid = s_i32_min(128, w_len - w_off);
            const ushort128 raw = (valid == 128)
                ? (ushort128)v_bf16_ld_tnsr_b((int5){col_start + w_base + w_off, row, 0, 0, 0}, in_scores)
                : (ushort128)v_bf16_ld_tnsr_partial_b(
                      (int5){col_start + w_base + w_off, row, 0, 0, 0}, in_scores, (char)(valid - 1), 0);
            const ushort128 key = df2tk_order_key_128(raw);
            ushort128 gt_u = v_u16_sel_grt_u16_b(key, tau_key_v, (unsigned short)1u, (unsigned short)0u);
            ushort128 eq_u = v_u16_sel_eq_u16_b(key, tau_key_v, (unsigned short)1u, (unsigned short)0u);
            if (valid < 128) {
              gt_u = v_u16_sel_less_u16_b(lanes16, (unsigned short)valid, gt_u, (unsigned short)0u);
              eq_u = v_u16_sel_less_u16_b(lanes16, (unsigned short)valid, eq_u, (unsigned short)0u);
            }
            const uint128 gt_w = convert_ushort128_to_uint128(gt_u, SW_LINEAR);
            const uint128 eq_w = convert_ushort128_to_uint128(eq_u, SW_LINEAR);
            const uint64 gt_lo = df2tk_reduce_or_dg16(gt_w.v1 * bit_weight, m4, m2, m1);
            const uint64 gt_hi = df2tk_reduce_or_dg16(gt_w.v2 * bit_weight, m4, m2, m1);
            const uint64 eq_lo = df2tk_reduce_or_dg16(eq_w.v1 * bit_weight, m4, m2, m1);
            const uint64 eq_hi = df2tk_reduce_or_dg16(eq_w.v2 * bit_weight, m4, m2, m1);

            const int w_idx = (w_off >> 4) - pack_base_w;
            const uint64 l0 = (uint64)w_idx;
            const uint64 l1 = (uint64)(w_idx + 1);
            const uint64 l2 = (uint64)(w_idx + 2);
            const uint64 l3 = (uint64)(w_idx + 3);
            const uint64 l4 = (uint64)(w_idx + 4);
            const uint64 l5 = (uint64)(w_idx + 5);
            const uint64 l6 = (uint64)(w_idx + 6);
            const uint64 l7 = (uint64)(w_idx + 7);
            const uint64 g0 = (uint64)v_u32_mov_dual_group_all_b(gt_lo, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g1 = (uint64)v_u32_mov_dual_group_all_b(gt_lo, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g2 = (uint64)v_u32_mov_dual_group_all_b(gt_lo, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g3 = (uint64)v_u32_mov_dual_group_all_b(gt_lo, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g4 = (uint64)v_u32_mov_dual_group_all_b(gt_hi, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g5 = (uint64)v_u32_mov_dual_group_all_b(gt_hi, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g6 = (uint64)v_u32_mov_dual_group_all_b(gt_hi, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 g7 = (uint64)v_u32_mov_dual_group_all_b(gt_hi, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0) | tag_v;
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l0, g0, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l1, g1, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l2, g2, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l3, g3, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l4, g4, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l5, g5, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l6, g6, gt_pack);
            gt_pack = v_u32_sel_eq_u32_b(lanes_u, l7, g7, gt_pack);

            const uint64 e0 = (uint64)v_u32_mov_dual_group_all_b(eq_lo, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e1 = (uint64)v_u32_mov_dual_group_all_b(eq_lo, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e2 = (uint64)v_u32_mov_dual_group_all_b(eq_lo, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e3 = (uint64)v_u32_mov_dual_group_all_b(eq_lo, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e4 = (uint64)v_u32_mov_dual_group_all_b(eq_hi, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e5 = (uint64)v_u32_mov_dual_group_all_b(eq_hi, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e6 = (uint64)v_u32_mov_dual_group_all_b(eq_hi, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0) | tag_v;
            const uint64 e7 = (uint64)v_u32_mov_dual_group_all_b(eq_hi, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0) | tag_v;
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l0, e0, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l1, e1, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l2, e2, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l3, e3, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l4, e4, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l5, e5, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l6, e6, eq_pack);
            eq_pack = v_u32_sel_eq_u32_b(lanes_u, l7, e7, eq_pack);

            if (w_idx + 8 >= 64 || w_off + 128 >= w_len) {
              const int store_w = s_i32_min(64, n_words - pack_base_w);
              if (store_w == 64) {
                v_i32_st_tnsr((int5){pack_base_w,             si, 0, 0, 0}, out_ids, (int64)gt_pack, 0);
                v_i32_st_tnsr((int5){win_words + pack_base_w, si, 0, 0, 0}, out_ids, (int64)eq_pack, 0);
              } else if (store_w > 0) {
                const char sc = (char)(store_w - 1);
                v_i32_st_tnsr_partial((int5){pack_base_w,             si, 0, 0, 0}, out_ids, (int64)gt_pack, sc, 0);
                v_i32_st_tnsr_partial((int5){win_words + pack_base_w, si, 0, 0, 0}, out_ids, (int64)eq_pack, sc, 0);
              }
              pack_base_w += 64;
              gt_pack = tag_v;
              eq_pack = tag_v;
            }
          }

          cache_invalidate(SW_D | SW_RST_D_PREF);

          #pragma clang loop unroll(disable)
          for (int w = 0; w < n_words && out_pos < top_k; ++w) {
            const Df2TkTagRead ra = df2tk_ld_tagged_u32(gen_addr((int5){w, si, 0, 0, 0}, out_ids), tag);
            timed_out |= ra.timed_out;
            unsigned int a = ra.val;
            unsigned int b = 0u;
            if (!timed_out && ties_allowed > 0) {
              const Df2TkTagRead rb =
                  df2tk_ld_tagged_u32(gen_addr((int5){win_words + w, si, 0, 0, 0}, out_ids), tag);
              timed_out |= rb.timed_out;
              b = rb.val;
            }
            if (timed_out) break;
            if ((a | b) == 0u) continue;
            const int elem_base = w_base + (w << 4);
            while ((a != 0u || (b != 0u && ties_allowed > 0)) && out_pos < top_k) {
              const unsigned int ba = (a != 0u) ? (unsigned int)s_u32_find_first(a, SW_FIND_ONE | SW_LSB) : 32u;
              const unsigned int bb = (b != 0u && ties_allowed > 0)
                                          ? (unsigned int)s_u32_find_first(b, SW_FIND_ONE | SW_LSB)
                                          : 32u;
              unsigned int bit;
              if (bb < ba) {
                bit = bb;
                ties_allowed -= 1;
                b &= (b - 1u);
              } else {
                bit = ba;
                a &= (a - 1u);
              }
              slm_idx[out_pos] = elem_base + (int)bit;
              out_pos += 1;
            }
          }
        }

        #pragma clang loop unroll(disable)
        for (int cw = 0; cw < last_n_words && !timed_out; cw += 64) {
          const int probe = s_i32_min(cw + 63, last_n_words - 1);
          timed_out |= df2tk_ld_tagged_u32(gen_addr((int5){probe, si, 0, 0, 0}, out_ids), last_tag).timed_out;
          if (!timed_out) {
            timed_out |= df2tk_ld_tagged_u32(
                             gen_addr((int5){win_words + probe, si, 0, 0, 0}, out_ids), last_tag)
                             .timed_out;
          }
        }

        if (!timed_out && out_pos == top_k) {
          #pragma clang loop unroll(disable)
          for (int k = 0; k < out_pos; ++k) {
            const int idx = slm_idx[k];
            const short sc_i16 = s_i16_ld_g(gen_addr((int5){col_start + idx, row, 0, 0, 0}, in_scores));
            s_i32_st_g(gen_addr((int5){k, si, 0, 0, 0}, out_ids), idx);
            s_i16_st_g(gen_addr((int5){k, si, 0, 0, 0}, out_scores), sc_i16);
          }
          cache_flush(0);
          continue;
        }
      }

      // Exact fallback emit if top_k < 64, > 512, or Pass 5 tag wait timed out.
      const int64 tau32 = (int64)((convert_ushort128_to_uint128(tau_key_v, 0).v1 & 0xFFFFu) | 0xC3C30000u);
      v_i32_st_tnsr_partial((int5){0, si, 0, 0, 0}, out_ids, tau32, 0, 0);
      if (top_k >= 2) {
        const int64 ties_tag = (int64)(((uint64)ties_v & 0x0FFFFFFFu) | 0xC0000000u);
        v_i32_st_tnsr_partial((int5){1, si, 0, 0, 0}, out_ids, ties_tag, 0, 0);
      }
      cache_invalidate(SW_D | SW_RST_D_PREF);
      const Df2TkTagRead tau_rd =
          df2tk_ld_tagged_u32(gen_addr((int5){0, si, 0, 0, 0}, out_ids), 0xC3C30000u);
      int fb_timed_out = tau_rd.timed_out;
      unsigned short tau_key = (unsigned short)tau_rd.val;
      int ties_allowed = 1;
      if (!fb_timed_out && top_k >= 2) {
        const Df2TkTagRead tr = df2tk_ld_hibits_u32(
            gen_addr((int5){1, si, 0, 0, 0}, out_ids), 0xF0000000u, 0xC0000000u);
        fb_timed_out |= tr.timed_out;
        ties_allowed = (int)tr.val;
      }
      if (fb_timed_out) {
        const Df2TkTauRes exact = df2tk_scalar_tau(in_scores, row, col_start, lim, top_k);
        tau_key = (unsigned short)exact.tau_key;
        ties_allowed = exact.ties_allowed;
      }
      int out_pos = 0;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < lim && out_pos < top_k; ++i) {
        const short raw_i16 = s_i16_ld_g(gen_addr((int5){col_start + i, row, 0, 0, 0}, in_scores));
        const unsigned short key = df2tk_order_key_scalar((unsigned short)raw_i16);
        if (key > tau_key) {
          s_i32_st_g(gen_addr((int5){out_pos, si, 0, 0, 0}, out_ids), i);
          s_i16_st_g(gen_addr((int5){out_pos, si, 0, 0, 0}, out_scores), raw_i16);
          out_pos += 1;
        } else if (key == tau_key && ties_allowed > 0) {
          s_i32_st_g(gen_addr((int5){out_pos, si, 0, 0, 0}, out_ids), i);
          s_i16_st_g(gen_addr((int5){out_pos, si, 0, 0, 0}, out_scores), raw_i16);
          out_pos += 1;
          ties_allowed -= 1;
        }
      }
      cache_flush(0);
    }
  }
}
