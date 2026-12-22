// DeepSeek V4.1 indexer selection of one row's reduced scores (model.py Indexer.forward top-k, and
// select_candidate_blocks on the candidate source layer) into slot bitmaps for banz_dsv41_idx_emit_i32.
// Mode 0 (top-k list): the items are the row's slots s < n, valued scores[s, r]; K = min(topk, C).
// Mode 1 (candidate blocks): the items are the blocks j of 8 slots below ceil(C / 8), valued the max of their slots
//   (NaN when a slot is NaN, slots from C on are -inf), the last block pinned to +inf; K = min(topk, blocks). A
//   selected block is kept when its value is above -inf (model.py drops NaN and -inf picks).
// Order (CUDA's topk as P2's cuda_order_topk models it): NaN above +inf, then value descending with -0 equal to +0,
//   the lowest slot first on ties. Selected: the items ordered above T (the K-th item) and the first m items equal
//   to T. T comes from eight 4-way radix steps over the 16 bit BF16 order keys; NaN items are counted, not keyed.
// Reach: C = (pos + 1) / ratio; mode 0 n = C, or 8 * min(ceil(C / 8), mc) with candidates; mode 1 n = C.
// Outputs: bits I32 [W, R], W >= 64 * ceil(S / 1024): word 64 b + 8 g + c covers slots 1024 b + 128 c + 16 g + i,
//   bit i when the slot is above T, bit 16 + i when it is equal to T and may be taken (mode 1 marks a block at its
//   first slot); summ I32 [Ws, R], Ws >= 64 * ceil(S / 16384): bit L % 16 of word 64 (b / 16) + 16 (L / 16) + b % 16
//   is set when word L of batch b is not zero; meta I32 [64, R]: m, K, n, the count above T. Words past n are
//   not written.
// Tensors: scores BF16 [S, R], positions I32 [R] (-1: padding row, untouched), bits, summ, meta.
// SRFs: mode, ratio, use_cand, topk, mc. Index space {1, R}: one member per row.
// Refused launches write nothing (S not a multiple of 128, small bits, summ or meta, mode or use_cand not 0 or 1,
//   ratio or topk below 1); a row whose reach passes S gets meta K = 0 and no bitmap.
#include "banz_dsv4_lanes.h"

static inline float64 sel_f32_bits(unsigned int b) {
  const uint64 v = b;
  return (float64)v;
}

// Order key (as an FP32 integer) back to its BF16 value, keys clamped to -inf .. +inf.
static inline float64 sel_key_value(float64 k) {
  const int64 ki = v_convert_f32_to_i32_b(v_f32_min_b(v_f32_max_b(k, -32641.0f), 32640.0f), SW_RHNE);
  return (float64)((ki ^ ((ki >> 31) & 0x7FFF)) << 16);
}

// Mode 1: lanes 4 j .. 4 j + 3 hold block j's 8 slots; block j's value goes to lane 4 j, -inf elsewhere.
static float128 sel_block_items(float128 x, int c, int pinned) {
  const float64 ninf = sel_f32_bits(0xFF800000u);
  float64 nan = v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, 1.0f) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, 1.0f);
  float64 mx = v_f32_max_b(v_f32_sel_eq_f32_b(x.v1, x.v1, x.v1, ninf), v_f32_sel_eq_f32_b(x.v2, x.v2, x.v2, ninf));
  nan = nan + v_f32_shuffle_b(nan, dsv4_xor_mask(1u), 0, 0);
  nan = nan + v_f32_shuffle_b(nan, dsv4_xor_mask(2u), 0, 0);
  mx = v_f32_max_b(mx, v_f32_shuffle_b(mx, dsv4_xor_mask(1u), 0, 0));
  mx = v_f32_max_b(mx, v_f32_shuffle_b(mx, dsv4_xor_mask(2u), 0, 0));
  const uint64 lid = read_lane_id_4b_b();
  float64 v = v_f32_sel_grt_f32_b(nan, 0.0f, sel_f32_bits(0x7FC00000u), mx);
  v = v_f32_sel_eq_u32_b((lid >> 2u) + (unsigned int)(16 * c), (unsigned int)pinned, sel_f32_bits(0x7F800000u), v);
  x.v1 = v_f32_sel_eq_u32_b(lid & 3u, 0u, v, ninf);
  x.v2 = ninf;
  return x;
}

#define SEL_VLM_MAX_CH 256

// Chunk c (slots 128 c ..) as items: v1 the even slots, v2 the odd ones, slots from n on -inf (mode 0).
static float128 sel_items_from_raw(bfloat128 raw, int c, int n, int mode, int pinned) {
  float128 x = v_convert_bf16_to_f32_all_b(raw, 0);
  const int64 s = (int64)(read_lane_id_4b_b() << 1u) + 128 * c;
  x.v1 = v_f32_sel_less_i32_b(s, n, x.v1, sel_f32_bits(0xFF800000u));
  x.v2 = v_f32_sel_less_i32_b(s + 1, n, x.v2, sel_f32_bits(0xFF800000u));
  return mode ? sel_block_items(x, c, pinned) : x;
}

static float128 sel_items(int row, int c, int n, int mode, int pinned, tensor scores) {
  const int5 at = {128 * c, row, 0, 0, 0};
  return sel_items_from_raw(v_bf16_ld_tnsr_b(at, scores), c, n, mode, pinned);
}

static inline float64 sel_ge(float128 x, float64 v) {
  return v_f32_sel_geq_f32_b(x.v1, v, 1.0f, 0.0f) + v_f32_sel_geq_f32_b(x.v2, v, 1.0f, 0.0f);
}

static inline float64 sel_nan(float128 x) {
  return v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, 1.0f) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, 1.0f);
}

// One 4-way radix step: lo moves to the highest of its 3 pivots whose count of items at or above it, plus the NaN
// items, still reaches K. Returns {lo, NaN count}.
static float128 sel_radix_step(float64 lo, float step, float64 kk, int row, int nch, int n, int mode, int pinned,
                               tensor scores, int use_vlm, int fill_vlm, __local__ bfloat128 *vlm_raw,
                               __local__ float64 *vlm_blk) {
  const float64 p1 = lo + step, p2 = p1 + step, p3 = p2 + step;
  const float64 v1 = sel_key_value(p1), v2 = sel_key_value(p2), v3 = sel_key_value(p3);
  const float64 ninf = sel_f32_bits(0xFF800000u);
  float64 c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, cn = 0.0f;
  for (int c = 0; c < nch; ++c) {
    float128 x;
    if (use_vlm) {
      if (fill_vlm) {
        const int5 at = {128 * c, row, 0, 0, 0};
        const bfloat128 raw = v_bf16_ld_tnsr_b(at, scores);
        x = sel_items_from_raw(raw, c, n, mode, pinned);
        if (mode) {
          vlm_blk[c] = x.v1;
        } else {
          vlm_raw[c] = raw;
        }
      } else if (mode) {
        x.v1 = vlm_blk[c];
        x.v2 = ninf;
      } else {
        x = sel_items_from_raw(vlm_raw[c], c, n, 0, pinned);
      }
    } else {
      x = sel_items(row, c, n, mode, pinned, scores);
    }
    c1 = c1 + sel_ge(x, v1);
    c2 = c2 + sel_ge(x, v2);
    c3 = c3 + sel_ge(x, v3);
    cn = cn + sel_nan(x);
  }
  float128 r;
  r.v2 = dsv4_all_add(cn);
  const float64 kp = kk - r.v2;
  r.v1 = v_f32_sel_geq_f32_b(dsv4_all_add(c1), kp, p1, lo);
  r.v1 = v_f32_sel_geq_f32_b(dsv4_all_add(c2), kp, p2, r.v1);
  r.v1 = v_f32_sel_geq_f32_b(dsv4_all_add(c3), kp, p3, r.v1);
  return r;
}

static inline float64 sel_grp8_add(float64 x) {
  x = x + v_f32_shuffle_b(x, dsv4_xor_mask(4u), 0, 0);
  x = x + v_f32_shuffle_b(x, dsv4_xor_mask(2u), 0, 0);
  return x + v_f32_shuffle_b(x, dsv4_xor_mask(1u), 0, 0);
}

// Chunk words in every lane of each 8 lane group g: bits of slots 16 g + i (above T low, equal to T high).
// f.v1 scales the NaN bits into the above word, f.v2 into the equal word; qe keeps (1) or drops (0) equal bits.
static int64 sel_chunk_word(float128 x, float64 T, float128 f, float64 qe) {
  const uint64 lid = read_lane_id_4b_b();
  const float64 b0 = (float64)((((lid & 7u) << 1u) + 127u) << 23u), b1 = b0 + b0;
  float64 g = v_f32_sel_grt_f32_b(x.v1, T, b0, 0.0f) + v_f32_sel_grt_f32_b(x.v2, T, b1, 0.0f);
  float64 e = v_f32_sel_eq_f32_b(x.v1, T, b0, 0.0f) + v_f32_sel_eq_f32_b(x.v2, T, b1, 0.0f);
  const float64 nn = v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, b0) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, b1);
  g = sel_grp8_add(g + nn * f.v1);
  e = sel_grp8_add(e * qe + nn * f.v2);
  return v_convert_f32_to_i32_b(g, SW_RHNE) | (v_convert_f32_to_i32_b(e, SW_RHNE) << 16);
}

// Batch b's nonzero word flags, 16 per dual group, kept at lane 16 dg + b % 16 of the summary vector.
static float64 sel_place_flags(float64 sacc, int64 acc, int b) {
  const uint64 lid = read_lane_id_4b_b();
  const float64 bit = (float64)(((lid & 15u) + 127u) << 23u);
  const float64 f = dsv4_dg_add(v_f32_sel_eq_u32_b((uint64)acc, 0u, 0.0f, bit));
  return v_f32_sel_eq_u32_b(lid & 15u, (unsigned int)(b & 15), f, sacc);
}

// The bitmap pass: words, summaries and the count of non-NaN items above T.
static float64 sel_emit_pass(int row, int nch, int n, int mode, int pinned, float64 T, float128 f, float64 qe,
                             tensor scores, tensor bits, tensor summ, int use_vlm, __local__ bfloat128 *vlm_raw,
                             __local__ float64 *vlm_blk) {
  const float64 ninf = sel_f32_bits(0xFF800000u);
  float64 cg = 0.0f, sacc = 0.0f;
  int64 acc = 0;
  for (int c = 0; c < nch; ++c) {
    float128 x;
    if (use_vlm) {
      if (mode) {
        x.v1 = vlm_blk[c];
        x.v2 = ninf;
      } else {
        x = sel_items_from_raw(vlm_raw[c], c, n, 0, pinned);
      }
    } else {
      x = sel_items(row, c, n, mode, pinned, scores);
    }
    cg = cg + v_f32_sel_grt_f32_b(x.v1, T, 1.0f, 0.0f) + v_f32_sel_grt_f32_b(x.v2, T, 1.0f, 0.0f);
    acc = v_i32_sel_eq_i32_b((int64)(read_lane_id_4b_b() & 7u), c & 7, sel_chunk_word(x, T, f, qe), acc);
    if ((c & 7) != 7 && c != nch - 1) continue;
    const int b = c >> 3;
    const int5 wb = {64 * b, row, 0, 0, 0}, ws = {64 * (b >> 4), row, 0, 0, 0};
    v_i32_st_tnsr(wb, bits, acc);
    sacc = sel_place_flags(sacc, acc, b);
    acc = 0;
    if ((b & 15) == 15 || c == nch - 1) v_i32_st_tnsr(ws, summ, v_convert_f32_to_i32_b(sacc, SW_RHNE));
    if ((b & 15) == 15) sacc = 0.0f;
  }
  return dsv4_all_add(cg);
}

static void sel_store_meta(int row, float64 m, int K, int n, float64 cnt, tensor meta) {
  const uint64 lid = read_lane_id_4b_b();
  float64 v = v_f32_sel_eq_u32_b(lid, 0u, m, cnt);
  v = v_f32_sel_eq_u32_b(lid, 1u, (float)K, v);
  v = v_f32_sel_eq_u32_b(lid, 2u, (float)n, v);
  const int5 c = {0, row, 0, 0, 0};
  v_i32_st_tnsr(c, meta, v_convert_f32_to_i32_b(v, SW_RHNE));
}

// Threshold, bitmaps and meta of one row with K >= 1.
static void sel_row(int row, int n, int K, int mode, int pinned, tensor scores, tensor bits, tensor summ,
                    tensor meta, __local__ bfloat128 *vlm_raw, __local__ float64 *vlm_blk) {
  const int nch = (n + 127) / 128;
  const int use_vlm = (nch <= SEL_VLM_MAX_CH) ? 1 : 0;
  const float64 kk = (float)K;
  float128 st;
  st.v1 = -32768.0f;
  float step = 16384.0f;
  for (int p = 0; p < 8; ++p, step *= 0.25f) {
    st = sel_radix_step(st.v1, step, kk, row, nch, n, mode, pinned, scores, use_vlm, p == 0, vlm_raw, vlm_blk);
  }
  const float64 nanT = v_f32_sel_geq_f32_b(st.v2, kk, 1.0f, 0.0f);
  const float64 T = v_f32_sel_grt_f32_b(nanT, 0.0f, sel_f32_bits(0x7FC00000u), sel_key_value(st.v1));
  float128 f;
  f.v1 = (1.0f - nanT) * (float)(1 - mode);
  f.v2 = nanT * (float)(1 - mode);
  const float64 qe = 1.0f - (float)mode * v_f32_sel_eq_f32_b(T, sel_f32_bits(0xFF800000u), 1.0f, 0.0f);
  const float64 cg = sel_emit_pass(row, nch, n, mode, pinned, T, f, qe, scores, bits, summ, use_vlm, vlm_raw, vlm_blk);
  const float64 cnt = cg + st.v2 * (1.0f - nanT);
  sel_store_meta(row, kk - cnt, K, n, cnt, meta);
}

static int sel_launch_ok(tensor scores, tensor bits, tensor summ, tensor meta, int mode, int ratio, int use_cand,
                         int topk) {
  const int S = (int)get_dim_size(scores, 0);
  if (S % 128 != 0 || (int)get_dim_size(bits, 0) < 64 * ((S + 1023) / 1024)) return 0;
  if ((int)get_dim_size(summ, 0) < 64 * ((S + 16383) / 16384) || (int)get_dim_size(meta, 0) < 64) return 0;
  return (mode == 0 || mode == 1) && (use_cand == 0 || use_cand == 1) && ratio >= 1 && topk >= 1;
}

void main(tensor scores, tensor positions, tensor bits, tensor summ, tensor meta, int mode, int ratio, int use_cand,
          int topk, int mc) {
  if (!sel_launch_ok(scores, bits, summ, meta, mode, ratio, use_cand, topk)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int S = (int)get_dim_size(scores, 0);
  bfloat128 vlm_raw[SEL_VLM_MAX_CH];
  __local__ float64 *vlm_blk = (__local__ float64 *)(vlm_raw);
  for (int row = off[1]; row < off[1] + size[1]; ++row) {
    const int5 cp = {row, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(cp, positions));
    const int C = pos < 0 ? 0 : (pos + 1) / ratio, nb = (C + 7) / 8;
    const int cap = nb < mc ? nb : mc;
    int n = mode || !use_cand ? C : 8 * cap;
    const int want = mode ? nb : C;
    int K = want < topk ? want : topk;
    if (n > S) n = K = 0;
    if (pos < 0) continue;
    if (K > 0) sel_row(row, n, K, mode, nb - 1, scores, bits, summ, meta, (__local__ bfloat128 *)(vlm_raw), vlm_blk);
    if (K <= 0) sel_store_meta(row, 0.0f, 0, n, 0.0f, meta);
  }
}
