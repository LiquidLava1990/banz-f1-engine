// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Gaudi 2 TPC-C parallel Block-Diffusion confidence-threshold unmasking
// and optional low-confidence remasking kernel.
//
// Operates over BF16 logits `[V, B_diff]` for `B_diff` active block-diffusion positions
// in parallel across TPC cores:
//   1. Fast-path skips already-unmasked positions when `remask_threshold <= 0.0f`.
//   2. Pass 1 computes per-row `max_logit` and deterministic lowest-index argmax `best_id`
//      over the full vocabulary `V` using vectorized 128-BF16 loads and hardware
//      `v_f32_reduce_max` / `v_i32_reduce_min`.
//   3. Pass 2 computes exact shifted softmax normalizer `sum_exp = sum(exp((x - max_logit) * inv_temp))`
//      using pure-VPU `TPC_EXP_NEG_F32_PAIR` (zero SFU LUTs, full 64 KiB VLM unlocked).
//   4. Computes confidence purely on VPU:
//        - If `cur_token == mask_token_id`: `conf = 1.0f / sum_exp`; unmasks to `best_id`
//          iff `conf >= unmask_threshold`, otherwise keeps `mask_token_id`.
//        - Else (`remask_threshold > 0.0f`): evaluates `p_cur = exp((logit[cur_token] - max_logit) * inv_temp) / sum_exp`;
//          remasks back to `mask_token_id` iff `p_cur < remask_threshold`, otherwise keeps `cur_token`.
//   5. Writes `out_tokens[row]` and `out_conf[row]` (allowing host/device min-1 fallback if no
//      masked token crossed `unmask_threshold` on the current denoise step).
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c diffusion_unmask_step.c
//
// Tensor 0 (logits):     BF16  [V, B_diff]  vocab logits per active block token
// Tensor 1 (cur_tokens): INT32 [B_diff]     current block token IDs
// Tensor 2 (out_tokens): INT32 [B_diff]     updated block token IDs (may alias cur_tokens)
// Tensor 3 (out_conf):   FP32  [B_diff]     confidence probability in [0, 1]
// SRF 0 (num_rows):         int             B_diff active positions
// SRF 1 (mask_token_id):    int             reserved [MASK] token ID
// SRF 2 (unmask_threshold): float           confidence threshold to commit argmax (e.g. 0.90f)
// SRF 3 (remask_threshold): float           low-confidence remask threshold (<= 0.0f disables remask)
// SRF 4 (inv_temp):         float           inverse softmax temperature (1.0f for standard softmax)

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly reductions (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
static inline float64 banz_reduce_add_f32_nolut(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 banz_reduce_max_f32_nolut(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 banz_reduce_min_i32_nolut(int64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

void main(tensor logits,
          tensor cur_tokens,
          tensor out_tokens,
          tensor out_conf,
          int num_rows,
          int mask_token_id,
          float unmask_threshold,
          float remask_threshold,
          float inv_temp) {
  const int vocab_size = get_dim_size(logits, 0);
  const int64 lanes = (int64)read_lane_id_4b_b();
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const float neg_inf = -1.0f / 0.0f;
  const float safe_inv_temp = (inv_temp > 0.0f) ? inv_temp : 1.0f;
  const int full_end = vocab_size & ~127;
  const int tail = vocab_size - full_end;

  for (int row = idx_start[0]; row < idx_end[0]; ++row) {
    if (row >= num_rows) {
      continue;
    }

    const int5 tok_coord = {row, 0, 0, 0, 0};
    const int cur_tok = s_i32_ld_g(gen_addr(tok_coord, cur_tokens));

    // Fast path: token already committed and remasking disabled -> skip full vocab scan
    if (cur_tok != mask_token_id && remask_threshold <= 0.0f) {
      s_i32_st_g(gen_addr(tok_coord, out_tokens), cur_tok);
      s_f32_st_g(gen_addr(tok_coord, out_conf), 1.0f);
      continue;
    }

    // Pass 1: Vectorized max + deterministic lowest-index argmax over [0, vocab_size)
    float64 max0 = neg_inf;
    float64 max1 = neg_inf;
    int64 idx0 = 2147483647;
    int64 idx1 = 2147483647;

    for (int v = 0; v < full_end; v += 128) {
      const int5 coord = {v, row, 0, 0, 0};
      const bfloat128 raw = v_bf16_ld_tnsr_b(coord, logits);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const int64 c0 = lanes + v;
      const int64 c1 = lanes + (v + 64);
      // P1-10: Suppress mask_token_id from argmax so a [MASK] slot never unmasks to [MASK].
      const float64 s0 = v_f32_sel_eq_i32_b(c0, mask_token_id, neg_inf, xf.v1 * safe_inv_temp);
      const float64 s1 = v_f32_sel_eq_i32_b(c1, mask_token_id, neg_inf, xf.v2 * safe_inv_temp);

      idx0 = v_i32_sel_grt_f32_b(s0, max0, c0, idx0);
      max0 = v_f32_sel_grt_f32_b(s0, max0, s0, max0);

      idx1 = v_i32_sel_grt_f32_b(s1, max1, c1, idx1);
      max1 = v_f32_sel_grt_f32_b(s1, max1, s1, max1);
    }

    if (tail > 0) {
      const int5 coord = {full_end, row, 0, 0, 0};
      const char partial_cnt = (char)(tail - 1);
      const bfloat128 raw = v_bf16_ld_tnsr_partial_b(coord, logits, partial_cnt, 0);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const int64 c0 = lanes + full_end;
      const int64 c1 = lanes + (full_end + 64);
      float64 s0 = v_f32_sel_less_i32_b(lanes, tail, xf.v1 * safe_inv_temp, neg_inf);
      float64 s1 = v_f32_sel_less_i32_b(lanes + 64, tail, xf.v2 * safe_inv_temp, neg_inf);
      s0 = v_f32_sel_eq_i32_b(c0, mask_token_id, neg_inf, s0);
      s1 = v_f32_sel_eq_i32_b(c1, mask_token_id, neg_inf, s1);

      idx0 = v_i32_sel_grt_f32_b(s0, max0, c0, idx0);
      max0 = v_f32_sel_grt_f32_b(s0, max0, s0, max0);

      idx1 = v_i32_sel_grt_f32_b(s1, max1, c1, idx1);
      max1 = v_f32_sel_grt_f32_b(s1, max1, s1, max1);
    }

    // Fold second 64-lane vector into first with deterministic lowest-index tie-break,
    // then pure-VPU horizontal max + min-index tie-break.
    const int64 tie_idx = v_i32_min_b(idx0, idx1);
    const int64 merged_idx = v_i32_sel_grt_f32_b(
        max1, max0, idx1, v_i32_sel_eq_f32_b(max1, max0, tie_idx, idx0));
    const float64 merged_max = v_f32_sel_grt_f32_b(max1, max0, max1, max0);
    const float64 v_max = banz_reduce_max_f32_nolut(merged_max);
    const int64 best_id_v = banz_reduce_min_i32_nolut(
        v_i32_sel_eq_f32_b(merged_max, v_max, merged_idx, 2147483647));

    // Pass 2: Shifted softmax denominator sum_exp = sum_v exp(logit[v] * inv_temp - v_max)
    float64 sum0 = 0.0f;
    float64 sum1 = 0.0f;

    for (int v = 0; v < full_end; v += 128) {
      const int5 coord = {v, row, 0, 0, 0};
      const bfloat128 raw = v_bf16_ld_tnsr_b(coord, logits);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const int64 c0 = lanes + v;
      const int64 c1 = lanes + (v + 64);
      const float64 z0 = v_f32_sel_eq_i32_b(c0, mask_token_id, neg_inf, xf.v1 * safe_inv_temp);
      const float64 z1 = v_f32_sel_eq_i32_b(c1, mask_token_id, neg_inf, xf.v2 * safe_inv_temp);
      float64 e0, e1;
      TPC_EXP_NEG_F32_PAIR(z0 - v_max, z1 - v_max, e0, e1);
      sum0 += e0;
      sum1 += e1;
    }

    if (tail > 0) {
      const int5 coord = {full_end, row, 0, 0, 0};
      const char partial_cnt = (char)(tail - 1);
      const bfloat128 raw = v_bf16_ld_tnsr_partial_b(coord, logits, partial_cnt, 0);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const int64 c0 = lanes + full_end;
      const int64 c1 = lanes + (full_end + 64);
      const float64 z0 = v_f32_sel_eq_i32_b(c0, mask_token_id, neg_inf, xf.v1 * safe_inv_temp);
      const float64 z1 = v_f32_sel_eq_i32_b(c1, mask_token_id, neg_inf, xf.v2 * safe_inv_temp);
      float64 e0, e1;
      TPC_EXP_NEG_F32_PAIR(z0 - v_max, z1 - v_max, e0, e1);
      sum0 += v_f32_sel_less_i32_b(lanes, tail, e0, 0.0f);
      sum1 += v_f32_sel_less_i32_b(lanes + 64, tail, e1, 0.0f);
    }

    const float64 total_sum_v = banz_reduce_add_f32_nolut(sum0 + sum1);
    const float64 inv_sum_v = tpc_rcp_nonneg_f32(total_sum_v);

    int64 next_tok_v = cur_tok;
    float64 conf_v = 0.0f;

    if (cur_tok == mask_token_id) {
      // Guard all-masked / all-NaN row (best_id_v == INT_MAX): stay masked with conf = 0.0f.
      conf_v = v_f32_sel_eq_i32_b(best_id_v, 2147483647, 0.0f, inv_sum_v);
      next_tok_v = v_i32_sel_eq_i32_b(
          best_id_v, 2147483647, mask_token_id,
          v_i32_sel_geq_f32_b(conf_v, unmask_threshold, best_id_v, mask_token_id));
    } else {
      // Evaluate probability of currently placed token for confidence-based remasking
      if (cur_tok >= 0 && cur_tok < vocab_size) {
        const float cur_logit =
            (float)s_bf16_ld_g(gen_addr((int5){cur_tok, row, 0, 0, 0}, logits)) * safe_inv_temp;
        const float64 cur_logit_v = cur_logit;
        conf_v = v_f32_sel_eq_i32_b(
            best_id_v, 2147483647, 0.0f, tpc_exp_f32_safe(cur_logit_v - v_max) * inv_sum_v);
      } else {
        conf_v = 0.0f;
      }
      next_tok_v = v_i32_sel_less_f32_b(conf_v, remask_threshold, mask_token_id, cur_tok);
    }

    // Store single scalar element (lane 0) for this row
    v_i32_st_tnsr_partial(tok_coord, out_tokens, next_tok_v, 0, 0);
    v_f32_st_tnsr_partial(tok_coord, out_conf, conf_v, 0, 0);
  }
}
