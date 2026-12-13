// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pure-VPU BF16 MoE Router Top-K + Routing Weights + Expert Histogram.
//
// Supports all Banz F1 MoE model families (E <= 512, arbitrary K <= 16):
//   - GLM-5.3-Flash: E=288, top_k=8, sigmoid + correction_bias, renorm=1, scale=2.5
//   - MiniMax-M3:    E=128, top_k=4, sigmoid + correction_bias, renorm=1, scale=2.0
//   - DeepSeek-V4:   E=384, top_k=8, sigmoid/sqrt-softplus + bias, renorm=1, scale=2.5
//   - Qwen-Engram:   E=128, top_k=8, softmax, renorm=1, scale=1.0
//
// Execution modes (`exec_mode` SRF) preserve strict Gaudi 2 STU/SLD memory coherence:
//   - exec_mode == 0: 24-TPC parallel Top-K over token rows -> writes `topk_ids`, `topk_weights`
//   - exec_mode == 1: 1-TPC fused decode Top-K + `expert_hist` (zero cross-core race, zero STU->SLD
//                     readback hazard because counts accumulate in scalar local array before final store)
//   - exec_mode == 2: 1-TPC histogram pass after exec_mode==0 + SOB barrier -> reads `topk_ids`, writes `expert_hist`
//
// Zero SFU LUT usage (pure-VPU via `tpc_math_safe.h`) so full 64 KiB VLM stays unlocked.
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c moe_router_topk_bf16.c
//
// Tensor 0 (logits):          BF16  [E, N]   router logits per token (E <= 512)
// Tensor 1 (correction_bias): FP32  [E]      aux-loss-free routing bias (unread when has_bias == 0)
// Tensor 2 (topk_ids):        INT32 [K, N]   selected global expert IDs
// Tensor 3 (topk_weights):    FP32  [K, N]   selected (optionally normalized & scaled) routing weights
// Tensor 4 (expert_hist):     INT32 [E]      per-expert token assignment histogram (exec_mode 1 or 2)
// SRF 0 (top_k):              int            experts per token (1..16)
// SRF 1 (scoring_mode):       int            0 = softmax, 1 = sigmoid, 2 = sqrt-softplus
// SRF 2 (renormalize):        int            non-zero normalizes top-K weights to sum to 1 before scaling
// SRF 3 (has_bias):           int            non-zero adds correction_bias for selection only (unbiased weights)
// SRF 4 (routed_scale):       float          post-norm scaling factor (e.g. 2.5f for GLM-5.3-Flash)
// SRF 5 (exec_mode):          int            0 = parallel topk, 1 = 1-TPC fused topk+hist, 2 = 1-TPC hist only
// SRF 6 (n_group):            int            DeepSeek-V3/V4 group count (<= 1 disables group-limited routing)
// SRF 7 (topk_group):         int            number of top groups kept (sum of top-2 biased scores per group)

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

static inline int64 banz_reduce_max_i32_nolut(int64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

#define v_f32_reduce_add(x) banz_reduce_add_f32_nolut(x)
#define v_f32_reduce_max(x) banz_reduce_max_f32_nolut(x)
#define v_i32_reduce_min(x) banz_reduce_min_i32_nolut(x)
#define v_i32_reduce_max(x) banz_reduce_max_i32_nolut(x)

#define BANZ_MOE_MAX_CHUNKS 8   // 8 * 64 = 512 experts
#define BANZ_MOE_MAX_EXPERTS 512
#define BANZ_MOE_MAX_GROUPS 64

void main(tensor logits,
          tensor correction_bias,
          tensor topk_ids,
          tensor topk_weights,
          tensor expert_hist,
          int top_k,
          int scoring_mode,
          int renormalize,
          int has_bias,
          float routed_scale,
          int exec_mode,
          int n_group,
          int topk_group) {
  const int num_experts = get_dim_size(logits, 0);
  const int num_rows = get_dim_size(logits, 1);
  const int out_k_cap = s_i32_min(get_dim_size(topk_ids, 0), get_dim_size(topk_weights, 0));
  if (num_experts <= 0 || num_experts > BANZ_MOE_MAX_EXPERTS ||
      top_k < 1 || top_k > 64 || (exec_mode != 2 && top_k > out_k_cap)) {
    return;
  }
  const int use_groups =
      (n_group > 1 && n_group <= BANZ_MOE_MAX_GROUPS && topk_group > 0 && topk_group < n_group &&
       (num_experts % n_group) == 0)
          ? 1
          : 0;
  const int group_size = (use_groups != 0) ? (num_experts / n_group) : num_experts;
  const int num_chunks = (num_experts + 63) / 64;
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();
  const float neg_inf = -1.0f / 0.0f;

  // Mode 2: 1-TPC deterministic histogram build from precomputed topk_ids (after SOB barrier)
  if (exec_mode == 2) {
    if (begin[0] != 0) {
      return;
    }
    int hist_local[BANZ_MOE_MAX_EXPERTS];
    for (int e = 0; e < num_experts; ++e) {
      hist_local[e] = 0;
    }
    for (int row = 0; row < num_rows; ++row) {
      for (int k = 0; k < top_k; ++k) {
        const int eid = s_i32_ld_g(gen_addr((int5){k, row, 0, 0, 0}, topk_ids));
        if ((unsigned int)eid < (unsigned int)num_experts) {
          hist_local[eid] += 1;
        }
      }
    }
    for (int e = 0; e < num_experts; ++e) {
      s_i32_st_g(gen_addr((int5){e, 0, 0, 0, 0}, expert_hist), hist_local[e]);
    }
    return;
  }

  // Private VLM buffers for scores & biased selection keys (up to 512 experts = 4 KiB total)
  float64 weight_vlm[BANZ_MOE_MAX_CHUNKS];
  float64 choice_vlm[BANZ_MOE_MAX_CHUNKS];
  float64 bias_vlm[BANZ_MOE_MAX_CHUNKS];

  if (has_bias != 0) {
    for (int c = 0; c < num_chunks; ++c) {
      const int col = c * 64;
      const int valid = s_i32_min(64, num_experts - col);
      const char cnt = (char)(valid - 1);
      bias_vlm[c] = (valid == 64)
                        ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, correction_bias)
                        : v_f32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, correction_bias, cnt, 0);
    }
  }

  int64 hist_vlm[BANZ_MOE_MAX_CHUNKS];
  int row_start = begin[0];
  int row_end = end[0];
  if (exec_mode == 1) {
    if (begin[0] != 0) {
      return;
    }
    row_start = 0;
    row_end = num_rows;
    for (int c = 0; c < num_chunks; ++c) {
      hist_vlm[c] = 0;
    }
  }

  const char out_cnt = (char)(top_k - 1);

  for (int row = row_start; row < row_end; ++row) {
    if (row >= num_rows) {
      continue;
    }

    if (scoring_mode == 0) {
      // Softmax scoring: pass 1 max, pass 2 exp + sum, pass 3 normalize
      float64 max_vec = neg_inf;
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const char cnt = (char)(valid - 1);
        const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, logits, cnt, 0);
        const float64 x = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
        const float64 xv = v_f32_sel_less_i32_b(lane, valid, x, neg_inf);
        weight_vlm[c] = xv;
        max_vec = v_f32_max_b(max_vec, xv);
      }
      const float64 row_max = v_f32_reduce_max(max_vec);

      float64 sum_vec = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const float64 ex = v_f32_sel_less_i32_b(lane, valid, tpc_exp_f32_safe(weight_vlm[c] - row_max), 0.0f);
        weight_vlm[c] = ex;
        sum_vec += ex;
      }
      const float64 inv_sum = tpc_rcp_nonneg_f32(v_f32_reduce_add(sum_vec) + 1e-20f);

      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const float64 prob = weight_vlm[c] * inv_sum;
        weight_vlm[c] = prob;
        const float64 key = (has_bias != 0) ? (prob + bias_vlm[c]) : prob;
        choice_vlm[c] = v_f32_sel_less_i32_b(lane, valid, key, neg_inf);
      }
    } else {
      // Sigmoid (scoring_mode == 1) or sqrt-softplus (scoring_mode == 2, DeepSeek-V4)
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const char cnt = (char)(valid - 1);
        const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, logits, cnt, 0);
        const float64 x = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
        const float64 sc =
            (scoring_mode == 2)
                ? tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f))
                : tpc_sigmoid_f32_safe(x);
        weight_vlm[c] = v_f32_sel_less_i32_b(lane, valid, sc, 0.0f);
        const float64 key = (has_bias != 0) ? (sc + bias_vlm[c]) : sc;
        choice_vlm[c] = v_f32_sel_less_i32_b(lane, valid, key, neg_inf);
      }
    }

    // P1-15: Optional DeepSeek-V3/V4 group-limited routing:
    // score each group by sum of its top-2 biased choice scores (or top-1 if group_size == 1),
    // keep only the top `topk_group` groups, and mask all other groups to -inf.
    if (use_groups != 0) {
      float64 grp_scores = neg_inf;
      #pragma clang loop unroll(disable)
      for (int g = 0; g < n_group; ++g) {
        const int g_lo = g * group_size;
        const int g_hi = g_lo + group_size;
        float64 m1_val = neg_inf;
        int64 m1_idx = 0x7fffffff;
        for (int c = 0; c < num_chunks; ++c) {
          const int64 cid = lane + (c * 64);
          const float64 in_g = v_f32_sel_geq_i32_b(
              cid, g_lo, v_f32_sel_less_i32_b(cid, g_hi, choice_vlm[c], neg_inf), neg_inf);
          m1_idx = v_i32_sel_grt_f32_b(in_g, m1_val, cid, m1_idx);
          m1_val = v_f32_sel_grt_f32_b(in_g, m1_val, in_g, m1_val);
        }
        const float64 top1_v = v_f32_reduce_max(m1_val);
        float64 g_sum = top1_v;
        if (group_size >= 2) {
          const int64 win1_id = v_i32_reduce_min(
              v_i32_sel_eq_f32_b(m1_val, top1_v, m1_idx, 0x7fffffff));
          float64 m2_val = neg_inf;
          for (int c = 0; c < num_chunks; ++c) {
            const int64 cid = lane + (c * 64);
            const float64 in_g = v_f32_sel_geq_i32_b(
                cid, g_lo, v_f32_sel_less_i32_b(cid, g_hi, choice_vlm[c], neg_inf), neg_inf);
            const float64 excl = v_f32_sel_eq_i32_b(cid, win1_id, neg_inf, in_g);
            m2_val = v_f32_max_b(m2_val, excl);
          }
          g_sum = top1_v + v_f32_reduce_max(m2_val);
        }
        grp_scores = v_f32_sel_eq_i32_b(lane, g, g_sum, grp_scores);
      }

      // Select top `topk_group` group IDs into `keep_mask` (lane g == 1 iff kept).
      int64 keep_mask = 0;
      #pragma clang loop unroll(disable)
      for (int tg = 0; tg < topk_group; ++tg) {
        const float64 gmax = v_f32_reduce_max(grp_scores);
        const int64 gwin = v_i32_reduce_min(
            v_i32_sel_eq_f32_b(grp_scores, gmax, lane, 0x7fffffff));
        keep_mask = v_i32_sel_eq_i32_b(lane, gwin, 1, keep_mask);
        grp_scores = v_f32_sel_eq_i32_b(lane, gwin, neg_inf, grp_scores);
      }

      // Mask out choice_vlm entries belonging to non-selected groups.
      #pragma clang loop unroll(disable)
      for (int g = 0; g < n_group; ++g) {
        const int64 is_kept = v_i32_reduce_max(v_i32_sel_eq_i32_b(lane, g, keep_mask, 0));
        const int g_lo = g * group_size;
        const int g_hi = g_lo + group_size;
        for (int c = 0; c < num_chunks; ++c) {
          const int64 cid = lane + (c * 64);
          const float64 masked = v_f32_sel_geq_i32_b(
              cid, g_lo, v_f32_sel_less_i32_b(cid, g_hi, neg_inf, choice_vlm[c]), choice_vlm[c]);
          choice_vlm[c] = v_f32_sel_eq_i32_b(is_kept, 0, masked, choice_vlm[c]);
        }
      }
    }

    // Iterative deterministic Top-K selection (lowest-index tie breaking)
    float64 out_w = 0.0f;
    int64 out_id = -1;
#ifdef BANZ_ROUTER_REGISTER_PICK
    // Hold up to five 64-expert chunks across successive picks. The scoring
    // and final normalization stay shared with the general path.
    if (exec_mode == 0 && num_chunks >= 4 && num_chunks <= 5 && top_k == 8) {
      float64 a = choice_vlm[0], b = choice_vlm[1], c = choice_vlm[2], d = choice_vlm[3];
      float64 e = num_chunks == 5 ? choice_vlm[4] : (float64)neg_inf;
      const float64 wa = weight_vlm[0], wb = weight_vlm[1], wc = weight_vlm[2], wd = weight_vlm[3];
      const float64 we = num_chunks == 5 ? weight_vlm[4] : (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 8; ++k) {
        float64 best = neg_inf;
        int64 id = 0x7fffffff;
#define CONSIDER_CHUNK(V, OFFSET) do { \
          id = v_i32_sel_grt_f32_b(V, best, lane + OFFSET, id); \
          best = v_f32_sel_grt_f32_b(V, best, V, best); \
        } while (0)
        CONSIDER_CHUNK(a, 0);
        CONSIDER_CHUNK(b, 64);
        CONSIDER_CHUNK(c, 128);
        CONSIDER_CHUNK(d, 192);
        CONSIDER_CHUNK(e, 256);
#undef CONSIDER_CHUNK
        const float64 score = v_f32_reduce_max(best);
        const int64 winner = v_i32_reduce_min(v_i32_sel_eq_f32_b(best, score, id, 0x7fffffff));
        const int64 picked = v_i32_sel_less_i32_b(winner, num_experts, winner, -1);
        float64 weight = v_f32_sel_eq_i32_b(picked, -1, 0.0f, score);
        if (has_bias) {
          float64 w = v_f32_sel_eq_i32_b(lane, picked, wa, 0.0f);
          w = v_f32_sel_eq_i32_b(lane + 64, picked, wb, w);
          w = v_f32_sel_eq_i32_b(lane + 128, picked, wc, w);
          w = v_f32_sel_eq_i32_b(lane + 192, picked, wd, w);
          w = v_f32_sel_eq_i32_b(lane + 256, picked, we, w);
          weight = v_f32_reduce_add(w);
        }
        a = v_f32_sel_eq_i32_b(lane, picked, neg_inf, a);
        b = v_f32_sel_eq_i32_b(lane + 64, picked, neg_inf, b);
        c = v_f32_sel_eq_i32_b(lane + 128, picked, neg_inf, c);
        d = v_f32_sel_eq_i32_b(lane + 192, picked, neg_inf, d);
        e = v_f32_sel_eq_i32_b(lane + 256, picked, neg_inf, e);
        out_w = v_f32_sel_eq_i32_b(lane, k, weight, out_w);
        out_id = v_i32_sel_eq_i32_b(lane, k, picked, out_id);
      }
    } else
#endif
    for (int k = 0; k < top_k; ++k) {
      float64 best_val = neg_inf;
      int64 best_idx = 0x7fffffff;
      for (int c = 0; c < num_chunks; ++c) {
        const float64 cv = choice_vlm[c];
        const int64 cid = lane + (c * 64);
        best_idx = v_i32_sel_grt_f32_b(cv, best_val, cid, best_idx);
        best_val = v_f32_sel_grt_f32_b(cv, best_val, cv, best_val);
      }
      const float64 row_max = v_f32_reduce_max(best_val);
      const int64 win_id_v = v_i32_reduce_min(
          v_i32_sel_eq_f32_b(best_val, row_max, best_idx, 0x7fffffff));
      // Guard against all-NaN / top_k > num_experts: invalid winners map to -1 sentinel
      // so expert 0 is never double-counted in weights or histogram.
      const int64 valid_win_id = v_i32_sel_less_i32_b(win_id_v, num_experts, win_id_v, -1);

      // Gather unbiased weight & mask out winner (no-op when valid_win_id == -1)
      float64 hw = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        const int64 cid = lane + (c * 64);
        hw = v_f32_sel_eq_i32_b(cid, valid_win_id, weight_vlm[c], hw);
        choice_vlm[c] = v_f32_sel_eq_i32_b(cid, valid_win_id, neg_inf, choice_vlm[c]);
      }
      const float64 win_w_v = v_f32_reduce_add(hw);

      out_w = v_f32_sel_eq_i32_b(lane, k, win_w_v, out_w);
      out_id = v_i32_sel_eq_i32_b(lane, k, valid_win_id, out_id);

      if (exec_mode == 1) {
        for (int c = 0; c < num_chunks; ++c) {
          const int64 cid = lane + (c * 64);
          hist_vlm[c] = hist_vlm[c] + v_i32_sel_eq_i32_b(cid, valid_win_id, 1, 0);
        }
      }
    }

    if (renormalize != 0) {
      const float64 w_sum = v_f32_reduce_add(out_w);
      const float64 inv_w = tpc_rcp_nonneg_f32(w_sum + 1e-20f);
      out_w = out_w * (routed_scale * inv_w);
    } else {
      out_w = out_w * routed_scale;
    }

#ifdef BANZ_TEST_FIXED_ROUTE_STRIDE
#if BANZ_TEST_FIXED_ROUTE_STRIDE != 0 && BANZ_TEST_FIXED_ROUTE_STRIDE != 8
#error "Test routing supports shared or disjoint top-8 only"
#endif
    // Test images only. Preserve the router work but replace its output.
    // The disjoint case requires eight different experts for every row.
    if (exec_mode == 0 && num_experts >= 8 * num_rows && top_k == 8 && num_rows <= 32) {
      out_id = lane + (row * BANZ_TEST_FIXED_ROUTE_STRIDE);
      out_w = (float64)0.125f;
    }
#endif
    const int5 out_pos = {0, row, 0, 0, 0};
    v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0);
    v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0);
  }

  if (exec_mode == 1) {
    for (int c = 0; c < num_chunks; ++c) {
      const int col = c * 64;
      const int valid = s_i32_min(64, num_experts - col);
      if (valid == 64) {
        v_i32_st_tnsr((int5){col, 0, 0, 0, 0}, expert_hist, hist_vlm[c]);
      } else if (valid > 0) {
        v_i32_st_tnsr_partial((int5){col, 0, 0, 0, 0}, expert_hist, hist_vlm[c], (char)(valid - 1), 0);
      }
    }
  }
}
