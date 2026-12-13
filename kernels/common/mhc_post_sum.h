#pragma once
static inline float64 mhc_post_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 mhc_post_compensated_sum(float64 s0,
                                               float64 s1,
                                               uchar256 m4,
                                               uchar256 m2,
                                               uchar256 m1) {
  const float64 lanes = s0 + s1;
  const float64 e0 = (s0 - lanes) + s1;
  const float64 e1 = (s1 - lanes) + s0;
  const float64 join_err = v_f32_sel_geq_f32_b(s0, s1, e0, e1);
  const float64 total = mhc_post_red_add(lanes, m4, m2, m1);
  float64 resid = mhc_post_red_add((lanes - total * (1.0f / 64.0f)) + join_err, m4, m2, m1);
  resid = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000u), 0.0f, resid);
  return total + resid;
}
