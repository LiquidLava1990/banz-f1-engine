#pragma once
// Exact 8-lane group-local zip mapping `v_f8_mac_acc32_b` raw layout
// `(vec = col % 4, lane = col / 4)` to `(lo_ev, lo_od, hi_ev, hi_od)`.
static inline float64 f8gu_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  return v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
}

static inline float64 f8gu_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  return v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
}

static inline float64 f8gu_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline float256 f8gu_fixed_zip(float256 f) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      f8gu_zip_pair(f8gu_spread_lo(f.v1), f8gu_spread_lo(f.v3), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_lo(f.v2), f8gu_spread_lo(f.v4), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_hi(f.v1), f8gu_spread_hi(f.v3), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_hi(f.v2), f8gu_spread_hi(f.v4), idx_half, odd_mask),
  };
}
