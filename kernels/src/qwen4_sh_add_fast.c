// SPDX-License-Identifier: Apache-2.0
// Fast VLM-cached shared_gate_add_bf16 (exact ABI match to qwen4_hc_ops_bf16.c mode=5).
// Caches w_gate[0..D-1] (4 KiB = 16 bfloat128 slots for D=2048) in 1-cycle VLM ONCE per TPC
// instead of reloading w_gate 4,096 times per chunk from HBM!
// 100% 0-ULP bit-exact to qwen4_hc_ops_bf16.c mode=5.

#include "../common/tpc_math_safe.h"

static __local__ bfloat128 g_wg_vlm[16]; // 4 KiB VLM for D=2048 (16 * 128 BF16)

static inline float64 q4_reduce_add_f32_nolut(float64 x) {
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

void main(tensor a,
          tensor b,
          tensor c,
          tensor out,
          int mode,
          int param0,
          float scale) {
  (void)param0; (void)scale;
  if (mode != 5) return;
  const int D = s_i32_min(s_i32_min(get_dim_size(a, 0), get_dim_size(b, 0)),
                          s_i32_min(get_dim_size(c, 0), get_dim_size(out, 0)));
  const int rows = s_i32_min(s_i32_min(get_dim_size(a, 1), get_dim_size(c, 1)),
                             get_dim_size(out, 1));
  if (D != 2048 || rows <= 0 || get_dim_size(b, 1) < 1) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);
  if (beg[0] >= r_end) return;

  // Cache w_gate[2048] ONCE per TPC in 4 KiB VLM.
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 16; ++i) {
    g_wg_vlm[i] = v_bf16_ld_tnsr_b((int5){i << 7, 0, 0, 0, 0}, b, SW_L0CS);
  }

  #pragma clang loop unroll(disable)
  for (int r = beg[0]; r < r_end; ++r) {
    float64 acc0 = 0.0f, acc1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; i += 2) {
      const float128 xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){i << 7,       r, 0, 0, 0}, a, SW_L0CS));
      const float128 wf0 = v_convert_bf16_to_f32_all_b(g_wg_vlm[i]);
      const float128 xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(i + 1) << 7, r, 0, 0, 0}, a, SW_L0CS));
      const float128 wf1 = v_convert_bf16_to_f32_all_b(g_wg_vlm[i + 1]);
      acc0 = v_f32_mac_b(xf0.v1, wf0.v1, acc0, 0);
      acc1 = v_f32_mac_b(xf0.v2, wf0.v2, acc1, 0);
      acc0 = v_f32_mac_b(xf1.v1, wf1.v1, acc0, 0);
      acc1 = v_f32_mac_b(xf1.v2, wf1.v2, acc1, 0);
    }
    const float64 gate_v = tpc_sigmoid_f32_safe(q4_reduce_add_f32_nolut(acc0 + acc1));
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; i += 2) {
      const int5 p0 = {i << 7,       r, 0, 0, 0};
      const int5 p1 = {(i + 1) << 7, r, 0, 0, 0};
      const bfloat128 c0b = v_bf16_ld_tnsr_b(p0, c,   SW_L0CS);
      const bfloat128 r0b = v_bf16_ld_tnsr_b(p0, out, SW_L0CS);
      const bfloat128 c1b = v_bf16_ld_tnsr_b(p1, c,   SW_L0CS);
      const bfloat128 r1b = v_bf16_ld_tnsr_b(p1, out, SW_L0CS);
      const float128 s0 = v_convert_bf16_to_f32_all_b(c0b);
      const float128 o0 = v_convert_bf16_to_f32_all_b(r0b);
      const float128 s1 = v_convert_bf16_to_f32_all_b(c1b);
      const float128 o1 = v_convert_bf16_to_f32_all_b(r1b);
      v_bf16_st_tnsr(p0, out, convert_float128_to_bfloat128(
          (float128){v_f32_mac_b(gate_v, s0.v1, o0.v1, 0), v_f32_mac_b(gate_v, s0.v2, o0.v2, 0)}, SW_RHNE));
      v_bf16_st_tnsr(p1, out, convert_float128_to_bfloat128(
          (float128){v_f32_mac_b(gate_v, s1.v1, o1.v1, 0), v_f32_mac_b(gate_v, s1.v2, o1.v2, 0)}, SW_RHNE));
    }
  }
}
