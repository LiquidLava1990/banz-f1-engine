// SPDX-License-Identifier: Apache-2.0
// Zero-redundancy 0-ULP bit-exact Qwen4 HC gated mean4 kernel v1c (exact ABI match to mode=1).
// Pre-issues u2/u3/h2/h3 loads? No, keeps low VRF pressure + Q4_SIGMOID_F32_QUAD_EXACT (-24 ops/tile!).

#include "../common/tpc_math_safe.h"
#include "../common/q4_sigmoid_exact.h"

void main(tensor a,
          tensor b,
          tensor c,
          tensor out,
          int mode,
          int param0,
          float scale) {
  (void)c;
  if (mode != 1) return;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int H = (param0 > 0) ? param0 : get_dim_size(out, 0);
  const int rows = s_i32_min(get_dim_size(out, 1),
                             s_i32_min(get_dim_size(a, 1), get_dim_size(b, 1)));
  if (H <= 0 || (H & 127) != 0 || rows <= 0 ||
      (int)get_dim_size(out, 0) < H ||
      (int)get_dim_size(a, 0) < H * 4 ||
      (int)get_dim_size(b, 0) < H * 4) {
    return;
  }
  const int r_end = s_i32_min(end[1], rows);
  const int t_end = s_i32_min(end[0], H >> 7);
  const int H2 = H + H;
  const int H3 = H2 + H;

  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int tile = begin[0]; tile < t_end; ++tile) {
      const int col = tile << 7;
      float64 acc0, acc1;
      {
        const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){col,     r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){col + H, r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 h0b = v_bf16_ld_tnsr_b((int5){col,     r, 0, 0, 0}, b, SW_L0CS);
        const bfloat128 h1b = v_bf16_ld_tnsr_b((int5){col + H, r, 0, 0, 0}, b, SW_L0CS);
        const float128 u0 = v_convert_bf16_to_f32_all_b(u0b);
        const float128 u1 = v_convert_bf16_to_f32_all_b(u1b);
        float64 g00, g01, g10, g11;
        Q4_SIGMOID_F32_QUAD_EXACT(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
        const float128 h0 = v_convert_bf16_to_f32_all_b(h0b);
        const float128 h1 = v_convert_bf16_to_f32_all_b(h1b);
        acc0 = v_f32_mac_b(g10, h1.v1, g00 * h0.v1, 0);
        acc1 = v_f32_mac_b(g11, h1.v2, g01 * h0.v2, 0);
      }
      {
        const bfloat128 u2b = v_bf16_ld_tnsr_b((int5){col + H2, r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 u3b = v_bf16_ld_tnsr_b((int5){col + H3, r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 h2b = v_bf16_ld_tnsr_b((int5){col + H2, r, 0, 0, 0}, b, SW_L0CS);
        const bfloat128 h3b = v_bf16_ld_tnsr_b((int5){col + H3, r, 0, 0, 0}, b, SW_L0CS);
        const float128 u2 = v_convert_bf16_to_f32_all_b(u2b);
        const float128 u3 = v_convert_bf16_to_f32_all_b(u3b);
        float64 g20, g21, g30, g31;
        Q4_SIGMOID_F32_QUAD_EXACT(u2.v1, u2.v2, u3.v1, u3.v2, g20, g21, g30, g31);
        const float128 h2 = v_convert_bf16_to_f32_all_b(h2b);
        const float128 h3 = v_convert_bf16_to_f32_all_b(h3b);
        acc0 = v_f32_mac_b(g20, h2.v1, acc0, 0);
        acc1 = v_f32_mac_b(g21, h2.v2, acc1, 0);
        acc0 = v_f32_mac_b(g30, h3.v1, acc0, 0);
        acc1 = v_f32_mac_b(g31, h3.v2, acc1, 0);
      }
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out,
          convert_float128_to_bfloat128((float128){acc0 * scale, acc1 * scale}, SW_RHNE));
    }
  }
}
