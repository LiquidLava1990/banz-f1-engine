// SPDX-License-Identifier: Apache-2.0
// Q4.29: Standalone zero-spill, zero-LUT, 0-ULP Qwen4 HC silu_scale_bf16 kernel (mode == 0).
// Fixes dead TPC_SIGMOID_F32_QUAD in banz_hc_act.o (where -DBANZ_HC_MODE=0 compiled out
// the QUAD path and forced 2 serial tpc_sigmoid_f32_safe calls per 128-elem tile).
// Uses Q4_SIGMOID_F32_QUAD_EXACT (0-ULP bit-exact vs tpc_sigmoid_f32_safe):
//   - 2-tile QUAD when TPC owns >= 2 tiles (e.g. b0=2 / BANZ_PF_HC_SILU_B2=1, width=256)
//   - 2-row QUAD fallback when TPC owns 1 tile and >= 2 rows (e.g. b0=1)
//   - exact scalar tail for single-tile odd row.
// Same ABI as banz_hc_act.o: (a, b, c, out, mode, param0, scale).

#include "../common/tpc_math_safe.h"
#include "../common/q4_sigmoid_exact.h"

void main(tensor a,
          tensor b,
          tensor c,
          tensor out,
          int mode,
          int param0,
          float scale) {
  (void)b;
  (void)c;
  if (mode != 0) return;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int width  = s_i32_min(get_dim_size(a, 0), get_dim_size(out, 0));
  const int rows   = s_i32_min(get_dim_size(a, 1), get_dim_size(out, 1));
  if (width <= 0 || rows <= 0 || (width & 127) != 0) return;

  const int r_end = s_i32_min(end[1], rows);
  const int t_end = s_i32_min(end[0], width >> 7);
  if (begin[1] >= r_end || begin[0] >= t_end) return;

  const int n_tiles = t_end - begin[0];

  if (param0 <= 1 && n_tiles >= 2) {
    // Fast 2-tile QUAD path (for width=256 with b0=2, 1 QUAD per row, zero serial sigmoid!)
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      int tile = begin[0];
      #pragma clang loop unroll(disable)
      for (; tile + 1 < t_end; tile += 2) {
        const int c0 = tile << 7;
        const int c1 = c0 + 128;
        const bfloat128 x0b = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 x1b = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, a, SW_L0CS);
        const float128 xf0 = v_convert_bf16_to_f32_all_b(x0b);
        const float128 xf1 = v_convert_bf16_to_f32_all_b(x1b);
        const float64 z00 = xf0.v1 * scale;
        const float64 z01 = xf0.v2 * scale;
        const float64 z10 = xf1.v1 * scale;
        const float64 z11 = xf1.v2 * scale;
        float64 s00, s01, s10, s11;
        Q4_SIGMOID_F32_QUAD_EXACT(z00, z01, z10, z11, s00, s01, s10, s11);
        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){z00 * s00, z01 * s01}, SW_RHNE));
        v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){z10 * s10, z11 * s11}, SW_RHNE));
      }
      if (tile < t_end) {
        const int col = tile << 7;
        const bfloat128 xb = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, a, SW_L0CS);
        const float128 xf = v_convert_bf16_to_f32_all_b(xb);
        const float64 z0 = xf.v1 * scale;
        const float64 z1 = xf.v2 * scale;
        const float64 o0 = z0 * tpc_sigmoid_f32_safe(z0);
        const float64 o1 = z1 * tpc_sigmoid_f32_safe(z1);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE));
      }
    }
    return;
  }

  if (param0 <= 1) {
    // Single-tile-per-TPC (b0=1): pair 2 rows per QUAD!
    const int col = begin[0] << 7;
    int r = begin[1];
    #pragma clang loop unroll(disable)
    for (; r + 1 < r_end; r += 2) {
      const bfloat128 x0b = v_bf16_ld_tnsr_b((int5){col, r,     0, 0, 0}, a, SW_L0CS);
      const bfloat128 x1b = v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, a, SW_L0CS);
      const float128 xf0 = v_convert_bf16_to_f32_all_b(x0b);
      const float128 xf1 = v_convert_bf16_to_f32_all_b(x1b);
      const float64 z00 = xf0.v1 * scale;
      const float64 z01 = xf0.v2 * scale;
      const float64 z10 = xf1.v1 * scale;
      const float64 z11 = xf1.v2 * scale;
      float64 s00, s01, s10, s11;
      Q4_SIGMOID_F32_QUAD_EXACT(z00, z01, z10, z11, s00, s01, s10, s11);
      v_bf16_st_tnsr((int5){col, r,     0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){z00 * s00, z01 * s01}, SW_RHNE));
      v_bf16_st_tnsr((int5){col, r + 1, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){z10 * s10, z11 * s11}, SW_RHNE));
    }
    if (r < r_end) {
      const bfloat128 xb = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, a, SW_L0CS);
      const float128 xf = v_convert_bf16_to_f32_all_b(xb);
      const float64 z0 = xf.v1 * scale;
      const float64 z1 = xf.v2 * scale;
      const float64 o0 = z0 * tpc_sigmoid_f32_safe(z0);
      const float64 o1 = z1 * tpc_sigmoid_f32_safe(z1);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE));
    }
    return;
  }

  // Generic param0 > 1 fallback (preserves exact banz_hc_act.o semantics)
  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int tile = begin[0]; tile < t_end; ++tile) {
      const int col = tile << 7;
      float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, a));
      #pragma clang loop unroll(disable)
      for (int sp = 1; sp < param0; ++sp) {
        const float128 xp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, sp * rows + r, 0, 0, 0}, a));
        xf.v1 = xf.v1 + xp.v1;
        xf.v2 = xf.v2 + xp.v2;
      }
      const float64 z0 = xf.v1 * scale;
      const float64 z1 = xf.v2 * scale;
      const float64 o0 = z0 * tpc_sigmoid_f32_safe(z0);
      const float64 o1 = z1 * tpc_sigmoid_f32_safe(z1);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE));
    }
  }
}
