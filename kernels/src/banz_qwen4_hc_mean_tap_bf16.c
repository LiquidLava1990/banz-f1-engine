// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 2A): Zero-spill 4-vector QUAD Qwen4 HC Gated Mean4 + Optional Tap Dual-Store
// (`banz_qwen4_hc_mean_tap_bf16.c`).
//
// Modes:
//   - mode == 1: standard `hc_gated_mean4` (`t0=hc_up [4H,R]`, `t1=h_norm [4H,R]`, `t3=mixed [H,R]`).
//   - mode == 9 (1 | 8): identical 0-ULP computation + simultaneous strided store to `t2=tap_out [H,R]`
//     (eliminating all 5 standalone tap-copy `hc_ops` launches on layers 20,24,28,32,36!).
//
// Hardware hygiene: .text << 16 KiB, 0 B .rodata, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 SW_L0CS on stores, 0-ULP exact match to `qwen4_hc_ops_bf16.c`.

#include "../common/tpc_math_safe.h"

#define Q4HMT_MODE_MEAN      1
#define Q4HMT_FLAG_WRITE_TAP 8

void main(tensor a, tensor b, tensor tap_out, tensor out, int mode, int param0, float scale) {
  const int base_mode = mode & ~Q4HMT_FLAG_WRITE_TAP;
  const int write_tap = ((mode & Q4HMT_FLAG_WRITE_TAP) != 0) ? 1 : 0;
  if (base_mode != Q4HMT_MODE_MEAN) return;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int H      = (param0 > 0) ? param0 : (int)get_dim_size(out, 0);
  int rows = s_i32_min((int)get_dim_size(out, 1),
                       s_i32_min((int)get_dim_size(a, 1), (int)get_dim_size(b, 1)));
  if (write_tap != 0) {
    rows = s_i32_min(rows, (int)get_dim_size(tap_out, 1));
  }
  if (H <= 0 || (H & 127) != 0 || rows <= 0 ||
      (int)get_dim_size(out, 0) < H ||
      (int)get_dim_size(a, 0) < (H << 2) ||
      (int)get_dim_size(b, 0) < (H << 2) ||
      (write_tap != 0 && (int)get_dim_size(tap_out, 0) < H)) {
    return;
  }

  const int r_beg = s_i32_max(begin[1], 0);
  const int r_end = s_i32_min(end[1], rows);
  const int t_beg = s_i32_max(begin[0], 0);
  const int t_end = s_i32_min(end[0], H >> 7);
  if (r_beg >= r_end || t_beg >= t_end) return;

  const int H2 = H + H;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int tile = t_beg; tile < t_end; ++tile) {
      const int col = tile << 7;
      float64 acc0 = (float64)0.0f;
      float64 acc1 = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int hf = 0; hf < 2; ++hf) {
        const int c0 = col + (hf ? H2 : 0);
        const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){c0 + H, r, 0, 0, 0}, a, SW_L0CS);
        const float128 u0   = v_convert_bf16_to_f32_all_b(u0b);
        const float128 u1   = v_convert_bf16_to_f32_all_b(u1b);
        float64 g00, g01, g10, g11;
        TPC_SIGMOID_F32_QUAD(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
        const bfloat128 h0b = v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, b, SW_L0CS);
        const bfloat128 h1b = v_bf16_ld_tnsr_b((int5){c0 + H, r, 0, 0, 0}, b, SW_L0CS);
        const float128 h0   = v_convert_bf16_to_f32_all_b(h0b);
        const float128 h1   = v_convert_bf16_to_f32_all_b(h1b);
        acc0 = v_f32_mac_b(g00, h0.v1, acc0, 0);
        acc1 = v_f32_mac_b(g01, h0.v2, acc1, 0);
        acc0 = v_f32_mac_b(g10, h1.v1, acc0, 0);
        acc1 = v_f32_mac_b(g11, h1.v2, acc1, 0);
      }
      const bfloat128 res =
          convert_float128_to_bfloat128((float128){acc0 * scale, acc1 * scale}, SW_RHNE);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, res, 0);
      if (write_tap != 0) {
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, tap_out, res, 0);
      }
    }
  }
}
