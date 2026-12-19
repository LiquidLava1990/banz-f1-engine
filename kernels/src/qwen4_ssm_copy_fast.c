// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pipelined 8-row BF16[256, N] SSM copy (replaces slow generic hc_ops_bf16.o mode=3).
// Pure VPU, zero SFU LUTs, zero spills. Bit-exact copy.

#include "../common/tpc_math_safe.h"

void main(tensor src, tensor dst, int ssm_rows) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = s_i32_max(beg[1], 0);
  const int r_end = s_i32_min(end[1], ssm_rows);
  int sr = r_beg;
  #pragma clang loop unroll(disable)
  for (; sr + 7 < r_end; sr += 8) {
    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0,   sr + 0, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, sr + 0, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   sr + 1, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, sr + 1, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0,   sr + 2, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, sr + 2, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0,   sr + 3, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, sr + 3, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 e0 = v_bf16_ld_tnsr_b((int5){0,   sr + 4, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 e1 = v_bf16_ld_tnsr_b((int5){128, sr + 4, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 f0 = v_bf16_ld_tnsr_b((int5){0,   sr + 5, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 f1 = v_bf16_ld_tnsr_b((int5){128, sr + 5, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){0,   sr + 6, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){128, sr + 6, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){0,   sr + 7, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){128, sr + 7, 0, 0, 0}, src, SW_L0CS);
    v_bf16_st_tnsr((int5){0,   sr + 0, 0, 0, 0}, dst, a0, 0);
    v_bf16_st_tnsr((int5){128, sr + 0, 0, 0, 0}, dst, a1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 1, 0, 0, 0}, dst, b0, 0);
    v_bf16_st_tnsr((int5){128, sr + 1, 0, 0, 0}, dst, b1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 2, 0, 0, 0}, dst, c0, 0);
    v_bf16_st_tnsr((int5){128, sr + 2, 0, 0, 0}, dst, c1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 3, 0, 0, 0}, dst, d0, 0);
    v_bf16_st_tnsr((int5){128, sr + 3, 0, 0, 0}, dst, d1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 4, 0, 0, 0}, dst, e0, 0);
    v_bf16_st_tnsr((int5){128, sr + 4, 0, 0, 0}, dst, e1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 5, 0, 0, 0}, dst, f0, 0);
    v_bf16_st_tnsr((int5){128, sr + 5, 0, 0, 0}, dst, f1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 6, 0, 0, 0}, dst, g0, 0);
    v_bf16_st_tnsr((int5){128, sr + 6, 0, 0, 0}, dst, g1, 0);
    v_bf16_st_tnsr((int5){0,   sr + 7, 0, 0, 0}, dst, h0, 0);
    v_bf16_st_tnsr((int5){128, sr + 7, 0, 0, 0}, dst, h1, 0);
  }
  #pragma clang loop unroll(disable)
  for (; sr < r_end; ++sr) {
    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0,   sr, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, sr, 0, 0, 0}, src, SW_L0CS);
    v_bf16_st_tnsr((int5){0,   sr, 0, 0, 0}, dst, v0, 0);
    v_bf16_st_tnsr((int5){128, sr, 0, 0, 0}, dst, v1, 0);
  }
}
