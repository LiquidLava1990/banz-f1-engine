// SPDX-License-Identifier: Apache-2.0
// 24-core tiled 4-stream mHC collapse: y[t, k] = sum_{j=0..3} pre_t[j, t] * x[t, j, k].
// x: BF16 {H, 4, T}, pre_t: FP32 {T, 4}, y: BF16 {H, T} (H % 128 == 0).
// Each (k_tile, t) writes an exact 256B cache line (128 BF16) with zero cross-core conflict.
void main(tensor x, tensor pre_t, tensor y) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[1]; t < end[1]; ++t) {
    const float p0 = s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, pre_t));
    const float p1 = s_f32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, pre_t));
    const float p2 = s_f32_ld_g(gen_addr((int5){t, 2, 0, 0, 0}, pre_t));
    const float p3 = s_f32_ld_g(gen_addr((int5){t, 3, 0, 0, 0}, pre_t));
    for (int kt = begin[0]; kt < end[0]; ++kt) {
      const int k = kt * 128;
      float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 0, t, 0, 0}, x), SW_LINEAR);
      float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 1, t, 0, 0}, x), SW_LINEAR);
      float128 c = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 2, t, 0, 0}, x), SW_LINEAR);
      float128 d = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 3, t, 0, 0}, x), SW_LINEAR);
      float128 out = {((a.v1 * p0 + b.v1 * p1) + c.v1 * p2) + d.v1 * p3,
                      ((a.v2 * p0 + b.v2 * p1) + c.v2 * p2) + d.v2 * p3};
      v_bf16_st_tnsr((int5){k, t, 0, 0, 0}, y, convert_float128_to_bfloat128(out, SW_LINEAR | SW_RHNE));
    }
  }
}
