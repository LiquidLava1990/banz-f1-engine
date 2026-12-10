// SPDX-License-Identifier: Apache-2.0
// raw {L, H, T}, weights {H, T}; padded scores {>= round_up(L,128), T}.
void main(tensor raw, tensor weights, tensor limits, tensor scores) {
  const int length = get_dim_size(raw, 0), heads = get_dim_size(raw, 1);
  const int padded = get_dim_size(scores, 0), rows = get_dim_size(scores, 1);
  const int64 lanes = (int64)read_lane_id_4b_b();
  const float neg_inf = -1.f / 0.f;
  const bfloat128 neg_inf_bf = (bfloat128)(bf16)neg_inf;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);
  for (int row = begin[1]; row < r_end; ++row) {
    const int reach = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, limits));
    for (int tile = begin[0]; tile < end[0]; ++tile) {
      int col = tile * 128;
      if (col >= padded) continue;
      int n = s_i32_min(128, length - col);
      // P1-12: Guard when `scores` is padded past round_up(length, 128) (avoid negative partial cnt).
      if (n <= 0) {
        v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, scores, neg_inf_bf);
        continue;
      }
      float64 a = 0.f, b = 0.f;
      for (int head = 0; head < heads; ++head) {
        const float w = s_bf16_ld_g(gen_addr((int5){head, row, 0, 0, 0}, weights));
        bfloat128 v = (n == 128)
                          ? v_bf16_ld_tnsr_b((int5){col, head, row, 0, 0}, raw)
                          : v_bf16_ld_tnsr_partial_b((int5){col, head, row, 0, 0}, raw, (char)(n - 1), 0);
        float128 x = convert_bfloat128_to_float128(v, SW_LINEAR);
        // The reference multiplies two BF16 tensors before its FP32 sum.
        float128 product = {v_f32_max_b(x.v1, 0.f) * w, v_f32_max_b(x.v2, 0.f) * w};
        float128 rounded = convert_bfloat128_to_float128(
            convert_float128_to_bfloat128(product, SW_LINEAR | SW_RHNE), SW_LINEAR);
        a += rounded.v1;
        b += rounded.v2;
      }
      a = v_f32_sel_less_i32_b(lanes + col, reach, a, neg_inf);
      b = v_f32_sel_less_i32_b(lanes + col + 64, reach, b, neg_inf);
      float128 pair = {a, b};
      v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, scores,
                     convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE));
    }
  }
}
