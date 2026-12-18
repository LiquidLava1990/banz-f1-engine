// SPDX-License-Identifier: Apache-2.0
// x: {head_dim, heads_per_group, groups, T} (head_dim % 128 == 0);
// table: {round_up(rope_dim, 128), max_position} FP32.
// Each 128-wide table block holds 64 cosines then 64 sines for 64 rotary pairs,
// right-aligned so the last rope_dim elements of each head are rotated.
// output is either {head_dim, heads_per_group, groups, T} or
// {head_dim, heads_per_group, T, groups}. Positions are validated by the caller.
void main(tensor input, tensor positions, tensor table, tensor output, int inverse, int grouped, int rope_dim) {
  const int width = get_dim_size(input, 0);
  const int num_heads = get_dim_size(input, 1);
  const int num_groups = get_dim_size(input, 2);
  const int num_rows = s_i32_min(get_dim_size(input, 3), get_dim_size(positions, 0));
  const int table_width = get_dim_size(table, 0);
  const int max_pos = get_dim_size(table, 1);
  const int tail_start = width - table_width;
  if (width <= 0 || table_width <= 0 || tail_start < 0 || max_pos <= 0 ||
      rope_dim < 0 || rope_dim > table_width) {
    return;
  }
  const int skip_pairs = (table_width - rope_dim) >> 1;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int h_end = s_i32_min(end[0], num_heads);
  const int r_end = s_i32_min(end[1], num_rows);
  const int g_end = s_i32_min(end[2], num_groups);
  int64 lane = (int64)read_lane_id_4b_b();
  for (int group = begin[2]; group < g_end; ++group)
    for (int row = begin[1]; row < r_end; ++row) {
      int pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      if (pos < 0 || pos >= max_pos) {
        continue;
      }
      if (tail_start > 0) {
        for (int head = begin[0]; head < h_end; ++head) {
          for (int col = 0; col < tail_start; col += 128) {
            int5 ip = {col, head, group, row, 0};
            int5 op = grouped ? (int5){col, head, row, group, 0} : ip;
            v_bf16_st_tnsr(op, output, v_bf16_ld_tnsr_b(ip, input));
          }
        }
      }
      for (int tcol = 0; tcol < table_width; tcol += 128) {
        float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
        float64 s = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
        if (inverse) s = -s;
        const int skip = (tcol == 0) ? skip_pairs : 0;
        const int col = tail_start + tcol;
        for (int head = begin[0]; head < h_end; ++head) {
          int5 ip = {col, head, group, row, 0};
          int5 op = grouped ? (int5){col, head, row, group, 0} : ip;
          float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ip, input));
          float64 even = x.v1 * c - x.v2 * s;
          float64 odd = x.v2 * c + x.v1 * s;
          float128 y = {v_f32_sel_less_i32_b(lane, skip, x.v1, even),
                        v_f32_sel_less_i32_b(lane, skip, x.v2, odd)};
          v_bf16_st_tnsr(op, output, convert_float128_to_bfloat128(y, SW_RHNE));
        }
      }
    }
}
