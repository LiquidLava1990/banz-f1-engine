// SPDX-License-Identifier: Apache-2.0
// x: {head_dim, heads_per_group, groups, T} (head_dim % 128 == 0);
// table: {round_up(rope_dim, 128), max_position} FP32.
// Each 128-wide table block holds 64 cosines then 64 sines for 64 rotary pairs,
// right-aligned so the last rope_dim elements of each head are rotated.
// output is either {head_dim, heads_per_group, groups, T} or
// {head_dim, heads_per_group, T, groups}. Positions are validated by the caller.
// Optional fused post-MME rescale mode (`grouped` bit 1 = 0x2):
//   - `grouped & 1`: output layout (0 = same as input, 1 = swapped T/groups)
//   - `grouped & 2`: enable post-MME rescale `(x * col_scale) * row_scale` on all
//     head_dim elements (both non-RoPE prefix [0..tail_start) and RoPE tail
//     [tail_start..width)) in a single 24-TPC pass, 0-ULP bit-exact with
//     `banz_dsv4_bf16_to_f8_row` Mode 1 followed by `rope_tail_bf16`.
//   - Trailing tensors `row_scale` (FP32 [T]) and `col_scale` (FP32 {head_dim,
//     heads_per_group, groups} or flat FP32 [head_dim * heads_per_group * groups])
//     are NEVER accessed when `(grouped & 2) == 0` (100% compatible with 4-tensor callers).

static inline bfloat128 rope_ld_in(int5 at, tensor t) {
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline float64 rope_ld_cs(int5 at, tensor t) {
#ifdef __TPC__
  return v_f32_ld_tnsr_b(at, t, 0);
#else
  return v_f32_ld_tnsr_b(at, t);
#endif
}

static inline int5 rope_cs_coord(int col, int head, int group, int width, int num_heads, int cs_is_3d) {
  if (cs_is_3d) {
    return (int5){col, head, group, 0, 0};
  }
  return (int5){(group * num_heads + head) * width + col, 0, 0, 0, 0};
}

// 0-ULP bit-exact post-MME rescale matching `banz_dsv4_bf16_to_f8_row.c` Mode 1:
// SW_LINEAR aligns lanes [0..63] with `cs0` and [64..127] with `cs1`.
static inline bfloat128 rope_rescale_bf16(bfloat128 raw, float64 cs0, float64 cs1, float64 rs_v) {
  const float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const float64 y0 = (f.v1 * cs0) * rs_v;
  const float64 y1 = (f.v2 * cs1) * rs_v;
  return convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
}

void main(tensor input,
          tensor positions,
          tensor table,
          tensor output,
          tensor row_scale,
          tensor col_scale,
          int inverse,
          int grouped,
          int rope_dim) {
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
  const int is_grouped = grouped & 1;
  const int rescale_en = grouped & 2;
  int cs_is_3d = 0;
  if (rescale_en) {
    if ((int)get_dim_size(row_scale, 0) < num_rows) {
      return;
    }
    const int cs_d0 = (int)get_dim_size(col_scale, 0);
    const int cs_d1 = (int)get_dim_size(col_scale, 1);
    const int cs_d2 = (int)get_dim_size(col_scale, 2);
    if (cs_d0 >= width && cs_d1 >= num_heads && cs_d2 >= num_groups) {
      cs_is_3d = 1;
    } else if (cs_d0 < width * num_heads * num_groups) {
      return;
    }
  }
  const int skip_pairs = (table_width - rope_dim) >> 1;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int h_end = s_i32_min(end[0], num_heads);
  const int r_end = s_i32_min(end[1], num_rows);
  const int g_end = s_i32_min(end[2], num_groups);
  if (begin[0] >= h_end || begin[1] >= r_end || begin[2] >= g_end) {
    return;
  }

  const int64 lane = (int64)read_lane_id_4b_b();
  if (!rescale_en) {
    for (int row = begin[1]; row < r_end; ++row) {
      const int pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      if (pos < 0 || pos >= max_pos) {
        continue;
      }

      if (tail_start > 0) {
        for (int group = begin[2]; group < g_end; ++group) {
          for (int head = begin[0]; head < h_end; ++head) {
            int col = 0;
            for (; col + 256 <= tail_start; col += 256) {
              const int5 ip0 = {col, head, group, row, 0};
              const int5 ip1 = {col + 128, head, group, row, 0};
              const int5 op0 = is_grouped ? (int5){col, head, row, group, 0} : ip0;
              const int5 op1 = is_grouped ? (int5){col + 128, head, row, group, 0} : ip1;
              const bfloat128 v0 = rope_ld_in(ip0, input);
              const bfloat128 v1 = rope_ld_in(ip1, input);
              v_bf16_st_tnsr(op0, output, v0);
              v_bf16_st_tnsr(op1, output, v1);
            }
            for (; col < tail_start; col += 128) {
              const int5 ip = {col, head, group, row, 0};
              const int5 op = is_grouped ? (int5){col, head, row, group, 0} : ip;
              v_bf16_st_tnsr(op, output, rope_ld_in(ip, input));
            }
          }
        }
      }

      for (int tcol = 0; tcol < table_width; tcol += 128) {
        const float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
        float64 s = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
        if (inverse) s = -s;
        const int skip = (tcol == 0) ? skip_pairs : 0;
        const int col = tail_start + tcol;
        for (int group = begin[2]; group < g_end; ++group) {
          int head = begin[0];
          for (; head + 1 < h_end; head += 2) {
            const int5 ip0 = {col, head, group, row, 0};
            const int5 ip1 = {col, head + 1, group, row, 0};
            const int5 op0 = is_grouped ? (int5){col, head, row, group, 0} : ip0;
            const int5 op1 = is_grouped ? (int5){col, head + 1, row, group, 0} : ip1;
            const bfloat128 raw0 = rope_ld_in(ip0, input);
            const bfloat128 raw1 = rope_ld_in(ip1, input);
            const float128 x0 = v_convert_bf16_to_f32_all_b(raw0);
            const float128 x1 = v_convert_bf16_to_f32_all_b(raw1);
            const float64 even0 = x0.v1 * c - x0.v2 * s;
            const float64 odd0 = x0.v2 * c + x0.v1 * s;
            const float64 even1 = x1.v1 * c - x1.v2 * s;
            const float64 odd1 = x1.v2 * c + x1.v1 * s;
            float128 y0, y1;
            if (skip > 0) {
              y0.v1 = v_f32_sel_less_i32_b(lane, skip, x0.v1, even0);
              y0.v2 = v_f32_sel_less_i32_b(lane, skip, x0.v2, odd0);
              y1.v1 = v_f32_sel_less_i32_b(lane, skip, x1.v1, even1);
              y1.v2 = v_f32_sel_less_i32_b(lane, skip, x1.v2, odd1);
            } else {
              y0.v1 = even0;
              y0.v2 = odd0;
              y1.v1 = even1;
              y1.v2 = odd1;
            }
            v_bf16_st_tnsr(op0, output, convert_float128_to_bfloat128(y0, SW_RHNE));
            v_bf16_st_tnsr(op1, output, convert_float128_to_bfloat128(y1, SW_RHNE));
          }
          if (head < h_end) {
            const int5 ip = {col, head, group, row, 0};
            const int5 op = is_grouped ? (int5){col, head, row, group, 0} : ip;
            const float128 x = v_convert_bf16_to_f32_all_b(rope_ld_in(ip, input));
            const float64 even = x.v1 * c - x.v2 * s;
            const float64 odd = x.v2 * c + x.v1 * s;
            float128 y;
            if (skip > 0) {
              y.v1 = v_f32_sel_less_i32_b(lane, skip, x.v1, even);
              y.v2 = v_f32_sel_less_i32_b(lane, skip, x.v2, odd);
            } else {
              y.v1 = even;
              y.v2 = odd;
            }
            v_bf16_st_tnsr(op, output, convert_float128_to_bfloat128(y, SW_RHNE));
          }
        }
      }
    }
    return;
  }

  // Fused post-MME rescale + RoPE path (`(grouped & 2) != 0`).
  for (int row = begin[1]; row < r_end; ++row) {
    const int pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
    if (pos < 0 || pos >= max_pos) {
      continue;
    }
    const float64 rs_v = (float64)s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, row_scale));

    if (tail_start > 0) {
      for (int group = begin[2]; group < g_end; ++group) {
        if (tail_start == 128) {
          // Common MLA head_dim=256 / table_width=128 fast path: 2-head interleaved prefix rescale.
          int head = begin[0];
          for (; head + 1 < h_end; head += 2) {
            const int5 ip0 = {0, head, group, row, 0};
            const int5 ip1 = {0, head + 1, group, row, 0};
            const int5 op0 = is_grouped ? (int5){0, head, row, group, 0} : ip0;
            const int5 op1 = is_grouped ? (int5){0, head + 1, row, group, 0} : ip1;
            const bfloat128 raw0 = rope_ld_in(ip0, input);
            const bfloat128 raw1 = rope_ld_in(ip1, input);
            const float64 cs0a = rope_ld_cs(rope_cs_coord(0, head, group, width, num_heads, cs_is_3d), col_scale);
            const float64 cs0b = rope_ld_cs(rope_cs_coord(64, head, group, width, num_heads, cs_is_3d), col_scale);
            const float64 cs1a = rope_ld_cs(rope_cs_coord(0, head + 1, group, width, num_heads, cs_is_3d), col_scale);
            const float64 cs1b = rope_ld_cs(rope_cs_coord(64, head + 1, group, width, num_heads, cs_is_3d), col_scale);
            const bfloat128 out0 = rope_rescale_bf16(raw0, cs0a, cs0b, rs_v);
            const bfloat128 out1 = rope_rescale_bf16(raw1, cs1a, cs1b, rs_v);
            v_bf16_st_tnsr(op0, output, out0);
            v_bf16_st_tnsr(op1, output, out1);
          }
          if (head < h_end) {
            const int5 ip = {0, head, group, row, 0};
            const int5 op = is_grouped ? (int5){0, head, row, group, 0} : ip;
            const bfloat128 raw = rope_ld_in(ip, input);
            const float64 csa = rope_ld_cs(rope_cs_coord(0, head, group, width, num_heads, cs_is_3d), col_scale);
            const float64 csb = rope_ld_cs(rope_cs_coord(64, head, group, width, num_heads, cs_is_3d), col_scale);
            v_bf16_st_tnsr(op, output, rope_rescale_bf16(raw, csa, csb, rs_v));
          }
        } else {
          for (int head = begin[0]; head < h_end; ++head) {
            int col = 0;
            for (; col + 256 <= tail_start; col += 256) {
              const int5 ip0 = {col, head, group, row, 0};
              const int5 ip1 = {col + 128, head, group, row, 0};
              const int5 op0 = is_grouped ? (int5){col, head, row, group, 0} : ip0;
              const int5 op1 = is_grouped ? (int5){col + 128, head, row, group, 0} : ip1;
              const bfloat128 raw0 = rope_ld_in(ip0, input);
              const bfloat128 raw1 = rope_ld_in(ip1, input);
              const float64 cs0a = rope_ld_cs(rope_cs_coord(col, head, group, width, num_heads, cs_is_3d), col_scale);
              const float64 cs0b = rope_ld_cs(rope_cs_coord(col + 64, head, group, width, num_heads, cs_is_3d), col_scale);
              const float64 cs1a = rope_ld_cs(rope_cs_coord(col + 128, head, group, width, num_heads, cs_is_3d), col_scale);
              const float64 cs1b = rope_ld_cs(rope_cs_coord(col + 192, head, group, width, num_heads, cs_is_3d), col_scale);
              v_bf16_st_tnsr(op0, output, rope_rescale_bf16(raw0, cs0a, cs0b, rs_v));
              v_bf16_st_tnsr(op1, output, rope_rescale_bf16(raw1, cs1a, cs1b, rs_v));
            }
            for (; col < tail_start; col += 128) {
              const int5 ip = {col, head, group, row, 0};
              const int5 op = is_grouped ? (int5){col, head, row, group, 0} : ip;
              const bfloat128 raw = rope_ld_in(ip, input);
              const float64 csa = rope_ld_cs(rope_cs_coord(col, head, group, width, num_heads, cs_is_3d), col_scale);
              const float64 csb = rope_ld_cs(rope_cs_coord(col + 64, head, group, width, num_heads, cs_is_3d), col_scale);
              v_bf16_st_tnsr(op, output, rope_rescale_bf16(raw, csa, csb, rs_v));
            }
          }
        }
      }
    }

    for (int tcol = 0; tcol < table_width; tcol += 128) {
      const float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
      float64 s = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
      if (inverse) s = -s;
      const int skip = (tcol == 0) ? skip_pairs : 0;
      const int col = tail_start + tcol;
      for (int group = begin[2]; group < g_end; ++group) {
        int head = begin[0];
        for (; head + 1 < h_end; head += 2) {
          const int5 ip0 = {col, head, group, row, 0};
          const int5 ip1 = {col, head + 1, group, row, 0};
          const int5 op0 = is_grouped ? (int5){col, head, row, group, 0} : ip0;
          const int5 op1 = is_grouped ? (int5){col, head + 1, row, group, 0} : ip1;
          const bfloat128 raw0 = rope_ld_in(ip0, input);
          const bfloat128 raw1 = rope_ld_in(ip1, input);
          const float64 cs0a = rope_ld_cs(rope_cs_coord(col, head, group, width, num_heads, cs_is_3d), col_scale);
          const float64 cs0b = rope_ld_cs(rope_cs_coord(col + 64, head, group, width, num_heads, cs_is_3d), col_scale);
          const float64 cs1a = rope_ld_cs(rope_cs_coord(col, head + 1, group, width, num_heads, cs_is_3d), col_scale);
          const float64 cs1b = rope_ld_cs(rope_cs_coord(col + 64, head + 1, group, width, num_heads, cs_is_3d), col_scale);
          const bfloat128 sc0 = rope_rescale_bf16(raw0, cs0a, cs0b, rs_v);
          const bfloat128 sc1 = rope_rescale_bf16(raw1, cs1a, cs1b, rs_v);
          const float128 x0 = v_convert_bf16_to_f32_all_b(sc0);
          const float128 x1 = v_convert_bf16_to_f32_all_b(sc1);
          const float64 even0 = x0.v1 * c - x0.v2 * s;
          const float64 odd0 = x0.v2 * c + x0.v1 * s;
          const float64 even1 = x1.v1 * c - x1.v2 * s;
          const float64 odd1 = x1.v2 * c + x1.v1 * s;
          float128 y0, y1;
          if (skip > 0) {
            y0.v1 = v_f32_sel_less_i32_b(lane, skip, x0.v1, even0);
            y0.v2 = v_f32_sel_less_i32_b(lane, skip, x0.v2, odd0);
            y1.v1 = v_f32_sel_less_i32_b(lane, skip, x1.v1, even1);
            y1.v2 = v_f32_sel_less_i32_b(lane, skip, x1.v2, odd1);
          } else {
            y0.v1 = even0;
            y0.v2 = odd0;
            y1.v1 = even1;
            y1.v2 = odd1;
          }
          v_bf16_st_tnsr(op0, output, convert_float128_to_bfloat128(y0, SW_RHNE));
          v_bf16_st_tnsr(op1, output, convert_float128_to_bfloat128(y1, SW_RHNE));
        }
        if (head < h_end) {
          const int5 ip = {col, head, group, row, 0};
          const int5 op = is_grouped ? (int5){col, head, row, group, 0} : ip;
          const bfloat128 raw = rope_ld_in(ip, input);
          const float64 csa = rope_ld_cs(rope_cs_coord(col, head, group, width, num_heads, cs_is_3d), col_scale);
          const float64 csb = rope_ld_cs(rope_cs_coord(col + 64, head, group, width, num_heads, cs_is_3d), col_scale);
          const float128 x = v_convert_bf16_to_f32_all_b(rope_rescale_bf16(raw, csa, csb, rs_v));
          const float64 even = x.v1 * c - x.v2 * s;
          const float64 odd = x.v2 * c + x.v1 * s;
          float128 y;
          if (skip > 0) {
            y.v1 = v_f32_sel_less_i32_b(lane, skip, x.v1, even);
            y.v2 = v_f32_sel_less_i32_b(lane, skip, x.v2, odd);
          } else {
            y.v1 = even;
            y.v2 = odd;
          }
          v_bf16_st_tnsr(op, output, convert_float128_to_bfloat128(y, SW_RHNE));
        }
      }
    }
  }
}
