// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Qwen4-35B-A3B Layer-1 PLE Signed-Sqrt Gate & Fuse (BF16).
//
// Zero SFU LUT usage (pure-VPU `tpc_sqrt_f32_safe`, `tpc_sigmoid_f32_safe`, 6-step butterfly dot ->
// `.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked, `.text << 64 KiB`).
// Zero `SW_L0CS` on stores, zero `SW_LANE_k`, explicit `0` element-offset on all `*_partial` ops.
//
// Modes (`mode` SRF):
//   0 = signed_sqrt_gate:
//         raw_g = dot(k_norm[s*D:(s+1)*D, t], q_norm[s*D:(s+1)*D, t]) * inv_sqrt_d
//         g     = sqrt(max(|raw_g|, eps)) * sign(raw_g)     (sign(0) = 0)
//         out[s*D+d, t] = bf16(sigmoid(g) * val[d, t])      (val [D, T] broadcast over s=0..S-1)
//         Tensors: k_norm[S*D,T], q_norm[S*D,T], val_or_h=val[D,T], delta_out(unused), out=gv[S*D,T]
//         grid: [S, T]
//   1 = fuse_add:
//         if stream_dim == 0: out = bf16(gv + conv_out)
//         else:               out = bf16(h + gv + conv_out)
//         Tensors: k_norm=gv[W,T], q_norm=conv_out[W,T], val_or_h=h[W,T], delta_out(unused), out[W,T]
//         grid: [ceil(W/128), T]
//   2 = fuse_add_with_delta:
//         delta_out = bf16(gv + conv_out)
//         out       = bf16(h + delta_out)
//         Tensors: k_norm=gv[W,T], q_norm=conv_out[W,T], val_or_h=h[W,T], delta_out[W,T], out[W,T]
//         grid: [ceil(W/128), T]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c qwen4_ple_gate_bf16.c -o qwen4_ple_gate_bf16.o

#include "../common/tpc_math_safe.h"

static inline float64 ple_reduce_add_f32_nolut(float64 x) {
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

void main(tensor k_norm,
          tensor q_norm,
          tensor val_or_h,
          tensor delta_out,
          tensor out,
          int mode,
          int stream_dim,
          float inv_sqrt_d,
          float eps) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  if (mode == 0) {
    const int D = (stream_dim > 0) ? stream_dim : get_dim_size(val_or_h, 0);
    const int total_w = s_i32_min(s_i32_min(get_dim_size(k_norm, 0), get_dim_size(q_norm, 0)),
                                  get_dim_size(out, 0));
    const int rows = s_i32_min(s_i32_min(get_dim_size(k_norm, 1), get_dim_size(q_norm, 1)),
                               s_i32_min(get_dim_size(val_or_h, 1), get_dim_size(out, 1)));
    if (D <= 0 || total_w < D || (int)get_dim_size(val_or_h, 0) < D || rows <= 0) return;

    const int S = total_w / D;
    const int s_end = s_i32_min(end[0], S);
    const int r_end = s_i32_min(end[1], rows);
    const int full_end = D & ~127;
    const int tail = D - full_end;
    const int64 lanes = (int64)read_lane_id_4b_b();

    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int s = begin[0]; s < s_end; ++s) {
        const int base_d = s * D;
        float64 acc0 = 0.0f;
        float64 acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < full_end; d += 128) {
          const int5 pos = {base_d + d, r, 0, 0, 0};
          const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, k_norm));
          const float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, q_norm));
          acc0 = v_f32_mac_b(kf.v1, qf.v1, acc0, 0);
          acc1 = v_f32_mac_b(kf.v2, qf.v2, acc1, 0);
        }
        if (tail > 0) {
          const char cnt = (char)(tail - 1);
          const int5 pos = {base_d + full_end, r, 0, 0, 0};
          const float128 kf = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_partial_b(pos, k_norm, cnt, 0), SW_LINEAR);
          const float128 qf = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_partial_b(pos, q_norm, cnt, 0), SW_LINEAR);
          acc0 += v_f32_sel_less_i32_b(lanes, tail, kf.v1 * qf.v1, 0.0f);
          acc1 += v_f32_sel_less_i32_b(lanes + 64, tail, kf.v2 * qf.v2, 0.0f);
        }
        const float64 dot_v = ple_reduce_add_f32_nolut(acc0 + acc1);
        const float64 raw_g = dot_v * inv_sqrt_d;
        const float64 abs_g = v_f32_abs_b(raw_g);
        const float64 mag = tpc_sqrt_f32_safe(v_f32_max_b(abs_g, eps));
        const float64 sgn = v_f32_sel_grt_f32_b(
            raw_g, 0.0f, 1.0f, v_f32_sel_less_f32_b(raw_g, 0.0f, -1.0f, 0.0f));
        const float64 gate_v = tpc_sigmoid_f32_safe(mag * sgn);

        #pragma clang loop unroll(disable)
        for (int d = 0; d < full_end; d += 128) {
          const float128 vf = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, val_or_h));
          const float128 of = {gate_v * vf.v1, gate_v * vf.v2};
          v_bf16_st_tnsr((int5){base_d + d, r, 0, 0, 0}, out,
                         convert_float128_to_bfloat128(of, SW_RHNE));
        }
        if (tail > 0) {
          const char cnt = (char)(tail - 1);
          const float128 vf = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_partial_b((int5){full_end, r, 0, 0, 0}, val_or_h, cnt, 0), SW_LINEAR);
          const float128 of = {gate_v * vf.v1, gate_v * vf.v2};
          v_bf16_st_tnsr_partial((int5){base_d + full_end, r, 0, 0, 0}, out,
                                 convert_float128_to_bfloat128(of, SW_LINEAR | SW_RHNE), cnt, 0);
        }
      }
    }
    return;
  }

  // mode == 1 or mode == 2: residual add (gv + conv_out) and optional + h
  const int W = s_i32_min(s_i32_min(get_dim_size(k_norm, 0), get_dim_size(q_norm, 0)),
                          get_dim_size(out, 0));
  const int rows = s_i32_min(s_i32_min(get_dim_size(k_norm, 1), get_dim_size(q_norm, 1)),
                             get_dim_size(out, 1));
  if (W <= 0 || rows <= 0) return;
  const int add_h = (mode == 2 || stream_dim != 0) ? 1 : 0;
  const int emit_delta = (mode == 2) ? 1 : 0;
  if (add_h != 0 && ((int)get_dim_size(val_or_h, 0) < W || (int)get_dim_size(val_or_h, 1) < rows)) return;
  if (emit_delta != 0 && ((int)get_dim_size(delta_out, 0) < W || (int)get_dim_size(delta_out, 1) < rows)) return;

  const int r_end = s_i32_min(end[1], rows);
  const int t_end = s_i32_min(end[0], (W + 127) >> 7);

  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int tile = begin[0]; tile < t_end; ++tile) {
      const int col = tile << 7;
      const int valid = s_i32_min(128, W - col);
      if (valid <= 0) continue;
      const char cnt = (char)(valid - 1);
      const int5 pos = {col, r, 0, 0, 0};
      const bfloat128 gv_raw = (valid == 128)
                                   ? v_bf16_ld_tnsr_b(pos, k_norm)
                                   : v_bf16_ld_tnsr_partial_b(pos, k_norm, cnt, 0);
      const bfloat128 cv_raw = (valid == 128)
                                   ? v_bf16_ld_tnsr_b(pos, q_norm)
                                   : v_bf16_ld_tnsr_partial_b(pos, q_norm, cnt, 0);
      const float128 gvf = v_convert_bf16_to_f32_all_b(gv_raw);
      const float128 cvf = v_convert_bf16_to_f32_all_b(cv_raw);
      float128 df = {gvf.v1 + cvf.v1, gvf.v2 + cvf.v2};
      if (emit_delta != 0) {
        const bfloat128 dbf = convert_float128_to_bfloat128(df, SW_RHNE);
        if (valid == 128) {
          v_bf16_st_tnsr(pos, delta_out, dbf);
        } else {
          v_bf16_st_tnsr_partial(pos, delta_out, dbf, cnt, 0);
        }
        df = v_convert_bf16_to_f32_all_b(dbf);
      }
      if (add_h != 0) {
        const bfloat128 h_raw = (valid == 128)
                                    ? v_bf16_ld_tnsr_b(pos, val_or_h)
                                    : v_bf16_ld_tnsr_partial_b(pos, val_or_h, cnt, 0);
        const float128 hf = v_convert_bf16_to_f32_all_b(h_raw);
        df.v1 += hf.v1;
        df.v2 += hf.v2;
      }
      const bfloat128 obf = convert_float128_to_bfloat128(df, SW_RHNE);
      if (valid == 128) {
        v_bf16_st_tnsr(pos, out, obf);
      } else {
        v_bf16_st_tnsr_partial(pos, out, obf, cnt, 0);
      }
    }
  }
}
