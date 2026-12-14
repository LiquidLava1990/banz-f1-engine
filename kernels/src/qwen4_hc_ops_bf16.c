// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Qwen4-35B-A3B Low-Rank HyperConnection & MoE Ops (BF16).
//
// Zero SFU LUT usage (pure-VPU `tpc_math_safe.h` + 6-step butterfly reduction ->
// `.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked, `.text << 64 KiB`).
// Zero `SW_L0CS` on stores, zero `SW_LANE_k`, explicit `0` element-offset on all `*_partial` ops.
//
// Modes (`mode` SRF):
//   0 = silu_scale_bf16:       out[d, t] = bf16((a[d, t] * scale) * sigmoid(a[d, t] * scale))
//                              grid: [ceil(D/128), T]  (out may alias a)
//   1 = hc_gated_mean4_bf16:   out[d, t] = bf16(scale * sum_{s=0..3}(sigmoid(a[s*H+d, t]) * b[s*H+d, t]))
//                              a=up_raw[4H,T], b=h_norm[4H,T], out=mixed[H,T], param0=H, scale=0.25f
//                              grid: [ceil(H/128), T]
//   2 = hc_post_inject_bf16:   out[s*H+d, t] = bf16(a[s*H+d, t] + 2*sigmoid(c[s, t]*scale) * b[d, t])
//                              a=h[4H,T], b=y[H,T], c=raw_inj[4,T] BF16, out=h_out[4H,T] (may alias a)
//                              param0=H, scale=0.25f, grid: [ceil(H/128), T]
//   3 = repeat4_bf16:          out[s*H+d, t] = a[d, t]  for s=0..S-1 (S = param0 > 0 ? param0 : 4)
//                              grid: [ceil(H/128), T]
//   4 = bf16_to_f32:           out[d, t] = f32(a[d, t])  (for GDN a/b [32, T] or [64, T])
//                              grid: [ceil(D/64), T]
//   5 = shared_gate_add_bf16:  out[d, t] = bf16(out[d, t] + sigmoid(dot(a[:, t], b[:, 0])) * c[d, t])
//                              a=x[D,T], b=w_gate[D,1], c=y_shared[D,T], out=y_routed[D,T] (in-place)
//                              grid: [T]
//   6 = moe_weighted_sum_bf16: out[d, t] = bf16(sum_{k=0..K-1}(b[k, t] * a[d, k, t]))
//                              a=expert_outs[D,K,T] BF16, b=topk_weights[K,T] FP32, out=y_routed[D,T] BF16
//                              param0=K, grid: [ceil(D/128), T]
//   7 = grouped_rmsnorm_1p:    4-stream independent zero-centered GemmaRMSNorm (single-step 1+w):
//                              out[s*G+d, t] = bf16(a[s*G+d, t] * rsqrt(mean(x^2)+scale) * (1 + b[s*G+d]))
//                              a=x[S*G,T], b=gamma[S*G], out=y[S*G,T], param0=G (2048), scale=eps (1e-6f)
//                              grid: [S, T]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c qwen4_hc_ops_bf16.c -o qwen4_hc_ops_bf16.o

#include "../common/tpc_math_safe.h"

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

static inline float128 q4_ld_bf16_f32(tensor t, int5 pos, int valid) {
  const bfloat128 raw = (valid == 128)
                            ? v_bf16_ld_tnsr_b(pos, t)
                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
  return v_convert_bf16_to_f32_all_b(raw);
}

static inline void q4_st_f32_bf16(tensor t, int5 pos, float128 v, int valid) {
  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(pos, t, obf);
  } else {
    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);
  }
}

void main(tensor a,
          tensor b,
          tensor c,
          tensor out,
          int mode,
          int param0,
          float scale) {
#ifdef BANZ_HC_MODE
  // Isolated decode objects retain the generic tensor and scalar ABI.
  if (mode != BANZ_HC_MODE) return;
#endif
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  if (mode == 0) {
    // silu_scale_bf16: out[d, t] = bf16((a[d, t] * scale) * sigmoid(a[d, t] * scale))
    const int width = s_i32_min(get_dim_size(a, 0), get_dim_size(out, 0));
    const int rows  = s_i32_min(get_dim_size(a, 1), get_dim_size(out, 1));
    if (width <= 0 || rows <= 0) return;
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (width + 127) >> 7);
#ifdef BANZ_HC_MODE
    if (width & 127) return;
#else
    const int fast_t_end = s_i32_min(t_end, width >> 7);
#endif
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      int tile = begin[0];
#ifndef BANZ_HC_MODE
      if (param0 <= 1) {
      #pragma clang loop unroll(disable)
      for (; tile + 1 < fast_t_end; tile += 2) {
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
        TPC_SIGMOID_F32_QUAD(z00, z01, z10, z11, s00, s01, s10, s11);
        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){z00 * s00, z01 * s01}, SW_RHNE));
        v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){z10 * s10, z11 * s11}, SW_RHNE));
      }
      }
#endif
      #pragma clang loop unroll(disable)
      for (; tile < t_end; ++tile) {
        const int col = tile << 7;
#ifdef BANZ_HC_MODE
        const int valid = 128;
#else
        const int valid = s_i32_min(128, width - col);
#endif
        if (valid <= 0) continue;
        const int5 pos = {col, r, 0, 0, 0};
        float128 xf = q4_ld_bf16_f32(a, pos, valid);
        if (param0 > 1) {
          #pragma clang loop unroll(disable)
          for (int sp = 1; sp < param0; ++sp) {
            const float128 xp = q4_ld_bf16_f32(a, (int5){col, sp * rows + r, 0, 0, 0}, valid);
            xf.v1 = xf.v1 + xp.v1;
            xf.v2 = xf.v2 + xp.v2;
          }
        }
        float64 o0 = 0.0f, o1 = 0.0f;
#ifdef BANZ_HC_MODE
        #pragma clang loop unroll(full)
#else
        #pragma clang loop unroll(disable)
#endif
        for (int h = 0; h < 2; ++h) {
          const float64 z = ((h == 0) ? xf.v1 : xf.v2) * scale;
          const float64 y = z * tpc_sigmoid_f32_safe(z);
          if (h == 0) o0 = y;
          else        o1 = y;
        }
        q4_st_f32_bf16(out, pos, (float128){o0, o1}, valid);
      }
    }
    return;
  }

  if (mode == 1) {
    // hc_gated_mean4_bf16: out[d, t] = bf16(scale * sum_{s=0..3}(sigmoid(a[s*H+d, t]) * b[s*H+d, t]))
    const int H = (param0 > 0) ? param0 : get_dim_size(out, 0);
    const int rows = s_i32_min(get_dim_size(out, 1),
                               s_i32_min(get_dim_size(a, 1), get_dim_size(b, 1)));
    const int a_w = (int)get_dim_size(a, 0);
    const int b_w = (int)get_dim_size(b, 0);
    const int o_w = (int)get_dim_size(out, 0);
    if (H <= 0 || rows <= 0 || o_w < H || a_w < H * 4 || b_w < H * 4) return;
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (H + 127) >> 7);
#ifdef BANZ_HC_MODE
    if ((H & 127) != 0) return;
#endif
    if ((H & 127) == 0) {
      #pragma clang loop unroll(disable)
      for (int r = begin[1]; r < r_end; ++r) {
        #pragma clang loop unroll(disable)
        for (int tile = begin[0]; tile < t_end; ++tile) {
          const int col = tile << 7;
          float64 acc0 = 0.0f;
          float64 acc1 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int s = 0; s < 4; s += 2) {
            const int c0 = s * H + col;
            const int c1 = c0 + H;
            const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, a, SW_L0CS);
            const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, a, SW_L0CS);
            const bfloat128 h0b = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, b, SW_L0CS);
            const bfloat128 h1b = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, b, SW_L0CS);
            const float128 u0 = v_convert_bf16_to_f32_all_b(u0b);
            const float128 u1 = v_convert_bf16_to_f32_all_b(u1b);
            float64 g00, g01, g10, g11;
            TPC_SIGMOID_F32_QUAD(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
            const float128 h0 = v_convert_bf16_to_f32_all_b(h0b);
            const float128 h1 = v_convert_bf16_to_f32_all_b(h1b);
            acc0 = v_f32_mac_b(g00, h0.v1, acc0, 0);
            acc1 = v_f32_mac_b(g01, h0.v2, acc1, 0);
            acc0 = v_f32_mac_b(g10, h1.v1, acc0, 0);
            acc1 = v_f32_mac_b(g11, h1.v2, acc1, 0);
          }
          const bfloat128 obf = convert_float128_to_bfloat128(
              (float128){acc0 * scale, acc1 * scale}, SW_RHNE);
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, obf);
        }
      }
      return;
    }
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int tile = begin[0]; tile < t_end; ++tile) {
        const int col = tile << 7;
        const int valid = s_i32_min(128, H - col);
        if (valid <= 0) continue;
        float64 acc0 = 0.0f;
        float64 acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
          const int5 sp = {s * H + col, r, 0, 0, 0};
          const float128 uf = q4_ld_bf16_f32(a, sp, valid);
          const float128 hf = q4_ld_bf16_f32(b, sp, valid);
          #pragma clang loop unroll(disable)
          for (int hi = 0; hi < 2; ++hi) {
            const float64 u_h = (hi == 0) ? uf.v1 : uf.v2;
            const float64 h_h = (hi == 0) ? hf.v1 : hf.v2;
            const float64 g_h = tpc_sigmoid_f32_safe(u_h);
            if (hi == 0) acc0 = v_f32_mac_b(g_h, h_h, acc0, 0);
            else         acc1 = v_f32_mac_b(g_h, h_h, acc1, 0);
          }
        }
        q4_st_f32_bf16(out, (int5){col, r, 0, 0, 0}, (float128){acc0 * scale, acc1 * scale}, valid);
      }
    }
    return;
  }

  if (mode == 2) {
    // hc_post_inject_bf16: out[s*H+d, t] = bf16(a[s*H+d, t] + 2*sigmoid(c[s, t]*scale) * b[d, t])
    const int H = (param0 > 0) ? param0 : get_dim_size(b, 0);
    const int rows = s_i32_min(s_i32_min(get_dim_size(a, 1), get_dim_size(b, 1)),
                               s_i32_min(get_dim_size(c, 1), get_dim_size(out, 1)));
    const int c_dim0 = (int)get_dim_size(c, 0);
    const int a_w = (int)get_dim_size(a, 0);
    const int o_w = (int)get_dim_size(out, 0);
    if (H <= 0 || rows <= 0 || c_dim0 < 4 || a_w < H * 4 || o_w < H * 4) {
      return;
    }
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (H + 127) >> 7);
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      // Load 4 BF16 raw_inj scalars and compute 2*sigmoid(raw*scale) purely in VPU (0 SFU LUTs).
      const bfloat128 raw_bf = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, c, 3, 0);
      const float64 raw_f = convert_bfloat128_to_float128(raw_bf, SW_LINEAR).v1 * scale;
      const float64 inj_v = 2.0f * tpc_sigmoid_f32_safe(raw_f);
      float64 inj_g = v_f32_mov_dual_group_all_b(inj_v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      inj_g = v_f32_mov_group_b(inj_g, 0xFFFFFFFFu,
                                SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                    SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                inj_g);
      const float64 w0 = v_f32_shuffle_b(inj_g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
      const float64 w1 = v_f32_shuffle_b(inj_g, (uchar256)((uint64)(0x81u * 0x01010101u)), 0, 0);
      const float64 w2 = v_f32_shuffle_b(inj_g, (uchar256)((uint64)(0x82u * 0x01010101u)), 0, 0);
      const float64 w3 = v_f32_shuffle_b(inj_g, (uchar256)((uint64)(0x83u * 0x01010101u)), 0, 0);
      #pragma clang loop unroll(disable)
      for (int tile = begin[0]; tile < t_end; ++tile) {
        const int col = tile << 7;
        const int valid = s_i32_min(128, H - col);
        if (valid <= 0) continue;
        const float128 yf = q4_ld_bf16_f32(b, (int5){col, r, 0, 0, 0}, valid);
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
          const int5 sp = {s * H + col, r, 0, 0, 0};
          const float128 hf = q4_ld_bf16_f32(a, sp, valid);
          const float64 w = (s == 0) ? w0 : ((s == 1) ? w1 : ((s == 2) ? w2 : w3));
          const float128 of = {
              v_f32_mac_b(w, yf.v1, hf.v1, 0),
              v_f32_mac_b(w, yf.v2, hf.v2, 0),
          };
          q4_st_f32_bf16(out, sp, of, valid);
        }
      }
    }
    return;
  }

  if (mode == 3) {
    // repeat4_bf16: out[s*H+d, t] = a[d, t] for s = 0..S-1
    const int S = (param0 > 0) ? param0 : 4;
    const int H = get_dim_size(a, 0);
    const int rows = s_i32_min(get_dim_size(a, 1), get_dim_size(out, 1));
    const int o_w = (int)get_dim_size(out, 0);
    if (H <= 0 || rows <= 0 || o_w < H * S) return;
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (H + 127) >> 7);
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int tile = begin[0]; tile < t_end; ++tile) {
        const int col = tile << 7;
        const int valid = s_i32_min(128, H - col);
        if (valid <= 0) continue;
        const char cnt = (char)(valid - 1);
        const bfloat128 v = (valid == 128)
                                ? v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, a)
                                : v_bf16_ld_tnsr_partial_b((int5){col, r, 0, 0, 0}, a, cnt, 0);
        #pragma clang loop unroll(disable)
        for (int s = 0; s < S; ++s) {
          const int5 op = {s * H + col, r, 0, 0, 0};
          if (valid == 128) {
            v_bf16_st_tnsr(op, out, v);
          } else {
            v_bf16_st_tnsr_partial(op, out, v, cnt, 0);
          }
        }
      }
    }
    return;
  }

  if (mode == 4) {
    // bf16_to_f32: out[d, t] = f32(a[d, t]) (64-element FP32 tiles)
    const int width = s_i32_min(get_dim_size(a, 0), get_dim_size(out, 0));
    const int rows  = s_i32_min(get_dim_size(a, 1), get_dim_size(out, 1));
    if (width <= 0 || rows <= 0) return;
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (width + 63) >> 6);
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int tile = begin[0]; tile < t_end; ++tile) {
        const int col = tile << 6;
        const int valid = s_i32_min(64, width - col);
        if (valid <= 0) continue;
        const char cnt = (char)(valid - 1);
        const int5 pos = {col, r, 0, 0, 0};
        const bfloat128 raw = v_bf16_ld_tnsr_partial_b(pos, a, cnt, 0);
        const float64 fv = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
        if (valid == 64) {
          v_f32_st_tnsr(pos, out, fv);
        } else {
          v_f32_st_tnsr_partial(pos, out, fv, cnt, 0);
        }
      }
    }
    return;
  }

  if (mode == 5) {
    // shared_gate_add_bf16: out[d, t] = bf16(out[d, t] + sigmoid(dot(a[:, t], b[:, 0])) * c[d, t])
    const int D = s_i32_min(s_i32_min(get_dim_size(a, 0), get_dim_size(b, 0)),
                            s_i32_min(get_dim_size(c, 0), get_dim_size(out, 0)));
    const int rows = s_i32_min(s_i32_min(get_dim_size(a, 1), get_dim_size(c, 1)),
                               get_dim_size(out, 1));
    if (D <= 0 || rows <= 0 || get_dim_size(b, 1) < 1) return;
    const int full_end = D & ~127;
    const int tail = D - full_end;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int r_end = s_i32_min(end[0], rows);
    #pragma clang loop unroll(disable)
    for (int r = begin[0]; r < r_end; ++r) {
      float64 acc0 = 0.0f;
      float64 acc1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < full_end; d += 128) {
        const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, a));
        const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, b));
        acc0 = v_f32_mac_b(xf.v1, wf.v1, acc0, 0);
        acc1 = v_f32_mac_b(xf.v2, wf.v2, acc1, 0);
      }
      if (tail > 0) {
        const char cnt = (char)(tail - 1);
        const float128 xf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){full_end, r, 0, 0, 0}, a, cnt, 0), SW_LINEAR);
        const float128 wf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){full_end, 0, 0, 0, 0}, b, cnt, 0), SW_LINEAR);
        acc0 += v_f32_sel_less_i32_b(lanes, tail, xf.v1 * wf.v1, 0.0f);
        acc1 += v_f32_sel_less_i32_b(lanes + 64, tail, xf.v2 * wf.v2, 0.0f);
      }
      const float64 dot_v = q4_reduce_add_f32_nolut(acc0 + acc1);
      const float64 gate_v = tpc_sigmoid_f32_safe(dot_v);
      #pragma clang loop unroll(disable)
      for (int d = 0; d < full_end; d += 128) {
        const int5 pos = {d, r, 0, 0, 0};
        const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, c));
        const float128 rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, out));
        const float128 of = {
            v_f32_mac_b(gate_v, sf.v1, rf.v1, 0),
            v_f32_mac_b(gate_v, sf.v2, rf.v2, 0),
        };
        v_bf16_st_tnsr(pos, out, convert_float128_to_bfloat128(of, SW_RHNE));
      }
      if (tail > 0) {
        const char cnt = (char)(tail - 1);
        const int5 pos = {full_end, r, 0, 0, 0};
        const float128 sf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b(pos, c, cnt, 0), SW_LINEAR);
        const float128 rf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b(pos, out, cnt, 0), SW_LINEAR);
        const float128 of = {
            v_f32_mac_b(gate_v, sf.v1, rf.v1, 0),
            v_f32_mac_b(gate_v, sf.v2, rf.v2, 0),
        };
        v_bf16_st_tnsr_partial(pos, out, convert_float128_to_bfloat128(of, SW_LINEAR | SW_RHNE),
                               cnt, 0);
      }
    }
    return;
  }

  if (mode == 6) {
    // moe_weighted_sum_bf16: out[d, t] = bf16(sum_{k=0..K-1}(b[k, t] * a[d, k, t]))
    const int D = s_i32_min(get_dim_size(a, 0), get_dim_size(out, 0));
    const int K_cap = s_i32_min(get_dim_size(a, 1), get_dim_size(b, 0));
    const int K = (param0 > 0) ? s_i32_min(param0, K_cap) : K_cap;
    const int rows = s_i32_min(s_i32_min(get_dim_size(a, 2), get_dim_size(b, 1)),
                               get_dim_size(out, 1));
    if (D <= 0 || K <= 0 || rows <= 0) return;
    const int r_end = s_i32_min(end[1], rows);
    const int t_end = s_i32_min(end[0], (D + 127) >> 7);
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int tile = begin[0]; tile < t_end; ++tile) {
        const int col = tile << 7;
        const int valid = s_i32_min(128, D - col);
        if (valid <= 0) continue;
        float64 acc0 = 0.0f;
        float64 acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < K; ++k) {
          const float wk = s_f32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, b));
          const float64 wv = (float64)wk;
          const float128 ef = q4_ld_bf16_f32(a, (int5){col, k, r, 0, 0}, valid);
          acc0 = v_f32_mac_b(wv, ef.v1, acc0, 0);
          acc1 = v_f32_mac_b(wv, ef.v2, acc1, 0);
        }
        q4_st_f32_bf16(out, (int5){col, r, 0, 0, 0}, (float128){acc0, acc1}, valid);
      }
    }
    return;
  }

  if (mode == 7) {
    // grouped_rmsnorm_1p: out[s*G+d, t] = bf16(a[s*G+d, t] * rsqrt(mean(x^2)+scale) * (1 + b[s*G+d]))
    const int G = (param0 > 0) ? param0 : 2048;
    const int total_w = s_i32_min(s_i32_min(get_dim_size(a, 0), get_dim_size(b, 0)),
                                  get_dim_size(out, 0));
    const int rows = s_i32_min(get_dim_size(a, 1), get_dim_size(out, 1));
    if (G <= 0 || (G & 127) != 0 || total_w < G || rows <= 0) return;
    const int S = total_w / G;
    const int s_end = s_i32_min(end[0], S);
    const int r_end = s_i32_min(end[1], rows);
    const float64 inv_g = tpc_rcp_nonneg_f32((float64)(float)G);
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      #pragma clang loop unroll(disable)
      for (int s = begin[0]; s < s_end; ++s) {
        const int base_d = s * G;
        float128 ss = {(float64)0.0f, (float64)0.0f};
        #pragma clang loop unroll(disable)
        for (int d = 0; d < G; d += 128) {
          const bfloat128 xv = v_bf16_ld_tnsr_b((int5){base_d + d, r, 0, 0, 0}, a);
          ss = v_bf16_mac_acc32_b(xv, xv, ss);
        }
        const float64 sum = q4_reduce_add_f32_nolut(ss.v1 + ss.v2);
        const float64 inv = tpc_rsqrt_f32_safe(sum * inv_g + scale);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < G; d += 128) {
          const int col = base_d + d;
          const int5 pos = {col, r, 0, 0, 0};
          const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, a));
          const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, b));
          const float128 of = {
              (xf.v1 * inv) * (wf.v1 + 1.0f),
              (xf.v2 * inv) * (wf.v2 + 1.0f),
          };
          v_bf16_st_tnsr(pos, out, convert_float128_to_bfloat128(of, SW_RHNE));
        }
      }
    }
    return;
  }
}
