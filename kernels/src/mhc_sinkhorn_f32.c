// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room 4-Way Quad-Interleaved 4-Stream mHC Sinkhorn Kernel (`mhc_sinkhorn_f32`).
//
// Zero HBM intermediates across all iterations (64-token tiles own exact 256B cache lines per
// feature row in all outputs, pure 64-lane V-pipe, 0 SFU LUTs -> `.tpc_metadata[4] == 0x00`).
// Ported from live Card-5 verified `poc_mhc_sink_quad` (P6-15, 1.22x-1.31x faster than serial,
// `comb cos = 1.00000000, max = 1.19e-7, nan = 0`), upgraded to 3-step NR quad sigmoid for
// 0-ULP FP32 bit-exact `pre_t` / `post_t` parity with `tpc_sigmoid_f32_safe`.
//
// Tensor 0 (mixes_t): FP32 [T, 24]  direct MME output fn @ x^T (strided dim1 ok)
// Tensor 1 (ms):      FP32 [T]      per-token mean square from `mhc_ms_bf16` or `mhc_ms_post` mode 3
// Tensor 2 (scale):   FP32 [3]      (pre_scale, post_scale, res_scale)
// Tensor 3 (base):    FP32 [24]     (pre_bias[4], post_bias[4], res_bias[16])
// Tensor 4 (pre_t):   FP32 [T, 4]   output pre-collapse weights
// Tensor 5 (post_t):  FP32 [T, 4]   output post-inject weights
// Tensor 6 (comb_t):  FP32 [T, 16]  output 4x4 doubly-stochastic mixing matrix
// Grid: {ceil(T / 64), 1, 1}
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c mhc_sinkhorn_f32.c -o mhc_sinkhorn_f32.o

#include "../common/tpc_math_safe.h"

// 4-way quad-interleaved 3-step NR reciprocal for non-negative Sinkhorn sums in [0, 4 + eps].
#define MHC_QUAD_RCP_POS(X0, X1, X2, X3, O0, O1, O2, O3)                                       \
  do {                                                                                         \
    const float64 _one = (float64)1.0f;                                                        \
    const float64 _s0 = v_f32_sel_grt_f32_b((X0), 0.0f, (X0), _one);                           \
    const float64 _s1 = v_f32_sel_grt_f32_b((X1), 0.0f, (X1), _one);                           \
    const float64 _s2 = v_f32_sel_grt_f32_b((X2), 0.0f, (X2), _one);                           \
    const float64 _s3 = v_f32_sel_grt_f32_b((X3), 0.0f, (X3), _one);                           \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                         \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                         \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                         \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                         \
    _Pragma("clang loop unroll(full)")                                                         \
    for (int _k = 0; _k < 3; ++_k) {                                                           \
      const float64 _e0 = _one - _s0 * _y0;                                                    \
      const float64 _e1 = _one - _s1 * _y1;                                                    \
      const float64 _e2 = _one - _s2 * _y2;                                                    \
      const float64 _e3 = _one - _s3 * _y3;                                                    \
      _y0 = v_f32_mac_b(_y0, _e0, _y0, 0);                                                     \
      _y1 = v_f32_mac_b(_y1, _e1, _y1, 0);                                                     \
      _y2 = v_f32_mac_b(_y2, _e2, _y2, 0);                                                     \
      _y3 = v_f32_mac_b(_y3, _e3, _y3, 0);                                                     \
    }                                                                                          \
    (O0) = v_f32_sel_grt_f32_b((X0), 0.0f, _y0, (float64)0.0f);                                \
    (O1) = v_f32_sel_grt_f32_b((X1), 0.0f, _y1, (float64)0.0f);                                \
    (O2) = v_f32_sel_grt_f32_b((X2), 0.0f, _y2, (float64)0.0f);                                \
    (O3) = v_f32_sel_grt_f32_b((X3), 0.0f, _y3, (float64)0.0f);                                \
  } while (0)

void main(tensor mixes_t, tensor ms, tensor scale, tensor base,
          tensor pre_t, tensor post_t, tensor comb_t,
          float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
          float post_mult, int sinkhorn_iters) {
  const int tokens = get_dim_size(ms, 0);
  if (tokens <= 0 || get_dim_size(scale, 0) < 3 || get_dim_size(base, 0) < 24 ||
      get_dim_size(mixes_t, 1) < 24) {
    return;
  }

  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float s2 = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  float b[24];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 24; ++i)
    b[i] = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, base));

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int t_beg  = s_i32_max(begin[0], 0);
  const int t_end  = s_i32_min(end[0], (tokens + 63) >> 6);
  #pragma clang loop unroll(disable)
  for (int tile = t_beg; tile < t_end; ++tile) {
    const int t = tile << 6;
    if (t >= tokens) continue;
    const char count = (char)(s_i32_min(64, tokens - t) - 1);
    const float64 inv = tpc_rsqrt_f32_safe(
        v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0, 0) + rms_eps);

    // 4-way quad 3-step NR sigmoid for pre_t and post_t (0-ULP FP32 exact match to stock!).
    const float64 px0 = (v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s0 + b[0];
    const float64 px1 = (v_f32_ld_tnsr_partial_b((int5){t, 1, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s0 + b[1];
    const float64 px2 = (v_f32_ld_tnsr_partial_b((int5){t, 2, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s0 + b[2];
    const float64 px3 = (v_f32_ld_tnsr_partial_b((int5){t, 3, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s0 + b[3];
    float64 po0, po1, po2, po3;
    TPC_SIGMOID_F32_QUAD(px0, px1, px2, px3, po0, po1, po2, po3);
    v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, pre_t, po0 + hc_pre_eps, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 1, 0, 0, 0}, pre_t, po1 + hc_pre_eps, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 2, 0, 0, 0}, pre_t, po2 + hc_pre_eps, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 3, 0, 0, 0}, pre_t, po3 + hc_pre_eps, count, 0, 0);

    const float64 qx0 = (v_f32_ld_tnsr_partial_b((int5){t, 4, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s1 + b[4];
    const float64 qx1 = (v_f32_ld_tnsr_partial_b((int5){t, 5, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s1 + b[5];
    const float64 qx2 = (v_f32_ld_tnsr_partial_b((int5){t, 6, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s1 + b[6];
    const float64 qx3 = (v_f32_ld_tnsr_partial_b((int5){t, 7, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s1 + b[7];
    float64 qo0, qo1, qo2, qo3;
    TPC_SIGMOID_F32_QUAD(qx0, qx1, qx2, qx3, qo0, qo1, qo2, qo3);
    v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, post_t, post_mult * qo0, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 1, 0, 0, 0}, post_t, post_mult * qo1, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 2, 0, 0, 0}, post_t, post_mult * qo2, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 3, 0, 0, 0}, post_t, post_mult * qo3, count, 0, 0);

    float64 c[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      c[i] = (v_f32_ld_tnsr_partial_b((int5){t, i + 8, 0, 0, 0}, mixes_t, count, 0, 0) * inv) * s2 + b[i + 8];

    const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
    if (use_entry_floor) {
      // Per-row softmax + additive entry floor (hc_pre_eps > 0) convention.
      float64 m0 = v_f32_max_b(v_f32_max_b(c[0], c[1]), v_f32_max_b(c[2], c[3]));
      float64 m1 = v_f32_max_b(v_f32_max_b(c[4], c[5]), v_f32_max_b(c[6], c[7]));
      float64 m2 = v_f32_max_b(v_f32_max_b(c[8], c[9]), v_f32_max_b(c[10], c[11]));
      float64 m3 = v_f32_max_b(v_f32_max_b(c[12], c[13]), v_f32_max_b(c[14], c[15]));
      TPC_EXP_NEG_F32_QUAD(c[0] - m0, c[1] - m0, c[2] - m0, c[3] - m0, c[0], c[1], c[2], c[3]);
      TPC_EXP_NEG_F32_QUAD(c[4] - m1, c[5] - m1, c[6] - m1, c[7] - m1, c[4], c[5], c[6], c[7]);
      TPC_EXP_NEG_F32_QUAD(c[8] - m2, c[9] - m2, c[10] - m2, c[11] - m2, c[8], c[9], c[10], c[11]);
      TPC_EXP_NEG_F32_QUAD(c[12] - m3, c[13] - m3, c[14] - m3, c[15] - m3, c[12], c[13], c[14], c[15]);
      float64 r0, r1, r2, r3;
      MHC_QUAD_RCP_POS((c[0] + c[1]) + (c[2] + c[3]),
                       (c[4] + c[5]) + (c[6] + c[7]),
                       (c[8] + c[9]) + (c[10] + c[11]),
                       (c[12] + c[13]) + (c[14] + c[15]), r0, r1, r2, r3);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        c[k]      = c[k] * r0 + hc_pre_eps;
        c[4 + k]  = c[4 + k] * r1 + hc_pre_eps;
        c[8 + k]  = c[8 + k] * r2 + hc_pre_eps;
        c[12 + k] = c[12 + k] * r3 + hc_pre_eps;
      }
    } else {
      // Standard Sinkhorn-Knopp: global 4x4 max stabilization and exp(c - max).
      float64 m0 = v_f32_max_b(v_f32_max_b(c[0], c[1]), v_f32_max_b(c[2], c[3]));
      float64 m1 = v_f32_max_b(v_f32_max_b(c[4], c[5]), v_f32_max_b(c[6], c[7]));
      float64 m2 = v_f32_max_b(v_f32_max_b(c[8], c[9]), v_f32_max_b(c[10], c[11]));
      float64 m3 = v_f32_max_b(v_f32_max_b(c[12], c[13]), v_f32_max_b(c[14], c[15]));
      float64 m  = v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3));
      TPC_EXP_NEG_F32_QUAD(c[0] - m, c[1] - m, c[2] - m, c[3] - m, c[0], c[1], c[2], c[3]);
      TPC_EXP_NEG_F32_QUAD(c[4] - m, c[5] - m, c[6] - m, c[7] - m, c[4], c[5], c[6], c[7]);
      TPC_EXP_NEG_F32_QUAD(c[8] - m, c[9] - m, c[10] - m, c[11] - m, c[8], c[9], c[10], c[11]);
      TPC_EXP_NEG_F32_QUAD(c[12] - m, c[13] - m, c[14] - m, c[15] - m, c[12], c[13], c[14], c[15]);
    }

    const float64 veps = (float64)hc_sinkhorn_eps;
    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
      if (iter != 0 || !use_entry_floor) {
        float64 r0, r1, r2, r3;
        MHC_QUAD_RCP_POS(((c[0] + c[1]) + (c[2] + c[3])) + veps,
                         ((c[4] + c[5]) + (c[6] + c[7])) + veps,
                         ((c[8] + c[9]) + (c[10] + c[11])) + veps,
                         ((c[12] + c[13]) + (c[14] + c[15])) + veps,
                         r0, r1, r2, r3);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
          c[k]      = c[k] * r0;
          c[4 + k]  = c[4 + k] * r1;
          c[8 + k]  = c[8 + k] * r2;
          c[12 + k] = c[12 + k] * r3;
        }
      }
      float64 k0, k1, k2, k3;
      MHC_QUAD_RCP_POS(((c[0] + c[4]) + (c[8] + c[12])) + veps,
                       ((c[1] + c[5]) + (c[9] + c[13])) + veps,
                       ((c[2] + c[6]) + (c[10] + c[14])) + veps,
                       ((c[3] + c[7]) + (c[11] + c[15])) + veps,
                       k0, k1, k2, k3);
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        c[j * 4]     = c[j * 4] * k0;
        c[j * 4 + 1] = c[j * 4 + 1] * k1;
        c[j * 4 + 2] = c[j * 4 + 2] * k2;
        c[j * 4 + 3] = c[j * 4 + 3] * k3;
      }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, comb_t, c[i], count, 0, 0);
  }
}
