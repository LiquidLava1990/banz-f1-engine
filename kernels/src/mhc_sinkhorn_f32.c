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
// Uses fused FMA residual fma(-s, y, 1.0f) for single-rounding accuracy and 25% fewer VPU cycles.
#define MHC_QUAD_RCP_POS(X0, X1, X2, X3, O0, O1, O2, O3)                                       \
  do {                                                                                         \
    const float64 _one = (float64)1.0f;                                                        \
    const float64 _s0 = v_f32_sel_grt_f32_b((X0), 0.0f, (X0), _one);                           \
    const float64 _s1 = v_f32_sel_grt_f32_b((X1), 0.0f, (X1), _one);                           \
    const float64 _s2 = v_f32_sel_grt_f32_b((X2), 0.0f, (X2), _one);                           \
    const float64 _s3 = v_f32_sel_grt_f32_b((X3), 0.0f, (X3), _one);                           \
    const float64 _ns0 = -_s0, _ns1 = -_s1, _ns2 = -_s2, _ns3 = -_s3;                          \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                         \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                         \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                         \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                         \
    _Pragma("clang loop unroll(full)")                                                         \
    for (int _k = 0; _k < 3; ++_k) {                                                           \
      const float64 _e0 = v_f32_mac_b(_ns0, _y0, _one, 0);                                     \
      const float64 _e1 = v_f32_mac_b(_ns1, _y1, _one, 0);                                     \
      const float64 _e2 = v_f32_mac_b(_ns2, _y2, _one, 0);                                     \
      const float64 _e3 = v_f32_mac_b(_ns3, _y3, _one, 0);                                     \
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

// Full 256B streaming load (SW_L0CS) when tile covers 64 tokens; safe partial load (no SW_L0CS) for tail.
static inline float64 mhc_ld_f32(int t, int row, tensor ten, int is_full, char count) {
  const int5 at = {t, row, 0, 0, 0};
  if (is_full) {
#ifdef __TPC__
    return v_f32_ld_tnsr_b(at, ten, SW_L0CS);
#else
    return v_f32_ld_tnsr_b(at, ten);
#endif
  }
  return v_f32_ld_tnsr_partial_b(at, ten, count, 0, 0);
}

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
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 24; ++i)
    b[i] = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, base));

  const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int t_beg  = s_i32_max(begin[0], 0);
  const int t_end  = s_i32_min(end[0], (tokens + 63) >> 6);
  float64 c_vlm[16];
  #pragma clang loop unroll(disable)
  for (int tile = t_beg; tile < t_end; ++tile) {
    const int t = tile << 6;
    if (t >= tokens) continue;
    const int rem = tokens - t;
    const int is_full = (rem >= 64) ? 1 : 0;
    const char count = (char)(s_i32_min(64, rem) - 1);
    const float64 inv = tpc_rsqrt_f32_safe(mhc_ld_f32(t, 0, ms, is_full, count) + rms_eps);

    // Single rolled TPC_SIGMOID_F32_QUAD site for pre_t (pp==0) and post_t (pp==1):
    // 2x smaller .text and zero VRF pressure overlap with the 16-entry Sinkhorn matrix.
    #pragma clang loop unroll(disable)
    for (int pp = 0; pp < 2; ++pp) {
      const int r0 = pp << 2;
      const float sc = (pp == 0) ? s0 : s1;
      const float64 x0 = (mhc_ld_f32(t, r0 + 0, mixes_t, is_full, count) * inv) * sc + b[r0 + 0];
      const float64 x1 = (mhc_ld_f32(t, r0 + 1, mixes_t, is_full, count) * inv) * sc + b[r0 + 1];
      const float64 x2 = (mhc_ld_f32(t, r0 + 2, mixes_t, is_full, count) * inv) * sc + b[r0 + 2];
      const float64 x3 = (mhc_ld_f32(t, r0 + 3, mixes_t, is_full, count) * inv) * sc + b[r0 + 3];
      float64 o0, o1, o2, o3;
      TPC_SIGMOID_F32_QUAD(x0, x1, x2, x3, o0, o1, o2, o3);
      if (pp == 0) {
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, pre_t, o0 + hc_pre_eps, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 1, 0, 0, 0}, pre_t, o1 + hc_pre_eps, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 2, 0, 0, 0}, pre_t, o2 + hc_pre_eps, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 3, 0, 0, 0}, pre_t, o3 + hc_pre_eps, count, 0, 0);
      } else {
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, post_t, post_mult * o0, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 1, 0, 0, 0}, post_t, post_mult * o1, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 2, 0, 0, 0}, post_t, post_mult * o2, count, 0, 0);
        v_f32_st_tnsr_partial((int5){t, 3, 0, 0, 0}, post_t, post_mult * o3, count, 0, 0);
      }
    }

    // Load 4x4 residual logits into c_vlm and compute row maxima in a single rolled pass
    // (zero VRF spills; feeds a single shared TPC_EXP_NEG_F32_QUAD site for both modes).
    float64 rm[4];
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float64 v0 = (mhc_ld_f32(t, idx + 8,  mixes_t, is_full, count) * inv) * s2 + b[idx + 8];
      const float64 v1 = (mhc_ld_f32(t, idx + 9,  mixes_t, is_full, count) * inv) * s2 + b[idx + 9];
      const float64 v2 = (mhc_ld_f32(t, idx + 10, mixes_t, is_full, count) * inv) * s2 + b[idx + 10];
      const float64 v3 = (mhc_ld_f32(t, idx + 11, mixes_t, is_full, count) * inv) * s2 + b[idx + 11];
      c_vlm[idx + 0] = v0;
      c_vlm[idx + 1] = v1;
      c_vlm[idx + 2] = v2;
      c_vlm[idx + 3] = v3;
      rm[r] = v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3));
    }
    if (!use_entry_floor) {
      const float64 mg = v_f32_max_b(v_f32_max_b(rm[0], rm[1]), v_f32_max_b(rm[2], rm[3]));
      rm[0] = mg; rm[1] = mg; rm[2] = mg; rm[3] = mg;
    }
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float64 mr = rm[r];
      float64 e0, e1, e2, e3;
      TPC_EXP_NEG_F32_QUAD(c_vlm[idx + 0] - mr, c_vlm[idx + 1] - mr,
                           c_vlm[idx + 2] - mr, c_vlm[idx + 3] - mr,
                           e0, e1, e2, e3);
      c_vlm[idx + 0] = e0;
      c_vlm[idx + 1] = e1;
      c_vlm[idx + 2] = e2;
      c_vlm[idx + 3] = e3;
    }

    // Pull all 16 entries into VRFs once before Sinkhorn iterations (zero VLM traffic in hot loop).
    float64 c0  = c_vlm[0],  c1  = c_vlm[1],  c2  = c_vlm[2],  c3  = c_vlm[3];
    float64 c4  = c_vlm[4],  c5  = c_vlm[5],  c6  = c_vlm[6],  c7  = c_vlm[7];
    float64 c8  = c_vlm[8],  c9  = c_vlm[9],  c10 = c_vlm[10], c11 = c_vlm[11];
    float64 c12 = c_vlm[12], c13 = c_vlm[13], c14 = c_vlm[14], c15 = c_vlm[15];

    if (use_entry_floor) {
      float64 r0, r1, r2, r3;
      MHC_QUAD_RCP_POS((c0 + c1) + (c2 + c3),
                       (c4 + c5) + (c6 + c7),
                       (c8 + c9) + (c10 + c11),
                       (c12 + c13) + (c14 + c15), r0, r1, r2, r3);
      c0  = c0  * r0 + hc_pre_eps; c1  = c1  * r0 + hc_pre_eps; c2  = c2  * r0 + hc_pre_eps; c3  = c3  * r0 + hc_pre_eps;
      c4  = c4  * r1 + hc_pre_eps; c5  = c5  * r1 + hc_pre_eps; c6  = c6  * r1 + hc_pre_eps; c7  = c7  * r1 + hc_pre_eps;
      c8  = c8  * r2 + hc_pre_eps; c9  = c9  * r2 + hc_pre_eps; c10 = c10 * r2 + hc_pre_eps; c11 = c11 * r2 + hc_pre_eps;
      c12 = c12 * r3 + hc_pre_eps; c13 = c13 * r3 + hc_pre_eps; c14 = c14 * r3 + hc_pre_eps; c15 = c15 * r3 + hc_pre_eps;
    }

    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
      if (iter != 0 || !use_entry_floor) {
        float64 r0, r1, r2, r3;
        MHC_QUAD_RCP_POS(((c0 + c1) + (c2 + c3)) + hc_sinkhorn_eps,
                         ((c4 + c5) + (c6 + c7)) + hc_sinkhorn_eps,
                         ((c8 + c9) + (c10 + c11)) + hc_sinkhorn_eps,
                         ((c12 + c13) + (c14 + c15)) + hc_sinkhorn_eps,
                         r0, r1, r2, r3);
        c0  = c0  * r0; c1  = c1  * r0; c2  = c2  * r0; c3  = c3  * r0;
        c4  = c4  * r1; c5  = c5  * r1; c6  = c6  * r1; c7  = c7  * r1;
        c8  = c8  * r2; c9  = c9  * r2; c10 = c10 * r2; c11 = c11 * r2;
        c12 = c12 * r3; c13 = c13 * r3; c14 = c14 * r3; c15 = c15 * r3;
      }
      float64 k0, k1, k2, k3;
      MHC_QUAD_RCP_POS(((c0 + c4) + (c8 + c12)) + hc_sinkhorn_eps,
                       ((c1 + c5) + (c9 + c13)) + hc_sinkhorn_eps,
                       ((c2 + c6) + (c10 + c14)) + hc_sinkhorn_eps,
                       ((c3 + c7) + (c11 + c15)) + hc_sinkhorn_eps,
                       k0, k1, k2, k3);
      c0  = c0  * k0; c1  = c1  * k1; c2  = c2  * k2; c3  = c3  * k3;
      c4  = c4  * k0; c5  = c5  * k1; c6  = c6  * k2; c7  = c7  * k3;
      c8  = c8  * k0; c9  = c9  * k1; c10 = c10 * k2; c11 = c11 * k3;
      c12 = c12 * k0; c13 = c13 * k1; c14 = c14 * k2; c15 = c15 * k3;
    }
    v_f32_st_tnsr_partial((int5){t, 0,  0, 0, 0}, comb_t, c0,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 1,  0, 0, 0}, comb_t, c1,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 2,  0, 0, 0}, comb_t, c2,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 3,  0, 0, 0}, comb_t, c3,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 4,  0, 0, 0}, comb_t, c4,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 5,  0, 0, 0}, comb_t, c5,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 6,  0, 0, 0}, comb_t, c6,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 7,  0, 0, 0}, comb_t, c7,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 8,  0, 0, 0}, comb_t, c8,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 9,  0, 0, 0}, comb_t, c9,  count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 10, 0, 0, 0}, comb_t, c10, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 11, 0, 0, 0}, comb_t, c11, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 12, 0, 0, 0}, comb_t, c12, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 13, 0, 0, 0}, comb_t, c13, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 14, 0, 0, 0}, comb_t, c14, count, 0, 0);
    v_f32_st_tnsr_partial((int5){t, 15, 0, 0, 0}, comb_t, c15, count, 0, 0);
  }
}
