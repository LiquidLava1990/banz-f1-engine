// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_DSV4_SINKHORN_INLINE_H
#define BANZ_DSV4_SINKHORN_INLINE_H
// Shared inline 4-stream mHC Sinkhorn helper for fused DeepSeek-V4.1 decode TPC kernels.
// 0-ULP bit-exact match to `kernels/src/mhc_sinkhorn_f32.c` (0 SFU LUTs, 0 B .rodata, 0 spills).

#include "tpc_math_safe.h"

#define BSH_QUAD_RCP_POS(X0, X1, X2, X3, O0, O1, O2, O3)                                       \
  do {                                                                                         \
    const float64 _one = (float64)1.0f;                                                        \
    const float64 _x0 = (X0), _x1 = (X1), _x2 = (X2), _x3 = (X3);                              \
    const bool256 _p0 = from_bool64(v_f32_cmp_grt_b(_x0, 0.0f));                               \
    const bool256 _p1 = from_bool64(v_f32_cmp_grt_b(_x1, 0.0f));                               \
    const bool256 _p2 = from_bool64(v_f32_cmp_grt_b(_x2, 0.0f));                               \
    const bool256 _p3 = from_bool64(v_f32_cmp_grt_b(_x3, 0.0f));                               \
    const float64 _s0 = v_f32_mov_vb(_x0, 0, _one, to_bool64(_p0), 0);                         \
    const float64 _s1 = v_f32_mov_vb(_x1, 0, _one, to_bool64(_p1), 0);                         \
    const float64 _s2 = v_f32_mov_vb(_x2, 0, _one, to_bool64(_p2), 0);                         \
    const float64 _s3 = v_f32_mov_vb(_x3, 0, _one, to_bool64(_p3), 0);                         \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                         \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                         \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                         \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                         \
    const float64 _ns0 = -_s0, _ns1 = -_s1, _ns2 = -_s2, _ns3 = -_s3;                          \
    _Pragma("clang loop unroll(disable)")                                                      \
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
    (O0) = v_f32_mov_vb(_y0, 0, (float64)0.0f, to_bool64(_p0), 0);                             \
    (O1) = v_f32_mov_vb(_y1, 0, (float64)0.0f, to_bool64(_p1), 0);                             \
    (O2) = v_f32_mov_vb(_y2, 0, (float64)0.0f, to_bool64(_p2), 0);                             \
    (O3) = v_f32_mov_vb(_y3, 0, (float64)0.0f, to_bool64(_p3), 0);                             \
  } while (0)

static inline float64 bsh_add_s(float64 v, float s) {
#ifdef __TPC__
  return v_f32_add_b(s, v);
#else
  return v + s;
#endif
}

static inline float64 bsh_mul_s(float64 v, float s) {
#ifdef __TPC__
  return v_f32_mul_b(s, v);
#else
  return v * s;
#endif
}

#ifdef __TPC__
#define BSH_LD4_F32(T, R0, TEN, IS_FULL, CNT, V0, V1, V2, V3) do {             \
    const int5 _a0 = {(T), (R0) + 0, 0, 0, 0};                                  \
    const int5 _a1 = {(T), (R0) + 1, 0, 0, 0};                                  \
    const int5 _a2 = {(T), (R0) + 2, 0, 0, 0};                                  \
    const int5 _a3 = {(T), (R0) + 3, 0, 0, 0};                                  \
    if (IS_FULL) {                                                              \
      (V0) = v_f32_ld_tnsr_b(_a0, (TEN), SW_L0CS);                              \
      (V1) = v_f32_ld_tnsr_b(_a1, (TEN), SW_L0CS);                              \
      (V2) = v_f32_ld_tnsr_b(_a2, (TEN), SW_L0CS);                              \
      (V3) = v_f32_ld_tnsr_b(_a3, (TEN), SW_L0CS);                              \
    } else {                                                                    \
      (V0) = v_f32_ld_tnsr_partial_b(_a0, (TEN), (CNT), 0, 0);                  \
      (V1) = v_f32_ld_tnsr_partial_b(_a1, (TEN), (CNT), 0, 0);                  \
      (V2) = v_f32_ld_tnsr_partial_b(_a2, (TEN), (CNT), 0, 0);                  \
      (V3) = v_f32_ld_tnsr_partial_b(_a3, (TEN), (CNT), 0, 0);                  \
    }                                                                           \
  } while (0)
#else
#define BSH_LD4_F32(T, R0, TEN, IS_FULL, CNT, V0, V1, V2, V3) do {             \
    const int5 _a0 = {(T), (R0) + 0, 0, 0, 0};                                  \
    const int5 _a1 = {(T), (R0) + 1, 0, 0, 0};                                  \
    const int5 _a2 = {(T), (R0) + 2, 0, 0, 0};                                  \
    const int5 _a3 = {(T), (R0) + 3, 0, 0, 0};                                  \
    if (IS_FULL) {                                                              \
      (V0) = v_f32_ld_tnsr_b(_a0, (TEN));                                       \
      (V1) = v_f32_ld_tnsr_b(_a1, (TEN));                                       \
      (V2) = v_f32_ld_tnsr_b(_a2, (TEN));                                       \
      (V3) = v_f32_ld_tnsr_b(_a3, (TEN));                                       \
    } else {                                                                    \
      (V0) = v_f32_ld_tnsr_partial_b(_a0, (TEN), (CNT), 0, 0);                  \
      (V1) = v_f32_ld_tnsr_partial_b(_a1, (TEN), (CNT), 0, 0);                  \
      (V2) = v_f32_ld_tnsr_partial_b(_a2, (TEN), (CNT), 0, 0);                  \
      (V3) = v_f32_ld_tnsr_partial_b(_a3, (TEN), (CNT), 0, 0);                  \
    }                                                                           \
  } while (0)
#endif

static inline void bsh_st4_f32(int t, int r0, tensor ten, int is_full, char count,
                               float64 v0, float64 v1, float64 v2, float64 v3) {
  const int5 a0 = {t, r0 + 0, 0, 0, 0};
  const int5 a1 = {t, r0 + 1, 0, 0, 0};
  const int5 a2 = {t, r0 + 2, 0, 0, 0};
  const int5 a3 = {t, r0 + 3, 0, 0, 0};
  if (is_full) {
    v_f32_st_tnsr(a0, ten, v0, 0);
    v_f32_st_tnsr(a1, ten, v1, 0);
    v_f32_st_tnsr(a2, ten, v2, 0);
    v_f32_st_tnsr(a3, ten, v3, 0);
  } else {
    v_f32_st_tnsr_partial(a0, ten, v0, count, 0, 0);
    v_f32_st_tnsr_partial(a1, ten, v1, count, 0, 0);
    v_f32_st_tnsr_partial(a2, ten, v2, count, 0, 0);
    v_f32_st_tnsr_partial(a3, ten, v3, count, 0, 0);
  }
}

// Runs exact 4-stream Sinkhorn on all rows [0..rows) from workgroup 0 (zero cross-TPC cacheline sharing).
// Uses caller-provided VLM scratch `c_vlm[16]` and `rm_vlm[4]` (5 KiB VLM total).
static inline void bsh_run_sinkhorn_all(tensor mixes_t, tensor ms, tensor scale, tensor base,
                                        tensor pre_out, tensor post_out, tensor comb_out,
                                        int rows, float rms_eps, float hc_pre_eps,
                                        float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters,
                                        float64* c_vlm, float64* rm_vlm) {
  if (rows <= 0 || get_dim_size(scale, 0) < 3u || get_dim_size(base, 0) < 24u ||
      get_dim_size(mixes_t, 1) < 24u || (int)get_dim_size(ms, 0) < rows) {
    return;
  }

  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float s2 = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  float b[29];
  {
    int5 bc0 = {0, 0, 0, 0, 0};
    int5 bc1 = {1, 0, 0, 0, 0};
    int5 bc2 = {2, 0, 0, 0, 0};
    int5 bc3 = {3, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 24; i += 4) {
      const float v0 = s_f32_ld_g(gen_addr(bc0, base)); bc0[0] += 4;
      const float v1 = s_f32_ld_g(gen_addr(bc1, base)); bc1[0] += 4;
      const float v2 = s_f32_ld_g(gen_addr(bc2, base)); bc2[0] += 4;
      const float v3 = s_f32_ld_g(gen_addr(bc3, base)); bc3[0] += 4;
      b[i + 0] = v0;
      b[i + 1] = v1;
      b[i + 2] = v2;
      b[i + 3] = v3;
    }
  }
  b[24] = rms_eps;
  b[25] = post_mult;
  b[26] = s2;
  b[27] = hc_sinkhorn_eps;
  b[28] = 0.0f;

  const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
  int t = 0;
  #pragma clang loop unroll(disable)
  do {
    const int z = (t == 0x10000000) ? 1 : 0;
    const int rem = rows - t;
    const int is_full = (rem >= 64) ? 1 : 0;
    const char count = (char)((rem < 64 ? rem : 64) - 1);
    float64 ms_v;
    if (is_full) {
#ifdef __TPC__
      ms_v = v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, ms, SW_L0CS);
#else
      ms_v = v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, ms);
#endif
    } else {
      ms_v = v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0, 0);
    }
    const float64 inv = tpc_rsqrt_f32_safe(bsh_add_s(ms_v, b[24 + z]));

    #pragma clang loop unroll(disable)
    for (int pp = 0; pp < 2; ++pp) {
      const int r0 = pp << 2;
      const float sc = (pp == 0) ? s0 : s1;
      float64 m0, m1, m2, m3;
      BSH_LD4_F32(t, r0, mixes_t, is_full, count, m0, m1, m2, m3);
      const float64 x0 = bsh_add_s(bsh_mul_s(m0 * inv, sc), b[r0 + 0]);
      const float64 x1 = bsh_add_s(bsh_mul_s(m1 * inv, sc), b[r0 + 1]);
      const float64 x2 = bsh_add_s(bsh_mul_s(m2 * inv, sc), b[r0 + 2]);
      const float64 x3 = bsh_add_s(bsh_mul_s(m3 * inv, sc), b[r0 + 3]);
      float64 o0, o1, o2, o3;
      TPC_SIGMOID_F32_QUAD(x0, x1, x2, x3, o0, o1, o2, o3);
      if (pp == 0) {
        bsh_st4_f32(t, 0, pre_out, is_full, count,
                    bsh_add_s(o0, hc_pre_eps), bsh_add_s(o1, hc_pre_eps),
                    bsh_add_s(o2, hc_pre_eps), bsh_add_s(o3, hc_pre_eps));
      } else {
        const float pm = b[25 + z];
        bsh_st4_f32(t, 0, post_out, is_full, count,
                    bsh_mul_s(o0, pm), bsh_mul_s(o1, pm),
                    bsh_mul_s(o2, pm), bsh_mul_s(o3, pm));
      }
    }

    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float sc2 = b[26 + z];
      float64 m0, m1, m2, m3;
      BSH_LD4_F32(t, idx + 8, mixes_t, is_full, count, m0, m1, m2, m3);
      const float64 v0 = bsh_add_s(bsh_mul_s(m0 * inv, sc2), b[idx + 8]);
      const float64 v1 = bsh_add_s(bsh_mul_s(m1 * inv, sc2), b[idx + 9]);
      const float64 v2 = bsh_add_s(bsh_mul_s(m2 * inv, sc2), b[idx + 10]);
      const float64 v3 = bsh_add_s(bsh_mul_s(m3 * inv, sc2), b[idx + 11]);
      c_vlm[idx + 0] = v0;
      c_vlm[idx + 1] = v1;
      c_vlm[idx + 2] = v2;
      c_vlm[idx + 3] = v3;
      rm_vlm[r] = v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3));
    }
    if (!use_entry_floor) {
      const float64 mg = v_f32_max_b(v_f32_max_b(rm_vlm[0], rm_vlm[1]),
                                     v_f32_max_b(rm_vlm[2], rm_vlm[3]));
      rm_vlm[0] = mg; rm_vlm[1] = mg; rm_vlm[2] = mg; rm_vlm[3] = mg;
    }
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float64 mr = rm_vlm[r];
      float64 e0, e1, e2, e3;
      TPC_EXP_NEG_F32_QUAD(c_vlm[idx + 0] - mr, c_vlm[idx + 1] - mr,
                           c_vlm[idx + 2] - mr, c_vlm[idx + 3] - mr,
                           e0, e1, e2, e3);
      c_vlm[idx + 0] = e0;
      c_vlm[idx + 1] = e1;
      c_vlm[idx + 2] = e2;
      c_vlm[idx + 3] = e3;
    }

    float64 c0  = c_vlm[0],  c1  = c_vlm[1],  c2  = c_vlm[2],  c3  = c_vlm[3];
    float64 c4  = c_vlm[4],  c5  = c_vlm[5],  c6  = c_vlm[6],  c7  = c_vlm[7];
    float64 c8  = c_vlm[8],  c9  = c_vlm[9],  c10 = c_vlm[10], c11 = c_vlm[11];
    float64 c12 = c_vlm[12], c13 = c_vlm[13], c14 = c_vlm[14], c15 = c_vlm[15];

    if (use_entry_floor) {
      float64 r0, r1, r2, r3;
      BSH_QUAD_RCP_POS((c0 + c1) + (c2 + c3),
                       (c4 + c5) + (c6 + c7),
                       (c8 + c9) + (c10 + c11),
                       (c12 + c13) + (c14 + c15), r0, r1, r2, r3);
      c0  = bsh_add_s(c0  * r0, hc_pre_eps); c1  = bsh_add_s(c1  * r0, hc_pre_eps);
      c2  = bsh_add_s(c2  * r0, hc_pre_eps); c3  = bsh_add_s(c3  * r0, hc_pre_eps);
      c4  = bsh_add_s(c4  * r1, hc_pre_eps); c5  = bsh_add_s(c5  * r1, hc_pre_eps);
      c6  = bsh_add_s(c6  * r1, hc_pre_eps); c7  = bsh_add_s(c7  * r1, hc_pre_eps);
      c8  = bsh_add_s(c8  * r2, hc_pre_eps); c9  = bsh_add_s(c9  * r2, hc_pre_eps);
      c10 = bsh_add_s(c10 * r2, hc_pre_eps); c11 = bsh_add_s(c11 * r2, hc_pre_eps);
      c12 = bsh_add_s(c12 * r3, hc_pre_eps); c13 = bsh_add_s(c13 * r3, hc_pre_eps);
      c14 = bsh_add_s(c14 * r3, hc_pre_eps); c15 = bsh_add_s(c15 * r3, hc_pre_eps);
    }

    const float seps = b[27 + z];
    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
      if (iter != 0 || !use_entry_floor) {
        float64 r0, r1, r2, r3;
        BSH_QUAD_RCP_POS(bsh_add_s((c0 + c1) + (c2 + c3), seps),
                         bsh_add_s((c4 + c5) + (c6 + c7), seps),
                         bsh_add_s((c8 + c9) + (c10 + c11), seps),
                         bsh_add_s((c12 + c13) + (c14 + c15), seps),
                         r0, r1, r2, r3);
        c0  = c0  * r0; c1  = c1  * r0; c2  = c2  * r0; c3  = c3  * r0;
        c4  = c4  * r1; c5  = c5  * r1; c6  = c6  * r1; c7  = c7  * r1;
        c8  = c8  * r2; c9  = c9  * r2; c10 = c10 * r2; c11 = c11 * r2;
        c12 = c12 * r3; c13 = c13 * r3; c14 = c14 * r3; c15 = c15 * r3;
      }
      float64 k0, k1, k2, k3;
      BSH_QUAD_RCP_POS(bsh_add_s((c0 + c4) + (c8 + c12), seps),
                       bsh_add_s((c1 + c5) + (c9 + c13), seps),
                       bsh_add_s((c2 + c6) + (c10 + c14), seps),
                       bsh_add_s((c3 + c7) + (c11 + c15), seps),
                       k0, k1, k2, k3);
      c0  = c0  * k0; c1  = c1  * k1; c2  = c2  * k2; c3  = c3  * k3;
      c4  = c4  * k0; c5  = c5  * k1; c6  = c6  * k2; c7  = c7  * k3;
      c8  = c8  * k0; c9  = c9  * k1; c10 = c10 * k2; c11 = c11 * k3;
      c12 = c12 * k0; c13 = c13 * k1; c14 = c14 * k2; c15 = c15 * k3;
    }

    bsh_st4_f32(t, 0,  comb_out, is_full, count, c0,  c1,  c2,  c3);
    bsh_st4_f32(t, 4,  comb_out, is_full, count, c4,  c5,  c6,  c7);
    bsh_st4_f32(t, 8,  comb_out, is_full, count, c8,  c9,  c10, c11);
    bsh_st4_f32(t, 12, comb_out, is_full, count, c12, c13, c14, c15);
    t += 64;
  } while (t < rows);
}

#endif
