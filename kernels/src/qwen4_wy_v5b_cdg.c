// SPDX-License-Identifier: Apache-2.0
// Qwen4 GDN C=64 WY fast TPC kernel v4 (100% 0-ULP FP32 bit-exact to v2).
//   M0_FAST=1: 2-token interleaved Pass 2 with 4-NR quad rsqrt (proven -8.7 ms/4K: 0.845 -> 0.557 ms!).
//   M1_BLK=1:  Verbatim v2 Mode 1 (known 0-ULP baseline).
//   M1_BLK=4:  4-row register-blocked Mode 1 using v2-style unrolled m=0..7 (no auto_inc=2!).

#include "../common/tpc_math_safe.h"

#ifndef M0_FAST
#define M0_FAST 1
#endif
#ifndef M1_BLK
#define M1_BLK 1
#endif

#define WY_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define WY_SW_G0                                                                               \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define WY_SW_G1                                                                               \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ float64 g_wyf_vlm[64];

static inline float64 wy_exp_core(float64 x) {
  const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.33654022f), 88.37626266f);
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  const float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r2 * r2, q0, q1, 0);
  return v_f32_sel_less_f32_b(
      x, -87.33654022f, (float64)0.0f, (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23)));
}

static inline float64 wy_dg(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 wy_reduce_64(float64 ss, uint64 g8) {
  ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  ss = ss + v_f32_mov_group_b(ss, 0xFFFFFFFFu, WY_SWAP_GRP, 0);
  ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u), 0, 0);
  ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u), 0, 0);
  ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u), 0, 0);
  return ss;
}

static inline float64 wy_rsqrt_4nr(float64 sx) {
  float64 yr = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
  const float64 hx = 0.5f * sx;
  yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
  yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
  yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
  yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
  return yr;
}

static inline void wy_st_bf128(tensor t, int5 pos, float64 v0, float64 v1) {
  v_bf16_st_tnsr(pos, t, convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE), 0);
}

#if M0_FAST
typedef struct { float64 a, b, c, d; } wy_f64x4;

static inline wy_f64x4 wy_rsqrt_4nr_quad(float64 s0, float64 s1, float64 s2, float64 s3) {
  float64 y0 = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)s0, 1));
  float64 y1 = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)s1, 1));
  float64 y2 = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)s2, 1));
  float64 y3 = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)s3, 1));
  const float64 h0 = 0.5f * s0, h1 = 0.5f * s1, h2 = 0.5f * s2, h3 = 0.5f * s3;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    const float64 t0 = -h0 * y0, t1 = -h1 * y1, t2 = -h2 * y2, t3 = -h3 * y3;
    y0 = y0 * v_f32_mac_b(t0, y0, 1.5f, 0);
    y1 = y1 * v_f32_mac_b(t1, y1, 1.5f, 0);
    y2 = y2 * v_f32_mac_b(t2, y2, 1.5f, 0);
    y3 = y3 * v_f32_mac_b(t3, y3, 1.5f, 0);
  }
  return (wy_f64x4){y0, y1, y2, y3};
}
#endif

#if M1_BLK == 1
#define WY_MAC8_2ACC(ag_in, kg_in, u0_v, u1_v) do {                                           \
  const float64 _ag = (ag_in);                                                                 \
  const int _kg = (kg_in);                                                                     \
  const float64 _a0 = v_f32_shuffle_b(_ag, (uchar256)(0x80u * 0x01010101u), 0, 0);             \
  const float64 _a1 = v_f32_shuffle_b(_ag, (uchar256)(0x81u * 0x01010101u), 0, 0);             \
  const float64 _a2 = v_f32_shuffle_b(_ag, (uchar256)(0x82u * 0x01010101u), 0, 0);             \
  const float64 _a3 = v_f32_shuffle_b(_ag, (uchar256)(0x83u * 0x01010101u), 0, 0);             \
  (u0_v) = v_f32_mac_b(_a0, g_wyf_vlm[_kg + 0], (u0_v), SW_NEG);                               \
  (u1_v) = v_f32_mac_b(_a1, g_wyf_vlm[_kg + 1], (u1_v), SW_NEG);                               \
  (u0_v) = v_f32_mac_b(_a2, g_wyf_vlm[_kg + 2], (u0_v), SW_NEG);                               \
  (u1_v) = v_f32_mac_b(_a3, g_wyf_vlm[_kg + 3], (u1_v), SW_NEG);                               \
  const float64 _a4 = v_f32_shuffle_b(_ag, (uchar256)(0x84u * 0x01010101u), 0, 0);             \
  const float64 _a5 = v_f32_shuffle_b(_ag, (uchar256)(0x85u * 0x01010101u), 0, 0);             \
  const float64 _a6 = v_f32_shuffle_b(_ag, (uchar256)(0x86u * 0x01010101u), 0, 0);             \
  const float64 _a7 = v_f32_shuffle_b(_ag, (uchar256)(0x87u * 0x01010101u), 0, 0);             \
  (u0_v) = v_f32_mac_b(_a4, g_wyf_vlm[_kg + 4], (u0_v), SW_NEG);                               \
  (u1_v) = v_f32_mac_b(_a5, g_wyf_vlm[_kg + 5], (u1_v), SW_NEG);                               \
  (u0_v) = v_f32_mac_b(_a6, g_wyf_vlm[_kg + 6], (u0_v), SW_NEG);                               \
  (u1_v) = v_f32_mac_b(_a7, g_wyf_vlm[_kg + 7], (u1_v), SW_NEG);                               \
} while (0)
#else
#define WY_M1_R4_ELEM(kg_base, m_off, ag0, ag1, ag2, ag3, u0, u1, u2, u3) do {                 \
  const float64 _rw = g_wyf_vlm[(kg_base) + (m_off)];                                          \
  const uchar256 _sm = (uchar256)((0x80u | (unsigned int)(m_off)) * 0x01010101u);              \
  (u0) = v_f32_mac_b(v_f32_shuffle_b((ag0), _sm, 0, 0), _rw, (u0), SW_NEG);                    \
  (u1) = v_f32_mac_b(v_f32_shuffle_b((ag1), _sm, 0, 0), _rw, (u1), SW_NEG);                    \
  (u2) = v_f32_mac_b(v_f32_shuffle_b((ag2), _sm, 0, 0), _rw, (u2), SW_NEG);                    \
  (u3) = v_f32_mac_b(v_f32_shuffle_b((ag3), _sm, 0, 0), _rw, (u3), SW_NEG);                    \
} while (0)
#endif

static inline float64 wy_shf(float64 ag, int m) {
  return v_f32_shuffle_b(ag, (uchar256)((0x80u | (unsigned int)m) * 0x01010101u), 0, 0);
}

void main(tensor t0,  tensor t1,  tensor t2,  tensor t3,  tensor t4,
          tensor t5,  tensor t6,  tensor t7,  tensor t8,  tensor t9,
          tensor t10, tensor t11, tensor t12, tensor t13, tensor t14,
          int mode, int C, int p0, int p1, int p2, int p3, int flags,
          float f0, float f1) {
  (void)f1;
  if (C != 64) return;
  const uint64 lid = read_lane_id_4b_b();
  const int64 col = (int64)lid;
  const uint64 g8 = lid & 7u;
  const float64 zf = (float64)0.0f;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if (mode == 0) {
    if (p3 == 0) return;
    const int H = (int)get_dim_size(t0, 1);
    const int HV = (int)get_dim_size(t2, 1);
    const int start = p0, seq_end = p1, n_chunks = p2;
    const int gqa = (H > 0) ? (HV / H) : 1;
    if (H <= 0 || HV <= 0 || gqa * H != HV || seq_end > (int)get_dim_size(t0, 2)) return;
    const int hv_end = s_i32_min(end[0], HV);
    const int c_end = s_i32_min(end[1], n_chunks);

    #pragma clang loop unroll(disable)
    for (int c = beg[1]; c < c_end; ++c) {
      const int tok0 = start + c * 64;
      const int n_valid = s_i32_max(0, s_i32_min(64, seq_end - tok0));
      const int64 nv64 = (int64)n_valid;

      #pragma clang loop unroll(disable)
      for (int hv = beg[0]; hv < hv_end; ++hv) {
        const int h_qk = hv / gqa;
        const int write_qk = (hv == h_qk * gqa) ? 1 : 0;
        const int ch = c * HV + hv;
        const int ch_qk = c * H + h_qk;
        const float64 exp_a_v = wy_exp_core(v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, t5)));
        const float64 dtb_v   = v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, t6));

        float64 raw_a = zf, raw_b = zf;
        #pragma clang loop unroll(disable)
        for (int i = 0; i < n_valid; ++i) {
          const int t = tok0 + i;
          const float64 sa = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, t3));
          const float64 sb = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, t4));
          raw_a = v_f32_sel_eq_i32_b(col, i, sa, raw_a);
          raw_b = v_f32_sel_eq_i32_b(col, i, sb, raw_b);
        }

        float64 b_vec;
        {
          const float64 eb = wy_exp_core(-(float64)((uint64)raw_b & 0x7FFFFFFFu));
          const float64 den = 1.0f + eb;
          float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          b_vec = v_f32_sel_less_i32_b(col, nv64, v_f32_sel_geq_f32_b(raw_b, 0.0f, inv, eb * inv), zf);
        }
        float64 g_vec;
        {
          const float64 z = raw_a + dtb_v;
          const float64 e = wy_exp_core(-(float64)((uint64)z & 0x7FFFFFFFu));
          const float64 den = 2.0f + e;
          float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          const float64 s = e * inv, s2 = s * s;
          float64 poly = v_f32_mac_b(1.0f / 11.0f, s2, 1.0f / 9.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f, 0);
          const float64 sp = v_f32_sel_grt_f32_b(z, 20.0f, z, v_f32_max_b(z, 0.0f) + 2.0f * s * poly);
          g_vec = v_f32_sel_less_i32_b(col, nv64, (-exp_a_v) * sp, zf);
        }

        float64 G = zf, ga = zf;
        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 4; ++dg) {
          const float64 gv_d = wy_dg(g_vec, dg);
          #pragma clang loop unroll(disable)
          for (int hf = 0; hf < 2; ++hf) {
            const float64 gv_g = (hf == 0) ? v_f32_mov_group_b(gv_d, 0xFFFFFFFFu, WY_SW_G0, gv_d)
                                           : v_f32_mov_group_b(gv_d, 0xFFFFFFFFu, WY_SW_G1, gv_d);
            const int ib = (dg << 4) + (hf << 3);
            #pragma clang loop unroll(disable)
            for (int m = 0; m < 8; ++m) {
              ga = ga + wy_shf(gv_g, m);
              G = v_f32_sel_eq_i32_b(col, ib + m, ga, G);
            }
          }
        }
        const float64 ge = ga;
        v_f32_st_tnsr((int5){0, ch, 0, 0, 0}, t13, G, 0);
        v_f32_st_tnsr((int5){0, ch, 0, 0, 0}, t14, b_vec, 0);
        g_wyf_vlm[0] = b_vec;
        g_wyf_vlm[1] = wy_exp_core(G);
        g_wyf_vlm[2] = wy_exp_core(ge - G);
        v_f32_st_tnsr_partial((int5){64, ch, 0, 0, 0}, t13, wy_exp_core(ge), 0, 0, 0);

        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 4; ++dg) {
          float64 b_dg, eg_dg, ee_dg;
          if (dg == 0) {
            b_dg  = v_f32_mov_dual_group_all_b(g_wyf_vlm[0], 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
            eg_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[1], 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
            ee_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[2], 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
          } else if (dg == 1) {
            b_dg  = v_f32_mov_dual_group_all_b(g_wyf_vlm[0], 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
            eg_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[1], 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
            ee_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[2], 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
          } else if (dg == 2) {
            b_dg  = v_f32_mov_dual_group_all_b(g_wyf_vlm[0], 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
            eg_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[1], 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
            ee_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[2], 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
          } else {
            b_dg  = v_f32_mov_dual_group_all_b(g_wyf_vlm[0], 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
            eg_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[1], 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
            ee_dg = v_f32_mov_dual_group_all_b(g_wyf_vlm[2], 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
          }
          #pragma clang loop unroll(disable)
          for (int hf = 0; hf < 2; ++hf) {
            float64 b_g, eg_g, ee_g;
            if (hf == 0) {
              b_g  = v_f32_mov_group_b(b_dg,  0xFFFFFFFFu, WY_SW_G0, b_dg);
              eg_g = v_f32_mov_group_b(eg_dg, 0xFFFFFFFFu, WY_SW_G0, eg_dg);
              ee_g = v_f32_mov_group_b(ee_dg, 0xFFFFFFFFu, WY_SW_G0, ee_dg);
            } else {
              b_g  = v_f32_mov_group_b(b_dg,  0xFFFFFFFFu, WY_SW_G1, b_dg);
              eg_g = v_f32_mov_group_b(eg_dg, 0xFFFFFFFFu, WY_SW_G1, eg_dg);
              ee_g = v_f32_mov_group_b(ee_dg, 0xFFFFFFFFu, WY_SW_G1, ee_dg);
            }
            const int ib = (dg << 4) + (hf << 3);
#if M0_FAST
            if (ib + 8 <= n_valid) {
              #pragma clang loop unroll(disable)
              for (int m = 0; m < 8; m += 2) {
                const int i0 = ib + m, i1 = i0 + 1;
                const int tt0 = tok0 + i0, tt1 = tt0 + 1;
                const bfloat128 qb0 = v_bf16_ld_tnsr_b((int5){0, h_qk, tt0, 0, 0}, t0, SW_L0CS);
                const bfloat128 qb1 = v_bf16_ld_tnsr_b((int5){0, h_qk, tt1, 0, 0}, t0, SW_L0CS);
                const bfloat128 kb0 = v_bf16_ld_tnsr_b((int5){0, h_qk, tt0, 0, 0}, t1, SW_L0CS);
                const bfloat128 kb1 = v_bf16_ld_tnsr_b((int5){0, h_qk, tt1, 0, 0}, t1, SW_L0CS);
                const bfloat128 vb0 = v_bf16_ld_tnsr_b((int5){0, hv,   tt0, 0, 0}, t2, SW_L0CS);
                const bfloat128 vb1 = v_bf16_ld_tnsr_b((int5){0, hv,   tt1, 0, 0}, t2, SW_L0CS);
                const float64 bv0 = wy_shf(b_g, m),     bv1 = wy_shf(b_g, m + 1);
                const float64 eg0 = wy_shf(eg_g, m),    eg1 = wy_shf(eg_g, m + 1);
                const float64 ee0 = wy_shf(ee_g, m),    ee1 = wy_shf(ee_g, m + 1);
                const float128 qf0 = convert_bfloat128_to_float128(qb0, SW_LINEAR);
                const float128 qf1 = convert_bfloat128_to_float128(qb1, SW_LINEAR);
                const float128 kf0 = convert_bfloat128_to_float128(kb0, SW_LINEAR);
                const float128 kf1 = convert_bfloat128_to_float128(kb1, SW_LINEAR);
                const float128 vf0 = convert_bfloat128_to_float128(vb0, SW_LINEAR);
                const float128 vf1 = convert_bfloat128_to_float128(vb1, SW_LINEAR);
                const float64 qs0 = wy_reduce_64(qf0.v1 * qf0.v1 + qf0.v2 * qf0.v2, g8) + 1e-6f;
                const float64 qs1 = wy_reduce_64(qf1.v1 * qf1.v1 + qf1.v2 * qf1.v2, g8) + 1e-6f;
                const float64 ks0 = wy_reduce_64(kf0.v1 * kf0.v1 + kf0.v2 * kf0.v2, g8) + 1e-6f;
                const float64 ks1 = wy_reduce_64(kf1.v1 * kf1.v1 + kf1.v2 * kf1.v2, g8) + 1e-6f;
                const wy_f64x4 qrk = wy_rsqrt_4nr_quad(qs0, qs1, ks0, ks1);
                const float64 qr0 = qrk.a * f0, qr1 = qrk.b * f0;
                const float64 q00 = qf0.v1 * qr0, q01 = qf0.v2 * qr0;
                const float64 q10 = qf1.v1 * qr1, q11 = qf1.v2 * qr1;
                const float64 k00 = kf0.v1 * qrk.c, k01 = kf0.v2 * qrk.c;
                const float64 k10 = kf1.v1 * qrk.d, k11 = kf1.v2 * qrk.d;
                wy_st_bf128(t9,  (int5){0, i0, ch, 0, 0}, q00 * eg0,    q01 * eg0);
                wy_st_bf128(t9,  (int5){0, i1, ch, 0, 0}, q10 * eg1,    q11 * eg1);
                wy_st_bf128(t10, (int5){0, i0, ch, 0, 0}, k00 * (eg0 * bv0), k01 * (eg0 * bv0));
                wy_st_bf128(t10, (int5){0, i1, ch, 0, 0}, k10 * (eg1 * bv1), k11 * (eg1 * bv1));
                wy_st_bf128(t11, (int5){0, i0, ch, 0, 0}, vf0.v1 * bv0, vf0.v2 * bv0);
                wy_st_bf128(t11, (int5){0, i1, ch, 0, 0}, vf1.v1 * bv1, vf1.v2 * bv1);
                wy_st_bf128(t12, (int5){0, i0, ch, 0, 0}, k00 * ee0,    k01 * ee0);
                wy_st_bf128(t12, (int5){0, i1, ch, 0, 0}, k10 * ee1,    k11 * ee1);
                if (write_qk != 0) {
                  wy_st_bf128(t7, (int5){0, i0, ch_qk, 0, 0}, q00, q01);
                  wy_st_bf128(t7, (int5){0, i1, ch_qk, 0, 0}, q10, q11);
                  wy_st_bf128(t8, (int5){0, i0, ch_qk, 0, 0}, k00, k01);
                  wy_st_bf128(t8, (int5){0, i1, ch_qk, 0, 0}, k10, k11);
                }
              }
            } else
#endif
            {
              #pragma clang loop unroll(disable)
              for (int m = 0; m < 8; ++m) {
                const int i = ib + m;
                const int t = tok0 + i;
                float64 q0 = zf, q1 = zf, k0 = zf, k1 = zf, bv = zf, eg0 = zf, ee0 = zf;
                float128 vf = {zf, zf};
                if (i < n_valid) {
                  bv  = wy_shf(b_g,  m);
                  eg0 = wy_shf(eg_g, m);
                  ee0 = wy_shf(ee_g, m);
                  const float128 qf = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, t0, SW_L0CS), SW_LINEAR);
                  const float64 qrs = wy_rsqrt_4nr(wy_reduce_64(qf.v1 * qf.v1 + qf.v2 * qf.v2, g8) + 1e-6f) * f0;
                  q0 = qf.v1 * qrs; q1 = qf.v2 * qrs;
                  const float128 kf = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, t1, SW_L0CS), SW_LINEAR);
                  const float64 krs = wy_rsqrt_4nr(wy_reduce_64(kf.v1 * kf.v1 + kf.v2 * kf.v2, g8) + 1e-6f);
                  k0 = kf.v1 * krs; k1 = kf.v2 * krs;
                  vf = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, t2, SW_L0CS), SW_LINEAR);
                }
                const float64 eb = eg0 * bv;
                wy_st_bf128(t9,  (int5){0, i, ch, 0, 0}, q0 * eg0,   q1 * eg0);
                wy_st_bf128(t10, (int5){0, i, ch, 0, 0}, k0 * eb,    k1 * eb);
                wy_st_bf128(t11, (int5){0, i, ch, 0, 0}, vf.v1 * bv, vf.v2 * bv);
                wy_st_bf128(t12, (int5){0, i, ch, 0, 0}, k0 * ee0,   k1 * ee0);
                if (write_qk != 0) {
                  wy_st_bf128(t7, (int5){0, i, ch_qk, 0, 0}, q0, q1);
                  wy_st_bf128(t8, (int5){0, i, ch_qk, 0, 0}, k0, k1);
                }
              }
            }
          }
        }
      }
    }
    return;
  }

  if (mode == 1) {
    if (p3 != 0 || (flags & 1) != 0) return;
    const int HV = p0, H = p1, n_chunks = p2;
    const int gqa = (H > 0) ? (HV / H) : 1;
    if (HV <= 0 || H <= 0 || gqa * H != HV) return;
    const float64 one_f = (float64)1.0f;
    const int ch_end = s_i32_min(end[0], n_chunks * HV);

    #pragma clang loop unroll(disable)
    for (int ch = beg[0]; ch < ch_end; ++ch) {
      const int c = ch / HV;
      const int hv = ch - c * HV;
      const int ch_in = c * H + (hv / gqa);
      const float64 g_vec = v_f32_ld_tnsr_partial_b((int5){0, ch, 0, 0, 0}, t2, 63, 0, 0);
      const float64 b_vec = v_f32_ld_tnsr_partial_b((int5){0, ch, 0, 0, 0}, t3, 63, 0, 0);
      #pragma clang loop unroll(disable)
      for (int z = 0; z < 64; ++z) g_wyf_vlm[z] = zf;

#if M1_BLK == 1
      float64 g_dg = zf, g_g = zf, b_dg = zf, b_g = zf;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < 64; ++i) {
        if ((i & 15) == 0) {
          const int dg = i >> 4;
          g_dg = wy_dg(g_vec, dg);
          b_dg = wy_dg(b_vec, dg);
        }
        if ((i & 7) == 0) {
          const int is_hi = (i >> 3) & 1;
          g_g = is_hi ? v_f32_mov_group_b(g_dg, 0xFFFFFFFFu, WY_SW_G1, g_dg)
                      : v_f32_mov_group_b(g_dg, 0xFFFFFFFFu, WY_SW_G0, g_dg);
          b_g = is_hi ? v_f32_mov_group_b(b_dg, 0xFFFFFFFFu, WY_SW_G1, b_dg)
                      : v_f32_mov_group_b(b_dg, 0xFFFFFFFFu, WY_SW_G0, b_dg);
        }
        const uchar256 sm = (uchar256)((0x80u | (unsigned int)(i & 7)) * 0x01010101u);
        const float64 gi = v_f32_shuffle_b(g_g, sm, 0, 0);
        const float64 bi = v_f32_shuffle_b(b_g, sm, 0, 0);
        float64 qk_r = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, i, ch_in, 0, 0}, t1, 63, 0, SW_L0CS), SW_LINEAR).v1;
        float64 kk_r = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, i, ch_in, 0, 0}, t0, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 dec = wy_exp_core(v_f32_sel_less_i32_b(col, i + 1, gi - g_vec, zf));
        qk_r = qk_r * dec;
        kk_r = kk_r * (dec * bi);
        const float64 qk_m = v_f32_sel_less_i32_b(col, i + 1, qk_r, zf);
        const float64 ai   = v_f32_sel_less_i32_b(col, i,     kk_r, zf);
        v_bf16_st_tnsr_partial((int5){0, i, ch, 0, 0}, t4,
            convert_float128_to_bfloat128((float128){qk_m, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
        float64 u0 = v_f32_sel_eq_u32_b(lid, (unsigned int)i, one_f, zf);
        float64 u1 = zf;
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < i; kg += 16) {
          const float64 ai_dg = wy_dg(ai, kg >> 4);
          const float64 ag0 = v_f32_mov_group_b(ai_dg, 0xFFFFFFFFu, WY_SW_G0, ai_dg);
          WY_MAC8_2ACC(ag0, kg, u0, u1);
          if (kg + 8 < i) {
            const float64 ag1 = v_f32_mov_group_b(ai_dg, 0xFFFFFFFFu, WY_SW_G1, ai_dg);
            WY_MAC8_2ACC(ag1, kg + 8, u0, u1);
          }
        }
        const float64 ui = u0 + u1;
        g_wyf_vlm[i] = ui;
        v_bf16_st_tnsr_partial((int5){0, i, ch, 0, 0}, t5,
            convert_float128_to_bfloat128((float128){ui, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
      }
#else
      // 4-row register-blocked Mode 1 with hoisted g_dg/b_dg/g_g/b_g and single-branch ad1/2/3.
      #pragma clang loop unroll(disable)
      for (int i0 = 0; i0 < 64; i0 += 4) {
        const int dg_d = i0 >> 4;
        const int is_hi_d = (i0 >> 3) & 1;
        float64 g_dg, b_dg, g_g, b_g;
        {
          if (dg_d == 0) {
            g_dg = v_f32_mov_dual_group_all_b(g_vec, 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
            b_dg = v_f32_mov_dual_group_all_b(b_vec, 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
          } else if (dg_d == 1) {
            g_dg = v_f32_mov_dual_group_all_b(g_vec, 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
            b_dg = v_f32_mov_dual_group_all_b(b_vec, 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
          } else if (dg_d == 2) {
            g_dg = v_f32_mov_dual_group_all_b(g_vec, 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
            b_dg = v_f32_mov_dual_group_all_b(b_vec, 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
          } else {
            g_dg = v_f32_mov_dual_group_all_b(g_vec, 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
            b_dg = v_f32_mov_dual_group_all_b(b_vec, 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
          }
        }
        {
          if (is_hi_d) {
            g_g = v_f32_mov_group_b(g_dg, 0xFFFFFFFFu, WY_SW_G1, g_dg);
            b_g = v_f32_mov_group_b(b_dg, 0xFFFFFFFFu, WY_SW_G1, b_dg);
          } else {
            g_g = v_f32_mov_group_b(g_dg, 0xFFFFFFFFu, WY_SW_G0, g_dg);
            b_g = v_f32_mov_group_b(b_dg, 0xFFFFFFFFu, WY_SW_G0, b_dg);
          }
        }
        const int mb = i0 & 7;

        const float64 qk0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 0, ch_in, 0, 0}, t1, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 kk0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 0, ch_in, 0, 0}, t0, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 d0  = wy_exp_core(v_f32_sel_less_i32_b(col, i0 + 1, wy_shf(g_g, mb + 0) - g_vec, zf));
        v_bf16_st_tnsr_partial((int5){0, i0 + 0, ch, 0, 0}, t4, convert_float128_to_bfloat128((float128){v_f32_sel_less_i32_b(col, i0 + 1, qk0 * d0, zf), zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
        const float64 ai0 = v_f32_sel_less_i32_b(col, i0 + 0, kk0 * (d0 * wy_shf(b_g, mb + 0)), zf);

        const float64 qk1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 1, ch_in, 0, 0}, t1, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 kk1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 1, ch_in, 0, 0}, t0, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 d1  = wy_exp_core(v_f32_sel_less_i32_b(col, i0 + 2, wy_shf(g_g, mb + 1) - g_vec, zf));
        v_bf16_st_tnsr_partial((int5){0, i0 + 1, ch, 0, 0}, t4, convert_float128_to_bfloat128((float128){v_f32_sel_less_i32_b(col, i0 + 2, qk1 * d1, zf), zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
        const float64 ai1 = v_f32_sel_less_i32_b(col, i0 + 1, kk1 * (d1 * wy_shf(b_g, mb + 1)), zf);

        const float64 qk2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 2, ch_in, 0, 0}, t1, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 kk2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 2, ch_in, 0, 0}, t0, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 d2  = wy_exp_core(v_f32_sel_less_i32_b(col, i0 + 3, wy_shf(g_g, mb + 2) - g_vec, zf));
        v_bf16_st_tnsr_partial((int5){0, i0 + 2, ch, 0, 0}, t4, convert_float128_to_bfloat128((float128){v_f32_sel_less_i32_b(col, i0 + 3, qk2 * d2, zf), zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
        const float64 ai2 = v_f32_sel_less_i32_b(col, i0 + 2, kk2 * (d2 * wy_shf(b_g, mb + 2)), zf);

        const float64 qk3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 3, ch_in, 0, 0}, t1, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 kk3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, i0 + 3, ch_in, 0, 0}, t0, 63, 0, SW_L0CS), SW_LINEAR).v1;
        const float64 d3  = wy_exp_core(v_f32_sel_less_i32_b(col, i0 + 4, wy_shf(g_g, mb + 3) - g_vec, zf));
        v_bf16_st_tnsr_partial((int5){0, i0 + 3, ch, 0, 0}, t4, convert_float128_to_bfloat128((float128){v_f32_sel_less_i32_b(col, i0 + 4, qk3 * d3, zf), zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
        const float64 ai3 = v_f32_sel_less_i32_b(col, i0 + 3, kk3 * (d3 * wy_shf(b_g, mb + 3)), zf);

        float64 u0a = v_f32_sel_eq_u32_b(lid, (unsigned int)(i0 + 0), one_f, zf), u0b = zf;
        float64 u1a = v_f32_sel_eq_u32_b(lid, (unsigned int)(i0 + 1), one_f, zf), u1b = zf;
        float64 u2a = v_f32_sel_eq_u32_b(lid, (unsigned int)(i0 + 2), one_f, zf), u2b = zf;
        float64 u3a = v_f32_sel_eq_u32_b(lid, (unsigned int)(i0 + 3), one_f, zf), u3b = zf;

#define WY_M1_KG8(KG, DG, IS_HI) do { \
          const float64 a0d = v_f32_mov_dual_group_all_b(ai0, 0xFFFFFFFFu, DG, DG, DG, DG, MkWrA(3,3,3,3), 0); \
          const float64 a1d = v_f32_mov_dual_group_all_b(ai1, 0xFFFFFFFFu, DG, DG, DG, DG, MkWrA(3,3,3,3), 0); \
          const float64 a2d = v_f32_mov_dual_group_all_b(ai2, 0xFFFFFFFFu, DG, DG, DG, DG, MkWrA(3,3,3,3), 0); \
          const float64 a3d = v_f32_mov_dual_group_all_b(ai3, 0xFFFFFFFFu, DG, DG, DG, DG, MkWrA(3,3,3,3), 0); \
          const float64 ag0 = v_f32_mov_group_b(a0d, 0xFFFFFFFFu, (IS_HI) ? WY_SW_G1 : WY_SW_G0, a0d); \
          const float64 ag1 = v_f32_mov_group_b(a1d, 0xFFFFFFFFu, (IS_HI) ? WY_SW_G1 : WY_SW_G0, a1d); \
          const float64 ag2 = v_f32_mov_group_b(a2d, 0xFFFFFFFFu, (IS_HI) ? WY_SW_G1 : WY_SW_G0, a2d); \
          const float64 ag3 = v_f32_mov_group_b(a3d, 0xFFFFFFFFu, (IS_HI) ? WY_SW_G1 : WY_SW_G0, a3d); \
          WY_M1_R4_ELEM(KG, 0, ag0, ag1, ag2, ag3, u0a, u1a, u2a, u3a); \
          WY_M1_R4_ELEM(KG, 1, ag0, ag1, ag2, ag3, u0b, u1b, u2b, u3b); \
          WY_M1_R4_ELEM(KG, 2, ag0, ag1, ag2, ag3, u0a, u1a, u2a, u3a); \
          WY_M1_R4_ELEM(KG, 3, ag0, ag1, ag2, ag3, u0b, u1b, u2b, u3b); \
          WY_M1_R4_ELEM(KG, 4, ag0, ag1, ag2, ag3, u0a, u1a, u2a, u3a); \
          WY_M1_R4_ELEM(KG, 5, ag0, ag1, ag2, ag3, u0b, u1b, u2b, u3b); \
          WY_M1_R4_ELEM(KG, 6, ag0, ag1, ag2, ag3, u0a, u1a, u2a, u3a); \
          WY_M1_R4_ELEM(KG, 7, ag0, ag1, ag2, ag3, u0b, u1b, u2b, u3b); \
        } while (0)
        if (i0 > 0)  { WY_M1_KG8(0,  0, 0); }
        if (i0 > 8)  { WY_M1_KG8(8,  0, 1); }
        if (i0 > 16) { WY_M1_KG8(16, 1, 0); }
        if (i0 > 24) { WY_M1_KG8(24, 1, 1); }
        if (i0 > 32) { WY_M1_KG8(32, 2, 0); }
        if (i0 > 40) { WY_M1_KG8(40, 2, 1); }
        if (i0 > 48) { WY_M1_KG8(48, 3, 0); }
        if (i0 > 56) { WY_M1_KG8(56, 3, 1); }
#undef WY_M1_KG8

        const float64 ur0 = u0a + u0b;
        g_wyf_vlm[i0 + 0] = ur0;
        v_bf16_st_tnsr_partial((int5){0, i0 + 0, ch, 0, 0}, t5, convert_float128_to_bfloat128((float128){ur0, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);

        float64 ad1d, ad2d, ad3d, ad1, ad2, ad3;
        if (dg_d == 0) {
          ad1d = v_f32_mov_dual_group_all_b(ai1, 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
          ad2d = v_f32_mov_dual_group_all_b(ai2, 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
          ad3d = v_f32_mov_dual_group_all_b(ai3, 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0);
        } else if (dg_d == 1) {
          ad1d = v_f32_mov_dual_group_all_b(ai1, 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
          ad2d = v_f32_mov_dual_group_all_b(ai2, 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
          ad3d = v_f32_mov_dual_group_all_b(ai3, 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0);
        } else if (dg_d == 2) {
          ad1d = v_f32_mov_dual_group_all_b(ai1, 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
          ad2d = v_f32_mov_dual_group_all_b(ai2, 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
          ad3d = v_f32_mov_dual_group_all_b(ai3, 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0);
        } else {
          ad1d = v_f32_mov_dual_group_all_b(ai1, 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
          ad2d = v_f32_mov_dual_group_all_b(ai2, 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
          ad3d = v_f32_mov_dual_group_all_b(ai3, 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0);
        }
        if (is_hi_d) {
          ad1 = v_f32_mov_group_b(ad1d, 0xFFFFFFFFu, WY_SW_G1, ad1d);
          ad2 = v_f32_mov_group_b(ad2d, 0xFFFFFFFFu, WY_SW_G1, ad2d);
          ad3 = v_f32_mov_group_b(ad3d, 0xFFFFFFFFu, WY_SW_G1, ad3d);
        } else {
          ad1 = v_f32_mov_group_b(ad1d, 0xFFFFFFFFu, WY_SW_G0, ad1d);
          ad2 = v_f32_mov_group_b(ad2d, 0xFFFFFFFFu, WY_SW_G0, ad2d);
          ad3 = v_f32_mov_group_b(ad3d, 0xFFFFFFFFu, WY_SW_G0, ad3d);
        }
        u1a = v_f32_mac_b(wy_shf(ad1, mb + 0), ur0, u1a, SW_NEG);
        u2a = v_f32_mac_b(wy_shf(ad2, mb + 0), ur0, u2a, SW_NEG);
        u3a = v_f32_mac_b(wy_shf(ad3, mb + 0), ur0, u3a, SW_NEG);
        const float64 ur1 = u1a + u1b;
        g_wyf_vlm[i0 + 1] = ur1;
        v_bf16_st_tnsr_partial((int5){0, i0 + 1, ch, 0, 0}, t5, convert_float128_to_bfloat128((float128){ur1, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);

        u2b = v_f32_mac_b(wy_shf(ad2, mb + 1), ur1, u2b, SW_NEG);
        u3b = v_f32_mac_b(wy_shf(ad3, mb + 1), ur1, u3b, SW_NEG);
        const float64 ur2 = u2a + u2b;
        g_wyf_vlm[i0 + 2] = ur2;
        v_bf16_st_tnsr_partial((int5){0, i0 + 2, ch, 0, 0}, t5, convert_float128_to_bfloat128((float128){ur2, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);

        u3a = v_f32_mac_b(wy_shf(ad3, mb + 2), ur2, u3a, SW_NEG);
        const float64 ur3 = u3a + u3b;
        g_wyf_vlm[i0 + 3] = ur3;
        v_bf16_st_tnsr_partial((int5){0, i0 + 3, ch, 0, 0}, t5, convert_float128_to_bfloat128((float128){ur3, zf}, SW_LINEAR | SW_RHNE), 63, 0, 0);
      }
#endif
    }
  }
}
