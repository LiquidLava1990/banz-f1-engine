// SPDX-License-Identifier: Apache-2.0
// Zero-spill fused 0-ULP bit-exact Qwen4 GDN RMSNorm (width=128, two-step weight_offset=0) + sigmoid_mul(gate).
// Replaces separate `rms_norm_bf16` + `sigmoid_mul_bf16` in prefill:
//   - Eliminates 64 MiB * 30 = 1.92 GiB intermediate HBM round-trip per 4K chunk.
//   - Eliminates 30 TPC launches per chunk.
//   - Uses 10 tiny VLM slots (2.5 KiB) + p=0..3 loop so ONLY 1 TPC_SIGMOID_F32_QUAD is instantiated (~0 spills).
//   - Exact match to bf16(bf16(bf16(x * inv) * w) * sigmoid_quad(z)) (0-ULP bit-exact).

#include "../common/tpc_math_safe.h"
#include "q4_sigmoid_exact.h"
#ifndef SIG_MODE
#define SIG_MODE 0
#endif
#ifndef USE_L0CS
#define USE_L0CS 1
#endif
#if USE_L0CS
#define GNS_SW SW_L0CS
#else
#define GNS_SW 0
#endif

static __local__ bfloat128 g_gns_x[8];
static __local__ float64   g_gns_inv[8];

static inline float64 gns_pack8_reduce(float64 s0, float64 s1, float64 s2, float64 s3,
                                       float64 s4, float64 s5, float64 s6, float64 s7,
                                       uchar256 m4, uchar256 m2, uchar256 m1) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s4 = s4 + v_f32_mov_dual_group_all_b(s4, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s5 = s5 + v_f32_mov_dual_group_all_b(s5, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s6 = s6 + v_f32_mov_dual_group_all_b(s6, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s7 = s7 + v_f32_mov_dual_group_all_b(s7, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);

  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s4 = s4 + v_f32_mov_dual_group_all_b(s4, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s5 = s5 + v_f32_mov_dual_group_all_b(s5, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s6 = s6 + v_f32_mov_dual_group_all_b(s6, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s7 = s7 + v_f32_mov_dual_group_all_b(s7, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);

  float64 p0 = s0, p1 = s4;
  p0 = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p0);
  p1 = v_f32_mov_dual_group_all_b(s5, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p1);
  p0 = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p0);
  p1 = v_f32_mov_dual_group_all_b(s6, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p1);
  p0 = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p0);
  p1 = v_f32_mov_dual_group_all_b(s7, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p1);

  float64 g0 = v_f32_mov_group_b(p0, 0xffffffff,
                                 SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                 0);
  float64 g1 = v_f32_mov_group_b(p1, 0xffffffff,
                                 SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                 0);
  p0 = p0 + g0;
  p1 = p1 + g1;
  p0 = p0 + v_f32_shuffle_b(p0, m4, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m4, 0, 0);
  p0 = p0 + v_f32_shuffle_b(p0, m2, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m2, 0, 0);
  p0 = p0 + v_f32_shuffle_b(p0, m1, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m1, 0, 0);
  return v_f32_mov_group_b(p1, 0xffffffff,
                           SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                           p0);
}

static inline __attribute__((unused)) float64 gns_bcast_dg(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline float128 gns_norm2step(bfloat128 xb, float64 inv, float64 w0, float64 w1) {
  float128 xf = v_convert_bf16_to_f32_all_b(xb);
  float128 nf = {xf.v1 * inv, xf.v2 * inv};
  nf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(nf, SW_RHNE));
  bfloat128 ob = convert_float128_to_bfloat128((float128){nf.v1 * w0, nf.v2 * w1}, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(ob);
}

void main(tensor x_io, tensor gamma, tensor gate, float epsilon) {
  const int W = (int)get_dim_size(x_io, 0);
  const int T = (int)get_dim_size(x_io, 1);
  if (W <= 0 || (W & 1023) != 0 || T <= 0 || (int)get_dim_size(gamma, 0) < 128 ||
      (int)get_dim_size(gate, 0) < W || (int)get_dim_size(gate, 1) < T) {
    return;
  }
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[0], T);

  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  const float128 wg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma));
  const float64 w0 = wg.v1;
  const float64 w1 = wg.v2;

  #pragma clang loop unroll(disable)
  for (int t = beg[0]; t < t_end; ++t) {
    #pragma clang loop unroll(disable)
    for (int col = 0; col < W; col += 1024) {
      const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col +   0, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col + 128, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){col + 256, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){col + 384, t, 0, 0, 0}, x_io, GNS_SW);
      const float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      const float128 ss1 = v_bf16_mac_acc32_b(x1, x1, (float128){0, 0});
      const float128 ss2 = v_bf16_mac_acc32_b(x2, x2, (float128){0, 0});
      const float128 ss3 = v_bf16_mac_acc32_b(x3, x3, (float128){0, 0});
      g_gns_x[0] = x0; g_gns_x[1] = x1; g_gns_x[2] = x2; g_gns_x[3] = x3;

      const bfloat128 x4 = v_bf16_ld_tnsr_b((int5){col + 512, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x5 = v_bf16_ld_tnsr_b((int5){col + 640, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x6 = v_bf16_ld_tnsr_b((int5){col + 768, t, 0, 0, 0}, x_io, GNS_SW);
      const bfloat128 x7 = v_bf16_ld_tnsr_b((int5){col + 896, t, 0, 0, 0}, x_io, GNS_SW);
      const float128 ss4 = v_bf16_mac_acc32_b(x4, x4, (float128){0, 0});
      const float128 ss5 = v_bf16_mac_acc32_b(x5, x5, (float128){0, 0});
      const float128 ss6 = v_bf16_mac_acc32_b(x6, x6, (float128){0, 0});
      const float128 ss7 = v_bf16_mac_acc32_b(x7, x7, (float128){0, 0});
      g_gns_x[4] = x4; g_gns_x[5] = x5; g_gns_x[6] = x6; g_gns_x[7] = x7;

      const float64 q = gns_pack8_reduce(
          ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2,
          ss4.v1 + ss4.v2, ss5.v1 + ss5.v2, ss6.v1 + ss6.v2, ss7.v1 + ss7.v2,
          m4, m2, m1);
      const float64 inv_q = tpc_rsqrt_f32_safe(q * (1.0f / 128.0f) + epsilon);
      const float64 iv0 = v_f32_mov_group_b(inv_q, 0xffffffff,
          SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, inv_q);
      const float64 iv1 = v_f32_mov_group_b(inv_q, 0xffffffff,
          SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, inv_q);
      g_gns_inv[0] = v_f32_mov_dual_group_all_b(iv0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[1] = v_f32_mov_dual_group_all_b(iv0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[2] = v_f32_mov_dual_group_all_b(iv0, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[3] = v_f32_mov_dual_group_all_b(iv0, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[4] = v_f32_mov_dual_group_all_b(iv1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[5] = v_f32_mov_dual_group_all_b(iv1, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[6] = v_f32_mov_dual_group_all_b(iv1, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      g_gns_inv[7] = v_f32_mov_dual_group_all_b(iv1, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

      #pragma clang loop unroll(disable)
      for (int p = 0; p < 4; ++p) {
        const int c0 = col + (p << 8);
        const int c1 = c0 + 128;
        const float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, t, 0, 0, 0}, gate, GNS_SW));
        const float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, t, 0, 0, 0}, gate, GNS_SW));
        float64 s00, s01, s10, s11;
        Q4_SIGMOID_F32_QUAD_EXACT(g0.v1, g0.v2, g1.v1, g1.v2, s00, s01, s10, s11);
        const float64 inv0 = g_gns_inv[p << 1];
        const float64 inv1 = g_gns_inv[(p << 1) + 1];
        const float128 a0 = gns_norm2step(g_gns_x[p << 1],       inv0, w0, w1);
        const float128 a1 = gns_norm2step(g_gns_x[(p << 1) + 1], inv1, w0, w1);
        v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, x_io,
                       convert_float128_to_bfloat128((float128){a0.v1 * s00, a0.v2 * s01}, SW_RHNE));
        v_bf16_st_tnsr((int5){c1, t, 0, 0, 0}, x_io,
                       convert_float128_to_bfloat128((float128){a1.v1 * s10, a1.v2 * s11}, SW_RHNE));
      }
    }
  }
}
