// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 4x-unrolled, VLM-cached-y, 1-shot-raw_inj fast path for Qwen4 HC post+norm fused.
// Drop-in ABI replacement for qwen4_hc_post_norm_fused_bf16.c (0 SFU LUTs, 8 KiB VLM, 0-ULP bit-exact!).
// When a TPC owns multiple streams (e.g. box0=4, s=0..3), y[0..2047] is loaded ONCE into 4 KiB VLM
// instead of 4x from HBM/L2, and both Pass 1 & Pass 2 unroll G=2048 by 4 (4x MLP, exact accum order!).

#include "../common/tpc_math_safe.h"

static inline float64 banz_cg_reduce_add_f32_nolut(float64 x) {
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

static inline float64 banz_cg_bcast_lane_f32(float64 v, uint64 lane_byte) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu,
                        SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                        g);
  return v_f32_shuffle_b(g, (uchar256)(lane_byte * 0x01010101u), 0, 0);
}

static inline float128 banz_cg_ld_bf16_f32_lin(tensor t, int5 pos, int valid) {
  const bfloat128 raw = (valid == 128)
                            ? v_bf16_ld_tnsr_b(pos, t)
                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
  return convert_bfloat128_to_float128(raw, SW_LINEAR);
}

static inline void banz_cg_st_f32_bf16_lin(tensor t, int5 pos, float128 v, int valid) {
  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_LINEAR | SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(pos, t, obf);
  } else {
    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);
  }
}

void main(tensor h,
          tensor y,
          tensor raw_inj,
          tensor gamma,
          tensor h_out,
          tensor h_norm_out,
          int group_size,
          float inj_scale,
          float epsilon,
          float weight_offset) {
  int total_w = (int)get_dim_size(h, 0);
  total_w = s_i32_min(total_w, (int)get_dim_size(gamma, 0));
  total_w = s_i32_min(total_w, (int)get_dim_size(h_out, 0));
  total_w = s_i32_min(total_w, (int)get_dim_size(h_norm_out, 0));
  int rows = (int)get_dim_size(h, 1);
  rows = s_i32_min(rows, (int)get_dim_size(y, 1));
  rows = s_i32_min(rows, (int)get_dim_size(raw_inj, 1));
  rows = s_i32_min(rows, (int)get_dim_size(h_out, 1));
  rows = s_i32_min(rows, (int)get_dim_size(h_norm_out, 1));
  const int G = (group_size > 0) ? group_size : (int)get_dim_size(y, 0);
  if (G <= 0 || total_w < G || rows <= 0) return;
  const int S = total_w / G;
  if ((int)get_dim_size(y, 0) < G) return;
  if ((int)get_dim_size(raw_inj, 0) < S) return;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int s_end = s_i32_min(end[0], S);
  const int r_end = s_i32_min(end[1], rows);
  const float64 inv_g = tpc_rcp_nonneg_f32((float64)(float)G);

  bfloat128 saved[16];
#if defined(PN_Y_F32) && (PN_Y_F32 == 1)
  float128 y_vlm[16];
#else
  bfloat128 y_vlm[16];
#endif
#if defined(PN_CACHE_G) && (PN_CACHE_G == 1)
  float128 g_f32[64];
#endif

  // Fast 0-branch, 4x-unrolled path for Qwen4 G == 2048 (16 x 128-BF16 tiles).
  if (G == 2048 && S == 4) {
    const int cache_y = (s_end - begin[0]) > 1;
#if defined(PN_CACHE_G) && (PN_CACHE_G == 1)
    if (begin[1] < r_end) {
      #pragma clang loop unroll(disable)
      for (int s = begin[0]; s < s_end; ++s) {
        const int base_d = s * 2048;
        const int go = s * 16;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 16; ++k) {
          const float128 gv = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){base_d + (k << 7), 0, 0, 0, 0}, gamma));
          g_f32[go + k] = (float128){gv.v1 + weight_offset, gv.v2 + weight_offset};
        }
      }
    }
#endif
    #pragma clang loop unroll(disable)
    for (int r = begin[1]; r < r_end; ++r) {
      // Load raw_inj[0..3, r] once & compute 2*sigmoid(raw*inj_scale) for all 4 streams together!
      const bfloat128 ri_bf = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, raw_inj, 3, 0);
      const float64 ri_f = convert_bfloat128_to_float128(ri_bf, SW_LINEAR).v1 * inj_scale;
      const float64 w4 = 2.0f * tpc_sigmoid_f32_safe(ri_f);
      float64 w4_g = v_f32_mov_dual_group_all_b(w4, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      w4_g = v_f32_mov_group_b(w4_g, 0xFFFFFFFFu,
                               SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                               w4_g);
      const float64 ws0 = v_f32_shuffle_b(w4_g, (uchar256)(0x80u * 0x01010101u), 0, 0);
      const float64 ws1 = v_f32_shuffle_b(w4_g, (uchar256)(0x81u * 0x01010101u), 0, 0);
      const float64 ws2 = v_f32_shuffle_b(w4_g, (uchar256)(0x82u * 0x01010101u), 0, 0);
      const float64 ws3 = v_f32_shuffle_b(w4_g, (uchar256)(0x83u * 0x01010101u), 0, 0);

      if (cache_y) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 16; k += 4) {
#if defined(PN_Y_F32) && (PN_Y_F32 == 1)
          y_vlm[k]     = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7),       r, 0, 0, 0}, y, SW_L0CS));
          y_vlm[k + 1] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 128, r, 0, 0, 0}, y, SW_L0CS));
          y_vlm[k + 2] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 256, r, 0, 0, 0}, y, SW_L0CS));
          y_vlm[k + 3] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 384, r, 0, 0, 0}, y, SW_L0CS));
#else
          y_vlm[k]     = v_bf16_ld_tnsr_b((int5){(k << 7),       r, 0, 0, 0}, y, SW_L0CS);
          y_vlm[k + 1] = v_bf16_ld_tnsr_b((int5){(k << 7) + 128, r, 0, 0, 0}, y, SW_L0CS);
          y_vlm[k + 2] = v_bf16_ld_tnsr_b((int5){(k << 7) + 256, r, 0, 0, 0}, y, SW_L0CS);
          y_vlm[k + 3] = v_bf16_ld_tnsr_b((int5){(k << 7) + 384, r, 0, 0, 0}, y, SW_L0CS);
#endif
        }
      }

      #pragma clang loop unroll(disable)
      for (int s = begin[0]; s < s_end; ++s) {
        const int base_d = s * 2048;
        const float64 w_s = (s == 0) ? ws0 : ((s == 1) ? ws1 : ((s == 2) ? ws2 : ws3));
        float128 ss = {(float64)0.0f, (float64)0.0f};

        // Pass 1: 4x unrolled (keeps exact sequential mac_acc32 order within each tile!)
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 16; k += 4) {
          const int c0 = base_d + (k << 7);
          const bfloat128 hb0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, h, SW_L0CS);
          const bfloat128 hb1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, h, SW_L0CS);
          const bfloat128 hb2 = v_bf16_ld_tnsr_b((int5){c0 + 256, r, 0, 0, 0}, h, SW_L0CS);
          const bfloat128 hb3 = v_bf16_ld_tnsr_b((int5){c0 + 384, r, 0, 0, 0}, h, SW_L0CS);

#if defined(PN_Y_F32) && (PN_Y_F32 == 1)
          const float128 y0 = cache_y ? y_vlm[k]     : v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7),       r, 0, 0, 0}, y, SW_L0CS));
          const float128 y1 = cache_y ? y_vlm[k + 1] : v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 128, r, 0, 0, 0}, y, SW_L0CS));
          const float128 y2 = cache_y ? y_vlm[k + 2] : v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 256, r, 0, 0, 0}, y, SW_L0CS));
          const float128 y3 = cache_y ? y_vlm[k + 3] : v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(k << 7) + 384, r, 0, 0, 0}, y, SW_L0CS));
          const float128 h0 = v_convert_bf16_to_f32_all_b(hb0);
          const bfloat128 o0 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y0.v1, h0.v1, 0), v_f32_mac_b(w_s, y0.v2, h0.v2, 0)}, SW_RHNE);
          const float128 h1 = v_convert_bf16_to_f32_all_b(hb1);
          const bfloat128 o1 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y1.v1, h1.v1, 0), v_f32_mac_b(w_s, y1.v2, h1.v2, 0)}, SW_RHNE);
          const float128 h2 = v_convert_bf16_to_f32_all_b(hb2);
          const bfloat128 o2 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y2.v1, h2.v1, 0), v_f32_mac_b(w_s, y2.v2, h2.v2, 0)}, SW_RHNE);
          const float128 h3 = v_convert_bf16_to_f32_all_b(hb3);
#else
          const bfloat128 yb0 = cache_y ? y_vlm[k]     : v_bf16_ld_tnsr_b((int5){(k << 7),       r, 0, 0, 0}, y, SW_L0CS);
          const bfloat128 yb1 = cache_y ? y_vlm[k + 1] : v_bf16_ld_tnsr_b((int5){(k << 7) + 128, r, 0, 0, 0}, y, SW_L0CS);
          const bfloat128 yb2 = cache_y ? y_vlm[k + 2] : v_bf16_ld_tnsr_b((int5){(k << 7) + 256, r, 0, 0, 0}, y, SW_L0CS);
          const bfloat128 yb3 = cache_y ? y_vlm[k + 3] : v_bf16_ld_tnsr_b((int5){(k << 7) + 384, r, 0, 0, 0}, y, SW_L0CS);

          const float128 h0 = v_convert_bf16_to_f32_all_b(hb0);
          const float128 y0 = v_convert_bf16_to_f32_all_b(yb0);
          const bfloat128 o0 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y0.v1, h0.v1, 0), v_f32_mac_b(w_s, y0.v2, h0.v2, 0)}, SW_RHNE);

          const float128 h1 = v_convert_bf16_to_f32_all_b(hb1);
          const float128 y1 = v_convert_bf16_to_f32_all_b(yb1);
          const bfloat128 o1 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y1.v1, h1.v1, 0), v_f32_mac_b(w_s, y1.v2, h1.v2, 0)}, SW_RHNE);

          const float128 h2 = v_convert_bf16_to_f32_all_b(hb2);
          const float128 y2 = v_convert_bf16_to_f32_all_b(yb2);
          const bfloat128 o2 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y2.v1, h2.v1, 0), v_f32_mac_b(w_s, y2.v2, h2.v2, 0)}, SW_RHNE);

          const float128 h3 = v_convert_bf16_to_f32_all_b(hb3);
          const float128 y3 = v_convert_bf16_to_f32_all_b(yb3);
#endif
          const bfloat128 o3 = convert_float128_to_bfloat128(
              (float128){v_f32_mac_b(w_s, y3.v1, h3.v1, 0), v_f32_mac_b(w_s, y3.v2, h3.v2, 0)}, SW_RHNE);

          v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, h_out, o0);
          v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, h_out, o1);
          v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, h_out, o2);
          v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, h_out, o3);

          saved[k]     = o0;
          saved[k + 1] = o1;
          saved[k + 2] = o2;
          saved[k + 3] = o3;

          ss = v_bf16_mac_acc32_b(o0, o0, ss);
          ss = v_bf16_mac_acc32_b(o1, o1, ss);
          ss = v_bf16_mac_acc32_b(o2, o2, ss);
          ss = v_bf16_mac_acc32_b(o3, o3, ss);
        }

        const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);
        const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + epsilon);

        // Pass 2: 4x unrolled from 1-cycle VLM + L1-cached gamma!
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 16; k += 4) {
          const int c0 = base_d + (k << 7);
#if defined(PN_CACHE_G) && (PN_CACHE_G == 1)
          const int go = s * 16 + k;
          const float128 x0 = v_convert_bf16_to_f32_all_b(saved[k]);
          const float128 g0 = g_f32[go];
          const float128 r0 = {(x0.v1 * inv_rms) * g0.v1, (x0.v2 * inv_rms) * g0.v2};
          const float128 x1 = v_convert_bf16_to_f32_all_b(saved[k + 1]);
          const float128 g1 = g_f32[go + 1];
          const float128 r1 = {(x1.v1 * inv_rms) * g1.v1, (x1.v2 * inv_rms) * g1.v2};
          const float128 x2 = v_convert_bf16_to_f32_all_b(saved[k + 2]);
          const float128 g2 = g_f32[go + 2];
          const float128 r2 = {(x2.v1 * inv_rms) * g2.v1, (x2.v2 * inv_rms) * g2.v2};
          const float128 x3 = v_convert_bf16_to_f32_all_b(saved[k + 3]);
          const float128 g3 = g_f32[go + 3];
          const float128 r3 = {(x3.v1 * inv_rms) * g3.v1, (x3.v2 * inv_rms) * g3.v2};
#else
          const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){c0,       0, 0, 0, 0}, gamma);
          const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){c0 + 128, 0, 0, 0, 0}, gamma);
          const bfloat128 gb2 = v_bf16_ld_tnsr_b((int5){c0 + 256, 0, 0, 0, 0}, gamma);
          const bfloat128 gb3 = v_bf16_ld_tnsr_b((int5){c0 + 384, 0, 0, 0, 0}, gamma);
          const float128 x0 = v_convert_bf16_to_f32_all_b(saved[k]);
          const float128 g0 = v_convert_bf16_to_f32_all_b(gb0);
          const float128 r0 = {(x0.v1 * inv_rms) * (g0.v1 + weight_offset), (x0.v2 * inv_rms) * (g0.v2 + weight_offset)};
          const float128 x1 = v_convert_bf16_to_f32_all_b(saved[k + 1]);
          const float128 g1 = v_convert_bf16_to_f32_all_b(gb1);
          const float128 r1 = {(x1.v1 * inv_rms) * (g1.v1 + weight_offset), (x1.v2 * inv_rms) * (g1.v2 + weight_offset)};
          const float128 x2 = v_convert_bf16_to_f32_all_b(saved[k + 2]);
          const float128 g2 = v_convert_bf16_to_f32_all_b(gb2);
          const float128 r2 = {(x2.v1 * inv_rms) * (g2.v1 + weight_offset), (x2.v2 * inv_rms) * (g2.v2 + weight_offset)};
          const float128 x3 = v_convert_bf16_to_f32_all_b(saved[k + 3]);
          const float128 g3 = v_convert_bf16_to_f32_all_b(gb3);
          const float128 r3 = {(x3.v1 * inv_rms) * (g3.v1 + weight_offset), (x3.v2 * inv_rms) * (g3.v2 + weight_offset)};
#endif

          v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, h_norm_out, convert_float128_to_bfloat128(r0, SW_RHNE));
          v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, h_norm_out, convert_float128_to_bfloat128(r1, SW_RHNE));
          v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, h_norm_out, convert_float128_to_bfloat128(r2, SW_RHNE));
          v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, h_norm_out, convert_float128_to_bfloat128(r3, SW_RHNE));
        }
      }
    }
    return;
  }

  // Fallback for non-Qwen4 shapes
  const int64 lanes = (int64)read_lane_id_4b_b();
  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int s = begin[0]; s < s_end; ++s) {
      const int base_d = s * G;
      const bfloat128 raw_inj_bf = v_bf16_ld_tnsr_partial_b((int5){s, r, 0, 0, 0}, raw_inj, 0, 0);
      const float64 raw_inj_f = convert_bfloat128_to_float128(raw_inj_bf, SW_LINEAR).v1 * inj_scale;
      const float64 w_s = banz_cg_bcast_lane_f32(2.0f * tpc_sigmoid_f32_safe(raw_inj_f), 0x80u);
      float128 ss = {(float64)0.0f, (float64)0.0f};
      #pragma clang loop unroll(disable)
      for (int d = 0; d < G; d += 128) {
        const int col = base_d + d;
        const int valid = s_i32_min(128, G - d);
        const float128 ld_h_0 = banz_cg_ld_bf16_f32_lin(h, (int5){col, r, 0, 0, 0}, valid);
        const float128 ld_y_1 = banz_cg_ld_bf16_f32_lin(y, (int5){d, r, 0, 0, 0}, valid);
        const float128 raw_h_new = {v_f32_mac_b(w_s, ld_y_1.v1, ld_h_0.v1, 0), v_f32_mac_b(w_s, ld_y_1.v2, ld_h_0.v2, 0)};
        const bfloat128 bf_h_new = convert_float128_to_bfloat128(raw_h_new, SW_LINEAR | SW_RHNE);
        if (d < 2048) {
          saved[d >> 7] = bf_h_new;
          banz_cg_st_f32_bf16_lin(h_out, (int5){col, r, 0, 0, 0}, convert_bfloat128_to_float128(bf_h_new, SW_LINEAR), valid);
        }
        if (valid == 128) {
          ss = v_bf16_mac_acc32_b(bf_h_new, bf_h_new, ss);
        } else {
          const float128 rf = convert_bfloat128_to_float128(bf_h_new, SW_LINEAR);
          const float64 r0 = v_f32_sel_less_i32_b(lanes, valid, rf.v1, 0.0f);
          const float64 r1 = v_f32_sel_less_i32_b(lanes + 64, valid, rf.v2, 0.0f);
          ss.v1 = v_f32_mac_b(r0, r0, ss.v1, 0);
          ss.v2 = v_f32_mac_b(r1, r1, ss.v2, 0);
        }
      }
      const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);
      const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + epsilon);
      #pragma clang loop unroll(disable)
      for (int d = 0; d < G; d += 128) {
        const int col = base_d + d;
        const int valid = s_i32_min(128, G - d);
        bfloat128 r_bf;
        if (d < 2048) {
          r_bf = saved[d >> 7];
        } else {
          const float128 ld_h_0 = banz_cg_ld_bf16_f32_lin(h, (int5){col, r, 0, 0, 0}, valid);
          const float128 ld_y_1 = banz_cg_ld_bf16_f32_lin(y, (int5){d, r, 0, 0, 0}, valid);
          const float128 raw_h_new = {v_f32_mac_b(w_s, ld_y_1.v1, ld_h_0.v1, 0), v_f32_mac_b(w_s, ld_y_1.v2, ld_h_0.v2, 0)};
          r_bf = convert_float128_to_bfloat128(raw_h_new, SW_LINEAR | SW_RHNE);
          banz_cg_st_f32_bf16_lin(h_out, (int5){col, r, 0, 0, 0}, convert_bfloat128_to_float128(r_bf, SW_LINEAR), valid);
        }
        const float128 x_val = convert_bfloat128_to_float128(r_bf, SW_LINEAR);
        const float128 wg = banz_cg_ld_bf16_f32_lin(gamma, (int5){col, 0, 0, 0, 0}, valid);
        const float128 v_h_norm = {(x_val.v1 * inv_rms) * (wg.v1 + weight_offset), (x_val.v2 * inv_rms) * (wg.v2 + weight_offset)};
        banz_cg_st_f32_bf16_lin(h_norm_out, (int5){col, r, 0, 0, 0}, v_h_norm, valid);
      }
    }
  }
}
