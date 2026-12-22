// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 2A): Fused DFlash2 Layer-4 Conv2 + Residual + RMSNorm + Dynamic FP8_143 Quant
// (`banz_qwen4_df2_conv_res_norm_f8_bf16.c`).
//
// Dedicated compact (< 16 KiB .text) kernel for DFlash2 Layer-4 final post-MLP sublayer when
// `lm_head_fp8=on`: computes exact 0-ULP `DFlashGroupedConv(k=2, g=16)` + residual add + RMSNorm
// -> writes BF16 `residual_out [D, T]` and `norm_out [D, T]` for all rows `t in [0..T)`, AND for
// rows `t >= 1` (`dst_row = t - 1`, i.e. `rows 1..7` for `M_lm = 7`) simultaneously emits FP8_143
// `norm_f8 [D, T-1]` + per-row FP32 `norm_sc [T-1]` in-register (0-ULP identical to
// `banz_df2_draft_fused_bf16` Mode 1 + `slim_swiglu_f8` QuantOnly -> eliminates 1 TPC launch &
// 32 KiB HBM roundtrip!).
//
// Tensor ABI (9 tensors: t0..t4 read-only, t5..t8 outputs -> write mask {5, 6, 7, 8}):
//   t0  x_in          BF16  [D, T]
//   t1  kproj         BF16  [4*(D/16), T]
//   t2  base_k        BF16  [D, 4] (or [D, 2, 2] / [D, 2])
//   t3  residual      BF16  [D, T]
//   t4  gamma         BF16  [D]
//   t5  residual_out  BF16  [D, T]  (may alias t3)
//   t6  norm_out      BF16  [D, T]
//   t7  norm_f8       UINT8 [D, T-1] (rows 1..T-1 -> dst 0..T-2)
//   t8  norm_sc       FP32  [T-1]
//
// SRF ABI (5 scalars):
//   SRF 0 side_idx      int    0 or 1 (1 = post-sublayer)
//   SRF 1 block_size    int    > 0 (8 for Qwen4 DFlash2)
//   SRF 2 epsilon       float  RMSNorm epsilon (1e-6f)
//   SRF 3 weight_offset float  0.0f plain two-step, 1.0f Gemma
//   SRF 4 num_tokens    int    0 = auto min dim; > 0 = exact active T (>= 2)
//
// Hardware hygiene: .text < 16 KiB, 0 B .rodata, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 SW_L0CS on stores, 16 KiB static VLM (`small_vlm = 0`).

#define DF2CF_MAX_D     4096
#define DF2CF_MAX_TILES (DF2CF_MAX_D / 128) // 32 bfloat128 = 8 KiB VLM
#define DF2CF_DIM(T, D) ((int)get_dim_size((T), (D)))
#define DF2CF_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                      \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ bfloat128 g_df2cf_saved[DF2CF_MAX_TILES];

static inline int df2cf_is_finite(float v) {
  union { float f; unsigned int u; } cv;
  cv.f = v;
  return ((cv.u & 0x7FFFFFFFu) < 0x7F800000u) ? 1 : 0;
}

static inline int df2cf_is_pos_finite(float v) {
  union { float f; unsigned int u; } cv;
  cv.f = v;
  return (cv.u > 0u && cv.u < 0x7F800000u) ? 1 : 0;
}

static inline float64 df2cf_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int it = 0; it < 3; ++it) {
    y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  }
  return y;
}

static inline float64 df2cf_rsqrt_safe(float64 x) {
  const uint64 xbits = (uint64)x;
  const uint64 xabs = xbits & 0x7FFFFFFFu;
  const float64 safe =
      v_f32_sel_grt_f32_b(x, 0.0f, v_f32_sel_eq_u32_b(xbits, 0x7F800000u, 1.0f, x), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  #pragma clang loop unroll(disable)
  for (int it = 0; it < 4; ++it) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  y = v_f32_sel_eq_f32_b(x, 0.0f, (float64)(uint64)0x7F800000u, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7F800000u, 0.0f, y);
  y = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7FC00000u, y);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, y);
}

static inline float64 df2cf_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DF2CF_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 df2cf_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DF2CF_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 df2cf_norm_ss(float128 sums, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 lanes = sums.v1 + sums.v2;
  const float64 first_err = (sums.v1 - lanes) + sums.v2;
  const float64 second_err = (sums.v2 - lanes) + sums.v1;
  const float64 join_err = v_f32_sel_geq_f32_b(sums.v1, sums.v2, first_err, second_err);
  float64 total = (float64)0.0f;
  float64 residual = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int ri = 0; ri < 2; ++ri) {
    const float64 src = (ri == 0) ? lanes : ((lanes - total * (1.0f / 64.0f)) + join_err);
    const float64 red = df2cf_red_add(src, m4, m2, m1);
    if (ri == 0) total = red;
    else residual = red;
  }
  residual = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7F800000u), 0.0f, residual);
  return total + residual;
}

static inline float128 df2cf_expand_group8(tensor kproj,
                                           int5 pos,
                                           uchar256 mask_lo,
                                           uchar256 mask_hi) {
  const bfloat128 d_bf = v_bf16_ld_tnsr_partial_b(pos, kproj, 7, 0);
  const float64 d_f = convert_bfloat128_to_float128(d_bf, SW_LINEAR).v1;
  float64 d_rep = v_f32_mov_dual_group_all_b(d_f, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  d_rep = v_f32_mov_group_b(d_rep, 0xFFFFFFFFu,
                            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            d_rep);
  return (float128){
      v_f32_shuffle_b(d_rep, mask_lo, 0, 0),
      v_f32_shuffle_b(d_rep, mask_hi, 0, 0),
  };
}

void main(tensor x_in,
          tensor kproj,
          tensor base_k,
          tensor residual,
          tensor gamma,
          tensor residual_out,
          tensor norm_out,
          tensor norm_f8,
          tensor norm_sc,
          int side_idx,
          int block_size,
          float epsilon,
          float weight_offset,
          int num_tokens) {
  const int D = DF2CF_DIM(x_in, 0);
  const int num_groups = D >> 4;
  const int base_d1 = DF2CF_DIM(base_k, 1);
  const int base_d2 = DF2CF_DIM(base_k, 2);

  int min_t = s_i32_min(DF2CF_DIM(x_in, 1), DF2CF_DIM(kproj, 1));
  min_t = s_i32_min(min_t, s_i32_min(DF2CF_DIM(residual, 1), DF2CF_DIM(residual_out, 1)));
  min_t = s_i32_min(min_t, DF2CF_DIM(norm_out, 1));
  const int T = (num_tokens > 0) ? num_tokens : min_t;

  int bad = (side_idx != 0 && side_idx != 1);
  bad |= (block_size <= 0);
  bad |= (D <= 0 || (D & 255) != 0 || D > DF2CF_MAX_D);
  bad |= (T < 2 || T > min_t);
  bad |= (!df2cf_is_pos_finite(epsilon) || !df2cf_is_finite(weight_offset));
  bad |= (DF2CF_DIM(kproj, 0) < (num_groups << 2));
  bad |= (DF2CF_DIM(base_k, 0) < D || base_d1 < 2 || base_d1 == 3);
  bad |= (DF2CF_DIM(residual, 0) < D || DF2CF_DIM(gamma, 0) < D);
  bad |= (DF2CF_DIM(residual_out, 0) < D || DF2CF_DIM(norm_out, 0) < D);
  bad |= (DF2CF_DIM(norm_f8, 0) < D || DF2CF_DIM(norm_f8, 1) < (T - 1));
  bad |= (DF2CF_DIM(norm_sc, 0) < (T - 1));
  if (bad) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_start = s_i32_max(beg[0], 0);
  const int t_end   = s_i32_min(end[0], T);
  if (t_start >= t_end) return;

  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4    = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const uint64 dg      = (lid >> 4) & 3u;
  const uchar256 mask_lo = (uchar256)((0x80u | grp_bit | dg) * 0x01010101u);
  const uchar256 mask_hi = (uchar256)((0x80u | grp_bit | (dg + 4u)) * 0x01010101u);

  int b0_d1 = 0, b1_d1 = 1, b_d2 = 0;
  if (base_d1 >= 4) {
    b0_d1 = side_idx << 1;
    b1_d1 = b0_d1 + 1;
  } else if (base_d2 >= 2) {
    b_d2 = side_idx;
  }

  const int tap0_off = (side_idx << 1) * num_groups;
  const int tap1_off = tap0_off + num_groups;
  const int num_tiles = D >> 7;
  const int two_step = (weight_offset == 0.0f) ? 1 : 0;
  const float64 inv_width_v = df2cf_rcp_pos((float64)(float)D);

  const unsigned int bs_u = (unsigned int)block_size;
  const unsigned int ts_u = (unsigned int)t_start;
  int r_in_blk = (int)(ts_u - (ts_u / bs_u) * bs_u);

  #pragma clang loop unroll(disable)
  for (int t = t_start; t < t_end; ++t) {
    const int n_taps = (r_in_blk != 0) ? 2 : 1;
    float128 ss = {(float64)0.0f, (float64)0.0f};

    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int col = tile << 7;
      const int grp_base = tile << 3;
      const int5 pos = {col, t, 0, 0, 0};

      float64 y_lo = (float64)0.0f;
      float64 y_hi = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int tap = 0; tap < n_taps; ++tap) {
        const int bd1 = (tap == 0) ? b0_d1 : b1_d1;
        const int toff = (tap == 0) ? tap0_off : tap1_off;
        const float128 bv = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, bd1, b_d2, 0, 0}, base_k), SW_LINEAR);
        const float128 xv = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, t - tap, 0, 0, 0}, x_in), SW_LINEAR);
        const float128 dv =
            df2cf_expand_group8(kproj, (int5){toff + grp_base, t, 0, 0, 0}, mask_lo, mask_hi);
        const float64 k_lo = bv.v1 + dv.v1;
        const float64 k_hi = bv.v2 + dv.v2;
        if (tap == 0) {
          y_lo = k_lo * xv.v1;
          y_hi = k_hi * xv.v2;
        } else {
          y_lo = v_f32_mac_b(k_lo, xv.v1, y_lo, 0);
          y_hi = v_f32_mac_b(k_hi, xv.v2, y_hi, 0);
        }
      }

      const bfloat128 conv_bf =
          convert_float128_to_bfloat128((float128){y_lo, y_hi}, SW_LINEAR | SW_RHNE);
      const float128 a = v_convert_bf16_to_f32_all_b(conv_bf);
      const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, residual));
      const bfloat128 rounded =
          convert_float128_to_bfloat128((float128){a.v1 + b.v1, a.v2 + b.v2}, SW_RHNE);

      g_df2cf_saved[tile] = rounded;
      v_bf16_st_tnsr(pos, residual_out, rounded, 0);
      ss = v_bf16_mac_acc32_b(rounded, rounded, ss);
    }

    const float64 total_sq = df2cf_norm_ss(ss, m4, m2, m1);
    const float64 inv_rms  = df2cf_rsqrt_safe(total_sq * inv_width_v + epsilon);

    float64 vmax = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int col = tile << 7;
      const float128 val = v_convert_bf16_to_f32_all_b(g_df2cf_saved[tile]);
      const float128 wg =
          v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, gamma));
      float128 nf = {val.v1 * inv_rms, val.v2 * inv_rms};
      if (two_step != 0) {
        nf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(nf, SW_RHNE));
      }
      const bfloat128 out_bf = convert_float128_to_bfloat128(
          (float128){nf.v1 * (wg.v1 + weight_offset), nf.v2 * (wg.v2 + weight_offset)}, SW_RHNE);
      v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, norm_out, out_bf, 0);
      if (t >= 1) {
        g_df2cf_saved[tile] = out_bf;
        const float128 of = v_convert_bf16_to_f32_all_b(out_bf);
        vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(of.v1), v_f32_abs_b(of.v2)));
      }
    }

    if (t >= 1) {
      const int f8_row = t - 1;
      const uint64 rm_u = (uint64)df2cf_red_max(vmax, m4, m2, m1) & 0x7FFFFFFFu;
      const float64 rmax = v_f32_sel_less_u32_b(rm_u, 0x7F800000u, (float64)rm_u, (float64)0.0f);
      const float64 sc   = v_f32_max_b(rmax * (1.0f / 240.0f), 1.0e-12f);
      const float64 isc  = df2cf_rcp_pos(sc);
      v_f32_st_tnsr_partial((int5){f8_row, 0, 0, 0, 0}, norm_sc, sc, 0, 0, 0);

      const int n256 = D >> 8;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < n256; ++p) {
        const float128 a0 = convert_bfloat128_to_float128(g_df2cf_saved[(p << 1) + 0], SW_LINEAR);
        const float128 a1 = convert_bfloat128_to_float128(g_df2cf_saved[(p << 1) + 1], SW_LINEAR);
        const float64 c0 = v_f32_min_b(v_f32_max_b(a0.v1 * isc, -240.0f), 240.0f);
        const float64 c1 = v_f32_min_b(v_f32_max_b(a0.v2 * isc, -240.0f), 240.0f);
        const float64 c2 = v_f32_min_b(v_f32_max_b(a1.v1 * isc, -240.0f), 240.0f);
        const float64 c3 = v_f32_min_b(v_f32_max_b(a1.v2 * isc, -240.0f), 240.0f);
        const bfloat128 b0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
        const bfloat128 b1 = convert_float128_to_bfloat128((float128){c2, c3}, SW_LINEAR | SW_RHNE);
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_u8_st_tnsr((int5){p << 8, f8_row, 0, 0, 0}, norm_f8, (uchar256)mf, 0);
      }
    }

    if (++r_in_blk == block_size) r_in_blk = 0;
  }
}
