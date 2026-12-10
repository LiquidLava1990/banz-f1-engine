// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 32 KiB .text) Gaudi 2 TPC-C Fused Norm /
// HyperConnection -> Dynamic FP8_143 + Zero-Barrier FP8 MME Scale Epilogue Kernel.
//
// Modes (SRF 0 = mode):
//   0 = RMSNorm -> FP8_143 + per-row dynamic scale (block-128 when flags&2; optional
//       residual add x + res -> h_out when flags&1; optional BF16 copy when flags&8;
//       grouped RMSNorm across group_size with single global per-row FP8 scale!).
//       t0=x [W, R], t1=gamma [W], t2=out_f8 [W, R], t3=scales [R] (or [W/128, R]),
//       t4=res [W, R], t5=h_out [W, R], t6=out_bf16 [W, R]. Grid: dim0 = R.
//   1 = 4-stream mHC collapse + RMSNorm -> FP8_143 + per-row dynamic scale.
//       y[r, d] = sum_{j=0..3} pre[j, r] * x[r, j, d] (pre {R, 4} default, {4, R} if flags&4).
//       t0=x [W, 4, R], t1=gamma [W], t2=out_f8 [W, R], t3=scales [R] (or [W/128, R]),
//       t4=pre_t, t6=out_bf16 [W, R]. Grid: dim0 = R.
//   2 = Qwen4 HC post-inject + grouped RMSNorm -> FP8_143 + per-row dynamic scale.
//       h_new[s, d] = h[s, d] + 2*sigmoid(raw_inj[s]*inj_scale) * y[d] -> writes h_out [W, R],
//       caches BF16 in 16 KiB VLM (single-read up to W=8192 = 4x2048!), grouped RMSNorm -> FP8_143!
//       t0=h [W, R], t1=gamma [W], t2=out_f8 [W, R], t3=scales [R] (or [W/128, R]),
//       t4=y [G, R], t5=h_out [W, R], t6=raw_inj [S, R]. Grid: dim0 = R.
//   3 = FP8 MME scale epilogue (per-row / per-tensor / per-col / block-128 K-tile accumulate):
//       Default (flags&16 == 0): out_bf16 = bf16_rhne(in_mme * act_scale[r] * w_scale (+ res)).
//         flags&4: per-col w_scale in t1 [N] FP32 (else scalar f0); flags&1: add res t4;
//         flags&32: in_mme t0 is FP32.
//       Block-128 accumulate (flags&16 != 0):
//         acc_f32[r, c] = (kb==0 ? 0 : acc_f32) + in_mme * act_blk_scale[kb, r] * w_blk_scale[c/128, kb].
//         flags&8: also write final bf16_rhne(acc_f32) to t2.
//       Grid: dim0 = ceil(N / 128), dim1 = R.
//
// Scale contract: row_scale = max(absmax / 240.0f, 1e-12f), Gaudi 2 IEEE FP8_143 (bias=7),
// rounded via SW_LINEAR | SW_RHNE | SW_CLIP_FP. Non-finite lanes sanitized to 0.0f.
//
// Hardware hygiene: .text < 32,768 B, .rodata == 0, meta4 == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 SW_LANE_*, explicit 0 offsets on *_partial, 0 inner-loop spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_fused_norm_hc_f8.c -o banz_fused_norm_hc_f8.o

#include "../common/tpc_math_safe.h"

#define FNH_FP8_MAX     240.0f
#define FNH_INV_FP8_MAX (1.0f / 240.0f)
#define FNH_SCALE_FLOOR 1e-12f
#define FNH_SWAP_GRP                                                                           \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 16 KiB static VLM: stores up to 64 float64 (4096 FP32) or 64 bfloat128 (8192 BF16).
static __local__ float64 g_fnh_vlm[64];

static inline float64 fnh_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 fnh_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, FNH_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 fnh_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, FNH_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

// Fast branchless finite-positive reciprocal (3-step NR, exact match to tpc_rcp_nonneg_f32 for [1e-12, 1e35]).
static inline float64 fnh_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return v_f32_mac_b(y, 1.0f - x * y, y, 0);
}

// Fast branchless finite non-negative rsqrt (4-step NR, exact match to tpc_rsqrt_f32_safe).
static inline float64 fnh_rsqrt_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

// Branchless BF16 partial load (valid in [1..128], explicit 0 offset).
static inline float128 fnh_ld_f32(tensor t, int5 pos, int valid, int64 lane) {
  const bfloat128 raw = v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, SW_L0CS);
  float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
  f.v1 = v_f32_sel_less_i32_b(lane, valid, fnh_san(f.v1), 0.0f);
  f.v2 = v_f32_sel_less_i32_b(lane + 64, valid, fnh_san(f.v2), 0.0f);
  return f;
}

static inline bfloat128 fnh_qhalf(float64 v0, float64 v1, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -FNH_FP8_MAX), FNH_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -FNH_FP8_MAX), FNH_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
}

static inline void fnh_st_bf16(tensor t, int col, int row, int valid, float64 v0, float64 v1) {
  const bfloat128 ob = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr_partial((int5){col, row, 0, 0, 0}, t, ob, (char)(valid - 1), 0, 0);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int num_rows, int group_or_kb, int flags,
          float f0, float f1, float f2) {
  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf = (float64)0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if (mode == 3) {
    // Mode 3: FP8 MME scale epilogue (per-row/per-tensor/per-col OR block-128 K-tile accumulate).
    const int N = (int)get_dim_size(t0, 0);
    const int R_max = (int)get_dim_size(t0, 1);
    const int R = (num_rows > 0) ? s_i32_min(num_rows, R_max) : R_max;
    if ((int)(N <= 0) + (int)(R <= 0)) return;
    const int t_end = s_i32_min(end[0], (N + 127) >> 7);
    const int r_end = s_i32_min(end[1], R);
    const int do_res = flags & 1;
    const int per_col = (flags >> 2) & 1;
    const int emit_bf = (flags >> 3) & 1;
    const int blk128_acc = (flags >> 4) & 1;
    const int in_is_f32 = (flags >> 5) & 1;
    const int kb = group_or_kb;

    #pragma clang loop unroll(disable)
    for (int r = beg[1]; r < r_end; ++r) {
      const float a_sc = (blk128_acc != 0)
                             ? s_f32_ld_g(gen_addr((int5){kb, r, 0, 0, 0}, t3))
                             : s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t3));
      #pragma clang loop unroll(disable)
      for (int kt = beg[0]; kt < t_end; ++kt) {
        const int col = kt << 7;
        const int valid = s_i32_min(128, N - col);
        const char c0 = (char)(s_i32_min(64, valid) - 1);
        const char c1 = (char)(s_i32_max(1, valid - 64) - 1);
        float64 v0, v1;
        if (in_is_f32 != 0) {
          v0 = v_f32_ld_tnsr_partial_b((int5){col, r, 0, 0, 0}, t0, c0, 0, SW_L0CS);
          v1 = (valid > 64) ? v_f32_ld_tnsr_partial_b((int5){col + 64, r, 0, 0, 0}, t0, c1, 0, SW_L0CS) : zf;
        } else {
          const float128 f = fnh_ld_f32(t0, (int5){col, r, 0, 0, 0}, valid, lane);
          v0 = f.v1; v1 = f.v2;
        }
        if (blk128_acc != 0) {
          const float sc = a_sc * s_f32_ld_g(gen_addr((int5){kt, kb, 0, 0, 0}, t1));
          float64 a0 = zf, a1 = zf;
          if (kb > 0) {
            a0 = v_f32_ld_tnsr_partial_b((int5){col, r, 0, 0, 0}, t5, c0, 0, SW_L0CS);
            if (valid > 64) a1 = v_f32_ld_tnsr_partial_b((int5){col + 64, r, 0, 0, 0}, t5, c1, 0, SW_L0CS);
          }
          a0 = v_f32_mac_b(v0, sc, a0, 0);
          a1 = v_f32_mac_b(v1, sc, a1, 0);
          v_f32_st_tnsr_partial((int5){col, r, 0, 0, 0}, t5, a0, c0, 0, 0);
          if (valid > 64) v_f32_st_tnsr_partial((int5){col + 64, r, 0, 0, 0}, t5, a1, c1, 0, 0);
          if (emit_bf != 0) fnh_st_bf16(t2, col, r, valid, a0, a1);
        } else {
          float64 s0 = (float64)(a_sc * f0), s1 = s0;
          if (per_col != 0) {
            s0 = v_f32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, t1, c0, 0, SW_L0CS) * a_sc;
            if (valid > 64) s1 = v_f32_ld_tnsr_partial_b((int5){col + 64, 0, 0, 0, 0}, t1, c1, 0, SW_L0CS) * a_sc;
          }
          v0 = v0 * s0;
          v1 = v1 * s1;
          if (do_res != 0) {
            const float128 rf = fnh_ld_f32(t4, (int5){col, r, 0, 0, 0}, valid, lane);
            v0 = v0 + rf.v1; v1 = v1 + rf.v2;
          }
          fnh_st_bf16(t2, col, r, valid, v0, v1);
        }
      }
    }
    return;
  }

  if ((int)(mode < 0) + (int)(mode > 2)) return;
  const int W = s_i32_min((int)get_dim_size(t0, 0), (int)get_dim_size(t2, 0));
  const int R_in = (mode == 1) ? (int)get_dim_size(t0, 2) : (int)get_dim_size(t0, 1);
  const int R_max = s_i32_min(R_in, (int)get_dim_size(t2, 1));
  const int R = (num_rows > 0) ? s_i32_min(num_rows, R_max) : R_max;
  const int G_raw = (group_or_kb > 0) ? group_or_kb : ((mode == 2) ? (int)get_dim_size(t4, 0) : W);
  const int G = (mode == 1) ? W : G_raw;
  const int bad = (int)(W <= 0) + (int)(W > 8192) + (int)(R <= 0) + (int)(G <= 0) + (int)(G > W) +
                  (int)((int)get_dim_size(t1, 0) < W) + (int)(mode == 1) * (int)((int)get_dim_size(t0, 1) < 4);
  if (bad != 0) return;
  if ((W % G) != 0) return;
  const int S = W / G;
  if ((int)(mode == 2) * ((int)((int)get_dim_size(t5, 0) < W) + (int)((int)get_dim_size(t6, 0) < S))) return;

  const int do_res = (int)(mode == 0) * (flags & 1);
  const int blk128 = (flags >> 1) & 1;
  const int pre_4_r = (flags >> 2) & 1;
  const int emit_bf = (int)(mode != 2) * ((flags >> 3) & 1);
  const int f32_vlm = (W <= 4096) ? 1 : 0;
  const float safe_eps = (f0 > 0.0f) ? f0 : 0.0f;
  const float w_off = f1;
  const float inj_scale = f2;
  // Pure scalar NR reciprocal for 1.0f / G (avoids extra vector tpc_rcp_nonneg_f32 copy).
  float inv_g_s;
  {
    const float gf = (float)G;
    union { float f; int i; } uu;
    uu.f = gf; uu.i = 0x7EF127EA - uu.i;
    float y = uu.f;
    y = y * (2.0f - gf * y);
    y = y * (2.0f - gf * y);
    y = y * (2.0f - gf * y);
    inv_g_s = y;
  }
  const int r_end = s_i32_min(end[0], R);

  #pragma clang loop unroll(disable)
  for (int r = beg[0]; r < r_end; ++r) {
    float64 vmax = zf;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < S; ++s) {
      const int base = s * G;
      float64 ws_v = (float64)1.0f;
      if (mode == 2) {
        const float ri = (float)s_bf16_ld_g(gen_addr((int5){s, r, 0, 0, 0}, t6));
        const float z = ri * inj_scale;
        const float az = (z < 0.0f) ? -z : z;
        const float e = tpc_scalar_exp_f32_safe(-az);
        const float den = 1.0f + e;
        union { float f; int i; } uu;
        uu.f = den; uu.i = 0x7EF127EA - uu.i;
        float y = uu.f;
        y = y * (2.0f - den * y);
        y = y * (2.0f - den * y);
        y = y * (2.0f - den * y);
        ws_v = (float64)(2.0f * ((z >= 0.0f) ? y : (e * y)));
      }

      // Hoist 4-stream mHC scalar pre-mix weights via compact loop (4 loads instead of 4*(W/128)!).
      float mp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (mode == 1) {
        #pragma clang loop unroll(disable)
        for (int st = 0; st < 4; ++st) {
          const int5 pc = (pre_4_r != 0) ? (int5){st, r, 0, 0, 0} : (int5){r, st, 0, 0, 0};
          mp[st] = s_f32_ld_g(gen_addr(pc, t4));
        }
      }

      float64 ss = zf;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < G; d += 128) {
        const int col = base + d;
        const int valid = s_i32_min(128, G - d);
        float128 xf = {zf, zf};
        if (mode == 1) {
          // Rolled 4-stream mHC collapse using hoisted scalar weights (zero HBM stalls per tile!).
          #pragma clang loop unroll(disable)
          for (int st = 0; st < 4; ++st) {
            const float128 a = fnh_ld_f32(t0, (int5){col, st, r, 0, 0}, valid, lane);
            xf.v1 = v_f32_mac_b(a.v1, mp[st], xf.v1, 0);
            xf.v2 = v_f32_mac_b(a.v2, mp[st], xf.v2, 0);
          }
        } else {
          xf = fnh_ld_f32(t0, (int5){col, r, 0, 0, 0}, valid, lane);
          if ((do_res + (int)(mode == 2)) != 0) {
            const float128 yf = fnh_ld_f32(t4, (int5){(mode == 2) ? d : col, r, 0, 0, 0}, valid, lane);
            const bfloat128 hb = convert_float128_to_bfloat128(
                (float128){v_f32_mac_b(yf.v1, ws_v, xf.v1, 0), v_f32_mac_b(yf.v2, ws_v, xf.v2, 0)},
                SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){col, r, 0, 0, 0}, t5, hb, (char)(valid - 1), 0, 0);
            xf = convert_bfloat128_to_float128(hb, SW_LINEAR);
          }
        }
        const int ti = col >> 7;
        if (f32_vlm != 0) {
          g_fnh_vlm[ti * 2]     = xf.v1;
          g_fnh_vlm[ti * 2 + 1] = xf.v2;
        } else {
          g_fnh_vlm[ti] = (float64)convert_float128_to_bfloat128(xf, SW_LINEAR | SW_RHNE);
        }
        ss = v_f32_mac_b(xf.v1, xf.v1, ss, 0);
        ss = v_f32_mac_b(xf.v2, xf.v2, ss, 0);
      }

      const float64 mean_sq = fnh_red_add(ss, m4, m2, m1) * inv_g_s + safe_eps;
      const float64 ir = fnh_san(fnh_rsqrt_pos(mean_sq));

      #pragma clang loop unroll(disable)
      for (int d = 0; d < G; d += 128) {
        const int col = base + d;
        const int valid = s_i32_min(128, G - d);
        const int ti = col >> 7;
        float128 xf;
        if (f32_vlm != 0) { xf.v1 = g_fnh_vlm[ti * 2]; xf.v2 = g_fnh_vlm[ti * 2 + 1]; }
        else              { xf = convert_bfloat128_to_float128((bfloat128)g_fnh_vlm[ti], SW_LINEAR); }
        // Keep gamma L0-cached across rows when B > 24!
        const bfloat128 wraw = v_bf16_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, t1, (char)(valid - 1), 0, 0);
        const float128 wf = convert_bfloat128_to_float128(wraw, SW_LINEAR);
        const float64 n0 = v_f32_sel_less_i32_b(lane, valid, xf.v1 * ir * (wf.v1 + w_off), 0.0f);
        const float64 n1 = v_f32_sel_less_i32_b(lane + 64, valid, xf.v2 * ir * (wf.v2 + w_off), 0.0f);
        if (emit_bf != 0) fnh_st_bf16(t6, col, r, valid, n0, n1);
        const float64 am_tile = v_f32_max_b(v_f32_abs_b(n0), v_f32_abs_b(n1));
        if (f32_vlm != 0) {
          g_fnh_vlm[ti * 2]     = n0;
          g_fnh_vlm[ti * 2 + 1] = n1;
        } else {
          g_fnh_vlm[ti] = (float64)convert_float128_to_bfloat128((float128){n0, n1}, SW_LINEAR | SW_RHNE);
        }
        vmax = v_f32_max_b(vmax, am_tile);
      }
    }

    // Single shared fnh_red_max + tpc_rcp_nonneg_f32 + FP8_143 store site for BOTH per-row & block-128!
    float64 isc = zf;
    // Constant-step chunk index loop (P6-25: eliminates register-stride HW LOOP).
    const int col_sh   = (blk128 != 0) ? 7 : 8;
    const int step     = (blk128 != 0) ? 128 : 256;
    const int n_chunks = (W > 0)
                             ? (int)(((unsigned int)W + (unsigned int)(step - 1)) >>
                                     (unsigned int)col_sh)
                             : 0;
    #pragma clang loop unroll(disable)
    for (int ci = 0; ci < n_chunks; ++ci) {
      const int col = ci << col_sh;
      const int ti = col >> 7;
      const int rem = s_i32_min(step, W - col);
      float128 a, b = {zf, zf};
      if (f32_vlm != 0) {
        a.v1 = g_fnh_vlm[ti * 2]; a.v2 = g_fnh_vlm[ti * 2 + 1];
        if (rem > 128) { b.v1 = g_fnh_vlm[ti * 2 + 2]; b.v2 = g_fnh_vlm[ti * 2 + 3]; }
      } else {
        a = convert_bfloat128_to_float128((bfloat128)g_fnh_vlm[ti], SW_LINEAR);
        if (rem > 128) b = convert_bfloat128_to_float128((bfloat128)g_fnh_vlm[ti + 1], SW_LINEAR);
      }
      if ((blk128 != 0) || (col == 0)) {
        const float64 src_am =
            (blk128 != 0) ? v_f32_max_b(v_f32_abs_b(a.v1), v_f32_abs_b(a.v2)) : vmax;
        const float64 am = fnh_san(fnh_red_max(src_am, m4, m2, m1));
        const float64 sc = v_f32_max_b(am * FNH_INV_FP8_MAX, FNH_SCALE_FLOOR);
        const int5 sc_pos = (blk128 != 0) ? (int5){ti, r, 0, 0, 0} : (int5){r, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(sc_pos, t3, sc, 0, 0, 0);
        isc = fnh_rcp_pos(sc);
      }
      const bfloat128 q0 = fnh_qhalf(a.v1, a.v2, isc);
      const bfloat128 q1 = (rem > 128) ? fnh_qhalf(b.v1, b.v2, isc) : zb;
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      if (rem == 256) v_u8_st_tnsr((int5){col, r, 0, 0, 0}, t2, (uchar256)mf, 0);
      else v_u8_st_tnsr_partial((int5){col, r, 0, 0, 0}, t2, (uchar256)mf, (char)(rem - 1), 0, 0);
    }
  }
}
