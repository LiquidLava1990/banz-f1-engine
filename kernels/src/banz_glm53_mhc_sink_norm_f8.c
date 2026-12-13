// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Wave-7 Fused GLM-5.3 mHC Sinkhorn +
// 4-Stream Collapse + RMSNorm -> Dynamic FP8_143 (+ Optional BF16) Kernel.
//
// Eliminates the back-to-back TPC->TPC barrier between `mhc_sinkhorn_f32.o` (1 TPC when T<=64)
// and `banz_fused_norm_hc_f8.o` mode 1 across all 45 layers x 2 sublayers = 90 barriers/step
// (every B=1 decode, T=8 verify, C=16 batch verify step, and 90 barriers/chunk on prefill!).
//
// Two execution modes (100% 0-ULP FP32/BF16/FP8 bit-exact vs separate kernels):
//   - Parallel mode (`flags & 16 == 0`): Each row r computes its own exact pre[0..3] inline
//     (~0.025 us, zero Sinkhorn dependency!) and runs 4-stream collapse + RMSNorm + FP8 quant,
//     allowing unchanged `mhc_sinkhorn_f32.o` to run concurrently in the SAME barrier group
//     on 1 spare TPC (best for T=2..23 verify where Sinkhorn overlaps collapse+norm!).
//   - Single-launch mode (`flags & 16 != 0`): Row leaders `(r & 63) == 0` additionally run
//     the exact 64-lane Sinkhorn-Knopp for `[r, min(R, r+64))`, writing pre_t, post_t, and
//     comb_t directly (eliminates BOTH 90 barriers AND 90 TPC launches/step; parallelizes
//     Sinkhorn across ceil(R/64) TPCs for large batch / prefill!).
//
// Tensors (12 tensors, t0..t11):
//   t0  x          BF16 [W, 4, R]        4-stream residual stream (vh_stream, 1 <= W <= 4096)
//   t1  gamma      BF16 [W]              RMSNorm weight (input_ln / post_ln)
//   t2  mixes_t    FP32 [R, 24]          MME fn @ x^T output (strided dim1=T_buck ok)
//   t3  ms         FP32 [R]              per-token mean square (vmhc_ms)
//   t4  scale      FP32 [3]              (pre_scale, post_scale, res_scale)
//   t5  base       FP32 [24]             (pre_bias[4], post_bias[4], res_bias[16])
//   t6  out_f8     U8   [W, R]           quantized FP8_143 output (bias=7, max=240.0)
//   t7  out_scales FP32 [R] or [W/128,R] per-row (default) or block-128 (flags & 2)
//   t8  out_bf16   BF16 [W, R]           optional normalized BF16 (when flags & 8, else dummy)
//   t9  pre_t      FP32 [R, 4]           optional pre weights (when flags & (16|32), strided ok)
//   t10 post_t     FP32 [R, 4]           optional post weights (when flags & 16, strided ok)
//   t11 comb_t     FP32 [R, 16]          optional 4x4 doubly-stochastic mix (flags & 16, strided ok)
//
// SRFs (9 scalar arguments):
//   0: num_rows        (int)   rows R to process (if 0, inferred from min tensor dim)
//   1: flags           (int)   bit1=blk128(2), bit3=emit_bf16(8), bit4=emit_sinkhorn(16),
//                              bit5=emit_pre_only(32). Other bits fail closed.
//   2: sinkhorn_iters  (int)   Sinkhorn iterations (e.g. 20; required >= 0 when flags & 16)
//   3: rms_eps         (float) RMSNorm epsilon (finite, >= 0)
//   4: w_off           (float) RMSNorm weight offset (0.0f plain, 1.0f for 1+gamma)
//   5: hc_rms_eps      (float) mHC rsqrt(ms + hc_rms_eps) epsilon (finite, >= 0)
//   6: hc_pre_eps      (float) mHC pre floor & row-softmax entry floor (finite, >= 0)
//   7: hc_sinkhorn_eps (float) mHC Sinkhorn denominator epsilon (finite, >= 0)
//   8: post_mult       (float) mHC post multiplier (e.g. 2.0f)
//
// Grid: {R, 1, 1}, box {ceil(R / 24), 1, 1} (full [0, R) coverage required when flags & 16).
// VLM: 64 * 256 B = 16 KiB static VLM (full FP32 cache for W <= 4096; safe with small_vlm=0/1).
// Hardware hygiene: .text < 24,576 B, .rodata == 0, meta[4] == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 SW_LANE_*, explicit 0 offsets on *_partial, 0 VRF spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_glm53_mhc_sink_norm_f8.c -o banz_glm53_mhc_sink_norm_f8.o

#include "../common/tpc_math_safe.h"

#define MSNF_FLAG_BLK128        (1 << 1)
#define MSNF_FLAG_EMIT_BF16     (1 << 3)
#define MSNF_FLAG_EMIT_SINKHORN (1 << 4)
#define MSNF_FLAG_EMIT_PRE_ONLY (1 << 5)
#define MSNF_FLAG_MASK                                                                         \
  (MSNF_FLAG_BLK128 | MSNF_FLAG_EMIT_BF16 | MSNF_FLAG_EMIT_SINKHORN | MSNF_FLAG_EMIT_PRE_ONLY)

#define MSNF_FP8_MAX     240.0f
#define MSNF_INV_FP8_MAX (1.0f / 240.0f)
#define MSNF_SCALE_FLOOR 1e-12f
#define MSNF_SWAP_GRP                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 16 KiB static VLM: stores up to 64 float64 (4096 FP32 elements) or Sinkhorn tile scratch.
static __local__ float64 g_msnf_vlm[64];

// Returns non-zero iff x is negative, +-Inf, or NaN (accepts +0.0f, -0.0f, finite x > 0).
static inline int msnf_bad_nonneg(float x) {
  union {
    float f;
    unsigned int u;
  } uu;
  uu.f = x;
  return (int)(uu.u >= 0x7F800000u) * (int)(uu.u != 0x80000000u);
}

static inline float64 msnf_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 msnf_red(float64 x, uchar256 m4, uchar256 m2, uchar256 m1, int is_max) {
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, MSNF_SWAP_GRP, 0);
  x = (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
  p = v_f32_shuffle_b(x, m4, 0, 0);
  x = (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
  p = v_f32_shuffle_b(x, m2, 0, 0);
  x = (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
  p = v_f32_shuffle_b(x, m1, 0, 0);
  return (is_max != 0) ? v_f32_max_b(x, p) : (x + p);
}

// Rolled 3-step NR reciprocal (matches mhc_sinkhorn_f32.c & banz_fused_norm_hc_f8.c 0-ULP).
static inline float64 msnf_rcp_pos(float64 x) {
  const float64 one = (float64)1.0f;
  const float64 s = v_f32_sel_grt_f32_b(x, 0.0f, x, one);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, one - s * y, y, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

// Rolled 4-step NR rsqrt (matches tpc_rsqrt_f32_safe & fnh_rsqrt_pos 0-ULP).
static inline float64 msnf_rsqrt_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

// Exact non-positive exp matching TPC_EXP_NEG_F32_QUAD 0-ULP bit-for-bit.
static inline float64 msnf_exp_neg_f32(float64 in) {
  const uint64 xabs = (uint64)in & 0x7FFFFFFFu;
  const float64 xc = v_f32_max_b(in, -87.33654022f);
  int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  ni = v_i32_shl_b(ni, 23);
  const float64 s = r * r;
  const float64 f = s * s;
  const float64 a = v_f32_mac_b(s, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  float64 b = v_f32_mac_b(s, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  b = v_f32_mac_b(f, a, b, 0);
  const float64 out = v_f32_sel_less_f32_b(in, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)b, ni));
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, in, out);
}

static inline bfloat128 msnf_qhalf(float64 v0, float64 v1, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -MSNF_FP8_MAX), MSNF_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -MSNF_FP8_MAX), MSNF_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
}

// Unified mHC weight generator (SINGLE exp_neg, SINGLE rcp, SINGLE rsqrt inside!):
//   - full_tile == 1: exact 64-lane Sinkhorn for [t, min(tokens, t+64)), writes pre_t/post_t/comb_t.
//   - full_tile == 0: exact inline pre[0..3] broadcast across all 64 lanes for single row t
//                     (stored into g_msnf_vlm[0..3]); optionally writes pre_t[t, 0..3].
static inline void msnf_mhc_weights(int t,
                                    int tokens,
                                    int full_tile,
                                    int emit_pre_only,
                                    tensor mixes_t,
                                    tensor ms,
                                    tensor scale,
                                    tensor base,
                                    tensor pre_t,
                                    tensor post_t,
                                    tensor comb_t,
                                    float hc_rms_eps,
                                    float hc_pre_eps,
                                    float hc_sinkhorn_eps,
                                    float post_mult,
                                    int sinkhorn_iters) {
  const char count = (full_tile != 0) ? (char)(s_i32_min(64, tokens - t) - 1) : (char)0;
  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = (full_tile != 0) ? s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale)) : s0;
  const float s2 = (full_tile != 0) ? s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale)) : s0;
  const float64 ms_v = (full_tile != 0)
                           ? v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0, 0)
                           : (float64)s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, ms));
  const float64 inv = msnf_rsqrt_pos(ms_v + hc_rms_eps);

  const int n_rows = (full_tile != 0) ? 24 : 4;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n_rows; ++i) {
    const float sc = (i < 4) ? s0 : ((i < 8) ? s1 : s2);
    const float bi = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, base));
    const float64 mv = (full_tile != 0)
                           ? v_f32_ld_tnsr_partial_b((int5){t, i, 0, 0, 0}, mixes_t, count, 0, 0)
                           : (float64)s_f32_ld_g(gen_addr((int5){t, i, 0, 0, 0}, mixes_t));
    g_msnf_vlm[i] = (mv * inv) * sc + bi;
  }

  const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
  float64 mg = g_msnf_vlm[8];
  if (full_tile != 0) {
    #pragma clang loop unroll(disable)
    for (int rw = 0; rw < 4; ++rw) {
      const int rb = 8 + (rw << 2);
      const float64 mr = v_f32_max_b(
          v_f32_max_b(g_msnf_vlm[rb + 0], g_msnf_vlm[rb + 1]),
          v_f32_max_b(g_msnf_vlm[rb + 2], g_msnf_vlm[rb + 3]));
      g_msnf_vlm[24 + rw] = mr;
      mg = (rw == 0) ? mr : v_f32_max_b(mg, mr);
    }
  }

  // Single shared msnf_exp_neg_f32 site for pre (0..3), post (4..7), and 4x4 comb (8..23)!
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n_rows; ++i) {
    const float64 raw = g_msnf_vlm[i];
    const uint64 xabs = (uint64)raw & 0x7FFFFFFFu;
    const int mr_idx = (i >= 8) ? (24 + ((i - 8) >> 2)) : 24;
    const float64 mr = (use_entry_floor != 0) ? g_msnf_vlm[mr_idx] : mg;
    const float64 arg = (i < 8) ? -(float64)xabs : (raw - mr);
    const float64 ev = msnf_exp_neg_f32(arg);
    if (i < 8) {
      g_msnf_vlm[28 + i] = raw; // preserve original sign & NaN payload for sigmoid finalize
    }
    g_msnf_vlm[i] = ev;
  }

  // Single shared msnf_rcp_pos site:
  //   pass -2: sigmoid denom 1+e for i = 0..n_sig-1 (n_sig = 8 full_tile, 4 inline)
  //   pass -1: (full_tile && use_entry_floor) row softmax + hc_pre_eps
  //   pass 0..2*sinkhorn_iters-1: (full_tile) Sinkhorn row (even) / col (odd) normalization
  const int n_sig = (full_tile != 0) ? 8 : 4;
  const int p_end = (full_tile != 0) ? (sinkhorn_iters << 1) : -1;
  #pragma clang loop unroll(disable)
  for (int pass = -2; pass < p_end; ++pass) {
    if (pass == -1 && (full_tile == 0 || use_entry_floor == 0)) continue;
    if (pass == 0 && use_entry_floor != 0) continue;
    const int is_sig = (pass == -2) ? 1 : 0;
    const int is_flr = (pass == -1) ? 1 : 0;
    const int is_col = (pass > 0 && ((pass & 1) != 0)) ? 1 : 0;
    const int rs = (is_col != 0) ? 1 : 4;
    const int cs = (is_col != 0) ? 4 : 1;
    const int cnt_j = (is_sig != 0) ? n_sig : 4;
    const float64 veps = (is_flr != 0) ? (float64)0.0f : (float64)hc_sinkhorn_eps;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < cnt_j; ++j) {
      const int jb = (is_sig != 0) ? 8 : (8 + j * rs);
      const float64 ev = g_msnf_vlm[j];
      const float64 c_lo = g_msnf_vlm[jb + 0 * cs] + g_msnf_vlm[jb + 1 * cs];
      const float64 c_hi = g_msnf_vlm[jb + 2 * cs] + g_msnf_vlm[jb + 3 * cs];
      const float64 denom = (is_sig != 0) ? ((float64)1.0f + ev) : ((c_lo + c_hi) + veps);
      const float64 r = msnf_rcp_pos(denom);
      if (is_sig != 0) {
        const float64 raw = g_msnf_vlm[28 + j];
        const uint64 xabs = (uint64)raw & 0x7FFFFFFFu;
        const float64 sg = v_f32_sel_grt_u32_b(
            xabs, 0x7F800000u, raw, v_f32_sel_geq_f32_b(raw, 0.0f, r, ev * r));
        if (j < 4) {
          const float64 pv = sg + hc_pre_eps;
          g_msnf_vlm[j] = pv;
          if (full_tile != 0 || emit_pre_only != 0) {
            v_f32_st_tnsr_partial((int5){t, j, 0, 0, 0}, pre_t, pv, count, 0, 0);
          }
        } else {
          v_f32_st_tnsr_partial((int5){t, j - 4, 0, 0, 0}, post_t, post_mult * sg, count, 0, 0);
        }
      } else {
        const float64 add_f = (is_flr != 0) ? (float64)hc_pre_eps : (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int q = 0; q < 4; ++q) {
          g_msnf_vlm[jb + q * cs] = g_msnf_vlm[jb + q * cs] * r + add_f;
        }
      }
    }
  }

  if (full_tile != 0) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; ++i) {
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, comb_t, g_msnf_vlm[8 + i], count, 0, 0);
    }
  }
}

void main(tensor x,
          tensor gamma,
          tensor mixes_t,
          tensor ms,
          tensor scale,
          tensor base,
          tensor out_f8,
          tensor out_scales,
          tensor out_bf16,
          tensor pre_t,
          tensor post_t,
          tensor comb_t,
          int num_rows,
          int flags,
          int sinkhorn_iters,
          float rms_eps,
          float w_off,
          float hc_rms_eps,
          float hc_pre_eps,
          float hc_sinkhorn_eps,
          float post_mult) {
  if ((flags & ~MSNF_FLAG_MASK) != 0) return;
  const int blk128    = ((flags & MSNF_FLAG_BLK128) != 0) ? 1 : 0;
  const int emit_bf   = ((flags & MSNF_FLAG_EMIT_BF16) != 0) ? 1 : 0;
  const int emit_sink = ((flags & MSNF_FLAG_EMIT_SINKHORN) != 0) ? 1 : 0;
  const int emit_pre  = ((flags & MSNF_FLAG_EMIT_PRE_ONLY) != 0) ? 1 : 0;

  const int W_x = (int)get_dim_size(x, 0);
  const int W_o = (int)get_dim_size(out_f8, 0);
  const int W   = s_i32_min(W_x, W_o);
  const int R_cap = s_i32_min(
      s_i32_min((int)get_dim_size(x, 2), (int)get_dim_size(out_f8, 1)),
      s_i32_min((int)get_dim_size(ms, 0), (int)get_dim_size(mixes_t, 0)));
  const int R = (num_rows > 0) ? num_rows : R_cap;
  const int n_b128 = (W > 0) ? (int)(((unsigned int)W + 127u) >> 7) : 0;

  const int bad = (int)(num_rows < 0) + (int)(W <= 0) + (int)(W > 4096) +
                  (int)(W_x != W_o) + (int)(R <= 0) + (int)(R > R_cap) +
                  (int)((int)get_dim_size(x, 1) < 4) +
                  (int)((int)get_dim_size(gamma, 0) < W) +
                  (int)((int)get_dim_size(mixes_t, 1) < ((emit_sink != 0) ? 24 : 4)) +
                  (int)((int)get_dim_size(scale, 0) < ((emit_sink != 0) ? 3 : 1)) +
                  (int)((int)get_dim_size(base, 0) < ((emit_sink != 0) ? 24 : 4)) +
                  msnf_bad_nonneg(rms_eps) + msnf_bad_nonneg(hc_rms_eps) +
                  msnf_bad_nonneg(hc_pre_eps) + msnf_bad_nonneg(hc_sinkhorn_eps) +
                  ((blk128 != 0)
                       ? ((int)((int)get_dim_size(out_scales, 0) < n_b128) +
                          (int)((int)get_dim_size(out_scales, 1) < R))
                       : (int)((int)get_dim_size(out_scales, 0) < R)) +
                  emit_bf * ((int)((int)get_dim_size(out_bf16, 0) < W) +
                             (int)((int)get_dim_size(out_bf16, 1) < R)) +
                  emit_sink * ((int)(sinkhorn_iters < 0) +
                               (int)(sinkhorn_iters > 0x3FFFFFFF) +
                               (int)((int)get_dim_size(post_t, 0) < R) +
                               (int)((int)get_dim_size(post_t, 1) < 4) +
                               (int)((int)get_dim_size(comb_t, 0) < R) +
                               (int)((int)get_dim_size(comb_t, 1) < 16)) +
                  (int)((emit_sink + emit_pre) != 0) *
                      ((int)((int)get_dim_size(pre_t, 0) < R) +
                       (int)((int)get_dim_size(pre_t, 1) < 4));
  if (bad != 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = s_i32_max(beg[0], 0);
  const int r_end = s_i32_min(end[0], R);
  if (r_beg >= r_end) return;

  // Explicit intra-group shuffle masks matching P6-09 hygiene (grp_bit = (lid & 8) << 2).
  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 gbit = (lid & 8u) << 2u;
  const uint64 l8 = lid & 7u;
  const uchar256 m4 = (uchar256)((0x80u | gbit | (l8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gbit | (l8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gbit | (l8 ^ 1u)) * 0x01010101u);

  const float64 zf = (float64)0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;
  const int col_sh = (blk128 != 0) ? 7 : 8;
  const int step = (blk128 != 0) ? 128 : 256;
  const int n_chunks = (int)(((unsigned int)W + (unsigned int)(step - 1)) >> (unsigned int)col_sh);

  // Pure scalar 3-step NR reciprocal for 1.0f / W (matches banz_fused_norm_hc_f8.c 0-ULP).
  float inv_w_s;
  {
    const float wf = (float)W;
    union {
      float f;
      int i;
    } uu;
    uu.f = wf;
    uu.i = 0x7EF127EA - uu.i;
    float y = uu.f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 3; ++k) y = y * (2.0f - wf * y);
    inv_w_s = y;
  }

  // Single call site for msnf_mhc_weights (runs full 64-tok Sinkhorn on (r&63)==0, then inline pre[0..3]).
  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    const int do_tile = (int)(emit_sink != 0) * (int)((r & 63) == 0);
    #pragma clang loop unroll(disable)
    for (int stage = (do_tile != 0) ? 0 : 1; stage < 2; ++stage) {
      msnf_mhc_weights(r, R, (stage == 0) ? 1 : 0, (emit_pre != 0 && emit_sink == 0) ? 1 : 0,
                       mixes_t, ms, scale, base, pre_t, post_t, comb_t,
                       hc_rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters);
    }
    const float64 mp0 = g_msnf_vlm[0];
    const float64 mp1 = g_msnf_vlm[1];
    const float64 mp2 = g_msnf_vlm[2];
    const float64 mp3 = g_msnf_vlm[3];

    // Pass 1: Rolled 4-stream collapse + sum-of-squares (full FP32 VLM cache for W <= 4096).
    float64 ss = zf;
    #pragma clang loop unroll(disable)
    for (int d = 0; d < W; d += 128) {
      const int valid = s_i32_min(128, W - d);
      const char cnt = (char)(valid - 1);
      float64 xv0 = zf, xv1 = zf;
      // Expose independent stream addresses without reassociating the FP32 MACs.
#define MSNF_ACC_STREAM(ST, WEIGHT) do { \
        const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){d, ST, r, 0, 0}, x, cnt, 0, SW_L0CS); \
        const float128 af = convert_bfloat128_to_float128(raw, SW_LINEAR); \
        const float64 a0 = v_f32_sel_less_i32_b(lane, valid, msnf_san(af.v1), 0.0f); \
        const float64 a1 = v_f32_sel_less_i32_b(lane + 64, valid, msnf_san(af.v2), 0.0f); \
        xv0 = v_f32_mac_b(a0, WEIGHT, xv0, 0); \
        xv1 = v_f32_mac_b(a1, WEIGHT, xv1, 0); \
      } while (0)
#ifdef BANZ_MHC_UNROLL_STREAMS
      MSNF_ACC_STREAM(0, mp0);
      MSNF_ACC_STREAM(1, mp1);
      MSNF_ACC_STREAM(2, mp2);
      MSNF_ACC_STREAM(3, mp3);
#else
      #pragma clang loop unroll(disable)
      for (int st = 0; st < 4; ++st) {
        const float64 wv = (st == 0) ? mp0 : ((st == 1) ? mp1 : ((st == 2) ? mp2 : mp3));
        MSNF_ACC_STREAM(st, wv);
      }
#endif
#undef MSNF_ACC_STREAM
      const int ti = d >> 6;
      g_msnf_vlm[ti]     = xv0;
      g_msnf_vlm[ti + 1] = xv1;
      ss = v_f32_mac_b(xv0, xv0, ss, 0);
      ss = v_f32_mac_b(xv1, xv1, ss, 0);
    }

    const float64 mean_sq = msnf_red(ss, m4, m2, m1, 0) * inv_w_s + rms_eps;
    const float64 ir = msnf_san(msnf_rsqrt_pos(mean_sq));

    // Pass 2: RMSNorm * (gamma + w_off) + optional BF16 write + running row absmax.
    float64 vmax = zf;
    #pragma clang loop unroll(disable)
    for (int d = 0; d < W; d += 128) {
      const int valid = s_i32_min(128, W - d);
      const char cnt = (char)(valid - 1);
      const int ti = d >> 6;
      const bfloat128 wraw = v_bf16_ld_tnsr_partial_b((int5){d, 0, 0, 0, 0}, gamma, cnt, 0, 0);
      const float128 wf = convert_bfloat128_to_float128(wraw, SW_LINEAR);
      const float64 n0 = v_f32_sel_less_i32_b(lane, valid, g_msnf_vlm[ti] * ir * (wf.v1 + w_off), 0.0f);
      const float64 n1 = v_f32_sel_less_i32_b(lane + 64, valid, g_msnf_vlm[ti + 1] * ir * (wf.v2 + w_off), 0.0f);
      if (emit_bf != 0) {
        v_bf16_st_tnsr_partial((int5){d, r, 0, 0, 0}, out_bf16,
            convert_float128_to_bfloat128((float128){n0, n1}, SW_LINEAR | SW_RHNE), cnt, 0, 0);
      }
      g_msnf_vlm[ti]     = n0;
      g_msnf_vlm[ti + 1] = n1;
      vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(n0), v_f32_abs_b(n1)));
    }

    // Pass 3: Per-row or block-128 dynamic FP8_143 quantize & store (0-ULP match to banz_fused_norm_hc_f8.c).
    float64 isc = zf;
    #pragma clang loop unroll(disable)
    for (int ci = 0; ci < n_chunks; ++ci) {
      const int col = ci << col_sh;
      const int ti = col >> 6;
      const int rem = s_i32_min(step, W - col);
      if ((blk128 != 0) || (col == 0)) {
        const float64 src_am =
            (blk128 != 0) ? v_f32_max_b(v_f32_abs_b(g_msnf_vlm[ti]), v_f32_abs_b(g_msnf_vlm[ti + 1]))
                          : vmax;
        const float64 am = msnf_san(msnf_red(src_am, m4, m2, m1, 1));
        const float64 sc = v_f32_max_b(am * MSNF_INV_FP8_MAX, MSNF_SCALE_FLOOR);
        const int5 sc_pos = (blk128 != 0) ? (int5){col >> 7, r, 0, 0, 0} : (int5){r, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(sc_pos, out_scales, sc, 0, 0, 0);
        // sc >= MSNF_SCALE_FLOOR (1e-12f) is strictly positive and finite (matches fnh_rcp_pos 0-ULP).
        float64 ry = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)sc);
        #pragma clang loop unroll(disable)
        for (int rk = 0; rk < 3; ++rk) ry = v_f32_mac_b(ry, (float64)1.0f - sc * ry, ry, 0);
        isc = ry;
      }
      bfloat128 q0 = zb, q1 = zb;
      const int nh = (rem > 128) ? 2 : 1;
      #pragma clang loop unroll(disable)
      for (int h = 0; h < nh; ++h) {
        const bfloat128 qh = msnf_qhalf(g_msnf_vlm[ti + (h << 1)], g_msnf_vlm[ti + (h << 1) + 1], isc);
        if (h == 0) q0 = qh;
        else        q1 = qh;
      }
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      if (rem == 256) {
        v_u8_st_tnsr((int5){col, r, 0, 0, 0}, out_f8, (uchar256)mf, 0);
      } else {
        v_u8_st_tnsr_partial((int5){col, r, 0, 0, 0}, out_f8, (uchar256)mf, (char)(rem - 1), 0, 0);
      }
    }
  }
}
