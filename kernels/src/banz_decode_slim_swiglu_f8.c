// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Decode-Only Fused SwiGLU /
// RMSNorm -> Dynamic Per-Row Native Gaudi 2 FP8_143 Quantization + Optional
// In-Place BF16 Residual-Add Epilogue Kernel (`banz_decode_slim_swiglu_f8.c`).
//
// Drop-in ABI replacement for `banz_swiglu_f8quant_bf16.c` (63,200 B .text) under
// `decode_compact_elfs=on` for decode widths `width <= 4096` (covers Qwen4-35B-A3B
// `I=512, H=2048` and GLM-5.3-Flash TP4 `I=512, H=4096, I_dense=2048/3072`, `B=1..32`,
// including routed MoE row counts `R = B * top_k`). Cuts L1 I-cache footprint by > 2.6x
// by removing the `width > 4096` 2-pass streaming copies and sharing a single VLM
// absmax + scale + FP8_143 store epilogue across modes 0, 1, and 2.
//
// Exact ABI parity with `banz_swiglu_f8quant_bf16.c`:
//   Tensor 0 (t_in):     BF16   [2*W, R, (B)] (mode 0) | [W, R, (B)] (modes 1, 2, 3)
//   Tensor 1 (t_weight): BF16   [W] (mode 1) | [W, R, (B)] in-place RMW residual (mode 3)
//                               dummy >= 1 elem (modes 0, 2)
//   Tensor 2 (t_out_f8): U8/FP8 [W, R, (B)] native Gaudi 2 fp8_143 (modes 0, 1, 2)
//                               dummy >= 1 elem (mode 3)
//   Tensor 3 (t_scales): FP32   [R, (B)] per-row dequant scale (modes 0, 1, 2)
//                               optional per-row multiplier when param1 > 0.0f (mode 3)
//
//   SRF 0 (mode):        int    0 = SwiGLU -> FP8_143 + per-row FP32 scale
//                               1 = RMSNorm -> FP8_143 + per-row FP32 scale
//                               2 = QuantOnly BF16 -> FP8_143 + per-row FP32 scale
//                               3 = Optional in-place RMW BF16 residual-add epilogue:
//                                   t_weight[c, r, b] = bf16_rhne(t_weight[c, r, b] +
//                                                                 scale_r * t_in[c, r, b])
//   SRF 1 (param0):      float  mode 0: limit (>0 clamps g<=limit, u in [-limit,limit];
//                                       0.0f Qwen4 unclamped, 10.0f GLM-5.3)
//                               mode 1: eps (clamped to safe_eps >= 1e-30f; NaN -> 1e-30f)
//                               mode 3: base_alpha (0.0f or NaN defaults to 1.0f)
//   SRF 2 (param1):      float  mode 0: alpha (<=0 or NaN defaults to 1.0f)
//                               mode 1: weight_offset (0.0f GLM-5.3, 1.0f Qwen4 Gemma)
//                               mode 3: >0.0f multiplies base_alpha by t_scales[r, b]
//   SRF 3 (param2):      float  mode 0: up_bias (0.0f standard, 1.0f SwiGLUOAI)
//   SRF 4 (num_rows):    int    <=0 uses tensor dim1; >0 clamped to min dim1
//
// Scale contract:
//   row_scale = max(absmax / 240.0f, 1e-12f), quantized via SW_LINEAR | SW_RHNE | SW_CLIP_FP.
//   Non-finite lanes (NaN / +-Inf) are sanitized to 0.0f before reductions and conversion.
//   Zero rows emit exact row_scale = 1e-12f and 0x00 FP8 bytes.
//
// Gaudi 2 Silicon & Opus Audit Guarantees:
//   - `.text` < 24,576 B (24 KiB L1 I-cache sweet spot); `.rodata == 0 B`.
//   - `.tpc_metadata[4] == 0x00` (ZERO SFU LUTs; pure-VPU `tpc_math_safe.h` only).
//   - 16 KiB static VLM (`g_row_buf[64]`); caller MUST set `small_vlm = 0`.
//   - ZERO `SW_L0CS` on any store; ZERO `SW_LANE_*`; ZERO allocator spills.
//   - Explicit `0` element offset on all `*_partial` loads and stores.
//   - Compile-time constant loop strides only (no variable-stride `LOOP` increments).
//   - Widths `> 4096` (modes 0, 1, 2) return safely without OOB access; host MUST route
//     `width > 4096` to full `banz_swiglu_f8quant_bf16.o`.
//
// Host Precondition Asserts (see also `banz_validate_slim_swiglu_f8` below):
//   1. Set `small_vlm = 0` on the Direct-SCAL TPC descriptor.
//   2. Modes 0, 1, 2: `1 <= width <= 4096`, `R >= 1`, `B >= 1` (`t_out_f8` UINT8/FP8_143).
//      Mode 0: `t_in.dim0 >= 2 * width`, `t_in.dim1 >= R`.
//      Mode 1: `t_in.dim0 >= width`, `t_in.dim1 >= R`, `t_weight.dim0 >= width`.
//      Mode 2: `t_in.dim0 >= width`, `t_in.dim1 >= R`.
//      `t_scales` FP32 with `dim0 >= R` (and `dim1 >= B` when `B > 1`).
//   3. Mode 3: `width >= 1`, `t_weight` BF16 `[>=width, >=R, (>=B)]` disjoint across TPC rows
//      (require `width % 128 == 0` or `l0cd = 1` when multiple TPCs update adjacent rows).
//      When `param1 > 0.0f`, `t_scales` FP32 `[>=R, (>=B)]`.
//   4. Grid: `dim0 = R`, `dim1 = B` (1 for 2D tensors).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -I/workspace/kernels/src -I/workspace/kernels/common -c banz_decode_slim_swiglu_f8.c

#if !defined(BANZ_HOST_VALIDATOR)

#include "../common/tpc_math_safe.h"

#define SSW_FP8_MAX     240.0f
#define SSW_INV_FP8_MAX (1.0f / 240.0f)
#define SSW_SCALE_FLOOR 1.0e-12f
#define SSW_EPS_FLOOR   1.0e-30f
#define SSW_VLM_MAX_W   4096
#define SSW_VLM_VECS    (SSW_VLM_MAX_W / 64)

#define SSW_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 16 KiB per-TPC static VLM cache for single-read SwiGLU, RMSNorm, and QuantOnly.
static __local__ float64 g_row_buf[SSW_VLM_VECS];

static inline float64 ssw_san_f32(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float128 ssw_mask_eo_128(float128 f, int valid, uint64 ev, uint64 od) {
  const unsigned int vlim = (unsigned int)valid;
  f.v1 = v_f32_sel_less_u32_b(ev, vlim, f.v1, (float64)0.0f);
  f.v2 = v_f32_sel_less_u32_b(od, vlim, f.v2, (float64)0.0f);
  return f;
}

static inline float64 ssw_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, SSW_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 ssw_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, SSW_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

// Compact branchless positive-finite 3-step NR reciprocal (<= 1 ULP on [1e-12, 1e35], 0 LUTs).
static inline float64 ssw_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return v_f32_mac_b(y, 1.0f - x * y, y, 0);
}

// Compact pure-VPU finite-input sigmoid using Cody-Waite exp(-|x|) and 3-step NR rcp (0 LUTs).
static inline float64 ssw_sigmoid_f32(float64 x) {
  const float64 ax = (float64)((uint64)x & 0x7FFFFFFFu);
  const float64 xc = v_f32_max_b(-ax, -87.33654022f);
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  const float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r2 * r2, q0, q1, 0);
  const float64 e = v_f32_sel_less_f32_b(
      -ax, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23)));
  const float64 inv = ssw_rcp_pos(1.0f + e);
  return v_f32_sel_geq_f32_b(x, 0.0f, inv, e * inv);
}

// Compact pure-VPU finite non-negative 4-step NR rsqrt (matches tpc_rsqrt_f32_safe, 0 LUTs).
static inline float64 ssw_rsqrt_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return ssw_san_f32(v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f));
}

static inline float ssw_scalar_rcp_pos(float x) {
  union {
    float f;
    int i;
  } u;
  u.f = x;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  y = y * (2.0f - x * y);
  y = y * (2.0f - x * y);
  return y * (2.0f - x * y);
}

static inline float128 ssw_ld_bf16_eo(tensor t, int col, int row, int b, int valid,
                                      uint64 ev, uint64 od) {
  const bfloat128 raw =
      v_bf16_ld_tnsr_partial_b((int5){col, row, b, 0, 0}, t, (char)(valid - 1), 0, 0);
  float128 f = v_convert_bf16_to_f32_all_b(raw);
  f.v1 = ssw_san_f32(f.v1);
  f.v2 = ssw_san_f32(f.v2);
  return ssw_mask_eo_128(f, valid, ev, od);
}

static inline bfloat128 ssw_scale_clamp_eo(float64 v_ev, float64 v_od, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v_ev * isc, -SSW_FP8_MAX), SSW_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v_od * isc, -SSW_FP8_MAX), SSW_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
}

void main(tensor t_in,
          tensor t_weight,
          tensor t_out_f8,
          tensor t_scales,
          int mode,
          float param0,
          float param1,
          float param2,
          int num_rows) {
  if ((int)(mode < 0) + (int)(mode > 3)) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 ev = lid << 1u;
  const uint64 od = ev + 1u;
  const int in_w = (int)get_dim_size(t_in, 0);
  const int in_r = (int)get_dim_size(t_in, 1);
  const int sc_r = (int)get_dim_size(t_scales, 0);

  // Unified branchless validation for all 4 modes (minimizes jmpr delay slots).
  const int is_m3 = (mode == 3) ? 1 : 0;
  const int use_m3_sc = (is_m3 && (param1 > 0.0f)) ? 1 : 0;
  const int width = is_m3 ? in_w : (int)get_dim_size(t_out_f8, 0);
  const int aux_r = is_m3 ? (int)get_dim_size(t_weight, 1) : (int)get_dim_size(t_out_f8, 1);
  int rows = s_i32_min(in_r, aux_r);
  if ((!is_m3) + use_m3_sc) rows = s_i32_min(rows, sc_r);
  if (num_rows > 0) rows = s_i32_min(rows, num_rows);

  const int req_in_w = (mode == 0) ? (width << 1) : width;
  const int bad =
      (int)(width <= 0) +
      (int)(!is_m3) * (int)(width > SSW_VLM_MAX_W) +
      (int)(rows <= 0) +
      (int)(in_w < req_in_w) +
      (int)((mode == 1) + is_m3) * (int)((int)get_dim_size(t_weight, 0) < width);
  if (bad != 0) return;

  const int r_b = s_i32_max(beg[0], 0);
  const int r_e = s_i32_min(end[0], rows);
  const int dim2_ref = is_m3 ? (int)get_dim_size(t_in, 2) : (int)get_dim_size(t_out_f8, 2);
  int max_b = 1;
  if (dim2_ref > 1) {
    const int d2_aux = is_m3 ? (int)get_dim_size(t_weight, 2) : (int)get_dim_size(t_in, 2);
    max_b = s_i32_min(dim2_ref, d2_aux);
    if ((!is_m3) + use_m3_sc) max_b = s_i32_min(max_b, (int)get_dim_size(t_scales, 1));
  }
  const int b_b = (max_b > 1) ? s_i32_max(beg[1], 0) : 0;
  const int b_e = (max_b > 1) ? s_i32_min(end[1], max_b) : ((beg[1] == 0) ? 1 : 0);
  if ((int)(max_b <= 0) + (int)(r_b >= r_e) + (int)(b_b >= b_e)) return;

  // Mode 3: optional in-place RMW BF16 residual-add epilogue (t_weight += scale_r * t_in).
  if (is_m3 != 0) {
    const float base_a = ((param0 == 0.0f) + (param0 != param0)) ? 1.0f : param0;
    #pragma clang loop unroll(disable)
    for (int b = b_b; b < b_e; ++b) {
      #pragma clang loop unroll(disable)
      for (int row = r_b; row < r_e; ++row) {
        const float sr = (use_m3_sc != 0)
                             ? (base_a * s_f32_ld_g(gen_addr((int5){row, b, 0, 0, 0}, t_scales)))
                             : base_a;
        const float64 vsr = ssw_san_f32((float64)sr);
        #pragma clang loop unroll(disable)
        for (int col = 0; col < width; col += 128) {
          const int valid = s_i32_min(128, width - col);
          const float128 dx = ssw_ld_bf16_eo(t_in, col, row, b, valid, ev, od);
          const float128 rv = ssw_ld_bf16_eo(t_weight, col, row, b, valid, ev, od);
          const bfloat128 ob = convert_float128_to_bfloat128(
              (float128){ssw_san_f32(v_f32_mac_b(dx.v1, vsr, rv.v1, 0)),
                         ssw_san_f32(v_f32_mac_b(dx.v2, vsr, rv.v2, 0))},
              SW_RHNE);
          v_bf16_st_tnsr_partial((int5){col, row, b, 0, 0}, t_weight, ob,
                                 (char)(valid - 1), 0, 0);
        }
      }
    }
    return;
  }

  const uint64 g8 = lid & 7u;
  const uchar256 m4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const float64 zf = (float64)0.0f;

  const int do_clamp = (param0 > 0.0f) ? 1 : 0;
  const float neg_limit = -param0;
  const float safe_alpha = (param1 > 0.0f) ? param1 : 1.0f;
  const float safe_eps = (param0 > SSW_EPS_FLOOR) ? param0 : SSW_EPS_FLOOR;
  const float inv_w = ssw_scalar_rcp_pos((float)width);

  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e; ++b) {
    #pragma clang loop unroll(disable)
    for (int row = r_b; row < r_e; ++row) {
      float64 vmax = zf;
      float64 s0 = zf;
      float64 s1 = zf;

      int vi = 0;
      #pragma clang loop unroll(disable)
      for (int col = 0; col < width; col += 128, vi += 2) {
        const int valid = s_i32_min(128, width - col);
        float128 x = ssw_ld_bf16_eo(t_in, col, row, b, valid, ev, od);
        if (mode == 0) {
          const float128 u = ssw_ld_bf16_eo(t_in, col + width, row, b, valid, ev, od);
          float64 o0 = zf;
          float64 o1 = zf;
          #pragma clang loop unroll(disable)
          for (int h = 0; h < 2; ++h) {
            float64 gh = (h == 0) ? x.v1 : x.v2;
            float64 uh = (h == 0) ? u.v1 : u.v2;
            if (do_clamp != 0) {
              gh = v_f32_min_b(gh, param0);
              uh = v_f32_min_b(v_f32_max_b(uh, neg_limit), param0);
            }
            const float64 yh = ssw_san_f32((gh * ssw_sigmoid_f32(gh * safe_alpha)) * (uh + param2));
            if (h == 0) o0 = yh;
            else        o1 = yh;
          }
          x = ssw_mask_eo_128((float128){o0, o1}, valid, ev, od);
        }
        g_row_buf[vi]     = x.v1;
        g_row_buf[vi + 1] = x.v2;
        if (mode == 1) {
          s0 = v_f32_mac_b(x.v1, x.v1, s0, 0);
          s1 = v_f32_mac_b(x.v2, x.v2, s1, 0);
        } else {
          vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2)));
        }
      }

      if (mode == 1) {
        const float64 tot = ssw_san_f32(ssw_red_add(s0 + s1, m4, m2, m1));
        const float64 rrms = ssw_rsqrt_pos(tot * inv_w + safe_eps);
        vi = 0;
        #pragma clang loop unroll(disable)
        for (int col = 0; col < width; col += 128, vi += 2) {
          const int valid = s_i32_min(128, width - col);
          const float128 w = ssw_ld_bf16_eo(t_weight, col, 0, 0, valid, ev, od);
          float128 y = {
              ssw_san_f32((g_row_buf[vi]     * rrms) * (w.v1 + param1)),
              ssw_san_f32((g_row_buf[vi + 1] * rrms) * (w.v2 + param1)),
          };
          y = ssw_mask_eo_128(y, valid, ev, od);
          g_row_buf[vi]     = y.v1;
          g_row_buf[vi + 1] = y.v2;
          vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(y.v1), v_f32_abs_b(y.v2)));
        }
      }

      // Single shared scale finalization + FP8_143 store (ZERO SW_L0CS on stores).
      const float64 rmax = ssw_san_f32(ssw_red_max(vmax, m4, m2, m1));
      const float64 sc_v = v_f32_max_b(rmax * SSW_INV_FP8_MAX, SSW_SCALE_FLOOR);
      const float64 isc  = ssw_rcp_pos(sc_v);
      v_f32_st_tnsr_partial((int5){row, b, 0, 0, 0}, t_scales, sc_v, 0, 0, 0);

      vi = 0;
      #pragma clang loop unroll(disable)
      for (int col = 0; col < width; col += 256, vi += 4) {
        const int rem = s_i32_min(256, width - col);
        const bfloat128 q0 = ssw_scale_clamp_eo(g_row_buf[vi], g_row_buf[vi + 1], isc);
        const float64 b0 = (rem > 128) ? g_row_buf[vi + 2] : zf;
        const float64 b1 = (rem > 128) ? g_row_buf[vi + 3] : zf;
        const bfloat128 q1 = ssw_scale_clamp_eo(b0, b1, isc);
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        if (rem == 256) {
          v_u8_st_tnsr((int5){col, row, b, 0, 0}, t_out_f8, (uchar256)mf, 0);
        } else {
          v_u8_st_tnsr_partial((int5){col, row, b, 0, 0}, t_out_f8, (uchar256)mf,
                               (char)(rem - 1), 0, 0);
        }
      }
    }
  }
}

#elif defined(BANZ_HOST_VALIDATOR)

#include <stdint.h>

typedef struct BanzSlimSwigluHostArgs {
  int32_t mode;
  int32_t width;
  int32_t rows;
  int32_t batch;
  int32_t in_dim0;
  int32_t in_dim1;
  int32_t in_dim2;
  int32_t w_dim0;
  int32_t w_dim1;
  int32_t w_dim2;
  int32_t out_dim0;
  int32_t out_dim1;
  int32_t out_dim2;
  int32_t sc_dim0;
  int32_t sc_dim1;
  int32_t small_vlm;
  float   param1;
  int32_t l0cd_weight;
} BanzSlimSwigluHostArgs;

static inline int banz_validate_slim_swiglu_f8(const BanzSlimSwigluHostArgs* a) {
  if (!a || a->small_vlm != 0 || a->mode < 0 || a->mode > 3) return 0;
  if (a->width <= 0 || a->rows <= 0 || a->batch <= 0) return 0;
  if (a->mode == 3) {
    if (a->in_dim0 < a->width || a->w_dim0 < a->width) return 0;
    if (a->in_dim1 < a->rows || a->w_dim1 < a->rows) return 0;
    if (a->rows > 1 && (a->width & 127) != 0 && a->l0cd_weight == 0) return 0;
    if (a->batch > 1 && (a->in_dim2 < a->batch || a->w_dim2 < a->batch)) return 0;
    if (a->param1 > 0.0f) {
      if (a->sc_dim0 < a->rows) return 0;
      if (a->batch > 1 && a->sc_dim1 < a->batch) return 0;
    }
    return 1;
  }
  if (a->width > 4096) return 0;
  if (a->out_dim0 < a->width || a->out_dim1 < a->rows || a->in_dim1 < a->rows ||
      a->sc_dim0 < a->rows) {
    return 0;
  }
  if (a->batch > 1 &&
      (a->out_dim2 < a->batch || a->in_dim2 < a->batch || a->sc_dim1 < a->batch)) {
    return 0;
  }
  if (a->mode == 0) return a->in_dim0 >= (a->width * 2);
  if (a->in_dim0 < a->width) return 0;
  if (a->mode == 1 && a->w_dim0 < a->width) return 0;
  return 1;
}

#endif
