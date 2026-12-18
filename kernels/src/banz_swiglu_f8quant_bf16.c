// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Production Fused SwiGLU / RMSNorm -> Dynamic Per-Row
// Native Gaudi 2 FP8_143 Activation Quantization Kernel (`banz_swiglu_f8quant_bf16.c`).
//
// Eliminates standalone FP8 quantization kernels and their ~4.05 us ARC barrier on:
//   - Qwen4-35B-A3B (40 layers: SwiGLU limit=0.0f, RMSNorm weight_offset=1.0f, eps=1e-6f)
//   - GLM-5.3-Flash (42 MoE layers: SwiGLU limit=10.0f, RMSNorm weight_offset=0.0f, eps=1e-5f)
//   - Dense FP8 MME inputs (QKV, gate_up, down_proj, lm_head) with zero extra barriers!
//
// Supported modes (SRF 0):
//   - mode 0: Fused SwiGLU -> dynamic per-row FP8_143 + FP32 row_scale
//       t_in: [2*I, R, (B)] BF16 packed [gate(0..I-1), up(I..2*I-1)]
//       param0 = limit (>0 enables g=min(g,limit), u=clamp(u,-limit,limit); 0=unclamped)
//       param1 = alpha (sigmoid steepness; <=0 defaults to 1.0f; 1.702f for SwiGLUOAI)
//       param2 = up_bias (0.0f standard, 1.0f for SwiGLUOAI)
//   - mode 1: Fused RMSNorm -> dynamic per-row FP8_143 + FP32 row_scale
//       t_in: [H, R, (B)] BF16, t_weight: [H] BF16
//       param0 = eps (e.g. 1e-6f Qwen4, 1e-5f GLM-5.3; clamped to >= 0.0f)
//       param1 = weight_offset (0.0f GLM-5.3, 1.0f Qwen4 Gemma-style `w + 1.0f`)
//   - mode 2: Standalone dynamic per-row quant BF16 -> FP8_143 + FP32 row_scale
//       t_in: [W, R, (B)] BF16
//
// Single-read VLM fast path:
//   - For width <= 4096 (covers Qwen4 I=512, H=2048 and GLM-5.3 TP4 I=512, H=4096),
//     FP32 activations are cached in 16 KiB per-TPC VLM (`g_row_buf[64]`), so input
//     tensors and Cody-Waite exp/sigmoid/rsqrt execute ONLY ONCE per row.
//   - For width > 4096, falls back cleanly to a 2-pass streaming path (arbitrary width).
//
// Numerical safety:
//   - Non-finite lanes (NaN / +-Inf) are sanitized to 0.0f before sum-of-squares,
//     absmax reduction, and FP8 conversion so a single bad lane cannot poison `row_scale`.
//   - Zero rows safely produce `row_scale = 1e-12f` and exact `0x00` FP8 bytes.
//   - Scale contract: `row_scale = max(absmax / 240.0f, 1e-12f)` (`+-240.0f` Gaudi 2
//     `fp8_143` safe normal max), quantized via `SW_LINEAR | SW_RHNE | SW_CLIP_FP`.
//   - Pure-VPU 6-step butterfly add/max reductions + `tpc_math_safe.h` Cody-Waite
//     sigmoid, refined rsqrt, and 3-step Newton-Raphson reciprocal (ZERO SFU LUTs!).
//
// internal Gate & Hardware Safety Guarantees:
//   - `.text` strictly < 65,536 B; `.rodata == 0 B`; `.tpc_metadata[4] == 0x00`.
//   - Zero SFU LUTs (no `lookup_*`, no `calc_fp_special`).
//   - Zero `SW_L0CS` on stores.
//   - Explicit `0` element offset on all `*_partial` intrinsics.
//   - Strict `get_dim_size` bounds checks before all loads and scale stores.
//
// Host Precondition Asserts (caller MUST enforce before dispatch):
//   1. `small_vlm = 0` recommended on Direct-SCAL descriptor (static VLM = 16 KiB).
//   2. `t_out_f8` dtype is `UINT8` or `FP8_143`, dims `[W, R, (B)]`, `W > 0`, `R > 0`.
//   3. Mode 0: `t_in.dim0 >= 2 * W`, `t_in.dim1 >= R`.
//   4. Mode 1: `t_in.dim0 >= W`, `t_in.dim1 >= R`, `t_weight.dim0 >= W`.
//   5. Mode 2: `t_in.dim0 >= W`, `t_in.dim1 >= R`.
//   6. `t_scales` dtype is `FP32`, `dim0 >= R` (and `dim1 >= B` if `B > 1`).
//   7. Grid: `dim0 = R` (1 row per work-item), `dim1 = B` (1 for 2D tensors).
//
// Tensor Signatures:
//   Tensor 0 (t_in):     BF16   [2*I, R, (B)] (mode 0) | [W, R, (B)] (modes 1, 2)
//   Tensor 1 (t_weight): BF16   [W]           (mode 1; dummy >=1 elem in modes 0, 2)
//   Tensor 2 (t_out_f8): U8/FP8 [W, R, (B)]   native Gaudi 2 fp8_143
//   Tensor 3 (t_scales): FP32   [R, (B)]      per-row FP32 dequant scale
//
// SRF Signatures:
//   SRF 0 (mode):        int    0=SwiGLU+FP8, 1=RMSNorm+FP8, 2=QuantOnly
//   SRF 1 (param0):      float  mode 0: limit | mode 1: eps
//   SRF 2 (param1):      float  mode 0: alpha | mode 1: weight_offset
//   SRF 3 (param2):      float  mode 0: up_bias
//   SRF 4 (num_rows):    int    <=0: use t_out_f8.dim1 | >0: clamped to t_out_f8.dim1
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_swiglu_f8quant_bf16.c -o banz_swiglu_f8quant_bf16.o

#include "../common/tpc_math_safe.h"

#define F8Q_FP8_MAX 240.0f
#define F8Q_INV_FP8_MAX (1.0f / 240.0f)
#define F8Q_SCALE_FLOOR 1e-12f
#define F8Q_VLM_MAX_W 4096
#define F8Q_VLM_VECS (F8Q_VLM_MAX_W / 64)

// 16 KiB per-TPC VLM cache for single-read SwiGLU and RMSNorm (width <= 4096).
static __local__ float64 g_row_buf[F8Q_VLM_VECS];

// Separate BF16 sanitize helper: clears NaN/Inf lanes in 128-lane BF16 before fast v_bf16_mac_acc32_b.
static inline bfloat128 f8q_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

// Flush NaN and +-Inf lanes to 0.0f so non-finite inputs cannot poison reductions.
static inline float64 f8q_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Mask out lanes with linear index >= valid (for partial tail loads of < 128 BF16s).
static inline float128 f8q_mask_tail_128(float128 f, int valid) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 ev = lid << 1u;
  const uint64 od = ev + 1u;
  const unsigned int vlim = (unsigned int)valid;
  f.v1 = v_f32_sel_less_u32_b(ev, vlim, f.v1, (float64)0.0f);
  f.v2 = v_f32_sel_less_u32_b(od, vlim, f.v2, (float64)0.0f);
  return f;
}

// Pure-VPU 6-step butterfly add reduction across 64 FP32 lanes (0 SFU LUTs).
static inline float64 f8q_reduce_add_f32(float64 x) {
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

// Pure-VPU 6-step butterfly max reduction across 64 FP32 lanes (0 SFU LUTs).
static inline float64 f8q_reduce_max_f32(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

// Pure-VPU refined rsqrt matching norm_math.h accuracy (0 SFU LUTs).
static inline float64 f8q_rsqrt_refined(float64 value) {
  const float64 est = tpc_rsqrt_f32_safe(value);
  const float64 sq = est * est;
  const float64 sq_err = v_f32_mac_b(est, est, -sq, 0);
  const float64 err = v_f32_mac_b(-value, sq, 1.0f, 0) - value * sq_err;
  const float64 ref = v_f32_mac_b(est * 0.5f, err, est, 0);
  return f8q_sanitize_f32(v_f32_sel_grt_f32_b(value, 0.0f, ref, (float64)0.0f));
}

// Compensated 2-accumulator sum-of-squares reduction.
static inline float64 f8q_sum_sq_pair(float64 s0, float64 s1) {
  const float64 lanes = s0 + s1;
  const float64 e0 = (s0 - lanes) + s1;
  const float64 e1 = (s1 - lanes) + s0;
  const float64 jerr = v_f32_sel_geq_f32_b(s0, s1, e0, e1);
  const float64 tot = f8q_reduce_add_f32(lanes);
  const float64 res = f8q_reduce_add_f32((lanes - tot * (1.0f / 64.0f)) + jerr);
  return f8q_sanitize_f32(tot + res);
}

static inline float128 f8q_load_bf16_f32(tensor t, int col, int row, int b, int valid) {
  const int5 pos = {col, row, b, 0, 0};
  const bfloat128 raw = (valid == 128)
                            ? v_bf16_ld_tnsr_b(pos, t, 0)
                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, 0);
  float128 f = v_convert_bf16_to_f32_all_b(raw);
  f.v1 = f8q_sanitize_f32(f.v1);
  f.v2 = f8q_sanitize_f32(f.v2);
  if (valid < 128) {
    f = f8q_mask_tail_128(f, valid);
  }
  return f;
}

static inline float64 f8q_swiglu_vec(float64 g,
                                     float64 u,
                                     float alpha,
                                     int do_clamp,
                                     float limit,
                                     float neg_limit,
                                     float up_bias) {
  if (do_clamp) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, neg_limit), limit);
  }
  const float64 act = g * tpc_sigmoid_f32_safe(g * alpha);
  return f8q_sanitize_f32(act * (u + up_bias));
}

static inline float64 f8q_absmax_update(float64 vmax, float64 a, float64 b) {
  return v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(a), v_f32_abs_b(b)));
}

static inline bfloat128 f8q_scale_clamp_bf16(float64 v_ev, float64 v_od, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v_ev * isc, -F8Q_FP8_MAX), F8Q_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v_od * isc, -F8Q_FP8_MAX), F8Q_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
}

static inline void f8q_store_f8_256(tensor t_out,
                                    int col,
                                    int row,
                                    int b,
                                    float64 a_ev,
                                    float64 a_od,
                                    float64 b_ev,
                                    float64 b_od,
                                    float64 isc) {
  const bfloat128 q0 = f8q_scale_clamp_bf16(a_ev, a_od, isc);
  const bfloat128 q1 = f8q_scale_clamp_bf16(b_ev, b_od, isc);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_u8_st_tnsr((int5){col, row, b, 0, 0}, t_out, (uchar256)mf, 0);
}

static inline void f8q_store_f8_tail(tensor t_out,
                                     int col,
                                     int row,
                                     int b,
                                     int valid,
                                     float64 a_ev,
                                     float64 a_od,
                                     float64 b_ev,
                                     float64 b_od,
                                     float64 isc) {
  const bfloat128 q0 = f8q_scale_clamp_bf16(a_ev, a_od, isc);
  const bfloat128 q1 = f8q_scale_clamp_bf16(b_ev, b_od, isc);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_u8_st_tnsr_partial((int5){col, row, b, 0, 0}, t_out, (uchar256)mf,
                       (char)(valid - 1), 0, 0);
}

static inline float64 f8q_finalize_and_store_scale(tensor t_scales,
                                                   int row,
                                                   int b,
                                                   float64 vmax) {
  const float64 rmax = f8q_sanitize_f32(f8q_reduce_max_f32(vmax));
  const float64 sc_v = v_f32_max_b(rmax * F8Q_INV_FP8_MAX, F8Q_SCALE_FLOOR);
  const float64 isc = tpc_rcp_nonneg_f32(sc_v);
  // Explicit size_minus_1 = 0, offset = 0, switches = 0 (never SW_L0CS on stores).
  v_f32_st_tnsr_partial((int5){row, b, 0, 0, 0}, t_scales, sc_v, 0, 0, 0);
  return isc;
}

static inline void f8q_quant_from_vlm(tensor t_out,
                                      int width,
                                      int row,
                                      int b,
                                      float64 isc) {
  const float64 zf = (float64)0.0f;
  int col = 0;
  int vi = 0;
  #pragma clang loop unroll(disable)
  for (; col + 256 <= width; col += 256, vi += 4) {
    f8q_store_f8_256(t_out, col, row, b,
                     g_row_buf[vi], g_row_buf[vi + 1],
                     g_row_buf[vi + 2], g_row_buf[vi + 3], isc);
  }
  if (col < width) {
    const int rem = width - col;
    const float64 a0 = g_row_buf[vi];
    const float64 a1 = g_row_buf[vi + 1];
    const float64 b0 = (rem > 128) ? g_row_buf[vi + 2] : zf;
    const float64 b1 = (rem > 128) ? g_row_buf[vi + 3] : zf;
    f8q_store_f8_tail(t_out, col, row, b, rem, a0, a1, b0, b1, isc);
  }
}

static inline float128 f8q_swiglu_pair(float128 g,
                                       float128 u,
                                       float alpha,
                                       int do_clamp,
                                       float limit,
                                       float neg_limit,
                                       float up_bias) {
  float64 o0 = (float64)0.0f;
  float64 o1 = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 2; ++h) {
    const float64 gh = (h == 0) ? g.v1 : g.v2;
    const float64 uh = (h == 0) ? u.v1 : u.v2;
    const float64 yh = f8q_swiglu_vec(gh, uh, alpha, do_clamp, limit, neg_limit, up_bias);
    if (h == 0) {
      o0 = yh;
    } else {
      o1 = yh;
    }
  }
  return (float128){o0, o1};
}

// Mode 0 unified: single-read VLM fast path (width <= 4096) or 2-pass streaming (> 4096).
// Shares ONE expansion of Cody-Waite sigmoid so .text stays tiny (< 24 KiB) with minimal spills.
static inline void f8q_swiglu_row(tensor t_in,
                                  tensor t_out,
                                  tensor t_scales,
                                  int width,
                                  int row,
                                  int b,
                                  int use_vlm,
                                  float alpha,
                                  int do_clamp,
                                  float limit,
                                  float neg_limit,
                                  float up_bias) {
  const float64 zf = (float64)0.0f;
  float64 vmax = zf;
  float64 isc = zf;
  const int n_passes = use_vlm ? 1 : 2;
  #pragma clang loop unroll(disable)
  for (int pass = 0; pass < n_passes; ++pass) {
    float64 p0 = zf;
    float64 p1 = zf;
    int col = 0;
    int vi = 0;
    #pragma clang loop unroll(disable)
    for (; col < width; col += 128, vi += 2) {
      const int valid = s_i32_min(128, width - col);
      const float128 g = f8q_load_bf16_f32(t_in, col, row, b, valid);
      const float128 u = f8q_load_bf16_f32(t_in, col + width, row, b, valid);
      float128 y = f8q_swiglu_pair(g, u, alpha, do_clamp, limit, neg_limit, up_bias);
      if (valid < 128) {
        y = f8q_mask_tail_128(y, valid);
      }
      if (pass == 0) {
        if (use_vlm) {
          g_row_buf[vi] = y.v1;
          g_row_buf[vi + 1] = y.v2;
        }
        vmax = f8q_absmax_update(vmax, y.v1, y.v2);
      } else {
        if ((vi & 2) == 0) {
          p0 = y.v1;
          p1 = y.v2;
          if (col + 128 >= width) {
            f8q_store_f8_tail(t_out, col, row, b, valid, p0, p1, zf, zf, isc);
          }
        } else {
          const int cbase = col - 128;
          const int rem = s_i32_min(256, width - cbase);
          if (rem == 256) {
            f8q_store_f8_256(t_out, cbase, row, b, p0, p1, y.v1, y.v2, isc);
          } else {
            f8q_store_f8_tail(t_out, cbase, row, b, rem, p0, p1, y.v1, y.v2, isc);
          }
        }
      }
    }
    if (pass == 0) {
      isc = f8q_finalize_and_store_scale(t_scales, row, b, vmax);
    }
  }
  if (use_vlm) {
    f8q_quant_from_vlm(t_out, width, row, b, isc);
  }
}

// Mode 1 unified: single-read VLM fast path (width <= 4096) or streaming (> 4096).
static inline void f8q_rmsnorm_row(tensor t_in,
                                   tensor t_weight,
                                   tensor t_out,
                                   tensor t_scales,
                                   int width,
                                   int row,
                                   int b,
                                   int use_vlm,
                                   float eps,
                                   float w_offset) {
  const float64 zf = (float64)0.0f;
  float64 s0 = zf;
  float64 s1 = zf;
  int col = 0;
  int vi = 0;
  #pragma clang loop unroll(disable)
  for (; col < width; col += 128, vi += 2) {
    const int valid = s_i32_min(128, width - col);
    const float128 x = f8q_load_bf16_f32(t_in, col, row, b, valid);
    if (use_vlm) {
      g_row_buf[vi] = x.v1;
      g_row_buf[vi + 1] = x.v2;
    }
    s0 = v_f32_mac_b(x.v1, x.v1, s0, 0);
    s1 = v_f32_mac_b(x.v2, x.v2, s1, 0);
  }
  const float64 inv_w = tpc_rcp_nonneg_f32((float64)(float)width);
  const float64 rrms = f8q_rsqrt_refined(f8q_sum_sq_pair(s0, s1) * inv_w + eps);

  float64 vmax = zf;
  float64 isc = zf;
  const int n_passes = use_vlm ? 1 : 2;
  #pragma clang loop unroll(disable)
  for (int pass = 0; pass < n_passes; ++pass) {
    float64 p0 = zf;
    float64 p1 = zf;
    col = 0;
    vi = 0;
    #pragma clang loop unroll(disable)
    for (; col < width; col += 128, vi += 2) {
      const int valid = s_i32_min(128, width - col);
      const float128 w = f8q_load_bf16_f32(t_weight, col, 0, 0, valid);
      float128 x;
      if (use_vlm) {
        x.v1 = g_row_buf[vi];
        x.v2 = g_row_buf[vi + 1];
      } else {
        x = f8q_load_bf16_f32(t_in, col, row, b, valid);
      }
      float64 y0 = f8q_sanitize_f32((x.v1 * rrms) * (w.v1 + w_offset));
      float64 y1 = f8q_sanitize_f32((x.v2 * rrms) * (w.v2 + w_offset));
      if (valid < 128) {
        const float128 ym = f8q_mask_tail_128((float128){y0, y1}, valid);
        y0 = ym.v1;
        y1 = ym.v2;
      }
      if (pass == 0) {
        if (use_vlm) {
          g_row_buf[vi] = y0;
          g_row_buf[vi + 1] = y1;
        }
        vmax = f8q_absmax_update(vmax, y0, y1);
      } else {
        if ((vi & 2) == 0) {
          p0 = y0;
          p1 = y1;
          if (col + 128 >= width) {
            f8q_store_f8_tail(t_out, col, row, b, valid, p0, p1, zf, zf, isc);
          }
        } else {
          const int cbase = col - 128;
          const int rem = s_i32_min(256, width - cbase);
          if (rem == 256) {
            f8q_store_f8_256(t_out, cbase, row, b, p0, p1, y0, y1, isc);
          } else {
            f8q_store_f8_tail(t_out, cbase, row, b, rem, p0, p1, y0, y1, isc);
          }
        }
      }
    }
    if (pass == 0) {
      isc = f8q_finalize_and_store_scale(t_scales, row, b, vmax);
    }
  }
  if (use_vlm) {
    f8q_quant_from_vlm(t_out, width, row, b, isc);
  }
}

// Fast branchless Mode 1 (RMSNorm -> FP8_143) when width % 256 == 0 and width <= 4096.
// Uses single-instruction v_bf16_mac_acc32_b (128 MACs/instr) and caches BF16 in VLM (half traffic).
static inline void f8q_rmsnorm_fast256(tensor t_in,
                                       tensor t_weight,
                                       tensor t_out,
                                       tensor t_scales,
                                       int width,
                                       int row,
                                       int b,
                                       float eps,
                                       float w_offset) {
  const float64 zf = (float64)0.0f;
  float128 ss = {zf, zf};
  const int chunks = width >> 8;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < chunks; ++c) {
    const int col = c << 8;
    const bfloat128 x0 = f8q_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col, row, b, 0, 0}, t_in, 0));
    const bfloat128 x1 = f8q_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col + 128, row, b, 0, 0}, t_in, 0));
    ss = v_bf16_mac_acc32_b(x0, x0, ss);
    ss = v_bf16_mac_acc32_b(x1, x1, ss);
    g_row_buf[(c << 1)]     = (float64)x0;
    g_row_buf[(c << 1) + 1] = (float64)x1;
  }
  const float64 inv_w = tpc_rcp_nonneg_f32((float64)(float)width);
  const float64 rrms = tpc_rsqrt_f32_safe(f8q_reduce_add_f32(ss.v1 + ss.v2) * inv_w + eps);

  float64 vmax = zf;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < chunks; ++c) {
    const int col = c << 8;
    const float128 x0 = v_convert_bf16_to_f32_all_b((bfloat128)g_row_buf[(c << 1)]);
    const float128 x1 = v_convert_bf16_to_f32_all_b((bfloat128)g_row_buf[(c << 1) + 1]);
    const float128 w0 = v_convert_bf16_to_f32_all_b(
        f8q_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_weight, 0)));
    const float128 w1 = v_convert_bf16_to_f32_all_b(
        f8q_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col + 128, 0, 0, 0, 0}, t_weight, 0)));
    const float64 y00 = (x0.v1 * rrms) * (w0.v1 + w_offset);
    const float64 y01 = (x0.v2 * rrms) * (w0.v2 + w_offset);
    const float64 y10 = (x1.v1 * rrms) * (w1.v1 + w_offset);
    const float64 y11 = (x1.v2 * rrms) * (w1.v2 + w_offset);
    vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_max_b(v_f32_abs_b(y00), v_f32_abs_b(y01)),
                                         v_f32_max_b(v_f32_abs_b(y10), v_f32_abs_b(y11))));
    g_row_buf[(c << 1)]     = (float64)convert_float128_to_bfloat128((float128){y00, y01}, SW_RHNE);
    g_row_buf[(c << 1) + 1] = (float64)convert_float128_to_bfloat128((float128){y10, y11}, SW_RHNE);
  }
  const float64 isc = f8q_finalize_and_store_scale(t_scales, row, b, vmax);

  #pragma clang loop unroll(disable)
  for (int c = 0; c < chunks; ++c) {
    const float128 y0 = v_convert_bf16_to_f32_all_b((bfloat128)g_row_buf[(c << 1)]);
    const float128 y1 = v_convert_bf16_to_f32_all_b((bfloat128)g_row_buf[(c << 1) + 1]);
    f8q_store_f8_256(t_out, c << 8, row, b, y0.v1, y0.v2, y1.v1, y1.v2, isc);
  }
}

// Mode 2: Standalone dynamic per-row BF16 -> FP8_143 + FP32 row_scale.
static inline void f8q_quant_row(tensor t_in,
                                 tensor t_out,
                                 tensor t_scales,
                                 int width,
                                 int row,
                                 int b) {
  float64 vmax = (float64)0.0f;
  if (width <= F8Q_VLM_MAX_W) {
    int col = 0;
    int vi = 0;
    #pragma clang loop unroll(disable)
    for (; col < width; col += 128, vi += 2) {
      const int valid = s_i32_min(128, width - col);
      const float128 x = f8q_load_bf16_f32(t_in, col, row, b, valid);
      g_row_buf[vi] = x.v1;
      g_row_buf[vi + 1] = x.v2;
      vmax = f8q_absmax_update(vmax, x.v1, x.v2);
    }
    const float64 isc = f8q_finalize_and_store_scale(t_scales, row, b, vmax);
    f8q_quant_from_vlm(t_out, width, row, b, isc);
    return;
  }

  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 128) {
    const int valid = s_i32_min(128, width - col);
    const float128 x = f8q_load_bf16_f32(t_in, col, row, b, valid);
    vmax = f8q_absmax_update(vmax, x.v1, x.v2);
  }
  const float64 isc = f8q_finalize_and_store_scale(t_scales, row, b, vmax);
  const float64 zf = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 256) {
    const int rem = s_i32_min(256, width - col);
    const int v0 = s_i32_min(128, rem);
    const float128 x0 = f8q_load_bf16_f32(t_in, col, row, b, v0);
    float64 x10 = zf;
    float64 x11 = zf;
    if (rem > 128) {
      const float128 x1 = f8q_load_bf16_f32(t_in, col + 128, row, b, rem - 128);
      x10 = x1.v1;
      x11 = x1.v2;
    }
    if (rem == 256) {
      f8q_store_f8_256(t_out, col, row, b, x0.v1, x0.v2, x10, x11, isc);
    } else {
      f8q_store_f8_tail(t_out, col, row, b, rem, x0.v1, x0.v2, x10, x11, isc);
    }
  }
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
  if (mode < 0 || mode > 2) return;
  const int width = (int)get_dim_size(t_out_f8, 0);
  const int out_rows = (int)get_dim_size(t_out_f8, 1);
  const int in_rows = (int)get_dim_size(t_in, 1);
  const int sc_rows = (int)get_dim_size(t_scales, 0);
  if (width <= 0 || out_rows <= 0 || in_rows <= 0 || sc_rows <= 0) return;

  int rows = s_i32_min(out_rows, s_i32_min(in_rows, sc_rows));
  if (num_rows > 0) {
    rows = s_i32_min(rows, num_rows);
  }
  if (rows <= 0) return;

  const int in_w = (int)get_dim_size(t_in, 0);
  if (mode == 0) {
    if (in_w < width * 2) return;
  } else {
    if (in_w < width) return;
    if (mode == 1 && (int)get_dim_size(t_weight, 0) < width) return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_b = s_i32_max(beg[0], 0);
  const int r_e = s_i32_min(end[0], rows);
  if (r_b >= r_e) return;

  const int out_b = (int)get_dim_size(t_out_f8, 2);
  int max_b = 1;
  if (out_b > 1) {
    max_b = s_i32_min(out_b, s_i32_min((int)get_dim_size(t_in, 2), (int)get_dim_size(t_scales, 1)));
    if (max_b <= 0) return;
  }
  const int b_b = (max_b > 1) ? s_i32_max(beg[1], 0) : 0;
  const int b_e = (max_b > 1)
                      ? s_i32_min(end[1], max_b)
                      : ((beg[1] == 0) ? 1 : 0);
  if (b_b >= b_e) return;

  const int use_vlm = (width <= F8Q_VLM_MAX_W) ? 1 : 0;
  const int do_clamp = (param0 > 0.0f) ? 1 : 0;
  const float neg_limit = -param0;
  const float safe_alpha = (param1 > 0.0f) ? param1 : 1.0f;
  const float safe_eps = (param0 > 1.0e-30f) ? param0 : 1.0e-30f;

  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e; ++b) {
    #pragma clang loop unroll(disable)
    for (int row = r_b; row < r_e; ++row) {
      if (mode == 0) {
        f8q_swiglu_row(t_in, t_out_f8, t_scales, width, row, b, use_vlm,
                       safe_alpha, do_clamp, param0, neg_limit, param2);
      } else if (mode == 1) {
        if (use_vlm && (width & 255) == 0) {
          f8q_rmsnorm_fast256(t_in, t_weight, t_out_f8, t_scales, width, row, b,
                              safe_eps, param1);
        } else {
          f8q_rmsnorm_row(t_in, t_weight, t_out_f8, t_scales, width, row, b, use_vlm,
                          safe_eps, param1);
        }
      } else {
        f8q_quant_row(t_in, t_out_f8, t_scales, width, row, b);
      }
    }
  }
}

