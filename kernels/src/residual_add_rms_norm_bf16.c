// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Residual Add + RMSNorm / GemmaRMSNorm Kernel (BF16).
//
// Eliminates an extra HBM round-trip between sublayer residual accumulation and the
// subsequent RMSNorm by keeping the rounded BF16 residual sum in private VLM (`<= 16 KiB`
// for hidden_dim <= 8192) during the normalization pass:
//
//   residual_out[d, r] = bf16_rhne(fp32(x[d, r]) + fp32(residual[d, r]))
//   inv_rms[r]         = rsqrt(mean(residual_out[:, r]^2) + epsilon)
//   norm_out[d, r]     = bf16_rhne(fp32(residual_out[d, r]) * inv_rms[r] * (gamma[d] + weight_offset))
//
// Supports both standard RMSNorm (`weight_offset = 0.0f`: GLM-5.3-Flash, DeepSeek, Qwen, Llama)
// and GemmaRMSNorm (`weight_offset = 1.0f`: MiniMax-M3, Gemma/Diffusion-Gemma), plus in-place
// `residual_out == residual` aliasing.
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c residual_add_rms_norm_bf16.c
//
// Tensor 0 (x):            BF16 [D, R]  sublayer output delta
// Tensor 1 (residual):     BF16 [D, R]  incoming residual stream
// Tensor 2 (gamma):        BF16 [D]     RMSNorm scale weights
// Tensor 3 (residual_out): BF16 [D, R]  updated residual stream (may alias residual)
// Tensor 4 (norm_out):     BF16 [D, R]  RMSNorm output for next sublayer
// SRF 0 (epsilon):         float        RMSNorm epsilon (e.g. 1e-5f or 1e-6f)
// SRF 1 (weight_offset):   float        0.0f for RMSNorm, 1.0f for GemmaRMSNorm

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly add reduction (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
static inline float64 banz_reduce_add_f32_nolut(float64 x) {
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
#define v_f32_reduce_add(x) banz_reduce_add_f32_nolut(x)

#include "norm_math.h"

// P1-13: Match vLLM/HF rounding convention (two-step when weight_offset == 0, single-step Gemma).
static inline bfloat128 res_norm_scale_to_bf16(float128 val,
                                               float64 inv_rms,
                                               float128 w,
                                               float weight_offset,
                                               int two_step) {
  float128 n_f = {val.v1 * inv_rms, val.v2 * inv_rms};
  if (two_step != 0) {
    n_f = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(n_f, SW_RHNE));
  }
  const float128 normed = {
      n_f.v1 * (w.v1 + weight_offset),
      n_f.v2 * (w.v2 + weight_offset),
  };
  return convert_float128_to_bfloat128(normed, SW_RHNE);
}

void main(tensor x,
          tensor residual,
          tensor gamma,
          tensor residual_out,
          tensor norm_out,
          float epsilon,
          float weight_offset) {
  const int width = get_dim_size(x, 0);
  const int rows = get_dim_size(x, 1);
  if (width <= 0) {
    return;
  }
  const int two_step = (weight_offset == 0.0f) ? 1 : 0;
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  // Pure-VPU reciprocal (0 SFU LUTs -> full 64 KiB VLM unlocked).
  const float64 inv_width_v = tpc_rcp_nonneg_f32((float64)(float)width);

  // VLM cache holds up to 64 * 128 = 8192 BF16 elements (16 KiB) with zero HBM re-read
  bfloat128 saved[64];

  if ((width & 127) == 0 && width <= 8192) {
    for (int row = begin[0]; row < end[0]; ++row) {
      if (row >= rows) {
        continue;
      }
      float128 ss = {0.0f, 0.0f};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        const int5 pos = {k, row, 0, 0, 0};
        const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, x));
        const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, residual));
        const float128 sum = {a.v1 + b.v1, a.v2 + b.v2};
        const bfloat128 rounded = convert_float128_to_bfloat128(sum, SW_RHNE);
        saved[k >> 7] = rounded;
        v_bf16_st_tnsr(pos, residual_out, rounded);
        ss = v_bf16_mac_acc32_b(rounded, rounded, ss);
      }
      const float64 total_sq = norm_sum_squares(ss);
      const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_width_v + epsilon);
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        const int5 pos = {k, row, 0, 0, 0};
        const int5 gpos = {k, 0, 0, 0, 0};
        const float128 val = v_convert_bf16_to_f32_all_b(saved[k >> 7]);
        const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gpos, gamma));
        v_bf16_st_tnsr(pos, norm_out,
                       res_norm_scale_to_bf16(val, inv_rms, w, weight_offset, two_step));
      }
    }
    return;
  }

  // General fallback for non-128-aligned widths or D > 8192
  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= rows) {
      continue;
    }
    float128 ss = {0.0f, 0.0f};
    for (int k = 0; k < width; k += 128) {
      const int5 pos = {k, row, 0, 0, 0};
      const int valid = s_i32_min(width - k, 128);
      const char cnt = (char)(valid - 1);
      const float128 a = v_convert_bf16_to_f32_all_b(
          (valid == 128) ? v_bf16_ld_tnsr_b(pos, x) : v_bf16_ld_tnsr_partial_b(pos, x, cnt, 0));
      const float128 b = v_convert_bf16_to_f32_all_b(
          (valid == 128) ? v_bf16_ld_tnsr_b(pos, residual) : v_bf16_ld_tnsr_partial_b(pos, residual, cnt, 0));
      const float128 sum = {a.v1 + b.v1, a.v2 + b.v2};
      const bfloat128 rounded = convert_float128_to_bfloat128(sum, SW_RHNE);
      // P1-18: Store residual_out during pass 1 ONLY when cached in saved[] (k < 8192).
      // For k >= 8192, defer the residual_out store to pass 2 and recompute x + residual
      // so we NEVER reload a line we just wrote (even when residual_out aliases residual!).
      if (k < 8192) {
        saved[k >> 7] = rounded;
        if (valid == 128) {
          v_bf16_st_tnsr(pos, residual_out, rounded);
        } else {
          v_bf16_st_tnsr_partial(pos, residual_out, rounded, cnt, 0);
        }
      }
      if (valid == 128) {
        ss = v_bf16_mac_acc32_b(rounded, rounded, ss);
      } else {
        const float128 rf = convert_bfloat128_to_float128(rounded, SW_LINEAR);
        const int64 lanes = (int64)read_lane_id_4b_b();
        const float64 r0 = v_f32_sel_less_i32_b(lanes, valid, rf.v1, 0.0f);
        const float64 r1 = v_f32_sel_less_i32_b(lanes + 64, valid, rf.v2, 0.0f);
        ss.v1 = v_f32_mac_b(r0, r0, ss.v1, 0);
        ss.v2 = v_f32_mac_b(r1, r1, ss.v2, 0);
      }
    }
    const float64 total_sq = norm_sum_squares(ss);
    const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_width_v + epsilon);
    for (int k = 0; k < width; k += 128) {
      const int5 pos = {k, row, 0, 0, 0};
      const int5 gpos = {k, 0, 0, 0, 0};
      const int valid = s_i32_min(width - k, 128);
      const char cnt = (char)(valid - 1);
      bfloat128 r_bf;
      if (k < 8192) {
        r_bf = saved[k >> 7];
      } else {
        const float128 a = v_convert_bf16_to_f32_all_b(
            (valid == 128) ? v_bf16_ld_tnsr_b(pos, x) : v_bf16_ld_tnsr_partial_b(pos, x, cnt, 0));
        const float128 b = v_convert_bf16_to_f32_all_b(
            (valid == 128) ? v_bf16_ld_tnsr_b(pos, residual) : v_bf16_ld_tnsr_partial_b(pos, residual, cnt, 0));
        r_bf = convert_float128_to_bfloat128((float128){a.v1 + b.v1, a.v2 + b.v2}, SW_RHNE);
        if (valid == 128) {
          v_bf16_st_tnsr(pos, residual_out, r_bf);
        } else {
          v_bf16_st_tnsr_partial(pos, residual_out, r_bf, cnt, 0);
        }
      }
      const float128 val = v_convert_bf16_to_f32_all_b(r_bf);
      const float128 w = v_convert_bf16_to_f32_all_b(
          (valid == 128) ? v_bf16_ld_tnsr_b(gpos, gamma) : v_bf16_ld_tnsr_partial_b(gpos, gamma, cnt, 0));
      const bfloat128 out_bf = res_norm_scale_to_bf16(val, inv_rms, w, weight_offset, two_step);
      if (valid == 128) {
        v_bf16_st_tnsr(pos, norm_out, out_bf);
      } else {
        v_bf16_st_tnsr_partial(pos, norm_out, out_bf, cnt, 0);
      }
    }
  }
}
