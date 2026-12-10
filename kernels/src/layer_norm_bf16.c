// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU LayerNorm (BF16, weight + optional bias)
// for GLM-5.3-Flash DSA Lightning Indexer `indexer.k_norm` (`D = 128, eps = 1e-6`)
// and general hidden widths (`D >= 1`, including non-128 tails).
//
// Matches `GLM53_EXACT_MATH_CONTRACT.md` Sections 0.4, 4, 5.3, 9.1 and PyTorch `F.layer_norm`:
//   mu[r]  = (1 / D) * sum_{d=0..D-1} f32(x[d, r])
//   dx[d]  = f32(x[d, r]) - mu[r]
//   var[r] = (1 / D) * sum_{d=0..D-1} dx[d]^2                (centered 2-pass; no cancellation!)
//   inv[r] = rsqrt(var[r] + eps)                             (pure-VPU refined rsqrt, < 1 ULP)
//   y[d,r] = bf16_rhne(dx[d] * inv[r] * f32(gamma[d]) + (has_bias ? f32(beta[d]) : 0.0f))
//
// Safety & ISA guarantees:
//   * Strictly LUT-free: pure-VPU 6-step butterfly add reductions + `tpc_math_safe.h`
//     (ZERO `v_f32_reduce_*` / `lookup_1c/2c` / `calc_fp_special` -> `.tpc_metadata[4] == 0x00`).
//   * Lane-local `v_convert_bf16_to_f32_all_b` <-> `convert_float128_to_bfloat128(..., SW_RHNE)`
//     operating on standard linear BF16 checkpoint layout (zero `SW_LINEAR` shuffles!).
//   * Dedicated VRF-resident fast path for `D == 128`: hoists `gamma` and `beta` once outside
//     the row loop and reads `x` only ONCE from HBM per row.
//   * Zero `SW_L0CS` on stores, zero `.rodata`, explicit `0` element-offset on all `*_partial`
//     ops, zero scalar global loads, zero regalloc spills.
//
// Tensor 0 (x):        BF16 [D, rows]   input activations
// Tensor 1 (gamma):    BF16 [D]         scale weight (`indexer.k_norm.weight`)
// Tensor 2 (beta):     BF16 [D]         additive bias (`indexer.k_norm.bias`; unused if has_bias==0)
// Tensor 3 (norm_out): BF16 [D, rows]   normalized output (may alias x)
// SRF 0 (epsilon):     float            variance floor (1e-6f for GLM DSA `indexer.k_norm`)
// SRF 1 (has_bias):    int              non-zero = add `beta`, 0 = weight only
// Grid:                [rows]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c layer_norm_bf16.c -o layer_norm_bf16.o

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly FP32 add reduction (ZERO SFU LUTs -> Direct-SCAL safe).
static inline float64 ln_reduce_add_f32_nolut(float64 x,
                                              uchar256 m4,
                                              uchar256 m2,
                                              uchar256 m1) {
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

static inline float64 ln_refined_rsqrt(float64 value) {
  const float64 est = tpc_rsqrt_f32_safe(value);
  const uint64 vbits = (uint64)value;
  const uint64 vabs = vbits & 0x7fffffffu;
  const float64 sq = est * est;
  const float64 sq_err = v_f32_mac_b(est, est, -sq, 0);
  const float64 err = v_f32_mac_b(-value, sq, 1.0f, 0) - value * sq_err;
  float64 ref = v_f32_mac_b(est * 0.5f, err, est, 0);
  ref = v_f32_sel_eq_f32_b(value, 0.0f, est, ref);
  ref = v_f32_sel_less_f32_b(value, 0.0f, est, ref);
  ref = v_f32_sel_eq_u32_b(vbits, 0x7f800000u, 0.0f, ref);
  return v_f32_sel_grt_u32_b(vabs, 0x7f800000u, value, ref);
}

static inline float64 ln_compensated_sum(float64 s0,
                                         float64 s1,
                                         uchar256 m4,
                                         uchar256 m2,
                                         uchar256 m1) {
  const float64 lanes = s0 + s1;
  const float64 e0 = (s0 - lanes) + s1;
  const float64 e1 = (s1 - lanes) + s0;
  const float64 join_err = v_f32_sel_geq_f32_b(s0, s1, e0, e1);
  const float64 total = ln_reduce_add_f32_nolut(lanes, m4, m2, m1);
  float64 resid = ln_reduce_add_f32_nolut((lanes - total * (1.0f / 64.0f)) + join_err,
                                          m4, m2, m1);
  resid = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000u), 0.0f, resid);
  return total + resid;
}

void main(tensor x,
          tensor gamma,
          tensor beta,
          tensor norm_out,
          float epsilon,
          int has_bias) {
  int width = s_i32_min(get_dim_size(x, 0),
                        s_i32_min(get_dim_size(gamma, 0), get_dim_size(norm_out, 0)));
  if (has_bias != 0) {
    width = s_i32_min(width, get_dim_size(beta, 0));
  }
  const int rows = s_i32_min(get_dim_size(x, 1), get_dim_size(norm_out, 1));
  if (width <= 0 || rows <= 0) {
    return;
  }

  const float eps = s_f32_max(epsilon, 0.0f);
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int r_begin = begin[0];
  const int r_end   = s_i32_min(end[0], rows);
  if (r_begin >= r_end) {
    return;
  }

  // Single-load VRF-resident fast path for D == 128 (GLM DSA `indexer.k_norm`).
  if (width == 128) {
    const float128 wg = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma));
    float64 b0 = 0.0f;
    float64 b1 = 0.0f;
    if (has_bias != 0) {
      const float128 wb = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, beta));
      b0 = wb.v1;
      b1 = wb.v2;
    }
    const float inv128 = 0.0078125f; // exact 1/128

    #pragma clang loop unroll(disable)
    for (int r = r_begin; r < r_end; ++r) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, x));
      const float64 mu = ln_compensated_sum(xf.v1, xf.v2, m4, m2, m1) * inv128;
      const float64 d0 = xf.v1 - mu;
      const float64 d1 = xf.v2 - mu;
      const float64 var = ln_compensated_sum(d0 * d0, d1 * d1, m4, m2, m1) * inv128;
      const float64 inv = ln_refined_rsqrt(var + eps);
      const float64 y0 = v_f32_mac_b(d0 * inv, wg.v1, b0, 0);
      const float64 y1 = v_f32_mac_b(d1 * inv, wg.v2, b1, 0);
      const float128 yf = {y0, y1};
      v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128(yf, SW_RHNE));
    }
    return;
  }

  // General streaming path for arbitrary width >= 1 (including non-128 tails, 0 VLM usage).
  const float64 inv_w = tpc_rcp_nonneg_f32((float64)(float)width);
  const int full_end = width & ~127;
  const int tail = width - full_end;
  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 even_idx = lane + lane;
  const int64 odd_idx  = even_idx + 1;

  #pragma clang loop unroll(disable)
  for (int r = r_begin; r < r_end; ++r) {
    // Pass 1: mean
    float64 sum0 = 0.0f;
    float64 sum1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < full_end; k += 128) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, x));
      sum0 = sum0 + xf.v1;
      sum1 = sum1 + xf.v2;
    }
    if (tail > 0) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_partial_b((int5){full_end, r, 0, 0, 0}, x, (char)(tail - 1), 0));
      sum0 = sum0 + v_f32_sel_less_i32_b(even_idx, tail, xf.v1, 0.0f);
      sum1 = sum1 + v_f32_sel_less_i32_b(odd_idx, tail, xf.v2, 0.0f);
    }
    const float64 mu = ln_compensated_sum(sum0, sum1, m4, m2, m1) * inv_w;

    // Pass 2: centered variance
    float64 vs0 = 0.0f;
    float64 vs1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < full_end; k += 128) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, x));
      const float64 d0 = xf.v1 - mu;
      const float64 d1 = xf.v2 - mu;
      vs0 = v_f32_mac_b(d0, d0, vs0, 0);
      vs1 = v_f32_mac_b(d1, d1, vs1, 0);
    }
    if (tail > 0) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_partial_b((int5){full_end, r, 0, 0, 0}, x, (char)(tail - 1), 0));
      const float64 d0 = v_f32_sel_less_i32_b(even_idx, tail, xf.v1 - mu, 0.0f);
      const float64 d1 = v_f32_sel_less_i32_b(odd_idx, tail, xf.v2 - mu, 0.0f);
      vs0 = v_f32_mac_b(d0, d0, vs0, 0);
      vs1 = v_f32_mac_b(d1, d1, vs1, 0);
    }
    const float64 var = ln_compensated_sum(vs0, vs1, m4, m2, m1) * inv_w;
    const float64 inv = ln_refined_rsqrt(var + eps);

    // Pass 3: normalize + affine gamma/beta + BF16 RHNE store
    #pragma clang loop unroll(disable)
    for (int k = 0; k < full_end; k += 128) {
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, x));
      const float128 wg = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma));
      float64 b0 = 0.0f;
      float64 b1 = 0.0f;
      if (has_bias != 0) {
        const float128 wb = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, beta));
        b0 = wb.v1;
        b1 = wb.v2;
      }
      const float128 yf = {
          v_f32_mac_b((xf.v1 - mu) * inv, wg.v1, b0, 0),
          v_f32_mac_b((xf.v2 - mu) * inv, wg.v2, b1, 0),
      };
      v_bf16_st_tnsr((int5){k, r, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128(yf, SW_RHNE));
    }
    if (tail > 0) {
      const char tc = (char)(tail - 1);
      const float128 xf = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_partial_b((int5){full_end, r, 0, 0, 0}, x, tc, 0));
      const float128 wg = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_partial_b((int5){full_end, 0, 0, 0, 0}, gamma, tc, 0));
      float64 b0 = 0.0f;
      float64 b1 = 0.0f;
      if (has_bias != 0) {
        const float128 wb = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_partial_b((int5){full_end, 0, 0, 0, 0}, beta, tc, 0));
        b0 = wb.v1;
        b1 = wb.v2;
      }
      const float128 yf = {
          v_f32_mac_b((xf.v1 - mu) * inv, wg.v1, b0, 0),
          v_f32_mac_b((xf.v2 - mu) * inv, wg.v2, b1, 0),
      };
      v_bf16_st_tnsr_partial((int5){full_end, r, 0, 0, 0}, norm_out,
                             convert_float128_to_bfloat128(yf, SW_RHNE), tc, 0);
    }
  }
}
