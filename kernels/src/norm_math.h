// SPDX-License-Identifier: Apache-2.0
#ifndef GAUDIRT_GENERIC_DENSE_NORM_MATH_H
#define GAUDIRT_GENERIC_DENSE_NORM_MATH_H

#include "../common/tpc_math_safe.h"

static inline float64 norm_sum_squares(float128 sums) {
  // Preserve low bits lost when joining the two accumulators and reducing lanes.
  float64 lanes = sums.v1 + sums.v2;
  float64 first_error = (sums.v1 - lanes) + sums.v2;
  float64 second_error = (sums.v2 - lanes) + sums.v1;
  float64 join_error = v_f32_sel_geq_f32_b(sums.v1, sums.v2, first_error, second_error);
  float64 total = v_f32_reduce_add(lanes);
  float64 residual = v_f32_reduce_add((lanes - total * (1.0f / 64.0f)) + join_error);
  residual = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000), 0.f, residual);
  return total + residual;
}

// Pure-VPU refined rsqrt (ZERO SFU LUTs -> keeps full 64 KiB VLM unlocked on Gaudi 2).
static inline float64 norm_refined_rsqrt(float64 value) {
  float64 estimate = tpc_rsqrt_f32_safe(value);
  uint64 vbits = (uint64)value;
  uint64 vabs = vbits & 0x7fffffffu;
  float64 square = estimate * estimate;
  float64 square_error = v_f32_mac_b(estimate, estimate, -square, 0);
  float64 error = v_f32_mac_b(-value, square, 1.f, 0) - value * square_error;
  float64 refined = v_f32_mac_b(estimate * 0.5f, error, estimate, 0);
  // Preserve exact special-value behavior (0, +Inf, <0 -> NaN, NaN passthrough).
  refined = v_f32_sel_eq_f32_b(value, 0.f, estimate, refined);
  refined = v_f32_sel_less_f32_b(value, 0.f, estimate, refined);
  refined = v_f32_sel_eq_u32_b(vbits, 0x7f800000u, 0.f, refined);
  return v_f32_sel_grt_u32_b(vabs, 0x7f800000u, value, refined);
}

#endif
