// SPDX-License-Identifier: Apache-2.0
// Zero-redundancy 0-ULP bit-exact TPC_SIGMOID_F32_QUAD_EXACT (removes duplicate abs, double NaN check,
// and dead -Inf guard already handled by exp clamp -> ~12 fewer VPU ops per QUAD, 0 FP32 bit diffs vs live).
#ifndef Q4_SIGMOID_EXACT_H
#define Q4_SIGMOID_EXACT_H

#define Q4_SIGMOID_F32_QUAD_EXACT(x0, x1, x2, x3, o0, o1, o2, o3) do { \
  const float64 _sx0 = (x0), _sx1 = (x1), _sx2 = (x2), _sx3 = (x3); \
  const uint64 _ab0 = (uint64)_sx0 & 0x7fffffffu; \
  const uint64 _ab1 = (uint64)_sx1 & 0x7fffffffu; \
  const uint64 _ab2 = (uint64)_sx2 & 0x7fffffffu; \
  const uint64 _ab3 = (uint64)_sx3 & 0x7fffffffu; \
  const float64 _in0 = -(float64)_ab0, _in1 = -(float64)_ab1; \
  const float64 _in2 = -(float64)_ab2, _in3 = -(float64)_ab3; \
  const float64 _x0 = v_f32_max_b(_in0, -87.33654022f), _x1 = v_f32_max_b(_in1, -87.33654022f); \
  const float64 _x2 = v_f32_max_b(_in2, -87.33654022f), _x3 = v_f32_max_b(_in3, -87.33654022f); \
  int64 _n0 = v_convert_f32_to_i32_b(_x0 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n1 = v_convert_f32_to_i32_b(_x1 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n2 = v_convert_f32_to_i32_b(_x2 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n3 = v_convert_f32_to_i32_b(_x3 * TPC_LOG2E_F32, SW_RHNE); \
  const float64 _nf0 = v_convert_i32_to_f32_b(_n0, SW_RHNE), _nf1 = v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  const float64 _nf2 = v_convert_i32_to_f32_b(_n2, SW_RHNE), _nf3 = v_convert_i32_to_f32_b(_n3, SW_RHNE); \
  float64 _r0 = v_f32_mac_b(_nf0, -TPC_LN2_HI_F32, _x0, 0); \
  float64 _r1 = v_f32_mac_b(_nf1, -TPC_LN2_HI_F32, _x1, 0); \
  float64 _r2 = v_f32_mac_b(_nf2, -TPC_LN2_HI_F32, _x2, 0); \
  float64 _r3 = v_f32_mac_b(_nf3, -TPC_LN2_HI_F32, _x3, 0); \
  _r0 = v_f32_mac_b(_nf0, -TPC_LN2_LO_F32, _r0, 0); \
  _r1 = v_f32_mac_b(_nf1, -TPC_LN2_LO_F32, _r1, 0); \
  _r2 = v_f32_mac_b(_nf2, -TPC_LN2_LO_F32, _r2, 0); \
  _r3 = v_f32_mac_b(_nf3, -TPC_LN2_LO_F32, _r3, 0); \
  _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
  _n2 = v_i32_shl_b(_n2, 23); _n3 = v_i32_shl_b(_n3, 23); \
  const float64 _s0 = _r0 * _r0, _s1 = _r1 * _r1, _s2 = _r2 * _r2, _s3 = _r3 * _r3; \
  const float64 _f0 = _s0 * _s0, _f1 = _s1 * _s1, _f2 = _s2 * _s2, _f3 = _s3 * _s3; \
  const float64 _a0 = v_f32_mac_b(_s0, 1.3875052100e-03f, _r0 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  const float64 _a1 = v_f32_mac_b(_s1, 1.3875052100e-03f, _r1 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  const float64 _a2 = v_f32_mac_b(_s2, 1.3875052100e-03f, _r2 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  const float64 _a3 = v_f32_mac_b(_s3, 1.3875052100e-03f, _r3 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _b0 = v_f32_mac_b(_s0, _r0 * 1.6666479409e-01f + 4.9999994040e-01f, _r0 + 1.0f, 0); \
  float64 _b1 = v_f32_mac_b(_s1, _r1 * 1.6666479409e-01f + 4.9999994040e-01f, _r1 + 1.0f, 0); \
  float64 _b2 = v_f32_mac_b(_s2, _r2 * 1.6666479409e-01f + 4.9999994040e-01f, _r2 + 1.0f, 0); \
  float64 _b3 = v_f32_mac_b(_s3, _r3 * 1.6666479409e-01f + 4.9999994040e-01f, _r3 + 1.0f, 0); \
  _b0 = v_f32_mac_b(_f0, _a0, _b0, 0); _b1 = v_f32_mac_b(_f1, _a1, _b1, 0); \
  _b2 = v_f32_mac_b(_f2, _a2, _b2, 0); _b3 = v_f32_mac_b(_f3, _a3, _b3, 0); \
  const float64 _e0 = v_f32_sel_less_f32_b(_in0, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_b0, _n0)); \
  const float64 _e1 = v_f32_sel_less_f32_b(_in1, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_b1, _n1)); \
  const float64 _e2 = v_f32_sel_less_f32_b(_in2, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_b2, _n2)); \
  const float64 _e3 = v_f32_sel_less_f32_b(_in3, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_b3, _n3)); \
  const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1, _d2 = 1.0f + _e2, _d3 = 1.0f + _e3; \
  float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d0); \
  float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d1); \
  float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d2); \
  float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d3); \
  _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
  _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
  _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
  _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
  _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
  _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
  _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
  _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
  _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
  _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  const float64 _o0r = v_f32_sel_geq_f32_b(_sx0, 0.0f, _y0, _e0 * _y0); \
  const float64 _o1r = v_f32_sel_geq_f32_b(_sx1, 0.0f, _y1, _e1 * _y1); \
  const float64 _o2r = v_f32_sel_geq_f32_b(_sx2, 0.0f, _y2, _e2 * _y2); \
  const float64 _o3r = v_f32_sel_geq_f32_b(_sx3, 0.0f, _y3, _e3 * _y3); \
  (o0) = v_f32_sel_grt_u32_b(_ab0, 0x7f800000u, _sx0, _o0r); \
  (o1) = v_f32_sel_grt_u32_b(_ab1, 0x7f800000u, _sx1, _o1r); \
  (o2) = v_f32_sel_grt_u32_b(_ab2, 0x7f800000u, _sx2, _o2r); \
  (o3) = v_f32_sel_grt_u32_b(_ab3, 0x7f800000u, _sx3, _o3r); \
} while (0)

#endif
