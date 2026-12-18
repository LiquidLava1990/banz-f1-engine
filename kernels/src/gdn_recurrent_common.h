// SPDX-License-Identifier: Apache-2.0
// Pure-VPU Gated Delta Net recurrence helpers (4-row packed horizontal reduction,
// 128-row / 256B cache-line aligned decode streaming, 0 VRF spills).
#ifndef GAUDIRT_GENERIC_DENSE_GDN_RECURRENT_COMMON_H
#define GAUDIRT_GENERIC_DENSE_GDN_RECURRENT_COMMON_H

#include "../common/tpc_math_safe.h"

static inline float128 load_state_row_128(tensor ssm_in, int v_row, int hv, int slot, int K) {
#ifdef GDN_STATE_BF16
  int5 pos = {0, v_row, hv, slot, 0};
  if (K == 128) {
    return convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(pos, ssm_in), SW_LINEAR);
  }
  return convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b(pos, ssm_in, (char)(K - 1), 0), SW_LINEAR);
#else
  int5 pos0 = {0, v_row, hv, slot, 0};
  if (K == 128) {
    float64 a = v_f32_ld_tnsr_b(pos0, ssm_in);
    float64 b = v_f32_ld_tnsr_b((int5){64, v_row, hv, slot, 0}, ssm_in);
    return (float128){a, b};
  }
  const int c0 = s_i32_min(64, K) - 1;
  float64 a = (c0 == 63) ? v_f32_ld_tnsr_b(pos0, ssm_in)
                         : v_f32_ld_tnsr_partial_b(pos0, ssm_in, (char)c0, 0);
  float64 b = (float64)0.0f;
  if (K > 64) {
    const int c1 = K - 64 - 1;
    int5 pos1 = {64, v_row, hv, slot, 0};
    b = (c1 == 63) ? v_f32_ld_tnsr_b(pos1, ssm_in)
                   : v_f32_ld_tnsr_partial_b(pos1, ssm_in, (char)c1, 0);
  }
  return (float128){a, b};
#endif
}

static inline void store_state_row_128(tensor ssm_out, int v_row, int hv, int slot, int K,
                                       float64 a, float64 b) {
#ifdef GDN_STATE_BF16
  int5 pos = {0, v_row, hv, slot, 0};
  bfloat128 bf = convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE);
  if (K == 128) {
    v_bf16_st_tnsr(pos, ssm_out, bf);
  } else {
    v_bf16_st_tnsr_partial(pos, ssm_out, bf, (char)(K - 1), 0);
  }
#else
  int5 pos0 = {0, v_row, hv, slot, 0};
  if (K == 128) {
    v_f32_st_tnsr(pos0, ssm_out, a);
    v_f32_st_tnsr((int5){64, v_row, hv, slot, 0}, ssm_out, b);
    return;
  }
  const int c0 = s_i32_min(64, K) - 1;
  if (c0 == 63) {
    v_f32_st_tnsr(pos0, ssm_out, a);
  } else {
    v_f32_st_tnsr_partial(pos0, ssm_out, a, (char)c0, 0);
  }
  if (K > 64) {
    const int c1 = K - 64 - 1;
    int5 pos1 = {64, v_row, hv, slot, 0};
    if (c1 == 63) {
      v_f32_st_tnsr(pos1, ssm_out, b);
    } else {
      v_f32_st_tnsr_partial(pos1, ssm_out, b, (char)c1, 0);
    }
  }
#endif
}

// 4-way simultaneous 64-lane horizontal sum:
// Returns float64 where DG0=sum(s0), DG1=sum(s1), DG2=sum(s2), DG3=sum(s3).
static inline float64 tpc_gdn_reduce4_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                          uchar256 m_xor4, uchar256 m_xor2, uchar256 m_xor1) {
  const int sw_swap = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  float64 p01 = a01 + b01;

  float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 q = u + w;

  q = q + v_f32_mov_group_b(q, 0xffffffff, sw_swap, 0);
  q = q + v_f32_shuffle_b(q, m_xor4, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor2, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor1, 0, 0);
  return q;
}

// Pack [o0(DG0), o1(DG1), o2(DG2), o3(DG3)] into every 4-lane chunk [o0, o1, o2, o3].
static inline float64 tpc_gdn_pack4_mod4(float64 o4, uint64 mod4) {
  float64 b0 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  float64 b1 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 b2 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  float64 b3 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  float64 e = v_f32_sel_eq_u32_b(mod4, 0u, b0, b2);
  float64 o = v_f32_sel_eq_u32_b(mod4, 1u, b1, b3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, e, o);
}

// Process 4 rows of K==128 decode step (1 token): load -> decay -> dot k -> delta -> update ->
// store -> dot q -> return o4 = [o0(DG0), o1(DG1), o2(DG2), o3(DG3)].
static inline float64 tpc_gdn_decode_step4_k128(
    tensor ssm_in, tensor ssm_out, int v_base, int hv, int slot, int has_init,
    float64 q0, float64 q1, float64 k0, float64 k1, float64 decay0, float64 decay1,
    float64 beta_v, float64 v4, uchar256 m_xor4, uchar256 m_xor2, uchar256 m_xor1) {
  float64 h0a = 0.0f, h0b = 0.0f, h1a = 0.0f, h1b = 0.0f;
  float64 h2a = 0.0f, h2b = 0.0f, h3a = 0.0f, h3b = 0.0f;
  if (has_init != 0) {
    float128 r0 = load_state_row_128(ssm_in, v_base + 0, hv, slot, 128);
    float128 r1 = load_state_row_128(ssm_in, v_base + 1, hv, slot, 128);
    float128 r2 = load_state_row_128(ssm_in, v_base + 2, hv, slot, 128);
    float128 r3 = load_state_row_128(ssm_in, v_base + 3, hv, slot, 128);
    h0a = r0.v1; h0b = r0.v2;
    h1a = r1.v1; h1b = r1.v2;
    h2a = r2.v1; h2b = r2.v2;
    h3a = r3.v1; h3b = r3.v2;
  }
  h0a *= decay0; h0b *= decay1;
  h1a *= decay0; h1b *= decay1;
  h2a *= decay0; h2b *= decay1;
  h3a *= decay0; h3b *= decay1;

  float64 s0 = v_f32_mac_b(h0b, k1, h0a * k0, 0);
  float64 s1 = v_f32_mac_b(h1b, k1, h1a * k0, 0);
  float64 s2 = v_f32_mac_b(h2b, k1, h2a * k0, 0);
  float64 s3 = v_f32_mac_b(h3b, k1, h3a * k0, 0);
  float64 p4 = tpc_gdn_reduce4_f32(s0, s1, s2, s3, m_xor4, m_xor2, m_xor1);

  float64 d4 = (v4 - p4) * beta_v;
  float64 d0 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  float64 d1 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 d2 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  float64 d3 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

  h0a = v_f32_mac_b(k0, d0, h0a, 0); h0b = v_f32_mac_b(k1, d0, h0b, 0);
  h1a = v_f32_mac_b(k0, d1, h1a, 0); h1b = v_f32_mac_b(k1, d1, h1b, 0);
  h2a = v_f32_mac_b(k0, d2, h2a, 0); h2b = v_f32_mac_b(k1, d2, h2b, 0);
  h3a = v_f32_mac_b(k0, d3, h3a, 0); h3b = v_f32_mac_b(k1, d3, h3b, 0);

  store_state_row_128(ssm_out, v_base + 0, hv, slot, 128, h0a, h0b);
  store_state_row_128(ssm_out, v_base + 1, hv, slot, 128, h1a, h1b);
  store_state_row_128(ssm_out, v_base + 2, hv, slot, 128, h2a, h2b);
  store_state_row_128(ssm_out, v_base + 3, hv, slot, 128, h3a, h3b);

  float64 t0 = v_f32_mac_b(h0b, q1, h0a * q0, 0);
  float64 t1 = v_f32_mac_b(h1b, q1, h1a * q0, 0);
  float64 t2 = v_f32_mac_b(h2b, q1, h2a * q0, 0);
  float64 t3 = v_f32_mac_b(h3b, q1, h3a * q0, 0);
  return tpc_gdn_reduce4_f32(t0, t1, t2, t3, m_xor4, m_xor2, m_xor1);
}

#define GDN_LOAD_INIT_STATE_8ROWS() do { \
  if (has_init != 0) { \
    if (v_cnt > 0) { float128 r = load_state_row_128(ssm_in, v0 + 0, hv, slot, K); h0a = r.v1; h0b = r.v2; } \
    if (v_cnt > 1) { float128 r = load_state_row_128(ssm_in, v0 + 1, hv, slot, K); h1a = r.v1; h1b = r.v2; } \
    if (v_cnt > 2) { float128 r = load_state_row_128(ssm_in, v0 + 2, hv, slot, K); h2a = r.v1; h2b = r.v2; } \
    if (v_cnt > 3) { float128 r = load_state_row_128(ssm_in, v0 + 3, hv, slot, K); h3a = r.v1; h3b = r.v2; } \
    if (v_cnt > 4) { float128 r = load_state_row_128(ssm_in, v0 + 4, hv, slot, K); h4a = r.v1; h4b = r.v2; } \
    if (v_cnt > 5) { float128 r = load_state_row_128(ssm_in, v0 + 5, hv, slot, K); h5a = r.v1; h5b = r.v2; } \
    if (v_cnt > 6) { float128 r = load_state_row_128(ssm_in, v0 + 6, hv, slot, K); h6a = r.v1; h6b = r.v2; } \
    if (v_cnt > 7) { float128 r = load_state_row_128(ssm_in, v0 + 7, hv, slot, K); h7a = r.v1; h7b = r.v2; } \
  } \
} while (0)

#define GDN_STORE_FINAL_STATE_8ROWS() do { \
  if (v_cnt > 0) store_state_row_128(ssm_out, v0 + 0, hv, slot, K, h0a, h0b); \
  if (v_cnt > 1) store_state_row_128(ssm_out, v0 + 1, hv, slot, K, h1a, h1b); \
  if (v_cnt > 2) store_state_row_128(ssm_out, v0 + 2, hv, slot, K, h2a, h2b); \
  if (v_cnt > 3) store_state_row_128(ssm_out, v0 + 3, hv, slot, K, h3a, h3b); \
  if (v_cnt > 4) store_state_row_128(ssm_out, v0 + 4, hv, slot, K, h4a, h4b); \
  if (v_cnt > 5) store_state_row_128(ssm_out, v0 + 5, hv, slot, K, h5a, h5b); \
  if (v_cnt > 6) store_state_row_128(ssm_out, v0 + 6, hv, slot, K, h6a, h6b); \
  if (v_cnt > 7) store_state_row_128(ssm_out, v0 + 7, hv, slot, K, h7a, h7b); \
} while (0)

#endif
