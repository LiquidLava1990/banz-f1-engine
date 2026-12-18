#ifndef BANZ_DSV4_LANES_H
#define BANZ_DSV4_LANES_H
// Banz F1 Engine: lane helpers shared by the DeepSeek V4.1 kernels (banz_dsv4_*).
//   - Butterfly reductions over all 64 lanes or inside each 16-lane dual group; the result lands in every lane.
//   - Exact act_quant(x, 32, "ue8m0") fake quant: E4M3FN codes (max 448, ties to even, subnormals kept) times one
//     power-of-two scale per 32 values, returned as the dequantized FP32 values (exact in BF16).
// A 128-value BF16 chunk converted without SW_LINEAR holds even values in v1 and odd values in v2, so value block b
// (32 values) is dual group b of both halves: one dual-group reduction gives its absolute maximum.
// Pure VPU: no SFU LUT, no .rodata.

#include "tpc_math_safe.h"

#ifndef DSV4_UNROLL
#define DSV4_UNROLL _Pragma("unroll")
#endif

#define DSV4_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)
#define DSV4_FADD(a, b) ((a) + (b))

// Shuffle mask: every lane reads the lane whose index differs in `bit` inside its 8-lane group.
static inline uchar256 dsv4_xor_mask(unsigned int bit) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | ((lid & 7u) ^ bit);
  return (uchar256)(sel * 0x01010101u);
}

#define DSV4_DG_REDUCE(name, OP)                                                  \
  static inline float64 name(float64 x) {                                         \
    x = OP(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));               \
    x = OP(x, v_f32_shuffle_b(x, dsv4_xor_mask(4u), 0, 0));                       \
    x = OP(x, v_f32_shuffle_b(x, dsv4_xor_mask(2u), 0, 0));                       \
    return OP(x, v_f32_shuffle_b(x, dsv4_xor_mask(1u), 0, 0));                    \
  }
#define DSV4_ALL_REDUCE(name, dg, OP)                                                          \
  static inline float64 name(float64 x) {                                                      \
    x = OP(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));   \
    x = OP(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));   \
    return dg(x);                                                                              \
  }
DSV4_DG_REDUCE(dsv4_dg_max, v_f32_max_b)
DSV4_DG_REDUCE(dsv4_dg_min, v_f32_min_b)
DSV4_DG_REDUCE(dsv4_dg_add, DSV4_FADD)
DSV4_ALL_REDUCE(dsv4_all_max, dsv4_dg_max, v_f32_max_b)
DSV4_ALL_REDUCE(dsv4_all_min, dsv4_dg_min, v_f32_min_b)
DSV4_ALL_REDUCE(dsv4_all_add, dsv4_dg_add, DSV4_FADD)

// INT32 reductions over all 64 lanes (the live router's mrf_red_*_i32 sequence); the result lands in every lane.
#define DSV4_ALL_REDUCE_I32(name, OP)                                                          \
  static inline int64 name(int64 x) {                                                          \
    x = OP(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));   \
    x = OP(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));   \
    x = OP(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));                            \
    x = OP(x, v_i32_shuffle_b(x, dsv4_xor_mask(4u), 0, 0));                                    \
    x = OP(x, v_i32_shuffle_b(x, dsv4_xor_mask(2u), 0, 0));                                    \
    return OP(x, v_i32_shuffle_b(x, dsv4_xor_mask(1u), 0, 0));                                 \
  }
DSV4_ALL_REDUCE_I32(dsv4_all_max_i32, v_i32_max_b)
DSV4_ALL_REDUCE_I32(dsv4_all_min_i32, v_i32_min_b)

// a / b for b > 0 (finite below 2^125, +inf or NaN): reciprocal estimate, then one fused Newton correction of the
// quotient, which lands on the IEEE quotient except in rare double-rounding cases. When b or the quotient is
// inf or NaN the correction is skipped (it would compute 0 * inf), so x / inf = 0, inf / inf = NaN and NaN stays NaN.
static inline float64 dsv4_div(float64 a, float64 b) {
  const float64 r = tpc_rcp_nonneg_f32(b);
  const float64 q = a * r;
  const float64 e = v_f32_mac_b(-q, b, a, 0);
  const float64 c = v_f32_mac_b(e, r, q, 0);
  const float64 c_b = v_f32_sel_grt_u32_b((uint64)b & 0x7FFFFFFFu, 0x7F7FFFFFu, q, c);
  return v_f32_sel_grt_u32_b((uint64)q & 0x7FFFFFFFu, 0x7F7FFFFFu, q, c_b);
}

// Biased exponent of 2^ceil(log2(max(amax, 1e-4) * (1/448))), kernel.py fast_round_scale bit for bit.
static inline uint64 dsv4_q32_exp(float64 amax) {
  const float64 t = v_f32_max_b(amax, 1e-4f) * (1.0f / 448.0f);
  const uint64 tb = (uint64)t;
  return ((tb >> 23u) & 0xFFu) + v_u32_sel_grt_u32_b(tb & 0x7FFFFFu, 0u, 1u, 0u);
}

// Nearest E4M3FN value of v (|v| <= 448), ties to even, sign kept (also on zero): add and remove 1.5 * 2^(E+20),
// which leaves 3 mantissa bits for exponent E (E clamped to -6, the E4M3 subnormal step 2^-9).
static inline float64 dsv4_round_e4m3(float64 v) {
  const uint64 vb = (uint64)v;
  const uint64 ab = vb & 0x7FFFFFFFu;
  const uint64 eb = v_u32_sel_grt_u32_b(ab >> 23u, 121u, ab >> 23u, 121u);
  const float64 magic = (float64)(((eb + 20u) << 23u) | 0x400000u);
  const float64 up = (float64)ab + magic;
  const float64 r = up - magic;
  return (float64)((uint64)r | (vb & 0x80000000u));
}

// Fake quant of one 64-lane half whose lanes carry the biased scale exponent e of their block.
static inline float64 dsv4_q32_half(float64 x, uint64 e) {
  const float64 s = (float64)(e << 23u);
  const float64 inv = (float64)((254u - e) << 23u);
  const float64 v = v_f32_min_b(v_f32_max_b(x * inv, -448.0f), 448.0f);
  return dsv4_round_e4m3(v) * s;
}

// act_quant(x, 32, "ue8m0") of one interleaved 128-value chunk (see the header note on the lane layout).
static inline float128 dsv4_q32_chunk(float128 x) {
  const float64 amax = dsv4_dg_max(v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2)));
  const uint64 e = dsv4_q32_exp(amax);
  x.v1 = dsv4_q32_half(x.v1, e);
  x.v2 = dsv4_q32_half(x.v2, e);
  return x;
}

#endif
