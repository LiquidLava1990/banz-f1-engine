// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused DeepSeek V4.1 KV Prep + Inverse-RoPE-Quant kernel.
//
// Modes in one compact ELF (pure VPU: 0 SFU LUTs, 0 B .rodata, 16 KiB VLM, 0 SW_L0CS on stores):
//   Mode 0 (mla_kv_norm + mla_kv_rope + mla_kv_act_quant -> 1 launch):
//     x      BF16 [D, R]              column slice of qkv_a (arbitrary dim-1 stride, e.g. 1792)
//     weight BF16 [D]                 RMSNorm weight
//     positions I32 [R]               per-row token position (< 0 or >= max_pos skips RoPE, still norms & quants)
//     table  F32  [table_w, max_pos]  64 cos then 64 sin per 128-wide block, right-aligned to tail
//     out    BF16 [D, R]              norm -> BF16 -> tail RoPE -> BF16 -> block-32 E4M3FN fake quant (UE8M0)
//     row_scale / col_scale (unread in Mode 0)
//     Index space: {R}.
//
//   Mode 4 (0 | 4, Mode 0 + fused mla_qkv_a_proj post-MME rescale):
//     Same as Mode 0, additionally applies `x = bf16((f32(x) * col_scale[c]) * row_scale[r])` on load
//     using optional trailing T5=row_scale (F32 [R]) and T6=col_scale (F32 [D]).
//
//   Mode 1 (attn_o_rope_inverse + attn_o_act_quant -> 1 launch):
//     x      BF16 [D, H, G, R]        attention output (may alias out in place)
//     weight (unread)
//     positions I32 [R]               per-row token position (< 0 or >= max_pos skips RoPE, still quants)
//     table  F32  [table_w, max_pos]  64 cos then 64 sin per 128-wide block, right-aligned to tail
//     out    BF16 [D, H, G, R]        tail RoPE (inverse when srf inverse != 0) -> BF16 -> block-32 E4M3FN fake quant
//     row_scale / col_scale (unread in Mode 1)
//     Index space: {H, R, G}.
//
//   Mode 3 (1 | 2, Mode 1 + direct per-(row, group) native FP8_143 + FP32 row_scale for attn_o_a_proj):
//     x      BF16 [D, H, G, R]        attention output (must be disjoint from out)
//     weight F32  [R, G]              reused as output per-(row, group) FP32 row_scale[r, g]
//     positions I32 [R]               per-row token position (< 0 or >= max_pos skips RoPE, still quants)
//     table  F32  [table_w, max_pos]  64 cos then 64 sin per 128-wide block, right-aligned to tail
//     out    FP8_143 [D, H, G, R]     direct native FP8_143 output (skips dead BF16 store)
//     row_scale / col_scale (unread in Mode 3)
//     Index space: {H, R, G} with box_size[0] == H (full H*D per-(row, group) reduction in 8 KiB VLM).
//
// Bit-for-bit identical (0 BF16 ULP) to the separate banz_dsv4_hc_norm_q32_bf16 (flags=2),
// rope_tail_bf16 (grouped=0), and fp8_fake_quant_b32_bf16 (scale_fmt=0) reference pipeline.

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define KVP_VLM_MAX_CHUNKS 32
#ifdef __TPC__
static __local__ bfloat128 g_kvp_w[KVP_VLM_MAX_CHUNKS];
static __local__ bfloat128 g_kvp_y[KVP_VLM_MAX_CHUNKS];
#else
static bfloat128 g_kvp_w[KVP_VLM_MAX_CHUNKS];
static bfloat128 g_kvp_y[KVP_VLM_MAX_CHUNKS];
#endif

static inline bfloat128 kvp_ld_bf16(int5 at, tensor t) {
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline float128 kvp_sq_acc(bfloat128 yb, float128 acc) {
#ifdef __TPC__
  return v_bf16_mac_acc32_b(yb, yb, acc);
#else
  const float128 y = convert_bfloat128_to_float128(yb, 0);
  acc.v1 = v_f32_mac_b(y.v1, y.v1, acc.v1, 0);
  acc.v2 = v_f32_mac_b(y.v2, y.v2, acc.v2, 0);
  return acc;
#endif
}

static inline float64 kvp_all_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 kvp_all_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, x));
}

static inline bfloat128 kvp_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 kvp_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Single-rounded FP32 -> round-to-odd BF16 matching `banz_dsv4_bf16_to_f8_row.c` bit-for-bit.
static inline bfloat128 kvp_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -240.0f), 240.0f);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -240.0f), 240.0f);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Exact post-MME rescale matching `banz_dsv4_bf16_to_f8_row.c` Mode 1 bit-for-bit (L0-cached col_scale).
static inline bfloat128 kvp_rescale_128(bfloat128 raw, int col, tensor col_scale, float64 rs_v) {
#ifdef __TPC__
  const float64 cs0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, col_scale, 0);
  const float64 cs1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, col_scale, 0);
#else
  const float64 cs0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, col_scale);
  const float64 cs1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, col_scale);
#endif
  const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
  float128 rf;
  rf.v1 = (xf.v1 * cs0) * rs_v;
  rf.v2 = (xf.v2 * cs1) * rs_v;
  return convert_float128_to_bfloat128(rf, SW_LINEAR | SW_RHNE);
}

static inline float64 kvp_up(float64 x) { return (float64)((uint64)x + 1u); }
static inline float64 kvp_dn(float64 x) { return (float64)((uint64)x - 1u); }

// Exact IEEE RN(a / d) for finite a >= 0 and integer d in [1, 2^24); +inf stays +inf.
static inline float64 kvp_div_rn(float64 a, float64 d, float64 r) {
  const float64 q0 = a * r;
  const float64 q = v_f32_mac_b(v_f32_mac_b(-q0, d, a, 0), r, q0, 0);
  const float64 up = kvp_up(q);
  const float64 dn = kvp_dn(q);
  const float64 e = v_f32_mac_b(-q, d, a, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, d * ((up - q) * 0.5f), up, q);
  const float64 rn = v_f32_sel_less_f32_b(e, -(d * ((q - dn) * 0.5f)), dn, pick);
  return v_f32_sel_eq_u32_b((uint64)a, 0x7F800000u, a, rn);
}

// Exact IEEE RN(sqrt(v)) for v in [2^-80, 2^126].
static inline float64 kvp_sqrt_rn(float64 v, float64 y) {
  const float64 h = 0.5f * y;
  const float64 s0 = v * y;
  const float64 s = v_f32_mac_b(v_f32_mac_b(-s0, s0, v, 0), h, s0, 0);
  const float64 up = kvp_up(s);
  const float64 dn = kvp_dn(s);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-s, up, v, 0), 0.0f, up, s);
  return v_f32_sel_leq_f32_b(v_f32_mac_b(-s, dn, v, 0), 0.0f, dn, pick);
}

// Exact IEEE RN(1 / s) for s in [2^-100, 2^100].
static inline float64 kvp_rcp_rn(float64 s, float64 r0) {
  const float64 r = v_f32_mac_b(v_f32_mac_b(-s, r0, 1.0f, 0), r0, r0, 0);
  const float64 up = kvp_up(r);
  const float64 dn = kvp_dn(r);
  const float64 e = v_f32_mac_b(-s, r, 1.0f, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, s * ((up - r) * 0.5f), up, r);
  return v_f32_sel_less_f32_b(e, -(s * ((r - dn) * 0.5f)), dn, pick);
}

// Exact rsqrt(mean(y^2) + eps) matching banz_dsv4_hc_norm_q32_bf16.c bit-for-bit.
static inline float64 kvp_rstd(float64 sumsq, float64 d, float64 inv_d_seed, float eps) {
  const float64 ms = kvp_div_rn(sumsq, d, inv_d_seed);
#ifdef __TPC__
  const float64 v = v_f32_add_b(ms, eps);
#else
  const float64 v = ms + eps;
#endif
  const float64 s = kvp_sqrt_rn(v, tpc_rsqrt_f32_safe(v));
  const float64 r = kvp_rcp_rn(s, tpc_rcp_nonneg_f32(s));
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, r);
}

// Exact RoPE rotation of one 128-BF16 chunk matching rope_tail_bf16.c bit-for-bit.
static inline bfloat128 kvp_rope_chunk(bfloat128 raw, float64 c, float64 s, int64 lane, int skip) {
  const float128 x = v_convert_bf16_to_f32_all_b(raw);
  const float64 even = x.v1 * c - x.v2 * s;
  const float64 odd = x.v2 * c + x.v1 * s;
  float128 y;
  if (skip > 0) {
    y.v1 = v_f32_sel_less_i32_b(lane, skip, x.v1, even);
    y.v2 = v_f32_sel_less_i32_b(lane, skip, x.v2, odd);
  } else {
    y.v1 = even;
    y.v2 = odd;
  }
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

// Exact block-32 E4M3FN UE8M0 fake quant of one 128-BF16 chunk matching fp8_fake_quant_b32_bf16.c.
static inline bfloat128 kvp_fq_1x(bfloat128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m4, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m2, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m1, 0, t);
  a = v_f32_max_b(a, t);
  const float64 ratio = v_f32_max_b(a, 1.0e-4f) * (1.0f / 448.0f);
  const float64 sc = (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)sc);
  const float64 a1 = v_f32_min_b(v_f32_abs_b(x.v1 * inv_s), 448.0f);
  const float64 a2 = v_f32_min_b(v_f32_abs_b(x.v2 * inv_s), 448.0f);
  const float64 g1 = v_f32_max_b((float64)((uint64)a1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2 = v_f32_max_b((float64)((uint64)a2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r1 = ((a1 + g1) - g1) * sc;
  const float64 r2 = ((a2 + g2) - g2) * sc;
  x.v1 = v_f32_form_fp_num_b(r1, x.v1, r1, 0);
  x.v2 = v_f32_form_fp_num_b(r2, x.v2, r2, 0);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// 4-way quad-interleaved block-32 E4M3FN UE8M0 fake quant (512 BF16 elems = 1 full KV/head row)
// directly from registers to stores (no intermediate HBM round-trip, 0 VLM spills, 0 SW_L0CS on stores).
static inline void kvp_fq_4x_st(bfloat128 v0, bfloat128 v1, bfloat128 v2, bfloat128 v3,
                                tensor out, int5 c0, int5 c1, int5 c2, int5 c3,
                                uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x0 = v_convert_bf16_to_f32_all_b(v0);
  float128 x1 = v_convert_bf16_to_f32_all_b(v1);
  float128 x2 = v_convert_bf16_to_f32_all_b(v2);
  float128 x3 = v_convert_bf16_to_f32_all_b(v3);

  float64 a0 = v_f32_abs_b(x0.v1);
  float64 t0 = v_f32_abs_b(x0.v2);
  float64 a1 = v_f32_abs_b(x1.v1);
  float64 t1 = v_f32_abs_b(x1.v2);
  float64 a2 = v_f32_abs_b(x2.v1);
  float64 t2 = v_f32_abs_b(x2.v2);
  float64 a3 = v_f32_abs_b(x3.v1);
  float64 t3 = v_f32_abs_b(x3.v2);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  t2 = v_f32_mov_group_b(a2, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  t3 = v_f32_mov_group_b(a3, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m4, 0, t0);
  t1 = v_f32_shuffle_b(a1, m4, 0, t1);
  t2 = v_f32_shuffle_b(a2, m4, 0, t2);
  t3 = v_f32_shuffle_b(a3, m4, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m2, 0, t0);
  t1 = v_f32_shuffle_b(a1, m2, 0, t1);
  t2 = v_f32_shuffle_b(a2, m2, 0, t2);
  t3 = v_f32_shuffle_b(a3, m2, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m1, 0, t0);
  t1 = v_f32_shuffle_b(a1, m1, 0, t1);
  t2 = v_f32_shuffle_b(a2, m1, 0, t2);
  t3 = v_f32_shuffle_b(a3, m1, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  a0 = v_f32_max_b(a0, 1.0e-4f);
  a1 = v_f32_max_b(a1, 1.0e-4f);
  a2 = v_f32_max_b(a2, 1.0e-4f);
  a3 = v_f32_max_b(a3, 1.0e-4f);

  a0 = a0 * (1.0f / 448.0f);
  a1 = a1 * (1.0f / 448.0f);
  a2 = a2 * (1.0f / 448.0f);
  a3 = a3 * (1.0f / 448.0f);

  const float64 s0 = (float64)(((uint64)a0 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s1 = (float64)(((uint64)a1 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s2 = (float64)(((uint64)a2 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s3 = (float64)(((uint64)a3 + 0x007FFFFFu) & 0x7F800000u);

  const float64 is0 = (float64)((uint64)0x7F000000u - (uint64)s0);
  const float64 is1 = (float64)((uint64)0x7F000000u - (uint64)s1);
  const float64 is2 = (float64)((uint64)0x7F000000u - (uint64)s2);
  const float64 is3 = (float64)((uint64)0x7F000000u - (uint64)s3);

  // Pair 0+1 (4 FP32 halves) then Pair 2+3 (4 FP32 halves) to stay well within VRF with 0 spills.
  float64 d0 = v_f32_min_b(v_f32_abs_b(x0.v1 * is0), 448.0f);
  float64 d1 = v_f32_min_b(v_f32_abs_b(x0.v2 * is0), 448.0f);
  float64 d2 = v_f32_min_b(v_f32_abs_b(x1.v1 * is1), 448.0f);
  float64 d3 = v_f32_min_b(v_f32_abs_b(x1.v2 * is1), 448.0f);

  float64 g0 = v_f32_max_b((float64)((uint64)d0 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g1 = v_f32_max_b((float64)((uint64)d1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g2 = v_f32_max_b((float64)((uint64)d2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g3 = v_f32_max_b((float64)((uint64)d3 & 0x7F800000u) * 1572864.0f, 24576.0f);

  d0 = ((d0 + g0) - g0) * s0;
  d1 = ((d1 + g1) - g1) * s0;
  d2 = ((d2 + g2) - g2) * s1;
  d3 = ((d3 + g3) - g3) * s1;

  x0.v1 = v_f32_form_fp_num_b(d0, x0.v1, d0, 0);
  x0.v2 = v_f32_form_fp_num_b(d1, x0.v2, d1, 0);
  x1.v1 = v_f32_form_fp_num_b(d2, x1.v1, d2, 0);
  x1.v2 = v_f32_form_fp_num_b(d3, x1.v2, d3, 0);

  v_bf16_st_tnsr(c0, out, convert_float128_to_bfloat128(x0, SW_RHNE));
  v_bf16_st_tnsr(c1, out, convert_float128_to_bfloat128(x1, SW_RHNE));

  float64 d4 = v_f32_min_b(v_f32_abs_b(x2.v1 * is2), 448.0f);
  float64 d5 = v_f32_min_b(v_f32_abs_b(x2.v2 * is2), 448.0f);
  float64 d6 = v_f32_min_b(v_f32_abs_b(x3.v1 * is3), 448.0f);
  float64 d7 = v_f32_min_b(v_f32_abs_b(x3.v2 * is3), 448.0f);

  float64 g4 = v_f32_max_b((float64)((uint64)d4 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g5 = v_f32_max_b((float64)((uint64)d5 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g6 = v_f32_max_b((float64)((uint64)d6 & 0x7F800000u) * 1572864.0f, 24576.0f);
  float64 g7 = v_f32_max_b((float64)((uint64)d7 & 0x7F800000u) * 1572864.0f, 24576.0f);

  d4 = ((d4 + g4) - g4) * s2;
  d5 = ((d5 + g5) - g5) * s2;
  d6 = ((d6 + g6) - g6) * s3;
  d7 = ((d7 + g7) - g7) * s3;

  x2.v1 = v_f32_form_fp_num_b(d4, x2.v1, d4, 0);
  x2.v2 = v_f32_form_fp_num_b(d5, x2.v2, d5, 0);
  x3.v1 = v_f32_form_fp_num_b(d6, x3.v1, d6, 0);
  x3.v2 = v_f32_form_fp_num_b(d7, x3.v2, d7, 0);

  v_bf16_st_tnsr(c2, out, convert_float128_to_bfloat128(x2, SW_RHNE));
  v_bf16_st_tnsr(c3, out, convert_float128_to_bfloat128(x3, SW_RHNE));
}

// 2-way pair-interleaved block-32 E4M3FN UE8M0 fake quant storing sanitized BF16 into VLM `g_kvp_y[vi..vi+1]`
// and returning updated `vmax_bf` (zero VRF spills, compact code size).
static inline bfloat128 kvp_fq_2x_vlm(bfloat128 v0, bfloat128 v1, int vi, bfloat128 vmax_bf,
                                      uchar256 m4, uchar256 m2, uchar256 m1) {
  v0 = kvp_sanitize_bf16(v0);
  v1 = kvp_sanitize_bf16(v1);
  float128 x0 = v_convert_bf16_to_f32_all_b(v0);
  float128 x1 = v_convert_bf16_to_f32_all_b(v1);

  float64 a0 = v_f32_max_b(v_f32_abs_b(x0.v1), v_f32_abs_b(x0.v2));
  float64 a1 = v_f32_max_b(v_f32_abs_b(x1.v1), v_f32_abs_b(x1.v2));

  float64 t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  float64 t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m4, 0, t0);
  t1 = v_f32_shuffle_b(a1, m4, 0, t1);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m2, 0, t0);
  t1 = v_f32_shuffle_b(a1, m2, 0, t1);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m1, 0, t0);
  t1 = v_f32_shuffle_b(a1, m1, 0, t1);
  a0 = v_f32_max_b(v_f32_max_b(a0, t0), 1.0e-4f) * (1.0f / 448.0f);
  a1 = v_f32_max_b(v_f32_max_b(a1, t1), 1.0e-4f) * (1.0f / 448.0f);

  const float64 s0  = (float64)(((uint64)a0 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s1  = (float64)(((uint64)a1 + 0x007FFFFFu) & 0x7F800000u);
  const float64 is0 = (float64)((uint64)0x7F000000u - (uint64)s0);
  const float64 is1 = (float64)((uint64)0x7F000000u - (uint64)s1);

  float64 d0 = v_f32_min_b(v_f32_abs_b(x0.v1 * is0), 448.0f);
  float64 d1 = v_f32_min_b(v_f32_abs_b(x0.v2 * is0), 448.0f);
  float64 d2 = v_f32_min_b(v_f32_abs_b(x1.v1 * is1), 448.0f);
  float64 d3 = v_f32_min_b(v_f32_abs_b(x1.v2 * is1), 448.0f);

  const float64 g0 = v_f32_max_b((float64)((uint64)d0 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g1 = v_f32_max_b((float64)((uint64)d1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2 = v_f32_max_b((float64)((uint64)d2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g3 = v_f32_max_b((float64)((uint64)d3 & 0x7F800000u) * 1572864.0f, 24576.0f);

  d0 = ((d0 + g0) - g0) * s0;
  d1 = ((d1 + g1) - g1) * s0;
  d2 = ((d2 + g2) - g2) * s1;
  d3 = ((d3 + g3) - g3) * s1;

  x0.v1 = v_f32_form_fp_num_b(d0, x0.v1, d0, 0);
  x0.v2 = v_f32_form_fp_num_b(d1, x0.v2, d1, 0);
  x1.v1 = v_f32_form_fp_num_b(d2, x1.v1, d2, 0);
  x1.v2 = v_f32_form_fp_num_b(d3, x1.v2, d3, 0);

  const bfloat128 q0 = kvp_sanitize_bf16(convert_float128_to_bfloat128(x0, SW_RHNE));
  const bfloat128 q1 = kvp_sanitize_bf16(convert_float128_to_bfloat128(x1, SW_RHNE));
  g_kvp_y[vi]     = q0;
  g_kvp_y[vi + 1] = q1;
  vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q0));
  return v_bf16_max_b(vmax_bf, v_bf16_abs_b(q1));
}

// Mode 0 / Mode 4: [Optional post-MME rescale] + RMSNorm + tail RoPE + block-32 E4M3FN fake quant (UE8M0).
static inline void kvp_run_mode0(tensor x, tensor weight, tensor positions, tensor table, tensor out,
                                 tensor row_scale, tensor col_scale, int do_rescale,
                                 float eps, int inverse, int rope_dim,
                                 uchar256 m4, uchar256 m2, uchar256 m1) {
  const int dim = get_dim_size(weight, 0);
  const int rows = get_dim_size(out, 1);
  const int pos_len = get_dim_size(positions, 0);
  const int table_width = get_dim_size(table, 0);
  const int max_pos = get_dim_size(table, 1);
  const int tail_start = dim - table_width;
  if (dim <= 0 || (dim & 127) != 0 || (int)get_dim_size(x, 0) != dim || (int)get_dim_size(out, 0) != dim ||
      rows <= 0 || table_width <= 0 || (table_width & 127) != 0 || tail_start < 0 || max_pos <= 0 ||
      rope_dim < 0 || rope_dim > table_width) {
    return;
  }
  if (do_rescale != 0 && ((int)get_dim_size(row_scale, 0) < rows || (int)get_dim_size(col_scale, 0) < dim)) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);
  if (begin[0] >= r_end) return;

  const int skip_pairs = (table_width - rope_dim) >> 1;
  const int64 lane = (int64)read_lane_id_4b_b();
  const float64 d_vec = (float)dim;
  const float64 inv_d_seed = tpc_rcp_nonneg_f32(d_vec);

  // Hot path: D == 512, table_width == 128 (all DeepSeek V4.1 mla_kv_norm/rope/act_quant layers).
  // All 4 input chunks stay in VRF across sumsq -> rstd -> norm -> rope -> q32 -> store (0 VLM y traffic).
  const int fast_512 = (dim == 512 && table_width == 128);
  const int use_cache = (!fast_512 && dim <= KVP_VLM_MAX_CHUNKS * 128);
  const int use_w_cache = (fast_512 || (begin[0] + 1 < r_end && use_cache));
  if (use_w_cache) {
    for (int col = 0; col < dim; col += 128) {
      g_kvp_w[col >> 7] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    }
  }

  for (int row = begin[0]; row < r_end; ++row) {
    float64 rs_v = (float64)1.0f;
    if (do_rescale != 0) {
      const float rs_s = s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, row_scale));
      rs_v = (float64)rs_s;
    }

    bfloat128 fb0 = 0, fb1 = 0, fb2 = 0, fb3 = 0;
    float128 ss0, ss1, ss2, ss3;
    ss0.v1 = 0.0f; ss0.v2 = 0.0f;
    ss1.v1 = 0.0f; ss1.v2 = 0.0f;
    ss2.v1 = 0.0f; ss2.v2 = 0.0f;
    ss3.v1 = 0.0f; ss3.v2 = 0.0f;

    if (fast_512) {
      if (do_rescale != 0) {
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < 4; ++ci) {
          const int col = ci << 7;
          const bfloat128 raw = kvp_ld_bf16((int5){col, row, 0, 0, 0}, x);
          g_kvp_y[ci] = kvp_rescale_128(raw, col, col_scale, rs_v);
        }
        fb0 = g_kvp_y[0];
        fb1 = g_kvp_y[1];
        fb2 = g_kvp_y[2];
        fb3 = g_kvp_y[3];
      } else {
        fb0 = kvp_ld_bf16((int5){0, row, 0, 0, 0}, x);
        fb1 = kvp_ld_bf16((int5){128, row, 0, 0, 0}, x);
        fb2 = kvp_ld_bf16((int5){256, row, 0, 0, 0}, x);
        fb3 = kvp_ld_bf16((int5){384, row, 0, 0, 0}, x);
      }
      ss0 = kvp_sq_acc(fb0, ss0);
      ss1 = kvp_sq_acc(fb1, ss1);
      ss2 = kvp_sq_acc(fb2, ss2);
      ss3 = kvp_sq_acc(fb3, ss3);
    } else {
      #pragma clang loop unroll(disable)
      for (int col = 0; col < dim; col += 128) {
        bfloat128 b0 = kvp_ld_bf16((int5){col, row, 0, 0, 0}, x);
        if (do_rescale != 0) {
          b0 = kvp_rescale_128(b0, col, col_scale, rs_v);
        }
        if (use_cache) g_kvp_y[col >> 7] = b0;
        ss0 = kvp_sq_acc(b0, ss0);
      }
    }

    const float64 s01 = (ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2);
    const float64 s23 = (ss2.v1 + ss2.v2) + (ss3.v1 + ss3.v2);
    const float64 sumsq = kvp_all_add(s01 + s23, m4, m2, m1);
    const float64 rstd = kvp_rstd(sumsq, d_vec, inv_d_seed, eps);

    const int pos = (row < pos_len) ? s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions)) : -1;
    const int do_rope = (pos >= 0 && pos < max_pos);

    if (fast_512) {
      const float128 y0 = convert_bfloat128_to_float128(fb0, 0);
      const float128 y1 = convert_bfloat128_to_float128(fb1, 0);
      const float128 w0 = convert_bfloat128_to_float128(g_kvp_w[0], 0);
      const float128 w1 = convert_bfloat128_to_float128(g_kvp_w[1], 0);
      float128 n0, n1;
      n0.v1 = w0.v1 * (y0.v1 * rstd);
      n0.v2 = w0.v2 * (y0.v2 * rstd);
      n1.v1 = w1.v1 * (y1.v1 * rstd);
      n1.v2 = w1.v2 * (y1.v2 * rstd);
      const bfloat128 nb0 = convert_float128_to_bfloat128(n0, SW_RHNE);
      const bfloat128 nb1 = convert_float128_to_bfloat128(n1, SW_RHNE);

      const float128 y2 = convert_bfloat128_to_float128(fb2, 0);
      const float128 y3 = convert_bfloat128_to_float128(fb3, 0);
      const float128 w2 = convert_bfloat128_to_float128(g_kvp_w[2], 0);
      const float128 w3 = convert_bfloat128_to_float128(g_kvp_w[3], 0);
      float128 n2, n3;
      n2.v1 = w2.v1 * (y2.v1 * rstd);
      n2.v2 = w2.v2 * (y2.v2 * rstd);
      n3.v1 = w3.v1 * (y3.v1 * rstd);
      n3.v2 = w3.v2 * (y3.v2 * rstd);
      const bfloat128 nb2 = convert_float128_to_bfloat128(n2, SW_RHNE);
      bfloat128 nb3 = convert_float128_to_bfloat128(n3, SW_RHNE);

      if (do_rope) {
        const float64 c = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
        float64 s = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
        if (inverse) s = -s;
        nb3 = kvp_rope_chunk(nb3, c, s, lane, skip_pairs);
      }

      kvp_fq_4x_st(nb0, nb1, nb2, nb3, out,
                   (int5){0, row, 0, 0, 0}, (int5){128, row, 0, 0, 0},
                   (int5){256, row, 0, 0, 0}, (int5){384, row, 0, 0, 0},
                   m4, m2, m1);
    } else {
      for (int c_off = 0; c_off < dim; c_off += 128) {
        const int ci = c_off >> 7;
        bfloat128 yb = use_cache ? g_kvp_y[ci] : kvp_ld_bf16((int5){c_off, row, 0, 0, 0}, x);
        if (!use_cache && do_rescale != 0) {
          yb = kvp_rescale_128(yb, c_off, col_scale, rs_v);
        }
        const bfloat128 wb = use_w_cache ? g_kvp_w[ci] : v_bf16_ld_tnsr_b((int5){c_off, 0, 0, 0, 0}, weight);
        const float128 yf = convert_bfloat128_to_float128(yb, 0);
        const float128 wf = convert_bfloat128_to_float128(wb, 0);
        float128 nf;
        nf.v1 = wf.v1 * (yf.v1 * rstd);
        nf.v2 = wf.v2 * (yf.v2 * rstd);
        bfloat128 nb = convert_float128_to_bfloat128(nf, SW_RHNE);
        if (do_rope && c_off >= tail_start) {
          const int tcol = c_off - tail_start;
          const float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
          float64 s = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
          if (inverse) s = -s;
          const int skip = (tcol == 0) ? skip_pairs : 0;
          nb = kvp_rope_chunk(nb, c, s, lane, skip);
        }
        v_bf16_st_tnsr((int5){c_off, row, 0, 0, 0}, out, kvp_fq_1x(nb, m4, m2, m1));
      }
    }
  }
}

// Mode 1: tail RoPE (forward or inverse) + block-32 E4M3FN fake quant (UE8M0) in registers.
static inline void kvp_run_mode1(tensor x, tensor positions, tensor table, tensor out,
                                 int inverse, int rope_dim,
                                 uchar256 m4, uchar256 m2, uchar256 m1) {
  const int width = get_dim_size(x, 0);
  const int num_heads = get_dim_size(x, 1);
  const int num_groups = get_dim_size(x, 2);
  const int num_rows = get_dim_size(x, 3);
  const int pos_len = get_dim_size(positions, 0);
  const int table_width = get_dim_size(table, 0);
  const int max_pos = get_dim_size(table, 1);
  const int tail_start = width - table_width;
  if (width <= 0 || (width & 127) != 0 ||
      (int)get_dim_size(out, 0) != width || (int)get_dim_size(out, 1) != num_heads ||
      (int)get_dim_size(out, 2) != num_groups || (int)get_dim_size(out, 3) != num_rows ||
      num_heads <= 0 || num_groups <= 0 || num_rows <= 0 ||
      table_width <= 0 || (table_width & 127) != 0 || tail_start < 0 || max_pos <= 0 ||
      rope_dim < 0 || rope_dim > table_width) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int h_end = s_i32_min(end[0], num_heads);
  const int r_end = s_i32_min(end[1], num_rows);
  const int g_end = s_i32_min(end[2], num_groups);
  if (begin[0] >= h_end || begin[1] >= r_end || begin[2] >= g_end) return;

  const int skip_pairs = (table_width - rope_dim) >> 1;
  const int64 lane = (int64)read_lane_id_4b_b();

  // Hot path: width == 512, table_width == 128 (all DeepSeek V4.1 attn_o_rope_inverse + attn_o_act_quant layers).
  // Loads cos/sin table ONCE per row, reuses across all heads, fuses RoPE + 4-way quad Q32 in registers.
  if (width == 512 && table_width == 128) {
    for (int row = begin[1]; row < r_end; ++row) {
      const int pos = (row < pos_len) ? s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions)) : -1;
      const int do_rope = (pos >= 0 && pos < max_pos);
      float64 c = 0.0f;
      float64 s = 0.0f;
      if (do_rope) {
        c = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
        s = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
        if (inverse) s = -s;
      }
      for (int group = begin[2]; group < g_end; ++group) {
        for (int head = begin[0]; head < h_end; ++head) {
          const int5 c0 = {0, head, group, row, 0};
          const int5 c1 = {128, head, group, row, 0};
          const int5 c2 = {256, head, group, row, 0};
          const int5 c3 = {384, head, group, row, 0};

          const bfloat128 v0 = kvp_ld_bf16(c0, x);
          const bfloat128 v1 = kvp_ld_bf16(c1, x);
          const bfloat128 v2 = kvp_ld_bf16(c2, x);
          bfloat128 v3 = kvp_ld_bf16(c3, x);

          if (do_rope) {
            v3 = kvp_rope_chunk(v3, c, s, lane, skip_pairs);
          }

          kvp_fq_4x_st(v0, v1, v2, v3, out, c0, c1, c2, c3, m4, m2, m1);
        }
      }
    }
    return;
  }

  // General Mode 1 path (any width % 128 == 0, any table_width % 128 == 0 <= width).
  for (int row = begin[1]; row < r_end; ++row) {
    const int pos = (row < pos_len) ? s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions)) : -1;
    const int do_rope = (pos >= 0 && pos < max_pos);

    if (tail_start > 0) {
      for (int group = begin[2]; group < g_end; ++group) {
        for (int head = begin[0]; head < h_end; ++head) {
          for (int col = 0; col < tail_start; col += 128) {
            const int5 at = {col, head, group, row, 0};
            v_bf16_st_tnsr(at, out, kvp_fq_1x(kvp_ld_bf16(at, x), m4, m2, m1));
          }
        }
      }
    }

    for (int tcol = 0; tcol < table_width; tcol += 128) {
      float64 c = 0.0f;
      float64 s = 0.0f;
      if (do_rope) {
        c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
        s = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
        if (inverse) s = -s;
      }
      const int skip = (tcol == 0) ? skip_pairs : 0;
      const int col = tail_start + tcol;
      for (int group = begin[2]; group < g_end; ++group) {
        for (int head = begin[0]; head < h_end; ++head) {
          const int5 at = {col, head, group, row, 0};
          bfloat128 v = kvp_ld_bf16(at, x);
          if (do_rope) {
            v = kvp_rope_chunk(v, c, s, lane, skip);
          }
          v_bf16_st_tnsr(at, out, kvp_fq_1x(v, m4, m2, m1));
        }
      }
    }
  }
}

#ifdef __TPC__
// Mode 3 (1 | 2): tail RoPE (inverse) + Q32 fake quant -> direct native FP8_143 `out` [D, H, G, R]
// + per-(row, group) FP32 `out_row_scale` [R, G] in `weight` (reusing the unread Mode 1 weight slot).
// Reuses `g_kvp_y[32]` (8 KiB VLM) so all 8 heads x 512 BF16 = 4096 elements stay on-chip (0 HBM round-trip).
static inline void kvp_run_mode3(tensor x, tensor out_row_scale, tensor positions, tensor table, tensor out,
                                 int inverse, int rope_dim,
                                 uchar256 m4, uchar256 m2, uchar256 m1) {
  const int width      = get_dim_size(x, 0);
  const int num_heads  = get_dim_size(x, 1);
  const int num_groups = get_dim_size(x, 2);
  const int num_rows   = get_dim_size(x, 3);
  const int pos_len    = get_dim_size(positions, 0);
  const int table_width = get_dim_size(table, 0);
  const int max_pos    = get_dim_size(table, 1);
  const int tail_start = width - table_width;
  if (width <= 0 || (width & 255) != 0 ||
      (int)get_dim_size(out, 0) != width || (int)get_dim_size(out, 1) != num_heads ||
      (int)get_dim_size(out, 2) != num_groups || (int)get_dim_size(out, 3) != num_rows ||
      (int)get_dim_size(out_row_scale, 0) < num_rows || (int)get_dim_size(out_row_scale, 1) < num_groups ||
      num_heads <= 0 || num_groups <= 0 || num_rows <= 0 ||
      table_width <= 0 || (table_width & 127) != 0 || tail_start < 0 || max_pos <= 0 ||
      rope_dim < 0 || rope_dim > table_width) {
    return;
  }
  const int chunks_per_head = width >> 7;
  if (num_heads * chunks_per_head > KVP_VLM_MAX_CHUNKS) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int h_end  = s_i32_min(end[0], num_heads);
  const int r_end  = s_i32_min(end[1], num_rows);
  const int g_end  = s_i32_min(end[2], num_groups);
  // Require full head reduction ownership per work-item so each (row, group) computes exact amax with 0 sync.
  if (begin[0] != 0 || h_end != num_heads || begin[1] >= r_end || begin[2] >= g_end) return;

  const int skip_pairs = (table_width - rope_dim) >> 1;
  const int64 lane     = (int64)read_lane_id_4b_b();
  const bfloat128 zbf  = (bfloat128)(bf16)0.0f;
  const int fast_512   = (width == 512 && table_width == 128) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int row = begin[1]; row < r_end; ++row) {
    const int pos     = (row < pos_len) ? s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions)) : -1;
    const int do_rope = (pos >= 0 && pos < max_pos);
    float64 c_fast = 0.0f;
    float64 s_fast = 0.0f;
    if (fast_512 && do_rope) {
      c_fast = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
      s_fast = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
      if (inverse) s_fast = -s_fast;
    }

    #pragma clang loop unroll(disable)
    for (int group = begin[2]; group < g_end; ++group) {
      bfloat128 vmax_bf = zbf;
      int vi = 0;
      #pragma clang loop unroll(disable)
      for (int head = 0; head < num_heads; ++head) {
        #pragma clang loop unroll(disable)
        for (int col = 0; col < width; col += 256, vi += 2) {
          bfloat128 v0 = kvp_ld_bf16((int5){col, head, group, row, 0}, x);
          bfloat128 v1 = kvp_ld_bf16((int5){col + 128, head, group, row, 0}, x);
          if (do_rope) {
            if (fast_512) {
              if (col == 256) {
                v1 = kvp_rope_chunk(v1, c_fast, s_fast, lane, skip_pairs);
              }
            } else {
              if (col >= tail_start) {
                const int tcol = col - tail_start;
                const float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
                float64 s       = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
                if (inverse) s  = -s;
                v0 = kvp_rope_chunk(v0, c, s, lane, (tcol == 0) ? skip_pairs : 0);
              }
              if (col + 128 >= tail_start) {
                const int tcol = col + 128 - tail_start;
                const float64 c = v_f32_ld_tnsr_b((int5){tcol, pos, 0, 0, 0}, table);
                float64 s       = v_f32_ld_tnsr_b((int5){tcol + 64, pos, 0, 0, 0}, table);
                if (inverse) s  = -s;
                v1 = kvp_rope_chunk(v1, c, s, lane, (tcol == 0) ? skip_pairs : 0);
              }
            }
          }
          vmax_bf = kvp_fq_2x_vlm(v0, v1, vi, vmax_bf, m4, m2, m1);
        }
      }

      const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
      const float64 amax = kvp_sanitize_f32(kvp_all_max(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
      const float64 sc   = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
      const float64 isc  = tpc_rcp_nonneg_f32(sc);
      v_f32_st_tnsr_partial((int5){row, group, 0, 0, 0}, out_row_scale, sc, 0, 0, 0);

      vi = 0;
      #pragma clang loop unroll(disable)
      for (int head = 0; head < num_heads; ++head) {
        #pragma clang loop unroll(disable)
        for (int col = 0; col < width; col += 256, vi += 2) {
          const bfloat128 q0    = kvp_scale_clamp_rto_bf16(g_kvp_y[vi], isc);
          const bfloat128 q1    = kvp_scale_clamp_rto_bf16(g_kvp_y[vi + 1], isc);
          const minifloat256 mf = convert_bfloat256_to_minifloat256(
              (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr((int5){col, head, group, row, 0}, out, mf, 0);
        }
      }
    }
  }
}
#endif

void main(tensor x, tensor weight, tensor positions, tensor table, tensor out,
          tensor row_scale, tensor col_scale,
          int mode, float eps, int inverse, int rope_dim) {
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);
  if (mode == 0 || mode == 4) {
    kvp_run_mode0(x, weight, positions, table, out, row_scale, col_scale,
                  (mode == 4) ? 1 : 0, eps, inverse, rope_dim, m4, m2, m1);
  } else if (mode == 1) {
    kvp_run_mode1(x, positions, table, out, inverse, rope_dim, m4, m2, m1);
  } else if (mode == 3) {
#ifdef __TPC__
    kvp_run_mode3(x, weight, positions, table, out, inverse, rope_dim, m4, m2, m1);
#endif
  }
}
