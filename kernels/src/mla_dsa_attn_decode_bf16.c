// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: High-Throughput Fused Paged MLA / DSA / GQA Decode Attention Kernel (BF16)
// with Unified `AttentionMaskMode` Support (Causal, Sliding, Block-Diffusion, Tree Bitmask, DSA Sparse).
//
// Speed Pass 2 (S3) optimizations (100% ABI & W4 P0/P1 parity preserved, .text << 64 KiB):
//   - ZERO SFU LUT usage (`lookup_1c/2c == 0` -> Direct-SCAL safe, full 64 KiB VLM unlocked!).
//   - Full 128-wide `v_bf16_ld_tnsr_b` loads + lane-local `v_convert_bf16_to_f32_all_b` (ZERO `SW_LINEAR`
//     on full 128-elem chunks! Cuts MLA K/V loads from 17 half-width partial loads to 9!).
//   - Unified single-instance token batcher (`q_pb[4], q_sl[4]`) feeding ONE copy each of 4H-4T,
//     4H-1T, 1H-4T, and 1H-1T so `.text` stays strictly well under the 64 KiB I-cache limit!
//   - Paged-block `block_tables` hoisting: loads `phys_blk` ONCE per 128-token block (zero `/` in hot loop!).
//     Power-of-2 shift (`s_u32_find_first`) + last-block cache for DSA sparse (`mask_mode == 3`);
//     32-bit word caching for tree suffix (`mask_mode == 2`).
//   - 4-token block-wise online softmax with `pack4_reduce` (4x fewer serial reductions, 4x fewer `exp`s,
//     and 4x fewer `o_vlm` rescales / VLM round-trips!).
//   - 4-head GQA / absorbed-MLA KV reuse (`head + 3 < h_end && kv_h(h) == kv_h(h+3)`):
//     reads K and V ONCE from HBM per 4 query heads (4x HBM KV bandwidth amplification!).
//     Uses 18 KiB VLM (`q4[40]` + `o4[32]`), safely inside unlocked 64 KiB VLM.
//   - Exact pure-VPU even/odd FP32 zip epilogue when `emit_unnormalized != 0` (P0-6).
//   - Preserves P1-11 bounds guards, P1-19 unsupported head-dim NaN sentinel, NaN-safe partial masking,
//     and fully-masked row output (`0.0`, `LSE = -1e30f`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c mla_dsa_attn_decode_bf16.c

#include "../common/tpc_math_safe.h"
#ifdef MLA_KV_FP4
#include "../common/banz_dsv41_kv_fp4.h"
#endif

#define BANZ_ATTN_MAX_DV_CHUNKS 8   // 8 * 64 = 512 FP32 lanes
#define BANZ_ATTN_MAX_DQ_CHUNKS 10  // 10 * 64 = 640 FP32 lanes (covers 576 MLA)
#define MLA_FLAG_SOFTCAP        (1 << 17)
#define MLA_FLAG_SHARED_KV      (1 << 18)
#define MLA_FLAG_TREE_MASK      (1 << 19)
#define MLA_DSV4_KV_VLM_KEYS    32

#ifndef MLA_ATTN_SINK
static inline float mla_srcp_pos(float x) {
  union { float f; int i; unsigned int u; } u;
  u.f = x;
  const int big = (u.u > 0x7DFFFFFFu) ? 1 : 0;
  const float s = big ? (x * 0.0625f) : x;
  u.f = s;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = y + y * (1.0f - s * y);
  }
  return big ? (y * 0.0625f) : y;
}

// Compact pure-VPU tanh(x) with rolled 3-step NR reciprocal on d = 1 + e in [1, 2]
// (0 SFU LUTs, matches tpc_tanh_f32_safe Remez polynomial and tail behavior identically).
static inline float64 mla_tanh_f32_compact(float64 x) {
  const uint64 xbits = (uint64)x;
  const uint64 sign = xbits & 0x80000000u;
  const uint64 xabs = xbits & 0x7FFFFFFFu;
  const float64 ax = (float64)xabs;
  const float64 u = ax * ax;
  float64 p = 2.298947191e-03f;
  p = v_f32_mac_b(p, u, -8.350013755e-03f, 0);
  p = v_f32_mac_b(p, u, 2.177099697e-02f, 0);
  p = v_f32_mac_b(p, u, -5.395955220e-02f, 0);
  p = v_f32_mac_b(p, u, 1.333330572e-01f, 0);
  p = v_f32_mac_b(p, u, -3.333333433e-01f, 0);
  const float64 t_small = v_f32_mac_b(ax * u, p, ax, 0);
  const float64 e = tpc_exp_f32_safe(-2.0f * ax);
  const float64 d = 1.0f + e;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  }
  const float64 t_large = 1.0f - (2.0f * e) * y;
  const float64 mag = v_f32_sel_less_f32_b(ax, 0.625f, t_small, t_large);
  const float64 res = (float64)(sign | (uint64)mag);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}
#endif

#define MLA_BCAST_DG(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#define MLA_ROT_DG(V) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

#ifdef MLA_ATTN_SINK
// Duplicate group 0 -> group 1 (or group 1 -> group 0) inside every dual group for 8-head lane packing.
#define MLA_DUP_G0(V) \
  v_f32_mov_group_b((V), 0xFFFFFFFFu, \
                    SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                        SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, (V))
#define MLA_DUP_G1(V) \
  v_f32_mov_group_b((V), 0xFFFFFFFFu, \
                    SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                        SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, (V))
#endif

#ifndef MLA_ATTN_SINK
static inline float64 mla_reduce_add_1(float64 x,
                                       const uchar256 m4,
                                       const uchar256 m2,
                                       const uchar256 m1) {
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
#endif

#ifndef MLA_ATTN_SINK
static inline float64 mla_reduce_add_4(float64 s0,
                                       float64 s1,
                                       float64 s2,
                                       float64 s3,
                                       const uchar256 m4,
                                       const uchar256 m2,
                                       const uchar256 m1) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);

  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);

  float64 p = s0;
  p = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p);
  p = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
  p = v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);

  p = p + v_f32_mov_group_b(p, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  p = p + v_f32_shuffle_b(p, m4, 0, 0);
  p = p + v_f32_shuffle_b(p, m2, 0, 0);
  p = p + v_f32_shuffle_b(p, m1, 0, 0);
  return p;
}

static inline float64 mla_max_4dg(float64 p) {
  p = v_f32_max_b(p, v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  p = v_f32_max_b(p, v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  return p;
}

static inline float64 mla_sum_4dg(float64 p) {
  p = p + v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  p = p + v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  return p;
}
#endif

#ifdef MLA_ATTN_SINK
// Compact 0-ULP rolled 3-step NR reciprocal (exact match to tpc_rcp_nonneg_f32, smaller .text).
static inline float64 mla_rcp_nonneg_f32_compact(float64 x) {
  const uint64 xbits = (uint64)x;
  const uint64 xabs = xbits & 0x7fffffffu;
  const float64 x_fin = v_f32_sel_grt_u32_b(xbits, 0x7f7fffffu, 1.0f, x);
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x_fin, 1.0f);
  const uint64 sbits = (uint64)safe;
  const float64 scaled = v_f32_sel_grt_u32_b(sbits, 0x7dffffffu, safe * 0.0625f, safe);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)scaled);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  }
  y = v_f32_sel_grt_u32_b(sbits, 0x7dffffffu, y * 0.0625f, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 0.0f, y);
  y = v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, y);
}
#endif

static inline float64 tpc_log_pos_f32_safe(float64 x) {
  const float64 safe = v_f32_max_b(x, 1.17549435e-38f);
  const uint64 bits = (uint64)safe;
  int64 exp_i = (int64)(bits >> 23u) - 127;
  uint64 mant_bits = (bits & 0x007FFFFFu) | 0x3F800000u;
  const uint64 big = v_u32_sel_grt_u32_b(mant_bits, 0x3FB504F3u, 1u, 0u);
  mant_bits = mant_bits - (big << 23u);
  exp_i = exp_i + (int64)big;
  const float64 mant = (float64)mant_bits;
#ifdef MLA_ATTN_SINK
  // d = 2 + u is strictly in [1.707, 2.414]: rolled 3-step NR matches tpc_log1p_unit_f32_safe bit-for-bit.
  const float64 u = mant - 1.0f;
  const float64 d = 2.0f + u;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  }
  const float64 s = u * y;
  const float64 s2 = s * s;
  float64 poly = (1.0f / 11.0f);
  poly = v_f32_mac_b(poly, s2, 1.0f / 9.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f, 0);
  const float64 ln_m = 2.0f * s * poly;
#else
  const float64 ln_m = tpc_log1p_unit_f32_safe(mant - 1.0f);
#endif
  const float64 exp_f = v_convert_i32_to_f32_b(exp_i, SW_RHNE);
  return v_f32_mac_b(exp_f, 0.6931471805599453f, ln_m, 0);
}

static inline uint64 mla_rep_byte4(uint64 b) {
  b = b | (b << 8u);
  return b | (b << 16u);
}

static inline float128 mla_zip_even_odd_f32(float64 ev, float64 od, const uint64 lanes_u) {
  const uint64 g_bit = (lanes_u & 8u) << 2u; // 0x00 for group 0, 0x20 for group 1 (intra-group!)
  const uint64 base_a = 0x80u | g_bit | ((lanes_u & 7u) >> 1u);
  const uchar256 idx_a = (uchar256)mla_rep_byte4(base_a);
  const uchar256 idx_b = (uchar256)mla_rep_byte4(base_a | 4u);
  const uint64 odd_lane = lanes_u & 1u;

  const float64 z_a = v_f32_sel_eq_u32_b(
      odd_lane, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      odd_lane, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));

  const float64 za_g1_to_g0 = v_f32_mov_group_b(
      z_a, 0xFFFFFFFFu,
      SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      z_a);
  const float64 zb_g0_to_g1 = v_f32_mov_group_b(
      z_b, 0xFFFFFFFFu,
      SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      z_b);

  float64 lo = 0.0f, hi = 0.0f;
#ifdef MLA_ATTN_SINK
  #pragma clang loop unroll(disable)
  for (int lh = 0; lh < 2; ++lh) {
    float64 z = (lh == 0)
        ? v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0)
        : v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
    z = (lh == 0)
        ? v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), z)
        : v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), z);
    z = (lh == 0)
        ? v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), z)
        : v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), z);
    z = (lh == 0)
        ? v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), z)
        : v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), z);
    if (lh == 0) lo = z;
    else hi = z;
  }
#else
  lo         = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo);
  lo         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo);
  lo         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo);

  hi         = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi);
  hi         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi);
  hi         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi);
#endif

  const float128 res = {lo, hi};
  return res;
}

#define Q4(H, C) (q4[(H) * BANZ_ATTN_MAX_DQ_CHUNKS + (C)])
#define O4(H, C) (o4[(H) * BANZ_ATTN_MAX_DV_CHUNKS + (C)])

#ifdef MLA_ATTN_SINK
// Attention sink (DeepSeek V4.1 1214, model.py:640 and :781, kernel.py:383): one FP32 logit per query head
// that joins only the softmax denominator, sum_exp += exp(attn_sink[h] - m). model.py adds it once, after
// the last key block, against that block's running max m (mla_dsv4_attend), so it never shifts the max the
// BF16 probabilities are taken against. This returns the sinks of the group's heads: dual group k holds
// head + k when n_grp == 4 (the epilogue's MLA_ROT_DG order); with n_grp == 8 dual group k group 0 holds
// head + k and group 1 holds head + 4 + k; with n_grp == 1 every lane holds head.
// The variant has no softcap (the 1214 has none) and no tree mask (the 1214 lists its keys): either
// MLA_FLAG_SOFTCAP or mask_mode 2 fails closed like a short sink tensor. Everything this variant changes
// sits under MLA_ATTN_SINK, so the base ELF stays byte identical.
static inline float64 mla_sink_init_n(tensor attn_sink, int head, int n_h, int two_tok, int64 lanes) {
  const int nq = (!two_tok && n_h > 4) ? 2 : 1;
  const uint64 dg_id = ((uint64)lanes) >> 4u;
  float64 lo = 0.0f, hi = 0.0f;
  #pragma clang loop unroll(disable)
  for (int q = 0; q < nq; ++q) {
    const int hb = head + (q << 2);
    const int rem = n_h - (q << 2);
    float64 v = 0.0f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
      const float sk = s_f32_ld_g(gen_addr((int5){hb + ((k < rem) ? k : 0), 0, 0, 0, 0}, attn_sink));
      v = v_f32_sel_eq_u32_b(dg_id, (unsigned int)k, (float64)sk, v);
    }
    if (q == 0) lo = v;
    else hi = v;
  }
  return (nq == 2) ? v_f32_sel_eq_u32_b(((uint64)lanes) & 8u, 0u, lo, hi) : lo;
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// main is split into always-inline helpers (50 lines, nesting 3 at most). TPC-C gives pointer parameters the
// __local__ address space while a kernel's locals are private, so a caller passes its locals through MLA_REF and
// the VLM arrays through MLA_VLM; once inlined, SROA turns the pointed-to structs back into registers. State goes
// through pointers, never by-value scalars: a by-value parameter is noundef, which lets InstCombine reshape a
// condition before inlining and moves the .text. Each helper reads the fields it needs into locals first, so its
// conditions see plain values, as the single-function kernel did.
// ---------------------------------------------------------------------------------------------------------------
#define MLA_INL static inline __attribute__((always_inline))
#define MLA_REF(x) ((__local__ __typeof__(x) *)&(x))
#define MLA_VLM(a) ((__local__ float64 *)(a))

// Launch tensors (the sink variant adds attn_sink, FP32 [H_q], and its split list's window ring: win_cache BF16
// [d, ring rows, kv heads, chat slots] and row_slots I32 [rows], each query row's chat slot).
typedef struct {
  tensor q, k_cache, v_cache, block_tables, seq_meta, mask_or_indices, out, out_lse;
#ifdef MLA_ATTN_SINK
  tensor attn_sink, win_cache, row_slots;
#endif
} MlaTensors;

// Launch constants: shapes, the member's index box, chunk counts, the SRF modes and the logit softcap.
typedef struct {
  int d_qk, h_q, num_q, d_v, block_tokens, num_cache_blocks, max_blocks_per_seq, bt_rows, meta_rows;
  int mask_dim0, mask_rows, h_kv, gqa_group;
  int5 begin, end;
  int dq_full128, dq_tail, dv_full128, dv_tail, dv_chunks, h_end, q_end, is_pow2_blk, blk_shift, blk_mask;
  int mask_mode, sliding_window, diff_block_size, emit_unnormalized, use_softcap;
  float scale, raw_cap, inv_softcap;
#ifdef MLA_ATTN_SINK
  int win_size, ring_rows, ring_slots, shared_kv;  // the split list's window W (0: no split), win_cache rows and slots
#endif
} MlaCfg;

// Lane ids and the intra-group shuffle masks of the dual-group reductions.
typedef struct {
  uint64 lanes_u;
  int64 lanes;
  uchar256 m4, m2, m1;
#ifdef MLA_ATTN_SINK
  uint64 sh_base;  // Intra-group shuffle base: 0x80808080 in G0, 0xA0A0A0A0 in G1 (bit 5 selects G1).
#endif
} MlaLanes;

// Logit softcap, shapes and the member's index box: the launch constants the P1-19 checks need.
MLA_INL void mla_read_launch(__local__ MlaCfg *cfg, const __local__ MlaTensors *ten, float scale, int mask_mode,
                             int sliding_window, int diff_block_size, int num_kv_heads, int emit_unnormalized,
                             int flags, float softcap) {
#ifdef MLA_ATTN_SINK
  const float raw_cap = 0.0f;
  const int use_softcap = 0;
  cfg->inv_softcap = 1.0f;
  (void)flags;
  (void)softcap;
#else
  const float raw_cap = (flags & MLA_FLAG_SOFTCAP) ? softcap : 0.0f;
  union { float f; unsigned int u; } cap_u;
  cap_u.f = raw_cap;
  const int use_softcap =
      ((cap_u.u & 0x80000000u) == 0u && cap_u.u >= 0x00800000u && cap_u.u < 0x7F800000u) ? 1 : 0;
  cfg->inv_softcap = use_softcap ? mla_srcp_pos(raw_cap) : 1.0f;
#endif
  cfg->d_qk = get_dim_size(ten->q, 0);
  cfg->h_q = get_dim_size(ten->q, 1);
  cfg->num_q = get_dim_size(ten->q, 2);
  cfg->d_v = get_dim_size(ten->v_cache, 0);
  cfg->block_tokens = get_dim_size(ten->k_cache, 1);
  cfg->num_cache_blocks = get_dim_size(ten->k_cache, 3);
#ifdef MLA_KV_FP4
  // FP4 pages: K and V are one row of d_qk codes. A BF16 pool here (window layers, DSpark stages) lists no stored row.
  cfg->d_v = cfg->d_qk;
  if (kvq_latent_rows(ten->k_cache) > 0) cfg->block_tokens = kvq_latent_rows(ten->k_cache);
#endif
  cfg->max_blocks_per_seq = get_dim_size(ten->block_tables, 0);
  cfg->bt_rows = get_dim_size(ten->block_tables, 1);
  cfg->meta_rows = get_dim_size(ten->seq_meta, 1);
  cfg->mask_dim0 = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(ten->mask_or_indices, 0) : 0;
  cfg->mask_rows = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(ten->mask_or_indices, 1) : cfg->num_q;
  cfg->h_kv = (num_kv_heads > 0) ? num_kv_heads : 1;
  cfg->gqa_group = (cfg->h_q >= cfg->h_kv) ? (cfg->h_q / cfg->h_kv) : 1;
  cfg->begin = get_index_space_offset();
  cfg->end = cfg->begin + get_index_space_size();
  cfg->use_softcap = use_softcap;
  cfg->raw_cap = raw_cap;
  cfg->scale = scale;
  cfg->mask_mode = mask_mode;
  cfg->sliding_window = sliding_window;
  cfg->diff_block_size = diff_block_size;
  cfg->emit_unnormalized = emit_unnormalized;
}


// P1-19: one NaN in out_lse, written by the first member only, flags an unsupported launch.
MLA_INL void mla_fail_loudly(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten) {
  const int5 begin = cfg->begin;
  const int h_q = cfg->h_q, num_q = cfg->num_q;
  if (begin[0] == 0 && begin[1] == 0 && h_q > 0 && num_q > 0 &&
      get_dim_size(ten->out_lse, 0) > 0 && get_dim_size(ten->out_lse, 1) > 0) {
    const float64 nan_v = (float64)(uint64)0x7FC00000u;
    v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, ten->out_lse, nan_v, 0, 0);
  }
}

// Chunk counts, the member's head and row range, and the power-of-2 block split.
MLA_INL void mla_derive(__local__ MlaCfg *cfg) {
  const int d_qk = cfg->d_qk, d_v = cfg->d_v, block_tokens = cfg->block_tokens;
  const int5 end = cfg->end;
  cfg->dq_full128 = d_qk >> 7;
  cfg->dq_tail    = d_qk & 127;
  cfg->dv_full128 = d_v >> 7;
  cfg->dv_tail    = d_v & 127;
  cfg->dv_chunks  = (d_v + 63) >> 6;
  const int eff_num_q = s_i32_min(cfg->num_q, s_i32_min(cfg->bt_rows, s_i32_min(cfg->meta_rows, cfg->mask_rows)));
  cfg->h_end      = s_i32_min(end[0], cfg->h_q);
  cfg->q_end      = s_i32_min(end[1], eff_num_q);
  const int is_pow2_blk = ((block_tokens & (block_tokens - 1)) == 0) ? 1 : 0;
  cfg->is_pow2_blk = is_pow2_blk;
  cfg->blk_shift =
      is_pow2_blk ? (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB) : 0;
  cfg->blk_mask = block_tokens - 1;
}

MLA_INL void mla_read_lanes(__local__ MlaLanes *ln) {
  const uint64 lanes_u = read_lane_id_4b_b();
  ln->lanes_u = lanes_u;
  ln->lanes   = (int64)lanes_u;
  const uint64 g = lanes_u & 7u;
#ifdef MLA_ATTN_SINK
  // Group-isolated intra-group XOR masks (0x80 in G0, 0xA0 in G1): identical to 0x80 masks after
  // swap-group in mla_reduce_add_4 AND directly usable for 8-head G0/G1-isolated reductions/softmax!
  const uint64 sh_base = (0x80u | ((lanes_u & 8u) << 2u)) * 0x01010101u;
  ln->sh_base = sh_base;
  ln->m4 = (uchar256)(sh_base | ((g ^ 4u) * 0x01010101u));
  ln->m2 = (uchar256)(sh_base | ((g ^ 2u) * 0x01010101u));
  ln->m1 = (uchar256)(sh_base | ((g ^ 1u) * 0x01010101u));
#else
  ln->m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  ln->m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  ln->m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
#endif
}

// The VLM arrays of main: query chunks and accumulators of up to 4 heads, then the 4-head path's staging rows
// (the sink variant adds the scores of one key block).
typedef struct {
  __local__ float64 *q4, *o4, *dt_arr, *ex_in, *ex_out;
#ifdef MLA_ATTN_SINK
  __local__ float64 *s_blk;
  __local__ bfloat128 *k_vlm;
#endif
} MlaVlm;

// One query row: seq_meta and its visible key range (the sink variant adds its window ring: q_pos mod W, q_pos mod
// the ring rows and the row's chat slot, -1 when the row reads no ring).
typedef struct {
  int q_row, kv_len, q_pos, prefix_len, sparse_count, vis_start, vis_end, dense_end, win_min;
#ifdef MLA_ATTN_SINK
  int tree_mask, tree_base;
  int ring_qw, ring_qr, ring_slot;
#endif
} MlaRow;

// One head group: n_grp heads (4 when the next 3 heads share the KV head kv_h0, else 1).
typedef struct {
  int head, kv_h0, n_grp;
} MlaGroup;

// Online softmax state; dual group k holds head + k when n_grp == 4, every lane holds head when n_grp == 1.
typedef struct {
  float64 m, l;
} MlaSoft;

// Softmax weights of one step: a rescales the accumulators, b weighs the key (packed per key for 1H-4T).
typedef struct {
  float64 a, b;
} MlaWeights;

// Token batch producer state: block_tables cache, tree mask word cache and the open contiguous block run.
typedef struct {
  int cur_pos, cached_lb, cached_pb, cached_wi;
  unsigned int cached_w;
  int blk_rem, blk_sl;
} MlaCursor;

// Up to 4 (physical block, slot) pairs of the next visible keys.
typedef struct {
  int pb0, sl0, pb1, sl1, pb2, sl2, pb3, sl3, cnt;
} MlaBatch;

// 4 heads x 4 keys partial dot products (t<key>h<head>).
typedef struct {
  float64 t0h0, t0h1, t0h2, t0h3, t1h0, t1h1, t1h2, t1h3;
  float64 t2h0, t2h1, t2h2, t2h3, t3h0, t3h1, t3h2, t3h3;
} MlaQuadAcc;

// 4-head path weights: ap rescales the accumulators, wt0..wt3 weigh the 4 keys.
typedef struct {
  float64 ap, wt0, wt1, wt2, wt3;
} MlaQuadWeights;

#ifndef MLA_ATTN_SINK
// Visible key range of the row: causal (mode 0), block diffusion (mode 1), tree prefix (mode 2), sliding window.
MLA_INL void mla_row_window(const __local__ MlaCfg *cfg, __local__ MlaRow *rw) {
  const int mask_mode = cfg->mask_mode, sliding_window = cfg->sliding_window, diff_block_size = cfg->diff_block_size;
  const int kv_len = rw->kv_len, q_pos = rw->q_pos, prefix_len = rw->prefix_len;
  rw->vis_start = (sliding_window > 0) ? s_i32_max(0, q_pos - sliding_window + 1) : 0;
  int vis_end = kv_len;
  if (mask_mode == 0) {
    vis_end = s_i32_min(kv_len, s_i32_max(q_pos + 1, 0));
  } else if (mask_mode == 1) {
    const int bs = (diff_block_size > 1) ? diff_block_size : 1;
    const int blk_end_pos = (q_pos >= 0) ? (((q_pos / bs) + 1) * bs) : 0;
    vis_end = s_i32_min(kv_len, s_i32_max(blk_end_pos, 0));
  }
  rw->vis_end   = vis_end;
  rw->dense_end = (mask_mode == 2) ? s_i32_min(vis_end, s_i32_max(prefix_len, 0)) : vis_end;
  rw->win_min   = (sliding_window > 0) ? (q_pos - sliding_window) : -1;
}
#endif

// Single shared query loader & accumulator zeroer: scaled query chunks of the group's heads (masked dq tail).
#ifdef MLA_ATTN_SINK
MLA_INL void mla_dsv4_load_q(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                             int q_row, int head, int n_h, int slot_off, __local__ float64 *q4,
                             __local__ float64 *o4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, dv_chunks = cfg->dv_chunks;
  const int is_bf16_q = (dq_full128 == 4 && dq_tail == 0 && cfg->dv_full128 == 4 &&
                         cfg->dv_tail == 0 && cfg->shared_kv != 0) ? 1 : 0;
  __local__ bfloat128 *q_bf = (__local__ bfloat128 *)q4;
  const int64 lanes = ln->lanes;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_h; ++hh) {
    const int hi = head + hh;
    const int sl = slot_off + hh;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < dq_full128; ++c) {
      const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c << 7, hi, q_row, 0, 0}, ten->q);
      if (is_bf16_q) {
        q_bf[(sl << 2) + c] = raw;
      } else {
        const float128 qf = v_convert_bf16_to_f32_all_b(raw);
        q4[(c << 1) + 0] = qf.v1;
        q4[(c << 1) + 1] = qf.v2;
      }
    }
    if (dq_tail > 0) {
      const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
          (int5){dq_full128 << 7, hi, q_row, 0, 0}, ten->q, (char)(dq_tail - 1), 0);
      const float128 qf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      q4[(dq_full128 << 1) + 0] = v_f32_sel_less_i32_b(lanes, dq_tail, qf.v1, 0.0f);
      q4[(dq_full128 << 1) + 1] =
          (dq_tail > 64) ? v_f32_sel_less_i32_b(lanes + 64, dq_tail, qf.v2, 0.0f) : (float64)0.0f;
    }
    #pragma clang loop unroll(disable)
    for (int c = 0; c < dv_chunks; ++c) {
      O4(sl, c) = 0.0f;
    }
  }
}
#else
MLA_INL void mla_load_q(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaRow *rw, const __local__ MlaGroup *gr, __local__ float64 *q4,
                        __local__ float64 *o4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, dv_chunks = cfg->dv_chunks;
  const int q_row = rw->q_row, head = gr->head, n_grp = gr->n_grp;
  const float scale = cfg->scale;
  const int q_stride = BANZ_ATTN_MAX_DQ_CHUNKS;
  const int64 lanes = ln->lanes;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_grp; ++hh) {
    const int hi = head + hh;
    const int q_base = hh * q_stride;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < dq_full128; ++c) {
      const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c << 7, hi, q_row, 0, 0}, ten->q);
      const float128 qf = v_convert_bf16_to_f32_all_b(raw);
      q4[q_base + (c << 1) + 0] = qf.v1 * scale;
      q4[q_base + (c << 1) + 1] = qf.v2 * scale;
    }
    if (dq_tail > 0) {
      const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
          (int5){dq_full128 << 7, hi, q_row, 0, 0}, ten->q, (char)(dq_tail - 1), 0);
      const float128 qf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      q4[q_base + (dq_full128 << 1) + 0] = v_f32_sel_less_i32_b(lanes, dq_tail, qf.v1 * scale, 0.0f);
      if (dq_tail > 64) {
        q4[q_base + (dq_full128 << 1) + 1] = v_f32_sel_less_i32_b(lanes + 64, dq_tail, qf.v2 * scale, 0.0f);
      }
    }
    for (int c = 0; c < dv_chunks; ++c) {
      O4(hh, c) = 0.0f;
    }
  }
}
#endif

#ifndef MLA_ATTN_SINK
// Appends one (physical block, slot) pair to the batch.
MLA_INL void mla_push(__local__ MlaBatch *bt_p, int pb, int sl) {
  MlaBatch bt = *bt_p;
  if (bt.cnt == 0) { bt.pb0 = pb; bt.sl0 = sl; }
  else if (bt.cnt == 1) { bt.pb1 = pb; bt.sl1 = sl; }
  else if (bt.cnt == 2) { bt.pb2 = pb; bt.sl2 = sl; }
  else { bt.pb3 = pb; bt.sl3 = sl; }
  bt.cnt += 1;
  *bt_p = bt;
}

// Takes 4 keys at once from the open block run.
MLA_INL void mla_take4(__local__ MlaCursor *cur_p, __local__ MlaBatch *bt_p) {
  MlaCursor cur = *cur_p;
  MlaBatch bt;
  bt.pb0 = cur.cached_pb; bt.sl0 = cur.blk_sl + 0;
  bt.pb1 = cur.cached_pb; bt.sl1 = cur.blk_sl + 1;
  bt.pb2 = cur.cached_pb; bt.sl2 = cur.blk_sl + 2;
  bt.pb3 = cur.cached_pb; bt.sl3 = cur.blk_sl + 3;
  bt.cnt = 4;
  cur.blk_sl += 4;
  cur.blk_rem -= 4;
  cur.cur_pos += 4;
  *cur_p = cur;
  *bt_p = bt;
}

// Physical block of logical block lb, cached across keys (`last_lb -> last_pb`).
MLA_INL void mla_lookup_block(const __local__ MlaTensors *ten, const __local__ MlaRow *rw,
                              __local__ MlaCursor *cur_p, int lb) {
  if (lb != cur_p->cached_lb) {
    cur_p->cached_lb = lb;
    cur_p->cached_pb = s_i32_ld_g(gen_addr((int5){lb, rw->q_row, 0, 0, 0}, ten->block_tables));
  }
}

// Ultra-fast contiguous block refill (modes 0, 1, and prefix of mode 2): phys_blk loaded ONCE per block.
MLA_INL void mla_batch_dense(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                             const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, dense_end = rw->dense_end, q_row = rw->q_row;
  if (cur->blk_rem >= 4) {
    mla_take4(cur, bt);  // leaves cnt == 4, so the refill loop below does not run
  }
  while (bt->cnt < 4 && cur->cur_pos < dense_end) {
    if (cur->blk_rem == 0) {
      const int cur_pos = cur->cur_pos;
      const int lb = is_pow2_blk ? (cur_pos >> blk_shift) : (cur_pos / block_tokens);
      if (lb < 0 || lb >= max_blocks_per_seq) {
        cur->cur_pos = dense_end;
        break;
      }
      const int sl = is_pow2_blk ? (cur_pos & blk_mask) : (cur_pos - lb * block_tokens);
      const int take = s_i32_min(dense_end - cur_pos, block_tokens - sl);
      cur->cached_lb = lb;
      cur->cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, ten->block_tables));
      if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) {
        cur->cur_pos += take;
        continue;
      }
      cur->blk_sl = sl;
      cur->blk_rem = take;
      if (bt->cnt == 0 && take >= 4) {
        mla_take4(cur, bt);
        break;
      }
    }
    mla_push(bt, cur->cached_pb, cur->blk_sl);
    cur->blk_sl += 1;
    cur->blk_rem -= 1;
    cur->cur_pos += 1;
  }
}

// Tree-bitmask suffix [max(vis_start, dense_end), vis_end).
MLA_INL void mla_batch_tree(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, mask_dim0 = cfg->mask_dim0;
  const int vis_end = rw->vis_end, prefix_len = rw->prefix_len, q_row = rw->q_row;
  while (bt->cnt < 4 && cur->cur_pos < vis_end) {
    const int pos = cur->cur_pos++;
    const int rel = pos - prefix_len;
    const int wi = rel >> 5;
    if (wi < 0 || wi >= mask_dim0) {
      cur->cur_pos = vis_end;
      break;
    }
    if (wi != cur->cached_wi) {
      cur->cached_wi = wi;
      cur->cached_w = (unsigned int)s_i32_ld_g(gen_addr((int5){wi, q_row, 0, 0, 0}, ten->mask_or_indices));
    }
    if (((cur->cached_w >> (rel & 31)) & 1u) == 0u) continue;
    const int lb = is_pow2_blk ? (pos >> blk_shift) : (pos / block_tokens);
    if (lb < 0 || lb >= max_blocks_per_seq) continue;
    mla_lookup_block(ten, rw, cur, lb);
    if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) continue;
    mla_push(bt, cur->cached_pb, is_pow2_blk ? (pos & blk_mask) : (pos - lb * block_tokens));
  }
}

// DSA sparse indices [0, sparse_count) with cached `last_lb -> last_pb`.
MLA_INL void mla_batch_sparse(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                              const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, sliding_window = cfg->sliding_window;
  const int sparse_count = rw->sparse_count, kv_len = rw->kv_len, win_min = rw->win_min, q_row = rw->q_row;
  while (bt->cnt < 4 && cur->cur_pos < sparse_count) {
    const int step = cur->cur_pos++;
    const int kv_pos = s_i32_ld_g(gen_addr((int5){step, q_row, 0, 0, 0}, ten->mask_or_indices));
    if (kv_pos < 0 || kv_pos >= kv_len) continue;
    if (sliding_window > 0 && kv_pos <= win_min) continue;
    const int lb = is_pow2_blk ? (kv_pos >> blk_shift) : (kv_pos / block_tokens);
    if (lb < 0 || lb >= max_blocks_per_seq) continue;
    mla_lookup_block(ten, rw, cur, lb);
    if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) continue;
    mla_push(bt, cur->cached_pb, is_pow2_blk ? (kv_pos & blk_mask) : (kv_pos - lb * block_tokens));
  }
}

// Unified token batch across ALL 4 mask modes: up to 4 valid (pb, sl) pairs per step, `phys_blk` lookups hoisted
// per block (ZERO duplicate steps!).
MLA_INL void mla_next_batch(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int mask_mode = cfg->mask_mode, dense_end = rw->dense_end;
  bt->pb0 = 0; bt->sl0 = 0; bt->pb1 = 0; bt->sl1 = 0;
  bt->pb2 = 0; bt->sl2 = 0; bt->pb3 = 0; bt->sl3 = 0;
  bt->cnt = 0;
  if (mask_mode != 3 && cur->cur_pos < dense_end) {
    mla_batch_dense(cfg, ten, rw, cur, bt);
  } else if (mask_mode == 2) {
    mla_batch_tree(cfg, ten, rw, cur, bt);
  } else if (mask_mode == 3) {
    mla_batch_sparse(cfg, ten, rw, cur, bt);
  }
}

// (pb, sl) of key tk of the batch.
MLA_INL int mla_batch_pb(const __local__ MlaBatch *bt, int tk) {
  return (tk == 0) ? bt->pb0 : ((tk == 1) ? bt->pb1 : ((tk == 2) ? bt->pb2 : bt->pb3));
}

MLA_INL int mla_batch_sl(const __local__ MlaBatch *bt, int tk) {
  return (tk == 0) ? bt->sl0 : ((tk == 1) ? bt->sl1 : ((tk == 2) ? bt->sl2 : bt->sl3));
}

// One key's scores for the group's heads (reduced per dual group), logit softcap applied when enabled.
MLA_INL float64 mla_qk_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                           const __local__ MlaGroup *gr, int pb, int sl, __local__ float64 *q4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, ten->k_cache));
    const int c0 = c << 1, c1 = c0 + 1;
    d0 = v_f32_mac_b(Q4(0, c0), kf.v1, v_f32_mac_b(Q4(0, c1), kf.v2, d0, 0), 0);
    if (n_grp == 4) {
      d1 = v_f32_mac_b(Q4(1, c0), kf.v1, v_f32_mac_b(Q4(1, c1), kf.v2, d1, 0), 0);
      d2 = v_f32_mac_b(Q4(2, c0), kf.v1, v_f32_mac_b(Q4(2, c1), kf.v2, d2, 0), 0);
      d3 = v_f32_mac_b(Q4(3, c0), kf.v1, v_f32_mac_b(Q4(3, c1), kf.v2, d3, 0), 0);
    }
  }
  if (dq_tail > 0) {
    const float128 kf = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_partial_b((int5){dq_full128 << 7, sl, kv_h0, pb, 0}, ten->k_cache, (char)(dq_tail - 1), 0),
        SW_LINEAR);
    const float64 k0 = v_f32_sel_less_i32_b(lanes, dq_tail, kf.v1, 0.0f);
    const int c0 = dq_full128 << 1;
    d0 = v_f32_mac_b(Q4(0, c0), k0, d0, 0);
    if (n_grp == 4) {
      d1 = v_f32_mac_b(Q4(1, c0), k0, d1, 0);
      d2 = v_f32_mac_b(Q4(2, c0), k0, d2, 0);
      d3 = v_f32_mac_b(Q4(3, c0), k0, d3, 0);
    }
    if (dq_tail > 64) {
      const float64 k1 = v_f32_sel_less_i32_b(lanes + 64, dq_tail, kf.v2, 0.0f);
      d0 = v_f32_mac_b(Q4(0, c0 + 1), k1, d0, 0);
      if (n_grp == 4) {
        d1 = v_f32_mac_b(Q4(1, c0 + 1), k1, d1, 0);
        d2 = v_f32_mac_b(Q4(2, c0 + 1), k1, d2, 0);
        d3 = v_f32_mac_b(Q4(3, c0 + 1), k1, d3, 0);
      }
    }
  }
#ifndef MLA_ATTN_SINK
  return (n_grp == 4) ? mla_reduce_add_4(d0, d1, d2, d3, ln->m4, ln->m2, ln->m1)
                      : mla_reduce_add_1(d0, ln->m4, ln->m2, ln->m1);
#else
  return mla_reduce_add_4(d0, (n_grp == 4) ? d1 : d0, (n_grp == 4) ? d2 : d0,
                          (n_grp == 4) ? d3 : d0, ln->m4, ln->m2, ln->m1);
#endif
}

// Online softmax update with one key's scores (softcapped first when enabled): w.a rescales, w.b weighs the key.
MLA_INL void mla_soft_one(const __local__ MlaCfg *cfg, float64 sp, __local__ MlaSoft *sm, __local__ MlaWeights *w) {
  const float64 m_st = sm->m, l_st = sm->l;
  if (cfg->use_softcap != 0) {
    sp = (float64)cfg->raw_cap * mla_tanh_f32_compact(sp * (float64)cfg->inv_softcap);
  }
  const float64 mn = v_f32_max_b(sp, m_st);
  float64 e0 = 0.0f, e1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei < 2; ++ei) {
    const float64 ev = tpc_exp_f32_safe((ei == 0) ? (m_st - mn) : (sp - mn));
    if (ei == 0) e0 = ev;
    else e1 = ev;
  }
  const float64 ap = v_f32_sel_grt_f32_b(l_st, 0.0f, e0, 0.0f);
  sm->l = v_f32_mac_b(l_st, ap, e1, 0);
  sm->m = mn;
  w->a = ap;
  w->b = e1;
}

// Accumulators of the group's heads: o = o * a + b * v for one key's value row (masked dv tail).
MLA_INL void mla_pv_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaGroup *gr, int pb, int sl, const __local__ MlaWeights *w,
                        __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  const float64 ap = w->a, bp = w->b;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const float128 vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, ten->v_cache));
    const int c0 = c << 1, c1 = c0 + 1;
    float64 ar = ap, br = bp;
    #pragma clang loop unroll(disable)
    for (int hh = 0; hh < n_grp; ++hh) {
      const float64 a = (n_grp == 4) ? MLA_BCAST_DG(ar, 0) : ap;
      const float64 b = (n_grp == 4) ? MLA_BCAST_DG(br, 0) : bp;
      O4(hh, c0) = v_f32_mac_b(b, vf.v1, O4(hh, c0) * a, 0);
      O4(hh, c1) = v_f32_mac_b(b, vf.v2, O4(hh, c1) * a, 0);
      ar = MLA_ROT_DG(ar); br = MLA_ROT_DG(br);
    }
  }
  if (dv_tail > 0) {
    const float128 vf = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_partial_b((int5){dv_full128 << 7, sl, kv_h0, pb, 0}, ten->v_cache, (char)(dv_tail - 1), 0),
        SW_LINEAR);
    const float64 v0 = v_f32_sel_less_i32_b(lanes, dv_tail, vf.v1, 0.0f);
    const int c0 = dv_full128 << 1;
    float64 ar = ap, br = bp;
    #pragma clang loop unroll(disable)
    for (int hh = 0; hh < n_grp; ++hh) {
      const float64 a = (n_grp == 4) ? MLA_BCAST_DG(ar, 0) : ap;
      const float64 b = (n_grp == 4) ? MLA_BCAST_DG(br, 0) : bp;
      O4(hh, c0) = v_f32_mac_b(b, v0, O4(hh, c0) * a, 0);
      if (dv_tail > 64) {
        const float64 v1 = v_f32_sel_less_i32_b(lanes + 64, dv_tail, vf.v2, 0.0f);
        O4(hh, c0 + 1) = v_f32_mac_b(b, v1, O4(hh, c0 + 1) * a, 0);
      }
      ar = MLA_ROT_DG(ar); br = MLA_ROT_DG(br);
    }
  }
}

// Unified single-token path for tails, logit softcap, and cold non-128-aligned D_v (or leftover single-head D_qk
// tail), keeping 4H-4T hot paths (incl. D=576/512) untouched.
MLA_INL void mla_tokens_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                            const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                            const __local__ MlaBatch *bt, __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  const int cnt = bt->cnt;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < cnt; ++tk) {
    const int pb = mla_batch_pb(bt, tk), sl = mla_batch_sl(bt, tk);
    MlaWeights w;
    mla_soft_one(cfg, mla_qk_one(cfg, ln, ten, gr, pb, sl, vm->q4), sm, MLA_REF(w));
    mla_pv_one(cfg, ln, ten, gr, pb, sl, MLA_REF(w), vm->o4);
  }
}

// 4 heads x 4 keys over the full 128-wide chunks: every K row is read once for the 4 heads (4x KV reuse).
MLA_INL void mla_quad_qk_full(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                              const __local__ MlaGroup *gr, const __local__ MlaBatch *bt, __local__ float64 *q4,
                              __local__ MlaQuadAcc *s_p) {
  const int dq_full128 = cfg->dq_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  MlaQuadAcc s = *s_p;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
    const float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->k_cache));
    const float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->k_cache));
    const float128 k2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->k_cache));
    const float128 k3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->k_cache));
    float64 qa = Q4(0, c0), qb = Q4(0, c1);
    s.t0h0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h0, 0), 0);
    s.t1h0 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h0, 0), 0);
    s.t2h0 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h0, 0), 0);
    s.t3h0 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h0, 0), 0);
    qa = Q4(1, c0); qb = Q4(1, c1);
    s.t0h1 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h1, 0), 0);
    s.t1h1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h1, 0), 0);
    s.t2h1 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h1, 0), 0);
    s.t3h1 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h1, 0), 0);
    qa = Q4(2, c0); qb = Q4(2, c1);
    s.t0h2 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h2, 0), 0);
    s.t1h2 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h2, 0), 0);
    s.t2h2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h2, 0), 0);
    s.t3h2 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h2, 0), 0);
    qa = Q4(3, c0); qb = Q4(3, c1);
    s.t0h3 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h3, 0), 0);
    s.t1h3 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h3, 0), 0);
    s.t2h3 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h3, 0), 0);
    s.t3h3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h3, 0), 0);
  }
  *s_p = s;
}

// The 4 x 4 block's dq tail: masked partial K rows, one key at a time.
MLA_INL void mla_quad_qk_tail(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                              const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                              const __local__ MlaBatch *bt, __local__ float64 *q4, __local__ MlaQuadAcc *s_p) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, kv_h0 = gr->kv_h0;
  const int col = dq_full128 << 7, c0 = dq_full128 << 1;
  const char pc = (char)(dq_tail - 1);
  const int64 lanes = ln->lanes, lhi = lanes + 64;
  MlaQuadAcc s = *s_p;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const float128 kt = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_partial_b((int5){col, mla_batch_sl(bt, tk), kv_h0, mla_batch_pb(bt, tk), 0}, ten->k_cache,
                                 pc, 0), SW_LINEAR);
    const float64 ka = v_f32_sel_less_i32_b(lanes, dq_tail, kt.v1, 0.0f);
    const float64 kb = (dq_tail > 64) ? v_f32_sel_less_i32_b(lhi, dq_tail, kt.v2, 0.0f) : (float64)0.0f;
    const float64 p0 = v_f32_mac_b(Q4(0, c0), ka, (dq_tail > 64) ? (Q4(0, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p1 = v_f32_mac_b(Q4(1, c0), ka, (dq_tail > 64) ? (Q4(1, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p2 = v_f32_mac_b(Q4(2, c0), ka, (dq_tail > 64) ? (Q4(2, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p3 = v_f32_mac_b(Q4(3, c0), ka, (dq_tail > 64) ? (Q4(3, c0 + 1) * kb) : (float64)0.0f, 0);
    if (tk == 0) { s.t0h0 += p0; s.t0h1 += p1; s.t0h2 += p2; s.t0h3 += p3; }
    else if (tk == 1) { s.t1h0 += p0; s.t1h1 += p1; s.t1h2 += p2; s.t1h3 += p3; }
    else if (tk == 2) { s.t2h0 += p0; s.t2h1 += p1; s.t2h2 += p2; s.t2h3 += p3; }
    else { s.t3h0 += p0; s.t3h1 += p1; s.t3h2 += p2; s.t3h3 += p3; }
  }
  *s_p = s;
}

// Online softmax update of the 4 x 4 block: one packed reduce per key, 5 exps for the 16 (head, key) pairs.
MLA_INL void mla_quad_soft(const __local__ MlaLanes *ln, const __local__ MlaQuadAcc *s_p, __local__ MlaSoft *sm,
                           const __local__ MlaVlm *vm, __local__ MlaQuadWeights *w) {
  __local__ float64 *dt_arr = vm->dt_arr, *ex_in = vm->ex_in, *ex_out = vm->ex_out;
  const MlaQuadAcc s = *s_p;
  const float64 m_st = sm->m, l_st = sm->l;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const float64 a0 = (tk == 0) ? s.t0h0 : ((tk == 1) ? s.t1h0 : ((tk == 2) ? s.t2h0 : s.t3h0));
    const float64 a1 = (tk == 0) ? s.t0h1 : ((tk == 1) ? s.t1h1 : ((tk == 2) ? s.t2h1 : s.t3h1));
    const float64 a2 = (tk == 0) ? s.t0h2 : ((tk == 1) ? s.t1h2 : ((tk == 2) ? s.t2h2 : s.t3h2));
    const float64 a3 = (tk == 0) ? s.t0h3 : ((tk == 1) ? s.t1h3 : ((tk == 2) ? s.t2h3 : s.t3h3));
    dt_arr[tk] = mla_reduce_add_4(a0, a1, a2, a3, ln->m4, ln->m2, ln->m1);
  }
  const float64 st0 = dt_arr[0], st1 = dt_arr[1], st2 = dt_arr[2], st3 = dt_arr[3];
  const float64 m_blk = v_f32_max_b(v_f32_max_b(st0, st1), v_f32_max_b(st2, st3));
  const float64 m_new = v_f32_max_b(m_st, m_blk);
  ex_in[0] = m_st - m_new;
  ex_in[1] = st0 - m_new;
  ex_in[2] = st1 - m_new;
  ex_in[3] = st2 - m_new;
  ex_in[4] = st3 - m_new;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei < 5; ++ei) {
    ex_out[ei] = tpc_exp_f32_safe(ex_in[ei]);
  }
  const float64 ap = v_f32_sel_grt_f32_b(l_st, 0.0f, ex_out[0], 0.0f);
  const float64 wt0 = ex_out[1], wt1 = ex_out[2], wt2 = ex_out[3], wt3 = ex_out[4];
  sm->l = v_f32_mac_b(l_st, ap, (wt0 + wt1) + (wt2 + wt3), 0);
  sm->m = m_new;
  w->ap = ap;
  w->wt0 = wt0;
  w->wt1 = wt1;
  w->wt2 = wt2;
  w->wt3 = wt3;
}

// 4 heads x 4 keys PV: every V row is read once for the 4 heads.
MLA_INL void mla_quad_pv(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                         const __local__ MlaBatch *bt, const __local__ MlaQuadWeights *w, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  const MlaQuadWeights wq = *w;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
    const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->v_cache));
    const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->v_cache));
    const float128 v2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->v_cache));
    const float128 v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->v_cache));
    float64 ar = wq.ap, r0 = wq.wt0, r1 = wq.wt1, r2 = wq.wt2, r3 = wq.wt3;
    #pragma clang loop unroll(disable)
    for (int hh = 0; hh < 4; ++hh) {
      const float64 a  = MLA_BCAST_DG(ar, 0);
      const float64 w0 = MLA_BCAST_DG(r0, 0);
      const float64 w1 = MLA_BCAST_DG(r1, 0);
      const float64 w2 = MLA_BCAST_DG(r2, 0);
      const float64 w3 = MLA_BCAST_DG(r3, 0);
      float64 oa = O4(hh, c0) * a, ob = O4(hh, c1) * a;
      oa = v_f32_mac_b(w0, v0.v1, oa, 0); ob = v_f32_mac_b(w0, v0.v2, ob, 0);
      oa = v_f32_mac_b(w1, v1.v1, oa, 0); ob = v_f32_mac_b(w1, v1.v2, ob, 0);
      oa = v_f32_mac_b(w2, v2.v1, oa, 0); ob = v_f32_mac_b(w2, v2.v2, ob, 0);
      oa = v_f32_mac_b(w3, v3.v1, oa, 0); ob = v_f32_mac_b(w3, v3.v2, ob, 0);
      O4(hh, c0) = oa; O4(hh, c1) = ob;
      ar = MLA_ROT_DG(ar); r0 = MLA_ROT_DG(r0); r1 = MLA_ROT_DG(r1);
      r2 = MLA_ROT_DG(r2); r3 = MLA_ROT_DG(r3);
    }
  }
}

// HOT 4-head x 4-token update (4x KV reuse + 5 exps / 16 pairs!).
MLA_INL void mla_quad_4t(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                         const __local__ MlaGroup *gr, const __local__ MlaBatch *bt, __local__ MlaSoft *sm,
                         const __local__ MlaVlm *vm) {
  MlaQuadAcc s;
  s.t0h0 = 0.0f; s.t0h1 = 0.0f; s.t0h2 = 0.0f; s.t0h3 = 0.0f;
  s.t1h0 = 0.0f; s.t1h1 = 0.0f; s.t1h2 = 0.0f; s.t1h3 = 0.0f;
  s.t2h0 = 0.0f; s.t2h1 = 0.0f; s.t2h2 = 0.0f; s.t2h3 = 0.0f;
  s.t3h0 = 0.0f; s.t3h1 = 0.0f; s.t3h2 = 0.0f; s.t3h3 = 0.0f;
  mla_quad_qk_full(cfg, ten, gr, bt, vm->q4, MLA_REF(s));
  if (cfg->dq_tail > 0) {
    mla_quad_qk_tail(cfg, ln, ten, gr, bt, vm->q4, MLA_REF(s));
  }
  MlaQuadWeights w;
  mla_quad_soft(ln, MLA_REF(s), sm, vm, MLA_REF(w));
  mla_quad_pv(cfg, ten, gr, bt, MLA_REF(w), vm->o4);
}

// 1 head x 4 keys: packed scores (dual group k = key k) and their online softmax update.
MLA_INL void mla_single_soft(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                             const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                             const __local__ MlaBatch *bt, __local__ MlaSoft *sm, __local__ float64 *q4,
                             __local__ MlaWeights *w) {
  const int dq_full128 = cfg->dq_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const int col = c << 7;
    const float64 qa = Q4(0, (c << 1) + 0), qb = Q4(0, (c << 1) + 1);
    const float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->k_cache));
    const float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->k_cache));
    const float128 k2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->k_cache));
    const float128 k3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->k_cache));
    d0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, d0, 0), 0);
    d1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, d1, 0), 0);
    d2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, d2, 0), 0);
    d3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, d3, 0), 0);
  }
  const float64 sp = mla_reduce_add_4(d0, d1, d2, d3, ln->m4, ln->m2, ln->m1);
  const float64 mn = v_f32_max_b(m_st, mla_max_4dg(sp));
  float64 e0 = 0.0f, e1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei < 2; ++ei) {
    const float64 ev = tpc_exp_f32_safe((ei == 0) ? (m_st - mn) : (sp - mn));
    if (ei == 0) e0 = ev;
    else e1 = ev;
  }
  const float64 al = v_f32_sel_grt_f32_b(l_st, 0.0f, e0, 0.0f);
  sm->l = v_f32_mac_b(l_st, al, mla_sum_4dg(e1), 0);
  sm->m = mn;
  w->a = al;
  w->b = e1;
}

// HOT 1-head x 4-token update (1 packed reduce + 2 exps / 4 toks!).
MLA_INL void mla_single_4t(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                           const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                           const __local__ MlaBatch *bt, __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  __local__ float64 *o4 = vm->o4;
  const int dv_full128 = cfg->dv_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  MlaWeights pw;
  mla_single_soft(cfg, ln, ten, gr, bt, sm, vm->q4, MLA_REF(pw));
  const float64 al = pw.a, wp = pw.b;
  const float64 w0 = MLA_BCAST_DG(wp, 0), w1 = MLA_BCAST_DG(wp, 1);
  const float64 w2 = MLA_BCAST_DG(wp, 2), w3 = MLA_BCAST_DG(wp, 3);
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7;
    const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->v_cache));
    const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->v_cache));
    const float128 v2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->v_cache));
    const float128 v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->v_cache));
    float64 oa = O4(0, (c << 1) + 0) * al;
    float64 ob = O4(0, (c << 1) + 1) * al;
    oa = v_f32_mac_b(w0, v0.v1, oa, 0); ob = v_f32_mac_b(w0, v0.v2, ob, 0);
    oa = v_f32_mac_b(w1, v1.v1, oa, 0); ob = v_f32_mac_b(w1, v1.v2, ob, 0);
    oa = v_f32_mac_b(w2, v2.v1, oa, 0); ob = v_f32_mac_b(w2, v2.v2, ob, 0);
    oa = v_f32_mac_b(w3, v3.v1, oa, 0); ob = v_f32_mac_b(w3, v3.v2, ob, 0);
    O4(0, (c << 1) + 0) = oa;
    O4(0, (c << 1) + 1) = ob;
  }
}
#endif // !MLA_ATTN_SINK

// A fresh token cursor at the row's first candidate key (list entry 0 in DSA mode 3, else the window start).
MLA_INL void mla_cursor_start(const __local__ MlaCfg *cfg, const __local__ MlaRow *rw, __local__ MlaCursor *cur) {
  cur->cur_pos   = (cfg->mask_mode == 3) ? 0 : rw->vis_start;
  cur->cached_lb = -1;
  cur->cached_pb = -1;
  cur->cached_wi = -1;
  cur->cached_w  = 0u;
  cur->blk_rem   = 0;
  cur->blk_sl    = 0;
}

#ifndef MLA_ATTN_SINK
// Token loop of one head group: every visible key of the row, up to 4 per step.
MLA_INL void mla_attend(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaRow *rw, const __local__ MlaGroup *gr, __local__ MlaSoft *sm,
                        const __local__ MlaVlm *vm) {
  const int use_softcap = cfg->use_softcap, dv_tail = cfg->dv_tail, dq_tail = cfg->dq_tail, n_grp = gr->n_grp;
  MlaCursor cur;
  mla_cursor_start(cfg, rw, MLA_REF(cur));
  #pragma clang loop unroll(disable)
  for (;;) {
    MlaBatch bt;
    mla_next_batch(cfg, ten, rw, MLA_REF(cur), MLA_REF(bt));
    const int cnt = bt.cnt;
    if (cnt == 0) {
      break;
    }
    if (cnt < 4 || use_softcap != 0 || dv_tail > 0 || (n_grp == 1 && dq_tail > 0)) {
      mla_tokens_one(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    } else if (n_grp == 4) {
      mla_quad_4t(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    } else {
      mla_single_4t(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    }
  }
}
#endif

#ifdef MLA_ATTN_SINK
// ---------------------------------------------------------------------------------------------------------------
// DeepSeek V4.1 1214 sink attention: blocks of 32 entries so 100% of every block's 512-dim KV fits in 32 KiB
// `k_vlm` with ZERO Pass-2 HBM V-reloads and ZERO VLM spills (`small_vlm = 0`, 65 KiB static VLM).
// Supports 8-head KV reuse (`n_grp == 8`, packing 8 heads x 8 keys per `float64` -> 1 KiB `s_blk`, 2x less HBM
// KV traffic and 2x fewer `exp` calls), 4-head (`n_grp == 4`), and 1-head (`n_grp == 1`) with 2-deep software-
// pipelined HBM loads + `prefetch` and hoisted `win_cache`/`k_cache` loops (zero branches in inner QK/PV).
// ---------------------------------------------------------------------------------------------------------------
#define MLA_DSV4_BLOCK 32

// p rounded to BF16 (nearest even) and kept in FP32, as torch's float to bfloat16 (p is finite and >= 0 here).
MLA_INL float64 mla_dsv4_bf16(float64 p) {
  const uint64 u = (uint64)p;
  return (float64)((u + (((u >> 16u) & 1u) + 0x7FFFu)) & 0xFFFF0000u);
}

// o / l as the IEEE quotient: the reciprocal's quotient corrected by its exact FMA residual. neg_l is -l, or 0 when
// l is +inf, so a row whose l overflowed stays 0 as in model.py.
MLA_INL float64 mla_dsv4_div(float64 o, float64 inv_l, float64 neg_l) {
  const float64 q0 = o * inv_l;
  return v_f32_mac_b(v_f32_mac_b(q0, neg_l, o, 0), inv_l, q0, 0);
}

// Direct block index gather into SLM `pb_blk`/`sl_blk` (pb < 0 encodes ~ring_slot for win_cache).
// Computes the 32-entry block cap `lim` in-place (zero MlaRow struct copy!).
MLA_INL int mla_dsv4_gather_block(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                                  const __local__ MlaRow *rw, __local__ MlaCursor *cur,
                                  __local__ int *pb_blk, __local__ int *sl_blk) {
  int n = 0;
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blk = cfg->max_blocks_per_seq;
  const int num_cb = cfg->num_cache_blocks, q_row = rw->q_row, q_pos = rw->q_pos;
  const int tm = rw->tree_mask, tbase = rw->tree_base;
  int pos = cur->cur_pos;
  int cached_lb = cur->cached_lb, cached_pb = cur->cached_pb;
  if (cfg->mask_mode == 3) {
    const int w = cfg->win_size, kv_len = rw->kv_len;
    const int lim = s_i32_min(rw->sparse_count, (pos | (MLA_DSV4_BLOCK - 1)) + 1);
    const int ring_rows = cfg->ring_rows, ring_qw = rw->ring_qw, ring_qr = rw->ring_qr;
    const int ring_slot = rw->ring_slot, neg_slot = ~ring_slot;
    if (pos < lim) {
      prefetch(gen_addr((int5){pos, q_row, 0, 0, 0}, ten->mask_or_indices), 0);
    }
    #pragma clang loop unroll(disable)
    while (pos < lim && n < MLA_DSV4_BLOCK) {
      const int e = s_i32_ld_g(gen_addr((int5){pos++, q_row, 0, 0, 0}, ten->mask_or_indices));
      if (e < 0 || e >= kv_len) continue;
      if (e < w) {
        if (e > q_pos || ring_slot < 0) continue;
        int back = ring_qw - e;
        if (back < 0) back += w;
        if (tm != 0) {
          const int tj = (q_pos - back) - tbase;
          if ((unsigned int)tj < 16u && (((unsigned int)tm >> (unsigned int)tj) & 1u) == 0u) continue;
        }
        int row = ring_qr - back;
        if (row < 0) row += ring_rows;
        pb_blk[n] = neg_slot;
        sl_blk[n] = row;
        ++n;
      } else {
        const int ci = e - w;
        const int lb = is_pow2_blk ? (ci >> blk_shift) : (ci / block_tokens);
        if (lb >= max_blk) continue;
        if (lb != cached_lb) {
          cached_lb = lb;
          cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, ten->block_tables));
        }
        if (cached_pb < 0 || cached_pb >= num_cb) continue;
        pb_blk[n] = cached_pb;
        sl_blk[n] = is_pow2_blk ? (ci & blk_mask) : (ci - lb * block_tokens);
        ++n;
      }
    }
  } else {
    const int dense_end = s_i32_min(rw->dense_end, q_pos - ((q_pos - pos) & -MLA_DSV4_BLOCK) + 1);
    int blk_rem = cur->blk_rem, blk_sl = cur->blk_sl;
    #pragma clang loop unroll(disable)
    while (pos < dense_end && n < MLA_DSV4_BLOCK) {
      if (blk_rem == 0) {
        const int lb = is_pow2_blk ? (pos >> blk_shift) : (pos / block_tokens);
        if (lb < 0 || lb >= max_blk) {
          pos = dense_end;
          break;
        }
        const int sl = is_pow2_blk ? (pos & blk_mask) : (pos - lb * block_tokens);
        const int take = s_i32_min(dense_end - pos, block_tokens - sl);
        cached_lb = lb;
        cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, ten->block_tables));
        if (cached_pb < 0 || cached_pb >= num_cb) {
          pos += take;
          continue;
        }
        blk_sl = sl;
        blk_rem = take;
      }
      const int step = s_i32_min(blk_rem, MLA_DSV4_BLOCK - n);
      #pragma clang loop unroll(disable)
      for (int k = 0; k < step; ++k) {
        const int tj = (pos + k) - tbase;
        if (tm != 0 && (unsigned int)tj < 16u && (((unsigned int)tm >> (unsigned int)tj) & 1u) == 0u) continue;
        pb_blk[n] = cached_pb;
        sl_blk[n] = blk_sl + k;
        ++n;
      }
      blk_sl += step;
      blk_rem -= step;
      pos += step;
    }
    cur->blk_rem = blk_rem;
    cur->blk_sl = blk_sl;
  }
  cur->cur_pos = pos;
  cur->cached_lb = cached_lb;
  cur->cached_pb = cached_pb;
  if ((n & 1) != 0 && n < MLA_DSV4_BLOCK) {
    pb_blk[n] = pb_blk[n - 1];
    sl_blk[n] = sl_blk[n - 1];
  }
  return n;
}

// General bit-exact QK dot for one key (cold non-512 / non-shared-KV dims, n_grp == 1, d_qk <= 640).
MLA_INL float64 mla_dsv4_qk_direct(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, tensor kt,
                                   int kv_h0, int pbi, int sl, __local__ float64 *q4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail;
  const int total_c = dq_full128 + ((dq_tail > 0) ? 1 : 0);
  const int64 lanes = ln->lanes;
  float64 d0 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < total_c; ++c) {
    const int is_tail = (c == dq_full128) ? 1 : 0;
    const int c0 = c << 1, c1 = c0 + 1;
    float64 k0, k1;
    if (!is_tail) {
      const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pbi, 0}, kt));
      k0 = kf.v1; k1 = kf.v2;
    } else {
      const float128 kf = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){c << 7, sl, kv_h0, pbi, 0}, kt, (char)(dq_tail - 1), 0), SW_LINEAR);
      k0 = v_f32_sel_less_i32_b(lanes, dq_tail, kf.v1, 0.0f);
      k1 = (dq_tail > 64) ? v_f32_sel_less_i32_b(lanes + 64, dq_tail, kf.v2, 0.0f) : (float64)0.0f;
    }
    d0 = v_f32_mac_b(Q4(0, c0), k0, v_f32_mac_b(Q4(0, c1), k1, d0, 0), 0);
  }
  d0 = d0 + v_f32_mov_dual_group_all_b(d0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  d0 = d0 + v_f32_mov_dual_group_all_b(d0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  d0 = d0 + v_f32_mov_group_b(d0, 0xFFFFFFFFu,
                              SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                  SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                              0);
  d0 = d0 + v_f32_shuffle_b(d0, ln->m4, 0, 0);
  d0 = d0 + v_f32_shuffle_b(d0, ln->m2, 0, 0);
  d0 = d0 + v_f32_shuffle_b(d0, ln->m1, 0, 0);
  return d0;
}

// General bit-exact PV accumulate for one key (cold non-512 / non-shared-KV path; n_grp == 1).
MLA_INL void mla_dsv4_pv_direct(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, tensor vt,
                                int kv_h0, int pbi, int sl, float64 bp, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail;
  const int total_c = dv_full128 + ((dv_tail > 0) ? 1 : 0);
  const int64 lanes = ln->lanes;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < total_c; ++c) {
    const int is_tail = (c == dv_full128) ? 1 : 0;
    const int c0 = c << 1, c1 = c0 + 1;
    float64 v0, v1;
    if (!is_tail) {
      const float128 vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pbi, 0}, vt));
      v0 = vf.v1; v1 = vf.v2;
    } else {
      const float128 vf = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){c << 7, sl, kv_h0, pbi, 0}, vt, (char)(dv_tail - 1), 0), SW_LINEAR);
      v0 = v_f32_sel_less_i32_b(lanes, dv_tail, vf.v1, 0.0f);
      v1 = (dv_tail > 64) ? v_f32_sel_less_i32_b(lanes + 64, dv_tail, vf.v2, 0.0f) : (float64)0.0f;
    }
    O4(0, c0) = v_f32_mac_b(bp, v0, O4(0, c0), 0);
    if (!is_tail || dv_tail > 64) O4(0, c1) = v_f32_mac_b(bp, v1, O4(0, c1), 0);
  }
}

#ifdef __TPC__
#define MLA_LD_KV_STREAM(at, t) v_bf16_ld_tnsr_b((at), (t), SW_L0CS)
#else
#define MLA_LD_KV_STREAM(at, t) v_bf16_ld_tnsr_b((at), (t))
#endif

// Paired 11-op/key DG-transpose + swap-group partial reduction (0-ULP identical to two 21-op
// dg_pack4 reductions, ~2.4x faster by interleaving both keys across every 4-cycle VPU stage).
MLA_INL void mla_dsv4_dg_pack4_pair(float64 a0, float64 a1, float64 a2, float64 a3,
                                    float64 b0, float64 b1, float64 b2, float64 b3,
                                    __local__ float64 *out_a, __local__ float64 *out_b) {
  const float64 ua01 = v_f32_mov_dual_group_all_b(a1, 0xFFFFFFFFu, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), a0);
  const float64 va01 = v_f32_mov_dual_group_all_b(a0, 0xFFFFFFFFu, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), a1);
  const float64 ua23 = v_f32_mov_dual_group_all_b(a3, 0xFFFFFFFFu, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), a2);
  const float64 va23 = v_f32_mov_dual_group_all_b(a2, 0xFFFFFFFFu, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), a3);
  const float64 ub01 = v_f32_mov_dual_group_all_b(b1, 0xFFFFFFFFu, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), b0);
  const float64 vb01 = v_f32_mov_dual_group_all_b(b0, 0xFFFFFFFFu, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), b1);
  const float64 ub23 = v_f32_mov_dual_group_all_b(b3, 0xFFFFFFFFu, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), b2);
  const float64 vb23 = v_f32_mov_dual_group_all_b(b2, 0xFFFFFFFFu, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), b3);
  const float64 pa01 = ua01 + va01;
  const float64 pa23 = ua23 + va23;
  const float64 pb01 = ub01 + vb01;
  const float64 pb23 = ub23 + vb23;
  const float64 loa  = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), pa01);
  const float64 hia  = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), pa23);
  const float64 lob  = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), pb01);
  const float64 hib  = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), pb23);
  const float64 pa   = loa + hia;
  const float64 pb   = lob + hib;
  const float64 ga   = v_f32_mov_group_b(pa, 0xFFFFFFFFu,
                                         SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                             SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                         0);
  const float64 gb   = v_f32_mov_group_b(pb, 0xFFFFFFFFu,
                                         SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                             SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                         0);
  *out_a = pa + ga;
  *out_b = pb + gb;
}

// Single-site 2-branch 512-BF16 key fetch (4 full 256B SW_L0CS loads): pb < 0 selects win_cache[~pb],
// pb >= 0 selects k_cache[pb]. Hoisted base coords update only sl and pb.
// Over FP4 pages a k_cache key comes back as its raw codes (v0) and scale bytes (v1); mla_kvq_put unpacks them once
// their loads have landed.
MLA_INL void mla_dsv4_fetch_key_512(tensor k_win, tensor k_main, int pb, int sl,
                                    int5 c0, int5 c1, int5 c2, int5 c3,
                                    __local__ bfloat128 *v0, __local__ bfloat128 *v1,
                                    __local__ bfloat128 *v2, __local__ bfloat128 *v3) {
  const int pbi = (pb < 0) ? ~pb : pb;
  c0[1] = sl; c1[1] = sl; c2[1] = sl; c3[1] = sl;
  c0[3] = pbi; c1[3] = pbi; c2[3] = pbi; c3[3] = pbi;
  if (pb < 0) {
    *v0 = MLA_LD_KV_STREAM(c0, k_win);  *v1 = MLA_LD_KV_STREAM(c1, k_win);
    *v2 = MLA_LD_KV_STREAM(c2, k_win);  *v3 = MLA_LD_KV_STREAM(c3, k_win);
  } else {
#ifdef MLA_KV_FP4
    *v0 = (bfloat128)kvq_ld_latent_codes(k_main, sl, pbi);
    *v1 = (bfloat128)kvq_ld_latent_scales(k_main, sl, pbi, kvq_latent_rows(k_main));
    *v2 = *v0;
    *v3 = *v1;
#else
    *v0 = MLA_LD_KV_STREAM(c0, k_main); *v1 = MLA_LD_KV_STREAM(c1, k_main);
    *v2 = MLA_LD_KV_STREAM(c2, k_main); *v3 = MLA_LD_KV_STREAM(c3, k_main);
#endif
  }
}

#ifdef MLA_KV_FP4
// One fetched key into its four VLM chunks: a ring row as loaded, a page row unpacked. kvq holds the code table and the
// scale index, kept in VLM so they take no register across the block loop.
MLA_INL void mla_kvq_put(__local__ bfloat128 *k, const __local__ bfloat128 *kvq, int pb, bfloat128 a0, bfloat128 a1,
                         bfloat128 a2, bfloat128 a3) {
  if (pb < 0) {
    k[0] = a0; k[1] = a1; k[2] = a2; k[3] = a3;
    return;
  }
  const uchar256 codes = (uchar256)a0, scales = kvq_spread((uchar256)a1);
  #pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) k[c] = kvq_latent_chunk(codes, scales, c, kvq[0], (ushort128)kvq[1]);
}
#endif

// Fused single-site 2-key-ahead software-pipelined HBM stream + VLM BF16-MAC QK for D=512:
//   - Folded `i = -2, 0, 2, ..., n-2` loop uses ONE single fetch site in .text (no prologue dup!).
//   - When shift1 == 0: overlaps 8 in-flight HBM `ld_tnsr SW_L0CS` loads for keys (i+2, i+3) with
//     full VPU QK + DG-transpose reduction + butterfly + scale/max of keys (i, i+1), 0 VRF spills!
//   - When shift1 == 1 (shifted-by-1 multi-token window block): skips 31/32 HBM loads (reusing
//     k_vlm[1..n-1] already populated by t0!) and fetches ONLY the 1 new key (n-1) into k_vlm[0]!
MLA_INL float64 mla_dsv4_stream_qk_512(const __local__ MlaLanes *ln, tensor k_win, tensor k_main,
                                       int kv_h0, int n, int shift1, const __local__ int *pb_blk,
                                       const __local__ int *sl_blk, int n0_s, int n1_s, int slot_off,
                                       float scale, __local__ float64 *q4, __local__ bfloat128 *k_vlm,
                                       __local__ float64 *s_pack, float64 mx) {
  const __local__ bfloat128 *q_bf = (const __local__ bfloat128 *)q4;
  const uint64 g8 = ln->lanes_u & 7u;
  const uint64 g_hi = ln->lanes_u & 8u;
  const uchar256 gm4 = ln->m4, gm2 = ln->m2, gm1 = ln->m1;
  const int has_hi = (n1_s > 0) ? 1 : 0;
  const int nq = has_hi ? 2 : 1;
  const int5 c0 = {0, 0, kv_h0, 0, 0};
  const int5 c1 = {128, 0, kv_h0, 0, 0};
  const int5 c2 = {256, 0, kv_h0, 0, 0};
  const int5 c3 = {384, 0, kv_h0, 0, 0};
  if (shift1) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < (n - 1) << 2; ++k) {
      k_vlm[k] = k_vlm[k + 4];
    }
  }
  const int n_fetch = shift1 ? 1 : n;
  bfloat128 p0 = (bfloat128)0.0bf, p1 = (bfloat128)0.0bf, p2 = (bfloat128)0.0bf, p3 = (bfloat128)0.0bf;
  bfloat128 p4 = (bfloat128)0.0bf, p5 = (bfloat128)0.0bf, p6 = (bfloat128)0.0bf, p7 = (bfloat128)0.0bf;
  float64 s_acc = -1.0e30f;
  #pragma clang loop unroll(disable)
  for (int i = -2; i < n; i += 2) {
    if (i >= 0 && i < n_fetch) {
      const int dst = shift1 ? ((n - 1) << 2) : (i << 2);
#ifdef MLA_KV_FP4
      const __local__ bfloat128 *kvq = k_vlm + (MLA_DSV4_KV_VLM_KEYS << 2);
      mla_kvq_put(k_vlm + dst, kvq, pb_blk[dst >> 2], p0, p1, p2, p3);
      if (!shift1) mla_kvq_put(k_vlm + dst + 4, kvq, pb_blk[i + 1], p4, p5, p6, p7);
#else
      k_vlm[dst + 0] = p0; k_vlm[dst + 1] = p1; k_vlm[dst + 2] = p2; k_vlm[dst + 3] = p3;
      if (!shift1) {
        k_vlm[dst + 4] = p4; k_vlm[dst + 5] = p5; k_vlm[dst + 6] = p6; k_vlm[dst + 7] = p7;
      }
#endif
    }
    if (i + 2 < n_fetch) {
      const int n_sub = shift1 ? 1 : 2;
      #pragma clang loop unroll(disable)
      for (int sub = 0; sub < n_sub; ++sub) {
        const int ki = shift1 ? (n - 1) : (i + 2 + sub);
        bfloat128 t0, t1, t2, t3;
        mla_dsv4_fetch_key_512(k_win, k_main, pb_blk[ki], sl_blk[ki], c0, c1, c2, c3,
                               MLA_REF(t0), MLA_REF(t1), MLA_REF(t2), MLA_REF(t3));
        if (sub == 0) { p0 = t0; p1 = t1; p2 = t2; p3 = t3; }
        else          { p4 = t0; p5 = t1; p6 = t2; p7 = t3; }
      }
    }
    if (i < 0) continue;
    const int has_b = (i + 1 < n) ? 1 : 0;
    const int i1 = i + has_b;
    const __local__ bfloat128 *ka_p = k_vlm + (i  << 2);
    const __local__ bfloat128 *kb_p = k_vlm + (i1 << 2);
    float64 pa = 0.0f, pb = 0.0f;
    #pragma clang loop unroll(disable)
    for (int q = 0; q < nq; ++q) {
      const int rem = (q == 0) ? n0_s : n1_s;
      const __local__ bfloat128 *qp = q_bf + ((slot_off + (q << 2)) << 2);
      const int s1 = (rem > 1) ? 4 : 0;
      const int s2 = (rem > 2) ? 8 : 0;
      const int s3 = (rem > 3) ? 12 : 0;
      float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
      float128 b0 = {0.0f, 0.0f}, b1 = {0.0f, 0.0f}, b2 = {0.0f, 0.0f}, b3 = {0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 4; ++c) {
        const bfloat128 ka = ka_p[c];
        const bfloat128 kb = kb_p[c];
        const bfloat128 q0 = qp[c];
        const bfloat128 q1 = qp[c + s1];
        a0 = v_bf16_mac_acc32_b(q0, ka, a0);
        b0 = v_bf16_mac_acc32_b(q0, kb, b0);
        const bfloat128 q2 = qp[c + s2];
        a1 = v_bf16_mac_acc32_b(q1, ka, a1);
        b1 = v_bf16_mac_acc32_b(q1, kb, b1);
        const bfloat128 q3 = qp[c + s3];
        a2 = v_bf16_mac_acc32_b(q2, ka, a2);
        b2 = v_bf16_mac_acc32_b(q2, kb, b2);
        a3 = v_bf16_mac_acc32_b(q3, ka, a3);
        b3 = v_bf16_mac_acc32_b(q3, kb, b3);
      }
      const float64 sa0 = a0.v1 + a0.v2, sb0 = b0.v1 + b0.v2;
      const float64 sa1 = a1.v1 + a1.v2, sb1 = b1.v1 + b1.v2;
      const float64 sa2 = a2.v1 + a2.v2, sb2 = b2.v1 + b2.v2;
      const float64 sa3 = a3.v1 + a3.v2, sb3 = b3.v1 + b3.v2;
      float64 ra = 0.0f, rb = 0.0f;
      mla_dsv4_dg_pack4_pair(sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3, MLA_REF(ra), MLA_REF(rb));
      pa = (q == 0) ? ra : v_f32_sel_eq_u32_b(g_hi, 0u, pa, ra);
      pb = (q == 0) ? rb : v_f32_sel_eq_u32_b(g_hi, 0u, pb, rb);
    }
    pa = pa + v_f32_shuffle_b(pa, gm4, 0, 0);
    pb = pb + v_f32_shuffle_b(pb, gm4, 0, 0);
    pa = pa + v_f32_shuffle_b(pa, gm2, 0, 0);
    pb = pb + v_f32_shuffle_b(pb, gm2, 0, 0);
    pa = pa + v_f32_shuffle_b(pa, gm1, 0, 0);
    pb = pb + v_f32_shuffle_b(pb, gm1, 0, 0);
    const float64 sca = pa * scale;
    const float64 scb = pb * scale;
    mx = v_f32_max_b(mx, sca);
    if (has_b) mx = v_f32_max_b(mx, scb);
    const unsigned int k8 = (unsigned int)(i & 7);
    s_acc = (k8 == 0u) ? (float64)(-1.0e30f) : s_acc;
    s_acc = v_f32_sel_eq_u32_b(g8, k8, sca, s_acc);
    if (has_b) s_acc = v_f32_sel_eq_u32_b(g8, k8 + 1u, scb, s_acc);
    if (k8 == 6u || !has_b || i + 2 >= n) s_pack[i >> 3] = s_acc;
  }
  return mx;
}

// Unified 2-head x 4-chunk (full 512-dim) register-resident pure-VLM BF16-MAC PV for D=512:
//   - Linear VLM pointer stepping (`vp += 4`, auto_inc!) overlaps 4 VLM loads with 2 mov_dg +
//     1 shuffle + 8 BF16 MACs (~13-14 bundles/key, 0 VLM spills!).
MLA_INL void mla_dsv4_pv_vlm_512(const __local__ MlaLanes *ln, int n, int ng, int n0_s, int n1_s,
                                 int slot_off, float64 a_rescale, const __local__ float64 *b_pack,
                                 const __local__ bfloat128 *k_vlm, __local__ float64 *o4) {
  const uint64 sh_base = ln->sh_base;
  const int has_hi = (n1_s > 0) ? 1 : 0;
  const int n_halves = has_hi ? 2 : 1;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_halves; ++hh) {
    const int n_cur = (hh == 0) ? n0_s : n1_s;
    const int n_pairs = (n_cur + 1) >> 1;
    const int hb = slot_off + (hh << 2);
    const float64 a_half = has_hi ? ((hh == 0) ? MLA_DUP_G0(a_rescale) : MLA_DUP_G1(a_rescale)) : a_rescale;
    #pragma clang loop unroll(disable)
    for (int p = 0; p < n_pairs; ++p) {
      const int s0 = hb + (p << 1);
      const int has_s1 = ((p << 1) + 1 < n_cur) ? 1 : 0;
      const int r0 = s0 * 8, r1 = has_s1 ? ((s0 + 1) * 8) : r0;
      const float64 a_p = (p != 0)
          ? v_f32_mov_dual_group_all_b(a_half, 0xFFFFFFFFu, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0)
          : a_half;
      const float64 ah0 = MLA_BCAST_DG(a_p, 0);
      const float64 ah1 = MLA_BCAST_DG(a_p, 1);
      float128 o0a = {o4[r0 + 0] * ah0, o4[r0 + 1] * ah0};
      float128 o0b = {o4[r0 + 2] * ah0, o4[r0 + 3] * ah0};
      float128 o0c = {o4[r0 + 4] * ah0, o4[r0 + 5] * ah0};
      float128 o0d = {o4[r0 + 6] * ah0, o4[r0 + 7] * ah0};
      float128 o1a = {o4[r1 + 0] * ah1, o4[r1 + 1] * ah1};
      float128 o1b = {o4[r1 + 2] * ah1, o4[r1 + 3] * ah1};
      float128 o1c = {o4[r1 + 4] * ah1, o4[r1 + 5] * ah1};
      float128 o1d = {o4[r1 + 6] * ah1, o4[r1 + 7] * ah1};
      const __local__ bfloat128 *vp = k_vlm;
      #pragma clang loop unroll(disable)
      for (int g = 0; g < ng; ++g) {
        const float64 bv = b_pack[g];
        const float64 bp_g = has_hi ? ((hh == 0) ? MLA_DUP_G0(bv) : MLA_DUP_G1(bv)) : bv;
        const uint64 bpu = (uint64)bp_g;
        float64 bp_bf2 = (float64)(bpu | (bpu >> 16u));
        if (p != 0) {
          bp_bf2 = v_f32_mov_dual_group_all_b(bp_bf2, 0xFFFFFFFFu, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0);
        }
        const int cnt_g = s_i32_min(8, n - (g << 3));
        uint64 sh_u = sh_base;
        float64 bp_cur = v_f32_shuffle_b(bp_bf2, (uchar256)sh_u, 0, bp_bf2);
        sh_u = sh_u + 0x01010101u;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < cnt_g; ++k) {
          const bfloat128 v0 = vp[0];
          const bfloat128 v1 = vp[1];
          const bfloat128 v2 = vp[2];
          const bfloat128 v3 = vp[3];
          vp += 4;
          const bfloat128 w0 = (bfloat128)MLA_BCAST_DG(bp_cur, 0);
          const bfloat128 w1 = (bfloat128)MLA_BCAST_DG(bp_cur, 1);
          bp_cur = v_f32_shuffle_b(bp_bf2, (uchar256)sh_u, 0, bp_bf2);
          sh_u = sh_u + 0x01010101u;
          o0a = v_bf16_mac_acc32_b(w0, v0, o0a); o1a = v_bf16_mac_acc32_b(w1, v0, o1a);
          o0b = v_bf16_mac_acc32_b(w0, v1, o0b); o1b = v_bf16_mac_acc32_b(w1, v1, o1b);
          o0c = v_bf16_mac_acc32_b(w0, v2, o0c); o1c = v_bf16_mac_acc32_b(w1, v2, o1c);
          o0d = v_bf16_mac_acc32_b(w0, v3, o0d); o1d = v_bf16_mac_acc32_b(w1, v3, o1d);
        }
      }
      o4[r0 + 0] = o0a.v1; o4[r0 + 1] = o0a.v2; o4[r0 + 2] = o0b.v1; o4[r0 + 3] = o0b.v2;
      o4[r0 + 4] = o0c.v1; o4[r0 + 5] = o0c.v2; o4[r0 + 6] = o0d.v1; o4[r0 + 7] = o0d.v2;
      if (has_s1) {
        o4[r1 + 0] = o1a.v1; o4[r1 + 1] = o1a.v2; o4[r1 + 2] = o1b.v1; o4[r1 + 3] = o1b.v2;
        o4[r1 + 4] = o1c.v1; o4[r1 + 5] = o1c.v2; o4[r1 + 6] = o1d.v1; o4[r1 + 7] = o1d.v2;
      }
    }
  }
}

// Single 32-key block execution: fused pipelined Stream+QK (or shift1 reuse), paired non-positive
// exp softmax, and unified 2H x 4C register-resident PV (with general cold fallback for non-512).
MLA_INL void mla_dsv4_run_block(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                                const __local__ MlaTensors *ten, int kv_h0,
                                int n0_s, int n1_s, int slot_off, int n, int shift1,
                                const __local__ int *pb_blk, const __local__ int *sl_blk,
                                __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  __local__ float64 *s_pack = vm->s_blk;
  const int ng = (n + 7) >> 3;
  const float scale = cfg->scale;
  const uint64 g8 = ln->lanes_u & 7u;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 mx = m_st;
  const tensor k_win = ten->win_cache, k_main = ten->k_cache, v_main = ten->v_cache;
  const uint64 sh_base = ln->sh_base;
  const uchar256 gm4 = ln->m4, gm2 = ln->m2, gm1 = ln->m1;
#ifdef MLA_KV_FP4
  const int is_512_sh = 1;  // mla_dsv4_setup refuses any other shape, so the general paths compile out
#else
  const int is_512_sh = (cfg->dq_full128 == 4 && cfg->dq_tail == 0 && cfg->dv_full128 == 4 &&
                         cfg->dv_tail == 0 && cfg->shared_kv != 0);
#endif
  __local__ bfloat128 *k_vlm = vm->k_vlm;
  if (is_512_sh) {
    mx = mla_dsv4_stream_qk_512(ln, k_win, k_main, kv_h0, n, shift1, pb_blk, sl_blk,
                                n0_s, n1_s, slot_off, scale, vm->q4, k_vlm, s_pack, mx);
  } else {
    #pragma clang loop unroll(disable)
    for (int gi = 0; gi < ng; ++gi) s_pack[gi] = -1.0e30f;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const int pb = pb_blk[i], sl = sl_blk[i];
      const tensor kt = (pb < 0) ? k_win : k_main;
      const int pbi = (pb < 0) ? ~pb : pb;
      const float64 sc = mla_dsv4_qk_direct(cfg, ln, kt, kv_h0, pbi, sl, vm->q4) * scale;
      mx = v_f32_max_b(mx, sc);
      const int gi = i >> 3;
      s_pack[gi] = v_f32_sel_eq_u32_b(g8, (unsigned int)(i & 7), sc, s_pack[gi]);
    }
  }

  // Single paired non-positive exp site covering s_pack[0..ng-1] and (m_st - mx), plus 3-step
  // intra-group butterfly sum for bk_l (cuts 8 serial shuffles+adds per group to 3).
  float64 e_rescale = 0.0f;
  float64 bk_l = 0.0f;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei <= ng; ei += 2) {
    const float64 x0 = (ei == ng) ? (m_st - mx) : (s_pack[ei] - mx);
    const float64 x1 = (ei + 1 == ng) ? (m_st - mx)
                                      : ((ei + 1 < ng) ? (s_pack[ei + 1] - mx) : (float64)0.0f);
    float64 ev0, ev1;
    TPC_EXP_NEG_F32_PAIR(x0, x1, ev0, ev1);
    #pragma clang loop unroll(disable)
    for (int sub = 0; sub < 2; ++sub) {
      const int idx = ei + sub;
      if (idx > ng) break;
      const float64 ev = (sub == 0) ? ev0 : ev1;
      if (idx == ng) {
        e_rescale = ev;
      } else {
        s_pack[idx] = mla_dsv4_bf16(ev);
        const int cnt_g = s_i32_min(8, n - (idx << 3));
        float64 ev_m = (cnt_g == 8) ? ev : v_f32_sel_less_i32_b((int64)g8, cnt_g, ev, 0.0f);
        ev_m = ev_m + v_f32_shuffle_b(ev_m, gm4, 0, 0);
        ev_m = ev_m + v_f32_shuffle_b(ev_m, gm2, 0, 0);
        ev_m = ev_m + v_f32_shuffle_b(ev_m, gm1, 0, 0);
        bk_l = bk_l + ev_m;
      }
    }
  }
  const float64 a = v_f32_sel_grt_f32_b(l_st, 0.0f, e_rescale, 0.0f);

  __local__ float64 *o4 = vm->o4;
  if (is_512_sh) {
    mla_dsv4_pv_vlm_512(ln, n, ng, n0_s, n1_s, slot_off, a, s_pack, k_vlm, o4);
  } else {
    const int dv_chunks = (cfg->dv_full128 << 1) + (cfg->dv_tail > 0 ? (cfg->dv_tail > 64 ? 2 : 1) : 0);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < dv_chunks; ++c) {
      O4(0, c) = O4(0, c) * a;
    }
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const uint64 br_u = sh_base | ((unsigned int)(i & 7) * 0x01010101u);
      const float64 bp = v_f32_shuffle_b(s_pack[i >> 3], (uchar256)br_u, 0, 0);
      const int pb = pb_blk[i], sl = sl_blk[i];
      const tensor vt = (pb < 0) ? k_win : v_main;
      const int pbi = (pb < 0) ? ~pb : pb;
      mla_dsv4_pv_direct(cfg, ln, vt, kv_h0, pbi, sl, bp, o4);
    }
  }
  const float64 l_scaled = l_st * a;
  sm->l = l_scaled + bk_l;
  sm->m = mx;
}

// Unified 1-token / 2-token shared-KV block loop over 32-key VLM blocks, then sink logit.
MLA_INL void mla_dsv4_attend_multi(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                                   const __local__ MlaTensors *ten, const __local__ MlaRow *rw,
                                   int n_toks, int head, int kv_h0, int n_h, __local__ MlaSoft *sm,
                                   const __local__ MlaVlm *vm) {
  MlaCursor cur[2];
  int lim[2];
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_toks; ++ti) {
    lim[ti] = (cfg->mask_mode == 3) ? rw[ti].sparse_count : rw[ti].dense_end;
    mla_cursor_start(cfg, rw + ti, MLA_REF(cur[ti]));
  }
  int pb_blk[2 * MLA_DSV4_BLOCK], sl_blk[2 * MLA_DSV4_BLOCK];
  const uint64 g_hi = ln->lanes_u & 8u;
  #pragma clang loop unroll(disable)
  while (cur[0].cur_pos < lim[0] || (n_toks == 2 && cur[1].cur_pos < lim[1])) {
    int n_tok[2];
    n_tok[0] = 0; n_tok[1] = 0;
    #pragma clang loop unroll(disable)
    for (int ti = 0; ti < n_toks; ++ti) {
      if (cur[ti].cur_pos < lim[ti]) {
        const int off = (ti == 0) ? 0 : MLA_DSV4_BLOCK;
        n_tok[ti] = mla_dsv4_gather_block(cfg, ten, rw + ti, MLA_REF(cur[ti]),
                                          MLA_REF(pb_blk[0]) + off, MLA_REF(sl_blk[0]) + off);
      }
    }
    const int n0 = n_tok[0], n1 = n_tok[1];
    int exact = (n_toks == 2 && n0 > 0 && n0 == n1) ? 1 : 0;
    int shift1 = 0;
    if (exact) {
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n0; ++k) {
        if (pb_blk[k] != pb_blk[MLA_DSV4_BLOCK + k] || sl_blk[k] != sl_blk[MLA_DSV4_BLOCK + k]) {
          exact = 0;
          break;
        }
      }
      if (!exact && n0 >= 2) {
        shift1 = 1;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n0 - 1; ++k) {
          if (pb_blk[k + 1] != pb_blk[MLA_DSV4_BLOCK + k] || sl_blk[k + 1] != sl_blk[MLA_DSV4_BLOCK + k]) {
            shift1 = 0;
            break;
          }
        }
      }
    }
    const int n_passes = (n_toks == 1 || exact) ? 1 : 2;
    #pragma clang loop unroll(disable)
    for (int pass = 0; pass < n_passes; ++pass) {
      const int ti = (n_passes == 1) ? 0 : pass;
      const int nt = n_tok[ti];
      if (nt == 0) continue;
      const int n0_s = (n_toks == 1) ? ((n_h > 4) ? 4 : n_h) : n_h;
      const int n1_s = (n_toks == 1) ? ((n_h > 4) ? (n_h - 4) : 0) : (exact ? n_h : 0);
      const int slot_off = (n_passes == 2) ? (ti << 2) : 0;
      MlaSoft st = *sm;
      if (n_passes == 2) {
        st.m = (ti == 0) ? MLA_DUP_G0(st.m) : MLA_DUP_G1(st.m);
        st.l = (ti == 0) ? MLA_DUP_G0(st.l) : MLA_DUP_G1(st.l);
      }
      const int off = (ti == 0) ? 0 : MLA_DSV4_BLOCK;
      mla_dsv4_run_block(cfg, ln, ten, kv_h0, n0_s, n1_s, slot_off, nt, (ti == 1) ? shift1 : 0,
                         MLA_REF(pb_blk[0]) + off, MLA_REF(sl_blk[0]) + off, MLA_REF(st), vm);
      if (n_passes == 2) {
        const uint64 mask_t = (ti == 0) ? 0u : 8u;
        sm->m = v_f32_sel_eq_u32_b(g_hi, mask_t, st.m, sm->m);
        sm->l = v_f32_sel_eq_u32_b(g_hi, mask_t, st.l, sm->l);
      } else {
        *sm = st;
      }
    }
  }
  const float64 sink = mla_sink_init_n(ten->attn_sink, head, n_h, (n_toks == 2) ? 1 : 0, ln->lanes);
  const float64 e = tpc_exp_f32_safe(sink - sm->m);
  sm->l = sm->l + e;
}

// The row's window ring for the split list: q_pos mod W and mod R (so an entry's ring row needs no division) and its
// chat slot from row_slots. ring_slot is -1 (no window keys) without a split, at a negative q_pos or for a slot outside
// win_cache's slots.
MLA_INL void mla_dsv4_row_ring(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten, __local__ MlaRow *rw) {
  const int w = cfg->win_size, q_pos = rw->q_pos, rr = cfg->ring_rows;
  int slot = -1, qw = 0, qr = 0;
  if (w > 0 && q_pos >= 0) {
    slot = s_i32_ld_g(gen_addr((int5){rw->q_row, 0, 0, 0, 0}, ten->row_slots));
    qw = q_pos % w;
    qr = (rr == w) ? qw : (q_pos % rr);
  }
  rw->ring_qw = qw;
  rw->ring_qr = qr;
  rw->ring_slot = (slot >= 0 && slot < cfg->ring_slots) ? slot : -1;
}

// The variant's launch constants and faults. It takes one sink logit per query head, no softcap and no tree mask
// (mode 2). DSA mode 3 with sliding_window W > 0 splits the list; the split needs a ring that holds the window
// (R >= W), ring rows of at least d_qk and d_v values, the kv heads, a slot and a row_slots entry per launch row.
// Returns 0 for a launch that must fail loudly (P1-19).
MLA_INL int mla_dsv4_setup(__local__ MlaCfg *cfg, const __local__ MlaTensors *ten, int flags) {
  const int w = (cfg->mask_mode == 3) ? s_i32_max(cfg->sliding_window, 0) : 0;
  const int rows = s_i32_min(cfg->num_q, s_i32_min(cfg->bt_rows, s_i32_min(cfg->meta_rows, cfg->mask_rows)));
  const int width = s_i32_max(cfg->d_qk, cfg->d_v);
  cfg->win_size = w;
  cfg->ring_rows = get_dim_size(ten->win_cache, 1);
  cfg->ring_slots = get_dim_size(ten->win_cache, 3);
  if ((int)get_dim_size(ten->attn_sink, 0) < cfg->h_q || (flags & MLA_FLAG_SOFTCAP) != 0 || cfg->mask_mode == 2) {
    return 0;
  }
  cfg->shared_kv = (flags & MLA_FLAG_SHARED_KV) ? 1 : 0;
#ifdef MLA_KV_FP4
  if (kvq_latent_rows(ten->k_cache) == 0) cfg->num_cache_blocks = 0;  // no FP4 page: every stored entry is skipped
  if (cfg->d_qk != 512 || cfg->shared_kv == 0) return 0;
#endif
  if (w == 0) return 1;
  return (cfg->ring_rows >= w && (int)get_dim_size(ten->win_cache, 0) >= width &&
          (int)get_dim_size(ten->win_cache, 2) >= cfg->h_kv && cfg->ring_slots > 0 &&
          (int)get_dim_size(ten->row_slots, 0) >= rows) ? 1 : 0;
}

#define MLA_NORMALIZE(o, inv_l, neg_l) mla_dsv4_div(o, inv_l, neg_l)
#else
// The normalize of mla_store_norm: o * (1 / l).
#define MLA_NORMALIZE(o, inv_l, neg_l) o * inv_l
#endif

// emit_unnormalized: FP32 accumulators (exact even/odd zip back to linear order) and l as out_lse.
MLA_INL void mla_store_unnorm(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                              const __local__ MlaTensors *ten, const __local__ MlaRow *rw, int hi, int hh,
                              float64 lv, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, q_row = rw->q_row;
  const uint64 lanes_u = ln->lanes_u;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7;
    const float128 lin = mla_zip_even_odd_f32(O4(hh, (c << 1) + 0), O4(hh, (c << 1) + 1), lanes_u);
    v_f32_st_tnsr((int5){col,      hi, q_row, 0, 0}, ten->out, lin.v1);
    v_f32_st_tnsr((int5){col + 64, hi, q_row, 0, 0}, ten->out, lin.v2);
  }
  if (dv_tail > 0) {
    const int col = dv_full128 << 7;
    const int n0 = s_i32_min(64, dv_tail);
#ifdef MLA_ATTN_SINK
    v_f32_st_tnsr_partial((int5){col, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 0),
                          (char)(n0 - 1), 0);
#else
    if (n0 == 64) {
      v_f32_st_tnsr((int5){col, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 0));
    } else {
      v_f32_st_tnsr_partial((int5){col, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 0),
                            (char)(n0 - 1), 0);
    }
#endif
    if (dv_tail > 64) {
      v_f32_st_tnsr_partial((int5){col + 64, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 1),
                            (char)(dv_tail - 65), 0);
    }
  }
#ifndef MLA_ATTN_SINK
  v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, ten->out_lse, lv, 0, 0);
#else
  (void)lv;
#endif
}

// Normalized BF16 output and the natural-log LSE (m alone when the row saw no key).
#ifdef MLA_ATTN_SINK
// Sink variant hoists rcp(l) and log(l) ONCE across all n_grp packed heads (8x fewer rcp/log calls).
MLA_INL void mla_store_norm_pre(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                                int q_row, int hi, int hh,
                                float64 inv_l, float64 neg_l,
                                __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail;
  const int total_c = dv_full128 + ((dv_tail > 0) ? 1 : 0);
  #pragma clang loop unroll(disable)
  for (int c = 0; c < total_c; ++c) {
    const int is_tail = (c == dv_full128) ? 1 : 0;
    const float64 o0 = MLA_NORMALIZE(O4(hh, (c << 1) + 0), inv_l, neg_l);
    const float64 o1 = (!is_tail || dv_tail > 64) ? MLA_NORMALIZE(O4(hh, (c << 1) + 1), inv_l, neg_l) : (float64)0.0f;
    const float128 pair = {o0, o1};
    if (!is_tail) {
      v_bf16_st_tnsr((int5){c << 7, hi, q_row, 0, 0}, ten->out, convert_float128_to_bfloat128(pair, SW_RHNE));
    } else {
      v_bf16_st_tnsr_partial((int5){c << 7, hi, q_row, 0, 0}, ten->out,
                             convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE), (char)(dv_tail - 1), 0);
    }
  }
}
#else
MLA_INL void mla_store_norm(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, int hi, int hh, float64 mv, float64 lv,
                            __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, q_row = rw->q_row;
  const float64 inv_l = tpc_rcp_nonneg_f32(lv);
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const float128 pair = {MLA_NORMALIZE(O4(hh, (c << 1) + 0), inv_l, neg_l),
                           MLA_NORMALIZE(O4(hh, (c << 1) + 1), inv_l, neg_l)};
    v_bf16_st_tnsr((int5){c << 7, hi, q_row, 0, 0}, ten->out, convert_float128_to_bfloat128(pair, SW_RHNE));
  }
  if (dv_tail > 0) {
    const float64 sec = (dv_tail > 64) ? (MLA_NORMALIZE(O4(hh, (dv_full128 << 1) + 1), inv_l, neg_l)) : (float64)0.0f;
    const float128 pair = {MLA_NORMALIZE(O4(hh, (dv_full128 << 1) + 0), inv_l, neg_l), sec};
    v_bf16_st_tnsr_partial((int5){dv_full128 << 7, hi, q_row, 0, 0}, ten->out,
                           convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE), (char)(dv_tail - 1), 0);
  }
  const float64 lse = v_f32_sel_grt_f32_b(lv, 0.0f, mv + tpc_log_pos_f32_safe(lv), mv);
  v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, ten->out_lse, lse, 0, 0);
}
#endif

#ifdef MLA_ATTN_SINK
// Single flat sink epilogue covering both 1-token (n_h in [1..8]) and 2-token (n_h in [1..4], G0/G1).
MLA_INL void mla_dsv4_epilogue(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                               const __local__ MlaTensors *ten, int q_row0,
                               int n_toks, int head, int n_h, const __local__ MlaSoft *sm,
                               __local__ float64 *o4) {
  const int emit_unnormalized = cfg->emit_unnormalized;
  const float64 m_st = sm->m, l_st = sm->l;
  const float64 inv_all = (emit_unnormalized == 0) ? mla_rcp_nonneg_f32_compact(l_st) : (float64)0.0f;
  const float64 neg_all = (emit_unnormalized == 0)
                              ? v_f32_sel_grt_u32_b((uint64)l_st, 0x7F7FFFFFu, 0.0f, -l_st)
                              : (float64)0.0f;
  const float64 lse_all = (emit_unnormalized == 0)
                              ? v_f32_sel_grt_f32_b(l_st, 0.0f, m_st + tpc_log_pos_f32_safe(l_st), m_st)
                              : l_st;
  const int split_g = (n_toks == 2 || n_h > 4) ? 1 : 0;
  const int total_s = (n_toks == 2) ? (n_h << 1) : n_h;
  const int g1_at = (n_toks == 2) ? n_h : 4;
  float64 ir = split_g ? MLA_DUP_G0(inv_all) : inv_all;
  float64 nr = split_g ? MLA_DUP_G0(neg_all) : neg_all;
  float64 sr = split_g ? MLA_DUP_G0(lse_all) : lse_all;
  #pragma clang loop unroll(disable)
  for (int idx = 0; idx < total_s; ++idx) {
    if (split_g && idx == g1_at) {
      ir = MLA_DUP_G1(inv_all);
      nr = MLA_DUP_G1(neg_all);
      sr = MLA_DUP_G1(lse_all);
    }
    const int is_t1 = (n_toks == 2 && idx >= n_h) ? 1 : 0;
    const int hh = is_t1 ? (idx - n_h) : idx;
    const int sl = is_t1 ? (4 + hh) : idx;
    const int qr = q_row0 + is_t1;
    const int hi = head + hh;
    const float64 sv = MLA_BCAST_DG(sr, 0);
    if (emit_unnormalized != 0) {
      MlaRow r_out;
      r_out.q_row = qr;
      mla_store_unnorm(cfg, ln, ten, MLA_REF(r_out), hi, sl, sv, o4);
    } else {
      mla_store_norm_pre(cfg, ten, qr, hi, sl, MLA_BCAST_DG(ir, 0), MLA_BCAST_DG(nr, 0), o4);
    }
    v_f32_st_tnsr_partial((int5){hi, qr, 0, 0, 0}, ten->out_lse, sv, 0, 0);
    ir = MLA_ROT_DG(ir);
    nr = MLA_ROT_DG(nr);
    sr = MLA_ROT_DG(sr);
  }
}

// One or two query rows: seq_meta, visible key ranges, window rings, then head groups (n_h in [1..8]).
MLA_INL void mla_dsv4_rows(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                           const __local__ MlaTensors *ten, int q_row0, int n_toks,
                           const __local__ MlaVlm *vm) {
  MlaRow rw[2];
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_toks; ++ti) {
    const int qr = q_row0 + ti;
    const int kv_len = s_i32_max(s_i32_ld_g(gen_addr((int5){0, qr, 0, 0, 0}, ten->seq_meta)), 0);
    const int q_pos  = s_i32_ld_g(gen_addr((int5){1, qr, 0, 0, 0}, ten->seq_meta));
    const int raw_tm = s_i32_ld_g(gen_addr((int5){2, qr, 0, 0, 0}, ten->seq_meta));
    const int raw_sp = s_i32_ld_g(gen_addr((int5){3, qr, 0, 0, 0}, ten->seq_meta));
    rw[ti].q_row = qr;
    rw[ti].kv_len = kv_len;
    rw[ti].q_pos = q_pos;
    rw[ti].tree_mask = raw_tm & 0xFFFF;
    rw[ti].tree_base = q_pos - ((raw_tm >> 16) & 15);
    rw[ti].sparse_count = s_i32_min(s_i32_max(raw_sp, 0), cfg->mask_dim0);
    rw[ti].vis_start = (cfg->sliding_window > 0) ? s_i32_max(0, q_pos - cfg->sliding_window + 1) : 0;
    int vis_end = kv_len;
    if (cfg->mask_mode == 0) {
      vis_end = s_i32_min(kv_len, s_i32_max(q_pos + 1, 0));
    } else if (cfg->mask_mode == 1) {
      const int bs = (cfg->diff_block_size > 1) ? cfg->diff_block_size : 1;
      const int blk_end_pos = (q_pos >= 0) ? (((q_pos / bs) + 1) * bs) : 0;
      vis_end = s_i32_min(kv_len, s_i32_max(blk_end_pos, 0));
    }
    rw[ti].dense_end = vis_end;
    mla_dsv4_row_ring(cfg, ten, MLA_REF(rw[ti]));
  }
  const int h_kv = cfg->h_kv, gqa_group = cfg->gqa_group, h_end = cfg->h_end;
  const int is_512_sh = (cfg->dq_full128 == 4 && cfg->dq_tail == 0 && cfg->dv_full128 == 4 &&
                         cfg->dv_tail == 0 && cfg->shared_kv != 0);
  int head = cfg->begin[0];
  #pragma clang loop unroll(disable)
  while (head < h_end) {
    const int kv_h0 = (h_kv == 1) ? 0 : (head / gqa_group);
    const int grp_end = (h_kv == 1) ? h_end : s_i32_min(h_end, (kv_h0 + 1) * gqa_group);
    const int avail = grp_end - head;
    const int n_h = is_512_sh ? s_i32_min(avail, (n_toks == 2) ? 4 : 8) : 1;
    #pragma clang loop unroll(disable)
    for (int ti = 0; ti < n_toks; ++ti) {
      mla_dsv4_load_q(cfg, ln, ten, q_row0 + ti, head, n_h, ti << 2, vm->q4, vm->o4);
    }
    MlaSoft sm;
    sm.m = -1.0e30f;
    sm.l = 0.0f;
    mla_dsv4_attend_multi(cfg, ln, ten, MLA_REF(rw[0]), n_toks, head, kv_h0, n_h, MLA_REF(sm), vm);
    mla_dsv4_epilogue(cfg, ln, ten, q_row0, n_toks, head, n_h, MLA_REF(sm), vm->o4);
    head += n_h;
  }
}
#else
// Single shared epilogue (rotates `m_st`/`l_st` dual-groups when `n_grp >= 4`).
MLA_INL void mla_epilogue(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                          const __local__ MlaRow *rw, const __local__ MlaGroup *gr, const __local__ MlaSoft *sm,
                          __local__ float64 *o4) {
  const int head = gr->head, n_grp = gr->n_grp, emit_unnormalized = cfg->emit_unnormalized;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 mr = m_st, lr = l_st;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_grp; ++hh) {
    const int hi = head + hh;
    const float64 mv = (n_grp >= 4) ? MLA_BCAST_DG(mr, 0) : m_st;
    const float64 lv = (n_grp >= 4) ? MLA_BCAST_DG(lr, 0) : l_st;
    if (emit_unnormalized != 0) {
      mla_store_unnorm(cfg, ln, ten, rw, hi, hh, lv, o4);
    } else {
      mla_store_norm(cfg, ten, rw, hi, hh, mv, lv, o4);
    }
    mr = MLA_ROT_DG(mr);
    lr = MLA_ROT_DG(lr);
  }
}

// One head group: query load, online softmax over the row's visible keys, epilogue.
MLA_INL void mla_head_group(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                            const __local__ MlaTensors *ten, const __local__ MlaRow *rw, __local__ MlaGroup *gr,
                            const __local__ MlaVlm *vm) {
  const int head = gr->head, h_kv = cfg->h_kv, gqa_group = cfg->gqa_group, h_end = cfg->h_end;
  const int kv_h0 = (h_kv == 1) ? 0 : (head / gqa_group);
  const int n_grp = ((head + 3 < h_end) && (kv_h0 == ((h_kv == 1) ? 0 : ((head + 3) / gqa_group)))) ? 4 : 1;
  gr->kv_h0 = kv_h0;
  gr->n_grp = n_grp;
  mla_load_q(cfg, ln, ten, rw, gr, vm->q4, vm->o4);
  MlaSoft sm;
  sm.m = -1.0e30f;
  sm.l = 0.0f;
  mla_attend(cfg, ln, ten, rw, gr, MLA_REF(sm), vm);
  mla_epilogue(cfg, ln, ten, rw, gr, MLA_REF(sm), vm->o4);
}

// One query row: seq_meta, its visible key range, then every head group of the member's head range.
MLA_INL void mla_row(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                     __local__ MlaRow *rw, const __local__ MlaVlm *vm) {
  const int q_row = rw->q_row, h_end = cfg->h_end;
  rw->kv_len     = s_i32_max(s_i32_ld_g(gen_addr((int5){0, q_row, 0, 0, 0}, ten->seq_meta)), 0);
  rw->q_pos      = s_i32_ld_g(gen_addr((int5){1, q_row, 0, 0, 0}, ten->seq_meta));
  rw->prefix_len = s_i32_ld_g(gen_addr((int5){2, q_row, 0, 0, 0}, ten->seq_meta));
  const int raw_sparse = s_i32_ld_g(gen_addr((int5){3, q_row, 0, 0, 0}, ten->seq_meta));
  rw->sparse_count = s_i32_min(s_i32_max(raw_sparse, 0), cfg->mask_dim0);
  mla_row_window(cfg, rw);
  MlaGroup gr;
  gr.head = cfg->begin[0];
  #pragma clang loop unroll(disable)
  while (gr.head < h_end) {
    mla_head_group(cfg, ln, ten, rw, MLA_REF(gr), vm);
    gr.head += gr.n_grp;
  }
}
#endif

void main(tensor q, tensor k_cache, tensor v_cache, tensor block_tables, tensor seq_meta, tensor mask_or_indices,
          tensor out, tensor out_lse,
#ifdef MLA_ATTN_SINK
          tensor attn_sink, tensor win_cache, tensor row_slots,
#endif
          float scale, int mask_mode, int sliding_window, int diff_block_size, int num_kv_heads,
          int emit_unnormalized, int flags, float softcap) {
#ifdef MLA_ATTN_SINK
  const MlaTensors ten = {q,   k_cache, v_cache, block_tables, seq_meta, mask_or_indices,
                          out, out_lse, attn_sink, win_cache, row_slots};
#else
  const MlaTensors ten = {q, k_cache, v_cache, block_tables, seq_meta, mask_or_indices, out, out_lse};
#endif
  MlaCfg cfg;
  mla_read_launch(MLA_REF(cfg), MLA_REF(ten), scale, mask_mode, sliding_window, diff_block_size, num_kv_heads,
                  emit_unnormalized, flags, softcap);
  // P1-19: Fail loudly with NaN error sentinel instead of silently truncating unsupported head dims.
  const int d_qk = cfg.d_qk, d_v = cfg.d_v, blk_tok = cfg.block_tokens;
  const int n_blk = cfg.num_cache_blocks, max_blk = cfg.max_blocks_per_seq;
  int launch_bad = (d_qk <= 0 || d_qk > BANZ_ATTN_MAX_DQ_CHUNKS * 64 || d_v <= 0 ||
                    d_v > BANZ_ATTN_MAX_DV_CHUNKS * 64 || blk_tok <= 0 || n_blk <= 0 || max_blk <= 0);
#ifdef MLA_ATTN_SINK
  if (!launch_bad && !mla_dsv4_setup(MLA_REF(cfg), MLA_REF(ten), flags)) {
    launch_bad = 1;
  }
#endif
  if (launch_bad) {
    mla_fail_loudly(MLA_REF(cfg), MLA_REF(ten));
    return;
  }
  mla_derive(MLA_REF(cfg));
  MlaLanes ln;
  mla_read_lanes(MLA_REF(ln));
  // Flat 1D private VLM arrays:
  //   - Base variant: q4 (10 KiB) + o4 (8 KiB) + staging (3.5 KiB) = 21.5 KiB.
  //   - Sink variant: q4 (10 KiB: 8x4 BF16=8 KiB for D=512 or 4x10 FP32 for general) + o4 (16 KiB, 8x8)
  //     + s_blk (1 KiB, 4 vecs) + k_vlm (32 KiB, 32 keys x 4 bfloat128 = 100% block hit) = 59.0 KiB (< 64 KiB VLM).
#ifdef MLA_ATTN_SINK
  float64 q4[4 * BANZ_ATTN_MAX_DQ_CHUNKS];
  float64 o4[64];
  float64 s_blk[4];
#ifdef MLA_KV_FP4
  bfloat128 k_vlm[MLA_DSV4_KV_VLM_KEYS * 4 + 2];
  k_vlm[MLA_DSV4_KV_VLM_KEYS * 4 + 0] = kvq_table(KVQ_LATENT_HALF);
  k_vlm[MLA_DSV4_KV_VLM_KEYS * 4 + 1] = (bfloat128)kvq_latent_index();
#else
  bfloat128 k_vlm[MLA_DSV4_KV_VLM_KEYS * 4];
#endif
  const MlaVlm vm = {MLA_VLM(q4), MLA_VLM(o4), 0, 0, 0, MLA_VLM(s_blk), (__local__ bfloat128 *)(k_vlm)};
#else
  float64 q4[4 * BANZ_ATTN_MAX_DQ_CHUNKS];
  float64 o4[4 * BANZ_ATTN_MAX_DV_CHUNKS];
  float64 dt_arr[4], ex_in[5], ex_out[5];
  const MlaVlm vm = {MLA_VLM(q4), MLA_VLM(o4), MLA_VLM(dt_arr), MLA_VLM(ex_in), MLA_VLM(ex_out)};
#endif
  const int q_end = cfg.q_end;
#ifdef MLA_ATTN_SINK
  const int is_512_sh = (cfg.dq_full128 == 4 && cfg.dq_tail == 0 && cfg.dv_full128 == 4 &&
                         cfg.dv_tail == 0 && cfg.shared_kv != 0) ? 1 : 0;
  #pragma clang loop unroll(disable)
  for (int qr = cfg.begin[1]; qr < q_end; ) {
    const int n_toks = (is_512_sh && (qr + 1 < q_end)) ? 2 : 1;
    mla_dsv4_rows(MLA_REF(cfg), MLA_REF(ln), MLA_REF(ten), qr, n_toks, MLA_REF(vm));
    qr += n_toks;
  }
#else
  MlaRow rw;
  for (rw.q_row = cfg.begin[1]; rw.q_row < q_end; ++rw.q_row) {
    mla_row(MLA_REF(cfg), MLA_REF(ln), MLA_REF(ten), MLA_REF(rw), MLA_REF(vm));
  }
#endif
}


