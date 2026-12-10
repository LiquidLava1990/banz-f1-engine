// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Symmetric 3-Bit Lloyd-Max FWHT-128 KV Codec
// (`kernels/src/banz_kv_pure3bit_bf16.c`).
//
// Achieves exact 3.125 bits/element INCLUDING per-128-element BF16 scale:
//   - 128 elements x 3 bits = 384 bits = 48 bytes payload (`8` values packed into `3` bytes)
//   - 1 BF16 scale per 128-element group = 16 bits = 2 bytes
//   - Total = 400 bits / 128 = 3.125 bits/elem (-25.0% packed payload / -24.24% incl. scale
//     vs INT4 g256 [132 B per 256 elems], -26.47% vs INT4 g128 [136 B], -80.47% vs BF16 [512 B]).
//
// Canonical little-endian 8-values-per-3-bytes (`24`-bit) packing (zero unaligned scalar traps):
//   For each 8-element block c[0..7] in [0..7]:
//     byte[0] = (c0) | (c1 << 3) | ((c2 & 3) << 6)
//     byte[1] = (c2 >> 2) | (c3 << 1) | (c4 << 4) | ((c5 & 1) << 7)
//     byte[2] = (c5 >> 1) | (c6 << 2) | (c7 << 5)
//   64 values = 24 bytes, 128 values = 48 bytes, 256 values = 96 bytes.
//
// Code mapping (sign-magnitude 3-bit code in [0..7]):
//   bit 2: sign (0 = positive, 1 = negative)
//   bits 1..0: magnitude level 0..3 -> optimal N(0,1) symmetric Lloyd-Max centroids (Max 1960):
//     c0 = 0.2450942f, c1 = 0.7560053f, c2 = 1.3439093f, c3 = 2.1519457f
//   Decision midpoints on |x| / rms:
//     t0 = 0.5005497f, t1 = 1.0499573f, t2 = 1.7479275f
//   Optional least-squares scale refinement (`P3B_FLAG_LS_SCALE`, bit 3):
//     scale_opt = dot(x, q_unit) / dot(q_unit, q_unit) (strictly minimizes MSE per 128-group).
//   Optional inline orthogonal FWHT-128 (`P3B_FLAG_FWHT`, bit 0; `P3B_FLAG_SIGN_FLIP`, bit 1):
//     Uses exact same Knuth-hash block-local sign flip as `turboquant_fwht_bf16.c`.
//     With Q/O-side FWHT-128, callers quantize KV with forward FWHT and skip inverse FWHT
//     on KV dequant/unpack!
//
// Modes (SRF 0 `mode`):
//   0: quant_bf16_to_3bit   - t0=in_bf16[D, T], t1=out_packed[3*D/8, T] U8, t2=out_scales[D/128, T] BF16
//   1: dequant_3bit_to_bf16 - t0=in_packed[3*D/8, T] U8, t1=in_scales[D/128, T] BF16, t2=out_bf16[D, T] BF16
//   2: paged_unpack_to_sram - t0=k_packed[3*D/8, bs, H_kv, nb] U8, t1=k_scales[D/128, bs, H_kv, nb] BF16,
//                             t2=out_bf16[D, TILE] BF16, t3=block_table[max_blks, B] I32,
//                             t4=seq_lens[B] I32. Unpacks [tok_start .. tok_start+TILE) for (b, kv_h).
//
// Direct-SCAL hardware gates:
//   - Compiled with:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -Isrc -Icommon -c banz_kv_pure3bit_bf16.c -o banz_kv_pure3bit_bf16.o
//   - `.text` < 32,768 B, `.rodata` == 0 B, `.tpc_metadata[4]` == 0x00, 0 SFU LUTs,
//     0 `SW_L0CS` on stores, 0 lane-swizzle macros, explicit 0 offsets on `*_partial`, 0 inner spills.

#include "../common/tpc_math_safe.h"

#define P3B_FLAG_FWHT      (1 << 0)
#define P3B_FLAG_SIGN_FLIP (1 << 1)
#define P3B_FLAG_LS_SCALE  (1 << 2)
#define P3B_FLAG_ZERO_TAIL (1 << 3)
#define P3B_FLAG_EXPL_LEN  (1 << 4)

#define P3B_C0 0.2450942f
#define P3B_C1 0.7560053f
#define P3B_C2 1.3439093f
#define P3B_C3 2.1519457f

#define P3B_T0 0.5005497f
#define P3B_T1 1.0499573f
#define P3B_T2 1.7479275f

#define P3B_INV_SQRT128 0.0883883476f
#define P3B_KNUTH_HASH  2654435761u
#define P3B_DIM(T, D)   ((int)get_dim_size((T), (D)))

#define P3B_SW_SWAP_GRP                                                                      \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                     \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define P3B_SW_G0_TO_G1                                                                      \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                \
   SW_DUAL_GROUP3_EN)

// Strictly intra-32B-group byte shuffle across a 64-byte dual group (never crosses G0<->G1 in SHUFFLE!).
static inline uchar256 p3b_u8_shuffle_dg(uchar256 v,
                                         uchar256 v_sw,
                                         uchar256 idx6,
                                         uchar256 own_gbit) {
  const uchar256 in_idx = (idx6 & (unsigned char)31u) | own_gbit | (unsigned char)0x80u;
  const uchar256 same   = v_u8_shuffle_b(v,    in_idx, 0, v);
  const uchar256 other  = v_u8_shuffle_b(v_sw, in_idx, 0, v_sw);
  return v_u8_sel_eq_u8_b((idx6 & (unsigned char)32u) ^ own_gbit, (unsigned char)0u, same, other);
}

// Vector BF16 scale load + broadcast across all 64 FP32 lanes (ZERO 2-byte scalar ld_g!).
static inline float64 p3b_load_bf16_scale_f32(tensor t, int5 pos, uint64 grp_or) {
  const bfloat128 raw = v_bf16_ld_tnsr_partial_b(pos, t, 0, 0, 0);
  const float64 f0 = v_convert_bf16_to_f32_all_b(raw).v1;
  const float64 dg = v_f32_mov_dual_group_all_b(f0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 g1 = v_f32_mov_group_b(dg, 0xFFFFFFFFu, P3B_SW_G0_TO_G1, dg);
  return v_f32_shuffle_b(g1, (uchar256)(grp_or * 0x01010101u), 0, g1);
}

static inline float64 p3b_reduce_sum_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, P3B_SW_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline uint64 p3b_knuth_sign(uint64 idx) {
  const unsigned int c_lo = P3B_KNUTH_HASH & 0xFFFFu;
  const unsigned int c_hi = P3B_KNUTH_HASH >> 16u;
  return ((idx * c_lo) + ((idx * c_hi) << 16u)) & 0x80000000u;
}

static inline float64 p3b_bfly(float64 x, float64 partner, uint64 sgn) {
  return partner + (float64)((uint64)x ^ sgn);
}

static inline float128 p3b_fwht128(float64 lo,
                                   float64 hi,
                                   uint64 lid,
                                   uchar256 m1,
                                   uchar256 m2,
                                   uchar256 m4,
                                   int pre_flip,
                                   int post_flip) {
  const uint64 fl_lo = (pre_flip || post_flip) ? p3b_knuth_sign(lid) : (uint64)0u;
  const uint64 fl_hi = (pre_flip || post_flip) ? p3b_knuth_sign(lid + 64u) : (uint64)0u;
  if (pre_flip != 0) {
    lo = (float64)((uint64)lo ^ fl_lo);
    hi = (float64)((uint64)hi ^ fl_hi);
  }
  const uint64 s1  = (lid << 31u) & 0x80000000u;
  const uint64 s2  = (lid << 30u) & 0x80000000u;
  const uint64 s4  = (lid << 29u) & 0x80000000u;
  const uint64 s8  = (lid << 28u) & 0x80000000u;
  const uint64 s16 = (lid << 27u) & 0x80000000u;
  const uint64 s32 = (lid << 26u) & 0x80000000u;

  float64 pa = v_f32_shuffle_b(lo, m1, 0, 0);
  float64 pb = v_f32_shuffle_b(hi, m1, 0, 0);
  lo = p3b_bfly(lo, pa, s1); hi = p3b_bfly(hi, pb, s1);

  pa = v_f32_shuffle_b(lo, m2, 0, 0);
  pb = v_f32_shuffle_b(hi, m2, 0, 0);
  lo = p3b_bfly(lo, pa, s2); hi = p3b_bfly(hi, pb, s2);

  pa = v_f32_shuffle_b(lo, m4, 0, 0);
  pb = v_f32_shuffle_b(hi, m4, 0, 0);
  lo = p3b_bfly(lo, pa, s4); hi = p3b_bfly(hi, pb, s4);

  pa = v_f32_mov_group_b(lo, 0xFFFFFFFFu, P3B_SW_SWAP_GRP, 0);
  pb = v_f32_mov_group_b(hi, 0xFFFFFFFFu, P3B_SW_SWAP_GRP, 0);
  lo = p3b_bfly(lo, pa, s8); hi = p3b_bfly(hi, pb, s8);

  pa = v_f32_mov_dual_group_all_b(lo, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  lo = p3b_bfly(lo, pa, s16); hi = p3b_bfly(hi, pb, s16);

  pa = v_f32_mov_dual_group_all_b(lo, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  lo = p3b_bfly(lo, pa, s32); hi = p3b_bfly(hi, pb, s32);

  float64 o_lo = (lo + hi) * P3B_INV_SQRT128;
  float64 o_hi = (lo - hi) * P3B_INV_SQRT128;
  if (post_flip != 0) {
    o_lo = (float64)((uint64)o_lo ^ fl_lo);
    o_hi = (float64)((uint64)o_hi ^ fl_hi);
  }
  const float128 res = {o_lo, o_hi};
  return res;
}

// Replicated 8-entry FP32 centroid LUT in every 8-lane group (0 .rodata):
//   0..3 -> +c0, +c1, +c2, +c3; 4..7 -> -c0, -c1, -c2, -c3.
static inline float64 p3b_build_centroid_lut_f32(uint64 lid32) {
  const uint64 g = lid32 & 7u;
  const uint64 sgn = (g & 4u) << 29u;
  const uint64 m = g & 3u;
  float64 v = (float64)P3B_C0;
  v = v_f32_sel_eq_u32_b(m, 1u, (float64)P3B_C1, v);
  v = v_f32_sel_eq_u32_b(m, 2u, (float64)P3B_C2, v);
  v = v_f32_sel_eq_u32_b(m, 3u, (float64)P3B_C3, v);
  return (float64)((uint64)v ^ sgn);
}

// Precomputed intra-DG (64-byte) byte-unpack masks for 24 bytes -> 64 3-bit codes.
// Each dual group independently expands its 24 bytes (at offsets [0..23] in DG) into 64 codes!
struct P3bUnpackMasks {
  uchar256 idx_lo;
  uchar256 idx_hi;
  uchar256 sh_r;
  uchar256 sh_l;
  uchar256 hi_mask;
  uchar256 dg_shift24;
  uchar256 own_gbit;
  uint64   grp_or;
  float64  lut_f32;
};

static inline struct P3bUnpackMasks p3b_make_unpack_masks(uchar256 lid8, uint64 lid32) {
  struct P3bUnpackMasks m;
  const uchar256 l6 = lid8 & (unsigned char)63u;
  const uchar256 k  = l6 >> (unsigned char)3u;   // 0..7 (8-value group)
  const uchar256 r  = l6 & (unsigned char)7u;    // 0..7 (elem within 8-value group)
  const uchar256 b_base = (k << (unsigned char)1u) + k;  // 3 * k in [0..21] (zero mul.i8!)

  // Byte offset inside 3-byte triple for r in 0..7: {0, 0, 0, 1, 1, 1, 2, 2}
  uchar256 boff = (unsigned char)0u;
  boff = v_u8_sel_geq_u8_b(r, (unsigned char)3u, (unsigned char)1u, boff);
  boff = v_u8_sel_geq_u8_b(r, (unsigned char)6u, (unsigned char)2u, boff);

  // Right shift for lo byte: {0, 3, 6, 1, 4, 7, 2, 5}
  uchar256 sr = (unsigned char)0u;
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)1u, (unsigned char)3u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)2u, (unsigned char)6u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)3u, (unsigned char)1u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)4u, (unsigned char)4u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)5u, (unsigned char)7u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)6u, (unsigned char)2u, sr);
  sr = v_u8_sel_eq_u8_b(r, (unsigned char)7u, (unsigned char)5u, sr);

  // Only r==2 (sh_l=2, mask=4) and r==5 (sh_l=1, mask=6) pull high bits from next byte!
  uchar256 sl = (unsigned char)0u;
  sl = v_u8_sel_eq_u8_b(r, (unsigned char)2u, (unsigned char)2u, sl);
  sl = v_u8_sel_eq_u8_b(r, (unsigned char)5u, (unsigned char)1u, sl);

  uchar256 hm = (unsigned char)0u;
  hm = v_u8_sel_eq_u8_b(r, (unsigned char)2u, (unsigned char)4u, hm);
  hm = v_u8_sel_eq_u8_b(r, (unsigned char)5u, (unsigned char)6u, hm);

  // Clamp hi byte index to 23 (always inside group 0 [0..23], replicated to G1 before shuffle!).
  const uchar256 bl = b_base + boff;
  const uchar256 bh = v_u8_min_b(bl + (unsigned char)1u, (unsigned char)23u);
  const uchar256 og = lid8 & (unsigned char)32u;

  m.idx_lo     = bl | og | (unsigned char)0x80u;
  m.idx_hi     = bh | og | (unsigned char)0x80u;
  m.sh_r       = sr;
  m.sh_l       = sl;
  m.hi_mask    = hm;
  m.dg_shift24 = v_u8_min_b(l6 + (unsigned char)24u, (unsigned char)47u);
  m.own_gbit   = og;
  m.grp_or     = 0x80u | ((lid32 & 8u) << 2u);
  m.lut_f32    = p3b_build_centroid_lut_f32(lid32);
  return m;
}

// Unpack 48 bytes in DG0 of `raw48` into 128 scaled FP32 elements (v1=0..63, v2=64..127).
static inline float128 p3b_unpack_128_f32(uchar256 raw48,
                                          float64 vs,
                                          struct P3bUnpackMasks m) {
  // Place bytes [0..23] in DG0[0..23] and bytes [24..47] in DG1[0..23], strictly intra-group!
  const uchar256 r_sw = v_u8_mov_group_b(raw48, 0xFFFFFFFFu, P3B_SW_SWAP_GRP, raw48);
  const uchar256 hi24 = p3b_u8_shuffle_dg(raw48, r_sw, m.dg_shift24, m.own_gbit);
  const uchar256 p_dg =
      v_u8_mov_dual_group_all_b(hi24, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), raw48);
  // Mirror each DG's G0[0..23] into G1[0..23] so `idx_lo` & `idx_hi` are single 1-op intra-group shuffles!
  const uchar256 p_mir = v_u8_mov_group_b(p_dg, 0xFFFFFFFFu, P3B_SW_G0_TO_G1, p_dg);

  const uchar256 blo = v_u8_shuffle_b(p_mir, m.idx_lo, 0, p_mir);
  const uchar256 bhi = v_u8_shuffle_b(p_mir, m.idx_hi, 0, p_mir);
  const uchar256 c_lo = v_u8_shr_b(blo, (char256)m.sh_r);
  const uchar256 c_hi = v_u8_shl_b(bhi, (char256)m.sh_l) & m.hi_mask;
  const uchar256 codes = (c_lo | c_hi) & (unsigned char)7u;

  const uint256 cu = convert_uchar256_to_uint256(codes, SW_LINEAR);
  const uchar256 sh0 = (uchar256)((cu.v1 | m.grp_or) * 0x01010101u);
  const uchar256 sh1 = (uchar256)((cu.v2 | m.grp_or) * 0x01010101u);
  const float128 res = {
      v_f32_shuffle_b(m.lut_f32, sh0, 0, m.lut_f32) * vs,
      v_f32_shuffle_b(m.lut_f32, sh1, 0, m.lut_f32) * vs,
  };
  return res;
}

// Precomputed intra-DG byte-pack masks: 64 3-bit codes -> 24 packed bytes in DG[0..23].
struct P3bPackMasks {
  uchar256 i0, i1, i2, i3;
  uchar256 m_kind;  // j % 3 in {0, 1, 2} for j in [0..23]
  uchar256 sh_hi24; // raw 0..23 index shifting DG1[0..23] into positions [24..47]
  uchar256 own_gbit;
  uchar256 lt24;
  float64  lut_f32;
};

static inline struct P3bPackMasks p3b_make_pack_masks(uchar256 lid8, uint64 lid32) {
  struct P3bPackMasks p;
  const uchar256 l6 = lid8 & (unsigned char)63u;
  // Exact branchless division by 3 for t in [0..23]: k = (t * 11) >> 5 (23*11 = 253 <= 255, zero loop/mul!).
  const uchar256 tc  = v_u8_min_b(l6, (unsigned char)23u);
  const uchar256 t3  = (tc << (unsigned char)1u) + tc;
  const uchar256 k   = ((tc << (unsigned char)3u) + t3) >> (unsigned char)5u;
  const uchar256 rem = tc - ((k << (unsigned char)1u) + k);
  const uchar256 kc  = k << (unsigned char)3u;  // 8*k in [0..56]

  // mod==0: c[8k+0], c[8k+1], c[8k+2]
  // mod==1: c[8k+2], c[8k+3], c[8k+4], c[8k+5]
  // mod==2: c[8k+5], c[8k+6], c[8k+7]
  uchar256 o0 = (unsigned char)0u;
  o0 = v_u8_sel_eq_u8_b(rem, (unsigned char)1u, (unsigned char)2u, o0);
  o0 = v_u8_sel_eq_u8_b(rem, (unsigned char)2u, (unsigned char)5u, o0);

  uchar256 o1 = (unsigned char)1u;
  o1 = v_u8_sel_eq_u8_b(rem, (unsigned char)1u, (unsigned char)3u, o1);
  o1 = v_u8_sel_eq_u8_b(rem, (unsigned char)2u, (unsigned char)6u, o1);

  uchar256 o2 = (unsigned char)2u;
  o2 = v_u8_sel_eq_u8_b(rem, (unsigned char)1u, (unsigned char)4u, o2);
  o2 = v_u8_sel_eq_u8_b(rem, (unsigned char)2u, (unsigned char)7u, o2);

  const uchar256 o3 = (unsigned char)5u;  // only used when rem == 1

  p.i0       = kc + o0;
  p.i1       = kc + o1;
  p.i2       = kc + o2;
  p.i3       = kc + o3;
  p.m_kind   = rem;
  p.sh_hi24  = v_u8_sel_geq_u8_b(l6, (unsigned char)24u,
                                 v_u8_min_b(l6 - (unsigned char)24u, (unsigned char)23u),
                                 (unsigned char)0u);
  p.own_gbit = lid8 & (unsigned char)32u;
  p.lt24     = v_u8_sel_less_u8_b(l6, (unsigned char)24u, (unsigned char)1u, (unsigned char)0u);
  p.lut_f32  = p3b_build_centroid_lut_f32(lid32);
  return p;
}

// Pack 128 3-bit codes (`c_lo` = 0..63, `c_hi` = 64..127, each lane in [0..7]) into
// 48 contiguous bytes in lanes [0..47] (DG0) of returned `uchar256`.
static inline uchar256 p3b_pack_128_codes(uint64 c_lo, uint64 c_hi, struct P3bPackMasks p) {
  const uint128 pair_lo = {c_lo, c_hi};
  const uint128 pair_z  = {(uint64)0u, (uint64)0u};
  const ushort128 s_lo  = (ushort128)convert_uint128_to_ushort128(pair_lo, SW_LINEAR);
  const ushort128 s_hi  = (ushort128)convert_uint128_to_ushort128(pair_z, SW_LINEAR);
  const uchar256 codes  = convert_ushort256_to_uchar256((ushort256){s_lo, s_hi}, SW_LINEAR);
  const uchar256 c_sw   = v_u8_mov_group_b(codes, 0xFFFFFFFFu, P3B_SW_SWAP_GRP, codes);

  // DG0 has c[0..63], DG1 has c[64..127]. Pack both simultaneously into DG0[0..23] and DG1[0..23]!
  const uchar256 a0 = p3b_u8_shuffle_dg(codes, c_sw, p.i0, p.own_gbit);
  const uchar256 a1 = p3b_u8_shuffle_dg(codes, c_sw, p.i1, p.own_gbit);
  const uchar256 a2 = p3b_u8_shuffle_dg(codes, c_sw, p.i2, p.own_gbit);
  const uchar256 a3 = p3b_u8_shuffle_dg(codes, c_sw, p.i3, p.own_gbit);

  const uchar256 b_m0 = a0 | (a1 << (unsigned char)3u) | ((a2 & (unsigned char)3u) << (unsigned char)6u);
  const uchar256 b_m1 = (a0 >> (unsigned char)2u) | (a1 << (unsigned char)1u) |
                        (a2 << (unsigned char)4u) | ((a3 & (unsigned char)1u) << (unsigned char)7u);
  const uchar256 b_m2 = (a0 >> (unsigned char)1u) | (a1 << (unsigned char)2u) | (a2 << (unsigned char)5u);

  uchar256 packed = v_u8_sel_eq_u8_b(p.m_kind, (unsigned char)0u, b_m0, b_m2);
  packed = v_u8_sel_eq_u8_b(p.m_kind, (unsigned char)1u, b_m1, packed);

  // Move DG1[0..23] into DG0[24..47] (mirror G0->G1 so intra-group shuffle places [24..47] in 1 op!).
  const uchar256 dg1_to_0 =
      v_u8_mov_dual_group_all_b(packed, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 0, 0, 0), packed);
  const uchar256 dg1_mir = v_u8_mov_group_b(dg1_to_0, 0xFFFFFFFFu, P3B_SW_G0_TO_G1, dg1_to_0);
  const uchar256 hi_placed = v_u8_shuffle_b(dg1_mir, p.sh_hi24 | p.own_gbit | (unsigned char)0x80u, 0, dg1_mir);
  return v_u8_sel_eq_u8_b(p.lt24, (unsigned char)1u, packed, hi_placed);
}

static inline uint64 p3b_quant64_codes(float64 x, float64 inv_s) {
  const uint64 sgn_bit = ((uint64)x >> 29u) & 4u;  // bit 31 -> bit 2
  const float64 u = v_f32_abs_b(x) * inv_s;
  uint64 mag = v_u32_sel_geq_f32_b(u, (float64)P3B_T0, 1u, 0u);
  mag = mag + v_u32_sel_geq_f32_b(u, (float64)P3B_T1, 1u, 0u);
  mag = mag + v_u32_sel_geq_f32_b(u, (float64)P3B_T2, 1u, 0u);
  return mag | sgn_bit;
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          int mode,
          int flags,
          int num_tokens,
          int seq_info,
          int tok_start,
          int limit_len) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const uint64 lid32    = read_lane_id_4b_b();
  const uchar256 lid8   = read_lane_id_1b_b();
  const uint64 g8       = lid32 & 7u;
  const uint64 grp_bit  = (lid32 & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const int do_fwht = (flags & P3B_FLAG_FWHT) ? 1 : 0;
  const int do_flip = (flags & P3B_FLAG_SIGN_FLIP) ? 1 : 0;

  // ---------------------------------------------------------------------------
  // Mode 0: Quantize BF16 [D, T] -> pure3bit packed U8 [3*D/8, T] + BF16 scales [D/128, T].
  // ---------------------------------------------------------------------------
  if (mode == 0) {
    const int d_head = P3B_DIM(t0, 0);
    const int n_grp  = d_head >> 7;  // D / 128
    const int p_cols = n_grp * 48;   // 3 * D / 8
    const int tot_t  = (num_tokens > 0) ? num_tokens : P3B_DIM(t0, 1);
    if (d_head <= 0 || (d_head & 127) != 0 || tot_t <= 0 ||
        P3B_DIM(t0, 1) < tot_t || P3B_DIM(t1, 0) < p_cols || P3B_DIM(t1, 1) < tot_t ||
        P3B_DIM(t2, 0) < n_grp || P3B_DIM(t2, 1) < tot_t) {
      return;
    }
    const int g_begin = s_i32_max(begin[0], 0);
    const int g_end   = s_i32_min(end[0], n_grp);
    const int t_begin = s_i32_max(begin[1], 0);
    const int t_end   = s_i32_min(end[1], tot_t);
    if (g_begin >= g_end || t_begin >= t_end) {
      return;
    }

    const int use_ls = (flags & P3B_FLAG_LS_SCALE) ? 1 : 0;
    const struct P3bPackMasks pm = p3b_make_pack_masks(lid8, lid32);
    const float inv_128 = 1.0f / 128.0f;

    #pragma clang loop unroll(disable)
    for (int t = t_begin; t < t_end; ++t) {
      #pragma clang loop unroll(disable)
      for (int g = g_begin; g < g_end; ++g) {
        const bfloat128 raw = v_bf16_ld_tnsr_b((int5){g << 7, t, 0, 0, 0}, t0, 0);
        float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
        if (do_fwht != 0) {
          xf = p3b_fwht128(xf.v1, xf.v2, lid32, m_xor1, m_xor2, m_xor4, do_flip, 0);
        }

        const float64 sq  = v_f32_mac_b(xf.v2, xf.v2, xf.v1 * xf.v1, 0);
        const float64 msq = p3b_reduce_sum_f32(sq, m_xor4, m_xor2, m_xor1) * inv_128;
        const float64 inv_raw = tpc_rsqrt_f32_safe(v_f32_sel_grt_f32_b(msq, 0.0f, msq, (float64)1.0f));
        const float64 inv_s   = v_f32_sel_grt_f32_b(msq, 0.0f, inv_raw, (float64)0.0f);
        const float64 rms     = msq * inv_s;

        const uint64 c_lo = p3b_quant64_codes(xf.v1, inv_s);
        const uint64 c_hi = p3b_quant64_codes(xf.v2, inv_s);

        float64 sc_out = rms;
        if (use_ls != 0) {
          const uint64 go = 0x80u | grp_bit;
          const float64 q0 = v_f32_shuffle_b(pm.lut_f32, (uchar256)((c_lo | go) * 0x01010101u), 0, pm.lut_f32);
          const float64 q1 = v_f32_shuffle_b(pm.lut_f32, (uchar256)((c_hi | go) * 0x01010101u), 0, pm.lut_f32);
          const float64 num = p3b_reduce_sum_f32(v_f32_mac_b(xf.v2, q1, xf.v1 * q0, 0), m_xor4, m_xor2, m_xor1);
          const float64 den = p3b_reduce_sum_f32(v_f32_mac_b(q1, q1, q0 * q0, 0), m_xor4, m_xor2, m_xor1);
          const float64 sd = v_f32_sel_grt_f32_b(den, 0.0f, den, (float64)1.0f);
          float64 rd = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)sd);
          rd = v_f32_mac_b(rd, 1.0f - sd * rd, rd, 0);
          rd = v_f32_mac_b(rd, 1.0f - sd * rd, rd, 0);
          rd = v_f32_mac_b(rd, 1.0f - sd * rd, rd, 0);
          sc_out = v_f32_sel_grt_f32_b(msq, 0.0f, num * rd, (float64)0.0f);
        }

        const bfloat128 sc_bf = convert_float128_to_bfloat128((float128){sc_out, sc_out}, SW_RHNE);
        v_bf16_st_tnsr_partial((int5){g, t, 0, 0, 0}, t2, sc_bf, 0, 0, 0);

        const uchar256 p48 = p3b_pack_128_codes(c_lo, c_hi, pm);
        v_u8_st_tnsr_partial((int5){g * 48, t, 0, 0, 0}, t1, p48, 47, 0, 0);
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 1: Dequantize pure3bit U8 [3*D/8, T] + BF16 scales [D/128, T] -> BF16 [D, T].
  // ---------------------------------------------------------------------------
  if (mode == 1) {
    const int d_head = P3B_DIM(t2, 0);
    const int n_grp  = d_head >> 7;
    const int p_cols = n_grp * 48;
    const int tot_t  = (num_tokens > 0) ? num_tokens : P3B_DIM(t2, 1);
    if (d_head <= 0 || (d_head & 127) != 0 || tot_t <= 0 ||
        P3B_DIM(t0, 0) < p_cols || P3B_DIM(t0, 1) < tot_t ||
        P3B_DIM(t1, 0) < n_grp || P3B_DIM(t1, 1) < tot_t || P3B_DIM(t2, 1) < tot_t) {
      return;
    }
    const int g_begin = s_i32_max(begin[0], 0);
    const int g_end   = s_i32_min(end[0], n_grp);
    const int t_begin = s_i32_max(begin[1], 0);
    const int t_end   = s_i32_min(end[1], tot_t);
    if (g_begin >= g_end || t_begin >= t_end) {
      return;
    }

    const struct P3bUnpackMasks um = p3b_make_unpack_masks(lid8, lid32);

    #pragma clang loop unroll(disable)
    for (int t = t_begin; t < t_end; ++t) {
      #pragma clang loop unroll(disable)
      for (int g = g_begin; g < g_end; ++g) {
        const uchar256 ra = v_u8_ld_tnsr_partial_b((int5){g * 48, t, 0, 0, 0}, t0, 47, 0, 0);
        const float64 vs  = p3b_load_bf16_scale_f32(t1, (int5){g, t, 0, 0, 0}, um.grp_or);
        float128 xf = p3b_unpack_128_f32(ra, vs, um);
        if (do_fwht != 0) {
          xf = p3b_fwht128(xf.v1, xf.v2, lid32, m_xor1, m_xor2, m_xor4, 0, do_flip);
        }
        v_bf16_st_tnsr((int5){g << 7, t, 0, 0, 0}, t2,
                       convert_float128_to_bfloat128(xf, SW_LINEAR | SW_RHNE));
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 2: Paged pure3bit U8 [3*D/8, bs, H_kv, nb] -> contiguous SRAM BF16 [D, TILE].
  // ---------------------------------------------------------------------------
  if (mode == 2) {
    const int d_head   = P3B_DIM(t2, 0);
    const int tile_len = (num_tokens > 0) ? num_tokens : P3B_DIM(t2, 1);
    const int n_grp    = d_head >> 7;
    const int p_cols   = n_grp * 48;
    const int blk_toks = P3B_DIM(t0, 1);
    const int num_hkv  = P3B_DIM(t0, 2);
    const int num_blks = P3B_DIM(t0, 3);
    const int max_blks = P3B_DIM(t3, 0);
    const int b_seq    = seq_info & 0xFFFF;
    const int kv_h     = (seq_info >> 16) & 0xFFFF;

    if (d_head <= 0 || (d_head & 127) != 0 || tile_len <= 0 || P3B_DIM(t2, 1) < tile_len ||
        P3B_DIM(t0, 0) < p_cols || blk_toks <= 0 || num_hkv <= 0 || num_blks <= 0 ||
        max_blks <= 0 || b_seq < 0 || b_seq >= P3B_DIM(t3, 1) || kv_h < 0 || kv_h >= num_hkv ||
        P3B_DIM(t1, 0) < n_grp || P3B_DIM(t1, 1) < blk_toks ||
        P3B_DIM(t1, 2) < num_hkv || P3B_DIM(t1, 3) < num_blks) {
      return;
    }

    int seq_len = limit_len;
    if ((flags & P3B_FLAG_EXPL_LEN) == 0) {
      if (b_seq >= P3B_DIM(t4, 0)) return;
      seq_len = s_i32_ld_g(gen_addr((int5){b_seq, 0, 0, 0, 0}, t4));
    }
    if (seq_len < 0) seq_len = 0;

    const int valid_tot = s_i32_max(0, s_i32_min(tile_len, seq_len - tok_start));
    const int zero_tail = (flags & P3B_FLAG_ZERO_TAIL) ? 1 : 0;
    if (valid_tot == 0 && zero_tail == 0) {
      return;
    }

    const int t_begin = s_i32_max(begin[0] << 4, 0);
    const int t_end   = s_i32_min(end[0] << 4, tile_len);
    const int is_pow2 = ((blk_toks & (blk_toks - 1)) == 0) ? 1 : 0;
    const int blk_sh  = is_pow2 ? (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB) : 0;
    const int blk_msk = blk_toks - 1;
    const bfloat128 zb = (bfloat128)(bf16)0.0f;
    const struct P3bUnpackMasks um = p3b_make_unpack_masks(lid8, lid32);

    int last_lb = -1, last_pb = -1;
    #pragma clang loop unroll(disable)
    for (int t = t_begin; t < t_end; ++t) {
      if (t >= valid_tot) {
        if (zero_tail != 0) {
          for (int g = 0; g < n_grp; ++g) {
            v_bf16_st_tnsr((int5){g << 7, t, 0, 0, 0}, t2, zb);
          }
        }
        continue;
      }
      const int gpos = tok_start + t;
      int lb = 0;
      if (is_pow2 != 0) {
        lb = gpos >> blk_sh;
      } else {
        int tmp = gpos;
        #pragma clang loop unroll(disable)
        while (tmp >= blk_toks) { tmp -= blk_toks; ++lb; }
      }
      const int sl = is_pow2 ? (gpos & blk_msk) : (gpos - lb * blk_toks);
      if (lb != last_lb) {
        last_lb = lb;
        last_pb = (lb >= 0 && lb < max_blks)
                      ? s_i32_ld_g(gen_addr((int5){lb, b_seq, 0, 0, 0}, t3))
                      : -1;
      }
      const int pb = last_pb;
      if (pb < 0 || pb >= num_blks) {
        for (int g = 0; g < n_grp; ++g) {
          v_bf16_st_tnsr((int5){g << 7, t, 0, 0, 0}, t2, zb);
        }
        continue;
      }
      #pragma clang loop unroll(disable)
      for (int g = 0; g < n_grp; ++g) {
        const uchar256 ra = v_u8_ld_tnsr_partial_b((int5){g * 48, sl, kv_h, pb, 0}, t0, 47, 0, 0);
        const float64 vs  = p3b_load_bf16_scale_f32(t1, (int5){g, sl, kv_h, pb, 0}, um.grp_or);
        const float128 xf = p3b_unpack_128_f32(ra, vs, um);
        v_bf16_st_tnsr((int5){g << 7, t, 0, 0, 0}, t2,
                       convert_float128_to_bfloat128(xf, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
