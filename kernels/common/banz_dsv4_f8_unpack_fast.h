// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_DSV4_F8_UNPACK_FAST_H
#define BANZ_DSV4_F8_UNPACK_FAST_H
// Shared Pure-VPU Fast MXFP4 -> Per-Channel Tight PoT FP8_143 Unpack Helpers
// (Linear 5.0-VPU-op `UNPCK_4_TO_8` AND SWZ-0x100 6.5-VPU-op 256B `SW_L0CS` streaming).
//
// Core Hardware FP8 Multiply-Convert Pipeline (per 256-weight = 256 B FP8_143 SRAM tile):
//   - Linear (`F8U_LIN_QUAD_5OP_D`, 5.0 VPU ops / 256 B):
//       LD slot (0 VPU):  u = ld_tnsr UNPCK_4_TO_8 (128B L0-cached)
//       VPU ops 1..5:     o = u|0x80; s = shuffle(sc_dg, ix); w = shuffle(lut, o);
//                         p = mul.f8_143 acc_fp32(w, s); r = convert.f32->f8_143 rhne clip_fp(p)
//   - SWZ-0x100 (`F8U_SWZ_QUAD_65OP_D`, 6.5 VPU ops / 256 B, 2x fewer loads, 256B `SW_L0CS`):
//       LD slot (0 VPU):  b = ld_tnsr SW_L0CS (256B streaming = 2 tiles = 512 weights!)
//       Extract (2.5/t):  lo = b|0x80; hi = (b>>4)|0x80; u0,u1 = mov_dg(hi, lo)
//       Scale+FP8 (4/t):  s = shuffle(sc_dg, ix); w = shuffle(lut, u);
//                         p = mul.f8_143 acc_fp32(w, s); r = convert.f32->f8_143 rhne clip_fp(p)
//
// Unified fast path handles ALL `c_code in [7..254]` (hardware `SW_CLIP_FP` clips `d=0` overflow
// 256/384 -> `0x77` = 240.0) AND OCP MX `bs == 255 -> 0x7F` NaN propagation with 0 fallback branches.
// Pure VPU: 0 B .rodata, 0 SFU LUTs, 0 B static VLM (`small_vlm = 1`), 0 VRF spills.

#include "tpc_math_safe.h"

#define F8U_LD_LIN4  (SW_UNPACK | SW_UNPCK_4_TO_8)
#define F8U_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// Period-16 signed E2M1 -> exact FP8_143 (bias 7) LUT (register-built, 0 B .rodata):
//   0..7:  +0.0 (0x00), +0.5 (0x30), +1.0 (0x38), +1.5 (0x3C),
//          +2.0 (0x40), +3.0 (0x44), +4.0 (0x48), +6.0 (0x4C)
//   8..15: same magnitudes | 0x80 (-0.0 .. -6.0)
static inline uchar256 f8u_build_signed_e2m1_lut(const uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (mag << (unsigned char)2u) + (unsigned char)0x30u;
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x30u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
  const uchar256 sgn = v_u8_sel_eq_u8_b(
      lid & (unsigned char)8u, (unsigned char)0u, (unsigned char)0u, (unsigned char)0x80u);
  return lut | sgn;
}

// Per-block PoT FP8_143 scale `2^(6 - sat_sub(cc_vec, raw_sc))` for all `d = cc - bs`:
//   d in [0..12] -> normal FP8_143 `(13 - d) << 3` (`0x68` = 64.0 .. `0x08` = 2^-6)
//   d == 13      -> subnormal `0x04` (2^-7)
//   d == 14      -> subnormal `0x02` (2^-8)
//   d == 15      -> subnormal `0x01` (2^-9)
//   d >= 16      -> `0x00` (0.0)
//   raw_sc == 255 -> `0x7F` (FP8_143 NaN; `w * 0x7F` propagates NaN -> `0x7F`)
static inline uchar256 f8u_make_pot_scales(const uchar256 cc_vec, const uchar256 raw_sc) {
  const uchar256 diff   = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 e_norm = v_u8_sub_b((uchar256)(unsigned char)13u, diff, SW_SAT) << (unsigned char)3u;
  uchar256 sc = v_u8_sel_less_u8_b(diff, (unsigned char)13u, e_norm, (uchar256)(unsigned char)0u);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)13u, (uchar256)(unsigned char)0x04u, sc);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)14u, (uchar256)(unsigned char)0x02u, sc);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)15u, (uchar256)(unsigned char)0x01u, sc);
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (uchar256)(unsigned char)0x7Fu, sc);
}

// Single-tile conversion from unpacked `u` in [0..15] (`| 0x80` applied inside).
static inline minifloat256 f8u_convert_tile(const uchar256 u,
                                            const uchar256 sc,
                                            const uchar256 lut) {
  const uchar256 o     = u | (unsigned char)0x80u;
  const minifloat256 w = (minifloat256)v_u8_shuffle_b(lut, o, 0, o);
  const float256 p     = v_f8_mul_acc32_b(w, (minifloat256)sc, 0);
  return convert_float256_to_minifloat256(p, SW_RHNE | SW_CLIP_FP);
}

// Single-tile conversion from 128B SWZ-0x100 half-vector `b_half` (`byte[k] = lo(w[k]) | hi(w[k+128])<<4`).
static inline minifloat256 f8u_convert_swz_half(const uchar256 b_half,
                                                const uchar256 sc,
                                                const uchar256 lut) {
  const uchar256 lo    = b_half | (unsigned char)0x80u;
  const uchar256 hi    = (b_half >> (unsigned char)4u) | (unsigned char)0x80u;
  const uchar256 u0    = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
  const minifloat256 w = (minifloat256)v_u8_shuffle_b(lut, u0, 0, u0);
  const float256 p     = v_f8_mul_acc32_b(w, (minifloat256)sc, 0);
  return convert_float256_to_minifloat256(p, SW_RHNE | SW_CLIP_FP);
}

// Lockstep 4-tile (1,024 B FP8 out / 512 B linear FP4 in) 5.0-VPU-op linear unpack quad.
#define F8U_LIN_QUAD_5OP_D(U0, U1, U2, U3, SC_DG, IX0, IX1, IX2, IX3, LUT, D0, D1, D2, D3, OUT_T, CO) \
  do {                                                                                                 \
    const uchar256 _o0     = (U0) | (unsigned char)0x80u;                                              \
    const uchar256 _o1     = (U1) | (unsigned char)0x80u;                                              \
    const uchar256 _o2     = (U2) | (unsigned char)0x80u;                                              \
    const uchar256 _o3     = (U3) | (unsigned char)0x80u;                                              \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _s2 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX2), 0, (D2));                    \
    const minifloat256 _s3 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX3), 0, (D3));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _o0, 0, _o0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _o1, 0, _o1);                         \
    const minifloat256 _w2 = (minifloat256)v_u8_shuffle_b((LUT), _o2, 0, _o2);                         \
    const minifloat256 _w3 = (minifloat256)v_u8_shuffle_b((LUT), _o3, 0, _o3);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    const float256 _p2     = v_f8_mul_acc32_b(_w2, _s2, 0);                                            \
    const float256 _p3     = v_f8_mul_acc32_b(_w3, _s3, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    (D2) = (uchar256)convert_float256_to_minifloat256(_p2, SW_RHNE | SW_CLIP_FP);                      \
    (D3) = (uchar256)convert_float256_to_minifloat256(_p3, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D2), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D3), 0); (CO)[0] += 256;                                \
  } while (0)

// Lockstep 4-tile (1,024 B FP8 out / 2x 256 B SWZ-0x100 `SW_L0CS` loads) 6.5-VPU-op SWZ unpack quad.
#define F8U_SWZ_QUAD_65OP_D(B0, B1, SC_DG, IX0, IX1, IX2, IX3, LUT, D0, D1, D2, D3, OUT_T, CO)        \
  do {                                                                                                 \
    const uchar256 _lo0    = (B0) | (unsigned char)0x80u;                                              \
    const uchar256 _lo1    = (B1) | (unsigned char)0x80u;                                              \
    const uchar256 _h0e    = ((B0) >> (unsigned char)4u) | (unsigned char)0x80u;                       \
    const uchar256 _h1e    = ((B1) >> (unsigned char)4u) | (unsigned char)0x80u;                       \
    const uchar256 _u0     = v_u8_mov_dual_group_all_b(_h0e, 0xFFFFFFFFu, 0, 0, 0, 1,                  \
                                                       MkWrA(0, 0, 3, 3), _lo0);                       \
    const uchar256 _u1     = v_u8_mov_dual_group_all_b(_lo0, 0xFFFFFFFFu, 2, 3, 0, 0,                  \
                                                       MkWrA(3, 3, 0, 0), _h0e);                       \
    const uchar256 _u2     = v_u8_mov_dual_group_all_b(_h1e, 0xFFFFFFFFu, 0, 0, 0, 1,                  \
                                                       MkWrA(0, 0, 3, 3), _lo1);                       \
    const uchar256 _u3     = v_u8_mov_dual_group_all_b(_lo1, 0xFFFFFFFFu, 2, 3, 0, 0,                  \
                                                       MkWrA(3, 3, 0, 0), _h1e);                       \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _s2 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX2), 0, (D2));                    \
    const minifloat256 _s3 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX3), 0, (D3));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _u0, 0, _u0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _u1, 0, _u1);                         \
    const minifloat256 _w2 = (minifloat256)v_u8_shuffle_b((LUT), _u2, 0, _u2);                         \
    const minifloat256 _w3 = (minifloat256)v_u8_shuffle_b((LUT), _u3, 0, _u3);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    const float256 _p2     = v_f8_mul_acc32_b(_w2, _s2, 0);                                            \
    const float256 _p3     = v_f8_mul_acc32_b(_w3, _s3, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    (D2) = (uchar256)convert_float256_to_minifloat256(_p2, SW_RHNE | SW_CLIP_FP);                      \
    (D3) = (uchar256)convert_float256_to_minifloat256(_p3, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D2), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D3), 0); (CO)[0] += 256;                                \
  } while (0)

// Lockstep 2-tile (512 B FP8 out / 1x 256 B SWZ-0x100 load) 6.5-VPU-op SWZ unpack pair.
#define F8U_SWZ_PAIR_65OP_D(BRAW, SC_DG, IX0, IX1, LUT, D0, D1, OUT_T, CO)                             \
  do {                                                                                                 \
    const uchar256 _lo     = (BRAW) | (unsigned char)0x80u;                                            \
    const uchar256 _he     = ((BRAW) >> (unsigned char)4u) | (unsigned char)0x80u;                     \
    const uchar256 _u0     = v_u8_mov_dual_group_all_b(_he, 0xFFFFFFFFu, 0, 0, 0, 1,                   \
                                                       MkWrA(0, 0, 3, 3), _lo);                        \
    const uchar256 _u1     = v_u8_mov_dual_group_all_b(_lo, 0xFFFFFFFFu, 2, 3, 0, 0,                   \
                                                       MkWrA(3, 3, 0, 0), _he);                        \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _u0, 0, _u0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _u1, 0, _u1);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
  } while (0)

#endif // BANZ_DSV4_F8_UNPACK_FAST_H
