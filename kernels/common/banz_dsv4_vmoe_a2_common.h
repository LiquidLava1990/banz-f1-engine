// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_DSV4_VMOE_A2_COMMON_H
#define BANZ_DSV4_VMOE_A2_COMMON_H
// Shared Pure-VPU Helpers for DeepSeek-V4.1 MXFP4 VMoE "A2" 3-VPU-Op Split Kernels
// (`banz_dsv4_mxfp4_vmoe_a2_m0.c` and `banz_dsv4_mxfp4_vmoe_a2_m1.c`).
//
// Core A2 Layout Invariant:
//   Inside every segment `(base, L)` of `L` tiles (`256 * L` weights = `8 * L` blocks of 32):
//     - Byte lane `l in [0..255]` of tile `t in [0..L-1]` holds weight index `k = base + L*l + t`.
//     - Because `L` divides 32 (`L in {1, 4, 8, 16}`), `floor(k / 32)` is CONSTANT across all
//       `t in [0..L-1]` for every fixed lane `l`!
//     - Weights stay Q4 in HBM (`K/2` bytes/row, 0 extra weight HBM), packed so hardware
//       `SW_UNPACK | SW_UNPCK_4_TO_8` delivers lane `2*m` = low nibble, lane `2*m+1` = high nibble.
//     - Inner loop per 256 weights = 3 VPU ops:
//         `o = u | 0x80`, `w = v_u8_shuffle_b(signed_e4m3_lut, o, 0, o)`, `acc = v_f8_mac_acc32_b(x, w, acc)`.
//     - Post-segment exact FP32 block scale `2^(bs - 127)` multiplies each lane group ONCE per
//       segment (eliminating `prep_scales16` and eliminating per-channel subnormal mantissa loss).
//
// Pure VPU: 0 B .rodata, 0 SFU LUTs, 0 VRF spills.

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define VMOE_A2_MAX_T              128
#define VMOE_A2_MAX_GRP            4
#define VMOE_A2_CACHE_SLOTS        8

#define VMOE_A2_FLAG_ACCUM_Y       (1 << 1)
#define VMOE_A2_FLAG_Q32_ACT       (1 << 2)
#define VMOE_A2_FLAG_MUL_W_IN_MID  (1 << 3)
#define VMOE_A2_FLAG_BALANCED_N    (1 << 4)
#define VMOE_A2_FLAG_M1_SPLIT_REM  (1 << 5)
#define VMOE_A2_WORKER_CNT_SHIFT   8

// Keep L0 caching enabled on 128B 4->8 hardware unpack loads (host l0cd=0) so adjacent 128B
// tiles coalesce into single 256B HBM cache lines with zero read amplification.
#define VMOE_A2_LD_W   (SW_UNPACK | SW_UNPCK_4_TO_8)

typedef struct {
  float256 a, b, c, d;
} vmoe_a2_a4;

typedef struct {
  float64 a, b, c, d;
} vmoe_a2_f4;

// Period-16 signed E2M1 -> exact FP8_143 (bias 7) LUT (register-built, 0 B .rodata):
//   0..7:  +0.0 (0x00), +0.5 (0x30), +1.0 (0x38), +1.5 (0x3C),
//          +2.0 (0x40), +3.0 (0x44), +4.0 (0x48), +6.0 (0x4C)
//   8..15: same magnitudes | 0x80 (-0.0 .. -6.0)
static inline uchar256 vmoe_a2_build_signed_e4m3_lut(const uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (mag << (unsigned char)2u) + (unsigned char)0x30u;
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x30u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
  const uchar256 sgn = v_u8_sel_eq_u8_b(
      lid & (unsigned char)8u, (unsigned char)0u, (unsigned char)0u, (unsigned char)0x80u);
  return lut | sgn;
}

// Exact OCP MX UE8M0 -> IEEE-754 FP32 `2^(bs - 127)` for all `bs in [0..255]`:
//   - bs in [1..254] -> normal FP32 `bs << 23`
//   - bs == 0        -> subnormal `2^-127` (`0x00400000`)
//   - bs == 255      -> qNaN (`0x7FC00000`)
static inline float64 vmoe_a2_ue8m0_to_f32(const uint64 u) {
  uint64 bits = u << 23u;
  bits = v_u32_sel_eq_u32_b(u, 0u, 0x00400000u, bits);
  bits = v_u32_sel_eq_u32_b(u, 255u, 0x7FC00000u, bits);
  return (float64)bits;
}

// Branchless per-tile cost weight of an active expert with `cnt` routed tokens.
static inline int vmoe_a2_ae_cost(const int cnt) {
  const int cm1 = s_i32_max(cnt, 1) - 1;
  const int q4  = cm1 & ~3;
  const int u   = cm1 & 3;
  return q4 + (q4 >> 1) + 4 + s_i32_min(u, 2);
}

// Compact integer floor division for small quotients (0 libcalls).
static inline int vmoe_a2_udiv_small(int num, const int den) {
  int q = 0;
  #pragma clang loop unroll(disable)
  while (num >= den) {
    num -= den;
    ++q;
  }
  return q;
}

typedef struct {
  uchar256 ev, od;
} vmoe_a2_u2;

// 4-instruction pure-VPU even/odd byte deinterleave of `(a, b)` -> `(ev, od)`:
//   ev = {a[0], a[2], ..., a[254], b[0], b[2], ..., b[254]}
//   od = {a[1], a[3], ..., a[255], b[1], b[3], ..., b[255]}
static inline vmoe_a2_u2 vmoe_a2_deinterleave_pair(const uchar256 a, const uchar256 b) {
  const ushort256 pa = convert_uchar256_to_ushort256(a, 0);
  const ushort256 pb = convert_uchar256_to_ushort256(b, 0);
  const vmoe_a2_u2 r = {
      convert_ushort256_to_uchar256((ushort256){pa.v1, pb.v1}, SW_LINEAR),
      convert_ushort256_to_uchar256((ushort256){pa.v2, pb.v2}, SW_LINEAR),
  };
  return r;
}

// In-VLM pure-VPU `L x 256` byte transpose for any power-of-two segment length `L in {1, 4, 8, 16}`:
// transforms linear `pool[base + j][p] = x[256*j + p]` into `pool[base + t][l] = x[L*l + t]`
// in exact natural order `t = 0..L-1` using `scratch[0..L-1]` in VLM.
static inline void vmoe_a2_permute_segment_vlm(__local__ bfloat128 *pool,
                                               const int base_off,
                                               const int seg_len,
                                               const int scratch_off) {
  if (seg_len <= 1) return;
  const int half_n = seg_len >> 1;
  int src = base_off;
  int dst = scratch_off;
  int rem = seg_len;
  #pragma clang loop unroll(disable)
  while (rem > 1) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < half_n; ++i) {
      const vmoe_a2_u2 eo = vmoe_a2_deinterleave_pair(
          (uchar256)pool[src + (i << 1)], (uchar256)pool[src + (i << 1) + 1]);
      pool[dst + i]          = (bfloat128)eo.ev;
      pool[dst + half_n + i] = (bfloat128)eo.od;
    }
    const int tmp = src;
    src = dst;
    dst = tmp;
    rem >>= 1;
  }
  if (src != base_off) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < seg_len; ++i) {
      pool[base_off + i] = pool[src + i];
    }
  }
}

// 4-instruction pure-VPU exact inverse of `vmoe_a2_deinterleave_pair`:
//   a = {ev[0], od[0], ev[1], od[1], ..., ev[127], od[127]}
//   b = {ev[128], od[128], ..., ev[255], od[255]}
static inline vmoe_a2_u2 vmoe_a2_interleave_pair(const uchar256 ev, const uchar256 od) {
  const ushort256 pe = convert_uchar256_to_ushort256(ev, SW_LINEAR);
  const ushort256 po = convert_uchar256_to_ushort256(od, SW_LINEAR);
  const vmoe_a2_u2 r = {
      convert_ushort256_to_uchar256((ushort256){pe.v1, po.v1}, 0),
      convert_ushort256_to_uchar256((ushort256){pe.v2, po.v2}, 0),
  };
  return r;
}

// In-VLM pure-VPU exact inverse of `vmoe_a2_permute_segment_vlm` for `L in {1, 4, 8, 16}`:
// transforms A2 `pool[base + t][l] = x[L*l + t]` back into linear `pool[base + j][p] = x[256*j + p]`.
static inline void vmoe_a2_unpermute_segment_vlm(__local__ bfloat128 *pool,
                                                 const int base_off,
                                                 const int seg_len,
                                                 const int scratch_off) {
  if (seg_len <= 1) return;
  const int half_n = seg_len >> 1;
  int src = base_off;
  int dst = scratch_off;
  int rem = seg_len;
  #pragma clang loop unroll(disable)
  while (rem > 1) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < half_n; ++i) {
      const vmoe_a2_u2 ab = vmoe_a2_interleave_pair(
          (uchar256)pool[src + i], (uchar256)pool[src + half_n + i]);
      pool[dst + (i << 1)]     = (bfloat128)ab.ev;
      pool[dst + (i << 1) + 1] = (bfloat128)ab.od;
    }
    const int tmp = src;
    src = dst;
    dst = tmp;
    rem >>= 1;
  }
  if (src != base_off) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < seg_len; ++i) {
      pool[base_off + i] = pool[src + i];
    }
  }
}

// Interleaved 4-way 64-lane FP32 butterfly sum reduction.
static inline vmoe_a2_f4 vmoe_a2_all_add4(float64 a, float64 b, float64 c, float64 d,
                                          const __local__ uchar256 *xm) {
  float64 ta = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 tb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 tc = v_f32_mov_dual_group_all_b(c, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 td = v_f32_mov_dual_group_all_b(d, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  ta = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  tb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  tc = v_f32_mov_dual_group_all_b(c, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  td = v_f32_mov_dual_group_all_b(d, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  ta = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  tb = v_f32_mov_group_b(b, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  tc = v_f32_mov_group_b(c, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  td = v_f32_mov_group_b(d, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  uchar256 m = xm[0];
  #pragma clang loop unroll(disable)
  for (int st = 0; st < 3; ++st) {
    const uchar256 m_nxt = xm[st + 1];
    ta = v_f32_shuffle_b(a, m, 0, ta);
    tb = v_f32_shuffle_b(b, m, 0, tb);
    tc = v_f32_shuffle_b(c, m, 0, tc);
    td = v_f32_shuffle_b(d, m, 0, td);
    a = a + ta; b = b + tb; c = c + tc; d = d + td;
    m = m_nxt;
  }
  const vmoe_a2_f4 r = {a, b, c, d};
  return r;
}

// 1-way 64-lane (or 32-lane when full64 == 0) FP32 max reduction.
static inline float64 vmoe_a2_all_max1(float64 a, const int full64,
                                       const __local__ uchar256 *xm) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, t);
  if (full64) {
    t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    a = v_f32_max_b(a, t);
  }
  t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  #pragma clang loop unroll(disable)
  for (int st = 0; st < 3; ++st) {
    t = v_f32_shuffle_b(a, xm[st], 0, t);
    a = v_f32_max_b(a, t);
  }
  return a;
}

// ============================================================================
// Core 3-VPU-Op Segment Dot-Product Engines (`dot4x1`, `dot2x2`, `dot1x4`)
// ============================================================================

// 4 weight rows x 1 permuted FP8 VLM token: software-pipelined 3 VPU ops/tile row
// (`| 0x80`, `shuffle`, `mac`), overlapped next-tile loads + 4-tile-ahead HBM prefetch,
// zero OOB loads (works cleanly for seg_len == 1, 4, 8, 16).
static inline vmoe_a2_a4 vmoe_a2_seg_dot4x1(tensor w,
                                            const __local__ bfloat128 *pool,
                                            const int x_off0,
                                            const int t_beg,
                                            const int seg_len,
                                            const int5 at0,
                                            const uchar256 elut) {
  int5 cw0 = at0; cw0[0] = t_beg << 7;
  int5 cw1 = cw0; cw1[1] += 1;
  int5 cw2 = cw1; cw2[1] += 1;
  int5 cw3 = cw2; cw3[1] += 1;
  const uchar256 m80  = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a0 = z256, a1 = z256, a2 = z256, a3 = z256;

  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_A2_LD_W); cw1[0] += 128;
  uchar256 u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_A2_LD_W); cw2[0] += 128;
  uchar256 u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_A2_LD_W); cw3[0] += 128;

  const int pf_lim = (t_beg + seg_len - 1) << 7;
  const int loop_n = seg_len - 1;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < loop_n; ++t) {
    const uchar256 o0 = u0 | m80;
    const uchar256 o1 = u1 | m80;
    const uchar256 o2 = u2 | m80;
    const uchar256 o3 = u3 | m80;
    u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_A2_LD_W); cw1[0] += 128;
    u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_A2_LD_W); cw2[0] += 128;
    u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_A2_LD_W); cw3[0] += 128;
    {
      int5 pf = cw0;
      pf[0] = s_i32_min(cw0[0] + 384, pf_lim);
      pf[1] = at0[1] + ((t & 1) << 1);
      prefetch(gen_addr(pf, w), 0); pf[1] += 1;
      prefetch(gen_addr(pf, w), 0);
    }
    const minifloat256 xv = (minifloat256)pool[x_off0 + t_beg + t];
    const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(elut, o0, 0, o0);
    const minifloat256 w1 = (minifloat256)v_u8_shuffle_b(elut, o1, 0, o1);
    const minifloat256 w2 = (minifloat256)v_u8_shuffle_b(elut, o2, 0, o2);
    const minifloat256 w3 = (minifloat256)v_u8_shuffle_b(elut, o3, 0, o3);
    a0 = v_f8_mac_acc32_b(xv, w0, a0);
    a1 = v_f8_mac_acc32_b(xv, w1, a1);
    a2 = v_f8_mac_acc32_b(xv, w2, a2);
    a3 = v_f8_mac_acc32_b(xv, w3, a3);
  }
  {
    const minifloat256 xv = (minifloat256)pool[x_off0 + t_beg + loop_n];
    const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(elut, u0 | m80, 0, u0);
    const minifloat256 w1 = (minifloat256)v_u8_shuffle_b(elut, u1 | m80, 0, u1);
    const minifloat256 w2 = (minifloat256)v_u8_shuffle_b(elut, u2 | m80, 0, u2);
    const minifloat256 w3 = (minifloat256)v_u8_shuffle_b(elut, u3 | m80, 0, u3);
    a0 = v_f8_mac_acc32_b(xv, w0, a0);
    a1 = v_f8_mac_acc32_b(xv, w1, a1);
    a2 = v_f8_mac_acc32_b(xv, w2, a2);
    a3 = v_f8_mac_acc32_b(xv, w3, a3);
  }
  const vmoe_a2_a4 r = {a0, a1, a2, a3};
  return r;
}

// 2 weight rows x 2 permuted FP8 VLM tokens: 2x weight reuse, explicit tail-safe loop (no OOB reads).
static inline vmoe_a2_a4 vmoe_a2_seg_dot2x2(tensor w,
                                            const __local__ bfloat128 *pool,
                                            const int x_off0,
                                            const int x_off1,
                                            const int t_beg,
                                            const int seg_len,
                                            const int5 at0,
                                            const uchar256 elut) {
  int5 cw0 = at0; cw0[0] = t_beg << 7;
  int5 cw1 = cw0; cw1[1] += 1;
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a00 = z256, a01 = z256, a10 = z256, a11 = z256;

  int t = 0;
  #pragma clang loop unroll(disable)
  for (; t + 1 < seg_len; t += 2) {
    const uchar256 u0a = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 u1a = v_u8_ld_tnsr_b(cw1, w, VMOE_A2_LD_W); cw1[0] += 128;
    const uchar256 u0b = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 u1b = v_u8_ld_tnsr_b(cw1, w, VMOE_A2_LD_W); cw1[0] += 128;
    const uchar256 o0a = u0a | m80;
    const uchar256 o1a = u1a | m80;
    const uchar256 o0b = u0b | m80;
    const uchar256 o1b = u1b | m80;
    const minifloat256 w0a = (minifloat256)v_u8_shuffle_b(elut, o0a, 0, o0a);
    const minifloat256 w1a = (minifloat256)v_u8_shuffle_b(elut, o1a, 0, o1a);
    const minifloat256 w0b = (minifloat256)v_u8_shuffle_b(elut, o0b, 0, o0b);
    const minifloat256 w1b = (minifloat256)v_u8_shuffle_b(elut, o1b, 0, o1b);
    const minifloat256 x0a = (minifloat256)pool[x_off0 + t_beg + t];
    const minifloat256 x1a = (minifloat256)pool[x_off1 + t_beg + t];
    const minifloat256 x0b = (minifloat256)pool[x_off0 + t_beg + t + 1];
    const minifloat256 x1b = (minifloat256)pool[x_off1 + t_beg + t + 1];
    a00 = v_f8_mac_acc32_b(x0a, w0a, a00);
    a01 = v_f8_mac_acc32_b(x1a, w0a, a01);
    a10 = v_f8_mac_acc32_b(x0a, w1a, a10);
    a11 = v_f8_mac_acc32_b(x1a, w1a, a11);
    a00 = v_f8_mac_acc32_b(x0b, w0b, a00);
    a01 = v_f8_mac_acc32_b(x1b, w0b, a01);
    a10 = v_f8_mac_acc32_b(x0b, w1b, a10);
    a11 = v_f8_mac_acc32_b(x1b, w1b, a11);
  }
  if (t < seg_len) {
    const uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W);
    const uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_A2_LD_W);
    const uchar256 o0 = u0 | m80;
    const uchar256 o1 = u1 | m80;
    const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(elut, o0, 0, o0);
    const minifloat256 w1 = (minifloat256)v_u8_shuffle_b(elut, o1, 0, o1);
    const minifloat256 x0 = (minifloat256)pool[x_off0 + t_beg + t];
    const minifloat256 x1 = (minifloat256)pool[x_off1 + t_beg + t];
    a00 = v_f8_mac_acc32_b(x0, w0, a00);
    a01 = v_f8_mac_acc32_b(x1, w0, a01);
    a10 = v_f8_mac_acc32_b(x0, w1, a10);
    a11 = v_f8_mac_acc32_b(x1, w1, a11);
  }
  const vmoe_a2_a4 r = {a00, a01, a10, a11};
  return r;
}

// 1 weight row x 4 permuted FP8 VLM tokens: 4x weight reuse, explicit tail-safe loop (no OOB reads).
static inline vmoe_a2_a4 vmoe_a2_seg_dot1x4(tensor w,
                                            const __local__ bfloat128 *pool,
                                            const int x_off0,
                                            const int x_off1,
                                            const int x_off2,
                                            const int x_off3,
                                            const int t_beg,
                                            const int seg_len,
                                            const int5 at0,
                                            const uchar256 elut) {
  int5 cw0 = at0; cw0[0] = t_beg << 7;
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a0 = z256, a1 = z256, a2 = z256, a3 = z256;

  int t = 0;
  #pragma clang loop unroll(disable)
  for (; t + 3 < seg_len; t += 4) {
    const uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 u1 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 u2 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 u3 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 o0 = u0 | m80;
    const uchar256 o1 = u1 | m80;
    const uchar256 o2 = u2 | m80;
    const uchar256 o3 = u3 | m80;
    const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(elut, o0, 0, o0);
    const minifloat256 w1 = (minifloat256)v_u8_shuffle_b(elut, o1, 0, o1);
    const minifloat256 w2 = (minifloat256)v_u8_shuffle_b(elut, o2, 0, o2);
    const minifloat256 w3 = (minifloat256)v_u8_shuffle_b(elut, o3, 0, o3);
    a0 = v_f8_mac_acc32_b((minifloat256)pool[x_off0 + t_beg + t],     w0, a0);
    a1 = v_f8_mac_acc32_b((minifloat256)pool[x_off1 + t_beg + t],     w0, a1);
    a2 = v_f8_mac_acc32_b((minifloat256)pool[x_off2 + t_beg + t],     w0, a2);
    a3 = v_f8_mac_acc32_b((minifloat256)pool[x_off3 + t_beg + t],     w0, a3);
    a0 = v_f8_mac_acc32_b((minifloat256)pool[x_off0 + t_beg + t + 1], w1, a0);
    a1 = v_f8_mac_acc32_b((minifloat256)pool[x_off1 + t_beg + t + 1], w1, a1);
    a2 = v_f8_mac_acc32_b((minifloat256)pool[x_off2 + t_beg + t + 1], w1, a2);
    a3 = v_f8_mac_acc32_b((minifloat256)pool[x_off3 + t_beg + t + 1], w1, a3);
    a0 = v_f8_mac_acc32_b((minifloat256)pool[x_off0 + t_beg + t + 2], w2, a0);
    a1 = v_f8_mac_acc32_b((minifloat256)pool[x_off1 + t_beg + t + 2], w2, a1);
    a2 = v_f8_mac_acc32_b((minifloat256)pool[x_off2 + t_beg + t + 2], w2, a2);
    a3 = v_f8_mac_acc32_b((minifloat256)pool[x_off3 + t_beg + t + 2], w2, a3);
    a0 = v_f8_mac_acc32_b((minifloat256)pool[x_off0 + t_beg + t + 3], w3, a0);
    a1 = v_f8_mac_acc32_b((minifloat256)pool[x_off1 + t_beg + t + 3], w3, a1);
    a2 = v_f8_mac_acc32_b((minifloat256)pool[x_off2 + t_beg + t + 3], w3, a2);
    a3 = v_f8_mac_acc32_b((minifloat256)pool[x_off3 + t_beg + t + 3], w3, a3);
  }
  #pragma clang loop unroll(disable)
  for (; t < seg_len; ++t) {
    const uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_A2_LD_W); cw0[0] += 128;
    const uchar256 o0 = u0 | m80;
    const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(elut, o0, 0, o0);
    a0 = v_f8_mac_acc32_b((minifloat256)pool[x_off0 + t_beg + t], w0, a0);
    a1 = v_f8_mac_acc32_b((minifloat256)pool[x_off1 + t_beg + t], w0, a1);
    a2 = v_f8_mac_acc32_b((minifloat256)pool[x_off2 + t_beg + t], w0, a2);
    a3 = v_f8_mac_acc32_b((minifloat256)pool[x_off3 + t_beg + t], w0, a3);
  }
  const vmoe_a2_a4 r = {a0, a1, a2, a3};
  return r;
}

#endif // BANZ_DSV4_VMOE_A2_COMMON_H
