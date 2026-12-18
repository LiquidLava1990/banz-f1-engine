// banz_dsv4_expand.h: lane helpers shared by the DeepSeek V4.1 Flash 1214 weight kernels of P1: the per 32 lane group
// select of the K1 (FP8, 32 x 32 blocks) and K2 (FP4, 32 along K) scales, and the exact E2M1 decode of K2 and K2b.
#ifndef BANZ_DSV4_EXPAND_H
#define BANZ_DSV4_EXPAND_H

// Lane group g (lane >> 5) of a 128 lane 16-bit vector takes a[g].
static inline ushort128 dsv4_by_group(const ushort128 grp, const unsigned short a0, const unsigned short a1,
                                      const unsigned short a2, const unsigned short a3) {
  const ushort128 hi = v_u16_sel_eq_u16_b(grp, (unsigned short)2u, (ushort128)a2, (ushort128)a3);
  const ushort128 mid = v_u16_sel_eq_u16_b(grp, (unsigned short)1u, (ushort128)a1, hi);
  return v_u16_sel_eq_u16_b(grp, (unsigned short)0u, (ushort128)a0, mid);
}

// BF16 bits of E2M1 code c (0..15) times 2^(e - 127), base = (e - 1) << 7 (the bits of 0.5 x 2^(e - 127)). Code 8
// gives -0.0, as the reference dequant does.
static inline ushort128 dsv4_e2m1_bf16(const ushort128 c, const ushort128 base) {
  const ushort128 m = c & (unsigned short)7u;
  const ushort128 t = (m << (unsigned short)6u) + base;
  const ushort128 t1 = v_u16_sel_eq_u16_b(m, (unsigned short)1u, base, t);
  const ushort128 t0 = v_u16_sel_eq_u16_b(m, (unsigned short)0u, (ushort128)(unsigned short)0u, t1);
  return v_u16_sel_less_u16_b(c, (unsigned short)8u, t0, t0 | (unsigned short)0x8000u);
}

#endif
