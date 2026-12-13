// Shared single-route dot product. Preserve four partial sums and the final pairwise tree.
#define F8M_LD4(CW, WT, W0, W1, W2, W3) do {                             \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W2) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W3) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
} while (0)

#define F8M_MAC1(W, SG, IDX, T) do {                                     \
  const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, 0); \
  (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                          \
  (T) = v_f8_mac_acc32_b((W), _xs, (T), 0);                              \
} while (0)

// Single-route K=128 block: quad accumulators (0 RAW NOP stalls) + 4x2 ping-pong + 0 ld_g
// + single incrementing idx register (0 inner-loop VRF spills!).
static inline float256 f8m_k128_g1(uchar256 xv256,
                                   int khalf,
                                   tensor w_fp8,
                                   int expert,
                                   int n0,
                                   int k0) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf};
  float256 t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf};
  float256 t3 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 a0, a1, a2, a3, a4, a5, a6, a7;
  minifloat256 b0, b1, b2, b3, b4, b5, b6, b7;
  F8M_LD4(cw, w_fp8, a0, a1, a2, a3);
  F8M_LD4(cw, w_fp8, a4, a5, a6, a7);

// Preserve FP32 reduction order. The Gaudi 2 compiler rejects the unroll
// pragma on this loop, so expose two adjacent groups explicitly.
#define F8M_GROUP_BODY(GROUP_INDEX) { \
    const int g = (GROUP_INDEX); \
    const uchar256 sg = f8m_bcast_u8_grp(xv256, (khalf << 1) + (g >> 1), g & 1); \
    uchar256 idx = (uchar256)(unsigned char)0x80u; \
    F8M_LD4(cw, w_fp8, b0, b1, b2, b3); \
    F8M_LD4(cw, w_fp8, b4, b5, b6, b7); \
    F8M_MAC1(a0, sg, idx, t0); F8M_MAC1(a1, sg, idx, t1); \
    F8M_MAC1(a2, sg, idx, t2); F8M_MAC1(a3, sg, idx, t3); \
    F8M_MAC1(a4, sg, idx, t0); F8M_MAC1(a5, sg, idx, t1); \
    F8M_MAC1(a6, sg, idx, t2); F8M_MAC1(a7, sg, idx, t3); \
    F8M_LD4(cw, w_fp8, a0, a1, a2, a3); \
    F8M_LD4(cw, w_fp8, a4, a5, a6, a7); \
    F8M_MAC1(b0, sg, idx, t0); F8M_MAC1(b1, sg, idx, t1); \
    F8M_MAC1(b2, sg, idx, t2); F8M_MAC1(b3, sg, idx, t3); \
    F8M_MAC1(b4, sg, idx, t0); F8M_MAC1(b5, sg, idx, t1); \
    F8M_MAC1(b6, sg, idx, t2); F8M_MAC1(b7, sg, idx, t3); \
    F8M_LD4(cw, w_fp8, b0, b1, b2, b3); \
    F8M_LD4(cw, w_fp8, b4, b5, b6, b7); \
    F8M_MAC1(a0, sg, idx, t0); F8M_MAC1(a1, sg, idx, t1); \
    F8M_MAC1(a2, sg, idx, t2); F8M_MAC1(a3, sg, idx, t3); \
    F8M_MAC1(a4, sg, idx, t0); F8M_MAC1(a5, sg, idx, t1); \
    F8M_MAC1(a6, sg, idx, t2); F8M_MAC1(a7, sg, idx, t3); \
    if (g < 3) { \
      F8M_LD4(cw, w_fp8, a0, a1, a2, a3); \
      F8M_LD4(cw, w_fp8, a4, a5, a6, a7); \
    } \
    F8M_MAC1(b0, sg, idx, t0); F8M_MAC1(b1, sg, idx, t1); \
    F8M_MAC1(b2, sg, idx, t2); F8M_MAC1(b3, sg, idx, t3); \
    F8M_MAC1(b4, sg, idx, t0); F8M_MAC1(b5, sg, idx, t1); \
    F8M_MAC1(b6, sg, idx, t2); F8M_MAC1(b7, sg, idx, t3); \
}
  #pragma clang loop unroll(disable)
#ifdef BANZ_F8MAC_TWO_GROUPS
  for (int group_start = 0; group_start < 4; group_start += 2) {
    F8M_GROUP_BODY(group_start)
    F8M_GROUP_BODY(group_start + 1)
#else
  for (int group_start = 0; group_start < 4; ++group_start) {
    F8M_GROUP_BODY(group_start)
#endif
  }
#undef F8M_GROUP_BODY

  return (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  };
}

