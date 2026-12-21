// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Paged BF16 / Fused FP8_143 KV union gather for DeepSeek V4.1 1214 MME flash attention.
// Copies `count` rows of 512 BF16 elements (4 x bfloat128) from paged k_cache (pb >= 0)
// or the split win_cache window ring (pb < 0, chat slot ~pb) into contiguous SRAM tiles.
// Entries with sl < 0 write zeros (and floor scale in FP8 modes).
//
// Execution Modes (SRF 1 `mode`):
//   - mode == 0 : BF16 only (`k_out [512, count]`; `k_f8_out`/`k_scale_out` untouched)
//   - mode == 1 : Fused BF16 + FP8_143 (`k_out` + `k_f8_out [512, count]` + `k_scale_out [count, 1]`)
//   - mode == 2 : Fused FP8_143 only (`k_f8_out [512, count]` + `k_scale_out [count, 1]`; `k_out` untouched)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//     -c banz_dsv4_kv_gather_bf16.c -o banz_dsv4_kv_gather_bf16.o

#define KVG_FP8_MAX     240.0f
#define KVG_INV_FP8_MAX (1.0f / 240.0f)
#define KVG_AMAX_FLOOR  1.0e-30f
#define KVG_SCALE_FLOOR (KVG_AMAX_FLOOR * KVG_INV_FP8_MAX)
#define KVG_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

#define KVG_INL static inline __attribute__((always_inline))

// Flush NaN and +-Inf BF16 lanes to exact +0.0 so non-finite inputs cannot poison `k_scale`.
KVG_INL bfloat128 kvg_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

// Flush NaN and +-Inf FP32 lanes to 0.0f.
KVG_INL float64 kvg_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Pure-VPU 6-step butterfly max reduction across 64 FP32 lanes (0 SFU LUTs, 0 shuffle hazards).
KVG_INL float64 kvg_reduce_max_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, KVG_SWAP_GRP, 0);
  x = v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m4, 0, 0); x = v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m2, 0, 0); x = v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m1, 0, 0); return v_f32_max_b(x, p);
}

// Pure-VPU IEEE-754 magic + 3-step Newton-Raphson reciprocal for positive FP32 (0 SFU LUTs, <= 1 ULP).
KVG_INL float64 kvg_rcp_nonneg_f32(const float64 x) {
  const uint64 xbits  = (uint64)x;
  const uint64 xabs   = xbits & 0x7FFFFFFFu;
  const float64 x_fin = v_f32_sel_grt_u32_b(xbits, 0x7F7FFFFFu, 1.0f, x);
  const float64 safe  = v_f32_sel_grt_f32_b(x, 0.0f, x_fin, 1.0f);
  const uint64 sbits  = (uint64)safe;
  const float64 sc    = v_f32_sel_grt_u32_b(sbits, 0x7DFFFFFFu, safe * 0.0625f, safe);
  float64 y           = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)sc);
  y = v_f32_mac_b(y, 1.0f - sc * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - sc * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - sc * y, y, 0);
  y = v_f32_sel_grt_u32_b(sbits, 0x7DFFFFFFu, y * 0.0625f, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7F800000u, 0.0f, y);
  y = v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, y);
}

// Single-rounded FP32 -> round-to-odd BF16 (interleaved even/odd matching `v_convert_bf16_to_f32_all_b`).
KVG_INL bfloat128 kvg_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -KVG_FP8_MAX), KVG_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -KVG_FP8_MAX), KVG_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Quantize one 512-elem BF16 row `(v0..v3)` in registers -> FP8_143 `k_f8_out` + FP32 `k_scale_out`
// (and optionally write verbatim BF16 to `k_out` when `write_bf16 != 0`).
KVG_INL void kvg_store_row_f8(tensor k_out, tensor k_f8_out, tensor k_scale_out,
                              int row, int write_bf16,
                              bfloat128 v0, bfloat128 v1, bfloat128 v2, bfloat128 v3,
                              uchar256 m4, uchar256 m2, uchar256 m1) {
  if (write_bf16) {
    int5 co = {0, row, 0, 0, 0};
    v_bf16_st_tnsr(co, k_out, v0); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, v1); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, v2); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, v3);
  }
  const bfloat128 s0 = kvg_sanitize_bf16(v0);
  const bfloat128 s1 = kvg_sanitize_bf16(v1);
  const bfloat128 s2 = kvg_sanitize_bf16(v2);
  const bfloat128 s3 = kvg_sanitize_bf16(v3);
  const bfloat128 am01 = v_bf16_max_b(v_bf16_abs_b(s0), v_bf16_abs_b(s1));
  const bfloat128 am23 = v_bf16_max_b(v_bf16_abs_b(s2), v_bf16_abs_b(s3));
  const bfloat128 ambf = v_bf16_max_b(am01, am23);
  const float128 vf    = v_convert_bf16_to_f32_all_b(ambf);
  const float64 amax   = kvg_sanitize_f32(kvg_reduce_max_f32(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
  const float64 sc     = v_f32_max_b(amax, KVG_AMAX_FLOOR) * KVG_INV_FP8_MAX;
  const float64 isc    = kvg_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, k_scale_out, sc, 0, 0, 0);

  const bfloat128 q0    = kvg_scale_clamp_rto_bf16(s0, isc);
  const bfloat128 q1    = kvg_scale_clamp_rto_bf16(s1, isc);
  const minifloat256 m0 = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){0, row, 0, 0, 0}, k_f8_out, m0, 0);

  const bfloat128 q2     = kvg_scale_clamp_rto_bf16(s2, isc);
  const bfloat128 q3     = kvg_scale_clamp_rto_bf16(s3, isc);
  const minifloat256 m1f = convert_bfloat256_to_minifloat256(
      (bfloat256){q2, q3}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){256, row, 0, 0, 0}, k_f8_out, m1f, 0);
}

typedef struct {
  float64 a, b;
} KvgF64x2;

typedef struct {
  bfloat128 a, b;
} KvgBf128x2;

typedef struct {
  bfloat128 r00, r01, r02, r03;
  bfloat128 r10, r11, r12, r13;
} KvgPair;

// Dual-row interleaved 6-step butterfly max reduction across 64 FP32 lanes (hides VPU latency).
KVG_INL KvgF64x2 kvg_reduce_max_f32_x2(
    float64 a, float64 b, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 pa, pb;
  pa = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, pa); b = v_f32_max_b(b, pb);
  pa = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, pa); b = v_f32_max_b(b, pb);
  pa = v_f32_mov_group_b(a, 0xFFFFFFFFu, KVG_SWAP_GRP, 0);
  pb = v_f32_mov_group_b(b, 0xFFFFFFFFu, KVG_SWAP_GRP, 0);
  a = v_f32_max_b(a, pa); b = v_f32_max_b(b, pb);
  pa = v_f32_shuffle_b(a, m4, 0, 0); pb = v_f32_shuffle_b(b, m4, 0, 0);
  a = v_f32_max_b(a, pa); b = v_f32_max_b(b, pb);
  pa = v_f32_shuffle_b(a, m2, 0, 0); pb = v_f32_shuffle_b(b, m2, 0, 0);
  a = v_f32_max_b(a, pa); b = v_f32_max_b(b, pb);
  pa = v_f32_shuffle_b(a, m1, 0, 0); pb = v_f32_shuffle_b(b, m1, 0, 0);
  KvgF64x2 res = {v_f32_max_b(a, pa), v_f32_max_b(b, pb)};
  return res;
}

// Dual-row interleaved IEEE-754 magic + 3-step NR reciprocal for strictly normal positive scales
// (sc in [KVG_SCALE_FLOOR, BF16_MAX / 240] = [4.16e-33, 1.41e36], strictly inside (0, 0x7DFFFFFF)).
KVG_INL KvgF64x2 kvg_rcp_pos_f32_x2(const float64 ca, const float64 cb) {
  float64 ya = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)ca);
  float64 yb = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)cb);
  ya = v_f32_mac_b(ya, 1.0f - ca * ya, ya, 0);
  yb = v_f32_mac_b(yb, 1.0f - cb * yb, yb, 0);
  ya = v_f32_mac_b(ya, 1.0f - ca * ya, ya, 0);
  yb = v_f32_mac_b(yb, 1.0f - cb * yb, yb, 0);
  ya = v_f32_mac_b(ya, 1.0f - ca * ya, ya, 0);
  yb = v_f32_mac_b(yb, 1.0f - cb * yb, yb, 0);
  KvgF64x2 res = {ya, yb};
  return res;
}

// Dual-row interleaved FP32 -> round-to-odd BF16 (4 float64 ops in flight, 0 stalls, 0 spills).
KVG_INL KvgBf128x2 kvg_scale_clamp_rto_bf16_x2(
    const bfloat128 xa, const bfloat128 xb, const float64 isca, const float64 iscb) {
  const float128 fa = v_convert_bf16_to_f32_all_b(xa);
  const float128 fb = v_convert_bf16_to_f32_all_b(xb);
  const float64 ca0 = v_f32_min_b(v_f32_max_b(fa.v1 * isca, -KVG_FP8_MAX), KVG_FP8_MAX);
  const float64 ca1 = v_f32_min_b(v_f32_max_b(fa.v2 * isca, -KVG_FP8_MAX), KVG_FP8_MAX);
  const float64 cb0 = v_f32_min_b(v_f32_max_b(fb.v1 * iscb, -KVG_FP8_MAX), KVG_FP8_MAX);
  const float64 cb1 = v_f32_min_b(v_f32_max_b(fb.v2 * iscb, -KVG_FP8_MAX), KVG_FP8_MAX);
  const uint64 ua0 = (uint64)ca0, ua1 = (uint64)ca1;
  const uint64 ub0 = (uint64)cb0, ub1 = (uint64)cb1;
  const uint64 ra0 = v_u32_sel_eq_u32_b(ua0 & 0xFFFFu, 0u, ua0, ua0 | 0x00010000u);
  const uint64 ra1 = v_u32_sel_eq_u32_b(ua1 & 0xFFFFu, 0u, ua1, ua1 | 0x00010000u);
  const uint64 rb0 = v_u32_sel_eq_u32_b(ub0 & 0xFFFFu, 0u, ub0, ub0 | 0x00010000u);
  const uint64 rb1 = v_u32_sel_eq_u32_b(ub1 & 0xFFFFu, 0u, ub1, ub1 | 0x00010000u);
  KvgBf128x2 res;
  res.a = convert_float128_to_bfloat128((float128){(float64)ra0, (float64)ra1}, SW_RZ);
  res.b = convert_float128_to_bfloat128((float128){(float64)rb0, (float64)rb1}, SW_RZ);
  return res;
}

typedef struct {
  bfloat128 r00, r01, r02, r03;
  bfloat128 r10, r11, r12, r13;
  bfloat128 r20, r21, r22, r23;
  bfloat128 r30, r31, r32, r33;
} KvgQuad;

// Cached 2-row pair load (hits L0/L2 cache lines warmed by 4-row lookahead prefetch; only 8 VRF regs).
KVG_INL KvgPair kvg_load2_cached(tensor src, int sl0, int bk0, int sl1, int bk1) {
  KvgPair p;
  int5 cr = {0, sl0, 0, bk0, 0};
  p.r00 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r01 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r02 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r03 = v_bf16_ld_tnsr_b(cr, src);
  cr[0] = 0; cr[1] = sl1; cr[3] = bk1;
  p.r10 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r11 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r12 = v_bf16_ld_tnsr_b(cr, src); cr[0] += 128;
  p.r13 = v_bf16_ld_tnsr_b(cr, src);
  return p;
}

// Prefetch 4 rows (16 x 256 B cache lines = 4 KiB) to hide HBM latency behind 4-row FP8 quant (0 VRF regs).
KVG_INL void kvg_prefetch4(
    tensor k_cache, tensor win_cache, tensor u_pb, tensor u_sl, int row_base) {
  int5 ci = {row_base, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    const int p_sl = s_i32_ld_g(gen_addr(ci, u_sl));
    if (p_sl >= 0) {
      const int p_pb = s_i32_ld_g(gen_addr(ci, u_pb));
      const tensor p_src = (p_pb < 0) ? win_cache : k_cache;
      const int p_bk = (p_pb < 0) ? ~p_pb : p_pb;
      int5 pr = {0, p_sl, 0, p_bk, 0};
      prefetch(gen_addr(pr, p_src), 0); pr[0] += 128;
      prefetch(gen_addr(pr, p_src), 0); pr[0] += 128;
      prefetch(gen_addr(pr, p_src), 0); pr[0] += 128;
      prefetch(gen_addr(pr, p_src), 0);
    }
    ci[0] += 1;
  }
}

KVG_INL KvgQuad kvg_load4_static(
    tensor src, int sl0, int bk0, int sl1, int bk1, int sl2, int bk2, int sl3, int bk3) {
  KvgQuad q;
  int5 cr = {0, sl0, 0, bk0, 0};
  q.r00 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r01 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r02 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r03 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl1; cr[3] = bk1;
  q.r10 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r11 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r12 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r13 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl2; cr[3] = bk2;
  q.r20 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r21 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r22 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r23 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl3; cr[3] = bk3;
  q.r30 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r31 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r32 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r33 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  return q;
}

// Forward-order SRAM store: stores row 0 (oldest issued HBM load) first so HBM latency
// overlaps cleanly with the next quad's 16 SW_L0CS loads (never uses SW_L0CS on stores).
KVG_INL void kvg_store4_fwd(tensor k_out, int row_base, KvgQuad q) {
  int5 co = {0, row_base, 0, 0, 0};
  v_bf16_st_tnsr(co, k_out, q.r00); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r01); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r02); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r03);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r10); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r11); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r12); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r13);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r20); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r21); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r22); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r23);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r30); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r31); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r32); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r33);
}

KVG_INL void kvg_copy1(
    tensor k_cache, tensor win_cache, tensor k_out, int row, int pb, int sl, bfloat128 z) {
  bfloat128 v0 = z, v1 = z, v2 = z, v3 = z;
  if (sl >= 0) {
    const tensor src = (pb < 0) ? win_cache : k_cache;
    const int bk = (pb < 0) ? ~pb : pb;
    int5 cr = {0, sl, 0, bk, 0};
    v0 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v1 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v2 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v3 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  }
  int5 co = {0, row, 0, 0, 0};
  v_bf16_st_tnsr(co, k_out, v0); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v1); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v2); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v3);
}

// Quantize & store a 2-row pair in registers (4-wide interleaved FP8_143 pack+store, returns
// `{sc0, sc1}` so caller coalesces 4 consecutive scales into one 4-float store; peak <= 24/32 VRF, 0 spills).
KVG_INL KvgF64x2 kvg_store2_f8(tensor k_out, tensor k_f8_out,
                               int row_base, int write_bf16, KvgPair p,
                               uchar256 m4, uchar256 m2, uchar256 m1) {
  if (write_bf16) {
    int5 co = {0, row_base, 0, 0, 0};
    v_bf16_st_tnsr(co, k_out, p.r00); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r01); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r02); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r03);
    co[0] = 0; co[1] += 1;
    v_bf16_st_tnsr(co, k_out, p.r10); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r11); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r12); co[0] += 128;
    v_bf16_st_tnsr(co, k_out, p.r13);
  }
  p.r00 = kvg_sanitize_bf16(p.r00); p.r01 = kvg_sanitize_bf16(p.r01);
  p.r02 = kvg_sanitize_bf16(p.r02); p.r03 = kvg_sanitize_bf16(p.r03);
  const float128 vf0 = v_convert_bf16_to_f32_all_b(
      v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(p.r00), v_bf16_abs_b(p.r01)),
                   v_bf16_max_b(v_bf16_abs_b(p.r02), v_bf16_abs_b(p.r03))));
  const float64 ax0 = v_f32_max_b(vf0.v1, vf0.v2);

  p.r10 = kvg_sanitize_bf16(p.r10); p.r11 = kvg_sanitize_bf16(p.r11);
  p.r12 = kvg_sanitize_bf16(p.r12); p.r13 = kvg_sanitize_bf16(p.r13);
  const float128 vf1 = v_convert_bf16_to_f32_all_b(
      v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(p.r10), v_bf16_abs_b(p.r11)),
                   v_bf16_max_b(v_bf16_abs_b(p.r12), v_bf16_abs_b(p.r13))));
  const float64 ax1 = v_f32_max_b(vf1.v1, vf1.v2);

  const KvgF64x2 amr = kvg_reduce_max_f32_x2(ax0, ax1, m4, m2, m1);
  const float64 sc0  = v_f32_max_b(kvg_sanitize_f32(amr.a), KVG_AMAX_FLOOR) * KVG_INV_FP8_MAX;
  const float64 sc1  = v_f32_max_b(kvg_sanitize_f32(amr.b), KVG_AMAX_FLOOR) * KVG_INV_FP8_MAX;
  const KvgF64x2 isc = kvg_rcp_pos_f32_x2(sc0, sc1);

  {
    const KvgBf128x2 c0 = kvg_scale_clamp_rto_bf16_x2(p.r00, p.r10, isc.a, isc.b);
    const KvgBf128x2 c1 = kvg_scale_clamp_rto_bf16_x2(p.r01, p.r11, isc.a, isc.b);
    v_f8_st_tnsr((int5){0, row_base + 0, 0, 0, 0}, k_f8_out,
                 convert_bfloat256_to_minifloat256((bfloat256){c0.a, c1.a}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 0);
    v_f8_st_tnsr((int5){0, row_base + 1, 0, 0, 0}, k_f8_out,
                 convert_bfloat256_to_minifloat256((bfloat256){c0.b, c1.b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 0);
  }
  {
    const KvgBf128x2 c2 = kvg_scale_clamp_rto_bf16_x2(p.r02, p.r12, isc.a, isc.b);
    const KvgBf128x2 c3 = kvg_scale_clamp_rto_bf16_x2(p.r03, p.r13, isc.a, isc.b);
    v_f8_st_tnsr((int5){256, row_base + 0, 0, 0, 0}, k_f8_out,
                 convert_bfloat256_to_minifloat256((bfloat256){c2.a, c3.a}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 0);
    v_f8_st_tnsr((int5){256, row_base + 1, 0, 0, 0}, k_f8_out,
                 convert_bfloat256_to_minifloat256((bfloat256){c2.b, c3.b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 0);
  }
  KvgF64x2 sc = {sc0, sc1};
  return sc;
}

KVG_INL void kvg_gather_store1_f8(
    tensor k_cache, tensor win_cache, tensor k_out, tensor k_f8_out, tensor k_scale_out,
    int row, int pb, int sl, int write_bf16,
    uchar256 m4, uchar256 m2, uchar256 m1) {
  if (sl < 0) {
    if (write_bf16) {
      const bfloat128 zb = (bfloat128)0.0bf;
      int5 co = {0, row, 0, 0, 0};
      v_bf16_st_tnsr(co, k_out, zb); co[0] += 128;
      v_bf16_st_tnsr(co, k_out, zb); co[0] += 128;
      v_bf16_st_tnsr(co, k_out, zb); co[0] += 128;
      v_bf16_st_tnsr(co, k_out, zb);
    }
    const minifloat256 zf8 = (minifloat256)0;
    v_f8_st_tnsr((int5){0,   row, 0, 0, 0}, k_f8_out, zf8, 0);
    v_f8_st_tnsr((int5){256, row, 0, 0, 0}, k_f8_out, zf8, 0);
    v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, k_scale_out, (float64)KVG_SCALE_FLOOR, 0, 0, 0);
    return;
  }
  const tensor src = (pb < 0) ? win_cache : k_cache;
  const int bk     = (pb < 0) ? ~pb : pb;
  int5 cr          = {0, sl, 0, bk, 0};
  const bfloat128 v0 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  const bfloat128 v1 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  const bfloat128 v2 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  const bfloat128 v3 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  kvg_store_row_f8(k_out, k_f8_out, k_scale_out, row, write_bf16, v0, v1, v2, v3, m4, m2, m1);
}

void main(tensor k_cache, tensor win_cache, tensor u_pb, tensor u_sl, tensor k_out,
          tensor k_f8_out, tensor k_scale_out, int count, int mode) {
  if (mode < 0 || mode > 2 || count <= 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_pb = (int)get_dim_size(u_pb, 0);
  const int n_sl = (int)get_dim_size(u_sl, 0);
  int n_out = s_i32_min(n_pb, n_sl);
  if (mode <= 1) {
    if (get_dim_size(k_out, 0) < 512u) return;
    n_out = s_i32_min(n_out, (int)get_dim_size(k_out, 1));
  }
  if (mode >= 1) {
    if (get_dim_size(k_f8_out, 0) < 512u) return;
    n_out = s_i32_min(n_out, (int)get_dim_size(k_f8_out, 1));
    n_out = s_i32_min(n_out, (int)get_dim_size(k_scale_out, 0));
  }
  const int lim = s_i32_min(count, n_out);
  const int i0  = s_i32_max(beg[0], 0);
  const int i1  = s_i32_min(end[0], lim);
  if (i0 >= i1) return;

  if (mode == 0) {
    const bfloat128 z = (bfloat128)0.0bf;
    // Double-buffered 4-row software pipeline (32 VRF regs out of 40, 0 spills):
    // issues the next quad's 16 SW_L0CS HBM loads BEFORE storing the prior quad in forward order.
    const int i4_end = i0 + ((i1 - i0) & ~3);
    KvgQuad pend_q;
    pend_q.r00 = z; pend_q.r01 = z; pend_q.r02 = z; pend_q.r03 = z;
    pend_q.r10 = z; pend_q.r11 = z; pend_q.r12 = z; pend_q.r13 = z;
    pend_q.r20 = z; pend_q.r21 = z; pend_q.r22 = z; pend_q.r23 = z;
    pend_q.r30 = z; pend_q.r31 = z; pend_q.r32 = z; pend_q.r33 = z;
    int pend_row = -1;

    #pragma clang loop unroll(disable)
    for (int i = i0; i < i4_end; i += 4) {
      int5 ci = {i, 0, 0, 0, 0};
      const int sl0 = s_i32_ld_g(gen_addr(ci, u_sl));
      const int pb0 = s_i32_ld_g(gen_addr(ci, u_pb));
      ci[0] += 1;
      const int sl1 = s_i32_ld_g(gen_addr(ci, u_sl));
      const int pb1 = s_i32_ld_g(gen_addr(ci, u_pb));
      ci[0] += 1;
      const int sl2 = s_i32_ld_g(gen_addr(ci, u_sl));
      const int pb2 = s_i32_ld_g(gen_addr(ci, u_pb));
      ci[0] += 1;
      const int sl3 = s_i32_ld_g(gen_addr(ci, u_sl));
      const int pb3 = s_i32_ld_g(gen_addr(ci, u_pb));

      const int sl_or = (sl0 | sl1) | (sl2 | sl3);
      const int pb_or = (pb0 | pb1) | (pb2 | pb3);
      if ((sl_or | pb_or) >= 0) {
        const KvgQuad next_q = kvg_load4_static(k_cache, sl0, pb0, sl1, pb1, sl2, pb2, sl3, pb3);
        if (pend_row >= 0) kvg_store4_fwd(k_out, pend_row, pend_q);
        pend_q   = next_q;
        pend_row = i;
        continue;
      }
      if (sl_or >= 0 && ((pb0 & pb1) & (pb2 & pb3)) < 0) {
        const KvgQuad next_q = kvg_load4_static(win_cache, sl0, ~pb0, sl1, ~pb1, sl2, ~pb2, sl3, ~pb3);
        if (pend_row >= 0) kvg_store4_fwd(k_out, pend_row, pend_q);
        pend_q   = next_q;
        pend_row = i;
        continue;
      }
      if (pend_row >= 0) {
        kvg_store4_fwd(k_out, pend_row, pend_q);
        pend_row = -1;
      }
      kvg_copy1(k_cache, win_cache, k_out, i + 0, pb0, sl0, z);
      kvg_copy1(k_cache, win_cache, k_out, i + 1, pb1, sl1, z);
      kvg_copy1(k_cache, win_cache, k_out, i + 2, pb2, sl2, z);
      kvg_copy1(k_cache, win_cache, k_out, i + 3, pb3, sl3, z);
    }
    if (pend_row >= 0) {
      kvg_store4_fwd(k_out, pend_row, pend_q);
    }

    #pragma clang loop unroll(disable)
    for (int i = i4_end; i < i1; ++i) {
      const int5 ci = {i, 0, 0, 0, 0};
      const int pb = s_i32_ld_g(gen_addr(ci, u_pb));
      const int sl = s_i32_ld_g(gen_addr(ci, u_sl));
      kvg_copy1(k_cache, win_cache, k_out, i, pb, sl, z);
    }
    return;
  }

  // 4-row software-pipelined FP8_143 gather + per-row dynamic quantization
  // (mode == 1: BF16+FP8, mode == 2: FP8 only; 4-row lookahead HBM prefetch overlaps next quad's
  // 16 cache lines with 4-way interleaved quant + coalesced 4-float k_scale stores, 0 VRF spills).
  const int write_bf16  = (mode == 1) ? 1 : 0;
  const uint64 lid      = read_lane_id_4b_b();
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const int i4_end = i0 + ((i1 - i0) & ~3);
  if (i0 < i4_end) {
    kvg_prefetch4(k_cache, win_cache, u_pb, u_sl, i0);
  }

  #pragma clang loop unroll(disable)
  for (int i = i0; i < i4_end; i += 4) {
    int5 ci = {i, 0, 0, 0, 0};
    const int sl0 = s_i32_ld_g(gen_addr(ci, u_sl));
    const int pb0 = s_i32_ld_g(gen_addr(ci, u_pb));
    ci[0] += 1;
    const int sl1 = s_i32_ld_g(gen_addr(ci, u_sl));
    const int pb1 = s_i32_ld_g(gen_addr(ci, u_pb));
    ci[0] += 1;
    const int sl2 = s_i32_ld_g(gen_addr(ci, u_sl));
    const int pb2 = s_i32_ld_g(gen_addr(ci, u_pb));
    ci[0] += 1;
    const int sl3 = s_i32_ld_g(gen_addr(ci, u_sl));
    const int pb3 = s_i32_ld_g(gen_addr(ci, u_pb));

    const int sl_or = (sl0 | sl1) | (sl2 | sl3);
    const int pb_or = (pb0 | pb1) | (pb2 | pb3);
    const int all_k = ((sl_or | pb_or) >= 0) ? 1 : 0;
    const int all_w = (!all_k && sl_or >= 0 && ((pb0 & pb1) & (pb2 & pb3)) < 0) ? 1 : 0;
    if (all_k || all_w) {
      const tensor src = all_k ? k_cache : win_cache;
      const int bk0 = all_k ? pb0 : ~pb0;
      const int bk1 = all_k ? pb1 : ~pb1;
      const int bk2 = all_k ? pb2 : ~pb2;
      const int bk3 = all_k ? pb3 : ~pb3;
      const KvgPair p01 = kvg_load2_cached(src, sl0, bk0, sl1, bk1);
      if (i + 4 < i4_end) {
        kvg_prefetch4(k_cache, win_cache, u_pb, u_sl, i + 4);
      }
      const KvgF64x2 sc01 = kvg_store2_f8(k_out, k_f8_out, i + 0, write_bf16, p01, m_xor4, m_xor2, m_xor1);
      const KvgPair  p23  = kvg_load2_cached(src, sl2, bk2, sl3, bk3);
      const KvgF64x2 sc23 = kvg_store2_f8(k_out, k_f8_out, i + 2, write_bf16, p23, m_xor4, m_xor2, m_xor1);
      float64 sc_pack = v_f32_sel_eq_u32_b(lid, 1u, sc01.b, sc01.a);
      sc_pack = v_f32_sel_eq_u32_b(lid, 2u, sc23.a, sc_pack);
      sc_pack = v_f32_sel_eq_u32_b(lid, 3u, sc23.b, sc_pack);
      v_f32_st_tnsr_partial((int5){i, 0, 0, 0, 0}, k_scale_out, sc_pack, 3, 0, 0);
      continue;
    }
    if (i + 4 < i4_end) {
      kvg_prefetch4(k_cache, win_cache, u_pb, u_sl, i + 4);
    }
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
      const int5 ck = {i + k, 0, 0, 0, 0};
      const int pb  = s_i32_ld_g(gen_addr(ck, u_pb));
      const int sl  = s_i32_ld_g(gen_addr(ck, u_sl));
      kvg_gather_store1_f8(k_cache, win_cache, k_out, k_f8_out, k_scale_out,
                           i + k, pb, sl, write_bf16, m_xor4, m_xor2, m_xor1);
    }
  }

  #pragma clang loop unroll(disable)
  for (int i = i4_end; i < i1; ++i) {
    const int5 ci = {i, 0, 0, 0, 0};
    const int pb  = s_i32_ld_g(gen_addr(ci, u_pb));
    const int sl  = s_i32_ld_g(gen_addr(ci, u_sl));
    kvg_gather_store1_f8(k_cache, win_cache, k_out, k_f8_out, k_scale_out,
                         i, pb, sl, write_bf16, m_xor4, m_xor2, m_xor1);
  }
}
