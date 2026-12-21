// Banz F1 Engine: DeepSeek V4.1 expert SwiGLU tail straight onto the exact FP8 activation grid of w2.
//
// Per value, for the routed experts (use_weight = 1) and the shared expert (use_weight = 0):
//   g = min(gate, limit), u = clamp(up, -limit, limit)      (limit <= 0 turns both clamps off)
//   h = bf16(w_row * (silu(g) * u))                         (w_row = 1 for the shared expert)
//   out = act_quant(h, 32, "ue8m0") dequantized to BF16       (E4M3FN codes times one power of two per 32 values)
// The routing weight goes in before w2 and the BF16 rounding comes after it, as in the 1214 reference. `out` feeds a
// BF16 MME over exactly expanded FP4 or FP8 weights, where every product is exact in FP32.
//
// Tensors (dim 0 fastest):
//   0 gate_up BF16 [2*I, R]  one w13 GEMM output: gate rows 0..I-1, up rows I..2*I-1
//   1 route_w F32  [R]       routing weight of each row (unread when use_weight == 0)
//   2 out     BF16 [I, R]    fake-quantized SwiGLU output; I % 32 == 0
// SRFs: limit (10.0f for 1214), use_weight (1 routed rows, 0 shared expert)
// Index space: {ceil(I / 128), R}; a member does one 128-value chunk of one row. A tail chunk past I only touches
// whole 32-value blocks past I, whose results the tensor store drops.
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

static inline bfloat128 swq_ld_bf16_l0cs(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline bfloat128 swq_ld_bf16_safe(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, 0);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

// Single-register 32-bit lane base mask for 16-lane dual-group butterfly shuffle (zero widened mul / zero VLM spills).
static inline uint64 swq_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

// In-place bit-exact E4M3FN fake-quant rounding for finite |x| <= 2^97 (6 VPU ops/vec, uses form_fp_num for sign).
// s_floor = ((e - 6) << 23), where e = ceil(log2(max(amax, 1e-4) / 448)).
static inline float64 swq_round_inplace_ab(float64 x, uint64 ab, uint64 s_floor) {
  const uint64 eb = v_u32_max_b(ab & 0x7F800000u, s_floor);
  const float64 magic = (float64)(eb + 0x0A400000u);
  const float64 r = ((float64)ab + magic) - magic;
  return v_f32_form_fp_num_b(r, x, r, 0);
}

// Single-chunk general q32 (handles any finite/Inf/NaN, uses 1-reg base_mask so 0 VLM spills).
static inline float128 swq_q32_chunk_general(float128 x) {
  const uint64 bm = swq_base_xor_mask();
  float64 am = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(am, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  am = v_f32_max_b(am, t);
  t = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x04040404u), 0, t);
  am = v_f32_max_b(am, t);
  t = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x02020202u), 0, t);
  am = v_f32_max_b(am, t);
  t = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x01010101u), 0, t);
  am = v_f32_max_b(am, t);
  const uint64 e = dsv4_q32_exp(am);
  x.v1 = dsv4_q32_half(x.v1, e);
  x.v2 = dsv4_q32_half(x.v2, e);
  return x;
}

// 6-way (3x 128 BF16 = 384 values = 6 float64 vectors) software-pipelined loop matching Gaudi 2's 6-cycle VPU
// latency with 0 VLM spills, 0 SFU LUTs, 0 HBM stalls, and exact divisibility for I=2304 (18 = 6*3) & I=1536 (12 = 4*3).
// Sigmoid uses Cody-Waite deg-6 Horner exp(-|x|) + deg-5 Chebyshev 1/(1+e) + 1 FMA NR:
// max_ulp <= 2 vs fp64 on [-10, 10], 0 BF16 silu diffs vs fp64 for all g > -87, exact 0.5 at +-0, exact 1.0 at +Inf,
// exact 0.0 at -Inf, propagates NaN via g * z.
static inline int swq_row_pipe3_fast(tensor gate_up, tensor out, int c_begin, int c_full_end, int row, int inter,
                                     float limit, float neg_limit, float w, int apply_w) {
  int c = c_begin;
  if (c + 2 >= c_full_end) return c;

  int col = c << 7;
  bfloat128 gb0 = swq_ld_bf16_l0cs(col, row, gate_up);
  bfloat128 gb1 = swq_ld_bf16_l0cs(col + 128, row, gate_up);
  bfloat128 gb2 = swq_ld_bf16_l0cs(col + 256, row, gate_up);
  bfloat128 ub0 = (bfloat128)0, ub1 = (bfloat128)0, ub2 = (bfloat128)0;
  if (!apply_w) {
    ub0 = swq_ld_bf16_l0cs(inter + col, row, gate_up);
    ub1 = swq_ld_bf16_l0cs(inter + col + 128, row, gate_up);
    ub2 = swq_ld_bf16_l0cs(inter + col + 256, row, gate_up);
  }

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (; c + 2 < c_full_end; c += 3) {
    float128 g0 = convert_bfloat128_to_float128(gb0, 0);
    float128 g1 = convert_bfloat128_to_float128(gb1, 0);
    float128 g2 = convert_bfloat128_to_float128(gb2, 0);
    g0.v1 = v_f32_min_b(g0.v1, limit);
    g0.v2 = v_f32_min_b(g0.v2, limit);
    g1.v1 = v_f32_min_b(g1.v1, limit);
    g1.v2 = v_f32_min_b(g1.v2, limit);
    g2.v1 = v_f32_min_b(g2.v1, limit);
    g2.v2 = v_f32_min_b(g2.v2, limit);

    const float64 x0 = v_f32_min_b(v_f32_abs_b(g0.v1), 88.0f);
    const float64 x1 = v_f32_min_b(v_f32_abs_b(g0.v2), 88.0f);
    const float64 x2 = v_f32_min_b(v_f32_abs_b(g1.v1), 88.0f);
    const float64 x3 = v_f32_min_b(v_f32_abs_b(g1.v2), 88.0f);
    const float64 x4 = v_f32_min_b(v_f32_abs_b(g2.v1), 88.0f);
    const float64 x5 = v_f32_min_b(v_f32_abs_b(g2.v2), 88.0f);

    int64 n0 = v_convert_f32_to_i32_b(x0 * -TPC_LOG2E_F32, SW_RHNE);
    int64 n1 = v_convert_f32_to_i32_b(x1 * -TPC_LOG2E_F32, SW_RHNE);
    int64 n2 = v_convert_f32_to_i32_b(x2 * -TPC_LOG2E_F32, SW_RHNE);
    int64 n3 = v_convert_f32_to_i32_b(x3 * -TPC_LOG2E_F32, SW_RHNE);
    int64 n4 = v_convert_f32_to_i32_b(x4 * -TPC_LOG2E_F32, SW_RHNE);
    int64 n5 = v_convert_f32_to_i32_b(x5 * -TPC_LOG2E_F32, SW_RHNE);

    const float64 nf0 = v_convert_i32_to_f32_b(n0, SW_RHNE);
    const float64 nf1 = v_convert_i32_to_f32_b(n1, SW_RHNE);
    const float64 nf2 = v_convert_i32_to_f32_b(n2, SW_RHNE);
    const float64 nf3 = v_convert_i32_to_f32_b(n3, SW_RHNE);
    const float64 nf4 = v_convert_i32_to_f32_b(n4, SW_RHNE);
    const float64 nf5 = v_convert_i32_to_f32_b(n5, SW_RHNE);

    float64 r0 = v_f32_mac_b(nf0, TPC_LN2_HI_F32, x0, 0);
    float64 r1 = v_f32_mac_b(nf1, TPC_LN2_HI_F32, x1, 0);
    float64 r2 = v_f32_mac_b(nf2, TPC_LN2_HI_F32, x2, 0);
    float64 r3 = v_f32_mac_b(nf3, TPC_LN2_HI_F32, x3, 0);
    float64 r4 = v_f32_mac_b(nf4, TPC_LN2_HI_F32, x4, 0);
    float64 r5 = v_f32_mac_b(nf5, TPC_LN2_HI_F32, x5, 0);

    r0 = v_f32_mac_b(nf0, TPC_LN2_LO_F32, r0, 0);
    r1 = v_f32_mac_b(nf1, TPC_LN2_LO_F32, r1, 0);
    r2 = v_f32_mac_b(nf2, TPC_LN2_LO_F32, r2, 0);
    r3 = v_f32_mac_b(nf3, TPC_LN2_LO_F32, r3, 0);
    r4 = v_f32_mac_b(nf4, TPC_LN2_LO_F32, r4, 0);
    r5 = v_f32_mac_b(nf5, TPC_LN2_LO_F32, r5, 0);

    n0 = v_i32_shl_b(n0, 23); n1 = v_i32_shl_b(n1, 23); n2 = v_i32_shl_b(n2, 23);
    n3 = v_i32_shl_b(n3, 23); n4 = v_i32_shl_b(n4, 23); n5 = v_i32_shl_b(n5, 23);

    float64 p0 = v_f32_mac_b(r0, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    float64 p1 = v_f32_mac_b(r1, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    float64 p2 = v_f32_mac_b(r2, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    float64 p3 = v_f32_mac_b(r3, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    float64 p4 = v_f32_mac_b(r4, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    float64 p5 = v_f32_mac_b(r5, 1.3875052100e-03f, -8.3728292957e-03f, 0);
    p0 = v_f32_mac_b(r0, p0, 4.1667692363e-02f, 0); p1 = v_f32_mac_b(r1, p1, 4.1667692363e-02f, 0);
    p2 = v_f32_mac_b(r2, p2, 4.1667692363e-02f, 0); p3 = v_f32_mac_b(r3, p3, 4.1667692363e-02f, 0);
    p4 = v_f32_mac_b(r4, p4, 4.1667692363e-02f, 0); p5 = v_f32_mac_b(r5, p5, 4.1667692363e-02f, 0);
    p0 = v_f32_mac_b(r0, p0, -1.6666479409e-01f, 0); p1 = v_f32_mac_b(r1, p1, -1.6666479409e-01f, 0);
    p2 = v_f32_mac_b(r2, p2, -1.6666479409e-01f, 0); p3 = v_f32_mac_b(r3, p3, -1.6666479409e-01f, 0);
    p4 = v_f32_mac_b(r4, p4, -1.6666479409e-01f, 0); p5 = v_f32_mac_b(r5, p5, -1.6666479409e-01f, 0);
    p0 = v_f32_mac_b(r0, p0, 4.9999994040e-01f, 0); p1 = v_f32_mac_b(r1, p1, 4.9999994040e-01f, 0);
    p2 = v_f32_mac_b(r2, p2, 4.9999994040e-01f, 0); p3 = v_f32_mac_b(r3, p3, 4.9999994040e-01f, 0);
    p4 = v_f32_mac_b(r4, p4, 4.9999994040e-01f, 0); p5 = v_f32_mac_b(r5, p5, 4.9999994040e-01f, 0);
    p0 = v_f32_mac_b(r0, p0, -1.0f, 0); p1 = v_f32_mac_b(r1, p1, -1.0f, 0);
    p2 = v_f32_mac_b(r2, p2, -1.0f, 0); p3 = v_f32_mac_b(r3, p3, -1.0f, 0);
    p4 = v_f32_mac_b(r4, p4, -1.0f, 0); p5 = v_f32_mac_b(r5, p5, -1.0f, 0);
    p0 = v_f32_mac_b(r0, p0, 1.0f, 0); p1 = v_f32_mac_b(r1, p1, 1.0f, 0);
    p2 = v_f32_mac_b(r2, p2, 1.0f, 0); p3 = v_f32_mac_b(r3, p3, 1.0f, 0);
    p4 = v_f32_mac_b(r4, p4, 1.0f, 0); p5 = v_f32_mac_b(r5, p5, 1.0f, 0);

    const int64 er0 = v_i32_add_b((int64)p0, n0); const int64 er1 = v_i32_add_b((int64)p1, n1);
    const int64 er2 = v_i32_add_b((int64)p2, n2); const int64 er3 = v_i32_add_b((int64)p3, n3);
    const int64 er4 = v_i32_add_b((int64)p4, n4); const int64 er5 = v_i32_add_b((int64)p5, n5);

    const float64 e0 = v_f32_sel_less_i32_b(er0, 0x00800000, 0.0f, (float64)er0);
    const float64 e1 = v_f32_sel_less_i32_b(er1, 0x00800000, 0.0f, (float64)er1);
    const float64 e2 = v_f32_sel_less_i32_b(er2, 0x00800000, 0.0f, (float64)er2);
    const float64 e3 = v_f32_sel_less_i32_b(er3, 0x00800000, 0.0f, (float64)er3);
    const float64 e4 = v_f32_sel_less_i32_b(er4, 0x00800000, 0.0f, (float64)er4);
    const float64 e5 = v_f32_sel_less_i32_b(er5, 0x00800000, 0.0f, (float64)er5);

    if (apply_w) {
      ub0 = swq_ld_bf16_l0cs(inter + col, row, gate_up);
      ub1 = swq_ld_bf16_l0cs(inter + col + 128, row, gate_up);
      ub2 = swq_ld_bf16_l0cs(inter + col + 256, row, gate_up);
    }

    float64 y0 = v_f32_mac_b(e0, -1.044844651e-01f, 4.179378603e-01f, 0);
    float64 y1 = v_f32_mac_b(e1, -1.044844651e-01f, 4.179378603e-01f, 0);
    float64 y2 = v_f32_mac_b(e2, -1.044844651e-01f, 4.179378603e-01f, 0);
    float64 y3 = v_f32_mac_b(e3, -1.044844651e-01f, 4.179378603e-01f, 0);
    float64 y4 = v_f32_mac_b(e4, -1.044844651e-01f, 4.179378603e-01f, 0);
    float64 y5 = v_f32_mac_b(e5, -1.044844651e-01f, 4.179378603e-01f, 0);
    y0 = v_f32_mac_b(e0, y0, -7.705729300e-01f, 0); y1 = v_f32_mac_b(e1, y1, -7.705729300e-01f, 0);
    y2 = v_f32_mac_b(e2, y2, -7.705729300e-01f, 0); y3 = v_f32_mac_b(e3, y3, -7.705729300e-01f, 0);
    y4 = v_f32_mac_b(e4, y4, -7.705729300e-01f, 0); y5 = v_f32_mac_b(e5, y5, -7.705729300e-01f, 0);
    y0 = v_f32_mac_b(e0, y0, 9.534207438e-01f, 0); y1 = v_f32_mac_b(e1, y1, 9.534207438e-01f, 0);
    y2 = v_f32_mac_b(e2, y2, 9.534207438e-01f, 0); y3 = v_f32_mac_b(e3, y3, 9.534207438e-01f, 0);
    y4 = v_f32_mac_b(e4, y4, 9.534207438e-01f, 0); y5 = v_f32_mac_b(e5, y5, 9.534207438e-01f, 0);
    y0 = v_f32_mac_b(e0, y0, -9.962757002e-01f, 0); y1 = v_f32_mac_b(e1, y1, -9.962757002e-01f, 0);
    y2 = v_f32_mac_b(e2, y2, -9.962757002e-01f, 0); y3 = v_f32_mac_b(e3, y3, -9.962757002e-01f, 0);
    y4 = v_f32_mac_b(e4, y4, -9.962757002e-01f, 0); y5 = v_f32_mac_b(e5, y5, -9.962757002e-01f, 0);
    y0 = v_f32_mac_b(e0, y0, 9.999489822e-01f, 0); y1 = v_f32_mac_b(e1, y1, 9.999489822e-01f, 0);
    y2 = v_f32_mac_b(e2, y2, 9.999489822e-01f, 0); y3 = v_f32_mac_b(e3, y3, 9.999489822e-01f, 0);
    y4 = v_f32_mac_b(e4, y4, 9.999489822e-01f, 0); y5 = v_f32_mac_b(e5, y5, 9.999489822e-01f, 0);

    const float64 d0 = 1.0f + e0, d1 = 1.0f + e1, d2 = 1.0f + e2;
    const float64 d3 = 1.0f + e3, d4 = 1.0f + e4, d5 = 1.0f + e5;
    y0 = v_f32_mac_b(y0, v_f32_mac_b(-d0, y0, 1.0f, 0), y0, 0);
    y1 = v_f32_mac_b(y1, v_f32_mac_b(-d1, y1, 1.0f, 0), y1, 0);
    y2 = v_f32_mac_b(y2, v_f32_mac_b(-d2, y2, 1.0f, 0), y2, 0);
    y3 = v_f32_mac_b(y3, v_f32_mac_b(-d3, y3, 1.0f, 0), y3, 0);
    y4 = v_f32_mac_b(y4, v_f32_mac_b(-d4, y4, 1.0f, 0), y4, 0);
    y5 = v_f32_mac_b(y5, v_f32_mac_b(-d5, y5, 1.0f, 0), y5, 0);

    const float64 z0 = v_f32_sel_geq_f32_b(g0.v1, 0.0f, y0, e0 * y0);
    const float64 z1 = v_f32_sel_geq_f32_b(g0.v2, 0.0f, y1, e1 * y1);
    const float64 z2 = v_f32_sel_geq_f32_b(g1.v1, 0.0f, y2, e2 * y2);
    const float64 z3 = v_f32_sel_geq_f32_b(g1.v2, 0.0f, y3, e3 * y3);
    const float64 z4 = v_f32_sel_geq_f32_b(g2.v1, 0.0f, y4, e4 * y4);
    const float64 z5 = v_f32_sel_geq_f32_b(g2.v2, 0.0f, y5, e5 * y5);

    const float64 silu00 = g0.v1 * z0, silu01 = g0.v2 * z1;
    const float64 silu10 = g1.v1 * z2, silu11 = g1.v2 * z3;
    const float64 silu20 = g2.v1 * z4, silu21 = g2.v2 * z5;

    float128 u0 = convert_bfloat128_to_float128(ub0, 0);
    float128 u1 = convert_bfloat128_to_float128(ub1, 0);
    float128 u2 = convert_bfloat128_to_float128(ub2, 0);
    u0.v1 = v_f32_min_b(v_f32_max_b(u0.v1, neg_limit), limit);
    u0.v2 = v_f32_min_b(v_f32_max_b(u0.v2, neg_limit), limit);
    u1.v1 = v_f32_min_b(v_f32_max_b(u1.v1, neg_limit), limit);
    u1.v2 = v_f32_min_b(v_f32_max_b(u1.v2, neg_limit), limit);
    u2.v1 = v_f32_min_b(v_f32_max_b(u2.v1, neg_limit), limit);
    u2.v2 = v_f32_min_b(v_f32_max_b(u2.v2, neg_limit), limit);

    float128 h0, h1, h2;
    if (apply_w) {
      h0.v1 = w * (silu00 * u0.v1); h0.v2 = w * (silu01 * u0.v2);
      h1.v1 = w * (silu10 * u1.v1); h1.v2 = w * (silu11 * u1.v2);
      h2.v1 = w * (silu20 * u2.v1); h2.v2 = w * (silu21 * u2.v2);
    } else {
      h0.v1 = silu00 * u0.v1; h0.v2 = silu01 * u0.v2;
      h1.v1 = silu10 * u1.v1; h1.v2 = silu11 * u1.v2;
      h2.v1 = silu20 * u2.v1; h2.v2 = silu21 * u2.v2;
    }

    const float128 hb0 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(h0, SW_RHNE), 0);
    const float128 hb1 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(h1, SW_RHNE), 0);
    const float128 hb2 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(h2, SW_RHNE), 0);

    // Prefetch next triple right before q32 (>115 cycles for gate, ~250 cycles for up when !apply_w, 0 VLM spills).
    const int ncol = col + 384;
    const int ld_col = (c + 5 < c_full_end) ? ncol : col;
    gb0 = swq_ld_bf16_l0cs(ld_col, row, gate_up);
    gb1 = swq_ld_bf16_l0cs(ld_col + 128, row, gate_up);
    gb2 = swq_ld_bf16_l0cs(ld_col + 256, row, gate_up);
    if (!apply_w) {
      ub0 = swq_ld_bf16_l0cs(inter + ld_col, row, gate_up);
      ub1 = swq_ld_bf16_l0cs(inter + ld_col + 128, row, gate_up);
      ub2 = swq_ld_bf16_l0cs(inter + ld_col + 256, row, gate_up);
    }

    const uint64 ab00 = (uint64)hb0.v1 & 0x7FFFFFFFu, ab01 = (uint64)hb0.v2 & 0x7FFFFFFFu;
    const uint64 ab10 = (uint64)hb1.v1 & 0x7FFFFFFFu, ab11 = (uint64)hb1.v2 & 0x7FFFFFFFu;
    const uint64 ab20 = (uint64)hb2.v1 & 0x7FFFFFFFu, ab21 = (uint64)hb2.v2 & 0x7FFFFFFFu;

    float64 a0 = v_f32_max_b((float64)ab00, (float64)ab01);
    float64 a1 = v_f32_max_b((float64)ab10, (float64)ab11);
    float64 a2 = v_f32_max_b((float64)ab20, (float64)ab21);

    float64 t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    float64 t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    float64 t2 = v_f32_mov_group_b(a2, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    a0 = v_f32_max_b(a0, t0); a1 = v_f32_max_b(a1, t1); a2 = v_f32_max_b(a2, t2);

    const uint64 bm = swq_base_xor_mask();
    const uchar256 m4 = (uchar256)(bm ^ 0x04040404u);
    t0 = v_f32_shuffle_b(a0, m4, 0, t0); t1 = v_f32_shuffle_b(a1, m4, 0, t1); t2 = v_f32_shuffle_b(a2, m4, 0, t2);
    a0 = v_f32_max_b(a0, t0); a1 = v_f32_max_b(a1, t1); a2 = v_f32_max_b(a2, t2);

    const uchar256 m2 = (uchar256)(bm ^ 0x02020202u);
    t0 = v_f32_shuffle_b(a0, m2, 0, t0); t1 = v_f32_shuffle_b(a1, m2, 0, t1); t2 = v_f32_shuffle_b(a2, m2, 0, t2);
    a0 = v_f32_max_b(a0, t0); a1 = v_f32_max_b(a1, t1); a2 = v_f32_max_b(a2, t2);

    const uchar256 m1 = (uchar256)(bm ^ 0x01010101u);
    t0 = v_f32_shuffle_b(a0, m1, 0, t0); t1 = v_f32_shuffle_b(a1, m1, 0, t1); t2 = v_f32_shuffle_b(a2, m1, 0, t2);
    a0 = v_f32_max_b(a0, t0); a1 = v_f32_max_b(a1, t1); a2 = v_f32_max_b(a2, t2);

    const uint64 tb0 = (uint64)(v_f32_max_b(a0, 1e-4f) * (1.0f / 448.0f));
    const uint64 tb1 = (uint64)(v_f32_max_b(a1, 1e-4f) * (1.0f / 448.0f));
    const uint64 tb2 = (uint64)(v_f32_max_b(a2, 1e-4f) * (1.0f / 448.0f));
    const uint64 fl0 = ((tb0 + 0x7FFFFFu) & 0x7F800000u) - 0x03000000u;
    const uint64 fl1 = ((tb1 + 0x7FFFFFu) & 0x7F800000u) - 0x03000000u;
    const uint64 fl2 = ((tb2 + 0x7FFFFFu) & 0x7F800000u) - 0x03000000u;

    float128 q0, q1, q2;
    q0.v1 = swq_round_inplace_ab(hb0.v1, ab00, fl0);
    q0.v2 = swq_round_inplace_ab(hb0.v2, ab01, fl0);
    q1.v1 = swq_round_inplace_ab(hb1.v1, ab10, fl1);
    q1.v2 = swq_round_inplace_ab(hb1.v2, ab11, fl1);
    q2.v1 = swq_round_inplace_ab(hb2.v1, ab20, fl2);
    q2.v2 = swq_round_inplace_ab(hb2.v2, ab21, fl2);

    v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, out, convert_float128_to_bfloat128(q0, SW_RHNE));
    v_bf16_st_tnsr((int5){col + 128, row, 0, 0, 0}, out, convert_float128_to_bfloat128(q1, SW_RHNE));
    v_bf16_st_tnsr((int5){col + 256, row, 0, 0, 0}, out, convert_float128_to_bfloat128(q2, SW_RHNE));
    col = ncol;
  }
  return c;
}

static inline float64 swq_act(float64 g, float64 u, float limit, float w) {
  if (limit > 0.0f) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, -limit), limit);
  }
  const float64 silu = g * tpc_sigmoid_f32_safe(g);
  const float64 act = silu * u;
  return w * act;
}

static inline void swq_chunk(tensor gate_up, tensor out, int col, int row, int inter, float limit, float w,
                             int use_l0cs) {
  const bfloat128 gb = use_l0cs ? swq_ld_bf16_l0cs(col, row, gate_up) : swq_ld_bf16_safe(col, row, gate_up);
  const bfloat128 ub =
      use_l0cs ? swq_ld_bf16_l0cs(inter + col, row, gate_up) : swq_ld_bf16_safe(inter + col, row, gate_up);
  const float128 g = convert_bfloat128_to_float128(gb, 0);
  const float128 u = convert_bfloat128_to_float128(ub, 0);
  float128 h;
  h.v1 = swq_act(g.v1, u.v1, limit, w);
  h.v2 = swq_act(g.v2, u.v2, limit, w);
  const float128 hb = convert_bfloat128_to_float128(convert_float128_to_bfloat128(h, SW_RHNE), 0);
  v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, out,
                 convert_float128_to_bfloat128(swq_q32_chunk_general(hb), SW_RHNE));
}

void main(tensor gate_up, tensor route_w, tensor out, float limit, int use_weight) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int inter = get_dim_size(out, 0);
  const int rows = get_dim_size(out, 1);
  if (inter <= 0 || rows <= 0) return;

  const int c_limit = (inter + 127) >> 7;
  const int c_begin = (begin[0] > 0) ? begin[0] : 0;
  const int c_end = (end[0] < c_limit) ? end[0] : c_limit;
  const int r_begin = (begin[1] > 0) ? begin[1] : 0;
  const int r_end = (end[1] < rows) ? end[1] : rows;
  if (c_begin >= c_end || r_begin >= r_end) return;

  const int c_full = inter >> 7;
  const int c_full_end = (c_end < c_full) ? c_end : c_full;
  const int fast_lim = (limit > 0.0f && limit <= 1e10f) ? 1 : 0;
  const float neg_limit = -limit;

  if (use_weight == 0 && fast_lim) {
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int row = r_begin; row < r_end; ++row) {
      int c = swq_row_pipe3_fast(gate_up, out, c_begin, c_full_end, row, inter, limit, neg_limit, 1.0f, 0);
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (; c < c_end; ++c) {
        swq_chunk(gate_up, out, c << 7, row, inter, limit, 1.0f, c < c_full_end);
      }
    }
    return;
  }

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int row = r_begin; row < r_end; ++row) {
    const int5 at_w = {row, 0, 0, 0, 0};
    const float w = use_weight ? s_f32_ld_g(gen_addr(at_w, route_w)) : 1.0f;
    if (use_weight && w == 0.0f) {
      const bfloat128 z = (bfloat128)0;
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int c = c_begin; c < c_end; ++c) {
        v_bf16_st_tnsr((int5){c << 7, row, 0, 0, 0}, out, z);
      }
      continue;
    }
    int c = c_begin;
    if (fast_lim && (use_weight == 0 || (w >= -1e6f && w <= 1e6f))) {
      c = swq_row_pipe3_fast(gate_up, out, c_begin, c_full_end, row, inter, limit, neg_limit, w, 1);
    }
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (; c < c_end; ++c) {
      swq_chunk(gate_up, out, c << 7, row, inter, limit, w, c < c_full_end);
    }
  }
}
