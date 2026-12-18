// Banz F1 Engine: DeepSeek V4.1 Flash 1214 decode routed expert GEMV over the FP4 weights as stored (P1 K2b).
//
// For every active local slot l (seg[l] < seg[l + 1]) and each of its rows r: out[n][r] = BF16(sum_k x[k][t] *
// W_l[n][k]), t = row_tok[r] (x holds tokens: the w1 and w3 GEMV) or t = r (x_by_row 1: x holds the SwiGLU rows,
// the w2 GEMV). W_l is FP4 E2M1 with one E8M0 scale per 32 along K (model.py fp4_gemm), decoded per chunk on chip;
// no BF16 weight is ever stored. x is BF16 (act_quant values are exact in BF16), every product is exact in FP32, the
// sum is FP32 and rounds to BF16 once (the Linear output). Idle slots cost one seg read and no weight byte.
//
// Tensors (dim 0 fastest):
//   0 x      BF16 [K, X]           1 w   U8 [K/2, Nh, P, L]   2 scale U8 [K/32, Nh, P, L]
//   3 seg    I32  [L + 1]          4 row_tok I32 [Rcap]       5 out  BF16 [P * Nh, Rcap]
// w and scale are views over this rank's expert window: dim 2 is the part (w1 then w3: P 2, w2: P 1), dim 3 the
// local slot; out row n is part n / Nh, weight row n % Nh. SRF x_by_row. Index space {P * Nh / 32}: a member owns 32
// output rows of every active slot. K is a multiple of 256 (5120, 2304), Nh of 32.
//
// Lane plan, no lane moves: an 8-to-16 unpack load puts packed byte j of a 256 weight chunk in lane j; its low and
// high nibbles are weights 2j and 2j + 1 and share the scale of block j / 16. SW_LINEAR widening of the even and the
// odd weight vectors lines them up with the default (even, odd) widening of the two x vectors of the chunk.

#include "banz_dsv4_lanes.h"
#include "banz_dsv4_expand.h"

#define RG_LD (SW_UNPACK | SW_UNPCK_8_TO_16)

typedef struct {
  float64 a, b, c, d;
} rg_acc;

typedef struct {
  float64 a, b, c, d;
} rg_quad;

typedef struct {
  rg_acc x, y;
} rg_dual_acc;

typedef struct {
  float64 x, y;
} rg_pair;

// Per lane base of the chunk's 8 scale blocks (lane j takes block j / 16), from 8 E8M0 bytes at cs. Load the
// naturally aligned bytes as two words: eight independent byte loads serialize on the scalar load pipe.
static inline ushort128 rg_base(tensor scale, int5 cs, const ushort128 grp) {
  const unsigned e03 = s_u32_ld_g(gen_addr(cs, scale));
  cs[0] += 4;
  const unsigned e47 = s_u32_ld_g(gen_addr(cs, scale));
  ushort128 r = (ushort128)(unsigned short)0u;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const unsigned word = g < 4 ? e03 : e47;
    const unsigned e = (word >> ((g & 3) << 3)) & 0xFFu;
    r = v_u16_sel_eq_u16_b(grp, (unsigned short)g, (ushort128)(unsigned short)(((e - 1u) & 0xFFu) << 7), r);
  }
  return r;
}

// One 256 weight chunk times the matching 256 x values, into four FP32 lane accumulators.
static inline rg_acc rg_chunk(rg_acc s, const ushort128 packed, const ushort128 base, const bfloat128 xa,
                              const bfloat128 xb) {
  const ushort128 lo = packed & (unsigned short)0x0Fu, hi = (packed >> (unsigned short)4u) & (unsigned short)0x0Fu;
  const float128 we = convert_bfloat128_to_float128((bfloat128)dsv4_e2m1_bf16(lo, base), SW_LINEAR);
  const float128 wo = convert_bfloat128_to_float128((bfloat128)dsv4_e2m1_bf16(hi, base), SW_LINEAR);
  const float128 fa = convert_bfloat128_to_float128(xa, 0);
  const float128 fb = convert_bfloat128_to_float128(xb, 0);
  s.a = v_f32_mac_b(fa.v1, we.v1, s.a, 0);
  s.b = v_f32_mac_b(fa.v2, wo.v1, s.b, 0);
  s.c = v_f32_mac_b(fb.v1, we.v2, s.c, 0);
  s.d = v_f32_mac_b(fb.v2, wo.v2, s.d, 0);
  return s;
}

// One weight chunk times two x streams, preserving each stream's FP32 accumulator order.
static inline rg_dual_acc rg_chunk2(rg_dual_acc s, tensor x, const int5 cx0, const int5 cx1,
                                    const ushort128 packed, const ushort128 base) {
  const ushort128 lo = packed & (unsigned short)0x0Fu, hi = (packed >> (unsigned short)4u) & (unsigned short)0x0Fu;
  const float128 we = convert_bfloat128_to_float128((bfloat128)dsv4_e2m1_bf16(lo, base), SW_LINEAR);
  const float128 wo = convert_bfloat128_to_float128((bfloat128)dsv4_e2m1_bf16(hi, base), SW_LINEAR);
  const float128 f0a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cx0, x), 0);
  s.x.a = v_f32_mac_b(f0a.v1, we.v1, s.x.a, 0);
  s.x.b = v_f32_mac_b(f0a.v2, wo.v1, s.x.b, 0);
  const float128 f0b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cx0 + (int5){128, 0, 0, 0, 0}, x), 0);
  s.x.c = v_f32_mac_b(f0b.v1, we.v2, s.x.c, 0);
  s.x.d = v_f32_mac_b(f0b.v2, wo.v2, s.x.d, 0);
  const float128 f1a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cx1, x), 0);
  s.y.a = v_f32_mac_b(f1a.v1, we.v1, s.y.a, 0);
  s.y.b = v_f32_mac_b(f1a.v2, wo.v1, s.y.b, 0);
  const float128 f1b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cx1 + (int5){128, 0, 0, 0, 0}, x), 0);
  s.y.c = v_f32_mac_b(f1b.v1, we.v2, s.y.c, 0);
  s.y.d = v_f32_mac_b(f1b.v2, wo.v2, s.y.d, 0);
  return s;
}

// Four FP32 dots of adjacent weight rows with one shared x stream, in every lane.
static inline rg_quad rg_dot4(tensor x, tensor w, tensor scale, const ushort128 grp, const int5 at0, const int5 at1,
                              const int5 at2, const int5 at3, const int t) {
  const int chunks = (int)get_dim_size(w, 0) >> 7;
  int5 cw0 = at0, cs0 = at0, cw1 = at1, cs1 = at1;
  int5 cw2 = at2, cs2 = at2, cw3 = at3, cs3 = at3, cx = {0, t, 0, 0, 0};
  rg_acc s0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  rg_acc s1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  rg_acc s2 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  rg_acc s3 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  for (int q = 0; q < chunks; ++q) {
    const bfloat128 xa = v_bf16_ld_tnsr_b(cx, x);
    cx[0] += 128;
    const bfloat128 xb = v_bf16_ld_tnsr_b(cx, x);
    cx[0] += 128;
    const ushort128 packed0 = (ushort128)v_u8_ld_tnsr_b(cw0, w, RG_LD);
    const ushort128 packed1 = (ushort128)v_u8_ld_tnsr_b(cw1, w, RG_LD);
    const ushort128 packed2 = (ushort128)v_u8_ld_tnsr_b(cw2, w, RG_LD);
    const ushort128 packed3 = (ushort128)v_u8_ld_tnsr_b(cw3, w, RG_LD);
    s0 = rg_chunk(s0, packed0, rg_base(scale, cs0, grp), xa, xb);
    s1 = rg_chunk(s1, packed1, rg_base(scale, cs1, grp), xa, xb);
    s2 = rg_chunk(s2, packed2, rg_base(scale, cs2, grp), xa, xb);
    s3 = rg_chunk(s3, packed3, rg_base(scale, cs3, grp), xa, xb);
    cw0[0] += 128;
    cs0[0] += 8;
    cw1[0] += 128;
    cs1[0] += 8;
    cw2[0] += 128;
    cs2[0] += 8;
    cw3[0] += 128;
    cs3[0] += 8;
  }
  const rg_quad sum = {dsv4_all_add((s0.a + s0.b) + (s0.c + s0.d)),
                       dsv4_all_add((s1.a + s1.b) + (s1.c + s1.d)),
                       dsv4_all_add((s2.a + s2.b) + (s2.c + s2.d)),
                       dsv4_all_add((s3.a + s3.b) + (s3.c + s3.d))};
  return sum;
}

// One weight row times two x streams, loading each packed weight and scale once.
static inline rg_pair rg_dot1x2(tensor x, tensor w, tensor scale, const ushort128 grp, const int5 at0,
                                const int t0, const int t1) {
  const int chunks = (int)get_dim_size(w, 0) >> 7;
  int5 cw = at0, cs = at0, cx0 = {0, t0, 0, 0, 0}, cx1 = {0, t1, 0, 0, 0};
  const rg_acc zero = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  rg_dual_acc s = {zero, zero};
  for (int q = 0; q < chunks; ++q) {
    const ushort128 packed = (ushort128)v_u8_ld_tnsr_b(cw, w, RG_LD);
    s = rg_chunk2(s, x, cx0, cx1, packed, rg_base(scale, cs, grp));
    cx0[0] += 256;
    cx1[0] += 256;
    cw[0] += 128;
    cs[0] += 8;
  }
  const rg_pair sum = {dsv4_all_add((s.x.a + s.x.b) + (s.x.c + s.x.d)),
                       dsv4_all_add((s.y.a + s.y.b) + (s.y.c + s.y.d))};
  return sum;
}

// The member's 32 output rows for routed row r of slot l.
static inline void rg_rows(tensor x, tensor w, tensor scale, tensor out, const ushort128 grp, const int n0,
                           const int l, const int r, const int t) {
  const int nh_size = (int)get_dim_size(w, 1);
  for (int n = n0; n < n0 + 32; n += 4) {
    const int5 at0 = {0, n % nh_size, n / nh_size, l, 0};
    const int5 at1 = {0, (n + 1) % nh_size, (n + 1) / nh_size, l, 0};
    const int5 at2 = {0, (n + 2) % nh_size, (n + 2) / nh_size, l, 0};
    const int5 at3 = {0, (n + 3) % nh_size, (n + 3) / nh_size, l, 0};
    const rg_quad sum = rg_dot4(x, w, scale, grp, at0, at1, at2, at3, t);
    const float128 pair0 = {sum.a, sum.a}, pair1 = {sum.b, sum.b};
    const float128 pair2 = {sum.c, sum.c}, pair3 = {sum.d, sum.d};
    const int5 co0 = {n, r, 0, 0, 0}, co1 = {n + 1, r, 0, 0, 0};
    const int5 co2 = {n + 2, r, 0, 0, 0}, co3 = {n + 3, r, 0, 0, 0};
    v_bf16_st_tnsr_partial(co0, out, convert_float128_to_bfloat128(pair0, SW_RHNE), 0, 0, 0);
    v_bf16_st_tnsr_partial(co1, out, convert_float128_to_bfloat128(pair1, SW_RHNE), 0, 0, 0);
    v_bf16_st_tnsr_partial(co2, out, convert_float128_to_bfloat128(pair2, SW_RHNE), 0, 0, 0);
    v_bf16_st_tnsr_partial(co3, out, convert_float128_to_bfloat128(pair3, SW_RHNE), 0, 0, 0);
  }
}

// The member's 32 output rows for two routed rows of one slot, sharing every weight load.
static inline void rg_rows2(tensor x, tensor w, tensor scale, tensor out, const ushort128 grp, const int n0,
                            const int l, const int r0, const int r1, const int t0, const int t1) {
  const int nh_size = (int)get_dim_size(w, 1);
  for (int n = n0; n < n0 + 32; ++n) {
    const int5 at = {0, n % nh_size, n / nh_size, l, 0};
    const rg_pair sum = rg_dot1x2(x, w, scale, grp, at, t0, t1);
    const float128 p0 = {sum.x, sum.x}, p1 = {sum.y, sum.y};
    v_bf16_st_tnsr_partial((int5){n, r0, 0, 0, 0}, out, convert_float128_to_bfloat128(p0, SW_RHNE), 0, 0, 0);
    v_bf16_st_tnsr_partial((int5){n, r1, 0, 0, 0}, out, convert_float128_to_bfloat128(p1, SW_RHNE), 0, 0, 0);
  }
}

void main(tensor x, tensor w, tensor scale, tensor seg, tensor row_tok, tensor out, int x_by_row) {
  const int5 lo = get_index_space_offset();
  const int5 hi = lo + get_index_space_size();
  const int n_end = s_i32_min(hi[0], (int)get_dim_size(out, 0) >> 5);
  const int slots = (int)get_dim_size(w, 3);
  const ushort128 grp = ((ushort128)read_lane_id_2b_b()) >> (unsigned short)4u;
  for (int nb = lo[0]; nb < n_end; ++nb) {
    const int5 s0 = {0, 0, 0, 0, 0};
    int r0 = s_i32_ld_g(gen_addr(s0, seg));
    for (int l = 0; l < slots; ++l) {
      const int5 sh = {l + 1, 0, 0, 0, 0};
      const int r1 = s_i32_ld_g(gen_addr(sh, seg));
      int r = r0;
      for (; r + 1 < r1; r += 2) {
        const int5 rr0 = {r, 0, 0, 0, 0}, rr1 = {r + 1, 0, 0, 0, 0};
        const int t0 = x_by_row ? r : s_i32_ld_g(gen_addr(rr0, row_tok));
        const int t1 = x_by_row ? r + 1 : s_i32_ld_g(gen_addr(rr1, row_tok));
        rg_rows2(x, w, scale, out, grp, nb << 5, l, r, r + 1, t0, t1);
      }
      if (r < r1) {
        const int5 rr = {r, 0, 0, 0, 0};
        rg_rows(x, w, scale, out, grp, nb << 5, l, r, x_by_row ? r : s_i32_ld_g(gen_addr(rr, row_tok)));
      }
      r0 = r1;
    }
  }
}
