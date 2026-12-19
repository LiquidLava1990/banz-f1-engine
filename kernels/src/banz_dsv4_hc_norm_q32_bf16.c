// Banz F1 Engine: DeepSeek V4.1 hc_pre collapse + RMSNorm bit equal to torch's CPU float32 + exact per-32 FP8 grid.
//
// Per row (the 1214 Block.hc_pre, RMSNorm.forward, then act_quant inside the next linear), each step one IEEE
// float32 rounding in the order torch's CPU kernels use (the golden runs model.py on torch's CPU build):
//   y    = bf16(((0 + p0 x0) + p1 x1 + p2 x2) + p3 x3)  over the 4 hc copies (flags bit 0), else y = x (one stream)
//   ms   = S(y^2) / D                 S: torch's float32 sum order (hcn_sumsq), then an IEEE divide
//   rstd = 1 / sqrt(ms + eps)         an IEEE sqrt, then an IEEE divide (torch.rsqrt on CPU); 0 when ms is +inf
//   n    = bf16(w * (y * rstd))       one BF16 rounding, w the BF16 norm weight
//   out = n (flags bit 1); out_q = act_quant(n, 32, "ue8m0") dequantized to BF16 (flags bit 2)
// The MoE router reads `out` (it takes x.float()); the FP8 and FP4 linears read `out_q`.
// Bit equal while y and the products stay 0 or normal floats and ms + eps <= 2^126 (any real hidden state row; the
// card may flush subnormals). A sum that overflows overflows at the same add as torch's, and rstd is then 0.
//
// Tensors (dim 0 fastest):
//   0 x      BF16 [D, 4, R]  hc stream (flags bit 0), or BF16 [D, R] one stream
//   1 pre    F32  [R, 4]     hc pre mix: pre_t of mhc_sinkhorn_f32 (token fastest); unread for one stream
//   2 weight BF16 [D]        RMSNorm weight
//   3 out    BF16 [D, R]     normed rows
//   4 out_q  BF16 [D, R]     fake-quantized normed rows
// SRFs: eps (1e-20f for 1214), flags (bit 0 hc_pre over 4 copies, bit 1 write out, bit 2 write out_q)
// Index space: {R}; one member per row, two passes over D (D % 128 == 0, D < 2^24), the second recomputes y.
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define HCN_G0_TO_G1 (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define HCN_G1_TO_G0 (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

typedef struct {
  float p0, p1, p2, p3;
  int hc;
} hcn_mix;

// torch's partial sums of y^2 above the running block (SumKernel.cpp multi_row_sum levels 1 to 3).
typedef struct {
  float64 l1, l2, l3;
} hcn_levels;

// One 64-lane half of the collapse: torch's sum over the copies is a running sum from +0 (an all -0 column is +0).
static inline float64 hcn_mix_half(float64 a0, float64 a1, float64 a2, float64 a3, hcn_mix m) {
  const float64 t0 = m.p0 * a0;
  const float64 t1 = m.p1 * a1;
  const float64 t2 = m.p2 * a2;
  const float64 t3 = m.p3 * a3;
  const float64 s0 = 0.0f + t0;
  const float64 s01 = s0 + t1;
  const float64 s012 = s01 + t2;
  return s012 + t3;
}

#ifdef __TPC__
#define HCN_LD_BF16(at, t) v_bf16_ld_tnsr_b(at, t, 0, SW_L0CS)
#else
#define HCN_LD_BF16(at, t) v_bf16_ld_tnsr_b(at, t)
#endif

// The convert switch must be an immediate, so both modes are spelled out; `linear` is a constant at every call.
static inline float128 hcn_ld(tensor x, int col, int copy, int row, int linear) {
  const int5 at = {col, copy, row, 0, 0};
  const bfloat128 b = HCN_LD_BF16(at, x);
  return linear ? convert_bfloat128_to_float128(b, SW_LINEAR) : convert_bfloat128_to_float128(b, 0);
}

// One 128-value chunk of the collapsed row y, rounded to BF16 and held as FP32: even values in v1 and odd in v2, or
// with `linear` values 0..63 in v1 and 64..127 in v2.
#define HCN_VLM_MAX_CHUNKS 64
#define HCN_W_VLM_MAX_CHUNKS 48
#ifdef __TPC__
static __local__ bfloat128 g_hcn_y[HCN_VLM_MAX_CHUNKS];
static __local__ float128 g_hcn_w[HCN_W_VLM_MAX_CHUNKS];
#else
static bfloat128 g_hcn_y[HCN_VLM_MAX_CHUNKS];
static float128 g_hcn_w[HCN_W_VLM_MAX_CHUNKS];
#endif

// One 128-value chunk of the collapsed row y in linear BF16 lane order (0..127), rounded once with SW_RHNE.
static inline bfloat128 hcn_y_bf16(tensor x, int col, int row, hcn_mix m) {
  if (!m.hc) {
    const int5 at = {col, row, 0, 0, 0};
    return HCN_LD_BF16(at, x);
  }
  const float128 x0 = hcn_ld(x, col, 0, row, 1);
  const float128 x1 = hcn_ld(x, col, 1, row, 1);
  const float128 x2 = hcn_ld(x, col, 2, row, 1);
  const float128 x3 = hcn_ld(x, col, 3, row, 1);
  float128 y;
  y.v1 = hcn_mix_half(x0.v1, x1.v1, x2.v1, x3.v1, m);
  y.v2 = hcn_mix_half(x0.v2, x1.v2, x2.v2, x3.v2, m);
  return convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE);
}

static inline float128 hcn_y(tensor x, int col, int row, hcn_mix m, int linear) {
  if (!m.hc) return hcn_ld(x, col, row, 0, linear);
  const float128 x0 = hcn_ld(x, col, 0, row, linear);
  const float128 x1 = hcn_ld(x, col, 1, row, linear);
  const float128 x2 = hcn_ld(x, col, 2, row, linear);
  const float128 x3 = hcn_ld(x, col, 3, row, linear);
  float128 y;
  y.v1 = hcn_mix_half(x0.v1, x1.v1, x2.v1, x3.v1, m);
  y.v2 = hcn_mix_half(x0.v2, x1.v2, x2.v2, x3.v2, m);
  return convert_bfloat128_to_float128(convert_float128_to_bfloat128(y, SW_RHNE), 0);
}

// Lanes 32..63 onto lanes 0..31 (dual groups 2 and 3 onto 0 and 1).
static inline float64 hcn_upper(float64 v) {
  return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

// Adds one chunk's squares to torch's 32 running lanes (lanes 0..31). torch sums 8-lane vectors 4 at a time, so its
// rows are 32 values; a linear chunk holds 4 of them (v1 lanes 0..31, v1 lanes 32..63, v2 lanes 0..31, v2 lanes
// 32..63), added in that order. y is BF16, so y * y is exact.
static inline float64 hcn_add_chunk(float64 acc, tensor x, int col, int row, hcn_mix m, int use_cache) {
  float128 y;
  if (use_cache) {
    const bfloat128 yb = hcn_y_bf16(x, col, row, m);
    g_hcn_y[col >> 7] = yb;
    y = convert_bfloat128_to_float128(yb, SW_LINEAR);
  } else {
    y = hcn_y(x, col, row, m, 1);
  }
  const float64 q1 = y.v1 * y.v1;
  const float64 q2 = y.v2 * y.v2;
  acc = acc + q1;
  acc = acc + hcn_upper(q1);
  acc = acc + q2;
  return acc + hcn_upper(q2);
}

// multi_row_sum's push after `rows` rows (a multiple of 16): level 1 takes the block; every 256 rows level 1 moves
// into level 2, and every 4,096 rows level 2 into level 3.
static inline hcn_levels hcn_push(hcn_levels v, float64 block, int rows) {
  v.l1 = v.l1 + block;
  if (rows & 0xF0) return v;
  v.l2 = v.l2 + v.l1;
  v.l1 = 0.0f;
  if (rows & 0xF00) return v;
  v.l3 = v.l3 + v.l2;
  v.l2 = 0.0f;
  return v;
}

// torch's finish of vectorized_inner_sum over its 32 lanes (lanes 0..31 of s, column k = lanes 8k..8k+7): columns
// ((0 + 1) + 2) + 3 per lane, then a running sum over the 8 lanes from +0. The moves first give every 8-lane group
// the same 8 values, so every lane computes the same total whichever group a shuffle reads.
static inline float64 hcn_total32(float64 s) {
  const float64 c01 = v_f32_mov_dual_group_all_b(s, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 c23 = v_f32_mov_dual_group_all_b(s, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 p = c01 + v_f32_mov_group_b(c01, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  p = p + v_f32_mov_group_b(c23, 0xFFFFFFFFu, HCN_G0_TO_G1, c23);
  p = p + v_f32_mov_group_b(c23, 0xFFFFFFFFu, HCN_G1_TO_G0, c23);
  const uint64 own = 0x80u | ((read_lane_id_4b_b() & 8u) << 2u);
  float64 t = 0.0f;
  DSV4_UNROLL
  for (unsigned int lane = 0; lane < 8u; ++lane) {
    t = t + v_f32_shuffle_b(p, (uchar256)((own | lane) * 0x01010101u), 0, 0);
  }
  return t;
}

// S(y^2) in torch's CPU order (SumKernel.cpp cascade_sum, the AVX2 build torch dispatches: Vectorized<float> of
// 8 lanes, ILP 4, multi_row_sum levels of 16 rows of 32 values), in every lane.
static inline float64 hcn_sumsq(tensor x, int row, int dim, hcn_mix m, int use_cache) {
  const int rows = dim >> 5;
  hcn_levels lv;
  lv.l1 = 0.0f;
  lv.l2 = 0.0f;
  lv.l3 = 0.0f;
  int done = 0;
  for (; done + 16 <= rows; done += 16) {
    float64 block = 0.0f;
    for (int c = 0; c < 4; ++c) block = hcn_add_chunk(block, x, (done + 4 * c) << 5, row, m, use_cache);
    lv = hcn_push(lv, block, done + 16);
  }
  float64 tail = 0.0f;
  for (; done < rows; done += 4) tail = hcn_add_chunk(tail, x, done << 5, row, m, use_cache);
  tail = tail + lv.l1;
  tail = tail + lv.l2;
  return hcn_total32(tail + lv.l3);
}

// Next float up or down of a positive finite x.
static inline float64 hcn_up(float64 x) { return (float64)((uint64)x + 1u); }
static inline float64 hcn_dn(float64 x) { return (float64)((uint64)x - 1u); }

// The three IEEE helpers below take their seed (r ~ 1 / d, y ~ 1 / sqrt(v), r0 ~ 1 / s) as an argument: any seed
// within 4 ulps gives the same correctly rounded result. That matters because tpc-clang fuses `1 - x y` inside
// tpc_rcp_nonneg_f32 into a MAC while the CPU shim build does not, so the seeds' last bits may differ card to CPU.

// RN(a / d) for finite a >= 0 and an integer d in [1, 2^24); +inf stays +inf. A quotient within 1 ulp (seed, one
// fused correction), then the exact remainder e = a - d q picks q - ulp, q or q + ulp: a / d is above the midpoint
// of q and q+ iff e > d (q+ - q) / 2 (exact), and is never a midpoint.
static inline float64 hcn_div_rn(float64 a, float64 d, float64 r) {
  const float64 q0 = a * r;
  const float64 q = v_f32_mac_b(v_f32_mac_b(-q0, d, a, 0), r, q0, 0);
  const float64 up = hcn_up(q);
  const float64 dn = hcn_dn(q);
  const float64 e = v_f32_mac_b(-q, d, a, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, d * ((up - q) * 0.5f), up, q);
  const float64 rn = v_f32_sel_less_f32_b(e, -(d * ((q - dn) * 0.5f)), dn, pick);
  return v_f32_sel_eq_u32_b((uint64)a, 0x7F800000u, a, rn);
}

// RN(sqrt(v)) for v in [2^-80, 2^126]: s within 1 ulp (seed, one fused Newton step), then the exact remainders
// v - s s+ and v - s s- (multiples of ulp(s)^2, one MAC each) pick s - ulp, s or s + ulp: sqrt(v) is above the
// midpoint of s and s+ iff v - s s+ > 0, at or below the one of s- and s iff v - s s- <= 0, never a midpoint.
static inline float64 hcn_sqrt_rn(float64 v, float64 y) {
  const float64 h = 0.5f * y;
  const float64 s0 = v * y;
  const float64 s = v_f32_mac_b(v_f32_mac_b(-s0, s0, v, 0), h, s0, 0);
  const float64 up = hcn_up(s);
  const float64 dn = hcn_dn(s);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-s, up, v, 0), 0.0f, up, s);
  return v_f32_sel_leq_f32_b(v_f32_mac_b(-s, dn, v, 0), 0.0f, dn, pick);
}

// RN(1 / s) for s in [2^-100, 2^100]: r within 1 ulp (seed, one fused Newton step), e = 1 - s r exact, and 1 / s is
// above the midpoint of r and r+ iff e > s (r+ - r) / 2, below the one of r- and r iff e < -s (r - r-) / 2.
static inline float64 hcn_rcp_rn(float64 s, float64 r0) {
  const float64 r = v_f32_mac_b(v_f32_mac_b(-s, r0, 1.0f, 0), r0, r0, 0);
  const float64 up = hcn_up(r);
  const float64 dn = hcn_dn(r);
  const float64 e = v_f32_mac_b(-s, r, 1.0f, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, s * ((up - r) * 0.5f), up, r);
  return v_f32_sel_less_f32_b(e, -(s * ((r - dn) * 0.5f)), dn, pick);
}

// torch's rsqrt(mean(y^2) + eps) of the row, in every lane: rstd 0 when the sum overflows (1 / sqrt(inf)).
static inline float64 hcn_rstd(tensor x, int row, int dim, float eps, hcn_mix m, int use_cache) {
  const float64 d = (float)dim;
  const float64 ms = hcn_div_rn(hcn_sumsq(x, row, dim, m, use_cache), d, tpc_rcp_nonneg_f32(d));
  const float64 v = ms + eps;
  const float64 s = hcn_sqrt_rn(v, tpc_rsqrt_f32_safe(v));
  const float64 r = hcn_rcp_rn(s, tpc_rcp_nonneg_f32(s));
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, r);
}

static inline void hcn_write(tensor x, tensor weight, tensor out, tensor out_q, int row, int dim, int flags,
                             float64 rstd, hcn_mix m, int use_cache, int use_w_cache) {
  for (int col = 0; col < dim; col += 128) {
    const int ci = col >> 7;
    const float128 y = use_cache ? convert_bfloat128_to_float128(g_hcn_y[ci], 0)
                                 : hcn_y(x, col, row, m, 0);
    float128 w;
    if (use_w_cache) {
      w = g_hcn_w[ci];
    } else {
      const int5 at_w = {col, 0, 0, 0, 0};
      w = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at_w, weight), 0);
    }
    float128 n;
    n.v1 = w.v1 * (y.v1 * rstd);
    n.v2 = w.v2 * (y.v2 * rstd);
    const bfloat128 nb = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (flags & 2) v_bf16_st_tnsr(at, out, nb);
    if (flags & 4) {
      const float128 q = dsv4_q32_chunk(convert_bfloat128_to_float128(nb, 0));
      v_bf16_st_tnsr(at, out_q, convert_float128_to_bfloat128(q, SW_RHNE));
    }
  }
}

void main(tensor x, tensor pre, tensor weight, tensor out, tensor out_q, float eps, int flags) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int dim = get_dim_size(weight, 0);
  const int rows = get_dim_size(out_q, 1);
  const int r_end = end[0] < rows ? end[0] : rows;
  const int use_cache = (dim <= HCN_VLM_MAX_CHUNKS * 128);
  const int use_w_cache = (begin[0] + 1 < r_end && dim <= HCN_W_VLM_MAX_CHUNKS * 128);
  if (use_w_cache) {
    for (int col = 0; col < dim; col += 128) {
      const int5 at_w = {col, 0, 0, 0, 0};
      g_hcn_w[col >> 7] = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at_w, weight), 0);
    }
  }
  for (int row = begin[0]; row < r_end; ++row) {
    hcn_mix m = {1.0f, 0.0f, 0.0f, 0.0f, flags & 1};
    if (m.hc) {
      const int5 a0 = {row, 0, 0, 0, 0}, a1 = {row, 1, 0, 0, 0}, a2 = {row, 2, 0, 0, 0}, a3 = {row, 3, 0, 0, 0};
      m.p0 = s_f32_ld_g(gen_addr(a0, pre));
      m.p1 = s_f32_ld_g(gen_addr(a1, pre));
      m.p2 = s_f32_ld_g(gen_addr(a2, pre));
      m.p3 = s_f32_ld_g(gen_addr(a3, pre));
    }
    const float64 rstd = hcn_rstd(x, row, dim, eps, m, use_cache);
    hcn_write(x, weight, out, out_q, row, dim, flags, rstd, m, use_cache, use_w_cache);
  }
}
