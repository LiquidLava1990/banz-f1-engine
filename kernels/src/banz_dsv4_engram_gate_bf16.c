// Banz F1 Engine: DeepSeek V4.1 engram gate, written into the hc residual stream.
//
// Per token t and hc copy c (the 1214 Engram.forward after wkv):
//   rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key_c^2) + eps)          h = x[:, c, t], over D
//   dot  = sum(h * w_c * key_c) * rstd * inv_sqrt_d                     w_c = q_weight[c] * k_weight[c] in FP32
//   gate = sigmoid(copysign(sqrt(max(|dot|, clamp)), dot)), 0 on rows with mask[t] == 0 (image rows)
//   out[:, c, t] = bf16(h + gate * value)
//
// Tensors (dim 0 fastest):
//   0 x     BF16 [D, C, T]      residual stream (C hc copies)
//   1 kv    BF16 [D*(C+1), T]   wkv output: C keys of D values, then the shared value
//   2 qk_w  F32  [D, C]         q_weight * k_weight, made once at load time
//   3 mask  I32  [T]            1 applies the gate, 0 passes the row through (unread when use_mask == 0)
//   4 out   BF16 [D, C, T]      may alias x (a member reads its row in full before it writes it)
// SRFs: eps (1e-20f), inv_sqrt_d (float(D ** -0.5)), clamp (1e-6f), use_mask
// Index space: {C, T}; one member per (copy, token), two passes over D (D % 128 == 0).
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define EG_VLM_MAX_CH 64
static __local__ bfloat128 g_eg_x[EG_VLM_MAX_CH];

typedef struct {
  float64 hh, kk, hwk;
} eg_sums;

static inline float128 eg_ld(tensor t, int col, int d1, int d2) {
  const int5 at = {col, d1, d2, 0, 0};
  return convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, t), SW_LINEAR);
}

static inline eg_sums eg_add_half(eg_sums s, float64 h, float64 k, float64 w) {
  const float64 h2 = h * h;
  const float64 k2 = k * k;
  const float64 hw = h * w;
  const float64 hwk = hw * k;
  s.hh = s.hh + h2;
  s.kk = s.kk + k2;
  s.hwk = s.hwk + hwk;
  return s;
}

static inline eg_sums eg_pass1(tensor x, tensor kv, tensor qk_w, int copy, int tok, int dim, int use_vlm) {
  eg_sums s = {0.0f, 0.0f, 0.0f};
  int ch = 0;
  for (int col = 0; col < dim; col += 128, ++ch) {
    const int5 at_x = {col, copy, tok, 0, 0};
    const bfloat128 bx = v_bf16_ld_tnsr_b(at_x, x);
    if (use_vlm) g_eg_x[ch] = bx;
    const float128 h = convert_bfloat128_to_float128(bx, SW_LINEAR);
    const float128 k = eg_ld(kv, copy * dim + col, tok, 0);
    const int5 w_lo = {col, copy, 0, 0, 0};
    const int5 w_hi = {col + 64, copy, 0, 0, 0};
    s = eg_add_half(s, h.v1, k.v1, v_f32_ld_tnsr_b(w_lo, qk_w));
    s = eg_add_half(s, h.v2, k.v2, v_f32_ld_tnsr_b(w_hi, qk_w));
  }
  return s;
}

static inline float64 eg_gate(eg_sums s, int dim, float eps, float inv_sqrt_d, float clamp) {
  const float64 d = (float64)(float)dim;
  const float64 mh = dsv4_div(dsv4_all_add(s.hh), d);
  const float64 mk = dsv4_div(dsv4_all_add(s.kk), d);
  const float64 rstd = tpc_rsqrt_f32_safe(mh + eps) * tpc_rsqrt_f32_safe(mk + eps);
  const float64 dot1 = dsv4_all_add(s.hwk) * rstd;
  const float64 dot = dot1 * inv_sqrt_d;
  const float64 mag = tpc_sqrt_f32_safe(v_f32_max_b(v_f32_abs_b(dot), clamp));
  const float64 signed_mag = (float64)((uint64)mag | ((uint64)dot & 0x80000000u));
  return tpc_sigmoid_f32_safe(signed_mag);
}

static inline void eg_pass2(tensor x, tensor kv, tensor out, int copy, int copies, int tok, int dim, float64 gate,
                            int use_vlm) {
  int ch = 0;
  for (int col = 0; col < dim; col += 128, ++ch) {
    const float128 h = use_vlm ? convert_bfloat128_to_float128(g_eg_x[ch], SW_LINEAR) : eg_ld(x, col, copy, tok);
    const float128 v = eg_ld(kv, copies * dim + col, tok, 0);
    const float64 g1 = gate * v.v1;
    const float64 g2 = gate * v.v2;
    float128 o;
    o.v1 = h.v1 + g1;
    o.v2 = h.v2 + g2;
    const int5 at = {col, copy, tok, 0, 0};
    v_bf16_st_tnsr(at, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
  }
}

void main(tensor x, tensor kv, tensor qk_w, tensor mask, tensor out, float eps, float inv_sqrt_d, float clamp,
          int use_mask) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int dim = get_dim_size(x, 0);
  const int copies = get_dim_size(x, 1);
  const int toks = get_dim_size(x, 2);
  const int use_vlm = (dim <= EG_VLM_MAX_CH * 128);
  for (int tok = begin[1]; tok < end[1] && tok < toks; ++tok) {
    const int5 at_m = {tok, 0, 0, 0, 0};
    const int on = use_mask ? s_i32_ld_g(gen_addr(at_m, mask)) : 1;
    for (int copy = begin[0]; copy < end[0] && copy < copies; ++copy) {
      const eg_sums s = eg_pass1(x, kv, qk_w, copy, tok, dim, use_vlm);
      const float64 gate = on ? eg_gate(s, dim, eps, inv_sqrt_d, clamp) : (float64)0.0f;
      eg_pass2(x, kv, out, copy, copies, tok, dim, gate, use_vlm);
    }
  }
}
