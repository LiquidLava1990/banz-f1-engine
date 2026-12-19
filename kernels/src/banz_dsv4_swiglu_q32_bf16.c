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

#ifdef __TPC__
#define SWQ_LD_BF16(at, t) v_bf16_ld_tnsr_b(at, t, 0, SW_L0CS)
#else
#define SWQ_LD_BF16(at, t) v_bf16_ld_tnsr_b(at, t)
#endif

static inline float64 swq_act(float64 g, float64 u, float limit, float w) {
  if (limit > 0.0f) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, -limit), limit);
  }
  const float64 silu = g * tpc_sigmoid_f32_safe(g);
  const float64 act = silu * u;
  return w * act;
}

static inline void swq_chunk(tensor gate_up, tensor out, int col, int row, int inter, float limit, float w) {
  const int5 at_g = {col, row, 0, 0, 0};
  const int5 at_u = {inter + col, row, 0, 0, 0};
  const float128 g = convert_bfloat128_to_float128(SWQ_LD_BF16(at_g, gate_up), 0);
  const float128 u = convert_bfloat128_to_float128(SWQ_LD_BF16(at_u, gate_up), 0);
  float128 h;
  h.v1 = swq_act(g.v1, u.v1, limit, w);
  h.v2 = swq_act(g.v2, u.v2, limit, w);
  const float128 hb = convert_bfloat128_to_float128(convert_float128_to_bfloat128(h, SW_RHNE), 0);
  v_bf16_st_tnsr(at_g, out, convert_float128_to_bfloat128(dsv4_q32_chunk(hb), SW_RHNE));
}

void main(tensor gate_up, tensor route_w, tensor out, float limit, int use_weight) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int inter = get_dim_size(out, 0);
  const int rows = get_dim_size(out, 1);
  for (int row = begin[1]; row < end[1] && row < rows; ++row) {
    const int5 at_w = {row, 0, 0, 0, 0};
    const float w = use_weight ? s_f32_ld_g(gen_addr(at_w, route_w)) : 1.0f;
    if (use_weight && w == 0.0f) {
      const bfloat128 z = (bfloat128)0;
      for (int c = begin[0]; c < end[0]; ++c) {
        const int col = c * 128;
        if (col < inter) {
          const int5 at_g = {col, row, 0, 0, 0};
          v_bf16_st_tnsr(at_g, out, z);
        }
      }
      continue;
    }
    for (int c = begin[0]; c < end[0]; ++c) {
      const int col = c * 128;
      if (col < inter) swq_chunk(gate_up, out, col, row, inter, limit, w);
    }
  }
}
