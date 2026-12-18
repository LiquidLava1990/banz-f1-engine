// Banz F1 Engine: DeepSeek V4.1 MoE combine in FP32, in the order of the 1214 reference.
//
// mode 0 (rank partial): y[:, n] = sum of f32(route_out[:, slot_row[k, n]]) over the token's local slots, added in
//        ascending expert id from y = 0, exactly as MoE.forward's expert loop (`y[idx] += expert(...)`). The routing
//        weight is already inside route_out (it multiplies the SwiGLU output before w2).
// mode 1 (after the FP32 all-reduce of y): out[:, n] = bf16(y[:, n] + f32(shared[:, n])).
//
// Tensors (dim 0 fastest):
//   0 route_out BF16 [D, Rr]  w2 output rows of this rank's experts
//   1 slot_row  I32  [K, N]   route_out row of slot k of token n; < 0 for experts on other ranks
//   2 slot_eid  I32  [K, N]   global expert id of slot k (orders the sum)
//   3 y         F32  [D, N]   FP32 partial: mode 0 writes it, mode 1 reads it
//   4 shared    BF16 [D, N]   shared expert output (mode 1)
//   5 out       BF16 [D, N]   final MoE output (mode 1)
// SRFs: mode, top_k (K <= 16)
// Index space: {ceil(D / 128), N}; a member does one 128-value chunk of one token (D % 64 == 0).
#define CB_MAXK 16

typedef struct {
  int row[CB_MAXK];
  int eid[CB_MAXK];
  int n;
} cb_slots;

// Local slots of a token, insertion-sorted by ascending expert id.
static inline cb_slots cb_gather(tensor slot_row, tensor slot_eid, int tok, int top_k) {
  cb_slots s;
  s.n = 0;
  for (int k = 0; k < top_k; ++k) {
    const int5 at = {k, tok, 0, 0, 0};
    const int row = s_i32_ld_g(gen_addr(at, slot_row));
    if (row < 0) continue;
    const int eid = s_i32_ld_g(gen_addr(at, slot_eid));
    int j = s.n;
    while (j > 0 && s.eid[j - 1] > eid) {
      s.eid[j] = s.eid[j - 1];
      s.row[j] = s.row[j - 1];
      --j;
    }
    s.eid[j] = eid;
    s.row[j] = row;
    s.n = s.n + 1;
  }
  return s;
}

static inline void cb_partial(tensor route_out, tensor y, cb_slots s, int col, int tok) {
  float64 a1 = 0.0f, a2 = 0.0f;
  for (int i = 0; i < s.n; ++i) {
    const int5 at = {col, s.row[i], 0, 0, 0};
    const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, route_out), SW_LINEAR);
    a1 = a1 + v.v1;
    a2 = a2 + v.v2;
  }
  const int5 lo = {col, tok, 0, 0, 0};
  const int5 hi = {col + 64, tok, 0, 0, 0};
  v_f32_st_tnsr(lo, y, a1);
  v_f32_st_tnsr(hi, y, a2);
}

static inline void cb_final(tensor y, tensor shared, tensor out, int col, int tok) {
  const int5 lo = {col, tok, 0, 0, 0};
  const int5 hi = {col + 64, tok, 0, 0, 0};
  const float128 s = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(lo, shared), SW_LINEAR);
  float128 o;
  o.v1 = v_f32_ld_tnsr_b(lo, y) + s.v1;
  o.v2 = v_f32_ld_tnsr_b(hi, y) + s.v2;
  v_bf16_st_tnsr(lo, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

void main(tensor route_out, tensor slot_row, tensor slot_eid, tensor y, tensor shared, tensor out, int mode,
          int top_k) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int dim = get_dim_size(y, 0);
  const int toks = get_dim_size(y, 1);
  const int k = top_k < 0 ? 0 : (top_k > CB_MAXK ? CB_MAXK : top_k);
  for (int tok = begin[1]; tok < end[1] && tok < toks; ++tok) {
    if (mode != 0) {
      for (int c = begin[0]; c < end[0] && c * 128 < dim; ++c) cb_final(y, shared, out, c * 128, tok);
      continue;
    }
    const cb_slots s = cb_gather(slot_row, slot_eid, tok, k);
    for (int c = begin[0]; c < end[0] && c * 128 < dim; ++c) cb_partial(route_out, y, s, c * 128, tok);
  }
}
