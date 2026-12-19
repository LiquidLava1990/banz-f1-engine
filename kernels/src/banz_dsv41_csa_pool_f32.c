// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 1214 compressor pool (model.py Compressor.forward :458-485, compress_ratio > 1), pure
// VPU, FP32. Row r is token p = positions[r] of the sequence whose compressor tail sits in chat slot c = row_slots[r]:
//   kv_state[c][p % S] = kv[r] and score_state[c][p % S] = score[r] (S = the states' ring rows, at least the ratio);
//   when (p + 1) % ratio == 0: out[r] = bf16(sum over the group's positions q = p - ratio + 1 .. p of kv_q * w_q),
//   w = softmax over the group (m = max s_q, e_q = exp(s_q - m), w_q = e_q / sum e_q; both sums start at 0 and run in
//   position order, every product rounded before its add), as torch's CPU _vec_softmax and sum compute
//   (kv_state * score_state.softmax(dim=1)).sum(dim=1).to(bfloat16) and the prefill's unflatten form alike;
//   otherwise out[r] stays as it is.
// Rows of one sequence in one launch (a prefill chunk, MTP drafts) hold consecutive positions in consecutive rows. A
// group member q < p comes from the launch's row r - (p - q) when that row holds position q of the same slot, else from
// the state row q % S (a kernel never sees its own global stores in one launch); a row leaves its state row to the row
// S rows later when that row holds position p + S of the same slot. So a launch must not write a state row it also
// reads: a slot's rows may run at most S - ratio + 1 positions past an unaligned start (S 18 as B12: 17 rows).
// exp is tpc_exp_f32_safe (at most 2 ulp, exp(0) = 1 exactly) and the divide dsv4_div (the IEEE quotient but for rare
// double rounding), so a pooled FP32 value can sit an ulp or two from torch's before the BF16 rounding.
//
// Tensors (dim 0 fastest):
//   0 kv          F32  [W, R]        the wkv GEMM output of the step's rows
//   1 score       F32  [W, R]        the wgate GEMM output
//   2 positions   I32  [R]           each row's position (below 0: a padding row, untouched)
//   3 row_slots   I32  [R]           each row's chat slot (outside 0 .. C - 1: the row is untouched)
//   4 kv_state    F32  [W, S, 1, C]  the compressor tails of C chat slots, S ring rows each (B12 comp_kv_state)
//   5 score_state F32  [W, S, 1, C]  the same for the scores (B12 comp_score_state)
//   6 out         BF16 [W, R]        the pooled latent of a row whose group completes
// SRF: ratio (2 to 8, at most S). A launch whose shapes disagree, W % 128 != 0 or a bad ratio writes nothing (the
// binder refuses it). Index space: {W / 128, R}; a member does one 128-value chunk of one row.

#include "../common/banz_dsv4_lanes.h"

#define CP_DIM(t, i) ((int)get_dim_size(t, i))

#ifdef __TPC__
#define CP_LD_F32(at, t) v_f32_ld_tnsr_b(at, t, 0, SW_L0CS)
#else
#define CP_LD_F32(at, t) v_f32_ld_tnsr_b(at, t)
#endif

// One 128-value chunk (v1: columns at[0] to at[0] + 63, v2: the next 64) of an F32 tensor.
static inline float128 cp_load(tensor t, int5 at) {
  float128 v;
  v.v1 = CP_LD_F32(at, t);
  at[0] += 64;
  v.v2 = CP_LD_F32(at, t);
  return v;
}

static inline void cp_store(tensor t, int5 at, float128 v) {
  v_f32_st_tnsr(at, t, v.v1);
  at[0] += 64;
  v_f32_st_tnsr(at, t, v.v2);
}

static inline int cp_i32(tensor t, int i) {
  return s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, t));
}

// 1 when launch row `row` holds position q of chat slot `slot`.
static inline int cp_holds(tensor positions, tensor row_slots, int row, int rows, int q, int slot) {
  if (row < 0 || row >= rows) return 0;
  return (int)(cp_i32(positions, row) == q) & (int)(cp_i32(row_slots, row) == slot);
}

// The group member d positions before p: this row's own values (d 0), a launch row (bit d - 1 of `mask`), or the state.
static inline float128 cp_member(tensor in, tensor state, float128 now, int5 row_at, int5 state_at, int d, int mask) {
  if (d == 0) return now;
  if ((mask >> (d - 1)) & 1) {
    row_at[1] -= d;
    return cp_load(in, row_at);
  }
  return cp_load(state, state_at);
}

// The state row of position q of the slot in `at` (at[1] is overwritten).
static inline int5 cp_ring_at(int5 at, int q, int ring) {
  at[1] = q % ring;
  return at;
}

static __local__ float64 g_cp_s1[8];
static __local__ float64 g_cp_s2[8];

// The pooled chunk of a completed group, every step in torch's order.
static inline float128 cp_pool(tensor kv, tensor score, tensor kv_state, tensor score_state, float128 k_now,
                               float128 s_now, int5 row_at, int5 slot_at, int p, int ratio, int mask) {
  const int ring  = CP_DIM(kv_state, 1);
  const int first = p - ratio + 1;
  float128  m     = cp_member(score, score_state, s_now, row_at, cp_ring_at(slot_at, first, ring), ratio - 1, mask);
  g_cp_s1[0]      = m.v1;
  g_cp_s2[0]      = m.v2;
  for (int j = 1; j < ratio; ++j) {
    const float128 s = cp_member(score, score_state, s_now, row_at, cp_ring_at(slot_at, first + j, ring),
                                 ratio - 1 - j, mask);
    g_cp_s1[j] = s.v1;
    g_cp_s2[j] = s.v2;
    m.v1       = v_f32_max_b(m.v1, s.v1);
    m.v2       = v_f32_max_b(m.v2, s.v2);
  }
  const float64 zero = 0.0f;
  float128      sum;
  sum.v1 = zero;
  sum.v2 = zero;
  for (int j = 0; j < ratio; ++j) {
    const float64 e1 = tpc_exp_f32_safe(g_cp_s1[j] - m.v1);
    const float64 e2 = tpc_exp_f32_safe(g_cp_s2[j] - m.v2);
    g_cp_s1[j]       = e1;
    g_cp_s2[j]       = e2;
    sum.v1           = sum.v1 + e1;
    sum.v2           = sum.v2 + e2;
  }
  float128 acc = sum;
  acc.v1 = zero;
  acc.v2 = zero;
  for (int j = 0; j < ratio; ++j) {
    const int5     at = cp_ring_at(slot_at, first + j, ring);
    const float128 k  = cp_member(kv, kv_state, k_now, row_at, at, ratio - 1 - j, mask);
    acc.v1 = acc.v1 + k.v1 * dsv4_div(g_cp_s1[j], sum.v1);
    acc.v2 = acc.v2 + k.v2 * dsv4_div(g_cp_s2[j], sum.v2);
  }
  return acc;
}

// Bit d - 1: the launch row d rows up holds the group member d positions before p of the same slot.
static inline int cp_launch_mask(tensor positions, tensor row_slots, int row, int rows, int p, int slot, int ratio) {
  int mask = 0;
  for (int d = 1; d < ratio; ++d) mask |= cp_holds(positions, row_slots, row - d, rows, p - d, slot) << (d - 1);
  return mask;
}

static inline void cp_chunk(tensor kv, tensor score, tensor kv_state, tensor score_state, tensor out, int col, int row,
                            int p, int slot, int ring, int ratio, int need_pool, int need_store, int mask) {
  const int5     row_at  = {col, row, 0, 0, 0};
  const int5     slot_at = {col, 0, 0, slot, 0};
  const float128 k       = cp_load(kv, row_at);
  const float128 s       = cp_load(score, row_at);
  if (need_pool) {
    const float128 pooled = cp_pool(kv, score, kv_state, score_state, k, s, row_at, slot_at, p, ratio, mask);
    v_bf16_st_tnsr(row_at, out, convert_float128_to_bfloat128(pooled, SW_LINEAR | SW_RHNE));
  }
  if (!need_store) return;
  cp_store(kv_state, cp_ring_at(slot_at, p, ring), k);
  cp_store(score_state, cp_ring_at(slot_at, p, ring), s);
}

// 1 when the launch's shapes or ratio disagree (it then writes nothing).
static inline int cp_bad(tensor kv, tensor score, tensor positions, tensor row_slots, tensor kv_state,
                         tensor score_state, tensor out, int ratio) {
  const int w = CP_DIM(kv, 0), r = CP_DIM(kv, 1), ring = CP_DIM(kv_state, 1), c = CP_DIM(kv_state, 3);
  const int shape = (int)(CP_DIM(score, 0) != w) + (int)(CP_DIM(score, 1) != r) + (int)(CP_DIM(out, 0) != w) +
                    (int)(CP_DIM(out, 1) != r) + (int)(CP_DIM(positions, 0) < r) + (int)(CP_DIM(row_slots, 0) < r);
  const int state = (int)(CP_DIM(kv_state, 0) != w) + (int)(CP_DIM(kv_state, 2) != 1) +
                    (int)(CP_DIM(score_state, 0) != w) + (int)(CP_DIM(score_state, 1) != ring) +
                    (int)(CP_DIM(score_state, 2) != 1) + (int)(CP_DIM(score_state, 3) != c);
  const int sizes = (int)(w <= 0) + (int)((w & 127) != 0) + (int)(ratio < 2) + (int)(ratio > 8) + (int)(ring < ratio);
  return shape + state + sizes != 0;
}

void main(tensor kv, tensor score, tensor positions, tensor row_slots, tensor kv_state, tensor score_state, tensor out,
          int ratio) {
  if (cp_bad(kv, score, positions, row_slots, kv_state, score_state, out, ratio)) return;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int  c_end = s_i32_min(end[0], CP_DIM(kv, 0) >> 7);
  const int  rows  = CP_DIM(kv, 1);
  const int  ring  = CP_DIM(kv_state, 1);
  const int  slots = CP_DIM(kv_state, 3);
  const int  r_end = s_i32_min(end[1], rows);
  for (int row = begin[1]; row < r_end; ++row) {
    const int p = cp_i32(positions, row), slot = cp_i32(row_slots, row);
    if (p < 0 || slot < 0 || slot >= slots) continue;
    const int need_pool  = ((p + 1) % ratio == 0);
    const int need_store = !cp_holds(positions, row_slots, row + ring, rows, p + ring, slot);
    if (!need_pool && !need_store) continue;
    const int mask = need_pool ? cp_launch_mask(positions, row_slots, row, rows, p, slot, ratio) : 0;
    for (int c = begin[0]; c < c_end; ++c) {
      cp_chunk(kv, score, kv_state, score_state, out, c << 7, row, p, slot, ring, ratio, need_pool, need_store, mask);
    }
  }
}
