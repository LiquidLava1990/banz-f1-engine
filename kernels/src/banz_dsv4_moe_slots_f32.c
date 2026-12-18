// Banz F1 Engine: DeepSeek V4.1 dense local expert slots of one rank's MoE share. Expert e lives on rank
// e % world as local expert e / world (the expert parallel ownership of the B4 pack); world = 1 << ep_shift.
//
// For token t and its router picks (ids[k, t], weights w[k, t]):
//   route_w[l, t]  = w[k, t] when pick k of token t is local expert l, else 0 (every local expert, every token)
//   slot_row[k, t] = t * E_local + l when pick k is local expert l of this rank, else -1
// The routed SwiGLU runs on the dense rows t * E_local + l (gate and up of local expert l for token t), the down
// GEMM writes route_out row t * E_local + l, and banz_dsv4_moe_combine_f32 sums the rows slot_row names in
// ascending expert id. Rows of local experts a token did not pick carry route weight 0 and are never read.
//
// Tensors (dim 0 fastest):
//   0 topk_ids I32 [K, T]        router picks (banz_dsv4_router_f32)
//   1 topk_w   F32 [K, T]        router weights
//   2 route_w  F32 [E_local, T]  dense route weight per (local expert, token), E_local <= 128
//   3 slot_row I32 [K, T]        route_out row of each pick held by this rank, -1 on another rank
// SRFs: top_k (K, 1..16), ep_rank, ep_shift (log2 of the expert parallel world, 0..3)
// Index space {T}: one member per token. Pure VPU and scalar loads: no SFU LUT, no .rodata.
#include "banz_dsv4_lanes.h"

typedef struct {
  int top_k, rank, shift, local;
} ms_cfg;

// Dense route weights of local experts [l0, l0 + 64) for token t.
static inline float64 ms_route_w(tensor ids, tensor w, int t, int l0, ms_cfg c) {
  const int64 lane = (int64)read_lane_id_4b_b() + l0;
  float64 r = 0.0f;
  for (int k = 0; k < c.top_k; ++k) {
    const int5 at = {k, t, 0, 0, 0};
    const int id = s_i32_ld_g(gen_addr(at, ids));
    const float wk = s_f32_ld_g(gen_addr(at, w));
    const int mask = (1 << c.shift) - 1;
    if (id >= 0 && (id & mask) == c.rank) r = v_f32_sel_eq_i32_b(lane, id >> c.shift, wk, r);
  }
  return r;
}

// slot_row of the K picks of token t, lane k for pick k.
static inline int64 ms_slot_rows(tensor ids, int t, ms_cfg c) {
  const int64 lane = (int64)read_lane_id_4b_b();
  int64 s = -1;
  for (int k = 0; k < c.top_k; ++k) {
    const int5 at = {k, t, 0, 0, 0};
    const int id = s_i32_ld_g(gen_addr(at, ids));
    const int mask = (1 << c.shift) - 1;
    if (id >= 0 && (id & mask) == c.rank) s = v_i32_sel_eq_i32_b(lane, k, t * c.local + (id >> c.shift), s);
  }
  return s;
}

void main(tensor topk_ids, tensor topk_w, tensor route_w, tensor slot_row, int top_k, int ep_rank, int ep_shift) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int tokens = get_dim_size(topk_ids, 1);
  const ms_cfg c = {top_k, ep_rank, ep_shift, get_dim_size(route_w, 0)};
  if (top_k <= 0 || top_k > 16 || ep_shift < 0 || ep_shift > 3 || ep_rank < 0 || ep_rank >= (1 << ep_shift)) return;
  if (c.local <= 0 || c.local > 128) return;
  for (int t = begin[0]; t < end[0] && t < tokens; ++t) {
    const int5 lo = {0, t, 0, 0, 0};
    v_f32_st_tnsr(lo, route_w, ms_route_w(topk_ids, topk_w, t, 0, c));
    if (c.local > 64) {
      const int5 hi = {64, t, 0, 0, 0};
      v_f32_st_tnsr(hi, route_w, ms_route_w(topk_ids, topk_w, t, 64, c));
    }
    v_i32_st_tnsr_partial(lo, slot_row, ms_slot_rows(topk_ids, t, c), (char)(top_k - 1), 0, 0);
  }
}
