// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: banz_dsv4_kv_gather_bf16 mode 0 over FP4 pages. Copies `count` latent rows as BF16 [512, count] into a
// contiguous tile: entry i is row u_sl[i] of page u_pb[i] (k_cache U8 [256, lines, 1, pages], banz_dsv41_kv_fp4.h), or of
// chat slot ~u_pb[i]'s window ring (win_cache BF16) when u_pb[i] is below 0; a u_sl below 0 writes zeros.
// The launch is the BF16 build's (5 tensors, SRFs count and mode, index space {count}). It writes nothing in the FP8
// modes 1 and 2, which the runner refuses with FP4 pages. A page row over a BF16 k_cache reads as zeros.
#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv41_kv_fp4.h"

typedef struct {
  uchar256 c0, s0, c1, s1;
} KvgCodes2;

// Tile row `row` from its codes and scale bytes.
KVQ_INL void kvg_st_codes(tensor k_out, int row, uchar256 codes, uchar256 raw, bfloat128 table, ushort128 index) {
  const uchar256 scales = kvq_spread(raw);
#pragma clang loop unroll(disable)
  for (int c = 0; c < 4; ++c) {
    v_bf16_st_tnsr((int5){c << 7, row, 0, 0, 0}, k_out, kvq_latent_chunk(codes, scales, c, table, index));
  }
}

KVQ_INL void kvg_st_codes2(tensor k_out, int row, const KvgCodes2 q, bfloat128 table, ushort128 index) {
  kvg_st_codes(k_out, row + 0, q.c0, q.s0, table, index);
  kvg_st_codes(k_out, row + 1, q.c1, q.s1, table, index);
}

// One tile row of any kind.
static void kvg_one(tensor k_cache, tensor win_cache, tensor k_out, int row, int pb, int sl, int rows,
                    bfloat128 table, ushort128 index) {
  if (sl >= 0 && pb >= 0 && rows > 0) {
    kvg_st_codes(k_out, row, kvq_ld_latent_codes(k_cache, sl, pb), kvq_ld_latent_scales(k_cache, sl, pb, rows), table,
                 index);
    return;
  }
  bfloat128 v0 = (bfloat128)(bf16)0.0f, v1 = v0, v2 = v0, v3 = v0;
  if (sl >= 0 && pb < 0) {
    v0 = v_bf16_ld_tnsr_b((int5){0, sl, 0, ~pb, 0}, win_cache);
    v1 = v_bf16_ld_tnsr_b((int5){128, sl, 0, ~pb, 0}, win_cache);
    v2 = v_bf16_ld_tnsr_b((int5){256, sl, 0, ~pb, 0}, win_cache);
    v3 = v_bf16_ld_tnsr_b((int5){384, sl, 0, ~pb, 0}, win_cache);
  }
  v_bf16_st_tnsr((int5){0, row, 0, 0, 0}, k_out, v0);
  v_bf16_st_tnsr((int5){128, row, 0, 0, 0}, k_out, v1);
  v_bf16_st_tnsr((int5){256, row, 0, 0, 0}, k_out, v2);
  v_bf16_st_tnsr((int5){384, row, 0, 0, 0}, k_out, v3);
}

void main(tensor k_cache, tensor win_cache, tensor u_pb, tensor u_sl, tensor k_out, int count, int mode) {
  if (mode != 0 || (int)get_dim_size(k_out, 0) < 512) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_in = s_i32_min((int)get_dim_size(u_pb, 0), (int)get_dim_size(u_sl, 0));
  const int lim = s_i32_min(count, s_i32_min(n_in, (int)get_dim_size(k_out, 1)));
  const int i0 = s_i32_max(beg[0], 0), i1 = s_i32_min(end[0], lim);
  if (i0 >= i1) return;
  const int rows = kvq_latent_rows(k_cache);
  const bfloat128 table = kvq_table(KVQ_LATENT_HALF);
  const ushort128 index = kvq_latent_index();
  // Page rows go two at a time: the next two's 4 loads are issued before the previous two are unpacked and stored,
  // hiding HBM latency while staying strictly within VRF budget (0 spills).
  KvgCodes2 pend;
  pend.c0 = pend.s0 = pend.c1 = pend.s1 = (uchar256)(unsigned char)0u;
  int pend_row = -1;
#pragma clang loop unroll(disable)
  for (int i = i0; i < i1; i += 2) {
    const int pb0 = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_pb));
    const int sl0 = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_sl));
    const int has1 = (i + 1 < i1) ? 1 : 0;
    const int at1 = has1 ? (i + 1) : i;
    const int pb1 = s_i32_ld_g(gen_addr((int5){at1, 0, 0, 0, 0}, u_pb));
    const int sl1 = s_i32_ld_g(gen_addr((int5){at1, 0, 0, 0, 0}, u_sl));
    const int any = (has1 && rows > 0) ? (pb0 | sl0 | pb1 | sl1) : -1;
    if (any >= 0) {
      KvgCodes2 next;
      next.c0 = kvq_ld_latent_codes(k_cache, sl0, pb0);
      next.s0 = kvq_ld_latent_scales(k_cache, sl0, pb0, rows);
      next.c1 = kvq_ld_latent_codes(k_cache, sl1, pb1);
      next.s1 = kvq_ld_latent_scales(k_cache, sl1, pb1, rows);
      if (pend_row >= 0) kvg_st_codes2(k_out, pend_row, pend, table, index);
      pend = next;
      pend_row = i;
      continue;
    }
    kvg_one(k_cache, win_cache, k_out, i, pb0, sl0, rows, table, index);
    if (has1) kvg_one(k_cache, win_cache, k_out, i + 1, pb1, sl1, rows, table, index);
  }
  if (pend_row >= 0) kvg_st_codes2(k_out, pend_row, pend, table, index);
}
