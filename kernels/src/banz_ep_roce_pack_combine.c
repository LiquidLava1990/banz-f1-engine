// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24/24-TPC LUT-Free EP2/EP4/EP8 Direct RoCEv2 Pack & Combine Kernel
// for GLM-5.3 DP4-Attention + EP4/EP8-MoE (and generic FP8-dispatch / BF16-combine EP).
//
// Two modes inside one zero-LUT, zero-.rodata, zero-spill TPC-C kernel:
//
//   Mode 0 (EP Dispatch Pack):
//     Reads token FP8 activations `x_f8 [H, T]`, scales `x_sc [T]`, and router `topk_ids [K, T]`.
//     1) Deterministic per-peer route offset table (computed identically across 24 TPCs in SLM):
//          dst_rank = eid / experts_per_rank  (clamped to [0, world_size - 1])
//          local_eid = eid - dst_rank * experts_per_rank
//        Stores `send_counts[world_size]` (TPC 0) and `route_pos[K, T]` (flattened offset inside
//        peer `dst_rank`'s TX buffer so Mode 1 gathers back with zero sorting!).
//     2) All 24 TPCs partition the `T * K` routes evenly and copy each route's FP8 row (`H` bytes)
//        into `tx_fp8 [H, max_routes_per_peer, world_size]` plus 16B metadata header
//        `tx_meta [4, max_routes_per_peer, world_size]` (int32 `{local_eid, src_tok, k_slot, float_bits(x_sc)}`),
//        ready for zero-host-bounce `RoceOrShmCollective::alltoall_roce_rank`!
//
//   Mode 1 (EP Combine Weighted Scatter-Add):
//     Reads returned BF16 expert outputs `rx_bf16 [H, max_routes_per_peer, world_size]` (written
//     directly to HBM by remote peers via RoCEv2), `topk_ids [K, T]`, `topk_w [K, T]`,
//     `route_pos [K, T]`, and optional `shared_out [H, T]` (when `flags & 1`).
//     Flattens `(nb, t)` across all 24 TPCs (`n_tiles = H / 128`, 100% 24/24 occupancy at all B!):
//       out_bf16[d, t] = bf16_rhne( (flags&1 ? shared_out[d, t] : 0)
//                                 + sum_{k=0..K-1} topk_w[k, t] * rx_bf16[d, pos(k,t), dst_rank(k,t)] )
//
// Tensor ABI (10 tensors, t0..t9):
//   t0  x_f8        U8    [H, T]                              (Mode 0 input FP8 rows)
//   t1  x_sc        FP32  [T]                                 (Mode 0 input FP8 scales)
//   t2  topk_ids    I32   [K, T]                              (Mode 0 & 1 global expert IDs)
//   t3  topk_w      FP32  [K, T]                              (Mode 1 router weights)
//   t4  tx_fp8      U8    [H, max_routes_per_peer, W]         (Mode 0 output FP8 TX slots)
//   t5  tx_meta     I32   [4, max_routes_per_peer, W]         (Mode 0 output route metadata)
//   t6  send_counts I32   [W]                                 (Mode 0 output per-peer counts)
//   t7  route_pos   I32   [K, T]                              (Mode 0 out / Mode 1 in slot index)
//   t8  rx_bf16     BF16  [H, max_routes_per_peer, W]         (Mode 1 input received BF16 rows)
//   t9  out_bf16    BF16  [H, T]                              (Mode 1 output, also in-place shared_out if flags&1)
//
// SRF ABI (7 scalars):
//   SRF 0 mode               int  0 = Dispatch Pack, 1 = Combine Scatter-Add
//   SRF 1 H                  int  hidden size (multiple of 256, e.g. 4096)
//   SRF 2 T                  int  tokens on this rank (1..128)
//   SRF 3 K                  int  top_k (1..16, e.g. 8)
//   SRF 4 world_size         int  EP world size W in {2, 4, 8}
//   SRF 5 experts_per_rank   int  E / W (e.g. 72 for GLM-5.3 EP4, 36 for EP8)
//   SRF 6 flags              int  Mode 0: max_routes_per_peer in bits[31:16]; Mode 1: bit0 = add_inplace_out
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_ep_roce_pack_combine.c

#include "tpc_math_safe.h"

#define EP_MAX_W 8
#define EP_MAX_K 16

static inline int ep_div_const_epr(int eid, int epr, int ws) {
  // Exact integer floor(eid / epr) without hardware division (ws <= 8 -> <= 7 compares!).
  int dst = 0;
  int thresh = epr;
  #pragma clang loop unroll(disable)
  for (int r = 1; r < ws; ++r) {
    if (eid >= thresh) {
      dst = r;
    }
    thresh += epr;
  }
  return dst;
}

static inline bfloat128 ep_f32pair_to_bf16(float64 lo, float64 hi) {
  float128 pair;
  pair.v1 = lo;
  pair.v2 = hi;
  return convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8, tensor t9,
          int mode, int H, int T, int K, int world_size, int experts_per_rank, int flags) {
  if (H <= 0 || T <= 0 || K <= 0 || K > EP_MAX_K || world_size <= 0 ||
      world_size > EP_MAX_W || experts_per_rank <= 0) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = get_index_space_size() + beg;

  if (mode == 0) {
    // -------------------------------------------------------------------------
    // Mode 0: EP Dispatch Pack (`grid = {24, 1, 1}`, each TPC owns a contiguous
    // slice of total_routes = T * K; deterministic counts in SLM).
    // -------------------------------------------------------------------------
    const int max_rpp = (flags >> 16) & 0xFFFF;
    const int cap_rpp = (max_rpp > 0) ? max_rpp : (T * K);
    const int total_routes = T * K;
    const int chunks256 = H >> 8;
    const int r_beg = beg[0];
    const int r_end = s_i32_min(end[0], total_routes);

    // Compute exact deterministic prefix counts up to r_end (O(T*K), tiny <= 1024).
    int peer_cnt[EP_MAX_W];
    #pragma clang loop unroll(disable)
    for (int w = 0; w < EP_MAX_W; ++w) {
      peer_cnt[w] = 0;
    }

    const int scan_lim = (r_beg == 0) ? total_routes : r_end;
    int cur_t = 0;
    int cur_k = 0;
    #pragma clang loop unroll(disable)
    for (int idx = 0; idx < scan_lim; ++idx) {
      const int t = cur_t;
      const int k = cur_k;
      cur_k = cur_k + 1;
      if (cur_k == K) {
        cur_k = 0;
        cur_t = cur_t + 1;
      }
      const int eid = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, t2));
      const int dst = (eid >= 0) ? ep_div_const_epr(eid, experts_per_rank, world_size) : 0;
      const int pos = peer_cnt[dst];
      peer_cnt[dst] = pos + 1;

      if (idx >= r_beg && idx < r_end && pos < cap_rpp) {
        const int local_eid = (eid >= 0) ? (eid - dst * experts_per_rank) : 0;
        // Record exact return slot index for Mode 1 combine.
        s_i32_st_g(gen_addr((int5){k, t, 0, 0, 0}, t7), pos);

        // Write 16-byte route metadata `{local_eid, src_tok, k_slot, f32_bits(x_sc[t])}`.
        const int sc_bits = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
        s_i32_st_g(gen_addr((int5){0, pos, dst, 0, 0}, t5), local_eid);
        s_i32_st_g(gen_addr((int5){1, pos, dst, 0, 0}, t5), t);
        s_i32_st_g(gen_addr((int5){2, pos, dst, 0, 0}, t5), k);
        s_i32_st_g(gen_addr((int5){3, pos, dst, 0, 0}, t5), sc_bits);

        // Copy H-byte FP8 activation row cleanly in 256-byte vector bursts.
        #pragma clang loop unroll(disable)
        for (int c = 0; c < chunks256; ++c) {
          const uchar256 xv = v_u8_ld_tnsr_b((int5){c << 8, t, 0, 0, 0}, t0, 0);
          v_u8_st_tnsr((int5){c << 8, pos, dst, 0, 0}, t4, xv);
        }
      }
    }

    // TPC 0 publishes exact per-peer route counts `send_counts[0..world_size-1]`.
    if (r_beg == 0) {
      #pragma clang loop unroll(disable)
      for (int w = 0; w < world_size; ++w) {
        const int c_clamped = s_i32_min(peer_cnt[w], cap_rpp);
        s_i32_st_g(gen_addr((int5){w, 0, 0, 0, 0}, t6), c_clamped);
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 1: EP Combine Weighted Scatter-Add (`grid = {n_tiles * T, 1, 1}`,
  // flattened 1D across all 24 TPCs for 100% 24/24 occupancy at ALL batch sizes!).
  // ---------------------------------------------------------------------------
  const int n_tiles = H >> 7;
  const int total_work = n_tiles * T;
  const int w_beg = beg[0];
  const int w_end = s_i32_min(end[0], total_work);
  const int add_inplace = flags & 1;

  int cached_t = -1;
  int cached_dst[EP_MAX_K];
  int cached_pos[EP_MAX_K];
  float cached_w[EP_MAX_K];

  // Zero-division decode of starting `(t, nb)` for `w_beg` (`T <= 128` -> <= 128 subtracts, 0 relocs!).
  int cur_t = 0;
  int cur_nb = w_beg;
  #pragma clang loop unroll(disable)
  while (cur_nb >= n_tiles) {
    cur_nb = cur_nb - n_tiles;
    cur_t = cur_t + 1;
  }

  #pragma clang loop unroll(disable)
  for (int wi = w_beg; wi < w_end; ++wi) {
    const int t  = cur_t;
    const int nb = cur_nb;
    cur_nb = cur_nb + 1;
    if (cur_nb == n_tiles) {
      cur_nb = 0;
      cur_t = cur_t + 1;
    }
    const int col = nb << 7;

    if (t != cached_t) {
      cached_t = t;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < K; ++k) {
        const int eid = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, t2));
        cached_dst[k] = (eid >= 0) ? ep_div_const_epr(eid, experts_per_rank, world_size) : -1;
        cached_pos[k] = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, t7));
        cached_w[k]   = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, t3));
      }
    }

    float64 acc_lo = (float64)0.0f;
    float64 acc_hi = (float64)0.0f;
    if (add_inplace != 0) {
      const bfloat128 base_bf = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, t9, 0);
      const float128  base_f  = convert_bfloat128_to_float128(base_bf, SW_LINEAR);
      acc_lo = base_f.v1;
      acc_hi = base_f.v2;
    }

    #pragma clang loop unroll(disable)
    for (int k = 0; k < K; ++k) {
      const int dst = cached_dst[k];
      const int pos = cached_pos[k];
      if (dst < 0 || pos < 0) continue;
      const bfloat128 rv = v_bf16_ld_tnsr_b((int5){col, pos, dst, 0, 0}, t8, 0);
      const float128  rf = convert_bfloat128_to_float128(rv, SW_LINEAR);
      const float64   wv = (float64)cached_w[k];
      acc_lo = v_f32_mac_b(rf.v1, wv, acc_lo, 0);
      acc_hi = v_f32_mac_b(rf.v2, wv, acc_hi, 0);
    }

    const bfloat128 out_v = ep_f32pair_to_bf16(acc_lo, acc_hi);
    v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, t9, out_v);
  }
}
