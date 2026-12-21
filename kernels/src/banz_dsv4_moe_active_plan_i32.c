// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Zero-Host-Sync On-Device Active-Expert MoE Planner for DeepSeek V4.1 Decode.
//
// Compacts routed expert picks for a decode batch (T in [1..32], K_top = 6, E_local = 96 on TP4/EP4
// or 48 on TP8/EP8, strided EP ownership: e_global % world == rank, e_local = e_global / world)
// into dense, strictly ascending active-expert lists entirely inside SLM (__local__, 1,536 B).
// Eliminates host routing syncs and 96-slot idle scans in low-batch Vector-MoE decode: at B=1 on
// TP4, n_act <= 6 (typically 0..3 local experts per rank) instead of scanning all 96 slots.
//
// Ordering & Determinism:
//   - active_e[0 .. n_act-1] is strictly ascending in local expert ID (and therefore global expert
//     ID = world * active_e[ae] + rank), so downstream FP32 reduction over ae = 0..n_act-1 matches
//     model.py / banz_dsv4_moe_combine_f32 ascending-expert accumulation order exactly.
//   - Within each active expert ae, active_tok[0 .. active_cnt[ae]-1, ae] is in ascending token
//     order (0 .. num_tokens-1).
//
// Tensors (7 tensors, dim 0 fastest):
//   0 topk_ids   INT32 [K_top, T]           Router-selected global expert IDs (< 0 or out-of-range skipped)
//   1 topk_w     FP32  [K_top, T]           Router routing weights (<= 0.0f or NaN skipped)
//   2 active_e   INT32 [E_local]            Dense unique active local expert IDs 0..n_act-1, padded -1
//   3 active_cnt INT32 [E_local]            Routed token count per active expert (clamped to MAX_SLOTS), padded 0
//   4 active_tok INT32 [MAX_SLOTS, E_local] Token indices t routed to each (slot, ae), active tail padded -1
//   5 active_w   FP32  [MAX_SLOTS, E_local] FP32 routing weights w for each (slot, ae), active tail padded 0.0f
//   6 meta_out   INT32 [64]                 Broadcasts n_act across lanes 0..63 (extra lanes > 64 zero-padded)
//
// SRFs (5 scalar arguments):
//   0 num_tokens (int)  Active decode tokens T (clamped to topk_ids dim 1)
//   1 top_k      (int)  Router picks per token K_top (1..16, clamped to topk_ids dim 0)
//   2 n_local    (int)  Local expert slots on this rank E_local (1..128; 96 on TP4, 48 on TP8)
//   3 rank       (int)  EP/TP rank in [0, world-1]
//   4 world      (int)  EP/TP world size (>= 1; power-of-2 uses bitmask/shift fast path)
//
// Index Space / Grid Geometry:
//   grid = {1, 1, 1}, box = {1, 1, 1} (single TPC invocation, 1,536 B SLM, 0 B VLM).
//
// Hardware Hygiene:
//   - 0 SFU LUTs, 0 B .rodata, 0 B VLM, < 4 KiB .text, 0 SW_L0CS on stores.
//   - Disjoint store paths: scalar s_*_st_g on active_* tensors, vector v_i32_st_tnsr on meta_out
//     (never mixes scalar and vector stores on the same buffer/cache line).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_dsv4_moe_active_plan_i32.c -o banz_dsv4_moe_active_plan_i32.o

#define AP_MAX_E_LOCAL 384

// 4,608 B static SLM (well within Gaudi 2 16 KiB SLM; 0 B VLM).
static __local__ int g_ap_cnt[AP_MAX_E_LOCAL];
static __local__ int g_ap_e2ae[AP_MAX_E_LOCAL];
static __local__ int g_ap_pos[AP_MAX_E_LOCAL];

static inline int ap_ctz_pow2(int v) {
  int s = 0;
  while (v > 1) {
    v >>= 1;
    ++s;
  }
  return s;
}

static inline void ap_store_meta(tensor meta_out, const int n_act) {
  const int meta_d0 = (int)get_dim_size(meta_out, 0);
  if (meta_d0 <= 0) return;
  const int64 mv = (int64)n_act;
  if (meta_d0 < 64) {
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, meta_out, mv, (char)(meta_d0 - 1), 0, 0);
    return;
  }
  v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, meta_out, mv);
  const int64 zv = (int64)0;
  int off = 64;
  #pragma clang loop unroll(disable)
  for (; off + 64 <= meta_d0; off += 64) {
    v_i32_st_tnsr((int5){off, 0, 0, 0, 0}, meta_out, zv);
  }
  if (off < meta_d0) {
    v_i32_st_tnsr_partial((int5){off, 0, 0, 0, 0}, meta_out, zv, (char)(meta_d0 - off - 1), 0, 0);
  }
}

void main(tensor topk_ids,
          tensor topk_w,
          tensor active_e,
          tensor active_cnt,
          tensor active_tok,
          tensor active_w,
          tensor meta_out,
          int num_tokens,
          int top_k,
          int n_local,
          int rank,
          int world) {
  const int5 lo = get_index_space_offset();
  if (lo[0] != 0 || lo[1] != 0 || lo[2] != 0) return;

  if (world <= 0 || rank < 0 || rank >= world) {
    ap_store_meta(meta_out, 0);
    return;
  }
  if (n_local <= 0 || n_local > AP_MAX_E_LOCAL) {
    ap_store_meta(meta_out, 0);
    return;
  }

  const int cap_e = s_i32_min((int)get_dim_size(active_e, 0), (int)get_dim_size(active_cnt, 0));
  const int cap_tw_e = s_i32_min((int)get_dim_size(active_tok, 1), (int)get_dim_size(active_w, 1));
  const int e_lim = s_i32_min(n_local, s_i32_min(cap_e, cap_tw_e));
  const int max_slots = s_i32_min((int)get_dim_size(active_tok, 0), (int)get_dim_size(active_w, 0));
  if (e_lim <= 0 || max_slots <= 0) {
    ap_store_meta(meta_out, 0);
    return;
  }

  const int k_cap = s_i32_min((int)get_dim_size(topk_ids, 0), (int)get_dim_size(topk_w, 0));
  const int t_cap = s_i32_min((int)get_dim_size(topk_ids, 1), (int)get_dim_size(topk_w, 1));
  const int k_eff = s_i32_min(top_k, k_cap);
  const int t_eff = s_i32_min(num_tokens, t_cap);

  // Pass 0: zero local expert histogram in SLM.
  #pragma clang loop unroll(disable)
  for (int l = 0; l < e_lim; ++l) {
    g_ap_cnt[l] = 0;
  }

  const int pow2_w = ((world & (world - 1)) == 0) ? 1 : 0;
  const int w_mask = world - 1;
  const int w_shift = pow2_w ? ap_ctz_pow2(world) : 0;

  // Pass 1: count local expert picks across active decode tokens (SLM-only histogram).
  // Skip invalid expert IDs (eid < 0 or out of local range) and non-positive / NaN weights
  // (topk_w <= 0.0f) so padded/dummy rows never activate expert 0 or any dummy expert.
  if (k_eff > 0 && t_eff > 0) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < t_eff; ++t) {
      #pragma clang loop unroll(disable)
      for (int k = 0; k < k_eff; ++k) {
        const int5 at = {k, t, 0, 0, 0};
        const int eid = s_i32_ld_g(gen_addr(at, topk_ids));
        if (eid < 0) continue;
        const int rem = pow2_w ? (eid & w_mask) : (eid % world);
        if (rem != rank) continue;
        const int l = pow2_w ? (eid >> w_shift) : (eid / world);
        if (l < 0 || l >= e_lim) continue;
        const unsigned int wu = (unsigned int)s_i32_ld_g(gen_addr(at, topk_w));
        if ((wu - 1u) >= 0x7F800000u) continue;
        g_ap_cnt[l] = g_ap_cnt[l] + 1;
      }
    }
  }

  // Pass 2: compact unique active local experts in strictly ascending local ID order.
  int n_act = 0;
  #pragma clang loop unroll(disable)
  for (int l = 0; l < e_lim; ++l) {
    const int c = g_ap_cnt[l];
    if (c > 0) {
      const int ae = n_act;
      n_act = ae + 1;
      g_ap_e2ae[l] = ae;
      g_ap_pos[ae] = 0;
      const int clamped_c = (c > max_slots) ? max_slots : c;
      const int5 dst = {ae, 0, 0, 0, 0};
      s_i32_st_g(gen_addr(dst, active_e), l);
      s_i32_st_g(gen_addr(dst, active_cnt), clamped_c);
    } else {
      g_ap_e2ae[l] = -1;
    }
  }

  // Pad inactive tail [n_act .. e_lim - 1] cleanly so stale IDs/counts are never observed.
  #pragma clang loop unroll(disable)
  for (int ae = n_act; ae < e_lim; ++ae) {
    const int5 dst = {ae, 0, 0, 0, 0};
    s_i32_st_g(gen_addr(dst, active_e), -1);
    s_i32_st_g(gen_addr(dst, active_cnt), 0);
  }

  // Pass 3: scatter (token, route_weight) into active_tok[slot, ae] and active_w[slot, ae]
  // in ascending token order. (topk_ids and topk_w stay hot in scalar L0D from Pass 1.)
  if (n_act > 0 && k_eff > 0 && t_eff > 0) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < t_eff; ++t) {
      #pragma clang loop unroll(disable)
      for (int k = 0; k < k_eff; ++k) {
        const int5 at = {k, t, 0, 0, 0};
        const int eid = s_i32_ld_g(gen_addr(at, topk_ids));
        if (eid < 0) continue;
        const int rem = pow2_w ? (eid & w_mask) : (eid % world);
        if (rem != rank) continue;
        const int l = pow2_w ? (eid >> w_shift) : (eid / world);
        if (l < 0 || l >= e_lim) continue;
        const unsigned int wu = (unsigned int)s_i32_ld_g(gen_addr(at, topk_w));
        if ((wu - 1u) >= 0x7F800000u) continue;
        const int ae = g_ap_e2ae[l];
        if (ae < 0) continue;
        const int slot = g_ap_pos[ae];
        if (slot < max_slots) {
          g_ap_pos[ae] = slot + 1;
          const int5 dst = {slot, ae, 0, 0, 0};
          s_i32_st_g(gen_addr(dst, active_tok), t);
          s_i32_st_g(gen_addr(dst, active_w), (int)wu);
        }
      }
    }

    // Pad unused slots [g_ap_pos[ae] .. max_slots - 1] of active experts cleanly.
    #pragma clang loop unroll(disable)
    for (int ae = 0; ae < n_act; ++ae) {
      const int used = g_ap_pos[ae];
      #pragma clang loop unroll(disable)
      for (int s = used; s < max_slots; ++s) {
        const int5 dst = {s, ae, 0, 0, 0};
        s_i32_st_g(gen_addr(dst, active_tok), -1);
        s_f32_st_g(gen_addr(dst, active_w), 0.0f);
      }
    }
  }

  // Broadcast n_act across all 64 lanes of meta_out[0..63] (single 256 B vector store).
  ap_store_meta(meta_out, n_act);
}
