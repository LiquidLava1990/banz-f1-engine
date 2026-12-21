// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: On-device CompactMoE routing for DeepSeek-V4.1 large-row prefill chunks.
// Eliminates 39x/chunk host sync_after("moe_route") drains, 96 KiB D2H, CPU histogram, and 144 KiB H2D.
//
// Two 100% cache-line-disjoint 16-TPC modes (zero cross-core 256B line sharing, zero atomics, 0-ULP exact):
//   Mode 0 (grid={16,1,1}, box={1,1,1}):
//     Core c owns experts [l_beg .. l_end), per_e = ceil(n_local / 16) <= 8 (6 for n_local=96).
//     Pre-fills bkt_tok[0..m_exp-1, l] = -1 and route_w[0..m_exp-1, l] = 0.0f (512B/expert = 2x 256B lines).
//     Scans rows in 16 tiles of row_tile = rows/16 (128 rows for rows=2048):
//       Before tile rt, records running count cnt[idx] into tile_hist[rt * 8 + idx, c] (512B/core disjoint).
//       For active rows (positions[tok] >= 0) whose topk_ids[k, tok] belongs to (rank, l in [l_beg, l_end)):
//         p = cnt[idx]++; if (p < m_exp) { bkt_tok[p, l] = tok; route_w[p, l] = topk_w[k, tok]; }
//     Writes final per-expert counts into counts_pad[idx, c] (256B/core disjoint).
//   Mode 1 (grid={16,1,1}, box={1,1,1}, kWaitTpc after Mode 0):
//     Core rt owns row tile [rt * row_tile .. (rt + 1) * row_tile) (128*6*4 = 3072B = 12x 256B lines disjoint).
//     Loads starting expert offsets from tile_hist[rt * 8 + idx, c] into SLM g_off[0..n_local-1].
//     Writes exact slot_row[k, tok] = (p < m_exp ? l * m_exp + p : -1) for active owned pairs, else -1.
//
// Tensors (dim 0 fastest):
//   0 topk_ids   I32 [top_k, rows]
//   1 topk_w     F32 [top_k, rows]
//   2 positions  I32 [rows, 1]
//   3 bkt_tok    I32 [m_exp, n_local]
//   4 route_w    F32 [m_exp, n_local]
//   5 slot_row   I32 [top_k, rows]
//   6 tile_hist  I32 [128, 16]    (backed by lp.ovf_tok_va, 8 KiB <= 48 KiB)
//   7 counts_pad I32 [64, 16]     (backed by lp.ovf_w_va,   4 KiB <= 48 KiB)
//
// SRFs: mode, rows, top_k, n_local, m_exp, rank, world

static inline int cr_ctz_pow2(int v) {
  int s = 0;
  while (v > 1) { v >>= 1; ++s; }
  return s;
}

__local__ int g_cr_off[128];

void main(tensor topk_ids,
          tensor topk_w,
          tensor positions,
          tensor bkt_tok,
          tensor route_w,
          tensor slot_row,
          tensor tile_hist,
          tensor counts_pad,
          int mode,
          int rows,
          int top_k,
          int n_local,
          int m_exp,
          int rank,
          int world) {
  const int5 beg = get_index_space_offset();
  const int core = beg[0];
  if (core < 0 || core >= 16 || rows <= 0 || top_k <= 0 || n_local <= 0 || n_local > 128 || m_exp <= 0 || world <= 0) {
    return;
  }

  const int per_e = (n_local + 15) >> 4;
  if (per_e <= 0 || per_e > 8) return;
  const int row_tile = rows >> 4;
  if ((row_tile << 4) != rows) return;

  const int pow2_w  = ((world & (world - 1)) == 0);
  const int w_mask  = world - 1;
  const int w_shift = pow2_w ? cr_ctz_pow2(world) : 0;

  if (mode == 0) {
    const int l_beg = core * per_e;
    int l_end = l_beg + per_e;
    if (l_end > n_local) l_end = n_local;
    const int my_e = (l_end > l_beg) ? (l_end - l_beg) : 0;

    for (int idx = 0; idx < my_e; ++idx) {
      g_cr_off[idx] = 0;
    }

    for (int rt = 0; rt < 16; ++rt) {
      // Publish starting counts for row tile rt into this core's disjoint 512B row of tile_hist.
      const int hbase = rt << 3;
      for (int idx = 0; idx < my_e; ++idx) {
        s_i32_st_g(gen_addr((int5){hbase + idx, core, 0, 0, 0}, tile_hist), g_cr_off[idx]);
      }
      if (my_e == 0) continue;

      const int t0 = rt * row_tile;
      const int t1 = t0 + row_tile;
      #pragma clang loop unroll(disable)
      for (int tok = t0; tok < t1; ++tok) {
        const int pos = s_i32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < top_k; ++k) {
          const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
          if (eid < 0) continue;
          const int rem = pow2_w ? (eid & w_mask) : (eid % world);
          if (rem != rank) continue;
          const int l = pow2_w ? (eid >> w_shift) : (eid / world);
          if (l >= l_beg && l < l_end) {
            const int idx = l - l_beg;
            const int p = g_cr_off[idx];
            g_cr_off[idx] = p + 1;
            if (p < m_exp) {
              const float w = s_f32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_w));
              s_i32_st_g(gen_addr((int5){p, l, 0, 0, 0}, bkt_tok), tok);
              s_f32_st_g(gen_addr((int5){p, l, 0, 0, 0}, route_w), w);
            }
          }
        }
      }
    }

    // Zero/pad remaining unused bucket slots using the same scalar store path (avoids VPU/scalar L0 coherence mix).
    for (int idx = 0; idx < my_e; ++idx) {
      const int l = l_beg + idx;
      const int filled = g_cr_off[idx];
      #pragma clang loop unroll(disable)
      for (int p = filled; p < m_exp; ++p) {
        s_i32_st_g(gen_addr((int5){p, l, 0, 0, 0}, bkt_tok), -1);
        s_f32_st_g(gen_addr((int5){p, l, 0, 0, 0}, route_w), 0.0f);
      }
      s_i32_st_g(gen_addr((int5){idx, core, 0, 0, 0}, counts_pad), filled);
    }
    return;
  }

  // Mode 1: core = rt (row tile 0..15). Writes disjoint 3072B slice of slot_row.
  const int rt = core;
  const int hbase = rt << 3;
  for (int c = 0; c < 16; ++c) {
    const int l_beg = c * per_e;
    for (int idx = 0; idx < per_e; ++idx) {
      const int l = l_beg + idx;
      if (l < n_local) {
        g_cr_off[l] = s_i32_ld_g(gen_addr((int5){hbase + idx, c, 0, 0, 0}, tile_hist));
      }
    }
  }

  const int t0 = rt * row_tile;
  const int t1 = t0 + row_tile;
  #pragma clang loop unroll(disable)
  for (int tok = t0; tok < t1; ++tok) {
    const int pos = s_i32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, positions));
    if (pos < 0) {
      for (int k = 0; k < top_k; ++k) {
        s_i32_st_g(gen_addr((int5){k, tok, 0, 0, 0}, slot_row), -1);
      }
      continue;
    }
    #pragma clang loop unroll(disable)
    for (int k = 0; k < top_k; ++k) {
      const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
      int sr = -1;
      if (eid >= 0) {
        const int rem = pow2_w ? (eid & w_mask) : (eid % world);
        if (rem == rank) {
          const int l = pow2_w ? (eid >> w_shift) : (eid / world);
          if (l >= 0 && l < n_local) {
            const int p = g_cr_off[l];
            g_cr_off[l] = p + 1;
            if (p < m_exp) {
              sr = l * m_exp + p;
            }
          }
        }
      }
      s_i32_st_g(gen_addr((int5){k, tok, 0, 0, 0}, slot_row), sr);
    }
  }
}
