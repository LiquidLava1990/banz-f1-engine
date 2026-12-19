// DeepSeek V4.1 indexer list emit: one row's selection (banz_dsv41_idx_select_bf16's bits, summ and meta, written by
// the launch before) into its list in slot order, which is position order.
// Mode 0 (top-k list): every slot above T and the first m slots equal to T become entries entry0, entry0 + 1, ..
//   valued position + voff, where the position of slot s is s, or cand[s / 8, r] * 8 + s % 8 with candidates;
//   positions at or past C (or without a candidate block) give -1, as model.py's -1 past compress_len.
// Mode 1 (candidate blocks): the kept blocks' ids, ascending.
// Every entry after the last one written gets -1 up to L; entries below entry0 and padding rows (position -1) are
// never written.
// Tensors: positions I32 [R], meta I32 [64, R] (m, K, n), bits I32 [W, R], summ I32 [Ws, R], cand I32 [MC, R]
//   (read only by mode 0 with candidates), list I32 [L, R].
// SRFs: mode, ratio, use_cand, entry0, voff. Index space {1, R}: one member per row.
// Refused launches write nothing (meta narrower than 4, entry0 outside 0..L, mode or use_cand not 0 or 1, ratio
//   below 1); a row whose n needs more bits or summ words than the tensors hold, or more candidate entries than MC,
//   keeps no entries (all -1 from entry0).

static __local__ int   g_st[4];   // [0]=next entry, [1]=equal slots left, [2]=vbuf base, [3]=vbuf count
static __local__ int64 g_vbuf;    // 64-int VLM write coalescing buffer (256 B coalesced HBM vector stores)

static inline int emit_ld(tensor t, int a, int row) {
  const int5 c = {a, row, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline void emit_push(int val, int row, int L, tensor list) {
  const int e = g_st[0];
  if (e >= L) return;
  if (g_st[3] == 0 && (e & 63) == 0 && e + 64 <= L) {
    g_st[2] = e;
  }
  if (g_st[2] >= 0) {
    const int idx = g_st[3];
    const uint64 lid = read_lane_id_4b_b();
    g_vbuf = v_i32_sel_eq_u32_b(lid, (unsigned int)idx, (int64)val, g_vbuf);
    const int nidx = idx + 1;
    g_st[0] = e + 1;
    if (nidx == 64) {
      const int5 c = {g_st[2], row, 0, 0, 0};
      v_i32_st_tnsr(c, list, g_vbuf);
      g_st[3] = 0;
      g_st[2] = (e + 1 + 64 <= L) ? (e + 1) : -1;
    } else {
      g_st[3] = nidx;
    }
    return;
  }
  const int5 c = {e, row, 0, 0, 0};
  s_i32_st_g(gen_addr(c, list), val);
  g_st[0] = e + 1;
}

// One 16 slot word: its above bits plus equal bits while the budget lasts, in slot order.
static void emit_word(int word, int slot0, int row, int C, int mode, int use_cand, int voff, tensor cand,
                      tensor list) {
  const int L = (int)get_dim_size(list, 0);
  int take = word & 0xFFFF, eq = (word >> 16) & 0xFFFF;
  while (eq != 0 && g_st[1] > 0) {
    take |= eq & -eq;
    eq &= eq - 1;
    g_st[1] -= 1;
  }
  if (take == 0 || g_st[0] >= L) return;
  int cb0 = -1, cb1 = -1;
  if (!mode && use_cand) {
    if (take & 0xFF) cb0 = emit_ld(cand, slot0 >> 3, row);
    if (take & 0xFF00) cb1 = emit_ld(cand, (slot0 >> 3) + 1, row);
  }
  while (take != 0 && g_st[0] < L) {
    const int i = (int)s_u32_find_first((unsigned int)take, SW_FIND_ONE | SW_LSB);
    take &= take - 1;
    const int s = slot0 + i;
    int val;
    if (mode) {
      val = s >> 3;
    } else {
      int p = s;
      if (use_cand) {
        const int cb = (i < 8) ? cb0 : cb1;
        p = cb < 0 ? -1 : 8 * cb + (s & 7);
      }
      val = (p >= 0 && p < C) ? (p + voff) : -1;
    }
    emit_push(val, row, L, list);
  }
}

// Batch b (slots 1024 b ..): chunk c ascending, then group g; word 8 g + c, flagged in the summary words.
static void emit_batch(int b, int row, int C, int mode, int use_cand, int voff, tensor bits, tensor summ,
                       tensor cand, tensor list) {
  const int sb = 64 * (b >> 4) + (b & 15);
  const int f0 = emit_ld(summ, sb, row), f1 = emit_ld(summ, sb + 16, row);
  const int f2 = emit_ld(summ, sb + 32, row), f3 = emit_ld(summ, sb + 48, row);
  if ((f0 | f1 | f2 | f3) == 0) return;
  for (int c = 0; c < 8; ++c) {
    // Check if any group g=0..7 has chunk c set before looping over g.
    const int m01 = (f0 >> c) & 0x0101;
    const int m23 = (f1 >> c) & 0x0101;
    const int m45 = (f2 >> c) & 0x0101;
    const int m67 = (f3 >> c) & 0x0101;
    if ((m01 | m23 | m45 | m67) == 0) continue;
    for (int g = 0; g < 8; ++g) {
      const int w = 8 * g + c, f = w < 16 ? f0 : w < 32 ? f1 : w < 48 ? f2 : f3;
      if ((f >> (w & 15)) & 1)
        emit_word(emit_ld(bits, 64 * b + w, row), 1024 * b + 128 * c + 16 * g, row, C, mode, use_cand, voff, cand,
                  list);
    }
  }
}

// Whether n slots fit the bitmap, summary and candidate tensors.
static int emit_fits(int n, int mode, int use_cand, tensor bits, tensor summ, tensor cand) {
  const int nbt = (n + 1023) / 1024;
  if (n < 0 || (int)get_dim_size(bits, 0) < 64 * nbt || (int)get_dim_size(summ, 0) < 64 * ((nbt + 15) / 16)) return 0;
  return mode || !use_cand || (int)get_dim_size(cand, 0) >= (n + 7) / 8;
}

static void emit_row(int row, int mode, int ratio, int use_cand, int entry0, int voff, tensor positions, tensor meta,
                     tensor bits, tensor summ, tensor cand, tensor list) {
  const int pos = emit_ld(positions, row, 0);
  if (pos < 0) return;
  const int L = (int)get_dim_size(list, 0);
  const int C = (pos + 1) / ratio, K = emit_ld(meta, 1, row), n = emit_ld(meta, 2, row);
  g_st[0] = entry0;
  g_st[1] = emit_ld(meta, 0, row);
  g_st[2] = ((entry0 & 63) == 0 && entry0 + 64 <= L) ? entry0 : -1;
  g_st[3] = 0;
  if (K > 0 && emit_fits(n, mode, use_cand, bits, summ, cand)) {
    for (int b = 0; b < (n + 1023) / 1024; ++b) emit_batch(b, row, C, mode, use_cand, voff, bits, summ, cand, list);
  }
  const int64 neg1 = -1;
  int e = g_st[0];
  if (g_st[2] >= 0 && g_st[3] > 0) {
    // Pad remaining lanes of the active 64-int vector buffer with -1 and flush as one 256 B vector store.
    const int64 lid = (int64)read_lane_id_4b_b();
    const int64 out_v = v_i32_sel_less_i32_b(lid, g_st[3], g_vbuf, neg1);
    const int5 c = {g_st[2], row, 0, 0, 0};
    v_i32_st_tnsr(c, list, out_v);
    e = g_st[2] + 64;
  }
  while ((e & 63) != 0 && e < L) {
    const int5 c = {e, row, 0, 0, 0};
    s_i32_st_g(gen_addr(c, list), -1);
    ++e;
  }
  while (e + 64 <= L) {
    const int5 c = {e, row, 0, 0, 0};
    v_i32_st_tnsr(c, list, neg1);
    e += 64;
  }
  for (; e < L; ++e) {
    const int5 c = {e, row, 0, 0, 0};
    s_i32_st_g(gen_addr(c, list), -1);
  }
}

void main(tensor positions, tensor meta, tensor bits, tensor summ, tensor cand, tensor list, int mode, int ratio,
          int use_cand, int entry0, int voff) {
  if ((int)get_dim_size(meta, 0) < 4 || entry0 < 0 || entry0 > (int)get_dim_size(list, 0) || ratio < 1) return;
  if ((mode != 0 && mode != 1) || (use_cand != 0 && use_cand != 1)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  for (int row = off[1]; row < off[1] + size[1]; ++row)
    emit_row(row, mode, ratio, use_cand, entry0, voff, positions, meta, bits, summ, cand, list);
}
