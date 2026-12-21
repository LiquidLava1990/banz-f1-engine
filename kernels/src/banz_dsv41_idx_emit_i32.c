// DeepSeek V4.1 indexer list emit: one row's selection (banz_dsv41_idx_select_bf16's bits, summ and meta, written by
// the launch before) into its list in slot order, which is position order.
// Mode 0 (top-k list): every slot above T and the first m slots equal to T become entries entry0, entry0 + 1, ..
//   valued position + voff, where the position of slot s is s, or cand[s / 8, r] * 8 + s % 8 with candidates;
//   positions at or past C (or without a candidate block) give -1, as model.py's -1 past compress_len.
// Mode 1 (candidate blocks): the kept blocks' ids, ascending.
// Every entry after the last one written gets -1 up to L; entries below entry0 and padding rows (position -1) are
// never written.
// Implementation: 64-slot parallel vector bitmask expansion + 4-stage intra-dual-group VPU prefix-sum left-pack
//   network + single-shuffle wrap-around ring append into 64-lane coalesced 256B vector stores (zero scalar bit
//   extraction loop, zero scalar cand loads, zero scalar global stores to list, zero SFU LUTs, 0 B .rodata,
//   0 B VLM/SLM, 0 SW_L0CS on stores or sub-256B loads).
// Tensors: positions I32 [R], meta I32 [64, R] (m, K, n, cnt), bits I32 [W, R], summ I32 [Ws, R], cand I32 [MC, R]
//   (read only by mode 0 with candidates), list I32 [L, R].
// SRFs: mode, ratio, use_cand, entry0, voff. Index space {1, R}: one member per row.
// Refused launches write nothing (meta narrower than 4, entry0 outside 0..L, mode or use_cand not 0 or 1, ratio
//   below 1); a row whose n needs more bits or summ words than the tensors hold, or more candidate entries than MC,
//   keeps no entries (all -1 from entry0).

static inline int emit_ld(tensor t, int a, int row) {
  const int5 c = {a, row, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline void emit_prefetch(tensor t, int a, int row) {
#ifdef __TPC__
  const int5 c = {a, row, 0, 0, 0};
  prefetch(gen_addr(c, t), 0);
#else
  (void)t;
  (void)a;
  (void)row;
#endif
}

static inline int emit_popcnt16(unsigned int x) {
#ifdef __TPC__
  return (int)s_u32_popcnt(x, SW_COUNT_ONES);
#else
  int c = 0;
  while (x != 0u) {
    x &= x - 1u;
    ++c;
  }
  return c;
#endif
}

// Build an intra-dual-group 32-bit shuffle mask mapping each lane k in [0..15] to target lane t(k) in [0..15].
static inline uchar256 emit_dg_shuf_mask(uint64 tgt_lane) {
  const uint64 sel = 0x80u | ((tgt_lane & 8u) << 2u) | (tgt_lane & 7u);
  return (uchar256)(sel * 0x01010101u);
}

// Whether n slots fit the bitmap, summary and candidate tensors.
static inline int emit_fits(int n, int mode, int use_cand, tensor bits, tensor summ, tensor cand) {
  const int nbt = (n + 1023) / 1024;
  if (n < 0 || (int)get_dim_size(bits, 0) < 64 * nbt || (int)get_dim_size(summ, 0) < 64 * ((nbt + 15) / 16)) return 0;
  return mode || !use_cand || (int)get_dim_size(cand, 0) >= (n + 7) / 8;
}

// Fill list[e .. L - 1, row] with -1 using 100% vector stores (each partial store stays inside one 256B line).
static inline void emit_fill_neg1(int e, int L, int row, tensor list) {
  if (e >= L) return;
  const int64 neg1 = -1;
  const int head_off = e & 63;
  if (head_off != 0) {
    int cnt = 64 - head_off;
    if (e + cnt > L) cnt = L - e;
    v_i32_st_tnsr_partial((int5){e, row, 0, 0, 0}, list, neg1, (char)(cnt - 1), 0, 0);
    e += cnt;
  }
  while (e + 256 <= L) {
    v_i32_st_tnsr((int5){e, row, 0, 0, 0}, list, neg1);
    v_i32_st_tnsr((int5){e + 64, row, 0, 0, 0}, list, neg1);
    v_i32_st_tnsr((int5){e + 128, row, 0, 0, 0}, list, neg1);
    v_i32_st_tnsr((int5){e + 192, row, 0, 0, 0}, list, neg1);
    e += 256;
  }
  while (e + 64 <= L) {
    v_i32_st_tnsr((int5){e, row, 0, 0, 0}, list, neg1);
    e += 64;
  }
  if (e < L) {
    v_i32_st_tnsr_partial((int5){e, row, 0, 0, 0}, list, neg1, (char)((L - e) - 1), 0, 0);
  }
}

// Vectorized contiguous fast path when mode == 0, use_cand == 0, and every slot [0..n-1] is selected:
// emits [voff .. voff + min(n, L - entry0) - 1] followed by -1 up to L via pure vector stores.
static inline void emit_contiguous(int row, int n, int entry0, int voff, int L, int64 lid, tensor list) {
  const int64 neg1 = -1;
  int e = entry0;
  int val = voff;
  const int end_emit = (entry0 + n < L) ? (entry0 + n) : L;
  const int head_off = e & 63;
  if (head_off != 0 && e < end_emit) {
    int cnt = 64 - head_off;
    if (e + cnt > end_emit) cnt = end_emit - e;
    v_i32_st_tnsr_partial((int5){e, row, 0, 0, 0}, list, lid + val, (char)(cnt - 1), 0, 0);
    e += cnt;
    val += cnt;
  }
  while (e + 256 <= end_emit) {
    v_i32_st_tnsr((int5){e, row, 0, 0, 0}, list, lid + val);
    v_i32_st_tnsr((int5){e + 64, row, 0, 0, 0}, list, lid + (val + 64));
    v_i32_st_tnsr((int5){e + 128, row, 0, 0, 0}, list, lid + (val + 128));
    v_i32_st_tnsr((int5){e + 192, row, 0, 0, 0}, list, lid + (val + 192));
    e += 256;
    val += 256;
  }
  while (e + 64 <= end_emit) {
    v_i32_st_tnsr((int5){e, row, 0, 0, 0}, list, lid + val);
    e += 64;
    val += 64;
  }
  if (e < end_emit) {
    const int rem = end_emit - e;
    if ((e & 63) == 0 && e + 64 <= L) {
      v_i32_st_tnsr((int5){e, row, 0, 0, 0}, list, v_i32_sel_less_i32_b(lid, (int64)rem, lid + val, neg1));
      e += 64;
    } else {
      v_i32_st_tnsr_partial((int5){e, row, 0, 0, 0}, list, lid + val, (char)(rem - 1), 0, 0);
      e += rem;
    }
  }
  emit_fill_neg1(e, L, row, list);
}

// Store vbuf[lo .. hi - 1] to list[vbase + lo .. vbase + hi - 1, row] without touching elements outside [lo, hi).
// Precondition: (vbase & 63) == 0, 0 <= lo < hi <= 64. Every store stays strictly inside one 256B cacheline.
static void emit_store_slice(tensor list, int row, int vbase, int lo, int hi, int64 vbuf, uint64 dg_lane) {
  if (lo == 0) {
    if (hi == 64) {
      v_i32_st_tnsr((int5){vbase, row, 0, 0, 0}, list, vbuf);
    } else {
      v_i32_st_tnsr_partial((int5){vbase, row, 0, 0, 0}, list, vbuf, (char)(hi - 1), 0, 0);
    }
    return;
  }
  // Rare unaligned entry0 head slice: split across at most 4 dual groups so each partial store uses offset 0.
  #pragma clang loop unroll(disable)
  for (int dg = 0; dg < 4; ++dg) {
    const int d0 = dg << 4;
    const int a = (lo > d0) ? (lo - d0) : 0;
    const int b = (hi < d0 + 16) ? (hi - d0) : 16;
    if (a >= b) continue;
    int64 tmp = vbuf;
    if (dg == 1) {
      tmp = v_i32_mov_dual_group_all_b(vbuf, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 0, 0, 0), vbuf);
    } else if (dg == 2) {
      tmp = v_i32_mov_dual_group_all_b(vbuf, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 0, 0, 0), vbuf);
    } else if (dg == 3) {
      tmp = v_i32_mov_dual_group_all_b(vbuf, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 0, 0, 0), vbuf);
    }
    if (a > 0) {
      const uchar256 sh_idx = emit_dg_shuf_mask((dg_lane + (unsigned int)a) & 15u);
      tmp = v_i32_shuffle_b(tmp, sh_idx, 0, tmp);
    }
    v_i32_st_tnsr_partial((int5){vbase + d0 + a, row, 0, 0, 0}, list, tmp, (char)((b - a) - 1), 0, 0);
  }
}

typedef struct {
  unsigned int take;
  int eq_left;
} EmitWordRes;

// Resolve one 16-slot bitmap word into its exact selected 16-bit mask, consuming up to eq_left equal bits.
static inline EmitWordRes emit_resolve_word(int word, int eq_left) {
  unsigned int take = (unsigned int)(word & 0xFFFF);
  unsigned int eq = (unsigned int)((word >> 16) & 0xFFFF);
  if (eq != 0u && eq_left > 0) {
    const int pop = emit_popcnt16(eq);
    if (pop <= eq_left) {
      take |= eq;
      eq_left -= pop;
    } else {
      while (eq_left > 0) {
        take |= eq & (0u - eq);
        eq &= eq - 1u;
        --eq_left;
      }
    }
  }
  EmitWordRes r;
  r.take = take;
  r.eq_left = eq_left;
  return r;
}

// 4-stage intra-dual-group VPU left-pack: compacts active lanes inside each 16-lane dual group independently
// into lanes [0..t_dg-1] of that dual group (16-bit SWAR exclusive prefix sum + 4-stage bit-routed left-pack).
static inline int64 emit_pack_4dg(int64 val, unsigned int m0, unsigned int m1, unsigned int m2, unsigned int m3,
                                  uint64 dg_id, uint64 bit_in_dg, uint64 below_mask, int64 dg_lane_i,
                                  uchar256 m_shl1, uchar256 m_shl2, uchar256 m_shl4, uchar256 m_shl8) {
  const uint64 mv01 = v_u32_sel_eq_u32_b(dg_id, 0u, (uint64)m0, (uint64)m1);
  const uint64 mv23 = v_u32_sel_eq_u32_b(dg_id, 2u, (uint64)m2, (uint64)m3);
  const uint64 mv = v_u32_sel_less_u32_b(dg_id, 2u, mv01, mv23);

  // Exact 16-bit SWAR exclusive prefix sum dst[k] = popcnt(mv & ((1 << k) - 1)) in [0..15] (0 shuffles!).
  uint64 x = mv & below_mask;
  x = x - ((x >> 1u) & 0x5555u);
  x = (x & 0x3333u) + ((x >> 2u) & 0x3333u);
  x = (x + (x >> 4u)) & 0x0F0Fu;
  const int64 dst = (int64)((x + (x >> 8u)) & 0x1Fu);
  int64 sh = v_i32_sel_neq_u32_b(mv & bit_in_dg, 0u, dg_lane_i - dst, (int64)0);

  // 4-stage bit-routed monotone compaction (d = 1, 2, 4, 8): collision-free within every 16-lane dual group.
  int64 vr = v_i32_shuffle_b(val, m_shl1, 0, (int64)0);
  int64 sr = v_i32_shuffle_b(sh, m_shl1, 0, (int64)0);
  uint64 tk = (uint64)sr & 1u;
  val = v_i32_sel_neq_u32_b(tk, 0u, vr, val);
  sh = v_i32_sel_neq_u32_b(tk, 0u, sr, sh);

  vr = v_i32_shuffle_b(val, m_shl2, 0, (int64)0);
  sr = v_i32_shuffle_b(sh, m_shl2, 0, (int64)0);
  tk = (uint64)sr & 2u;
  val = v_i32_sel_neq_u32_b(tk, 0u, vr, val);
  sh = v_i32_sel_neq_u32_b(tk, 0u, sr, sh);

  vr = v_i32_shuffle_b(val, m_shl4, 0, (int64)0);
  sr = v_i32_shuffle_b(sh, m_shl4, 0, (int64)0);
  tk = (uint64)sr & 4u;
  val = v_i32_sel_neq_u32_b(tk, 0u, vr, val);
  sh = v_i32_sel_neq_u32_b(tk, 0u, sr, sh);

  vr = v_i32_shuffle_b(val, m_shl8, 0, (int64)0);
  sr = v_i32_shuffle_b(sh, m_shl8, 0, (int64)0);
  tk = (uint64)sr & 8u;
  return v_i32_sel_neq_u32_b(tk, 0u, vr, val);
}

// Append T_CNT compacted elements from dual group SRC_DG of PACKED into the 64-lane ring buffer vbuf,
// flushing 256B-aligned full vectors via v_i32_st_tnsr (single-shuffle wrap-around handles overflow with 0 extra ops).
#define EMIT_APPEND_DG(PACKED, SRC_DG, T_CNT)                                                                       \
  do {                                                                                                              \
    if ((T_CNT) > 0 && e < L) {                                                                                     \
      int _t = (T_CNT);                                                                                             \
      if (e + _t > L) _t = L - e;                                                                                   \
      const int64 _vrep = v_i32_mov_dual_group_all_b((PACKED), 0xFFFFFFFFu, (SRC_DG), (SRC_DG), (SRC_DG), (SRC_DG), \
                                                     MkWrA(3, 3, 3, 3), 0);                                         \
      const uchar256 _shi = emit_dg_shuf_mask((dg_lane - (unsigned int)(vlen & 15)) & 15u);                         \
      const int64 _vrot = v_i32_shuffle_b(_vrep, _shi, 0, _vrep);                                                   \
      const int _nlen = vlen + _t;                                                                                  \
      if (_nlen < 64) {                                                                                             \
        vbuf = v_i32_sel_less_u32_b((uint64)(lid - vlen), (uint64)(unsigned int)_t, _vrot, vbuf);                   \
        vlen = _nlen;                                                                                               \
      } else {                                                                                                      \
        vbuf = v_i32_sel_geq_i32_b(lid, (int64)vlen, _vrot, vbuf);                                                  \
        if (skip_head == 0) {                                                                                       \
          v_i32_st_tnsr((int5){vbase, row, 0, 0, 0}, list, vbuf);                                                   \
        } else {                                                                                                    \
          emit_store_slice(list, row, vbase, skip_head, 64, vbuf, dg_lane);                                         \
          skip_head = 0;                                                                                            \
        }                                                                                                           \
        vbase += 64;                                                                                                \
        vbuf = _vrot;                                                                                               \
        vlen = _nlen - 64;                                                                                          \
      }                                                                                                             \
      e += _t;                                                                                                      \
    }                                                                                                               \
  } while (0)

static void emit_row(int row, int mode, int ratio, int use_cand, int entry0, int voff, int L, int64 lid,
                     uint64 dg_id, uint64 dg_lane, int64 dg_lane_i, uint64 bit_in_dg, uint64 below_mask,
                     uchar256 m_cand_bcast, uchar256 m_shl1, uchar256 m_shl2, uchar256 m_shl4, uchar256 m_shl8,
                     tensor positions, tensor meta, tensor bits, tensor summ, tensor cand, tensor list) {
  const int pos = emit_ld(positions, row, 0);
  if (pos < 0) return;
  const int C = (pos + 1) / ratio;
  const int m = emit_ld(meta, 0, row);
  const int K = emit_ld(meta, 1, row);
  const int n = emit_ld(meta, 2, row);
  const int cnt = emit_ld(meta, 3, row);

  if (!(K > 0 && emit_fits(n, mode, use_cand, bits, summ, cand))) {
    emit_fill_neg1(entry0, L, row, list);
    return;
  }

  // Contiguous fast path: when all slots [0..n-1] fit (e.g., C <= topk), skip the entire bitmap scan.
  if (mode == 0 && use_cand == 0 && K == n && n <= C && m >= 0 && cnt >= 0 && (m + cnt) == n) {
    emit_contiguous(row, n, entry0, voff, L, lid, list);
    return;
  }

  const int nbt = (n + 1023) / 1024;
  const int ncand = (n + 7) / 8;
  emit_prefetch(summ, 0, row);
  emit_prefetch(bits, 0, row);
  if (nbt > 1) emit_prefetch(bits, 64, row);
  if (!mode && use_cand && ncand > 0) emit_prefetch(cand, 0, row);

  int e = entry0;
  int eq_left = m;
  int vbase = entry0 & ~63;
  int vlen = entry0 & 63;
  int skip_head = vlen;
  int64 vbuf = -1;

  for (int b = 0; b < nbt && e < L; ++b) {
    if (b + 2 < nbt) emit_prefetch(bits, 64 * (b + 2), row);
    if ((b & 15) == 0 && b + 16 < nbt) emit_prefetch(summ, 64 * ((b >> 4) + 1), row);
    if (!mode && use_cand) {
      if (128 * b + 64 < ncand) emit_prefetch(cand, 128 * b + 64, row);
      if (128 * (b + 1) < ncand) emit_prefetch(cand, 128 * (b + 1), row);
    }

    const int sb = 64 * (b >> 4) + (b & 15);
    const int f0 = emit_ld(summ, sb, row);
    const int f1 = emit_ld(summ, sb + 16, row);
    const int f2 = emit_ld(summ, sb + 32, row);
    const int f3 = emit_ld(summ, sb + 48, row);
    const int any_f = f0 | f1 | f2 | f3;
    if (any_f == 0) continue;

    unsigned int cmask = (unsigned int)((any_f | (any_f >> 8)) & 0xFF);
    while (cmask != 0u && e < L) {
      const int c = (int)s_u32_find_first(cmask, SW_FIND_ONE | SW_LSB);
      cmask &= cmask - 1u;
      const unsigned int gmask =
          ((unsigned int)((f0 >> c) & 1)) |
          ((unsigned int)(((f0 >> (c + 8)) & 1) << 1)) |
          ((unsigned int)(((f1 >> c) & 1) << 2)) |
          ((unsigned int)(((f1 >> (c + 8)) & 1) << 3)) |
          ((unsigned int)(((f2 >> c) & 1) << 4)) |
          ((unsigned int)(((f2 >> (c + 8)) & 1) << 5)) |
          ((unsigned int)(((f3 >> c) & 1) << 6)) |
          ((unsigned int)(((f3 >> (c + 8)) & 1) << 7));
      const int c_slot0 = (b << 10) + (c << 7);
      const int b_base = (b << 6) + c;

      // Process chunk c (128 slots) as two 64-slot halves (g = 0..3 and g = 4..7).
      for (int h = 0; h < 2 && e < L; ++h) {
        const unsigned int hmask = (gmask >> (h << 2)) & 0xFu;
        if (hmask == 0u) continue;
        const int g_base = h << 2;
        const int w_base = b_base + (g_base << 3);

        unsigned int m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        if (hmask & 1u) {
          const EmitWordRes r = emit_resolve_word(emit_ld(bits, w_base, row), eq_left);
          m0 = r.take;
          eq_left = r.eq_left;
        }
        if (hmask & 2u) {
          const EmitWordRes r = emit_resolve_word(emit_ld(bits, w_base + 8, row), eq_left);
          m1 = r.take;
          eq_left = r.eq_left;
        }
        if (hmask & 4u) {
          const EmitWordRes r = emit_resolve_word(emit_ld(bits, w_base + 16, row), eq_left);
          m2 = r.take;
          eq_left = r.eq_left;
        }
        if (hmask & 8u) {
          const EmitWordRes r = emit_resolve_word(emit_ld(bits, w_base + 24, row), eq_left);
          m3 = r.take;
          eq_left = r.eq_left;
        }
        if ((m0 | m1 | m2 | m3) == 0u) continue;

        const int slot0_64 = c_slot0 + (h << 6);

        // Build 64-lane output values for slots [slot0_64 .. slot0_64 + 63].
        int64 val;
        if (mode) {
          val = (lid + slot0_64) >> 3;
        } else if (!use_cand) {
          const int64 p = lid + slot0_64;
          val = v_i32_sel_less_i32_b(p, (int64)C, p + voff, (int64)-1);
        } else {
          const int cb_idx = slot0_64 >> 3;
          int64 cb_raw = -1;
          if (cb_idx < ncand) {
            int vc = ncand - cb_idx;
            if (vc > 8) vc = 8;
            cb_raw = v_i32_ld_tnsr_partial_b((int5){cb_idx, row, 0, 0, 0}, cand, (char)(vc - 1), 0);
            if (vc < 8) {
              cb_raw = v_i32_sel_less_i32_b(lid, (int64)vc, cb_raw, (int64)-1);
            }
          }
          const int64 cb_rep = v_i32_mov_dual_group_all_b(cb_raw, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
          const int64 cb64 = v_i32_shuffle_b(cb_rep, m_cand_bcast, 0, cb_rep);
          const int64 pos64 = (cb64 << 3) + (lid & 7);
          val = v_i32_sel_less_i32_b(pos64, (int64)C, pos64 + voff, (int64)-1);
          val = v_i32_sel_less_i32_b(cb64, (int64)0, (int64)-1, val);
        }

        // Full-64 dense bypass: when all 64 slots are selected and ring buffer is aligned & empty, store directly.
        if ((m0 & m1 & m2 & m3) == 0xFFFFu && vlen == 0 && skip_head == 0 && e + 64 <= L) {
          v_i32_st_tnsr((int5){vbase, row, 0, 0, 0}, list, val);
          vbase += 64;
          e += 64;
          continue;
        }

        const int t0 = emit_popcnt16(m0);
        const int t1 = emit_popcnt16(m1);
        const int t2 = emit_popcnt16(m2);
        const int t3 = emit_popcnt16(m3);

        const int64 packed = emit_pack_4dg(val, m0, m1, m2, m3, dg_id, bit_in_dg, below_mask, dg_lane_i, m_shl1,
                                           m_shl2, m_shl4, m_shl8);

        EMIT_APPEND_DG(packed, 0, t0);
        EMIT_APPEND_DG(packed, 1, t1);
        EMIT_APPEND_DG(packed, 2, t2);
        EMIT_APPEND_DG(packed, 3, t3);
      }
    }
  }

  // Flush any remaining buffered elements in vbuf and pad [e .. L - 1] with -1.
  if (vlen > skip_head) {
    if (skip_head == 0 && vbase + 64 <= L) {
      const int64 out_v = v_i32_sel_less_i32_b(lid, (int64)vlen, vbuf, (int64)-1);
      v_i32_st_tnsr((int5){vbase, row, 0, 0, 0}, list, out_v);
      e = vbase + 64;
    } else {
      emit_store_slice(list, row, vbase, skip_head, vlen, vbuf, dg_lane);
    }
  }
  emit_fill_neg1(e, L, row, list);
}

void main(tensor positions, tensor meta, tensor bits, tensor summ, tensor cand, tensor list, int mode, int ratio,
          int use_cand, int entry0, int voff) {
  const int L = (int)get_dim_size(list, 0);
  if ((int)get_dim_size(meta, 0) < 4 || entry0 < 0 || entry0 > L || ratio < 1) return;
  if ((mode != 0 && mode != 1) || (use_cand != 0 && use_cand != 1)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int r_end = off[1] + size[1];

  // Precompute lane indices and intra-DG shuffle masks once outside the row loop.
  const uint64 lid_u = read_lane_id_4b_b();
  const int64 lid = (int64)lid_u;
  const uint64 dg_id = lid_u >> 4u;
  const uint64 dg_lane = lid_u & 15u;
  const int64 dg_lane_i = (int64)dg_lane;
  const uint64 bit_in_dg = (uint64)1u << dg_lane;
  const uint64 below_mask = bit_in_dg - 1u;
  const uchar256 m_cand_bcast = (uchar256)((0x80u | (lid_u >> 3u)) * 0x01010101u);

  const uchar256 m_shl1 = emit_dg_shuf_mask((dg_lane + 1u) & 15u);
  const uchar256 m_shl2 = emit_dg_shuf_mask((dg_lane + 2u) & 15u);
  const uchar256 m_shl4 = emit_dg_shuf_mask((dg_lane + 4u) & 15u);
  const uchar256 m_shl8 = emit_dg_shuf_mask((dg_lane + 8u) & 15u);

  for (int row = off[1]; row < r_end; ++row) {
    if (row + 1 < r_end) {
      emit_prefetch(meta, 0, row + 1);
    }
    emit_row(row, mode, ratio, use_cand, entry0, voff, L, lid, dg_id, dg_lane, dg_lane_i, bit_in_dg, below_mask,
             m_cand_bcast, m_shl1, m_shl2, m_shl4, m_shl8, positions, meta, bits, summ, cand, list);
  }
}
