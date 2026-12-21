// DeepSeek V4.1 indexer selection of one row's reduced scores (model.py Indexer.forward top-k, and
// select_candidate_blocks on the candidate source layer) into slot bitmaps for banz_dsv41_idx_emit_i32.
// Mode 0 (top-k list): the items are the row's slots s < n, valued scores[s, r]; K = min(topk, C).
// Mode 1 (candidate blocks): the items are the blocks j of 8 slots below ceil(C / 8), valued the max of their slots
//   (NaN when a slot is NaN, slots from C on are -inf), the last block pinned to +inf; K = min(topk, blocks). A
//   selected block is kept when its value is above -inf (model.py drops NaN and -inf picks).
// Order (CUDA's topk as P2's cuda_order_topk models it): NaN above +inf, then value descending with -0 equal to +0,
//   the lowest slot first on ties. Selected: the items ordered above T (the K-th item) and the first m items equal
//   to T.
// Implementation: 128-wide pure-integer uint16 monotonic order-key mapping (-inf -> 0x0000, +/-0 -> 0x7F80,
//   +inf -> 0xFF00, NaN -> 0xFFFF) cached in VLM, 4x-unrolled 16-step binary radix threshold search (2 VLIW bundles
//   per 128-slot chunk, 1 butterfly reduction per step, exact above-T count tracked directly), and combined 32-bit
//   (above | equal<<16) integer bitmap emission. Mode 1 packs 8 chunks (128 blocks) per VLM vector (8x fewer radix
//   vectors). Zero FP32 conversions, zero SFU LUTs, 0 B .rodata, 0 VLM spills in inner loops.
// Reach: C = (pos + 1) / ratio; mode 0 n = C, or 8 * min(ceil(C / 8), mc) with candidates; mode 1 n = C.
// Outputs: bits I32 [W, R], W >= 64 * ceil(S / 1024): word 64 b + 8 g + c covers slots 1024 b + 128 c + 16 g + i,
//   bit i when the slot is above T, bit 16 + i when it is equal to T and may be taken (mode 1 marks a block at its
//   first slot); summ I32 [Ws, R], Ws >= 64 * ceil(S / 16384): bit L % 16 of word 64 (b / 16) + 16 (L / 16) + b % 16
//   is set when word L of batch b is not zero; meta I32 [64, R]: m, K, n, the count above T. Words past n are
//   not written.
// Tensors: scores BF16 [S, R], positions I32 [R] (-1: padding row, untouched), bits, summ, meta.
// SRFs: mode, ratio, use_cand, topk, mc. Index space {1, R}: one member per row.
// Refused launches write nothing (S not a multiple of 128, small bits, summ or meta, mode or use_cand not 0 or 1,
//   ratio or topk below 1); a row whose reach passes S gets meta K = 0 and no bitmap.
#include "banz_dsv4_lanes.h"

#define SEL_VLM_MAX_CH 256

// 128-wide branchless BF16 bits -> monotonic uint16 order key:
//   -inf (0xFF80) -> 0x0000, -0.0 / +0.0 -> 0x7F80, +inf (0x7F80) -> 0xFF00, any NaN -> 0xFFFF.
static inline ushort128 sel_bf16_to_key(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 neg_k = (unsigned short)0xFF80u - bits;
  const ushort128 pos_k = bits + (unsigned short)0x7F80u;
  const ushort128 ord = v_u16_sel_geq_u16_b(bits, (unsigned short)0x8000u, neg_k, pos_k);
  return v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0xFFFFu, ord);
}

// 16-bit XOR shuffle mask within each 16-lane group (bits 3..0 = lane^bit, bit 5 = upper 16-lane group).
static inline uchar256 sel_u16_xor_mask(ushort128 lid16, unsigned short bit) {
  const ushort128 g16 = lid16 & (unsigned short)15u;
  const ushort128 gb16 = (lid16 & (unsigned short)16u) << (unsigned short)1u;
  const ushort128 s = (unsigned short)0x80u | gb16 | (g16 ^ bit);
  return (uchar256)(s | (s << (unsigned short)8u));
}

// Reduce a 128-lane uint16 counter vector to a replicated 64-lane int32 total (0 SFU LUTs).
static inline int64 sel_reduce_u16_sum(ushort128 cnt, uchar256 m4, uchar256 m2, uchar256 m1) {
  const uint128 w = convert_ushort128_to_uint128(cnt, 0);
  int64 x = (int64)(w.v1 + w.v2);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  x = x + v_i32_shuffle_b(x, m4, 0, 0);
  x = x + v_i32_shuffle_b(x, m2, 0, 0);
  return x + v_i32_shuffle_b(x, m1, 0, 0);
}

// Load chunk c's 128 keys for mode 0, zeroing (-inf) lanes >= tail when is_last_partial != 0.
static inline ushort128 sel_load_m0_key(int row, int c, int tail, int is_last_partial, ushort128 lid16,
                                        tensor scores) {
  const ushort128 raw = (ushort128)v_bf16_ld_tnsr_b((int5){c << 7, row, 0, 0, 0}, scores);
  ushort128 key = sel_bf16_to_key(raw);
  if (is_last_partial) {
    key = v_u16_sel_less_u16_b(lid16, (unsigned short)tail, key, (unsigned short)0x0000u);
  }
  return key;
}

// Compute chunk c's 16 block keys (each replicated across all 8 lanes of its 8-slot block) for mode 1.
static inline ushort128 sel_load_m1_blk_key(int row, int c, int tail, int is_last_partial, int pinned,
                                            ushort128 lid16, uchar256 u16_x1, uchar256 u16_x2, uchar256 u16_x4,
                                            tensor scores) {
  ushort128 key = sel_load_m0_key(row, c, tail, is_last_partial, lid16, scores);
  key = v_u16_max_b(key, v_u16_shuffle_b(key, u16_x1, 0, key));
  key = v_u16_max_b(key, v_u16_shuffle_b(key, u16_x2, 0, key));
  key = v_u16_max_b(key, v_u16_shuffle_b(key, u16_x4, 0, key));
  const int blk0 = c << 4;
  if (pinned >= blk0 && pinned < blk0 + 16) {
    key = v_u16_sel_eq_u16_b(lid16 >> (unsigned short)3u, (unsigned short)(pinned - blk0),
                             (unsigned short)0xFF00u, key);
  }
  return key;
}

typedef struct {
  ushort128 tau16;
  int64 above_hi;
} SelState;

// Update (tau16, above_hi) from one binary search step testing `key >= mid16`.
static inline SelState sel_bsearch_update(int64 tot, int64 kk, ushort128 mid16, SelState st) {
  st.above_hi = v_i32_sel_geq_i32_b(tot, kk, st.above_hi, tot);
  const uint64 ge32 = (uint64)v_i32_sel_geq_i32_b(tot, kk, (int64)1, (int64)0);
  const ushort128 ge16 = (ushort128)(ge32 | (ge32 << 16u));
  st.tau16 = v_u16_sel_neq_u16_b(ge16, (unsigned short)0u, mid16, st.tau16);
  return st;
}

// Pure-VLM 15-pass binary threshold search (bits 14..0) over nvec cached ushort128 key vectors.
// Software-pipelined 4x-unrolled inner loop overlaps VLM loads with cmp_geq + add_vb (~2.25 bundles/chunk).
static SelState sel_vlm_bsearch_tail(int nvec, int64 kk, __local__ ushort128 *vlm_keys, uchar256 m4, uchar256 m2,
                                     uchar256 m1, SelState st) {
  const int nvec4 = nvec & ~3;
  #pragma clang loop unroll(disable)
  for (int bit = 14; bit >= 0; --bit) {
    const ushort128 mid16 = st.tau16 + (unsigned short)(1u << (unsigned int)bit);
    ushort128 c0 = (ushort128)(unsigned short)0u;
    ushort128 c1 = (ushort128)(unsigned short)0u;
    ushort128 c2 = (ushort128)(unsigned short)0u;
    ushort128 c3 = (ushort128)(unsigned short)0u;
    if (nvec4 > 0) {
      ushort128 k0 = vlm_keys[0];
      ushort128 k1 = vlm_keys[1];
      ushort128 k2 = vlm_keys[2];
      ushort128 k3 = vlm_keys[3];
      #pragma clang loop unroll(disable)
      for (int v = 4; v < nvec4; v += 4) {
        const bool128 p0 = v_u16_cmp_geq_b(k0, mid16);
        const ushort128 n0 = vlm_keys[v];
        const bool128 p1 = v_u16_cmp_geq_b(k1, mid16);
        const ushort128 n1 = vlm_keys[v + 1];
        const bool128 p2 = v_u16_cmp_geq_b(k2, mid16);
        const ushort128 n2 = vlm_keys[v + 2];
        const bool128 p3 = v_u16_cmp_geq_b(k3, mid16);
        const ushort128 n3 = vlm_keys[v + 3];
        c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, p0, 0);
        c1 = v_u16_add_vb(c1, (unsigned short)1u, 0, c1, p1, 0);
        c2 = v_u16_add_vb(c2, (unsigned short)1u, 0, c2, p2, 0);
        c3 = v_u16_add_vb(c3, (unsigned short)1u, 0, c3, p3, 0);
        k0 = n0;
        k1 = n1;
        k2 = n2;
        k3 = n3;
      }
      const bool128 p0 = v_u16_cmp_geq_b(k0, mid16);
      const bool128 p1 = v_u16_cmp_geq_b(k1, mid16);
      const bool128 p2 = v_u16_cmp_geq_b(k2, mid16);
      const bool128 p3 = v_u16_cmp_geq_b(k3, mid16);
      c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, p0, 0);
      c1 = v_u16_add_vb(c1, (unsigned short)1u, 0, c1, p1, 0);
      c2 = v_u16_add_vb(c2, (unsigned short)1u, 0, c2, p2, 0);
      c3 = v_u16_add_vb(c3, (unsigned short)1u, 0, c3, p3, 0);
    }
    for (int v = nvec4; v < nvec; ++v) {
      const bool128 p = v_u16_cmp_geq_b(vlm_keys[v], mid16);
      c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, p, 0);
    }
    const ushort128 csum = (c0 + c1) + (c2 + c3);
    const int64 tot = sel_reduce_u16_sum(csum, m4, m2, m1);
    st = sel_bsearch_update(tot, kk, mid16, st);
  }
  return st;
}

// HBM fallback (only when nvec > SEL_VLM_MAX_CH, i.e., mode 0 S > 32768 or mode 1 S > 262144):
// 8-pass 4-way pure-integer uint16 radix search reading scores from HBM (exact same HBM reads as baseline,
// 128-wide u16 instead of 64-wide FP32, tracks exact above_hi).
static SelState sel_hbm_radix_search(int row, int nch, int tail, int mode, int pinned, int64 kk, ushort128 lid16,
                                     uchar256 m4, uchar256 m2, uchar256 m1, uchar256 u16_x1, uchar256 u16_x2,
                                     uchar256 u16_x4, tensor scores) {
  const int full_ch = (tail != 0) ? (nch - 1) : nch;
  const ushort128 lid16_mod8 = lid16 & (unsigned short)7u;
  ushort128 lo16 = (ushort128)(unsigned short)0u;
  int64 above_hi = 0;

  #pragma clang loop unroll(disable)
  for (int pass = 0; pass < 8; ++pass) {
    const unsigned short step = (unsigned short)(1u << (unsigned int)(14 - (pass << 1)));
    const ushort128 p1 = lo16 + step;
    const ushort128 p2 = p1 + step;
    const ushort128 p3 = p2 + step;
    int64 t1 = 0, t2 = 0, t3 = 0;

    // Chunk outer accumulation every 4096 chunks so uint16 lane counters never overflow even for S > 8M.
    for (int c0 = 0; c0 < nch; c0 += 4096) {
      const int c_end = (c0 + 4096 < nch) ? (c0 + 4096) : nch;
      ushort128 a1 = (ushort128)(unsigned short)0u;
      ushort128 a2 = (ushort128)(unsigned short)0u;
      ushort128 a3 = (ushort128)(unsigned short)0u;
      for (int c = c0; c < c_end; ++c) {
        const int is_tail = (c == full_ch);
        ushort128 key;
        if (mode) {
          key = sel_load_m1_blk_key(row, c, tail, is_tail, pinned, lid16, u16_x1, u16_x2, u16_x4, scores);
          key = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)0u, key, (unsigned short)0x0000u);
        } else {
          key = sel_load_m0_key(row, c, tail, is_tail, lid16, scores);
        }
        const bool128 g1 = v_u16_cmp_geq_b(key, p1);
        const bool128 g2 = v_u16_cmp_geq_b(key, p2);
        const bool128 g3 = v_u16_cmp_geq_b(key, p3);
        a1 = v_u16_add_vb(a1, (unsigned short)1u, 0, a1, g1, 0);
        a2 = v_u16_add_vb(a2, (unsigned short)1u, 0, a2, g2, 0);
        a3 = v_u16_add_vb(a3, (unsigned short)1u, 0, a3, g3, 0);
      }
      const uint128 w1 = convert_ushort128_to_uint128(a1, 0);
      const uint128 w2 = convert_ushort128_to_uint128(a2, 0);
      const uint128 w3 = convert_ushort128_to_uint128(a3, 0);
      t1 += (int64)(w1.v1 + w1.v2);
      t2 += (int64)(w2.v1 + w2.v2);
      t3 += (int64)(w3.v1 + w3.v2);
    }

    t1 = t1 + v_i32_mov_dual_group_all_b(t1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    t1 = t1 + v_i32_mov_dual_group_all_b(t1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t1 = t1 + v_i32_mov_group_b(t1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t1 = t1 + v_i32_shuffle_b(t1, m4, 0, 0);
    t1 = t1 + v_i32_shuffle_b(t1, m2, 0, 0);
    t1 = t1 + v_i32_shuffle_b(t1, m1, 0, 0);

    t2 = t2 + v_i32_mov_dual_group_all_b(t2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    t2 = t2 + v_i32_mov_dual_group_all_b(t2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t2 = t2 + v_i32_mov_group_b(t2, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t2 = t2 + v_i32_shuffle_b(t2, m4, 0, 0);
    t2 = t2 + v_i32_shuffle_b(t2, m2, 0, 0);
    t2 = t2 + v_i32_shuffle_b(t2, m1, 0, 0);

    t3 = t3 + v_i32_mov_dual_group_all_b(t3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    t3 = t3 + v_i32_mov_dual_group_all_b(t3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t3 = t3 + v_i32_mov_group_b(t3, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t3 = t3 + v_i32_shuffle_b(t3, m4, 0, 0);
    t3 = t3 + v_i32_shuffle_b(t3, m2, 0, 0);
    t3 = t3 + v_i32_shuffle_b(t3, m1, 0, 0);

    // Choose highest bin j in {0, 1, 2, 3} with t_j >= kk and update above_hi = t_{j+1}.
    int64 next_above = t1;
    next_above = v_i32_sel_geq_i32_b(t1, kk, t2, next_above);
    next_above = v_i32_sel_geq_i32_b(t2, kk, t3, next_above);
    next_above = v_i32_sel_geq_i32_b(t3, kk, above_hi, next_above);
    above_hi = next_above;

    const uint64 g1_32 = (uint64)v_i32_sel_geq_i32_b(t1, kk, (int64)1, (int64)0);
    const uint64 g2_32 = (uint64)v_i32_sel_geq_i32_b(t2, kk, (int64)1, (int64)0);
    const uint64 g3_32 = (uint64)v_i32_sel_geq_i32_b(t3, kk, (int64)1, (int64)0);
    lo16 = v_u16_sel_neq_u16_b((ushort128)(g1_32 | (g1_32 << 16u)), (unsigned short)0u, p1, lo16);
    lo16 = v_u16_sel_neq_u16_b((ushort128)(g2_32 | (g2_32 << 16u)), (unsigned short)0u, p2, lo16);
    lo16 = v_u16_sel_neq_u16_b((ushort128)(g3_32 | (g3_32 << 16u)), (unsigned short)0u, p3, lo16);
  }
  SelState st;
  st.tau16 = lo16;
  st.above_hi = above_hi;
  return st;
}

// Combine per-slot 16-bit above/equal masks into 8-lane-group 32-bit word (above low 16, equal high 16).
static inline uint64 sel_pack_ge_word(ushort128 gm, ushort128 em, uchar256 m4, uchar256 m2, uchar256 m1) {
  const uint64 g32 = (uint64)gm;
  const uint64 e32 = (uint64)em;
  uint64 w = ((g32 & 0xFFFFu) | (g32 >> 16u)) | ((e32 << 16u) | (e32 & 0xFFFF0000u));
  w = w | v_u32_shuffle_b(w, m4, 0, 0);
  w = w | v_u32_shuffle_b(w, m2, 0, 0);
  return w | v_u32_shuffle_b(w, m1, 0, 0);
}

// Interleaved 2-chunk pack for VLM mode 0 emit: hides shuffle/OR latencies with zero VRF spills.
static inline int64 sel_emit_m0_pair(ushort128 k0, ushort128 k1, ushort128 tau16, ushort128 bit16, int64 lid_and7,
                                     int base_c, int64 acc, uchar256 m4, uchar256 m2, uchar256 m1) {
  const uint64 g0 = (uint64)v_u16_sel_grt_u16_b(k0, tau16, bit16, (unsigned short)0u);
  const uint64 e0 = (uint64)v_u16_sel_eq_u16_b(k0, tau16, bit16, (unsigned short)0u);
  const uint64 g1 = (uint64)v_u16_sel_grt_u16_b(k1, tau16, bit16, (unsigned short)0u);
  const uint64 e1 = (uint64)v_u16_sel_eq_u16_b(k1, tau16, bit16, (unsigned short)0u);

  uint64 w0 = ((g0 & 0xFFFFu) | (g0 >> 16u)) | ((e0 << 16u) | (e0 & 0xFFFF0000u));
  uint64 w1 = ((g1 & 0xFFFFu) | (g1 >> 16u)) | ((e1 << 16u) | (e1 & 0xFFFF0000u));

  const uint64 s0a = v_u32_shuffle_b(w0, m4, 0, 0);
  const uint64 s1a = v_u32_shuffle_b(w1, m4, 0, 0);
  w0 |= s0a;
  w1 |= s1a;

  const uint64 s0b = v_u32_shuffle_b(w0, m2, 0, 0);
  const uint64 s1b = v_u32_shuffle_b(w1, m2, 0, 0);
  w0 |= s0b;
  w1 |= s1b;

  const uint64 s0c = v_u32_shuffle_b(w0, m1, 0, 0);
  const uint64 s1c = v_u32_shuffle_b(w1, m1, 0, 0);
  w0 |= s0c;
  w1 |= s1c;

  acc = v_i32_sel_eq_i32_b(lid_and7, base_c, (int64)w0, acc);
  acc = v_i32_sel_eq_i32_b(lid_and7, base_c + 1, (int64)w1, acc);
  return acc;
}

// Pure-integer summary update: set bit (L % 16) in dual-group (L / 16) at lane (16*dg + b%16).
static inline uint64 sel_place_flags_u32(uint64 sacc, int64 acc, int b, uint64 dg_bit, uint64 lid_and15,
                                         uchar256 m4, uchar256 m2, uchar256 m1) {
  uint64 f = v_u32_sel_eq_u32_b((uint64)acc, 0u, 0u, dg_bit);
  f = f | v_u32_mov_group_b(f, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  f = f | v_u32_shuffle_b(f, m4, 0, 0);
  f = f | v_u32_shuffle_b(f, m2, 0, 0);
  f = f | v_u32_shuffle_b(f, m1, 0, 0);
  return v_u32_sel_eq_u32_b(lid_and15, (unsigned int)(b & 15), f, sacc);
}

static inline void sel_store_meta_i32(int row, int64 m, int K, int n, int64 cnt, uint64 lid32, tensor meta) {
  int64 v = v_i32_sel_eq_u32_b(lid32, 0u, m, cnt);
  v = v_i32_sel_eq_u32_b(lid32, 1u, (int64)K, v);
  v = v_i32_sel_eq_u32_b(lid32, 2u, (int64)n, v);
  v_i32_st_tnsr((int5){0, row, 0, 0, 0}, meta, v);
}

// Threshold, bitmaps and meta of one row with K >= 1.
static void sel_row(int row, int n, int K, int mode, int pinned, tensor scores, tensor bits, tensor summ,
                    tensor meta, __local__ ushort128 *vlm_keys, uint64 lid32, ushort128 lid16,
                    ushort128 bit16, uint64 dg_bit, uchar256 m4, uchar256 m2, uchar256 m1) {
  const int nch = (n + 127) >> 7;
  const int64 kk = (int64)K;
  if (nch <= 0) {
    sel_store_meta_i32(row, kk, K, n, (int64)0, lid32, meta);
    return;
  }

  const int tail = n & 127;
  const int full_ch = (tail != 0) ? (nch - 1) : nch;
  const int nvec = mode ? ((nch + 7) >> 3) : nch;
  const int use_vlm = (nvec <= SEL_VLM_MAX_CH) ? 1 : 0;
  const ushort128 lid16_mod8 = lid16 & (unsigned short)7u;

  SelState st;
  st.tau16 = (ushort128)(unsigned short)0u;
  st.above_hi = 0;

  if (use_vlm) {
    // Pass 0: load scores from HBM, map to uint16 order keys, cache in VLM, and execute bit-15 pivot (0x8000).
    const ushort128 p0_mid = (ushort128)(unsigned short)0x8000u;
    ushort128 c0 = (ushort128)(unsigned short)0u;

    if (!mode) {
      const int full_ch2 = full_ch & ~1;
      ushort128 c1 = (ushort128)(unsigned short)0u;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < full_ch2; c += 2) {
        const ushort128 r0 = (ushort128)v_bf16_ld_tnsr_b((int5){c << 7, row, 0, 0, 0}, scores);
        const ushort128 r1 = (ushort128)v_bf16_ld_tnsr_b((int5){(c + 1) << 7, row, 0, 0, 0}, scores);
        const ushort128 a0 = r0 & (unsigned short)0x7FFFu;
        const ushort128 a1 = r1 & (unsigned short)0x7FFFu;
        const ushort128 n0 = (unsigned short)0xFF80u - r0;
        const ushort128 n1 = (unsigned short)0xFF80u - r1;
        const ushort128 p0 = r0 + (unsigned short)0x7F80u;
        const ushort128 p1 = r1 + (unsigned short)0x7F80u;
        const ushort128 o0 = v_u16_sel_geq_u16_b(r0, (unsigned short)0x8000u, n0, p0);
        const ushort128 o1 = v_u16_sel_geq_u16_b(r1, (unsigned short)0x8000u, n1, p1);
        const ushort128 k0 = v_u16_sel_grt_u16_b(a0, (unsigned short)0x7F80u, (unsigned short)0xFFFFu, o0);
        const ushort128 k1 = v_u16_sel_grt_u16_b(a1, (unsigned short)0x7F80u, (unsigned short)0xFFFFu, o1);
        vlm_keys[c] = k0;
        vlm_keys[c + 1] = k1;
        const bool128 g0 = v_u16_cmp_geq_b(k0, p0_mid);
        const bool128 g1 = v_u16_cmp_geq_b(k1, p0_mid);
        c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, g0, 0);
        c1 = v_u16_add_vb(c1, (unsigned short)1u, 0, c1, g1, 0);
      }
      if (full_ch2 < full_ch) {
        const ushort128 raw = (ushort128)v_bf16_ld_tnsr_b((int5){full_ch2 << 7, row, 0, 0, 0}, scores);
        const ushort128 key = sel_bf16_to_key(raw);
        vlm_keys[full_ch2] = key;
        const bool128 ge = v_u16_cmp_geq_b(key, p0_mid);
        c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, ge, 0);
      }
      if (tail != 0) {
        const ushort128 key = sel_load_m0_key(row, full_ch, tail, 1, lid16, scores);
        vlm_keys[full_ch] = key;
        const bool128 ge = v_u16_cmp_geq_b(key, p0_mid);
        c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, ge, 0);
      }
      c0 = c0 + c1;
    } else {
      const uchar256 u16_x1 = sel_u16_xor_mask(lid16, 1u);
      const uchar256 u16_x2 = sel_u16_xor_mask(lid16, 2u);
      const uchar256 u16_x4 = sel_u16_xor_mask(lid16, 4u);
      ushort128 blk_pack = (ushort128)(unsigned short)0u;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < nch; ++c) {
        const ushort128 key =
            sel_load_m1_blk_key(row, c, tail, c == full_ch, pinned, lid16, u16_x1, u16_x2, u16_x4, scores);
        blk_pack = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)(c & 7), key, blk_pack);
        if ((c & 7) == 7 || c == nch - 1) {
          vlm_keys[c >> 3] = blk_pack;
          const bool128 ge = v_u16_cmp_geq_b(blk_pack, p0_mid);
          c0 = v_u16_add_vb(c0, (unsigned short)1u, 0, c0, ge, 0);
          blk_pack = (ushort128)(unsigned short)0u;
        }
      }
    }

    const int64 tot0 = sel_reduce_u16_sum(c0, m4, m2, m1);
    st = sel_bsearch_update(tot0, kk, p0_mid, st);

    // Passes 1..15: 4x-unrolled binary search over cached VLM keys.
    st = sel_vlm_bsearch_tail(nvec, kk, vlm_keys, m4, m2, m1, st);
  } else {
    const uchar256 u16_x1 = sel_u16_xor_mask(lid16, 1u);
    const uchar256 u16_x2 = sel_u16_xor_mask(lid16, 2u);
    const uchar256 u16_x4 = sel_u16_xor_mask(lid16, 4u);
    st = sel_hbm_radix_search(row, nch, tail, mode, pinned, kk, lid16, m4, m2, m1, u16_x1, u16_x2, u16_x4, scores);
  }
  const ushort128 tau16 = st.tau16;
  const int64 above_hi = st.above_hi;

  // Emit pass: pure-integer bitmap words and summary masks.
  const int64 lid_and7 = (int64)(lid32 & 7u);
  const uint64 lid_and15 = lid32 & 15u;
  int64 acc = 0;
  uint64 sacc = 0;

  if (!mode) {
    if (use_vlm) {
      const int nbat_full = nch >> 3;
      #pragma clang loop unroll(disable)
      for (int b = 0; b < nbat_full; ++b) {
        const int c0 = b << 3;
        acc = 0;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 8; p += 2) {
          acc = sel_emit_m0_pair(vlm_keys[c0 + p], vlm_keys[c0 + p + 1], tau16, bit16, lid_and7, p, acc, m4, m2, m1);
        }
        v_i32_st_tnsr((int5){b << 6, row, 0, 0, 0}, bits, acc);
        sacc = sel_place_flags_u32(sacc, acc, b, dg_bit, lid_and15, m4, m2, m1);
        if ((b & 15) == 15 || (c0 + 8) == nch) {
          v_i32_st_tnsr((int5){(b >> 4) << 6, row, 0, 0, 0}, summ, (int64)sacc);
        }
        if ((b & 15) == 15) sacc = 0;
      }
      const int c_rem = nbat_full << 3;
      if (c_rem < nch) {
        acc = 0;
        for (int c = c_rem; c < nch; ++c) {
          const ushort128 key = vlm_keys[c];
          const ushort128 gm = v_u16_sel_grt_u16_b(key, tau16, bit16, (unsigned short)0u);
          const ushort128 em = v_u16_sel_eq_u16_b(key, tau16, bit16, (unsigned short)0u);
          const uint64 w = sel_pack_ge_word(gm, em, m4, m2, m1);
          acc = v_i32_sel_eq_i32_b(lid_and7, c & 7, (int64)w, acc);
        }
        const int b = nbat_full;
        v_i32_st_tnsr((int5){b << 6, row, 0, 0, 0}, bits, acc);
        sacc = sel_place_flags_u32(sacc, acc, b, dg_bit, lid_and15, m4, m2, m1);
        v_i32_st_tnsr((int5){(b >> 4) << 6, row, 0, 0, 0}, summ, (int64)sacc);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < nch; ++c) {
        const ushort128 key = sel_load_m0_key(row, c, tail, c == full_ch, lid16, scores);
        const ushort128 gm = v_u16_sel_grt_u16_b(key, tau16, bit16, (unsigned short)0u);
        const ushort128 em = v_u16_sel_eq_u16_b(key, tau16, bit16, (unsigned short)0u);
        const uint64 w = sel_pack_ge_word(gm, em, m4, m2, m1);
        acc = v_i32_sel_eq_i32_b(lid_and7, c & 7, (int64)w, acc);
        if ((c & 7) != 7 && c != nch - 1) continue;
        const int b = c >> 3;
        v_i32_st_tnsr((int5){b << 6, row, 0, 0, 0}, bits, acc);
        sacc = sel_place_flags_u32(sacc, acc, b, dg_bit, lid_and15, m4, m2, m1);
        acc = 0;
        if ((b & 15) == 15 || c == nch - 1) v_i32_st_tnsr((int5){(b >> 4) << 6, row, 0, 0, 0}, summ, (int64)sacc);
        if ((b & 15) == 15) sacc = 0;
      }
    }
  } else {
    // Mode 1 drops NaN (0xFFFF) from both gt and eq, and drops -inf (0x0000) from eq.
    const ushort128 m1_bit16 =
        v_u16_sel_eq_u16_b(lid16 & (unsigned short)8u, (unsigned short)0u, (unsigned short)0x0001u,
                           (unsigned short)0x0100u);
    const uchar256 u16_x1 = sel_u16_xor_mask(lid16, 1u);
    const uchar256 u16_x2 = sel_u16_xor_mask(lid16, 2u);
    const uchar256 u16_x4 = sel_u16_xor_mask(lid16, 4u);
    ushort128 m1_eq_bit = v_u16_sel_eq_u16_b(tau16, (unsigned short)0x0000u, (unsigned short)0u, m1_bit16);
    m1_eq_bit = v_u16_sel_eq_u16_b(tau16, (unsigned short)0xFFFFu, (unsigned short)0u, m1_eq_bit);
    ushort128 blk_pack = (ushort128)(unsigned short)0u;

    #pragma clang loop unroll(disable)
    for (int c = 0; c < nch; ++c) {
      const int r = c & 7;
      ushort128 key;
      ushort128 gbit, ebit;
      if (use_vlm) {
        if (r == 0) blk_pack = vlm_keys[c >> 3];
        key = blk_pack;
        gbit = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)r, m1_bit16, (unsigned short)0u);
        ebit = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)r, m1_eq_bit, (unsigned short)0u);
      } else {
        key = sel_load_m1_blk_key(row, c, tail, c == full_ch, pinned, lid16, u16_x1, u16_x2, u16_x4, scores);
        gbit = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)0u, m1_bit16, (unsigned short)0u);
        ebit = v_u16_sel_eq_u16_b(lid16_mod8, (unsigned short)0u, m1_eq_bit, (unsigned short)0u);
      }
      ushort128 gm = v_u16_sel_grt_u16_b(key, tau16, gbit, (unsigned short)0u);
      gm = v_u16_sel_eq_u16_b(key, (unsigned short)0xFFFFu, (unsigned short)0u, gm);
      const ushort128 em = v_u16_sel_eq_u16_b(key, tau16, ebit, (unsigned short)0u);
      const uint64 w = sel_pack_ge_word(gm, em, m4, m2, m1);
      acc = v_i32_sel_eq_i32_b(lid_and7, r, (int64)w, acc);
      if (r != 7 && c != nch - 1) continue;
      const int b = c >> 3;
      v_i32_st_tnsr((int5){b << 6, row, 0, 0, 0}, bits, acc);
      sacc = sel_place_flags_u32(sacc, acc, b, dg_bit, lid_and15, m4, m2, m1);
      acc = 0;
      if ((b & 15) == 15 || c == nch - 1) v_i32_st_tnsr((int5){(b >> 4) << 6, row, 0, 0, 0}, summ, (int64)sacc);
      if ((b & 15) == 15) sacc = 0;
    }
  }

  sel_store_meta_i32(row, kk - above_hi, K, n, above_hi, lid32, meta);
}

static int sel_launch_ok(tensor scores, tensor bits, tensor summ, tensor meta, int mode, int ratio, int use_cand,
                         int topk) {
  const int S = (int)get_dim_size(scores, 0);
  if (S % 128 != 0 || (int)get_dim_size(bits, 0) < 64 * ((S + 1023) / 1024)) return 0;
  if ((int)get_dim_size(summ, 0) < 64 * ((S + 16383) / 16384) || (int)get_dim_size(meta, 0) < 64) return 0;
  return (mode == 0 || mode == 1) && (use_cand == 0 || use_cand == 1) && ratio >= 1 && topk >= 1;
}

void main(tensor scores, tensor positions, tensor bits, tensor summ, tensor meta, int mode, int ratio, int use_cand,
          int topk, int mc) {
  if (!sel_launch_ok(scores, bits, summ, meta, mode, ratio, use_cand, topk)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int S = (int)get_dim_size(scores, 0);

  // Precompute lane constants and shuffle masks once outside the row loop.
  const uint64 lid32 = read_lane_id_4b_b();
  const ushort128 lid16 = read_lane_id_2b_b();
  const ushort128 bit16 = (ushort128)(unsigned short)1u << (lid16 & (unsigned short)15u);
  const uint64 dg_bit = (uint64)1u << (lid32 & 15u);
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);

  ushort128 vlm_keys[SEL_VLM_MAX_CH];
  for (int row = off[1]; row < off[1] + size[1]; ++row) {
    const int5 cp = {row, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(cp, positions));
    const int C = pos < 0 ? 0 : (pos + 1) / ratio, nb = (C + 7) / 8;
    const int cap = nb < mc ? nb : mc;
    int n = mode || !use_cand ? C : 8 * cap;
    const int want = mode ? nb : C;
    int K = want < topk ? want : topk;
    if (n > S) n = K = 0;
    if (pos < 0) continue;
    if (K > 0) {
      sel_row(row, n, K, mode, nb - 1, scores, bits, summ, meta, (__local__ ushort128 *)(vlm_keys), lid32, lid16,
              bit16, dg_bit, m4, m2, m1);
    } else {
      sel_store_meta_i32(row, (int64)0, 0, n, (int64)0, lid32, meta);
    }
  }
}
