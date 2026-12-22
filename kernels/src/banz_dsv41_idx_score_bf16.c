// DeepSeek V4.1 indexer scores of one TP rank for decode rows (model.py Indexer.forward, the einsum, relu, weights
// and head sum before the all_reduce). For row r and slot s below the row's reach n:
//   score[s, r] = bf16(sum over h of bf16(relu(bf16(q[:, h, r] . key(s))) * bf16(w[h, r] * w_scale))),
// heads summed in order in FP32 from +0; slots from n to the end of their 128 slot tile get -inf.
// The dot is an FP32 lane tree over the 128 dims: exact for the FP4 (E8M0 per 32) query and key whenever every
// partial sum fits FP32, and model.py's einsum rounds that exact dot to BF16 the same way.
// Slot to key: without candidates slot s is compressed row s; with candidates slot s is compressed row
// cand[s / 8, r] * 8 + s % 8 (cand: the kept blocks ascending, -1 after the last, so the valid slots are a prefix).
// Compressed row ci is keys[:, ci % B, 0, block_tables[ci / B, r]].
// Tensors: q BF16 [128, H, R] (RoPE'd, FP4 fake quantized), w BF16 [H, R] (weights_proj(x), unscaled),
//   positions I32 [R] (-1: padding row, untouched), block_tables I32 [MB, R], keys BF16 [128, B, 1, N],
//   cand I32 [MC, R] (read only when use_cand), scores BF16 [S, R].
// SRFs: ratio (compress ratio), use_cand (0 or 1), w_scale (softmax_scale * index_n_heads^-0.5).
// Reach: C = (pos + 1) / ratio; n = C, or 8 * min(ceil(C / 8), MC) with candidates.
// Index space {S / 128, R}: one 128 slot tile of one row per index, members in any order.
// Refused launches write nothing: q or keys not 128 wide, H outside 1..32, w narrower than H, B not a positive
//   multiple of 8, S not a multiple of 128, ratio below 1, or candidates with MC not a multiple of 16.
#include "banz_dsv4_lanes.h"
#ifdef IDX_FP4
#include "banz_dsv41_kv_fp4.h"
#define IDX_KEY_DIM KVQ_LINE
#define IDX_KEY_ROWS(keys) kvq_key_rows(keys)
static __local__ float64 g_lk[16];     // the eight keys of one oct, even and odd values
static __local__ bfloat128 g_ktab[1];  // the FP4 code table
#else
#define IDX_KEY_DIM 128
#define IDX_KEY_ROWS(keys) (int)get_dim_size(keys, 1)
#endif

static __local__ float64 g_q1[32];
static __local__ float64 g_q2[32];
static __local__ float64 g_w[32];
static __local__ float64 g_oct[16 * 8];
static __local__ int g_blk[16];
static __local__ int g_row[16];
static __local__ int g_nv;

static inline float64 idx_f32_bits(unsigned int b) {
  const uint64 v = b;
  return (float64)v;
}

#define IDX_SWAP5(x) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)
#define IDX_SWAP4(x) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)
#define IDX_SWAP3(x) v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0)
#define IDX_SWAP2(x) v_f32_shuffle_b(x, dsv4_xor_mask(4u), 0, 0)
#define IDX_SWAP1(x) v_f32_shuffle_b(x, dsv4_xor_mask(2u), 0, 0)
#define IDX_SWAP0(x) v_f32_shuffle_b(x, dsv4_xor_mask(1u), 0, 0)

// Lanes whose lane bit `bit` is clear end with a's sums over lane pairs (l, l ^ bit), the other lanes with b's.
#define IDX_COMB(name, bit, SWAP)                                                    \
  static inline float64 name(float64 a, float64 b) {                                 \
    const uint64 m = read_lane_id_4b_b() & (bit);                                    \
    return v_f32_sel_eq_u32_b(m, 0u, a, b) + SWAP(v_f32_sel_eq_u32_b(m, 0u, b, a));  \
  }
IDX_COMB(idx_comb5, 32u, IDX_SWAP5)
IDX_COMB(idx_comb4, 16u, IDX_SWAP4)
IDX_COMB(idx_comb3, 8u, IDX_SWAP3)
IDX_COMB(idx_comb2, 4u, IDX_SWAP2)
IDX_COMB(idx_comb1, 2u, IDX_SWAP1)
IDX_COMB(idx_comb0, 1u, IDX_SWAP0)

// Eight leaves of one oct (pairs a, a + 4, then a, a + 2, then a, a + 1): lane bits 5..3 of the result name the leaf.
static inline float64 idx_fold_hi(float64 p0, float64 p1, float64 p2, float64 p3, float64 p4, float64 p5,
                                  float64 p6, float64 p7) {
  const float64 a0 = idx_comb5(p0, p4), a1 = idx_comb5(p1, p5), a2 = idx_comb5(p2, p6), a3 = idx_comb5(p3, p7);
  return idx_comb3(idx_comb4(a0, a2), idx_comb4(a1, a3));
}

// Eight oct results (same pairing on lane bits 2..0): every lane ends with one full dot, lane 8 * leaf + oct.
static inline float64 idx_fold_lo(float64 p0, float64 p1, float64 p2, float64 p3, float64 p4, float64 p5,
                                  float64 p6, float64 p7) {
  const float64 a0 = idx_comb2(p0, p4), a1 = idx_comb2(p1, p5), a2 = idx_comb2(p2, p6), a3 = idx_comb2(p3, p7);
  return idx_comb0(idx_comb1(a0, a2), idx_comb1(a1, a3));
}

static inline float128 idx_bf16_round(float128 x) {
  return v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(x, SW_RHNE), 0);
}

static inline float64 idx_dot_part(float64 q1, float64 q2, float128 k) {
  return v_f32_mac_b(q2, k.v2, q1 * k.v1, 0);
}

// The key of leaf a of oct (hb, off): slot 16 a + 2 o + T lies in 8 slot group 2 a + hb at offset off.
#ifdef IDX_FP4
// Over FP4 pages idx_stage_leaves unpacks the oct's eight keys into VLM at one site and the leaves read them there.
static void idx_stage_leaves(int hb, int off, tensor keys) {
  const int rows = kvq_key_rows(keys);
#pragma clang loop unroll(disable)
  for (int a = 0; a < 8; ++a) {
    const int g = 2 * a + hb;
    const int safe_off = 8 * g + off < g_nv ? off : 0;
    const float128 k = v_convert_bf16_to_f32_all_b(kvq_ld_key(keys, g_row[g] + safe_off, g_blk[g], rows, g_ktab[0]), 0);
    g_lk[2 * a] = k.v1;
    g_lk[2 * a + 1] = k.v2;
  }
}
static inline float128 idx_leaf(int a, int hb, int off, tensor keys) {
  (void)hb;
  (void)off;
  (void)keys;
  return (float128){g_lk[2 * a], g_lk[2 * a + 1]};
}
#else
static inline float128 idx_leaf(int a, int hb, int off, tensor keys) {
  const int g = 2 * a + hb;
  const int safe_off = 8 * g + off < g_nv ? off : 0;
  const int5 c = {0, g_row[g] + safe_off, 0, g_blk[g], 0};
#ifdef __TPC__
  return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, keys, 0, SW_L0CS), 0);
#else
  return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, keys), 0);
#endif
}
#endif

// First compressed row of group g of tile t (-1: no candidate block).
static inline int idx_group_row(int t, int g, int row, int use_cand, tensor cand) {
  if (!use_cand) return 128 * t + 8 * g;
  const int5 c = {16 * t + g, row, 0, 0, 0};
  const int cb = s_i32_ld_g(gen_addr(c, cand));
  return cb < 0 ? -1 : 8 * cb;
}

// Pool block and first row of each 8 slot group of tile t (SLM); returns the tile's valid slot count (a prefix).
static int idx_tile_groups(int t, int row, int C, int use_cand, tensor bt, tensor cand, int bsz) {
  int nv = 0, last = -1, blk = 0;
  const int mb = (int)get_dim_size(bt, 0);
  for (int g = 0; g < 16; ++g) {
    const int ci = idx_group_row(t, g, row, use_cand, cand);
    const int ok = ci >= 0 && ci < C && ci / bsz < mb;
    const int lb = ok ? ci / bsz : last;
    if (lb != last) {
      const int5 c = {lb, row, 0, 0, 0};
      blk = s_i32_ld_g(gen_addr(c, bt));
    }
    last = lb;
    g_blk[g] = blk;
    g_row[g] = ok ? ci % bsz : 0;
    nv += ok ? (C - ci < 8 ? C - ci : 8) : 0;
  }
  return nv;
}

// Oct u (tree T = u / 8, oct o = u % 8) of heads h0 .. h0 + hn - 1 into g_oct[8 u + i].
static void idx_oct_phase(int h0, int hn, tensor keys) {
#pragma clang loop unroll(disable)
  for (int T = 0; T < 2; ++T) {
#pragma clang loop unroll(disable)
    for (int o = 0; o < 8; ++o) {
      const int u = 8 * T + o;
      const int so = 2 * o + T, hb = so >> 3, off = so & 7;
#ifdef IDX_FP4
      idx_stage_leaves(hb, off, keys);
#endif
      const float128 k0 = idx_leaf(0, hb, off, keys), k1 = idx_leaf(1, hb, off, keys);
      const float128 k2 = idx_leaf(2, hb, off, keys), k3 = idx_leaf(3, hb, off, keys);
      const float128 k4 = idx_leaf(4, hb, off, keys), k5 = idx_leaf(5, hb, off, keys);
      const float128 k6 = idx_leaf(6, hb, off, keys), k7 = idx_leaf(7, hb, off, keys);
      #pragma clang loop unroll(disable)
      for (int i = 0; i < hn; ++i) {
        const float64 q1 = g_q1[h0 + i], q2 = g_q2[h0 + i];
        g_oct[8 * u + i] = idx_fold_hi(idx_dot_part(q1, q2, k0), idx_dot_part(q1, q2, k1), idx_dot_part(q1, q2, k2),
                                       idx_dot_part(q1, q2, k3), idx_dot_part(q1, q2, k4), idx_dot_part(q1, q2, k5),
                                       idx_dot_part(q1, q2, k6), idx_dot_part(q1, q2, k7));
      }
    }
  }
}

// One tree's dots of head slot i: lane l holds slot 2 l + T.
static inline float64 idx_tree(int T, int i) {
  const int b = 64 * T + i;
  return idx_fold_lo(g_oct[b], g_oct[b + 8], g_oct[b + 16], g_oct[b + 24], g_oct[b + 32], g_oct[b + 40],
                     g_oct[b + 48], g_oct[b + 56]);
}

// Adds heads h0 .. h0 + hn - 1 in order: bf16 dot, relu, times the bf16 weight, bf16, FP32 sum.
static float128 idx_cross_phase(float128 acc, int h0, int hn) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < hn; ++i) {
    float128 d;
    d.v1 = idx_tree(0, i);
    d.v2 = idx_tree(1, i);
    d = idx_bf16_round(d);
    d.v1 = v_f32_max_b(d.v1, 0.0f) * g_w[h0 + i];
    d.v2 = v_f32_max_b(d.v2, 0.0f) * g_w[h0 + i];
    d = idx_bf16_round(d);
    acc.v1 = acc.v1 + d.v1;
    acc.v2 = acc.v2 + d.v2;
  }
  return acc;
}

// Row r's query heads (VLM) at slot base_h..base_h+H-1 and bf16(w[h] * w_scale) broadcast to every lane.
static void idx_stage_row_at(int row, int base_h, int H, float w_scale, tensor q, tensor w) {
  for (int h = 0; h < H; ++h) {
    const int5 c = {0, h, row, 0, 0};
    const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, q), 0);
    g_q1[base_h + h] = x.v1;
    g_q2[base_h + h] = x.v2;
  }
  const int5 cw = {0, row, 0, 0, 0};
  const float128 wv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cw, w), 0);
  const uint64 lid = read_lane_id_4b_b();
  for (int h = 0; h < H; ++h) {
    float128 s;
    s.v1 = dsv4_all_add(v_f32_sel_eq_u32_b(lid, (unsigned int)(h >> 1), (h & 1) ? wv.v2 : wv.v1, 0.0f)) * w_scale;
    s.v2 = s.v1;
    g_w[base_h + h] = idx_bf16_round(s).v1;
  }
}

static void idx_stage_row(int row, int H, float w_scale, tensor q, tensor w) {
  idx_stage_row_at(row, 0, H, w_scale, q, w);
}

static void idx_score_tile_at(int t, int row, int base_h, int C, int H, int use_cand, tensor bt, tensor cand,
                              tensor keys, tensor scores) {
  const int nv = idx_tile_groups(t, row, C, use_cand, bt, cand, IDX_KEY_ROWS(keys));
  g_nv = nv;
  float128 acc;
  acc.v1 = 0.0f;
  acc.v2 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int h0 = 0; nv > 0 && h0 < H; h0 += 8) {
    const int hn = H - h0 < 8 ? H - h0 : 8;
    idx_oct_phase(base_h + h0, hn, keys);
    acc = idx_cross_phase(acc, base_h + h0, hn);
  }
  const int64 s = (int64)(read_lane_id_4b_b() << 1u);
  acc.v1 = v_f32_sel_less_i32_b(s, nv, acc.v1, idx_f32_bits(0xFF800000u));
  acc.v2 = v_f32_sel_less_i32_b(s + 1, nv, acc.v2, idx_f32_bits(0xFF800000u));
  const int5 c = {128 * t, row, 0, 0, 0};
  v_bf16_st_tnsr(c, scores, convert_float128_to_bfloat128(acc, SW_RHNE));
}

static void idx_score_tile(int t, int row, int C, int H, int use_cand, tensor bt, tensor cand, tensor keys,
                           tensor scores) {
  idx_score_tile_at(t, row, 0, C, H, use_cand, bt, cand, keys, scores);
}

// 4-row tiled score for a full tile (nv == 128) with identical block_tables across r0..r0+3 (use_cand == 0, H <= 8).
// Uses a single non-unrolled loop over T=0..1, step=0..7 so code size stays compact (~75 KiB) in TPC I-cache
// while computing bit-exact idx_fold_lo(p0..p7) in-place across g_oct[0..127] with 4x fewer HBM key loads.
static void idx_score_tile_4rows(int t, int r0, int H, tensor keys, tensor scores) {
  const int total_h = 4 * H;
  g_nv = 128;
#pragma clang loop unroll(disable)
  for (int T = 0; T < 2; ++T) {
    const int base = T * 32;
#pragma clang loop unroll(disable)
    for (int step = 0; step < 8; ++step) {
      int u_rev = 0, mode = 0, d_off = 0, s1_off = 0, s2_off = 0;
      if (step == 1) { u_rev = 4; mode = 1; }
      else if (step == 2) { u_rev = 2; d_off = 32; }
      else if (step == 3) { u_rev = 6; mode = 2; s1_off = 32; }
      else if (step == 4) { u_rev = 1; d_off = 32; }
      else if (step == 5) { u_rev = 5; mode = 1; d_off = 32; }
      else if (step == 6) { u_rev = 3; d_off = 64; }
      else if (step == 7) { u_rev = 7; mode = 3; s1_off = 32; s2_off = 64; }
      const int so = 2 * u_rev + T, hb = so >> 3, off = so & 7;
#ifdef IDX_FP4
      idx_stage_leaves(hb, off, keys);
#endif
      const float128 k0 = idx_leaf(0, hb, off, keys), k1 = idx_leaf(1, hb, off, keys);
      const float128 k2 = idx_leaf(2, hb, off, keys), k3 = idx_leaf(3, hb, off, keys);
      const float128 k4 = idx_leaf(4, hb, off, keys), k5 = idx_leaf(5, hb, off, keys);
      const float128 k6 = idx_leaf(6, hb, off, keys), k7 = idx_leaf(7, hb, off, keys);
      const int dst = base + d_off, s1 = base + s1_off, s2 = base + s2_off;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < total_h; ++i) {
        const float64 q1 = g_q1[i], q2 = g_q2[i];
        const float64 p = idx_fold_hi(idx_dot_part(q1, q2, k0), idx_dot_part(q1, q2, k1), idx_dot_part(q1, q2, k2),
                                      idx_dot_part(q1, q2, k3), idx_dot_part(q1, q2, k4), idx_dot_part(q1, q2, k5),
                                      idx_dot_part(q1, q2, k6), idx_dot_part(q1, q2, k7));
        if (mode == 0) {
          g_oct[dst + i] = p;
        } else if (mode == 1) {
          g_oct[dst + i] = idx_comb2(g_oct[dst + i], p);
        } else if (mode == 2) {
          g_oct[dst + i] = idx_comb1(g_oct[dst + i], idx_comb2(g_oct[s1 + i], p));
        } else {
          const float64 c1 = idx_comb1(g_oct[s1 + i], idx_comb2(g_oct[s2 + i], p));
          g_oct[dst + i] = idx_comb0(g_oct[dst + i], c1);
        }
      }
    }
  }
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    const int base_h = k * H;
    float128 acc;
    acc.v1 = 0.0f;
    acc.v2 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < H; ++h) {
      float128 d;
      d.v1 = g_oct[base_h + h];
      d.v2 = g_oct[32 + base_h + h];
      d = idx_bf16_round(d);
      d.v1 = v_f32_max_b(d.v1, 0.0f) * g_w[base_h + h];
      d.v2 = v_f32_max_b(d.v2, 0.0f) * g_w[base_h + h];
      d = idx_bf16_round(d);
      acc.v1 = acc.v1 + d.v1;
      acc.v2 = acc.v2 + d.v2;
    }
    const int5 c = {128 * t, r0 + k, 0, 0, 0};
    v_bf16_st_tnsr(c, scores, convert_float128_to_bfloat128(acc, SW_RHNE));
  }
}

// Check if rows r0..r0+3 share identical block_tables entries on full tile t (use_cand == 0) and populate g_blk/g_row.
static int idx_tile_groups_4rows(int t, int r0, int min_C, tensor bt, int bsz) {
  const int ci0 = 128 * t;
  const int ci1 = ci0 + 127;
  if (ci1 >= min_C) return 0;
  const int mb = (int)get_dim_size(bt, 0);
  const int lb0 = ci0 / bsz;
  const int lb1 = ci1 / bsz;
  if (lb1 >= mb) return 0;
  for (int lb = lb0; lb <= lb1; ++lb) {
    const int5 c0 = {lb, r0, 0, 0, 0};
    const int b0 = s_i32_ld_g(gen_addr(c0, bt));
    for (int k = 1; k < 4; ++k) {
      const int5 ck = {lb, r0 + k, 0, 0, 0};
      if (s_i32_ld_g(gen_addr(ck, bt)) != b0) return 0;
    }
  }
  int last = -1, blk = 0;
  for (int g = 0; g < 16; ++g) {
    const int ci = ci0 + 8 * g;
    const int lb = ci / bsz;
    if (lb != last) {
      const int5 c = {lb, r0, 0, 0, 0};
      blk = s_i32_ld_g(gen_addr(c, bt));
      last = lb;
    }
    g_blk[g] = blk;
    g_row[g] = ci % bsz;
  }
  return 1;
}

// Check if rows r0..r0+3 share identical cand[] and block_tables[] entries on full tile t (use_cand == 1)
// and populate g_blk/g_row. Enables 4x HBM key reuse on candidate-pruned layers (L24/28/32/36) with 0-ULP parity.
static int idx_tile_groups_4rows_cand(int t, int r0, int min_C, tensor bt, tensor cand, int bsz) {
  const int mb = (int)get_dim_size(bt, 0);
  int last_lb = -1, last_blk = 0;
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; ++g) {
    const int cg = 16 * t + g;
    const int5 cc0 = {cg, r0, 0, 0, 0};
    const int cb0 = s_i32_ld_g(gen_addr(cc0, cand));
    if (cb0 < 0 || 8 * cb0 + 7 >= min_C) return 0;
    for (int k = 1; k < 4; ++k) {
      const int5 cck = {cg, r0 + k, 0, 0, 0};
      if (s_i32_ld_g(gen_addr(cck, cand)) != cb0) return 0;
    }
    const int ci = 8 * cb0;
    const int lb = ci / bsz;
    if (lb >= mb) return 0;
    if (lb != last_lb) {
      const int5 cb_at0 = {lb, r0, 0, 0, 0};
      const int b0 = s_i32_ld_g(gen_addr(cb_at0, bt));
      for (int k = 1; k < 4; ++k) {
        const int5 cb_atk = {lb, r0 + k, 0, 0, 0};
        if (s_i32_ld_g(gen_addr(cb_atk, bt)) != b0) return 0;
      }
      last_lb = lb;
      last_blk = b0;
    }
    g_blk[g] = last_blk;
    g_row[g] = ci % bsz;
  }
  return 1;
}

static int idx_launch_ok(tensor q, tensor w, tensor keys, tensor cand, tensor scores, int ratio, int use_cand) {
  const int H = (int)get_dim_size(q, 1), B = IDX_KEY_ROWS(keys);
  if ((int)get_dim_size(q, 0) != 128 || H < 1 || H > 32 || (int)get_dim_size(w, 0) < H) return 0;
  if ((int)get_dim_size(keys, 0) != IDX_KEY_DIM || B < 8 || B % 8 != 0) return 0;
  if ((int)get_dim_size(scores, 0) % 128 != 0 || ratio < 1 || (use_cand != 0 && use_cand != 1)) return 0;
  return !use_cand || (int)get_dim_size(cand, 0) % 16 == 0;
}

void main(tensor q, tensor w, tensor positions, tensor block_tables, tensor keys, tensor cand, tensor scores,
          int ratio, int use_cand, float w_scale) {
  if (!idx_launch_ok(q, w, keys, cand, scores, ratio, use_cand)) return;
#ifdef IDX_FP4
  g_ktab[0] = kvq_table(KVQ_KEY_HALF);
#endif
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int H = (int)get_dim_size(q, 1), mc = (int)get_dim_size(cand, 0), st = (int)get_dim_size(scores, 0) / 128;
  const int bsz = IDX_KEY_ROWS(keys);
  const int row_end = off[1] + size[1];
  const int t_end_cap = off[0] + size[0];
  int row = off[1];
  if (H <= 8) {
    while (row + 3 < row_end) {
      int pos4[4], C4[4], tn4[4];
      int all_ok = 1;
      int min_C = 0x7FFFFFFF;
      int max_tn = off[0];
      for (int k = 0; k < 4; ++k) {
        const int5 cp = {row + k, 0, 0, 0, 0};
        const int p = s_i32_ld_g(gen_addr(cp, positions));
        const int C = p < 0 ? 0 : (p + 1) / ratio;
        const int nb = (C + 7) / 8;
        const int need = use_cand ? (8 * (nb < mc ? nb : mc) + 127) / 128 : (C + 127) / 128;
        const int tn = need < t_end_cap ? need : t_end_cap;
        pos4[k] = p;
        C4[k] = C;
        tn4[k] = tn;
        if (p < 0 || need > st || off[0] >= tn) {
          all_ok = 0;
        } else {
          if (C < min_C) min_C = C;
          if (tn > max_tn) max_tn = tn;
        }
      }
      if (!all_ok || min_C < 128) {
        break; // Handled uniformly by the single-row tail loop below (cuts duplicate inline .text < 64 KiB)
      }
      for (int k = 0; k < 4; ++k) idx_stage_row_at(row + k, k * H, H, w_scale, q, w);
      for (int t = off[0]; t < max_tn; ++t) {
        const int grouped = use_cand ? idx_tile_groups_4rows_cand(t, row, min_C, block_tables, cand, bsz)
                                     : idx_tile_groups_4rows(t, row, min_C, block_tables, bsz);
        if (grouped) {
          idx_score_tile_4rows(t, row, H, keys, scores);
        } else {
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 4; ++k) {
            if (t < tn4[k]) idx_score_tile_at(t, row + k, k * H, C4[k], H, use_cand, block_tables, cand, keys, scores);
          }
        }
      }
      row += 4;
    }
  }
  for (; row < row_end; ++row) {
    const int5 cp = {row, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(cp, positions));
    const int C = pos < 0 ? 0 : (pos + 1) / ratio, nb = (C + 7) / 8;
    const int need = (8 * (nb < mc ? nb : mc) * use_cand + C * (1 - use_cand) + 127) / 128;
    const int tn = need < t_end_cap ? need : t_end_cap;
    if (pos < 0 || need > st || off[0] >= tn) continue;
    idx_stage_row(row, H, w_scale, q, w);
    for (int t = off[0]; t < tn; ++t) idx_score_tile(t, row, C, H, use_cand, block_tables, cand, keys, scores);
  }
}
