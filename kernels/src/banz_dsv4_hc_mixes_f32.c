// Banz F1 Engine: DeepSeek V4.1 mHC mixes in FP32, the projection of model.py Block.hc_mixes before its rsqrt scale.
//
//   mixes[t, j] = sum_k f32(x[k, t]) * fn[k, j]     F.linear(x.flatten(2).float(), hc_fn); hc_fn is FP32 [M, W]
//   ms[t]       = (1 / W) * sum_k f32(x[k, t])^2     x.square().mean(-1) (flags bit 0)
// mhc_sinkhorn_f32 applies rsqrt(ms + eps) and splits the mixes into pre, post and comb. hc_fn holds full FP32
// values, so a BF16 GEMM over it is not exact; this kernel keeps every product and sum in FP32.
//
// Tensors (dim 0 fastest):
//   0 x      BF16 [W, T]  the flattened hc stream (W = hc_mult * D = 20,480 for the 1214)
//   1 fn     F32  [W, M]  hc_fn as stored: one row of W values per mix (M = (2 + hc_mult) * hc_mult = 24)
//   2 mixes  F32  [T, M]  token fastest, the mixes_t layout mhc_sinkhorn_f32 reads
//   3 ms     F32  [T]     mean square of each token's stream, written when flags bit 0 is set
// SRFs: flags (bit 0 writes ms)
// Index space {M / 8, T}: a member sums 8 mixes of one token over W (W % 128 == 0, M % 8 == 0); the member of
// mix block 0 also sums the squares. Pure VPU: no SFU LUT, no .rodata.
#include "banz_dsv4_lanes.h"

#define HM_BLOCK 8
#define HM_TBLK 20

static __local__ float64 g_acc[HM_BLOCK * HM_TBLK];
static __local__ float64 g_sq[HM_TBLK];
static __local__ float64 g_xv1[HM_TBLK];
static __local__ float64 g_xv2[HM_TBLK];

typedef struct {
  float64 a0, a1, a2, a3, a4, a5, a6, a7, sq;
} hm_acc;

#ifdef __TPC__
#define HM_LD_FN(at, t) v_f32_ld_tnsr_b(at, t, 0, SW_L0CS)
#else
#define HM_LD_FN(at, t) v_f32_ld_tnsr_b(at, t)
#endif

// acc + x . fn[col .. col + 127, j] per lane, with x converted SW_LINEAR (v1 = values 0..63, v2 = 64..127).
static inline float64 hm_mac(float128 x, tensor fn, int col, int j, float64 acc) {
  const int5 lo = {col, j, 0, 0, 0};
  const int5 hi = {col + 64, j, 0, 0, 0};
  acc = v_f32_mac_b(x.v1, HM_LD_FN(lo, fn), acc, 0);
  return v_f32_mac_b(x.v2, HM_LD_FN(hi, fn), acc, 0);
}

// Lane partial sums of the 8 mixes of block j0 (and of the squares) for token t.
static inline hm_acc hm_sweep(tensor x, tensor fn, int t, int j0, int width) {
  hm_acc a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int col = 0; col < width; col += 128) {
    const int5 at = {col, t, 0, 0, 0};
    const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, x), SW_LINEAR);
    a.a0 = hm_mac(v, fn, col, j0 + 0, a.a0);
    a.a1 = hm_mac(v, fn, col, j0 + 1, a.a1);
    a.a2 = hm_mac(v, fn, col, j0 + 2, a.a2);
    a.a3 = hm_mac(v, fn, col, j0 + 3, a.a3);
    a.a4 = hm_mac(v, fn, col, j0 + 4, a.a4);
    a.a5 = hm_mac(v, fn, col, j0 + 5, a.a5);
    a.a6 = hm_mac(v, fn, col, j0 + 6, a.a6);
    a.a7 = hm_mac(v, fn, col, j0 + 7, a.a7);
    a.sq = v_f32_mac_b(v.v1, v.v1, a.sq, 0);
    a.sq = v_f32_mac_b(v.v2, v.v2, a.sq, 0);
  }
  return a;
}

// One FP32 value into element {t, j} of a token-fastest tensor (lane 0 of a reduced vector).
static inline void hm_put(tensor out, int t, int j, float64 v) {
  const int5 at = {t, j, 0, 0, 0};
  v_f32_st_tnsr_partial(at, out, v, 0, 0, 0);
}

static inline void hm_store(tensor mixes, int t, int j0, hm_acc a) {
  hm_put(mixes, t, j0 + 0, dsv4_all_add(a.a0));
  hm_put(mixes, t, j0 + 1, dsv4_all_add(a.a1));
  hm_put(mixes, t, j0 + 2, dsv4_all_add(a.a2));
  hm_put(mixes, t, j0 + 3, dsv4_all_add(a.a3));
  hm_put(mixes, t, j0 + 4, dsv4_all_add(a.a4));
  hm_put(mixes, t, j0 + 5, dsv4_all_add(a.a5));
  hm_put(mixes, t, j0 + 6, dsv4_all_add(a.a6));
  hm_put(mixes, t, j0 + 7, dsv4_all_add(a.a7));
}

// Tile up to HM_TBLK tokens for one 8-mix block j0, loading each fn[col..col+127, j] once per tile
// while preserving exact per-lane col = 0, 128, 256, ... accumulation order (bit-exact with hm_sweep).
static inline void hm_sweep_tile(tensor x, tensor fn, tensor mixes, tensor ms, int t0, int nt, int j0, int width,
                                 int do_sq) {
  for (int j = 0; j < HM_BLOCK; ++j) {
    for (int i = 0; i < nt; ++i) g_acc[j * HM_TBLK + i] = 0.0f;
  }
  if (do_sq) {
    for (int i = 0; i < nt; ++i) g_sq[i] = 0.0f;
  }
  for (int col = 0; col < width; col += 128) {
    for (int i = 0; i < nt; ++i) {
      const int5 at = {col, t0 + i, 0, 0, 0};
      const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, x), SW_LINEAR);
      g_xv1[i] = v.v1;
      g_xv2[i] = v.v2;
      if (do_sq) {
        float64 sq = g_sq[i];
        sq = v_f32_mac_b(v.v1, v.v1, sq, 0);
        g_sq[i] = v_f32_mac_b(v.v2, v.v2, sq, 0);
      }
    }
    for (int j = 0; j < HM_BLOCK; ++j) {
      const int5 lo = {col, j0 + j, 0, 0, 0};
      const int5 hi = {col + 64, j0 + j, 0, 0, 0};
      const float64 flo = HM_LD_FN(lo, fn);
      const float64 fhi = HM_LD_FN(hi, fn);
      const int base = j * HM_TBLK;
      for (int i = 0; i < nt; ++i) {
        float64 acc = g_acc[base + i];
        acc = v_f32_mac_b(g_xv1[i], flo, acc, 0);
        g_acc[base + i] = v_f32_mac_b(g_xv2[i], fhi, acc, 0);
      }
    }
  }
  for (int i = 0; i < nt; ++i) {
    const int t = t0 + i;
    for (int j = 0; j < HM_BLOCK; ++j) {
      hm_put(mixes, t, j0 + j, dsv4_all_add(g_acc[j * HM_TBLK + i]));
    }
    if (do_sq) {
      const int5 at = {t, 0, 0, 0, 0};
      v_f32_st_tnsr_partial(at, ms, dsv4_div(dsv4_all_add(g_sq[i]), (float64)(float)width), 0, 0, 0);
    }
  }
}

// Single-mix sweep (flags bit 1): spreads M=24 mixes across all 24 TPC cores at low T (T < 8) with 0-ULP order.
static inline void hm_sweep_single(tensor x, tensor fn, tensor mixes, tensor ms, int t, int j, int width, int do_sq) {
  float64 acc = 0.0f;
  float64 sq = 0.0f;
  for (int col = 0; col < width; col += 128) {
    const int5 at = {col, t, 0, 0, 0};
    const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, x), SW_LINEAR);
    acc = hm_mac(v, fn, col, j, acc);
    if (do_sq) {
      sq = v_f32_mac_b(v.v1, v.v1, sq, 0);
      sq = v_f32_mac_b(v.v2, v.v2, sq, 0);
    }
  }
  hm_put(mixes, t, j, dsv4_all_add(acc));
  if (do_sq) {
    const int5 at = {t, 0, 0, 0, 0};
    v_f32_st_tnsr_partial(at, ms, dsv4_div(dsv4_all_add(sq), (float64)(float)width), 0, 0, 0);
  }
}

void main(tensor x, tensor fn, tensor mixes, tensor ms, int flags) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int width = get_dim_size(x, 0);
  const int tokens = get_dim_size(x, 1);
  const int nmix = get_dim_size(fn, 1);
  if (width <= 0 || (width & 127) != 0 || (int)get_dim_size(fn, 0) != width) return;
  const int t_end = end[1] < tokens ? end[1] : tokens;
  if (flags & 2) {
    const int j_end = end[0] < nmix ? end[0] : nmix;
    for (int j = begin[0]; j < j_end; ++j) {
      const int do_sq = (flags & 1) && (j == 0);
      for (int t = begin[1]; t < t_end; ++t) {
        hm_sweep_single(x, fn, mixes, ms, t, j, width, do_sq);
      }
    }
    return;
  }
  const int blocks = nmix / HM_BLOCK;
  const int b_end = end[0] < blocks ? end[0] : blocks;
  for (int jb = begin[0]; jb < b_end; ++jb) {
    const int do_sq = (flags & 1) && (jb == 0);
    for (int t = begin[1]; t < t_end;) {
      int nt = t_end - t;
      if (nt > HM_TBLK) nt = HM_TBLK;
      if (nt == 1) {
        const hm_acc a = hm_sweep(x, fn, t, jb * HM_BLOCK, width);
        hm_store(mixes, t, jb * HM_BLOCK, a);
        if (do_sq) {
          const int5 at = {t, 0, 0, 0, 0};
          v_f32_st_tnsr_partial(at, ms, dsv4_div(dsv4_all_add(a.sq), (float64)(float)width), 0, 0, 0);
        }
      } else {
        hm_sweep_tile(x, fn, mixes, ms, t, nt, jb * HM_BLOCK, width, do_sq);
      }
      t += nt;
    }
  }
}

