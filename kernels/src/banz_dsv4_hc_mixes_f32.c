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
#define HM_LD_FN(at, t) v_f32_ld_tnsr_b((at), (t), SW_L0CS)
#define HM_LD_X(at, t)  v_bf16_ld_tnsr_b((at), (t), SW_L0CS)
#else
#define HM_LD_FN(at, t) v_f32_ld_tnsr_b((at), (t))
#define HM_LD_X(at, t)  v_bf16_ld_tnsr_b((at), (t))
#endif

// Pack-4 butterfly reduction: dual group k holds the exact 64-lane sum of s_k (0-ULP identical to dsv4_all_add).
static inline float64 hm_pack4_dg(float64 s0, float64 s1, float64 s2, float64 s3) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  float64 p = s0;
  p = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p);
  p = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
  return v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);
}

static inline float128 hm_reduce_pair_dg(float64 p0, float64 p1,
                                         const uchar256 m4, const uchar256 m2, const uchar256 m1) {
  p0 = p0 + v_f32_mov_group_b(p0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  p1 = p1 + v_f32_mov_group_b(p1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  p0 = p0 + v_f32_shuffle_b(p0, m4, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m4, 0, 0);
  p0 = p0 + v_f32_shuffle_b(p0, m2, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m2, 0, 0);
  p0 = p0 + v_f32_shuffle_b(p0, m1, 0, 0);
  p1 = p1 + v_f32_shuffle_b(p1, m1, 0, 0);
  const float128 out = {p0, p1};
  return out;
}

// Lane partial sums of the 8 mixes of block j0 (and of the squares) for token t.
// Splits lo (col) and hi (col+64) MAC waves so all 9 accumulators are independent (> 4-cycle RAW distance),
// avoiding paired-D register-copy stalls while overlapping SW_L0CS fn loads on the LOAD slot.
static inline hm_acc hm_sweep(tensor x, tensor fn, int t, int j0, int width) {
  hm_acc a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 128) {
    const float128 v = convert_bfloat128_to_float128(HM_LD_X(((int5){col, t, 0, 0, 0}), x), SW_LINEAR);
    const int c_hi = col + 64;
    const float64 f0l = HM_LD_FN(((int5){col, j0 + 0, 0, 0, 0}), fn);
    const float64 f1l = HM_LD_FN(((int5){col, j0 + 1, 0, 0, 0}), fn);
    const float64 f2l = HM_LD_FN(((int5){col, j0 + 2, 0, 0, 0}), fn);
    const float64 f3l = HM_LD_FN(((int5){col, j0 + 3, 0, 0, 0}), fn);
    const float64 f4l = HM_LD_FN(((int5){col, j0 + 4, 0, 0, 0}), fn);
    const float64 f5l = HM_LD_FN(((int5){col, j0 + 5, 0, 0, 0}), fn);
    const float64 f6l = HM_LD_FN(((int5){col, j0 + 6, 0, 0, 0}), fn);
    const float64 f7l = HM_LD_FN(((int5){col, j0 + 7, 0, 0, 0}), fn);
    const float64 f0h = HM_LD_FN(((int5){c_hi, j0 + 0, 0, 0, 0}), fn);
    const float64 f1h = HM_LD_FN(((int5){c_hi, j0 + 1, 0, 0, 0}), fn);
    const float64 f2h = HM_LD_FN(((int5){c_hi, j0 + 2, 0, 0, 0}), fn);
    const float64 f3h = HM_LD_FN(((int5){c_hi, j0 + 3, 0, 0, 0}), fn);
    a.a0 = v_f32_mac_b(v.v1, f0l, a.a0, 0);
    a.a1 = v_f32_mac_b(v.v1, f1l, a.a1, 0);
    a.a2 = v_f32_mac_b(v.v1, f2l, a.a2, 0);
    a.a3 = v_f32_mac_b(v.v1, f3l, a.a3, 0);
    const float64 f4h = HM_LD_FN(((int5){c_hi, j0 + 4, 0, 0, 0}), fn);
    const float64 f5h = HM_LD_FN(((int5){c_hi, j0 + 5, 0, 0, 0}), fn);
    const float64 f6h = HM_LD_FN(((int5){c_hi, j0 + 6, 0, 0, 0}), fn);
    const float64 f7h = HM_LD_FN(((int5){c_hi, j0 + 7, 0, 0, 0}), fn);
    a.a4 = v_f32_mac_b(v.v1, f4l, a.a4, 0);
    a.a5 = v_f32_mac_b(v.v1, f5l, a.a5, 0);
    a.a6 = v_f32_mac_b(v.v1, f6l, a.a6, 0);
    a.a7 = v_f32_mac_b(v.v1, f7l, a.a7, 0);
    a.sq = v_f32_mac_b(v.v1, v.v1, a.sq, 0);
    a.a0 = v_f32_mac_b(v.v2, f0h, a.a0, 0);
    a.a1 = v_f32_mac_b(v.v2, f1h, a.a1, 0);
    a.a2 = v_f32_mac_b(v.v2, f2h, a.a2, 0);
    a.a3 = v_f32_mac_b(v.v2, f3h, a.a3, 0);
    a.a4 = v_f32_mac_b(v.v2, f4h, a.a4, 0);
    a.a5 = v_f32_mac_b(v.v2, f5h, a.a5, 0);
    a.a6 = v_f32_mac_b(v.v2, f6h, a.a6, 0);
    a.a7 = v_f32_mac_b(v.v2, f7h, a.a7, 0);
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
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);
  float64 p0 = hm_pack4_dg(a.a0, a.a1, a.a2, a.a3);
  float64 p1 = hm_pack4_dg(a.a4, a.a5, a.a6, a.a7);
  const float128 rp = hm_reduce_pair_dg(p0, p1, m4, m2, m1);
  p0 = rp.v1;
  p1 = rp.v2;
  hm_put(mixes, t, j0 + 0, p0);
  hm_put(mixes, t, j0 + 1, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0));
  hm_put(mixes, t, j0 + 2, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
  hm_put(mixes, t, j0 + 3, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0));
  hm_put(mixes, t, j0 + 4, p1);
  hm_put(mixes, t, j0 + 5, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0));
  hm_put(mixes, t, j0 + 6, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
  hm_put(mixes, t, j0 + 7, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0));
}

// Tile up to HM_TBLK tokens for one 8-mix block j0, loading each fn[col..col+127, j] once per tile
// while preserving exact per-lane col = 0, 128, 256, ... accumulation order (bit-exact with hm_sweep).
static inline void hm_sweep_tile(tensor x, tensor fn, tensor mixes, tensor ms, int t0, int nt, int j0, int width,
                                 int do_sq) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < HM_BLOCK; ++j) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < nt; ++i) g_acc[j * HM_TBLK + i] = 0.0f;
  }
  if (do_sq) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < nt; ++i) g_sq[i] = 0.0f;
  }
  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 128) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < nt; ++i) {
      const int5 at = {col, t0 + i, 0, 0, 0};
      const float128 v = convert_bfloat128_to_float128(HM_LD_X(at, x), SW_LINEAR);
      g_xv1[i] = v.v1;
      g_xv2[i] = v.v2;
      if (do_sq) {
        float64 sq = g_sq[i];
        sq = v_f32_mac_b(v.v1, v.v1, sq, 0);
        g_sq[i] = v_f32_mac_b(v.v2, v.v2, sq, 0);
      }
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < HM_BLOCK; ++j) {
      const int5 lo = {col, j0 + j, 0, 0, 0};
      const int5 hi = {col + 64, j0 + j, 0, 0, 0};
      const float64 flo = HM_LD_FN(lo, fn);
      const float64 fhi = HM_LD_FN(hi, fn);
      const int base = j * HM_TBLK;
      int i = 0;
      #pragma clang loop unroll(disable)
      for (; i + 3 < nt; i += 4) {
        float64 a0 = g_acc[base + i + 0], a1 = g_acc[base + i + 1];
        float64 a2 = g_acc[base + i + 2], a3 = g_acc[base + i + 3];
        a0 = v_f32_mac_b(g_xv1[i + 0], flo, a0, 0);
        a1 = v_f32_mac_b(g_xv1[i + 1], flo, a1, 0);
        a2 = v_f32_mac_b(g_xv1[i + 2], flo, a2, 0);
        a3 = v_f32_mac_b(g_xv1[i + 3], flo, a3, 0);
        a0 = v_f32_mac_b(g_xv2[i + 0], fhi, a0, 0);
        a1 = v_f32_mac_b(g_xv2[i + 1], fhi, a1, 0);
        a2 = v_f32_mac_b(g_xv2[i + 2], fhi, a2, 0);
        a3 = v_f32_mac_b(g_xv2[i + 3], fhi, a3, 0);
        g_acc[base + i + 0] = a0; g_acc[base + i + 1] = a1;
        g_acc[base + i + 2] = a2; g_acc[base + i + 3] = a3;
      }
      #pragma clang loop unroll(disable)
      for (; i < nt; ++i) {
        float64 acc = g_acc[base + i];
        acc = v_f32_mac_b(g_xv1[i], flo, acc, 0);
        g_acc[base + i] = v_f32_mac_b(g_xv2[i], fhi, acc, 0);
      }
    }
  }
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < nt; ++i) {
    const int t = t0 + i;
    float64 p0 = hm_pack4_dg(g_acc[0 * HM_TBLK + i], g_acc[1 * HM_TBLK + i],
                             g_acc[2 * HM_TBLK + i], g_acc[3 * HM_TBLK + i]);
    float64 p1 = hm_pack4_dg(g_acc[4 * HM_TBLK + i], g_acc[5 * HM_TBLK + i],
                             g_acc[6 * HM_TBLK + i], g_acc[7 * HM_TBLK + i]);
    const float128 rp = hm_reduce_pair_dg(p0, p1, m4, m2, m1);
  p0 = rp.v1;
  p1 = rp.v2;
    hm_put(mixes, t, j0 + 0, p0);
    hm_put(mixes, t, j0 + 1, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0));
    hm_put(mixes, t, j0 + 2, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
    hm_put(mixes, t, j0 + 3, v_f32_mov_dual_group_all_b(p0, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0));
    hm_put(mixes, t, j0 + 4, p1);
    hm_put(mixes, t, j0 + 5, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0));
    hm_put(mixes, t, j0 + 6, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
    hm_put(mixes, t, j0 + 7, v_f32_mov_dual_group_all_b(p1, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0));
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
  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 128) {
    const float128 v = convert_bfloat128_to_float128(HM_LD_X(((int5){col, t, 0, 0, 0}), x), SW_LINEAR);
    const float64 flo = HM_LD_FN(((int5){col, j, 0, 0, 0}), fn);
    const float64 fhi = HM_LD_FN(((int5){col + 64, j, 0, 0, 0}), fn);
    acc = v_f32_mac_b(v.v1, flo, acc, 0);
    if (do_sq) {
      sq = v_f32_mac_b(v.v1, v.v1, sq, 0);
    }
    acc = v_f32_mac_b(v.v2, fhi, acc, 0);
    if (do_sq) {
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

