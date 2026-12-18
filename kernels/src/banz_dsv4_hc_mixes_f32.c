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

typedef struct {
  float64 a0, a1, a2, a3, a4, a5, a6, a7, sq;
} hm_acc;

// acc + x . fn[col .. col + 127, j] per lane, with x converted SW_LINEAR (v1 = values 0..63, v2 = 64..127).
static inline float64 hm_mac(float128 x, tensor fn, int col, int j, float64 acc) {
  const int5 lo = {col, j, 0, 0, 0};
  const int5 hi = {col + 64, j, 0, 0, 0};
  acc = v_f32_mac_b(x.v1, v_f32_ld_tnsr_b(lo, fn), acc, 0);
  return v_f32_mac_b(x.v2, v_f32_ld_tnsr_b(hi, fn), acc, 0);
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

void main(tensor x, tensor fn, tensor mixes, tensor ms, int flags) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int width = get_dim_size(x, 0);
  const int tokens = get_dim_size(x, 1);
  const int blocks = get_dim_size(fn, 1) / HM_BLOCK;
  if (width <= 0 || (width & 127) != 0 || (int)get_dim_size(fn, 0) != width) return;
  for (int t = begin[1]; t < end[1] && t < tokens; ++t) {
    for (int jb = begin[0]; jb < end[0] && jb < blocks; ++jb) {
      const hm_acc a = hm_sweep(x, fn, t, jb * HM_BLOCK, width);
      hm_store(mixes, t, jb * HM_BLOCK, a);
      if ((flags & 1) && jb == 0) {
        const int5 at = {t, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(at, ms, dsv4_div(dsv4_all_add(a.sq), (float64)(float)width), 0, 0, 0);
      }
    }
  }
}
