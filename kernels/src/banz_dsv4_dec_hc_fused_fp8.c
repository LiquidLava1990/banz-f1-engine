// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Compact Decode Fused mHC Post-Residual + Pre-Collapse + RMSNorm + FP8_143 Quant
// (`kernels/src/banz_dsv4_dec_hc_fused_fp8.c`).
//
// Single-launch decode kernel designed to read BF16 sublayer outputs directly from PCIe-mapped
// `fast_ar_recv_va` (zero `memcpy_h2d`) or HBM, update the 4-stream hyper-connection residual
// in-place, compute the updated 4-stream mean-square or rrms for the next `hc_mixes` MME, and
// optionally collapse with `next_pre` in registers + RMSNorm + single-rounded `FP8_143` quant
// (clamped to `[-240.0f, 240.0f]`) + FP32 `row_scale` for `qkv_a` / `shared_up` / `router` MME.
//
// Execution Modes (SRF 0 `mode`):
//   - mode == 0 (Post-Residual Scatter + Updated 4-Stream MS / RRMS):
//       Updates `x_streams[k, 0..3, r]` in-place from `h_sub[k, r]` (`fast_ar_recv_va` or HBM),
//       `hc_post`, and `hc_res`, and writes `ms` (default) or `rrms = rsqrt(ms + rms_eps)`
//       (when `flags & HCF_FLAG_EMIT_RRMS`) to `ms_or_rrms`.
//       `next_pre`, `norm_w`, `out_norm`, `out_f8`, `out_scale` are untouched.
//   - mode == 1 (Pre-Collapse + RMSNorm + FP8_143 Quant):
//       Collapses `x_streams[k, 0..3, r]` using `next_pre`, applies RMSNorm (`norm_w`, `norm_eps`),
//       optionally emits BF16 `out_norm` (`flags & HCF_FLAG_WRITE_NORM`), and writes native Gaudi 2
//       `FP8_143` codes (`out_f8`, clamped to `[-240.0f, 240.0f]`) + FP32 `out_scale`.
//       `h_sub`, `hc_post`, `hc_res`, `ms_or_rrms` are untouched.
//   - mode == 2 (Single-Launch Fused Post-Residual + MS/RRMS + Pre-Collapse + RMSNorm + FP8_143):
//       Combines Modes 0 and 1 in ONE TPC launch with ZERO HBM re-read of the 4-stream state:
//       updates `x_streams` in-place, accumulates updated 4-stream `ms`/`rrms`, collapses updated
//       BF16 streams with `next_pre` in registers, caches collapsed row in VLM, and emits RMSNorm +
//       `FP8_143` + `out_scale` (+ optional BF16 `out_norm`).
//
// Flags Bitfield (SRF 1 `flags`):
//   - bit 0 (1):  HCF_FLAG_EMIT_RRMS      Emit `rsqrt(ms + rms_eps)` instead of raw `ms`
//   - bit 1 (2):  HCF_FLAG_WRITE_NORM     Also store BF16 RMSNorm output to `out_norm` (modes 1, 2)
//   - bit 2 (4):  HCF_FLAG_COEFF_CHAN     `hc_post`/`next_pre` are `[4, R]` and `hc_res` is `[16, R]`
//                                         (default 0 = token-fastest `[R, 4]` and `[R, 16]`)
//   - bit 3 (8):  HCF_FLAG_POW2_SCALE     Use tight power-of-2 FP8 row scale instead of linear `amax/240`
//   - bit 4 (16): HCF_FLAG_SKIP_MS        Skip writing `ms_or_rrms` (modes 0, 2)
//   - bit 5 (32): HCF_FLAG_POST_BCAST     Identity `hc_res` (`y_i = x_i + post_i * h_sub`, modes 0, 2)
//   - bit 6 (64): HCF_FLAG_DIRECT_RX_4    Direct-RX 4-bank AR fold: `h_sub` is 3D BF16 `[H, R, 4]`
//                                         (arbitrary dim_2_stride, e.g. 60 KiB contiguous or 64 KiB
//                                         small_rx_bank); computes canonical `bf16_rhne((((r0+r1)+r2)+r3))`
//                                         in FP32 inside registers (0-ULP vs `banz_roce_reduce_bf16`).
//   - bit 7 (128): HCF_FLAG_DIRECT_RX_3P  Direct-RX 1-self + 3-peer RoCE kSob AR fold: `h_sub` (T1) is
//                                         2D BF16 `[H, R]` self partial, `h_peers` (T10) is 3D BF16
//                                         `[H, R, 3]` contiguous peer RX banks in ascending peer order,
//                                         and bits [9:8] carry `local_rank in [0..3]`. Computes exact
//                                         canonical `bf16_rhne((((r0+r1)+r2)+r3))` in registers (0-ULP).
//
// Tensors (10 tensors baseline; optional trailing T10 `h_peers` accessed ONLY when DIRECT_RX_3P):
//   0 x_streams   BF16 [H, 4, R]        4-stream residual state (H % 128 == 0, H <= 8192; in-place)
//   1 h_sub       BF16 [H, R] or [H, R, 4] Sublayer BF16 output (or 4 Direct-RX banks / self partial; unread mode 1)
//   2 hc_post     FP32 [R, 4] or [4, R] Post-scatter weights (unread mode 1)
//   3 hc_res      FP32 [R,16] or [16,R] 4x4 Sinkhorn mixing matrix [j*4 + i] (unread mode 1 / bcast)
//   4 next_pre    FP32 [R, 4] or [4, R] Pre-collapse weights (unread mode 0)
//   5 norm_w      BF16 [H]              RMSNorm gamma weight (unread mode 0)
//   6 ms_or_rrms  FP32 [R] or [1, R]    Updated 4-stream ms or rrms (unread mode 1 or SKIP_MS)
//   7 out_norm    BF16 [H, R]           Optional BF16 normed output (written iff WRITE_NORM && mode != 0)
//   8 out_f8      FP8  [H, R]           Native Gaudi 2 FP8_143 activation codes (modes 1, 2)
//   9 out_scale   FP32 [R] or [1, R]    Per-row FP32 activation scale (modes 1, 2)
//  10 h_peers     BF16 [H, R, 3]        Optional 3 contiguous peer RX banks (accessed ONLY when DIRECT_RX_3P)
//
// SRFs (5 scalar arguments):
//   0 mode        int    0 = post+ms/rrms, 1 = pre+norm+fp8, 2 = full fused post+ms/rrms+pre+norm+fp8
//   1 flags       int    HCF_FLAG_* bitmask
//   2 rms_eps     float  Epsilon for 4-stream rrms (e.g., 1e-20f)
//   3 norm_eps    float  Epsilon for RMSNorm (e.g., 1e-6f)
//   4 num_rows    int    <= 0: use `get_dim_size(x_streams, 2)`, else clamped to dim 2
//
// Index Space / Grid Geometry:
//   dim 0 = token row `r in [0, R)`: `grid = {R, 1, 1}`, `box = {ceil(R / 24), 1, 1}`.
//
// Hardware Hygiene:
//   - `.text <= 32 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 0 VLM spills,
//     NEVER `SW_L0CS` on stores.

#pragma clang fp contract(off)

#include "tpc_math_safe.h"

#define HCF_FLAG_EMIT_RRMS   (1 << 0)
#define HCF_FLAG_WRITE_NORM  (1 << 1)
#define HCF_FLAG_COEFF_CHAN  (1 << 2)
#define HCF_FLAG_POW2_SCALE  (1 << 3)
#define HCF_FLAG_SKIP_MS     (1 << 4)
#define HCF_FLAG_POST_BCAST  (1 << 5)
#define HCF_FLAG_DIRECT_RX_4      (1 << 6)
#define HCF_FLAG_DIRECT_RX_3P     (1 << 7)
#define HCF_FLAG_LOCAL_RANK_SHIFT 8
#define HCF_FLAG_LOCAL_RANK_MASK  (3 << HCF_FLAG_LOCAL_RANK_SHIFT)

#define HCF_MAX_TILES        64
#define HCF_FP8_MAX          240.0f
#define HCF_INV_FP8_MAX      (1.0f / 240.0f)
#define HCF_AMAX_FLOOR       1.0e-30f

#define HCF_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// 38 KiB static VLM (fits comfortably inside Gaudi 2 64 KiB VLM with 0 spills).
#ifndef BANZ_HCF_NO_MAIN
static __local__ bfloat128 g_hcf_y[HCF_MAX_TILES];
static __local__ bfloat128 g_hcf_w[HCF_MAX_TILES];
#endif
static __local__ float64   g_hcf_res_v[16];
static __local__ float64   g_hcf_qp_v[8];

static inline uchar256 hcf_xor_mask(const uint64 g, const unsigned int bit) {
  return (uchar256)((128u + (g ^ bit)) * 0x01010101u);
}

// Pure-VPU 6-step butterfly sum reduction across all 64 lanes.
static inline float64 hcf_reduce_sum(float64 x,
                                     const uchar256 m4,
                                     const uchar256 m2,
                                     const uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, HCF_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, x);
  x = x + v_f32_shuffle_b(x, m2, 0, x);
  return x + v_f32_shuffle_b(x, m1, 0, x);
}

// Pure-VPU 6-step butterfly max reduction across all 64 lanes.
static inline float64 hcf_reduce_max(float64 x,
                                     const uchar256 m4,
                                     const uchar256 m2,
                                     const uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, HCF_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, x));
}

// Flush NaN and +-Inf FP32 lanes to 0.0f.
static inline float64 hcf_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Store a single FP32 value at row `r` of either a 1D `[R]` or 2D `[1, R]` tensor (4B partial, zero false sharing).
static inline void hcf_store_row_f32(tensor t, const int r, const int is_2d, const float64 v) {
  const int5 dst = is_2d ? (int5){0, r, 0, 0, 0} : (int5){r, 0, 0, 0, 0};
  v_f32_st_tnsr_partial(dst, t, v, 0, 0, 0);
}

// Load scalar coefficient at `(row r, channel c)` supporting both token-fastest `[R, C]` and channel-fastest `[C, R]`.
static inline float hcf_ld_coeff(tensor t, const int r, const int c, const int chan_fast) {
  const int5 at = chan_fast ? (int5){c, r, 0, 0, 0} : (int5){r, c, 0, 0, 0};
  return s_f32_ld_g(gen_addr(at, t));
}

// Single-rounded FP32 -> round-to-odd BF16 (`SW_RZ`) paired conversion for exact RHNE `fp8_143`.
static inline bfloat128 hcf_f32_rto_bf16(const float64 v1, const float64 v2) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v1, -HCF_FP8_MAX), HCF_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v2, -HCF_FP8_MAX), HCF_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Load post + res (and optional pre) broadcast vectors into VLM for row `r`.
static inline void hcf_load_row_coeffs(tensor hc_post,
                                       tensor hc_res,
                                       tensor next_pre,
                                       const int r,
                                       const int do_post,
                                       const int do_pre,
                                       const int bcast_only,
                                       const int chan_fast) {
  if (do_post) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
      g_hcf_qp_v[i] = (float64)hcf_ld_coeff(hc_post, r, i, chan_fast);
    }
    if (!bcast_only) {
      #pragma clang loop unroll(disable)
      for (int idx = 0; idx < 16; ++idx) {
        g_hcf_res_v[idx] = (float64)hcf_ld_coeff(hc_res, r, idx, chan_fast);
      }
    }
  }
  if (do_pre) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
      g_hcf_qp_v[4 + i] = (float64)hcf_ld_coeff(next_pre, r, i, chan_fast);
    }
  }
}

#ifndef HCF_COLLAPSE_HALF
#define HCF_COLLAPSE_HALF(X0, X1, X2, X3, P0, P1, P2, P3) \
  v_f32_mac_b((X3), (P3), v_f32_mac_b((X2), (P2), v_f32_mac_b((X1), (P1), (X0) * (P0), 0), 0), 0)
#endif

typedef struct {
  bfloat128 collapsed;
  float128  xsq;
} hcf_tile_res_t;

// Update one 128-element slice of all 4 streams in-place, accumulate 4-stream sum-of-squares,
// and optionally collapse the updated BF16 streams with `next_pre` in registers.
static inline hcf_tile_res_t hcf_update_tile128(tensor x_streams,
                                                tensor h_sub,
                                                tensor h_peers,
                                                const int col,
                                                const int r,
                                                const int bcast_only,
                                                const int direct_rx_4,
                                                const int direct_rx_3p,
                                                const int local_rank,
                                                const int do_ms,
                                                const int do_collapse,
                                                float128 xsq) {
  const int5 ix0 = {col, 0, r, 0, 0};
  const int5 ix1 = {col, 1, r, 0, 0};
  const int5 ix2 = {col, 2, r, 0, 0};
  const int5 ix3 = {col, 3, r, 0, 0};

  float128 hv;
  if (direct_rx_4) {
    const float128 r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h_sub, SW_L0CS));
    const float128 r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 1, 0, 0}, h_sub, SW_L0CS));
    const float128 r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 2, 0, 0}, h_sub, SW_L0CS));
    const float128 r3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 3, 0, 0}, h_sub, SW_L0CS));
    float128 acc = {r0.v1 + r1.v1, r0.v2 + r1.v2};
    acc.v1 = acc.v1 + r2.v1;
    acc.v2 = acc.v2 + r2.v2;
    acc.v1 = acc.v1 + r3.v1;
    acc.v2 = acc.v2 + r3.v2;
    hv = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(acc, SW_RHNE));
  } else if (direct_rx_3p) {
    const float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h_sub, SW_L0CS));
    const float128 p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h_peers, SW_L0CS));
    const float128 p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 1, 0, 0}, h_peers, SW_L0CS));
    const float128 p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 2, 0, 0}, h_peers, SW_L0CS));
    float128 r0, r1, r2, r3;
    if (local_rank == 0) {
      r0 = sv; r1 = p0; r2 = p1; r3 = p2;
    } else if (local_rank == 1) {
      r0 = p0; r1 = sv; r2 = p1; r3 = p2;
    } else if (local_rank == 2) {
      r0 = p0; r1 = p1; r2 = sv; r3 = p2;
    } else {
      r0 = p0; r1 = p1; r2 = p2; r3 = sv;
    }
    float128 acc = {r0.v1 + r1.v1, r0.v2 + r1.v2};
    acc.v1 = acc.v1 + r2.v1;
    acc.v2 = acc.v2 + r2.v2;
    acc.v1 = acc.v1 + r3.v1;
    acc.v2 = acc.v2 + r3.v2;
    hv = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(acc, SW_RHNE));
  } else {
    hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h_sub));
  }
  const float128 s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix0, x_streams));
  const float128 s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix1, x_streams));
  const float128 s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix2, x_streams));
  const float128 s3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix3, x_streams));

  float64 a0, a1, a2, a3;
  float64 b0, b1, b2, b3;

  if (bcast_only) {
    a0 = s0.v1; a1 = s1.v1; a2 = s2.v1; a3 = s3.v1;
    b0 = s0.v2; b1 = s1.v2; b2 = s2.v2; b3 = s3.v2;
  } else {
    const float64 c0  = g_hcf_res_v[0],  c1  = g_hcf_res_v[1],  c2  = g_hcf_res_v[2],  c3  = g_hcf_res_v[3];
    a0 = s0.v1 * c0; a1 = s0.v1 * c1; a2 = s0.v1 * c2; a3 = s0.v1 * c3;
    b0 = s0.v2 * c0; b1 = s0.v2 * c1; b2 = s0.v2 * c2; b3 = s0.v2 * c3;

    const float64 c4  = g_hcf_res_v[4],  c5  = g_hcf_res_v[5],  c6  = g_hcf_res_v[6],  c7  = g_hcf_res_v[7];
    a0 = v_f32_mac_b(s1.v1, c4, a0, 0); a1 = v_f32_mac_b(s1.v1, c5, a1, 0);
    a2 = v_f32_mac_b(s1.v1, c6, a2, 0); a3 = v_f32_mac_b(s1.v1, c7, a3, 0);
    b0 = v_f32_mac_b(s1.v2, c4, b0, 0); b1 = v_f32_mac_b(s1.v2, c5, b1, 0);
    b2 = v_f32_mac_b(s1.v2, c6, b2, 0); b3 = v_f32_mac_b(s1.v2, c7, b3, 0);

    const float64 c8  = g_hcf_res_v[8],  c9  = g_hcf_res_v[9],  c10 = g_hcf_res_v[10], c11 = g_hcf_res_v[11];
    a0 = v_f32_mac_b(s2.v1, c8, a0, 0); a1 = v_f32_mac_b(s2.v1, c9, a1, 0);
    a2 = v_f32_mac_b(s2.v1, c10, a2, 0); a3 = v_f32_mac_b(s2.v1, c11, a3, 0);
    b0 = v_f32_mac_b(s2.v2, c8, b0, 0); b1 = v_f32_mac_b(s2.v2, c9, b1, 0);
    b2 = v_f32_mac_b(s2.v2, c10, b2, 0); b3 = v_f32_mac_b(s2.v2, c11, b3, 0);

    const float64 c12 = g_hcf_res_v[12], c13 = g_hcf_res_v[13], c14 = g_hcf_res_v[14], c15 = g_hcf_res_v[15];
    a0 = v_f32_mac_b(s3.v1, c12, a0, 0); a1 = v_f32_mac_b(s3.v1, c13, a1, 0);
    a2 = v_f32_mac_b(s3.v1, c14, a2, 0); a3 = v_f32_mac_b(s3.v1, c15, a3, 0);
    b0 = v_f32_mac_b(s3.v2, c12, b0, 0); b1 = v_f32_mac_b(s3.v2, c13, b1, 0);
    b2 = v_f32_mac_b(s3.v2, c14, b2, 0); b3 = v_f32_mac_b(s3.v2, c15, b3, 0);
  }

  const float64 q0 = g_hcf_qp_v[0], q1 = g_hcf_qp_v[1], q2 = g_hcf_qp_v[2], q3 = g_hcf_qp_v[3];
  const bfloat128 xb0 = convert_float128_to_bfloat128(
      (float128){v_f32_mac_b(hv.v1, q0, a0, 0), v_f32_mac_b(hv.v2, q0, b0, 0)}, SW_RHNE);
  const bfloat128 xb1 = convert_float128_to_bfloat128(
      (float128){v_f32_mac_b(hv.v1, q1, a1, 0), v_f32_mac_b(hv.v2, q1, b1, 0)}, SW_RHNE);
  const bfloat128 xb2 = convert_float128_to_bfloat128(
      (float128){v_f32_mac_b(hv.v1, q2, a2, 0), v_f32_mac_b(hv.v2, q2, b2, 0)}, SW_RHNE);
  const bfloat128 xb3 = convert_float128_to_bfloat128(
      (float128){v_f32_mac_b(hv.v1, q3, a3, 0), v_f32_mac_b(hv.v2, q3, b3, 0)}, SW_RHNE);

  v_bf16_st_tnsr(ix0, x_streams, xb0, 0);
  v_bf16_st_tnsr(ix1, x_streams, xb1, 0);
  v_bf16_st_tnsr(ix2, x_streams, xb2, 0);
  v_bf16_st_tnsr(ix3, x_streams, xb3, 0);

  if (do_ms) {
    xsq = v_bf16_mac_acc32_b(xb0, xb0, xsq);
    xsq = v_bf16_mac_acc32_b(xb1, xb1, xsq);
    xsq = v_bf16_mac_acc32_b(xb2, xb2, xsq);
    xsq = v_bf16_mac_acc32_b(xb3, xb3, xsq);
  }

  hcf_tile_res_t out;
  out.xsq = xsq;
  if (do_collapse) {
    const float128 xf0 = v_convert_bf16_to_f32_all_b(xb0);
    const float128 xf1 = v_convert_bf16_to_f32_all_b(xb1);
    const float128 xf2 = v_convert_bf16_to_f32_all_b(xb2);
    const float128 xf3 = v_convert_bf16_to_f32_all_b(xb3);
    const float64 p0 = g_hcf_qp_v[4], p1 = g_hcf_qp_v[5], p2 = g_hcf_qp_v[6], p3 = g_hcf_qp_v[7];
    float128 col_f;
    col_f.v1 = HCF_COLLAPSE_HALF(xf0.v1, xf1.v1, xf2.v1, xf3.v1, p0, p1, p2, p3);
    col_f.v2 = HCF_COLLAPSE_HALF(xf0.v2, xf1.v2, xf2.v2, xf3.v2, p0, p1, p2, p3);
    out.collapsed = convert_float128_to_bfloat128(col_f, SW_RHNE);
  } else {
    out.collapsed = (bfloat128)(bf16)0.0f;
  }
  return out;
}

// Collapse one 128-element slice of 4 streams in Mode 1 (read-only `x_streams`).
static inline bfloat128 hcf_collapse_tile128(tensor x_streams, const int col, const int r) {
  const float128 xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, r, 0, 0}, x_streams, SW_L0CS));
  const float128 xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 1, r, 0, 0}, x_streams, SW_L0CS));
  const float128 xf2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 2, r, 0, 0}, x_streams, SW_L0CS));
  const float128 xf3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 3, r, 0, 0}, x_streams, SW_L0CS));
  const float64 p0 = g_hcf_qp_v[4], p1 = g_hcf_qp_v[5], p2 = g_hcf_qp_v[6], p3 = g_hcf_qp_v[7];
  float128 col_f;
  col_f.v1 = v_f32_mac_b(xf3.v1, p3, v_f32_mac_b(xf2.v1, p2, v_f32_mac_b(xf1.v1, p1, xf0.v1 * p0, 0), 0), 0);
  col_f.v2 = v_f32_mac_b(xf3.v2, p3, v_f32_mac_b(xf2.v2, p2, v_f32_mac_b(xf1.v2, p1, xf0.v2 * p0, 0), 0), 0);
  return convert_float128_to_bfloat128(col_f, SW_RHNE);
}

#ifndef BANZ_HCF_NO_MAIN
// Pass 2: RMSNorm + optional BF16 write + single-rounded `FP8_143` quant from VLM `g_hcf_y` & `g_hcf_w`.
static inline void hcf_emit_norm_fp8(tensor out_norm,
                                     tensor out_f8,
                                     tensor out_scale,
                                     const int r,
                                     const int n_tiles,
                                     const int write_norm,
                                     const int pow2_scale,
                                     const int sc_is_2d,
                                     const float64 rrms,
                                     const float64 mx_v) {
  const float64 amax   = hcf_sanitize_f32(mx_v * rrms);
  const float64 raw_sc = v_f32_max_b(amax, (float64)HCF_AMAX_FLOOR) * (float64)HCF_INV_FP8_MAX;
  float64 scale;
  float64 inv_scale;
  if (pow2_scale) {
    const uint64 su = ((uint64)raw_sc + 0x007FFFFFu) & 0x7F800000u;
    scale           = (float64)su;
    inv_scale       = (float64)((uint64)0x7F000000u - su);
  } else {
    scale     = raw_sc;
    inv_scale = tpc_rcp_nonneg_f32(scale);
  }
  hcf_store_row_f32(out_scale, r, sc_is_2d, scale);

  const float64 comb_s = rrms * inv_scale;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n_tiles; t += 2) {
    const int col    = t << 7;
    const int has_hi = (t + 1 < n_tiles) ? 1 : 0;
    const float128 a  = v_convert_bf16_to_f32_all_b(g_hcf_y[t]);
    const float128 wa = v_convert_bf16_to_f32_all_b(g_hcf_w[t]);
    const int t_hi    = has_hi ? (t + 1) : t;
    const float128 b  = v_convert_bf16_to_f32_all_b(g_hcf_y[t_hi]);
    const float128 wb = v_convert_bf16_to_f32_all_b(g_hcf_w[t_hi]);

    bfloat128 q0, q1;
    if (write_norm) {
      const float128 na_f = {(a.v1 * rrms) * wa.v1, (a.v2 * rrms) * wa.v2};
      const float128 nb_f = {(b.v1 * rrms) * wb.v1, (b.v2 * rrms) * wb.v2};
      const bfloat128 na  = convert_float128_to_bfloat128(na_f, SW_RHNE);
      const bfloat128 nb  = convert_float128_to_bfloat128(nb_f, SW_RHNE);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out_norm, na, 0);
      if (has_hi) {
        v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, out_norm, nb, 0);
      }
      const float128 fa = v_convert_bf16_to_f32_all_b(na);
      const float128 fb = v_convert_bf16_to_f32_all_b(nb);
      q0 = hcf_f32_rto_bf16(fa.v1 * inv_scale, fa.v2 * inv_scale);
      q1 = hcf_f32_rto_bf16(fb.v1 * inv_scale, fb.v2 * inv_scale);
    } else {
      q0 = hcf_f32_rto_bf16((a.v1 * wa.v1) * comb_s, (a.v2 * wa.v2) * comb_s);
      q1 = hcf_f32_rto_bf16((b.v1 * wb.v1) * comb_s, (b.v2 * wb.v2) * comb_s);
    }

    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (has_hi) {
      v_f8_st_tnsr((int5){col, r, 0, 0, 0}, out_f8, mf, 0);
    } else {
      v_f8_st_tnsr_partial((int5){col, r, 0, 0, 0}, out_f8, mf, 127, 0, 0);
    }
  }
}

void main(tensor x_streams,
          tensor h_sub,
          tensor hc_post,
          tensor hc_res,
          tensor next_pre,
          tensor norm_w,
          tensor ms_or_rrms,
          tensor out_norm,
          tensor out_f8,
          tensor out_scale,
          tensor h_peers,
          int mode,
          int flags,
          float rms_eps,
          float norm_eps,
          int num_rows) {
  if (mode < 0 || mode > 2) return;

  const int H = (int)get_dim_size(x_streams, 0);
  const int R_cap = (int)get_dim_size(x_streams, 2);
  if (H <= 0 || (H & 127) != 0 || R_cap <= 0) return;

  const int n_tiles = H >> 7;
  if (mode != 0 && n_tiles > HCF_MAX_TILES) return;

  const int R = (num_rows > 0 && num_rows < R_cap) ? num_rows : R_cap;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = s_i32_max(beg[0], 0);
  const int r_end = s_i32_min(end[0], R);
  if (r_beg >= r_end) return;

  const int emit_rrms  = (flags & HCF_FLAG_EMIT_RRMS)  ? 1 : 0;
  const int write_norm = (flags & HCF_FLAG_WRITE_NORM) ? 1 : 0;
  const int chan_fast  = (flags & HCF_FLAG_COEFF_CHAN) ? 1 : 0;
  const int pow2_scale = (flags & HCF_FLAG_POW2_SCALE) ? 1 : 0;
  const int do_post    = (mode != 1) ? 1 : 0;
  const int do_pre     = (mode != 0) ? 1 : 0;
  const int do_ms       = (do_post && !(flags & HCF_FLAG_SKIP_MS)) ? 1 : 0;
  const int bcast_only  = (flags & HCF_FLAG_POST_BCAST) ? 1 : 0;
  const int direct_rx_4  = (flags & HCF_FLAG_DIRECT_RX_4) ? 1 : 0;
  const int direct_rx_3p = (flags & HCF_FLAG_DIRECT_RX_3P) ? 1 : 0;
  const int local_rank   = (flags & HCF_FLAG_LOCAL_RANK_MASK) >> HCF_FLAG_LOCAL_RANK_SHIFT;
  if (do_post && direct_rx_4 && direct_rx_3p) return;
  if (do_post && direct_rx_4 && (int)get_dim_size(h_sub, 2) < 4) return;
  if (do_post && direct_rx_3p && (int)get_dim_size(h_peers, 2) < 3) return;

  const int ms_is_2d = (do_ms && (int)get_dim_size(ms_or_rrms, 1) > 1) ? 1 : 0;
  const int sc_is_2d = (do_pre && (int)get_dim_size(out_scale, 1) > 1) ? 1 : 0;

  const float inv_h  = 1.0f / (float)H;
  const float inv_4h = 0.25f * inv_h;

  const uint64 g    = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = hcf_xor_mask(g, 4u);
  const uchar256 m2 = hcf_xor_mask(g, 2u);
  const uchar256 m1 = hcf_xor_mask(g, 1u);

  const int multi_row = ((r_end - r_beg) > 1) ? 1 : 0;
  if (do_pre && multi_row) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; ++t) {
      g_hcf_w[t] = v_bf16_ld_tnsr_b((int5){t << 7, 0, 0, 0, 0}, norm_w);
    }
  }

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    hcf_load_row_coeffs(hc_post, hc_res, next_pre, r, do_post, do_pre, bcast_only, chan_fast);

    float128 sq  = {(float64)0.0f, (float64)0.0f};
    float128 xsq = {(float64)0.0f, (float64)0.0f};
    float64  mx  = (float64)0.0f;

    // Unified single-copy tile sweep across Modes 0, 1, and 2 (keeps .text compact & I-cache hot).
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; ++t) {
      const int col = t << 7;
      bfloat128 b0;
      if (do_post) {
        const hcf_tile_res_t res = hcf_update_tile128(
            x_streams, h_sub, h_peers, col, r, bcast_only, direct_rx_4, direct_rx_3p, local_rank, do_ms, do_pre, xsq);
        b0  = res.collapsed;
        xsq = res.xsq;
      } else {
        b0 = hcf_collapse_tile128(x_streams, col, r);
      }

      if (do_pre) {
        sq         = v_bf16_mac_acc32_b(b0, b0, sq);
        g_hcf_y[t] = b0;
        bfloat128 w0;
        if (multi_row) {
          w0 = g_hcf_w[t];
        } else {
          w0         = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, norm_w);
          g_hcf_w[t] = w0;
        }
        const float128 fb = v_convert_bf16_to_f32_all_b(b0);
        const float128 fw = v_convert_bf16_to_f32_all_b(w0);
        mx = v_f32_max_b(mx, v_f32_max_b(v_f32_abs_b(fb.v1 * fw.v1), v_f32_abs_b(fb.v2 * fw.v2)));
      }
    }

    if (do_ms) {
      const float64 xsum = hcf_reduce_sum(xsq.v1 + xsq.v2, m4, m2, m1);
      const float64 ms   = xsum * (float64)inv_4h;
      const float64 val  = emit_rrms ? tpc_rsqrt_f32_safe(ms + (float64)rms_eps) : ms;
      hcf_store_row_f32(ms_or_rrms, r, ms_is_2d, val);
    }

    if (do_pre) {
      const float64 sum_sq = hcf_reduce_sum(sq.v1 + sq.v2, m4, m2, m1);
      const float64 mx_v   = hcf_reduce_max(mx, m4, m2, m1);
      const float64 rrms   = tpc_rsqrt_f32_safe(v_f32_mac_b(sum_sq, (float64)inv_h, (float64)norm_eps, 0));
      hcf_emit_norm_fp8(out_norm, out_f8, out_scale, r, n_tiles, write_norm, pow2_scale, sc_is_2d, rrms, mx_v);
    }
  }
}
#endif
