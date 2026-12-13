// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round-3/4): Clean-Room GLM-5.3 3-in-1 KDA Megakernel
// (`kernels/src/banz_glm53_kda_mega_bf16.c`).
//
// Fuses ALL 3 serial TPC stages inside each of GLM-5.3's 34 KDA layers into ONE single
// launch with ZERO internal barriers and ZERO intermediate `va_kda_{qc,kc,vc,o}` HBM/SRAM
// round-trips (eliminating `-68` serial barriers/step and `-68` TPC launches/step!):
//   1. Depthwise k=4 `causal_conv1d_bf16` + SiLU on Q, K, and V heads with rolling state
//      update (`conv_state_qkv` matching existing `kda_conv_arena` 5D layout byte-for-byte!)
//      plus per-seq `conv_in_slot` / `conv_out_slot` (fixes sparse continuous-batching
//      multi-launch penalty AND enables O(1) Conv1D pointer-swap!) and `-1` CoW skip.
//   2. 8-row interleaved (`16 VRF`) KDA FP32 state recurrence (`lower_bound = -5.0f` safe-gate
//      OR softplus, per-K-channel `dt_bias`, `q_scale = 1/sqrt(128)`) with:
//        - Fully unrolled `ps = 0` and `ps = 1` passes!
//        - 5-op predicated direct lane-pack on `ps = 1` (eliminates 8 wasted
//          `v_f32_mov_dual_group_all_b` broadcasts + 8 `v_f32_sel_eq_u32_b` muxes!).
//        - 100% compatibility with `cow_tbl[ci, b, 0/1] == -1` (R4 Area 3 Lazy-Commit CoW skip!).
//   3. Gated per-head 128-wide RMSNorm `o_norm` (exact Mode 4 from `glm53_mhc_kda_fused_bf16.c`:
//      single-step FP32 `bf16((o * rsqrt(mean(o^2) + eps) * gamma) * sigmoid(g2))`!).
//
// Static VLM: 44 KiB (`small_vlm = 0`). Static SLM: 128 B.
// Zero SFU LUTs (`.tpc_metadata[4] == 0x00`), zero `.rodata`, zero relocs, zero VRF spills,
// zero `SW_L0CS` stores, `< 64 KiB` `.text`.
//
// Tensor Signatures (15 tensors <= 16 Direct-SCAL max):
//   Tensor  0 (q_in):           BF16  [128, H, T]                raw Q before conv1d (or post-conv if SKIP_CONV)
//   Tensor  1 (k_in):           BF16  [128, H, T]                raw K before conv1d
//   Tensor  2 (v_in):           BF16  [128, H, T]                raw V before conv1d
//   Tensor  3 (conv_w_qkv):     BF16  [128, H, 4, 3]             taps [t-3, t-2, t-1, t], dim3: 0=Q,1=K,2=V
//   Tensor  4 (conv_state_qkv): BF16  [128, H, 3, S_c, 3]        rolling state [t-3, t-2, t-1], dim4: 0=Q,1=K,2=V
//                                                                (exact byte match to existing `kda_conv_arena`!)
//   Tensor  5 (g1):             BF16  [128, H, T]                per-K-channel KDA decay logit (`va_kda_g1`)
//   Tensor  6 (b_beta):         FP32  [H, T]                     per-head beta logit (`va_kda_b`)
//   Tensor  7 (A_log):          FP32  [H]                        per-head A_log
//   Tensor  8 (dt_bias):        FP32  [128, H]                   per-K-channel KDA dt_bias
//   Tensor  9 (ssm_state):      FP32  [128, 128, H, S_g]         FP32 SSM state pool (canonical + CoW)
//   Tensor 10 (g2):             BF16  [128, H, T]                sigmoid gate for o_norm (`va_kda_g2`)
//   Tensor 11 (o_norm_w):       BF16  [128]                      RMSNorm gamma weight (`lw.kda_o_norm`)
//   Tensor 12 (out):            BF16  [128, H, T]                final gated output (`va_kda_o`)
//   Tensor 13 (seq_meta):       INT32 [7, B]                     per-seq metadata:
//                                                                  [0,b]=start, [1,b]=seq_end (<0 breaks),
//                                                                  [2,b]=ssm_slot, [3,b]=conv_in_slot,
//                                                                  [4,b]=conv_out_slot (-1 skips write),
//                                                                  [5,b]=has_ssm_init, [6,b]=has_conv_init
//   Tensor 14 (cow_tbl):        INT32 [K_max, max_b, 2]          dim2=0: ssm_cow_tbl, dim2=1: conv_cow_tbl
//                                                                (exact byte match to contiguous `s_kda_cow+s_kda_ccw`;
//                                                                 `-1` skips HBM write for Lazy-Commit CoW!)
//
// SRF Signatures (10 SRFs):
//   SRF 0 (batch_size):    int    B (>= 1)
//   SRF 1 (num_heads):     int    H (16 TP4, 32 TP2, 8 TP8, 64 TP1)
//   SRF 2 (pad_slot_id):   int    sentinel slot id (e.g. -1)
//   SRF 3 (q_scale):       float  1.0f / sqrt(128.0f) = 0.0883883476f
//   SRF 4 (lower_bound):   float  -5.0f (<0 safe-gate, >=0 softplus)
//   SRF 5 (b_stride):      int    <= B (typically min(B, 24))
//   SRF 6 (cow_mode):      int    0=canonical only, 1=CoW only, 2=both
//   SRF 7 (conv_has_init): int    -1=follow seq_meta[6,b], 0=zero-init, 1=load conv_state_qkv
//   SRF 8 (norm_eps):      float  1e-5f (GLM-5.3 kRmsEps)
//   SRF 9 (flags):         int    bit0=SILU(1), bit1=GATING(2), bit2=ONORM(4),
//                                 bit3=SPLIT_V2(8, grid={2,H,b_stride}, requires !ONORM; when
//                                               cow_mode!=1 requires conv_out_slot!=conv_in_slot),
//                                 bit4=SKIP_CONV(16, bypass conv1d and read post-conv q/k/v).
//                                 Default GLM-5.3 3-in-1 mega: flags = 7 (`grid={1,H,b_stride}`).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_glm53_kda_mega_bf16.c -o banz_glm53_kda_mega_bf16.o

#include "../common/tpc_math_safe.h"
#include "../common/banz_recurrent_tiles.h"

#ifdef BANZ_KDA_SINGLE_STEP
#define KMEGA_CHUNK          1
#else
#define KMEGA_CHUNK          16
#endif
#define KMEGA_FLAG_SILU      (1 << 0)
#define KMEGA_FLAG_GATING    (1 << 1)
#define KMEGA_FLAG_ONORM     (1 << 2)
#define KMEGA_FLAG_SPLIT_V2  (1 << 3)
#define KMEGA_FLAG_SKIP_CONV (1 << 4)
#define KMEGA_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 44 KiB static per-TPC VLM (requires small_vlm = 0).
static __local__ float64 g_kq[2 * KMEGA_CHUNK];
static __local__ float64 g_kk[2 * KMEGA_CHUNK];
static __local__ float64 g_kv[2 * KMEGA_CHUNK];
static __local__ float64 g_kd[2 * KMEGA_CHUNK];
static __local__ float64 g_ko[2 * KMEGA_CHUNK];
static __local__ float64 g_kbet[KMEGA_CHUNK];

// 128 B static per-TPC SLM.
static __local__ int g_kcow_ssm[KMEGA_CHUNK];
static __local__ int g_kcow_conv[KMEGA_CHUNK];

// Pure-VPU byte-splat into all 4 lanes of each u32 (strictly 1 VRF! Using TPC intrinsics
// prevents LLVM InstCombine from re-folding into widening `mul.i32 %D0` 2-VRF pairs!).
static inline uchar256 kmega_splat_u8_mask(uint64 b) {
  const uint64 b2 = v_u32_or_b(b, v_u32_shl_b(b, 8u));
  return (uchar256)v_u32_or_b(b2, v_u32_shl_b(b2, 16u));
}

static inline float64 kmega_bcast_dg_var(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
  const float64 lo = (dg == 0) ? d0 : d1;
  const float64 hi = (dg == 2) ? d2 : d3;
  return (dg < 2) ? lo : hi;
}

static inline float64 kmega_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), x);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), x);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, KMEGA_SWAP_GRP, x);
  x = x + v_f32_shuffle_b(x, m4, 0, x);
  x = x + v_f32_shuffle_b(x, m2, 0, x);
  return x + v_f32_shuffle_b(x, m1, 0, x);
}

// Staggered dual-block (8-row) interleaved 4-way horizontal dot-product reduction:
// computes pa01/pb01 from rows {0,1,4,5} BEFORE rows {2,3,6,7} -> 0 VRF spills & 0-ULP exact!
static inline float128 kmega_dot8_pair(float64 h0a, float64 h0b, float64 h1a, float64 h1b,
                                       float64 h2a, float64 h2b, float64 h3a, float64 h3b,
                                       float64 p0a, float64 p0b, float64 p1a, float64 p1b,
                                       float64 p2a, float64 p2b, float64 p3a, float64 p3b,
                                       float64 u0, float64 u1,
                                       uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 a0 = v_f32_mac_b(h0b, u1, h0a * u0, 0);
  const float64 b0 = v_f32_mac_b(p0b, u1, p0a * u0, 0);
  const float64 a1 = v_f32_mac_b(h1b, u1, h1a * u0, 0);
  const float64 b1 = v_f32_mac_b(p1b, u1, p1a * u0, 0);
  const float64 pa01 =
      v_f32_mov_dual_group_all_b(a1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a0) +
      v_f32_mov_dual_group_all_b(a0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a1);
  const float64 pb01 =
      v_f32_mov_dual_group_all_b(b1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b0) +
      v_f32_mov_dual_group_all_b(b0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b1);

  const float64 a2 = v_f32_mac_b(h2b, u1, h2a * u0, 0);
  const float64 b2 = v_f32_mac_b(p2b, u1, p2a * u0, 0);
  const float64 a3 = v_f32_mac_b(h3b, u1, h3a * u0, 0);
  const float64 b3 = v_f32_mac_b(p3b, u1, p3a * u0, 0);
  const float64 pa23 =
      v_f32_mov_dual_group_all_b(a3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a2) +
      v_f32_mov_dual_group_all_b(a2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a3);
  const float64 pb23 =
      v_f32_mov_dual_group_all_b(b3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b2) +
      v_f32_mov_dual_group_all_b(b2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b3);

  float64 ua = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), pa01);
  float64 ub = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), pb01);
  ua = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ua);
  ub = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ub);
  float64 wa = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), pa01);
  float64 wb = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), pb01);
  wa = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wa);
  wb = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wb);
  float64 qa = ua + wa;
  float64 qb = ub + wb;
  qa = qa + v_f32_mov_group_b(qa, 0xFFFFFFFFu, KMEGA_SWAP_GRP, qa);
  qb = qb + v_f32_mov_group_b(qb, 0xFFFFFFFFu, KMEGA_SWAP_GRP, qb);
  qa = qa + v_f32_shuffle_b(qa, m4, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m4, 0, qb);
  qa = qa + v_f32_shuffle_b(qa, m2, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m2, 0, qb);
  qa = qa + v_f32_shuffle_b(qa, m1, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m1, 0, qb);
  return (float128){qa, qb};
}

// Single shared pure-VPU rsqrt helper (exact 4-step NR matching tpc_rsqrt_f32_safe for sx > 0).
static inline float64 kmega_rsqrt_pos(float64 sx) {
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
  const float64 hx = 0.5f * sx;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return y;
}

// Depthwise k=4 causal conv1d + optional SiLU + L2-norm/stage on one 128-ch KDA head `h`.
// `which`: 0 -> g_kq (L2-norm * q_scale), 1 -> g_kk (L2-norm), 2 -> g_kv (raw SW_LINEAR FP32).
// Preserves exact BF16 RHNE boundary matching standalone causal_conv1d_bf16.c -> slim_kda.
static inline void kmega_conv_head128(tensor q_in,
                                      tensor k_in,
                                      tensor v_in,
                                      tensor conv_w_qkv,
                                      tensor conv_state_qkv,
                                      int h,
                                      int conv_in_slot,
                                      int conv_out_slot,
                                      int start,
                                      int c_len,
                                      int c_init,
                                      int skip_conv,
                                      int apply_silu,
                                      int cow_mode,
                                      int wr_conv,
                                      int which,
                                      float q_scale,
                                      uchar256 m4,
                                      uchar256 m2,
                                      uchar256 m1) {
  const float64 zf = (float64)0.0f;
  float128 w0 = {zf, zf}, w1 = {zf, zf}, w2 = {zf, zf}, w3 = {zf, zf};
  float128 s0 = {zf, zf}, s1 = {zf, zf}, s2 = {zf, zf};
  if (!skip_conv) {
    w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, h, 0, which, 0}, conv_w_qkv, 0));
    w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, h, 1, which, 0}, conv_w_qkv, 0));
    w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, h, 2, which, 0}, conv_w_qkv, 0));
    w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, h, 3, which, 0}, conv_w_qkv, 0));
    if (c_init != 0 && conv_in_slot >= 0) {
      s0 = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){0, h, 0, conv_in_slot, which}, conv_state_qkv, 0));
      s1 = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){0, h, 1, conv_in_slot, which}, conv_state_qkv, 0));
      s2 = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){0, h, 2, conv_in_slot, which}, conv_state_qkv, 0));
    }
  }

  #pragma clang loop unroll(disable)
  for (int ci = 0; ci < c_len; ++ci) {
    const int5 tc = {0, h, start + ci, 0, 0};
    bfloat128 raw_bf;
    if (which == 0) {
      raw_bf = v_bf16_ld_tnsr_b(tc, q_in, 0);
    } else if (which == 1) {
      raw_bf = v_bf16_ld_tnsr_b(tc, k_in, 0);
    } else {
      raw_bf = v_bf16_ld_tnsr_b(tc, v_in, 0);
    }

    bfloat128 y_bf = raw_bf;
    if (!skip_conv) {
      const float128 xt = v_convert_bf16_to_f32_all_b(raw_bf);
      float64 y0 = v_f32_mac_b(s0.v1, w0.v1, zf, 0);
      float64 y1 = v_f32_mac_b(s0.v2, w0.v2, zf, 0);
      y0 = v_f32_mac_b(s1.v1, w1.v1, y0, 0);
      y1 = v_f32_mac_b(s1.v2, w1.v2, y1, 0);
      y0 = v_f32_mac_b(s2.v1, w2.v1, y0, 0);
      y1 = v_f32_mac_b(s2.v2, w2.v2, y1, 0);
      y0 = v_f32_mac_b(xt.v1, w3.v1, y0, 0);
      y1 = v_f32_mac_b(xt.v2, w3.v2, y1, 0);

      if (apply_silu != 0) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const float64 yv = (p == 0) ? y0 : y1;
          const float64 sv = yv * tpc_sigmoid_f32_safe(yv);
          if (p == 0) y0 = sv; else y1 = sv;
        }
      }
      y_bf = convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);

      // Roll conv state in VRF: [s0, s1, s2] <- [s1, s2, xt].
      s0 = s1;
      s1 = s2;
      s2 = xt;

      if (cow_mode != 0 && wr_conv != 0) {
        const int cs = g_kcow_conv[ci];
        if (cs >= 0) {
          v_bf16_st_tnsr((int5){0, h, 0, cs, which}, conv_state_qkv,
                         convert_float128_to_bfloat128(s0, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){0, h, 1, cs, which}, conv_state_qkv,
                         convert_float128_to_bfloat128(s1, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){0, h, 2, cs, which}, conv_state_qkv,
                         convert_float128_to_bfloat128(s2, SW_RHNE), 0);
        }
      }
    }

    const float128 fx = convert_bfloat128_to_float128(y_bf, SW_LINEAR);
    if (which < 2) {
      const float64 ss = kmega_red_add(fx.v1 * fx.v1 + fx.v2 * fx.v2, m4, m2, m1);
      const float64 mul = kmega_rsqrt_pos(ss + 1e-6f) * ((which == 0) ? q_scale : 1.0f);
      const float64 o0 = fx.v1 * mul;
      const float64 o1 = fx.v2 * mul;
      if (which == 0) {
        g_kq[ci] = o0; g_kq[KMEGA_CHUNK + ci] = o1;
      } else {
        g_kk[ci] = o0; g_kk[KMEGA_CHUNK + ci] = o1;
      }
    } else {
      g_kv[ci] = fx.v1; g_kv[KMEGA_CHUNK + ci] = fx.v2;
      g_ko[ci] = zf;    g_ko[KMEGA_CHUNK + ci] = zf;
    }
  }

  if (!skip_conv && (cow_mode == 0 || cow_mode == 2) && wr_conv != 0 && conv_out_slot >= 0) {
    v_bf16_st_tnsr((int5){0, h, 0, conv_out_slot, which}, conv_state_qkv,
                   convert_float128_to_bfloat128(s0, SW_RHNE), 0);
    v_bf16_st_tnsr((int5){0, h, 1, conv_out_slot, which}, conv_state_qkv,
                   convert_float128_to_bfloat128(s1, SW_RHNE), 0);
    v_bf16_st_tnsr((int5){0, h, 2, conv_out_slot, which}, conv_state_qkv,
                   convert_float128_to_bfloat128(s2, SW_RHNE), 0);
  }
}

void main(tensor q_in,
          tensor k_in,
          tensor v_in,
          tensor conv_w_qkv,
          tensor conv_state_qkv,
          tensor g1,
          tensor b_beta,
          tensor A_log,
          tensor dt_bias,
          tensor ssm_state,
          tensor g2,
          tensor o_norm_w,
          tensor out,
          tensor seq_meta,
          tensor cow_tbl,
          int batch_size,
          int num_heads,
          int pad_slot_id,
          float q_scale,
          float lower_bound,
          int b_stride,
          int cow_mode,
          int conv_has_init,
          float norm_eps,
          int flags) {
  // Fail-closed parameter and dimension validation.
  if (batch_size <= 0 || num_heads <= 0 || num_heads > 256 || b_stride <= 0) return;
#ifdef BANZ_KDA_SINGLE_STEP
  if (cow_mode != 0 || flags != 7) return;
  cow_mode = 0;
  flags = 7;
#else
  if (cow_mode < 0 || cow_mode > 2) return;
#endif

  const int apply_silu  = (flags & KMEGA_FLAG_SILU) ? 1 : 0;
  const int fuse_gating = (flags & KMEGA_FLAG_GATING) ? 1 : 0;
  const int apply_onorm = (flags & KMEGA_FLAG_ONORM) ? 1 : 0;
  const int split_v2    = (flags & KMEGA_FLAG_SPLIT_V2) ? 1 : 0;
  const int skip_conv   = (flags & KMEGA_FLAG_SKIP_CONV) ? 1 : 0;
#ifdef BANZ_KDA_SAFE_DECODE
  if (!(lower_bound < 0.0f)) return;
  const int is_safe_gate = 1;
#else
  const int is_safe_gate = (lower_bound < 0.0f) ? 1 : 0;
#endif

  // SPLIT_V2 splits V=128 across 2 boxes -> cannot run full-128 RMSNorm o_norm inline.
  if (split_v2 && apply_onorm) return;

  const int total_t   = (int)get_dim_size(q_in, 2);
  const int ssm_slots = (int)get_dim_size(ssm_state, 3);
  const int meta_b    = (int)get_dim_size(seq_meta, 1);
  if ((int)get_dim_size(q_in, 0) != 128 || (int)get_dim_size(q_in, 1) < num_heads ||
      (int)get_dim_size(k_in, 0) != 128 || (int)get_dim_size(k_in, 1) < num_heads ||
      (int)get_dim_size(k_in, 2) < total_t ||
      (int)get_dim_size(v_in, 0) != 128 || (int)get_dim_size(v_in, 1) < num_heads ||
      (int)get_dim_size(v_in, 2) < total_t ||
      (int)get_dim_size(g1, 0) != 128 || (int)get_dim_size(g1, 1) < num_heads ||
      (int)get_dim_size(g1, 2) < total_t ||
      (int)get_dim_size(b_beta, 0) < num_heads || (int)get_dim_size(b_beta, 1) < total_t ||
      (int)get_dim_size(ssm_state, 0) != 128 || (int)get_dim_size(ssm_state, 1) != 128 ||
      (int)get_dim_size(ssm_state, 2) < num_heads || ssm_slots <= 0 ||
      (int)get_dim_size(out, 0) != 128 || (int)get_dim_size(out, 1) < num_heads ||
      (int)get_dim_size(out, 2) < total_t ||
      (int)get_dim_size(seq_meta, 0) < 7 || meta_b <= 0) {
    return;
  }
  const int conv_slots = (!skip_conv) ? (int)get_dim_size(conv_state_qkv, 3) : 0;
  if (!skip_conv &&
      ((int)get_dim_size(conv_w_qkv, 0) != 128 || (int)get_dim_size(conv_w_qkv, 1) < num_heads ||
       (int)get_dim_size(conv_w_qkv, 2) < 4 || (int)get_dim_size(conv_w_qkv, 3) < 3 ||
       (int)get_dim_size(conv_state_qkv, 0) != 128 || (int)get_dim_size(conv_state_qkv, 1) < num_heads ||
       (int)get_dim_size(conv_state_qkv, 2) < 3 || conv_slots <= 0 ||
       (int)get_dim_size(conv_state_qkv, 4) < 3)) {
    return;
  }
  if (fuse_gating && ((int)get_dim_size(A_log, 0) < num_heads ||
                      (int)get_dim_size(dt_bias, 0) != 128 ||
                      (int)get_dim_size(dt_bias, 1) < num_heads)) {
    return;
  }
  if (apply_onorm && ((int)get_dim_size(g2, 0) != 128 || (int)get_dim_size(g2, 1) < num_heads ||
                      (int)get_dim_size(g2, 2) < total_t ||
                      (int)get_dim_size(o_norm_w, 0) < 128 || !(norm_eps > 0.0f))) {
    return;
  }

  const int cow_k = (cow_mode != 0) ? (int)get_dim_size(cow_tbl, 0) : 0;
  const int cow_b = (cow_mode != 0) ? (int)get_dim_size(cow_tbl, 1) : 0;
  const int cow_p = (cow_mode != 0) ? (int)get_dim_size(cow_tbl, 2) : 0;
  if (cow_mode != 0 && (cow_k <= 0 || cow_b <= 0 || cow_p < 2)) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int vh_b = split_v2 ? s_i32_max(beg[0], 0) : 0;
  const int vh_e = split_v2 ? s_i32_min(end[0], 2) : ((beg[0] == 0) ? 2 : 0);
  const int h_beg = s_i32_max(beg[1], 0);
  const int h_end = s_i32_min(end[1], num_heads);
  const int bw_b = s_i32_max(beg[2], 0);
  const int bw_e = s_i32_min(end[2], b_stride);
  if (vh_b >= vh_e || h_beg >= h_end || bw_b >= bw_e) return;
  const int rb_beg = vh_b << 6;
  const int rb_end = vh_e << 6;
  const int own_conv_wr = (vh_b == 0) ? 1 : 0;

  const uint64 lid0    = read_lane_id_4b_b();
  const uint64 g8_0    = lid0 & 7u;
  const uint64 grp_b0  = (lid0 & 8u) << 2u;
  const uchar256 m4    = kmega_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 4u));
  const uchar256 m2    = kmega_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 2u));
  const uchar256 m1    = kmega_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 1u));
  const float64 zf     = (float64)0.0f;
  const float64 inv128 = (float64)(1.0f / 128.0f);

  const int eff_b = s_i32_min(batch_size, meta_b);
#ifdef BANZ_KDA_BALANCED_DECODE
  const bool flat = num_heads == 16 && eff_b == batch_size && total_t == batch_size &&
                    b_stride == s_i32_min(batch_size, 24) && cow_mode == 0 && flags == 7 &&
                    end[1] - beg[1] == 1 && end[2] - beg[2] == 1;
  const int worker = banz_recurrent_worker(h_beg, bw_b, 16);
  const int units = eff_b * 16;
  const int workers = s_i32_min(units, 24);
  if (flat && worker >= workers) return;
  const int first = flat ? banz_recurrent_boundary(worker, units, workers) : 0;
  const int last = flat ? banz_recurrent_boundary(worker + 1, units, workers) : eff_b;
#else
  const bool flat = 0;
  const int first = 0, last = eff_b;
#endif
  int b_rem = 0;
  // Keep each worker's original [first,last) tiles. Adjacent heads of
  // one sequence share the seven metadata reads, even at a partial edge.
  #pragma clang loop unroll(disable)
#ifdef BANZ_KDA_SAFE_DECODE
  for (int tile = first; tile < last; tile = flat ? ((tile >> 4) + 1) << 4 : tile + 1) {
#else
  for (int tile = first; tile < last; ++tile) {
#endif
    const int b_idx = flat ? tile >> 4 : tile;
    const int my_b = (b_rem >= bw_b && b_rem < bw_e) ? 1 : 0;
    ++b_rem;
    if (b_rem == b_stride) b_rem = 0;
    if (!flat && !my_b) continue;

    const int start   = s_i32_ld_g(gen_addr((int5){0, b_idx, 0, 0, 0}, seq_meta));
    const int seq_end = s_i32_ld_g(gen_addr((int5){1, b_idx, 0, 0, 0}, seq_meta));
    if (seq_end < 0) break;
#ifdef BANZ_KDA_SINGLE_STEP
    if (seq_end - start != 1) continue;
    const int c_len = 1;
#else
    const int c_len = seq_end - start;
#endif
    if (start < 0 || c_len <= 0 || c_len > KMEGA_CHUNK || seq_end > total_t) continue;

    const int ssm_slot     = s_i32_ld_g(gen_addr((int5){2, b_idx, 0, 0, 0}, seq_meta));
    const int conv_in_raw  = s_i32_ld_g(gen_addr((int5){3, b_idx, 0, 0, 0}, seq_meta));
    const int conv_out_raw = s_i32_ld_g(gen_addr((int5){4, b_idx, 0, 0, 0}, seq_meta));
    const int ssm_init     = (s_i32_ld_g(gen_addr((int5){5, b_idx, 0, 0, 0}, seq_meta)) != 0) ? 1 : 0;
    const int c_init_meta  = (s_i32_ld_g(gen_addr((int5){6, b_idx, 0, 0, 0}, seq_meta)) != 0) ? 1 : 0;
    const int c_init       = (conv_has_init < 0) ? c_init_meta : ((conv_has_init != 0) ? 1 : 0);

    const int conv_in_slot  = (!skip_conv && conv_in_raw >= 0 && conv_in_raw < conv_slots) ? conv_in_raw : -1;
    const int conv_out_slot = (!skip_conv && conv_out_raw >= 0 && conv_out_raw < conv_slots) ? conv_out_raw : -1;
    // Fail-closed WAR guard: under SPLIT_V2, vh_b=0 and vh_b=1 both read conv_in_slot concurrently.
    if (split_v2 && !skip_conv && (cow_mode == 0 || cow_mode == 2) &&
        conv_out_slot >= 0 && conv_out_slot == conv_in_slot) {
      continue;
    }

    const int bad_slot = (ssm_slot < 0 || ssm_slot == pad_slot_id || ssm_slot >= ssm_slots) ? 1 : 0;
    if (!bad_slot && cow_mode != 0) {
      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < c_len; ++ci) {
        int gs_cand = -1;
        int cs_cand = -1;
        if (ci < cow_k && b_idx < cow_b) {
          const int gs = s_i32_ld_g(gen_addr((int5){ci, b_idx, 0, 0, 0}, cow_tbl));
          if (gs >= 0 && gs != pad_slot_id && gs != ssm_slot && gs < ssm_slots) gs_cand = gs;
          if (!skip_conv) {
            const int cs = s_i32_ld_g(gen_addr((int5){ci, b_idx, 1, 0, 0}, cow_tbl));
            if (cs >= 0 && cs != pad_slot_id && cs < conv_slots) cs_cand = cs;
          }
        }
        g_kcow_ssm[ci]  = gs_cand;
        g_kcow_conv[ci] = cs_cand;
      }
    }

#ifdef BANZ_KDA_SAFE_DECODE
    const int head_limit = flat ? s_i32_min(16, last - ((tile >> 4) << 4)) : h_end;
#else
    const int head_limit = flat ? (tile & 15) + 1 : h_end;
#endif
    #pragma clang loop unroll(disable)
    for (int h = flat ? (tile & 15) : h_beg; h < head_limit; ++h) {
      if (bad_slot) {
        const bfloat128 bz = (bfloat128)(bf16)0.0f;
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          if (vh_b == 0 && vh_e == 2) {
            v_bf16_st_tnsr((int5){0, h, start + ci, 0, 0}, out, bz, 0);
          } else {
            v_bf16_st_tnsr_partial((int5){vh_b << 6, h, start + ci, 0, 0}, out, bz, 63, 0, 0);
          }
        }
        continue;
      }

      // 1. Fused k=4 causal conv1d + SiLU + L2-norm for Q (0), K (1), and V (2) in ONE inline site!
      #pragma clang loop unroll(disable)
      for (int which = 0; which < 3; ++which) {
        kmega_conv_head128(q_in, k_in, v_in, conv_w_qkv, conv_state_qkv,
                           h, conv_in_slot, conv_out_slot, start, c_len, c_init,
                           skip_conv, apply_silu, cow_mode, own_conv_wr, which, q_scale, m4, m2, m1);
      }

      // 2a. Per-head exp(A_log) and per-K-channel dt_bias + KDA gating (exact slim_kda math!).
      float64 exp_a_v = zf, dtb0 = zf, dtb1 = zf;
      if (fuse_gating) {
        const float ax = s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, A_log));
        const float xc = s_f32_max(s_f32_min(ax, 88.37626266f), -87.33654022f);
        const int ni = s_convert_f32_to_i32(xc * 1.4426950408889634f, SW_RHNE);
        const float nf = s_convert_i32_to_f32(ni, SW_RHNE);
        const float r = xc - nf * 0.693145751953125f - nf * 1.428606765330187e-6f;
        const float r2 = r * r, r4 = r2 * r2;
        const float p = (1.0f + r) + r2 * (0.5f + 0.1666666716337204f * r) +
                        r4 * (0.0416666679084301f +
                              (0.008333333767950535f + 0.0013888889225199819f * r) * r);
        union {
          float f;
          int i;
        } eu;
        eu.f = p;
        eu.i += (ni << 23);
        exp_a_v = v_f32_sel_less_f32_b(v_f32_mov_b(ax), -87.33654022f, zf, v_f32_mov_b(eu.f));
        dtb0 = v_f32_ld_tnsr_b((int5){0,  h, 0, 0, 0}, dt_bias, 0);
        dtb1 = v_f32_ld_tnsr_b((int5){64, h, 0, 0, 0}, dt_bias, 0);
      }

      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < c_len; ++ci) {
        const int t = start + ci;
        const float128 fa = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){0, h, t, 0, 0}, g1, 0), SW_LINEAR);
        const float64 bb = v_f32_ld_g(gen_addr((int5){h, t, 0, 0, 0}, b_beta));
        float64 g_lo = fa.v1, g_hi = fa.v2;
        g_kbet[ci] = bb;
        // Single shared tpc_exp_f32_safe site across all 5 KDA gating stages:
        // st=0: sigmoid(b), st=1/2: safe-gate or softplus for lo/hi 64 K-channels, st=3/4: exp(g_lo/g_hi).
#ifdef BANZ_KDA_SAFE_DECODE
        #pragma clang loop unroll(full)
#else
        #pragma clang loop unroll(disable)
#endif
        for (int st = 0; st < 5; ++st) {
          const int is_fexp = (st >= 3) ? 1 : 0;
          const int do_sig  = (st == 0 || is_safe_gate != 0) ? 1 : 0;
          const float64 xh  = (st == 2) ? (fa.v2 + dtb1) : (fa.v1 + dtb0);
          const float64 zg  = (is_safe_gate != 0) ? (exp_a_v * xh) : xh;
          const float64 z_gate = (st == 0) ? bb : zg;
          const float64 z_exp  = (st == 4) ? g_hi : g_lo;
          const uint64 zabs = (uint64)z_gate & 0x7FFFFFFFu;
          const float64 e   = tpc_exp_f32_safe((is_fexp != 0) ? z_exp : -(float64)zabs);

          if (is_fexp != 0 || !fuse_gating) {
            if (is_fexp != 0) {
              if (st == 3) g_kd[ci] = e;
              else         g_kd[KMEGA_CHUNK + ci] = e;
            }
            continue;
          }
          const float64 den = ((do_sig != 0) ? 1.0f : 2.0f) + e;
          float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
          const float64 sig0 = v_f32_sel_geq_f32_b(z_gate, 0.0f, inv, e * inv);
          const float64 sig  = v_f32_sel_grt_u32_b(zabs, 0x7F800000u, z_gate, sig0);
          const float64 res_sig = (st == 0) ? sig : ((float64)lower_bound * sig);

          const float64 s = e * inv;
          const float64 s2 = s * s;
          float64 poly = v_f32_mac_b(1.0f / 11.0f, s2, 1.0f / 9.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
          poly = v_f32_mac_b(poly, s2, 1.0f, 0);
          const float64 sp = v_f32_sel_grt_f32_b(
              z_gate, 20.0f, z_gate, v_f32_max_b(z_gate, 0.0f) + 2.0f * s * poly);
          const float64 res = (do_sig != 0) ? res_sig : ((-exp_a_v) * sp);

          if (st == 0) g_kbet[ci] = res;
          if (st == 1) g_lo = res;
          if (st == 2) g_hi = res;
        }
      }

      // 2b. Exact 2x-interleaved 8-row (`16 VRF`) KDA FP32 recurrence with FULLY UNROLLED ps=0/1!
      //     Local lane masks keep peak VRF usage <= 30/40 (literal 0 VRF spills!).
      const uint64 lid_r     = read_lane_id_4b_b();
      const uint64 lid_no4   = lid_r & ~4u;
      const uint64 g8        = lid_r & 7u;
      const uint64 dg_id     = (lid_r >> 4u) & 3u;
      const uchar256 m_v0123 = kmega_splat_u8_mask(0x80u | dg_id);
      const uchar256 m_v4567 = (uchar256)v_u32_add_b((uint64)m_v0123, 0x04040404u);
      #pragma clang loop unroll(disable)
      for (int rb = rb_beg; rb < rb_end; rb += 8) {
        const int vh = rb >> 6;
        const int dg = (rb >> 4) & 3;
        const int j8 = rb & 8;
        const unsigned int rb64 = (unsigned int)(rb & 63);
        const bool64 pm0 = v_u32_cmp_eq_b(lid_no4, rb64);
        const bool64 pm1 = v_u32_cmp_eq_b(lid_no4, rb64 + 1u);
        const bool64 pm2 = v_u32_cmp_eq_b(lid_no4, rb64 + 2u);
        const bool64 pm3 = v_u32_cmp_eq_b(lid_no4, rb64 + 3u);

        float64 h0a = zf, h0b = zf, h1a = zf, h1b = zf;
        float64 h2a = zf, h2b = zf, h3a = zf, h3b = zf;
        float64 p0a = zf, p0b = zf, p1a = zf, p1b = zf;
        float64 p2a = zf, p2b = zf, p3a = zf, p3b = zf;
        if (ssm_init != 0) {
          int5 cl = {0, rb, h, ssm_slot, 0};
          h0a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          h0b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          h1a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          h1b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          h2a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          h2b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          h3a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          h3b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          p0a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          p0b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          p1a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          p1b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          p2a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          p2b = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 0; cl[1] += 1;
          p3a = v_f32_ld_tnsr_b(cl, ssm_state, 0); cl[0] = 64;
          p3b = v_f32_ld_tnsr_b(cl, ssm_state, 0);
        }

        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          const float64 dec0 = g_kd[ci], dec1 = g_kd[KMEGA_CHUNK + ci];
          const float64 k0 = g_kk[ci], k1 = g_kk[KMEGA_CHUNK + ci];
          h0a *= dec0; h0b *= dec1; p0a *= dec0; p0b *= dec1;
          h1a *= dec0; h1b *= dec1; p1a *= dec0; p1b *= dec1;
          h2a *= dec0; h2b *= dec1; p2a *= dec0; p2b *= dec1;
          h3a *= dec0; h3b *= dec1; p3a *= dec0; p3b *= dec1;

          // --- Unrolled Pass 0: p = h @ k, d = (v - p) * beta, h += d * k, optional store ---
          const float128 rp_k = kmega_dot8_pair(
              h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b,
              p0a, p0b, p1a, p1b, p2a, p2b, p3a, p3b,
              k0, k1, m4, m2, m1);
          const int oi = vh * KMEGA_CHUNK + ci;
          const float64 v_dg  = kmega_bcast_dg_var(g_kv[oi], dg);
          const float64 v_sw  = v_f32_mov_group_b(v_dg, 0xFFFFFFFFu, KMEGA_SWAP_GRP, v_dg);
          const float64 v_sel = (j8 != 0) ? v_sw : v_dg;
          const float64 v4_a  = v_f32_shuffle_b(v_sel, m_v0123, 0, v_sel);
          const float64 v4_b  = v_f32_shuffle_b(v_sel, m_v4567, 0, v_sel);
          const float64 bet   = g_kbet[ci];
          const float64 src_a = (v4_a - rp_k.v1) * bet;
          const float64 src_b = (v4_b - rp_k.v2) * bet;

          // 2-pair staggered broadcasts (4 VRFs peak instead of 8 -> 0 VRF spills, 0 RAW stalls!).
          const float64 a0 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src_a);
          const float64 b0 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src_b);
          const float64 a1 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), src_a);
          const float64 b1 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), src_b);
          h0a = v_f32_mac_b(k0, a0, h0a, 0); h0b = v_f32_mac_b(k1, a0, h0b, 0);
          p0a = v_f32_mac_b(k0, b0, p0a, 0); p0b = v_f32_mac_b(k1, b0, p0b, 0);
          h1a = v_f32_mac_b(k0, a1, h1a, 0); h1b = v_f32_mac_b(k1, a1, h1b, 0);
          p1a = v_f32_mac_b(k0, b1, p1a, 0); p1b = v_f32_mac_b(k1, b1, p1b, 0);

          const float64 a2 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), src_a);
          const float64 b2 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), src_b);
          const float64 a3 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), src_a);
          const float64 b3 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), src_b);
          h2a = v_f32_mac_b(k0, a2, h2a, 0); h2b = v_f32_mac_b(k1, a2, h2b, 0);
          p2a = v_f32_mac_b(k0, b2, p2a, 0); p2b = v_f32_mac_b(k1, b2, p2b, 0);
          h3a = v_f32_mac_b(k0, a3, h3a, 0); h3b = v_f32_mac_b(k1, a3, h3b, 0);
          p3a = v_f32_mac_b(k0, b3, p3a, 0); p3b = v_f32_mac_b(k1, b3, p3b, 0);

          const int ds0 = (cow_mode != 0) ? g_kcow_ssm[ci] : ((ci + 1 == c_len) ? ssm_slot : -1);
          const int ds1 = (cow_mode == 2 && (ci + 1 == c_len) && ssm_slot != ds0) ? ssm_slot : -1;
          const int n_wr = (ds1 >= 0) ? 2 : 1;
          #pragma clang loop unroll(disable)
          for (int wj = 0; wj < n_wr; ++wj) {
            const int ds = (wj == 0) ? ds0 : ds1;
            if (ds >= 0) {
              int5 cs = {0, rb, h, ds, 0};
              v_f32_st_tnsr(cs, ssm_state, h0a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, h0b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, h1a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, h1b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, h2a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, h2b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, h3a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, h3b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, p0a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, p0b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, p1a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, p1b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, p2a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, p2b, 0); cs[0] = 0; cs[1] += 1;
              v_f32_st_tnsr(cs, ssm_state, p3a, 0); cs[0] = 64;
              v_f32_st_tnsr(cs, ssm_state, p3b, 0);
            }
          }

          // --- Unrolled Pass 1: o = h @ q, 5-op predicated direct lane-pack into g_ko[oi] ---
          const float64 q0 = g_kq[ci], q1 = g_kq[KMEGA_CHUNK + ci];
          const float128 rp_q = kmega_dot8_pair(
              h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b,
              p0a, p0b, p1a, p1b, p2a, p2b, p3a, p3b,
              q0, q1, m4, m2, m1);
          const float64 qab = v_f32_sel_less_u32_b(g8, 4u, rp_q.v1, rp_q.v2);
          float64 cur_o = g_ko[oi];
          cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), cur_o, pm0, 0);
          cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), cur_o, pm1, 0);
          cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), cur_o, pm2, 0);
          cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), cur_o, pm3, 0);
          g_ko[oi] = cur_o;
        }
      }

      // 3. Fused per-head 128-wide gated RMSNorm `o_norm` (exact Mode 4 from glm53_mhc_kda_fused_bf16.c!):
      //    out = bf16((o * rsqrt(mean(o^2) + eps) * gamma) * sigmoid(g2))
      float128 gf = {zf, zf};
      if (apply_onorm) {
        gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, o_norm_w, 0));
      }
      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < c_len; ++ci) {
        const int t = start + ci;
        if (!apply_onorm) {
          if (vh_b == 0 && vh_e == 2) {
            v_bf16_st_tnsr((int5){0, h, t, 0, 0}, out,
                convert_float128_to_bfloat128(
                    (float128){g_ko[ci], g_ko[KMEGA_CHUNK + ci]}, SW_LINEAR | SW_RHNE), 0);
          } else {
            const bfloat128 bh = convert_float128_to_bfloat128(
                (float128){g_ko[vh_b * KMEGA_CHUNK + ci], zf}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){vh_b << 6, h, t, 0, 0}, out, bh, 63, 0, 0);
          }
          continue;
        }
        // Match standalone slim_kda BF16 output boundary -> Mode 4 o_norm bit-for-bit!
        const bfloat128 x_bf = convert_float128_to_bfloat128(
            (float128){g_ko[ci], g_ko[KMEGA_CHUNK + ci]}, SW_LINEAR | SW_RHNE);
        const float128 xf = v_convert_bf16_to_f32_all_b(x_bf);
        const float64 ss = kmega_red_add(xf.v1 * xf.v1 + xf.v2 * xf.v2, m4, m2, m1);
        const float64 inv = kmega_rsqrt_pos(ss * inv128 + norm_eps);
        const float64 n0 = xf.v1 * inv * gf.v1;
        const float64 n1 = xf.v2 * inv * gf.v2;
        const float128 g2f = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){0, h, t, 0, 0}, g2, 0));
        float64 y0 = zf, y1 = zf;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const float64 nv = (p == 0) ? n0 : n1;
          const float64 gv = (p == 0) ? g2f.v1 : g2f.v2;
          const float64 ov = nv * tpc_sigmoid_f32_safe(gv);
          if (p == 0) y0 = ov; else y1 = ov;
        }
        v_bf16_st_tnsr((int5){0, h, t, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE), 0);
      }
    }
  }
}
