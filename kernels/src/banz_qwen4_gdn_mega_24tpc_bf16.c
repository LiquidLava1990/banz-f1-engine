// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round-3/4): Clean-Room 24-TPC Qwen4 5-in-1 GDN Megakernel
// (`kernels/src/banz_qwen4_gdn_mega_24tpc_bf16.c`).
//
// Round-3 Frontier Upgrades over `banz_qwen4_gdn_mega_bf16.c`:
//   1. Unblocks `GMEGA_FLAG_SPLIT_HV` (grid={1, H_v, B} = 32 items -> ALL 24/24 TPCs active on
//      B=1 decode instead of 16/24!) AND `GMEGA_FLAG_SPLIT_V2` (grid={2, H_v, B} = 64 items)
//      SAFELY at `cow_mode == 0`:
//        - Tensor 2 (`conv_state`) is strictly READ-ONLY whenever `split_hv == 1` (ZERO WAR
//          race between GQA siblings sharing Q/K conv1d state across TPCs or waves!).
//        - Updated canonical conv_state is written ONCE per Q head, ONCE per K head
//          (`own_qk_cow == 1`), and ONCE per V head (`own_v_cow == 1`) into Tensor 3
//          (`conv_state_cow`, acting as ping-pong/snapshot `conv_state_out` at slot `b_idx`,
//          or at `conv_cow_tbl[0, b_idx]` when `GMEGA_FLAG_CONV_OUT_SLOT` is set for O(1)
//          Conv1D pointer-swap!).
//        - When `split_hv == 0 && cow_mode == 0`, preserves 100% legacy in-place Tensor 2 write.
//   2. Fully unrolls `ps = 0` (k-projection + state update + optional CoW/canonical store) and
//      `ps = 1` (q-projection + output pack) inside the 2x-interleaved 8-row (`16 VRF`) SSM
//      inner loop:
//        - Eliminates the `for (int ps = 0; ps < 2; ++ps)` loop branch, `u0/u1` muxes, and
//          `wj = 0..1` wasted store loop iteration on `cow_mode == 0` / `cow_mode == 1`.
//        - Replaces the 8 wasted `v_f32_mov_dual_group_all_b` broadcasts + 8 `v_f32_sel_eq_u32_b`
//          muxes on `ps == 1` (16 VPU ops) with 1 `v_f32_sel_less_u32_b` merge + 4 predicated
//          `v_f32_mov_dual_group_all_vb` direct packs into `g_mo[oi]` (5 VPU ops, 0-ULP exact!).
//   3. Preserves 100% compatibility with `gdn_cow_tbl[ci, b] == -1` and `conv_cow_tbl[ci, b] == -1`
//      (R4 Area 3 Lazy-Commit CoW HBM write skip!).
//
// Static VLM: 40 KiB (`small_vlm = 0`). Zero SFU LUTs (`.tpc_metadata[4] == 0x00`),
// zero `.rodata`, zero relocs, zero VRF spills, zero `SW_L0CS` stores, `< 64 KiB` `.text`.
//
// Tensor Signatures (15 tensors, 100% drop-in ABI compatible with `banz_qwen4_gdn_mega_bf16.c`):
//   Tensor  0 (qkvz):              BF16  [qkvz_dim, T]               q|k|v|z contiguous 2D
//   Tensor  1 (conv_w):            BF16  [qkv_dim, 4]                taps [t-3, t-2, t-1, t]
//   Tensor  2 (conv_state):        BF16  [qkv_dim, 3, max_b]         canonical input (R/O if split_hv)
//   Tensor  3 (conv_state_cow):    BF16  [qkv_dim, 3, S_c]           CoW pool (cow!=0) OR canonical
//                                                                    ping-pong out (cow==0 && split_hv)
//   Tensor  4 (conv_cow_tbl):      INT32 [K_max, max_b]              CoW slots (-1 skips) OR [0,b] dst
//                                                                    slot if cow==0 && split_hv && bit5
//   Tensor  5 (ab_bf):             BF16  [2*H_v, T]                  a=[0:H_v], b=[H_v:2*H_v]
//   Tensor  6 (A_log):             FP32  [H_v]
//   Tensor  7 (dt_bias):           FP32  [H_v]
//   Tensor  8 (ssm_state):         FP32  [128, 128, H_v, S_g]        canonical + CoW pool (R/W)
//   Tensor  9 (gdn_cow_tbl):       INT32 [K_max, max_b]              CoW slots (-1 skips!)
//   Tensor 10 (gdn_norm_w):        BF16  [128]                       per-head RMSNorm weight
//   Tensor 11 (out):               BF16  [H_v*128, T]                final gated output
//   Tensor 12 (query_start_loc):   INT32 [B + 1]                     CSR token ranges [start, end)
//   Tensor 13 (cache_indices):     INT32 [B]                         SSM slot per sequence
//   Tensor 14 (has_initial_state): INT32 [B]                         SSM init flag per sequence
//
// SRF Signatures (11 SRFs, identical count/order to `banz_qwen4_gdn_mega_bf16.c`):
//   SRF  0 (batch_size):    int    B (>= 1)
//   SRF  1 (num_qk_heads):  int    H_qk (16 TP1, 8 TP2, 4 TP4)
//   SRF  2 (num_v_heads):   int    H_v  (32 TP1, 16 TP2, 8 TP4; divisible by H_qk)
//   SRF  3 (pad_slot_id):   int    sentinel slot id (e.g. -1)
//   SRF  4 (q_scale):       float  1.0f / sqrt(128.0f)
//   SRF  5 (b_stride):      int    <= B (typically min(B, 24))
//   SRF  6 (cow_mode):      int    0=canonical only, 1=CoW only, 2=both
//   SRF  7 (conv_has_init): int    -1=follow has_initial_state[b], 0=zero-init, 1=load conv_state
//   SRF  8 (norm_eps):      float  1e-6f
//   SRF  9 (norm_w_off):    float  0.0f (plain weight + exact 2-step BF16 rounding; 1.0f for 1+w)
//   SRF 10 (flags):         int    bit0=SILU(1), bit1=GATING(2), bit2=NORMSIG(4),
//                                  bit3=SPLIT_HV(8, allowed at cow_mode==0 AND cow_mode==1!),
//                                  bit4=SPLIT_V2(16, requires SPLIT_HV && !NORMSIG),
//                                  bit5=CONV_OUT_SLOT(32, cow_mode==0 && SPLIT_HV uses
//                                                     conv_cow_tbl[0, b] as dst slot in Tensor 3).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_qwen4_gdn_mega_24tpc_bf16.c -o banz_qwen4_gdn_mega_24tpc_bf16.o

#include "../common/tpc_math_safe.h"
#include "../common/banz_recurrent_tiles.h"
#ifdef BANZ_GDN_TILE4
#if !defined(BANZ_GDN_DECODE_ONLY) || !defined(BANZ_GDN_SINGLE_STEP)
#error "Tile4 requires the single-step decoder"
#endif
#include "../common/banz_recurrent_tile4.h"
static __local__ float64 tile_k[8], tile_q[8];
#endif

#define GMEGA24_CHUNK          16
#define GMEGA24_FLAG_SILU      (1 << 0)
#define GMEGA24_FLAG_GATING    (1 << 1)
#define GMEGA24_FLAG_NORMSIG   (1 << 2)
#define GMEGA24_FLAG_SPLIT_HV  (1 << 3)
#define GMEGA24_FLAG_SPLIT_V2  (1 << 4)
#define GMEGA24_FLAG_CONV_SLOT (1 << 5)
#define GMEGA24_SWAP_GRP                                                                       \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 40 KiB static per-TPC VLM (requires small_vlm = 0).
static __local__ float64 g_mq[2 * GMEGA24_CHUNK];
static __local__ float64 g_mk[2 * GMEGA24_CHUNK];
static __local__ float64 g_mv[2 * GMEGA24_CHUNK];
static __local__ float64 g_mo[2 * GMEGA24_CHUNK];
static __local__ float64 g_md[GMEGA24_CHUNK];
static __local__ float64 g_mb[GMEGA24_CHUNK];

// 128 B static per-TPC SLM.
static __local__ int g_mcow_gdn[GMEGA24_CHUNK];
static __local__ int g_mcow_conv[GMEGA24_CHUNK];

// Pure-VPU byte-splat into all 4 lanes of each u32 (strictly 1 VRF! Using TPC intrinsics
// prevents LLVM InstCombine from re-folding into widening `mul.i32 %D0` 2-VRF pairs!).
static inline uchar256 gmega24_splat_u8_mask(uint64 b) {
  const uint64 b2 = v_u32_or_b(b, v_u32_shl_b(b, 8u));
  return (uchar256)v_u32_or_b(b2, v_u32_shl_b(b2, 16u));
}

// Lossless BF16 -> FP32 broadcast vector load avoiding Clang BUILD_VECTOR-of-undef bug.
static inline float64 gmega24_ld_bf16_vec(__global void *addr) {
  const unsigned int bits = ((unsigned int)s_u16_ld_g(addr)) << 16u;
  return (float64)v_u32_mov_b(bits);
}

static inline float64 gmega24_bcast_dg_var(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
  const float64 lo = (dg == 0) ? d0 : d1;
  const float64 hi = (dg == 2) ? d2 : d3;
  return (dg < 2) ? lo : hi;
}

static inline float64 gmega24_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), x);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), x);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, GMEGA24_SWAP_GRP, x);
  x = x + v_f32_shuffle_b(x, m4, 0, x);
  x = x + v_f32_shuffle_b(x, m2, 0, x);
  return x + v_f32_shuffle_b(x, m1, 0, x);
}

#ifndef BANZ_GDN_TILE4
// Staggered dual-block (8-row) interleaved 4-way horizontal dot-product reduction:
// computes pa01/pb01 from rows {0,1,4,5} BEFORE rows {2,3,6,7} so peak temporary VRFs drop
// from 18 to 6 (0 VRF spills!) while keeping full 2-way interleaving & 0-ULP identical sum order!
static inline float128 gmega24_dot8_pair(float64 h0a, float64 h0b, float64 h1a, float64 h1b,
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
  qa = qa + v_f32_mov_group_b(qa, 0xFFFFFFFFu, GMEGA24_SWAP_GRP, qa);
  qb = qb + v_f32_mov_group_b(qb, 0xFFFFFFFFu, GMEGA24_SWAP_GRP, qb);
  qa = qa + v_f32_shuffle_b(qa, m4, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m4, 0, qb);
  qa = qa + v_f32_shuffle_b(qa, m2, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m2, 0, qb);
  qa = qa + v_f32_shuffle_b(qa, m1, 0, qa);
  qb = qb + v_f32_shuffle_b(qb, m1, 0, qb);
  return (float128){qa, qb};
}
#endif

// Single shared pure-VPU rsqrt helper (exact 4-step NR matching tpc_rsqrt_f32_safe for sx > 0).
static inline float64 gmega24_rsqrt_pos(float64 sx) {
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
  const float64 hx = 0.5f * sx;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return y;
}

// Depthwise k=4 causal conv1d + optional SiLU + race-free state update on one 128-ch head slice `c0`.
// `which`: 0 -> g_mq (L2-norm * q_scale), 1 -> g_mk (L2-norm), 2 -> g_mv (raw SW_LINEAR FP32).
// When `cow_mode == 0 && split_hv == 1`, `conv_state` (Tensor 2) is strictly READ-ONLY and the
// unique owner (`wr_conv == 1`) writes updated state to `conv_state_cow` (Tensor 3) at `can_dst_slot`!
static inline void gmega24_conv_head128(tensor qkvz,
                                        tensor conv_w,
                                        tensor conv_state,
                                        tensor conv_state_cow,
                                        int c0,
                                        int b_idx,
                                        int start,
                                        int c_len,
                                        int c_init,
                                        int apply_silu,
                                        int cow_mode,
                                        int split_hv,
                                        int can_dst_slot,
                                        int wr_conv,
                                        int which,
                                        float q_scale,
                                        uchar256 m4,
                                        uchar256 m2,
                                        uchar256 m1) {
  const float64 zf = (float64)0.0f;
  const float128 w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, conv_w, 0));
  const float128 w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 1, 0, 0, 0}, conv_w, 0));
  const float128 w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 2, 0, 0, 0}, conv_w, 0));
  const float128 w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 3, 0, 0, 0}, conv_w, 0));

  float128 s0 = {zf, zf}, s1 = {zf, zf}, s2 = {zf, zf};
  if (c_init != 0) {
    s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 0, b_idx, 0, 0}, conv_state, 0));
    s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 1, b_idx, 0, 0}, conv_state, 0));
    s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 2, b_idx, 0, 0}, conv_state, 0));
  }

  #pragma clang loop unroll(disable)
  for (int ci = 0; ci < c_len; ++ci) {
    const float128 xt = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b((int5){c0, start + ci, 0, 0, 0}, qkvz, 0));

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

    // Exact BF16 RHNE boundary matching standalone causal_conv1d_bf16.c -> gdn_recurrent.
    const bfloat128 y_bf = convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);
    const float128 fx = convert_bfloat128_to_float128(y_bf, SW_LINEAR);

    if (which < 2) {
      const float64 ss = gmega24_red_add(fx.v1 * fx.v1 + fx.v2 * fx.v2, m4, m2, m1);
      const float64 mul = gmega24_rsqrt_pos(ss + 1e-6f) * ((which == 0) ? q_scale : 1.0f);
      const float64 o0 = fx.v1 * mul;
      const float64 o1 = fx.v2 * mul;
      if (which == 0) {
        g_mq[ci] = o0; g_mq[GMEGA24_CHUNK + ci] = o1;
      } else {
        g_mk[ci] = o0; g_mk[GMEGA24_CHUNK + ci] = o1;
      }
    } else {
      g_mv[ci] = fx.v1; g_mv[GMEGA24_CHUNK + ci] = fx.v2;
      g_mo[ci] = zf;    g_mo[GMEGA24_CHUNK + ci] = zf;
    }

    // Roll conv state in VRF: [s0, s1, s2] <- [s1, s2, xt].
    s0 = s1;
    s1 = s2;
    s2 = xt;

    // Per-step CoW store (cow_mode == 1 or 2); skips HBM write cleanly when conv_cow_tbl[ci,b] == -1!
    if (cow_mode != 0 && wr_conv != 0) {
      const int cs = g_mcow_conv[ci];
      if (cs >= 0) {
        v_bf16_st_tnsr((int5){c0, 0, cs, 0, 0}, conv_state_cow,
                       convert_float128_to_bfloat128(s0, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){c0, 1, cs, 0, 0}, conv_state_cow,
                       convert_float128_to_bfloat128(s1, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){c0, 2, cs, 0, 0}, conv_state_cow,
                       convert_float128_to_bfloat128(s2, SW_RHNE), 0);
      }
    }
  }

  // Canonical end-of-chunk conv state write:
  //   - `cow_mode == 0 && split_hv == 1`: writes ONCE per unique head to Tensor 3 (`conv_state_cow`
  //     snapshot/out buffer at `can_dst_slot`), leaving Tensor 2 strictly read-only (0 WAR race!).
  //   - `cow_mode == 0 && split_hv == 0` or `cow_mode == 2`: writes in-place to Tensor 2 (`conv_state`).
  if ((cow_mode == 0 || cow_mode == 2) && wr_conv != 0 && can_dst_slot >= 0) {
    const bfloat128 b0 = convert_float128_to_bfloat128(s0, SW_RHNE);
    const bfloat128 b1 = convert_float128_to_bfloat128(s1, SW_RHNE);
    const bfloat128 b2 = convert_float128_to_bfloat128(s2, SW_RHNE);
    if (cow_mode == 0 && split_hv != 0) {
      v_bf16_st_tnsr((int5){c0, 0, can_dst_slot, 0, 0}, conv_state_cow, b0, 0);
      v_bf16_st_tnsr((int5){c0, 1, can_dst_slot, 0, 0}, conv_state_cow, b1, 0);
      v_bf16_st_tnsr((int5){c0, 2, can_dst_slot, 0, 0}, conv_state_cow, b2, 0);
    } else {
      v_bf16_st_tnsr((int5){c0, 0, can_dst_slot, 0, 0}, conv_state, b0, 0);
      v_bf16_st_tnsr((int5){c0, 1, can_dst_slot, 0, 0}, conv_state, b1, 0);
      v_bf16_st_tnsr((int5){c0, 2, can_dst_slot, 0, 0}, conv_state, b2, 0);
    }
  }
}

void main(tensor qkvz,
          tensor conv_w,
          tensor conv_state,
          tensor conv_state_cow,
          tensor conv_cow_tbl,
          tensor ab_bf,
          tensor A_log,
          tensor dt_bias,
          tensor ssm_state,
          tensor gdn_cow_tbl,
          tensor gdn_norm_w,
          tensor out,
          tensor query_start_loc,
          tensor cache_indices,
          tensor has_initial_state,
          int batch_size,
#ifdef BANZ_GDN_DECODE_ONLY
          int input_num_qk_heads,
          int input_num_v_heads,
          int pad_slot_id,
          float q_scale,
          int b_stride,
          int input_cow_mode,
          int input_conv_has_init,
          float norm_eps,
          float norm_w_off,
          int input_flags) {
  // Separate ELF for the ordinary one-token path. Keep the SRF layout identical
  // so the runner can reuse its validated tensor descriptors and launch grid.
  const int num_qk_heads = 16;
  const int num_v_heads = 32;
  const int cow_mode = 0;
  const int conv_has_init = -1;
  const int flags = 7;
  if (input_num_qk_heads != num_qk_heads || input_num_v_heads != num_v_heads ||
      input_cow_mode != cow_mode || input_conv_has_init != conv_has_init ||
      input_flags != flags) return;
#else
          int num_qk_heads,
          int num_v_heads,
          int pad_slot_id,
          float q_scale,
          int b_stride,
          int cow_mode,
          int conv_has_init,
          float norm_eps,
          float norm_w_off,
          int flags) {
#endif
  // Fail-closed parameter and dimension validation.
  if (batch_size <= 0 || num_qk_heads <= 0 || num_v_heads <= 0 || b_stride <= 0) return;
  if (num_qk_heads > 128 || num_v_heads > 256) return;
  if ((num_v_heads % num_qk_heads) != 0) return;
  if (cow_mode < 0 || cow_mode > 2) return;

  const int gqa           = num_v_heads / num_qk_heads;
  const int qkv_dim       = (2 * num_qk_heads + num_v_heads) << 7;
  const int out_dim       = num_v_heads << 7;
  const int qkvz_dim      = qkv_dim + out_dim;
  const int total_t       = (int)get_dim_size(qkvz, 1);
  const int conv_sb       = (int)get_dim_size(conv_state, 2);
  const int ssm_slots     = (int)get_dim_size(ssm_state, 3);
  const int apply_silu    = (flags & GMEGA24_FLAG_SILU) ? 1 : 0;
  const int fuse_gating   = (flags & GMEGA24_FLAG_GATING) ? 1 : 0;
  const int apply_normsig = (flags & GMEGA24_FLAG_NORMSIG) ? 1 : 0;
  const int split_hv      = (flags & GMEGA24_FLAG_SPLIT_HV) ? 1 : 0;
  const int split_v2      = (flags & GMEGA24_FLAG_SPLIT_V2) ? 1 : 0;
  const int conv_out_slot = (flags & GMEGA24_FLAG_CONV_SLOT) ? 1 : 0;

  // Fail-closed race safety guards:
  //   - `split_hv` at `cow_mode == 0` is 100% race-free (reads Tensor 2 R/O, writes Tensor 3 out).
  //   - `split_hv` at `cow_mode == 1` is 100% race-free (reads Tensor 2 R/O, writes CoW Tensor 3).
  //   - `split_hv` at `cow_mode == 2` would write Tensor 2 in-place -> only allowed if `gqa == 1`.
  //   - `split_v2` splits V=128 across 2 boxes -> requires `split_hv` and `!apply_normsig`.
  if (split_hv && cow_mode == 2 && gqa > 1) return;
  if (split_v2 && (!split_hv || apply_normsig)) return;

  if ((int)get_dim_size(qkvz, 0) < (apply_normsig ? qkvz_dim : qkv_dim) ||
      (int)get_dim_size(conv_w, 0) < qkv_dim || (int)get_dim_size(conv_w, 1) < 4 ||
      (int)get_dim_size(conv_state, 0) < qkv_dim || (int)get_dim_size(conv_state, 1) < 3 ||
      (int)get_dim_size(ab_bf, 0) < (2 * num_v_heads) || (int)get_dim_size(ab_bf, 1) < total_t ||
      (int)get_dim_size(ssm_state, 0) != 128 || (int)get_dim_size(ssm_state, 1) != 128 ||
      (int)get_dim_size(ssm_state, 2) < num_v_heads || ssm_slots <= 0 ||
      (int)get_dim_size(out, 0) < out_dim || (int)get_dim_size(out, 1) < total_t) {
    return;
  }
  if (fuse_gating && ((int)get_dim_size(A_log, 0) < num_v_heads ||
                      (int)get_dim_size(dt_bias, 0) < num_v_heads)) {
    return;
  }
  if (apply_normsig && ((int)get_dim_size(gdn_norm_w, 0) < 128 || !(norm_eps > 0.0f))) return;

  const int need_conv_cow_buf = (cow_mode != 0 || split_hv != 0) ? 1 : 0;
  const int need_conv_tbl     = (cow_mode != 0 || (split_hv != 0 && conv_out_slot != 0)) ? 1 : 0;
  const int conv_cow_s = need_conv_cow_buf ? (int)get_dim_size(conv_state_cow, 2) : 0;
  const int conv_cow_k = need_conv_tbl ? (int)get_dim_size(conv_cow_tbl, 0) : 0;
  const int conv_cow_b = need_conv_tbl ? (int)get_dim_size(conv_cow_tbl, 1) : 0;
  const int gdn_cow_k  = (cow_mode != 0) ? (int)get_dim_size(gdn_cow_tbl, 0) : 0;
  const int gdn_cow_b  = (cow_mode != 0) ? (int)get_dim_size(gdn_cow_tbl, 1) : 0;
  if (need_conv_cow_buf && ((int)get_dim_size(conv_state_cow, 0) < qkv_dim ||
                            (int)get_dim_size(conv_state_cow, 1) < 3 ||
                            conv_cow_s <= 0)) {
    return;
  }

  const int qsl_sz = (int)get_dim_size(query_start_loc, 0);
  const int ci_sz  = (int)get_dim_size(cache_indices, 0);
  const int hi_sz  = (int)get_dim_size(has_initial_state, 0);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int vh_b = split_v2 ? s_i32_max(beg[0], 0) : 0;
  const int vh_e = split_v2 ? s_i32_min(end[0], 2) : ((beg[0] == 0) ? 2 : 0);
#ifdef BANZ_GDN_DECODE_ONLY
  // The host emits one QK head per box. Its batch box divides B exactly.
  // Use the first 24 boxes as workers, keeping each QK head and both V
  // heads on one worker so the convolution state has a single writer.
  if (vh_b >= vh_e || beg[1] >= 16 || beg[2] >= b_stride) return;
  const int box = end[2] - beg[2];
  const int worker = banz_recurrent_worker(beg[1], beg[2] / box, 16);
  if (worker >= 24) return;
#else
  const int dim1_lim = split_hv ? num_v_heads : num_qk_heads;
  const int d1_b = s_i32_max(beg[1], 0);
  const int d1_e = s_i32_min(end[1], dim1_lim);
  const int bw_b = s_i32_max(beg[2], 0);
  const int bw_e = s_i32_min(end[2], b_stride);
  if (vh_b >= vh_e || d1_b >= d1_e || bw_b >= bw_e) return;
#endif
  const int rb_beg = vh_b << 6;
  const int rb_end = vh_e << 6;
  const int own_v_cow = (vh_b == 0) ? 1 : 0;

  const uint64 lid0    = read_lane_id_4b_b();
  const uint64 g8_0    = lid0 & 7u;
  const uint64 grp_b0  = (lid0 & 8u) << 2u;
  const uchar256 m4    = gmega24_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 4u));
  const uchar256 m2    = gmega24_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 2u));
  const uchar256 m1    = gmega24_splat_u8_mask(0x80u | grp_b0 | (g8_0 ^ 1u));
  const float64 zf     = (float64)0.0f;
  const float64 inv128 = (float64)(1.0f / 128.0f);

  const int eff_b = s_i32_min(batch_size, conv_sb);
#ifdef BANZ_GDN_DECODE_ONLY
  const int units = eff_b * 16;
  const int workers = s_i32_min(units, 24);
  if (worker >= workers) return;
  const int first = banz_recurrent_boundary(worker, units, workers);
  const int last = banz_recurrent_boundary(worker + 1, units, workers);
  #pragma clang loop unroll(disable)
  for (int tile = first; tile < last; ++tile) {
    const int b_idx = tile >> 4;
    const int d1_b = tile & 15;
    const int d1_e = d1_b + 1;
#else
#ifdef BANZ_GDN_BATCH_RANGE
  // A non-wrapping launch assigns each box a contiguous range of sequences.
  const int first_b = b_stride >= eff_b ? bw_b : 0;
  const int last_b = b_stride >= eff_b ? s_i32_min(bw_e, eff_b) : eff_b;
  int b_rem = first_b;
#else
  const int first_b = 0, last_b = eff_b;
  int b_rem = 0;
#endif
  // Constant step 1 avoids Gaudi 2 variable-stride HW loop errata (`var_loops == 0`).
  #pragma clang loop unroll(disable)
  for (int b_idx = first_b; b_idx < last_b; ++b_idx) {
    const int my_b = (b_rem >= bw_b && b_rem < bw_e) ? 1 : 0;
    ++b_rem;
    if (b_rem == b_stride) b_rem = 0;
    if (!my_b) continue;
#endif

    if (b_idx + 1 >= qsl_sz || b_idx >= ci_sz || b_idx >= hi_sz) continue;
    const int start   = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, query_start_loc));
    const int seq_end = s_i32_ld_g(gen_addr((int5){b_idx + 1, 0, 0, 0, 0}, query_start_loc));
    if (seq_end < 0) break;
#ifdef BANZ_GDN_DECODE_ONLY
    const int c_len = 1;
    if (seq_end - start != c_len) continue;
#else
    const int c_len = seq_end - start;
#endif
    if (start < 0 || c_len <= 0 || c_len > GMEGA24_CHUNK || seq_end > total_t) continue;

    const int slot     = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_indices));
    const int ssm_init = (s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, has_initial_state)) != 0) ? 1 : 0;
    const int c_init   = (conv_has_init < 0) ? ssm_init : ((conv_has_init != 0) ? 1 : 0);
    const int bad_slot = (slot < 0 || slot == pad_slot_id || slot >= ssm_slots) ? 1 : 0;

    // Resolve canonical conv_state destination slot for `cow_mode == 0` / `cow_mode == 2`.
    int can_conv_dst = b_idx;
    if (cow_mode == 0 && split_hv != 0) {
      if (conv_out_slot != 0) {
        can_conv_dst = -1;
        if (conv_cow_k > 0 && b_idx < conv_cow_b) {
          const int cand = s_i32_ld_g(gen_addr((int5){0, b_idx, 0, 0, 0}, conv_cow_tbl));
          if (cand >= 0 && cand < conv_cow_s) can_conv_dst = cand;
        }
      } else {
        can_conv_dst = (b_idx < conv_cow_s) ? b_idx : -1;
      }
    }

    if (!bad_slot && cow_mode != 0) {
      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < c_len; ++ci) {
        int gs_cand = -1;
        if (ci < gdn_cow_k && b_idx < gdn_cow_b) {
          const int cand = s_i32_ld_g(gen_addr((int5){ci, b_idx, 0, 0, 0}, gdn_cow_tbl));
          if (cand >= 0 && cand != pad_slot_id && cand != slot && cand < ssm_slots) gs_cand = cand;
        }
        g_mcow_gdn[ci] = gs_cand;

        int cs_cand = -1;
        if (ci < conv_cow_k && b_idx < conv_cow_b) {
          const int cand = s_i32_ld_g(gen_addr((int5){ci, b_idx, 0, 0, 0}, conv_cow_tbl));
          if (cand >= 0 && cand < conv_cow_s) cs_cand = cand;
        }
        g_mcow_conv[ci] = cs_cand;
      }
    }

    #pragma clang loop unroll(disable)
    for (int wi = d1_b; wi < d1_e; ++wi) {
      const int h_qk       = split_hv ? (wi / gqa) : wi;
      const int sub_cnt    = split_hv ? 1 : gqa;
      const int hv_base    = split_hv ? wi : (h_qk * gqa);
      const int own_qk_cow = own_v_cow && (!split_hv || ((wi - h_qk * gqa) == 0));
      if (bad_slot) {
        const bfloat128 bz = (bfloat128)(bf16)0.0f;
        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < sub_cnt; ++sub) {
          const int o_col = (hv_base + sub) << 7;
          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            if (vh_b == 0 && vh_e == 2) {
              v_bf16_st_tnsr((int5){o_col, start + ci, 0, 0, 0}, out, bz, 0);
            } else {
              v_bf16_st_tnsr_partial((int5){o_col + (vh_b << 6), start + ci, 0, 0, 0},
                                     out, bz, 63, 0, 0);
            }
          }
        }
        continue;
      }

      // Unified loop keeps ONE inline copy of gmega24_conv_head128:
      //   sub == -2 -> Q head conv1d + SiLU + L2-norm (* q_scale)
      //   sub == -1 -> K head conv1d + SiLU + L2-norm
      //   sub >=  0 -> V head conv1d + SiLU -> ab BF16 gating -> unrolled 8-row SSM -> norm+sig!
      #pragma clang loop unroll(disable)
      for (int sub = -2; sub < sub_cnt; ++sub) {
        const int hv = hv_base + ((sub >= 0) ? sub : 0);
        const int which = (sub < 0) ? (sub + 2) : 2;
        const int c0_hd = (sub == -2) ? (h_qk << 7)
                          : ((sub == -1) ? ((num_qk_heads + h_qk) << 7)
                                         : ((2 * num_qk_heads + hv) << 7));
        const int wr_conv = (sub >= 0) ? own_v_cow : own_qk_cow;
        gmega24_conv_head128(qkvz, conv_w, conv_state, conv_state_cow,
                             c0_hd, b_idx, start, c_len, c_init, apply_silu, cow_mode, split_hv,
                             can_conv_dst, wr_conv, which, q_scale, m4, m2, m1);
        if (sub < 0) continue;

        // Compute scalar per-head exp(A_log) and dt_bias once per V-head.
        float64 exp_a_v = zf;
        float64 dtb_v = zf;
        if (fuse_gating) {
          const float ax = s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log));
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
          dtb_v = v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, dt_bias));
        }

        // Compute g_md[ci] = exp(-exp(A_log) * softplus(a + dt_bias)) and g_mb[ci] = sigmoid(b).
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          const int t = start + ci;
          const float64 aa = gmega24_ld_bf16_vec(gen_addr((int5){hv, t, 0, 0, 0}, ab_bf));
          const float64 bb = gmega24_ld_bf16_vec(
              gen_addr((int5){num_v_heads + hv, t, 0, 0, 0}, ab_bf));
          float64 g_val = aa;
          g_mb[ci] = bb;
          #pragma clang loop unroll(disable)
          for (int st = 0; st < 3; ++st) {
            const float64 zg = (st == 0) ? bb : (aa + dtb_v);
            const uint64 zabs = (uint64)zg & 0x7FFFFFFFu;
            const float64 e = tpc_exp_f32_safe((st == 2) ? g_val : -(float64)zabs);
            if (st == 2 || !fuse_gating) {
              if (st == 2) g_md[ci] = e;
              continue;
            }
            const float64 den = ((st == 0) ? 1.0f : 2.0f) + e;
            float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
            inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
            inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
            inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
            if (st == 0) {
              const float64 sig0 = v_f32_sel_geq_f32_b(zg, 0.0f, inv, e * inv);
              g_mb[ci] = v_f32_sel_grt_u32_b(zabs, 0x7F800000u, zg, sig0);
            } else {
              const float64 s = e * inv;
              const float64 s2 = s * s;
              float64 poly = v_f32_mac_b(1.0f / 11.0f, s2, 1.0f / 9.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f, 0);
              const float64 sp = v_f32_sel_grt_f32_b(
                  zg, 20.0f, zg, v_f32_max_b(zg, 0.0f) + 2.0f * s * poly);
              g_val = (-exp_a_v) * sp;
            }
          }
        }

#ifdef BANZ_GDN_TILE4
        // 0 starts empty, 1 resumes tiled state, 2 imports canonical prefill.
        const int import_state =
            s_i32_ld_g(gen_addr((int5){b_idx,0,0,0,0},has_initial_state)) == 2;
        BANZ_TILE4_EXPAND(tile_k, g_mk[0], g_mk[GMEGA24_CHUNK], 0);
        BANZ_TILE4_EXPAND(tile_k, g_mk[0], g_mk[GMEGA24_CHUNK], 1);
        BANZ_TILE4_EXPAND(tile_k, g_mk[0], g_mk[GMEGA24_CHUNK], 2);
        BANZ_TILE4_EXPAND(tile_k, g_mk[0], g_mk[GMEGA24_CHUNK], 3);
        BANZ_TILE4_EXPAND(tile_q, g_mq[0], g_mq[GMEGA24_CHUNK], 0);
        BANZ_TILE4_EXPAND(tile_q, g_mq[0], g_mq[GMEGA24_CHUNK], 1);
        BANZ_TILE4_EXPAND(tile_q, g_mq[0], g_mq[GMEGA24_CHUNK], 2);
        BANZ_TILE4_EXPAND(tile_q, g_mq[0], g_mq[GMEGA24_CHUNK], 3);
#endif
        // 3. Exact 2x-interleaved 8-row packed FP32 state recurrence with FULLY UNROLLED ps=0/1!
        //    Eliminates ps-loop branch, 8 wasted mov_dual_group_all broadcasts & 8 sel_eq muxes
        //    on ps==1 -> 5-op predicated direct lane-pack into g_mo[oi] (0-ULP bit-exact!).
        //    Local lane masks keep peak VRF usage <= 30/40 (literal 0 VRF spills!).
        const uint64 lid_r     = read_lane_id_4b_b();
        const uint64 lid_no4   = lid_r & ~4u;
        const uint64 g8        = lid_r & 7u;
        const uint64 dg_id     = (lid_r >> 4u) & 3u;
        const uchar256 m_v0123 = gmega24_splat_u8_mask(0x80u | dg_id);
        const uchar256 m_v4567 = (uchar256)v_u32_add_b((uint64)m_v0123, 0x04040404u);
        #pragma clang loop unroll(disable)
        for (int rb = rb_beg; rb < rb_end; rb += 8) {
          const int vh = rb >> 6;
          const int dg = (rb >> 4) & 3;
          const int j8 = (rb & 8);
          const unsigned int rb64 = (unsigned int)(rb & 63);
          const bool64 pm0 = v_u32_cmp_eq_b(lid_no4, rb64);
          const bool64 pm1 = v_u32_cmp_eq_b(lid_no4, rb64 + 1u);
          const bool64 pm2 = v_u32_cmp_eq_b(lid_no4, rb64 + 2u);
          const bool64 pm3 = v_u32_cmp_eq_b(lid_no4, rb64 + 3u);

          float64 h0a = zf, h0b = zf, h1a = zf, h1b = zf;
          float64 h2a = zf, h2b = zf, h3a = zf, h3b = zf;
          float64 p0a = zf, p0b = zf, p1a = zf, p1b = zf;
          float64 p2a = zf, p2b = zf, p3a = zf, p3b = zf;
          if (ssm_init) {
#ifdef BANZ_GDN_TILE4
            int5 cl0 = {0, rb, hv, slot, 0};
            h0a = v_f32_ld_tnsr_b(cl0, ssm_state, 0);
            int5 cl1 = {64, rb, hv, slot, 0};
            h0b = v_f32_ld_tnsr_b(cl1, ssm_state, 0);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, h1a, h1b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, h2a, h2b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, h3a, h3b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, p0a, p0b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, p1a, p1b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, p2a, p2b);
            BANZ_TILE4_LOAD_NEXT(ssm_state, cl0, cl1, p3a, p3b);
#else
            int5 cl = {0, rb, hv, slot, 0};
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
#endif
#ifdef BANZ_GDN_TILE4
            if (import_state) {
              BANZ_TILE4_TRANSPOSE(h0a, h1a, h2a, h3a);
              BANZ_TILE4_TRANSPOSE(h0b, h1b, h2b, h3b);
              BANZ_TILE4_TRANSPOSE(p0a, p1a, p2a, p3a);
              BANZ_TILE4_TRANSPOSE(p0b, p1b, p2b, p3b);
            }
#endif
          }

#ifdef BANZ_GDN_SINGLE_STEP
          if (c_len == 1 && cow_mode == 0) {
            const int ci = 0;
#define BANZ_GDN_CANONICAL_STEP
#include "banz_qwen4_gdn_update.inc"
#undef BANZ_GDN_CANONICAL_STEP
          } else
#endif
          {
            #pragma clang loop unroll(disable)
            for (int ci = 0; ci < c_len; ++ci) {
#include "banz_qwen4_gdn_update.inc"
            }
          }
        }

        // 4 & 5. Fused per-head 128-wide RMSNorm + `y * sigmoid(z)` straight from VLM `g_mo`!
        // Preserves exact 2-step BF16 rounding parity with `qwen4_hc_pre_fused_bf16` mode 1.
        float64 nw0 = zf, nw1 = zf;
        if (apply_normsig) {
          const float128 wg = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gdn_norm_w, 0));
          nw0 = v_f32_add_b(wg.v1, norm_w_off);
          nw1 = v_f32_add_b(wg.v2, norm_w_off);
        }
        const int o_col = hv << 7;
        const int z_col = qkv_dim + o_col;
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          const int t = start + ci;
          if (!apply_normsig) {
            if (vh_b == 0 && vh_e == 2) {
              v_bf16_st_tnsr((int5){o_col, t, 0, 0, 0}, out,
                  convert_float128_to_bfloat128(
                      (float128){g_mo[ci], g_mo[GMEGA24_CHUNK + ci]}, SW_LINEAR | SW_RHNE), 0);
            } else {
              const bfloat128 bh = convert_float128_to_bfloat128(
                  (float128){g_mo[(vh_b << 4) + ci], zf}, SW_LINEAR | SW_RHNE);
              v_bf16_st_tnsr_partial((int5){o_col + (vh_b << 6), t, 0, 0, 0}, out, bh, 63, 0, 0);
            }
            continue;
          }
          const bfloat128 x_bf = convert_float128_to_bfloat128(
              (float128){g_mo[ci], g_mo[GMEGA24_CHUNK + ci]}, SW_LINEAR | SW_RHNE);
          const float128 ss = v_bf16_mac_acc32_b(x_bf, x_bf, (float128){zf, zf});
          const float64 inv = gmega24_rsqrt_pos(gmega24_red_add(ss.v1 + ss.v2, m4, m2, m1) * inv128 + norm_eps);
          const float128 xf = v_convert_bf16_to_f32_all_b(x_bf);
          float128 scaled_x = {xf.v1 * inv, xf.v2 * inv};
          if (norm_w_off == 0.0f) {
            scaled_x = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(scaled_x, SW_RHNE));
          }
          const bfloat128 n_bf = convert_float128_to_bfloat128(
              (float128){scaled_x.v1 * nw0, scaled_x.v2 * nw1}, SW_RHNE);
          const float128 nf = v_convert_bf16_to_f32_all_b(n_bf);
          const float128 zv = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){z_col, t, 0, 0, 0}, qkvz, 0));
          float64 o0 = zf, o1 = zf;
          #pragma clang loop unroll(disable)
          for (int p = 0; p < 2; ++p) {
            const float64 nv = (p == 0) ? nf.v1 : nf.v2;
            const float64 zp = (p == 0) ? zv.v1 : zv.v2;
            const float64 yv = nv * tpc_sigmoid_f32_safe(zp);
            if (p == 0) o0 = yv; else o1 = yv;
          }
          v_bf16_st_tnsr((int5){o_col, t, 0, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE), 0);
        }
      }
    }
  }
}
