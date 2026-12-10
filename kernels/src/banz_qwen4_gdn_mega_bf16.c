// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Qwen4 5-in-1 GDN Layer TPC Megakernel
// (`kernels/src/banz_qwen4_gdn_mega_bf16.c` - Fable Phase 3 #16).
//
// Fuses ALL 5 consecutive TPC-only ops inside each of Qwen4's 30 GDN layers (between
// `{gdn_qkvz, gdn_ab}` MME and `gdn_out` MME) into a SINGLE Direct-SCAL TPC launch with
// ZERO internal barriers and ZERO intermediate HBM/SRAM round-trips (`s_qkvz` in-place write,
// `s_ab_f32` buffer, and `s_gdn_out` norm/gate round-trips eliminated!):
//   1. `causal_conv1d_bf16` (k=4 depthwise conv + SiLU + canonical/CoW rolling state update)
//   2. `qwen4_hc_ops_bf16` mode 4 (`ab_cast`: reads `s_ab_bf` BF16 directly, drops `s_ab_f32`!)
//   3. `gdn_recurrent` / `banz_decode_slim_kda_bf16` (Q/K L2-norm, softplus decay, beta sigmoid,
//      4-row packed FP32 state recurrence + canonical/CoW rollback slots, `seq_len <= 16`)
//   4. `rmsnorm_bf16` (128-wide per-head RMSNorm with `gdn_norm_w`, exact 2-step BF16 rounding
//      when `norm_w_off == 0.0f`!)
//   5. `sigmoid_mul_bf16` mode 0 (`norm_out * sigmoid(z)` reading `z` straight from `s_qkvz`!)
//
// Impact across all 30 GDN layers (on BOTH bare B=1 decode AND T=8 DFlash2 verify!):
//   - vs default (`fused_gdn_norm_sig=off`, 5 ops + 3 barriers/layer): -120 launches, -90 barriers!
//   - vs `fused_gdn_norm_sig=on` (4 ops + 2 barriers/layer):           -90 launches,  -60 barriers!
//
// 100% Race-Free QK-Head Ownership (`grid = {1, H_qk, b_stride}`, `box = {1, 1, 1}`):
//   - Each work-item owns ONE QK head `h_qk in [0, H_qk)` and its `gqa = H_v / H_qk` V-heads
//     (`gqa = 2` on Qwen4: TP1 `16/32`, TP2 `8/16`, TP4 `4/8`).
//   - `q[h_qk]` and `k[h_qk]` conv1d+SiLU, conv_state write, and L2-norm run ONCE per pair
//     (2x less Q/K conv+norm work AND zero WAR race on in-place canonical `conv_state`!).
//   - Preserves exact BF16 rounding boundaries between conv1d->gdn_rec->rmsnorm->sigmoid_mul
//     for 0-ULP bit-exact parity with the 5 unfused kernels!
//
// Static VLM: `40 KiB` (`4 KiB` smaller than `banz_decode_slim_kda_bf16.c`! Requires `small_vlm=0`).
// Zero SFU LUTs (`.tpc_metadata[4] == 0x00`), zero `.rodata`, zero `SW_L0CS` on stores,
// zero variable-stride HW loops (`var_loops == 0`), explicit intra-32B `grp_bit` on shuffles.
//
// Tensor Signatures (15 tensors <= 16 Direct-SCAL max; reuses existing runner device tensors!):
//   Tensor  0 (qkvz):              BF16  [qkvz_dim, T]               q|k|v|z contiguous 2D
//                                        (TP1: 12288 = 2048+2048+4096+4096)
//   Tensor  1 (conv_w):            BF16  [qkv_dim, 4]                taps [t-3, t-2, t-1, t]
//   Tensor  2 (conv_state):        BF16  [qkv_dim, 3, max_b]         canonical rolling state
//   Tensor  3 (conv_state_cow):    BF16  [qkv_dim, 3, S_c]           CoW pool (unread if cow_mode==0)
//   Tensor  4 (conv_cow_tbl):      INT32 [K_max, max_b]              CoW slots (unread if cow_mode==0)
//   Tensor  5 (ab_bf):             BF16  [2*H_v, T]                  a=[0:H_v], b=[H_v:2*H_v]
//   Tensor  6 (A_log):             FP32  [H_v]
//   Tensor  7 (dt_bias):           FP32  [H_v]
//   Tensor  8 (ssm_state):         FP32  [128, 128, H_v, S_g]        canonical + CoW pool (R/W)
//   Tensor  9 (gdn_cow_tbl):       INT32 [K_max, max_b]              CoW slots (unread if cow_mode==0)
//   Tensor 10 (gdn_norm_w):        BF16  [128]                       per-head RMSNorm weight
//   Tensor 11 (out):               BF16  [H_v*128, T]                final gated output (for gdn_out MME)
//   Tensor 12 (query_start_loc):   INT32 [B + 1]                     CSR token ranges [start, end)
//   Tensor 13 (cache_indices):     INT32 [B]                         SSM slot per sequence
//   Tensor 14 (has_initial_state): INT32 [B]                         SSM init flag per sequence
//
// SRF Signatures (11 SRFs):
//   SRF  0 (batch_size):    int    B (>= 1)
//   SRF  1 (num_qk_heads):  int    H_qk (16 TP1, 8 TP2, 4 TP4)
//   SRF  2 (num_v_heads):   int    H_v  (32 TP1, 16 TP2, 8 TP4; must be divisible by H_qk)
//   SRF  3 (pad_slot_id):   int    sentinel slot id (e.g. -1)
//   SRF  4 (q_scale):       float  1.0f / sqrt(128.0f)
//   SRF  5 (b_stride):      int    <= B (typically B)
//   SRF  6 (cow_mode):      int    0=canonical only, 1=CoW only (verify rollback-safe!), 2=both
//   SRF  7 (conv_has_init): int    -1=follow has_initial_state[b], 0=zero-init conv, 1=load conv_state
//   SRF  8 (norm_eps):      float  1e-6f
//   SRF  9 (norm_w_off):    float  0.0f (plain weight + exact 2-step BF16 rounding; 1.0f for 1+w)
//   SRF 10 (flags):         int    bit0=apply_silu(1), bit1=fuse_gating(2), bit2=apply_norm_sig(4),
//                                  bit3=split_hv(8, grid={1,H_v,B}, cow_mode==1 ONLY),
//                                  bit4=split_v2(16, grid={2,H_v,B}, requires split_hv=1, cow_mode==1,
//                                                and apply_norm_sig==0 for separate norm+sig op!).
//                                  (pass 7 for default 5-op Qwen4 GDN megakernel; 15 for 32-item verify;
//                                   27 (1|2|8|16) for 64-item verify with external norm+sig!)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_qwen4_gdn_mega_bf16.c -o banz_qwen4_gdn_mega_bf16.o

#include "../common/tpc_math_safe.h"

#define GMEGA_CHUNK 16
#define GMEGA_FLAG_SILU     (1 << 0)
#define GMEGA_FLAG_GATING   (1 << 1)
#define GMEGA_FLAG_NORMSIG  (1 << 2)
#define GMEGA_FLAG_SPLIT_HV (1 << 3)
#define GMEGA_FLAG_SPLIT_V2 (1 << 4)
#define GMEGA_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 40 KiB static per-TPC VLM (requires small_vlm = 0).
static __local__ float64 g_mq[2 * GMEGA_CHUNK];
static __local__ float64 g_mk[2 * GMEGA_CHUNK];
static __local__ float64 g_mv[2 * GMEGA_CHUNK];
static __local__ float64 g_mo[2 * GMEGA_CHUNK];
static __local__ float64 g_md[GMEGA_CHUNK];
static __local__ float64 g_mb[GMEGA_CHUNK];

// 128 B static per-TPC SLM.
static __local__ int g_mcow_gdn[GMEGA_CHUNK];
static __local__ int g_mcow_conv[GMEGA_CHUNK];

// Lossless BF16 -> FP32 broadcast vector load avoiding Clang BUILD_VECTOR-of-undef bug.
static inline float64 gmega_ld_bf16_vec(__global void *addr) {
  const unsigned int bits = ((unsigned int)s_u16_ld_g(addr)) << 16u;
  return (float64)v_u32_mov_b(bits);
}

static inline float64 gmega_bcast_dg_var(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 lo = v_f32_sel_eq_i32_b((int64)dg, 0, d0, d1);
  const float64 hi = v_f32_sel_eq_i32_b((int64)dg, 2, d2, d3);
  return v_f32_sel_less_i32_b((int64)dg, 2, lo, hi);
}

static inline float64 gmega_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, GMEGA_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

// Dual-block (8-row) interleaved 4-way horizontal reduction: hides 4-cycle VPU RAW latency
// across every butterfly step while preserving IDENTICAL 0-ULP FP32 sum order per row!
static inline float128 gmega_red4_pair(float64 a0, float64 a1, float64 a2, float64 a3,
                                       float64 b0, float64 b1, float64 b2, float64 b3,
                                       uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 pa01 =
      v_f32_mov_dual_group_all_b(a1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a0) +
      v_f32_mov_dual_group_all_b(a0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a1);
  const float64 pb01 =
      v_f32_mov_dual_group_all_b(b1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b0) +
      v_f32_mov_dual_group_all_b(b0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b1);
  const float64 pa23 =
      v_f32_mov_dual_group_all_b(a3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a2) +
      v_f32_mov_dual_group_all_b(a2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a3);
  const float64 pb23 =
      v_f32_mov_dual_group_all_b(b3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b2) +
      v_f32_mov_dual_group_all_b(b2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b3);
  float64 ua = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  float64 ub = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  ua = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ua);
  ub = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ub);
  float64 wa = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  float64 wb = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  wa = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wa);
  wb = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wb);
  float64 qa = ua + wa;
  float64 qb = ub + wb;
  qa = qa + v_f32_mov_group_b(qa, 0xFFFFFFFFu, GMEGA_SWAP_GRP, 0);
  qb = qb + v_f32_mov_group_b(qb, 0xFFFFFFFFu, GMEGA_SWAP_GRP, 0);
  qa = qa + v_f32_shuffle_b(qa, m4, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m4, 0, 0);
  qa = qa + v_f32_shuffle_b(qa, m2, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m2, 0, 0);
  qa = qa + v_f32_shuffle_b(qa, m1, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m1, 0, 0);
  return (float128){qa, qb};
}

// Single shared pure-VPU rsqrt helper (exact 4-step NR matching tpc_rsqrt_f32_safe for sx > 0).
static inline float64 gmega_rsqrt_pos(float64 sx) {
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
  const float64 hx = 0.5f * sx;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return y;
}

// Depthwise k=4 causal conv1d + optional SiLU + state update on one 128-channel head slice `c0`.
// `which`: 0 -> g_mq (L2-norm * q_scale), 1 -> g_mk (L2-norm), 2 -> g_mv (raw SW_LINEAR FP32).
// Rounds conv1d+SiLU output through BF16 RHNE to match unfused causal_conv1d_bf16 bit-for-bit!
static inline void gmega_conv_head128(tensor qkvz,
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
      // Rolled 2-half call shares one pure-VPU tpc_sigmoid_f32_safe site to keep .text compact!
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
      const float64 ss = gmega_red_add(fx.v1 * fx.v1 + fx.v2 * fx.v2, m4, m2, m1);
      const float64 mul = gmega_rsqrt_pos(ss + 1e-6f) * ((which == 0) ? q_scale : 1.0f);
      const float64 o0 = fx.v1 * mul;
      const float64 o1 = fx.v2 * mul;
      if (which == 0) {
        g_mq[ci] = o0; g_mq[GMEGA_CHUNK + ci] = o1;
      } else {
        g_mk[ci] = o0; g_mk[GMEGA_CHUNK + ci] = o1;
      }
    } else {
      g_mv[ci] = fx.v1; g_mv[GMEGA_CHUNK + ci] = fx.v2;
      g_mo[ci] = zf;    g_mo[GMEGA_CHUNK + ci] = zf;
    }

    // Roll conv state in VRF: [s0, s1, s2] <- [s1, s2, xt].
    s0 = s1;
    s1 = s2;
    s2 = xt;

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

  if ((cow_mode == 0 || cow_mode == 2) && wr_conv != 0) {
    v_bf16_st_tnsr((int5){c0, 0, b_idx, 0, 0}, conv_state,
                   convert_float128_to_bfloat128(s0, SW_RHNE), 0);
    v_bf16_st_tnsr((int5){c0, 1, b_idx, 0, 0}, conv_state,
                   convert_float128_to_bfloat128(s1, SW_RHNE), 0);
    v_bf16_st_tnsr((int5){c0, 2, b_idx, 0, 0}, conv_state,
                   convert_float128_to_bfloat128(s2, SW_RHNE), 0);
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
  // Fail-closed parameter and dimension validation.
  if (batch_size <= 0 || num_qk_heads <= 0 || num_v_heads <= 0 || b_stride <= 0) return;
  if (num_qk_heads > 128 || num_v_heads > 256) return;
  if ((num_v_heads % num_qk_heads) != 0) return;
  if (cow_mode < 0 || cow_mode > 2) return;

  const int gqa       = num_v_heads / num_qk_heads;
  const int qkv_dim   = (2 * num_qk_heads + num_v_heads) << 7;
  const int out_dim   = num_v_heads << 7;
  const int qkvz_dim  = qkv_dim + out_dim;
  const int total_t   = (int)get_dim_size(qkvz, 1);
  const int conv_sb   = (int)get_dim_size(conv_state, 2);
  const int ssm_slots = (int)get_dim_size(ssm_state, 3);
  const int apply_silu    = (flags & GMEGA_FLAG_SILU) ? 1 : 0;
  const int fuse_gating   = (flags & GMEGA_FLAG_GATING) ? 1 : 0;
  const int apply_normsig = (flags & GMEGA_FLAG_NORMSIG) ? 1 : 0;
  const int split_hv      = (flags & GMEGA_FLAG_SPLIT_HV) ? 1 : 0;
  const int split_v2      = (flags & GMEGA_FLAG_SPLIT_V2) ? 1 : 0;
  // Fail-closed: SPLIT_HV requires cow_mode==1 (read-only canonical conv_state);
  // SPLIT_V2 (64 boxes) also requires SPLIT_HV and apply_normsig==0 (separate norm+sig op!).
  if (split_hv && cow_mode != 1) return;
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

  const int conv_cow_s = (cow_mode != 0) ? (int)get_dim_size(conv_state_cow, 2) : 0;
  const int conv_cow_k = (cow_mode != 0) ? (int)get_dim_size(conv_cow_tbl, 0) : 0;
  const int conv_cow_b = (cow_mode != 0) ? (int)get_dim_size(conv_cow_tbl, 1) : 0;
  const int gdn_cow_k  = (cow_mode != 0) ? (int)get_dim_size(gdn_cow_tbl, 0) : 0;
  const int gdn_cow_b  = (cow_mode != 0) ? (int)get_dim_size(gdn_cow_tbl, 1) : 0;
  if (cow_mode != 0 && ((int)get_dim_size(conv_state_cow, 0) < qkv_dim ||
                        (int)get_dim_size(conv_state_cow, 1) < 3)) {
    return;
  }

  const int qsl_sz = (int)get_dim_size(query_start_loc, 0);
  const int ci_sz  = (int)get_dim_size(cache_indices, 0);
  const int hi_sz  = (int)get_dim_size(has_initial_state, 0);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int vh_b = split_v2 ? s_i32_max(beg[0], 0) : 0;
  const int vh_e = split_v2 ? s_i32_min(end[0], 2) : ((beg[0] == 0) ? 2 : 0);
  const int dim1_lim = split_hv ? num_v_heads : num_qk_heads;
  const int d1_b = s_i32_max(beg[1], 0);
  const int d1_e = s_i32_min(end[1], dim1_lim);
  const int bw_b = s_i32_max(beg[2], 0);
  const int bw_e = s_i32_min(end[2], b_stride);
  if (vh_b >= vh_e || d1_b >= d1_e || bw_b >= bw_e) return;
  const int rb_beg = vh_b << 6;
  const int rb_end = vh_e << 6;
  const int own_v_cow = (vh_b == 0) ? 1 : 0;

  const uint64 lid       = read_lane_id_4b_b();
  const uint64 mod4      = lid & 3u;
  const uint64 lane_div4 = lid >> 2u;
  const uint64 g8        = lid & 7u;
  const uint64 grp_bit   = (lid & 8u) << 2u;
  const uint64 dg_id     = (lid >> 4u) & 3u;
  const uchar256 m4      = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2      = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1      = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  // Note: bit 5 = 0 deliberately extracts G0 lane `dg_id` (or swapped G1->G0) matching slim_kda.
  const uchar256 m_v0123 = (uchar256)((0x80u | dg_id) * 0x01010101u);
  const uchar256 m_v4567 = (uchar256)((0x80u | (dg_id + 4u)) * 0x01010101u);
  const float64 zf       = (float64)0.0f;
  const float64 inv128   = (float64)(1.0f / 128.0f);

  float64 nw0 = zf, nw1 = zf;
  if (apply_normsig) {
    const float128 wg = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gdn_norm_w, 0));
    nw0 = wg.v1 + norm_w_off;
    nw1 = wg.v2 + norm_w_off;
  }

  const int eff_b = s_i32_min(batch_size, conv_sb);
  int b_rem = 0;
  // Constant step 1 avoids Gaudi 2 variable-stride HW loop errata (`var_loops == 0`).
  #pragma clang loop unroll(disable)
  for (int b_idx = 0; b_idx < eff_b; ++b_idx) {
    const int my_b = (b_rem >= bw_b && b_rem < bw_e) ? 1 : 0;
    ++b_rem;
    if (b_rem == b_stride) b_rem = 0;
    if (!my_b) continue;

    if (b_idx + 1 >= qsl_sz || b_idx >= ci_sz || b_idx >= hi_sz) continue;
    const int start   = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, query_start_loc));
    const int seq_end = s_i32_ld_g(gen_addr((int5){b_idx + 1, 0, 0, 0, 0}, query_start_loc));
    if (seq_end < 0) break;
    const int c_len = seq_end - start;
    if (start < 0 || c_len <= 0 || c_len > GMEGA_CHUNK || seq_end > total_t) continue;

    const int slot     = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_indices));
    const int ssm_init = (s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, has_initial_state)) != 0) ? 1 : 0;
    const int c_init   = (conv_has_init < 0) ? ssm_init : ((conv_has_init != 0) ? 1 : 0);
    const int bad_slot = (slot < 0 || slot == pad_slot_id || slot >= ssm_slots) ? 1 : 0;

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

      // Unified loop keeps ONE inline copy of gmega_conv_head128 (compact single-site inline!):
      //   sub == -2 -> Q head conv1d + SiLU + L2-norm (* q_scale)
      //   sub == -1 -> K head conv1d + SiLU + L2-norm
      //   sub >=  0 -> V head conv1d + SiLU -> ab BF16 gating -> 2x-interleaved SSM -> norm+sig!
      #pragma clang loop unroll(disable)
      for (int sub = -2; sub < sub_cnt; ++sub) {
        const int hv = hv_base + ((sub >= 0) ? sub : 0);
        const int which = (sub < 0) ? (sub + 2) : 2;
        const int c0_hd = (sub == -2) ? (h_qk << 7)
                          : ((sub == -1) ? ((num_qk_heads + h_qk) << 7)
                                         : ((2 * num_qk_heads + hv) << 7));
        const int wr_conv = (sub >= 0) ? own_v_cow : own_qk_cow;
        gmega_conv_head128(qkvz, conv_w, conv_state, conv_state_cow,
                           c0_hd, b_idx, start, c_len, c_init, apply_silu, cow_mode, wr_conv,
                           which, q_scale, m4, m2, m1);
        if (sub < 0) continue;

        // Compute scalar per-head exp(A_log) and dt_bias once per V-head (exact slim_kda pattern).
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

        // Compute g_md[ci] = exp(-exp(A_log) * softplus(a + dt_bias)) and g_mb[ci] = sigmoid(b)
        // directly from BF16 `ab_bf` (0 extra `ab_cast` op or `s_ab_f32` buffer!).
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          const int t = start + ci;
          const float64 aa = gmega_ld_bf16_vec(gen_addr((int5){hv, t, 0, 0, 0}, ab_bf));
          const float64 bb = gmega_ld_bf16_vec(
              gen_addr((int5){num_v_heads + hv, t, 0, 0, 0}, ab_bf));
          float64 g_val = aa;
          g_mb[ci] = bb;
          // Single shared tpc_exp_f32_safe site across fuse_gating == 0 and 1!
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

        // 3. Exact 2x-interleaved 8-row packed FP32 state recurrence (`rb = rb_beg..rb_end-8 step 8`):
        //    16 state VRFs (`h0a..h3b` for rb..rb+3, `p0a..p3b` for rb+4..rb+7) hide 4-cycle VPU RAW
        //    latency inside every reduction/update step & share 1 `v_dg` broadcast per 8 rows!
        //    100.000% 0-ULP bit-for-bit identical FP32 operation order vs single-block `rb += 4`!
        #pragma clang loop unroll(disable)
        for (int rb = rb_beg; rb < rb_end; rb += 8) {
          const int vh = rb >> 6;
          const int dg = (rb >> 4) & 3;
          const int j8 = (rb & 8);
          const unsigned int grp_a = (unsigned int)((rb & 63) >> 2);
          const unsigned int grp_b = grp_a + 1u;
          float64 h0a = zf, h0b = zf, h1a = zf, h1b = zf;
          float64 h2a = zf, h2b = zf, h3a = zf, h3b = zf;
          float64 p0a = zf, p0b = zf, p1a = zf, p1b = zf;
          float64 p2a = zf, p2b = zf, p3a = zf, p3b = zf;
          if (ssm_init) {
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
          }

          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            const float64 dec = g_md[ci];
            const float64 k0 = g_mk[ci], k1 = g_mk[GMEGA_CHUNK + ci];
            h0a *= dec; h0b *= dec; p0a *= dec; p0b *= dec;
            h1a *= dec; h1b *= dec; p1a *= dec; p1b *= dec;
            h2a *= dec; h2b *= dec; p2a *= dec; p2b *= dec;
            h3a *= dec; h3b *= dec; p3a *= dec; p3b *= dec;

            #pragma clang loop unroll(disable)
            for (int ps = 0; ps < 2; ++ps) {
              const float64 u0 = (ps == 0) ? k0 : g_mq[ci];
              const float64 u1 = (ps == 0) ? k1 : g_mq[GMEGA_CHUNK + ci];
              const float128 rp = gmega_red4_pair(
                  v_f32_mac_b(h0b, u1, h0a * u0, 0),
                  v_f32_mac_b(h1b, u1, h1a * u0, 0),
                  v_f32_mac_b(h2b, u1, h2a * u0, 0),
                  v_f32_mac_b(h3b, u1, h3a * u0, 0),
                  v_f32_mac_b(p0b, u1, p0a * u0, 0),
                  v_f32_mac_b(p1b, u1, p1a * u0, 0),
                  v_f32_mac_b(p2b, u1, p2a * u0, 0),
                  v_f32_mac_b(p3b, u1, p3a * u0, 0), m4, m2, m1);
              float64 src_a = rp.v1;
              float64 src_b = rp.v2;
              if (ps == 0) {
                const float64 v_dg = gmega_bcast_dg_var(g_mv[(vh << 4) + ci], dg);
                const float64 v_sw = v_f32_mov_group_b(v_dg, 0xFFFFFFFFu, GMEGA_SWAP_GRP, 0);
                const float64 v_sel = (j8 != 0) ? v_sw : v_dg;
                const float64 v4_a = v_f32_shuffle_b(v_sel, m_v0123, 0, 0);
                const float64 v4_b = v_f32_shuffle_b(v_sel, m_v4567, 0, 0);
                const float64 bet = g_mb[ci];
                src_a = (v4_a - rp.v1) * bet;
                src_b = (v4_b - rp.v2) * bet;
              }
              const float64 a0 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
              const float64 a1 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
              const float64 a2 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
              const float64 a3 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
              const float64 b0 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
              const float64 b1 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
              const float64 b2 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
              const float64 b3 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
              if (ps == 0) {
                h0a = v_f32_mac_b(k0, a0, h0a, 0); h0b = v_f32_mac_b(k1, a0, h0b, 0);
                p0a = v_f32_mac_b(k0, b0, p0a, 0); p0b = v_f32_mac_b(k1, b0, p0b, 0);
                h1a = v_f32_mac_b(k0, a1, h1a, 0); h1b = v_f32_mac_b(k1, a1, h1b, 0);
                p1a = v_f32_mac_b(k0, b1, p1a, 0); p1b = v_f32_mac_b(k1, b1, p1b, 0);
                h2a = v_f32_mac_b(k0, a2, h2a, 0); h2b = v_f32_mac_b(k1, a2, h2b, 0);
                p2a = v_f32_mac_b(k0, b2, p2a, 0); p2b = v_f32_mac_b(k1, b2, p2b, 0);
                h3a = v_f32_mac_b(k0, a3, h3a, 0); h3b = v_f32_mac_b(k1, a3, h3b, 0);
                p3a = v_f32_mac_b(k0, b3, p3a, 0); p3b = v_f32_mac_b(k1, b3, p3b, 0);
                const int cow_ds = (cow_mode != 0) ? g_mcow_gdn[ci] : -1;
                const int can_ds = ((cow_mode == 0 || cow_mode == 2) && (ci + 1 == c_len)) ? slot : -1;
                #pragma clang loop unroll(disable)
                for (int wj = 0; wj < 2; ++wj) {
                  const int ds = (wj == 0) ? cow_ds : ((can_ds != cow_ds) ? can_ds : -1);
                  if (ds >= 0) {
                    int5 cs = {0, rb, hv, ds, 0};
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
              } else {
                const uint64 odd = mod4 & 1u;
                const float64 ol_a = v_f32_sel_eq_u32_b(
                    odd, 0u, v_f32_sel_eq_u32_b(mod4, 0u, a0, a2), v_f32_sel_eq_u32_b(mod4, 1u, a1, a3));
                const float64 ol_b = v_f32_sel_eq_u32_b(
                    odd, 0u, v_f32_sel_eq_u32_b(mod4, 0u, b0, b2), v_f32_sel_eq_u32_b(mod4, 1u, b1, b3));
                const int oi = (vh << 4) + ci;
                float64 cur_o = v_f32_sel_eq_u32_b(lane_div4, grp_a, ol_a, g_mo[oi]);
                g_mo[oi] = v_f32_sel_eq_u32_b(lane_div4, grp_b, ol_b, cur_o);
              }
            }
          }
        }

        // 4 & 5. Fused per-head 128-wide RMSNorm + `y * sigmoid(z)` straight from VLM `g_mo`!
        const int o_col = hv << 7;
        const int z_col = qkv_dim + o_col;
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < c_len; ++ci) {
          const int t = start + ci;
          if (!apply_normsig) {
            if (vh_b == 0 && vh_e == 2) {
              v_bf16_st_tnsr((int5){o_col, t, 0, 0, 0}, out,
                  convert_float128_to_bfloat128(
                      (float128){g_mo[ci], g_mo[GMEGA_CHUNK + ci]}, SW_LINEAR | SW_RHNE), 0);
            } else {
              const bfloat128 bh = convert_float128_to_bfloat128(
                  (float128){g_mo[(vh_b << 4) + ci], zf}, SW_LINEAR | SW_RHNE);
              v_bf16_st_tnsr_partial((int5){o_col + (vh_b << 6), t, 0, 0, 0}, out, bh, 63, 0, 0);
            }
            continue;
          }
          const bfloat128 x_bf = convert_float128_to_bfloat128(
              (float128){g_mo[ci], g_mo[GMEGA_CHUNK + ci]}, SW_LINEAR | SW_RHNE);
          // Bit-exact match with qwen4_hc_pre_fused_bf16 mode 1 (rms_norm_bf16 + sigmoid_mul_bf16).
          const float128 ss = v_bf16_mac_acc32_b(x_bf, x_bf, (float128){zf, zf});
          const float64 inv = gmega_rsqrt_pos(gmega_red_add(ss.v1 + ss.v2, m4, m2, m1) * inv128 + norm_eps);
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
