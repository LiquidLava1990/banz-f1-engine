// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Mega-Fused Inner-Layer
// Residual/RMSNorm -> Dynamic FP8_143 & Per-Head RMSNorm + NeoX Partial RoPE-64 +
// Paged BF16/INT4 KV Prep Kernel (`banz_megafused_norm_rope_f8.c`).
//
// Eliminates inner-layer `ALLOC_BARRIER_V2` round-trips (~4.5 us each) and extra HBM
// read/write passes on both Qwen4-35B-A3B and GLM-5.3-Flash:
//   - Mode 0 (1 barrier saved): Fused `residual_add + RMSNorm -> dynamic per-row FP8_143`
//     + BF16 updated residual (optional in-place `residual_out == residual`) + optional
//     BF16 normalized copy. Supports arbitrary width `1 <= W <= 8192` incl. odd tails.
//   - Mode 1 (2 barriers saved = ~9 us/layer): Fused `per-head RMSNorm + NeoX partial
//     RoPE-64 (dims [0:64]) + paged BF16 or pre-swizzled (SWZ) symmetric g256 INT4 KV
//     scatter` with optional linear BF16 output (may alias input). Supports arbitrary
//     head dim `1 <= D <= 4096` incl. odd tails (requires `D >= 64` for RoPE-64,
//     `D % 256 == 0` and `MFN_M1_INT4_SWZ` bit 5 for INT4 g256 KV scatter), arbitrary
//     head counts `H >= 1`, multi-seq 1D/2D/packed-1M positions
//     (`(seq_id << 20) | (pos & 0xFFFFF)`), and power-of-2 `block_tokens`.
//
// Pure-VPU math using `norm_math.h` (with `v_f32_reduce_add` overridden to pure-VPU
// 6-step butterfly) and `tpc_math_safe.h`, plus compact rolled 4-step NR rsqrt (<= 1 ULP).
// Shares ONE RMSNorm path, ONE butterfly max reduction, ONE 3-step NR reciprocal, and ONE
// scale store site across Mode 0 (FP8_143) and Mode 1 (g256 INT4) so `.text` < 24 KiB!
//
// Tensor Signatures (8 tensors, consistent `gamma` at slot 2):
//   t0 (x):              BF16   Mode 0: [W, R] | Mode 1: [D, H, T]
//   t1 (res_or_pos):            Mode 0: residual BF16 [W, R] (dummy if !(flags&1))
//                               Mode 1: positions INT32 [T] or [T, 2] (row 1 = seq_id)
//   t2 (gamma):          BF16   Mode 0: [W] | Mode 1: [D] (dummy if !(flags&1))
//   t3 (res_out_or_tbl):        Mode 0: residual_out BF16 [W, R] (may alias t1)
//                               Mode 1: rope_table FP32 [128, max_pos]
//                                       [0..31]=[32..63]=cos, [64..95]=[96..127]=sin
//   t4 (out_main):              Mode 0: out_f8 U8/FP8_143 [W, R]
//                               Mode 1: out_bf16 BF16 [D, H, T] (may alias t0)
//   t5 (out_scales):     FP32   Mode 0: [R] per-row FP8 scale (max(absmax/240, 1e-12))
//                               Mode 1: kv_scales [D/256, block_tokens, H, num_blocks]
//   t6 (aux_or_bt):             Mode 0: optional norm_bf16 [W, R] (when flags&2)
//                               Mode 1: block_table INT32 [max_lb] or [max_lb, num_seqs]
//   t7 (kv_cache):              Mode 0: dummy
//                               Mode 1: BF16 [D, block_tokens, H, num_blocks] (flags&8)
//                                    or U8 [D/2, block_tokens, H, num_blocks] (flags&16)
//
// SRF Signatures (6 SRFs):
//   SRF 0 (mode):            int   0 = ResAdd+RMSNorm->FP8, 1 = HeadNorm+RoPE64+KVPrep
//   SRF 1 (flags):           int   Mode 0 bits:
//                                    bit 0 (1):  MFN_M0_RES_ADD
//                                    bit 1 (2):  MFN_M0_EMIT_BF16
//                                    bit 2 (4):  reserved (unused; standard FP32 norm)
//                                  Mode 1 bits:
//                                    bit 0 (1):   MFN_M1_DO_NORM
//                                    bit 1 (2):   MFN_M1_DO_ROPE64
//                                    bit 2 (4):   MFN_M1_EMIT_LINEAR
//                                    bit 3 (8):   MFN_M1_SCATTER_BF16
//                                    bit 4 (16):  MFN_M1_SCATTER_INT4 (excl. with bit 3)
//                                    bit 5 (32):  MFN_M1_INT4_SWZ (REQUIRED for bit 4;
//                                                 split-halves packing; fail-closed if 0)
//                                    bit 6 (64):  MFN_M1_PACKED_POS ((seq<<20)|(pos&0xFFFFF))
//                                    bit 7 (128): reserved (unused; standard FP32 norm)
//   SRF 2 (num_rows_or_tps): int   Mode 0: num_rows (<=0 uses dim1(t0))
//                                  Mode 1: reserved (pass 0; use 2D pos or PACKED_POS)
//   SRF 3 (rotary_dim):      int   Mode 1: must be 64 when MFN_M1_DO_ROPE64 is set
//   SRF 4 (epsilon):         float RMSNorm epsilon (clamped to >= 1e-30f; NaN -> 1e-30f)
//   SRF 5 (weight_offset):   float 0.0f GLM-5.3 standard, 1.0f Qwen4/Gemma (gamma + 1.0f)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -I/workspace/kernels/src -I/workspace/kernels/common -c banz_megafused_norm_rope_f8.c

#if !defined(BANZ_HOST_VALIDATOR)

#include "../common/tpc_math_safe.h"

#define MFN_FP8_MAX     240.0f
#define MFN_INV_FP8_MAX (1.0f / 240.0f)
#define MFN_SCALE_FLOOR 1.0e-12f
#define MFN_EPS_FLOOR   1.0e-30f
#define MFN_INV_7       (1.0f / 7.0f)
#define MFN_MAX_W       8192
#define MFN_MAX_D       4096

#define MFN_M0_RES_ADD       1
#define MFN_M0_EMIT_BF16     2

#define MFN_M1_DO_NORM       1
#define MFN_M1_DO_ROPE64     2
#define MFN_M1_EMIT_LINEAR   4
#define MFN_M1_SCATTER_BF16  8
#define MFN_M1_SCATTER_INT4  16
#define MFN_M1_INT4_SWZ      32
#define MFN_M1_PACKED_POS    64

#define MFN_DIM(T, D) ((int)get_dim_size((T), (D)))
#define MFN_B(X) ((int)(X))
#define MFN_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 mfn_red_add_m(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, MFN_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 mfn_reduce_add_nolut(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  return mfn_red_add_m(x,
                       (uchar256)((128u + (g ^ 4u)) * 0x01010101u),
                       (uchar256)((128u + (g ^ 2u)) * 0x01010101u),
                       (uchar256)((128u + (g ^ 1u)) * 0x01010101u));
}
#define v_f32_reduce_add(x) mfn_reduce_add_nolut(x)

#include "norm_math.h"

// 32 KiB static VLM (8192 FP32 elements) + 32 B static SLM (`small_vlm = 0` required).
static __local__ float64 g_mfn_f32[MFN_MAX_W / 64];
static __local__ int     g_mcfg[8];

static inline float64 mfn_san_f32(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 mfn_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, MFN_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

// Compact rolled 3-step NR reciprocal (saves RAW stall NOP bundles, 0 LUTs).
static inline float64 mfn_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, v_f32_mac_b(-x, y, 1.0f, 0), y, 0);
  }
  return y;
}

// Compact rolled 4-step NR rsqrt for strictly positive finite inputs (<= 1 ULP, 0 LUTs).
static inline float64 mfn_rsqrt_pos_compact(float64 value) {
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)value, 1));
  const float64 hx = 0.5f * value;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return mfn_san_f32(y);
}

static inline float mfn_scalar_rcp_pos(float x) {
  union { float f; int i; } u;
  u.f = x; u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = y * (2.0f - x * y);
  }
  return y;
}

static inline float128 mfn_ld_bf16_eo(tensor t, int5 pos, int valid, uint64 ev, uint64 od) {
  float128 f = v_convert_bf16_to_f32_all_b(
      v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, 0));
  const unsigned int vlim = (unsigned int)valid;
  f.v1 = v_f32_sel_less_u32_b(ev, vlim, mfn_san_f32(f.v1), (float64)0.0f);
  f.v2 = v_f32_sel_less_u32_b(od, vlim, mfn_san_f32(f.v2), (float64)0.0f);
  return f;
}

static inline bfloat128 mfn_scale_clamp_eo(float64 v_ev, float64 v_od, float64 isc) {
  return convert_float128_to_bfloat128(
      (float128){v_f32_min_b(v_f32_max_b(v_ev * isc, -MFN_FP8_MAX), MFN_FP8_MAX),
                 v_f32_min_b(v_f32_max_b(v_od * isc, -MFN_FP8_MAX), MFN_FP8_MAX)},
      SW_RHNE);
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
          tensor t6,
          tensor t7,
          int mode,
          int flags,
          int num_rows_or_tps,
          int rotary_dim,
          float epsilon,
          float weight_offset) {
  if ((unsigned int)mode > 1u) return;

  const int W = mode ? MFN_DIM(t0, 0) : s_i32_min(MFN_DIM(t0, 0), MFN_DIM(t4, 0));
  int H = mode ? MFN_DIM(t0, 1)
               : s_i32_min(MFN_DIM(t0, 1), s_i32_min(MFN_DIM(t4, 1), MFN_DIM(t5, 0)));
  if (MFN_B(!mode) & MFN_B(num_rows_or_tps > 0)) H = s_i32_min(H, num_rows_or_tps);
  const int T = mode ? MFN_DIM(t0, 2) : 1;

  int bad = MFN_B(W <= 0) | MFN_B(W > (mode ? MFN_MAX_D : MFN_MAX_W)) | MFN_B(H <= 0) | MFN_B(T <= 0) |
            ((MFN_B(!mode) | MFN_B((flags & MFN_M1_DO_NORM) != 0)) & MFN_B(MFN_DIM(t2, 0) < W));
  int max_pos = 0, btoks = 1, nblks = 1, max_lb = 1, nseqs = 1, pos_d1 = 1;

  if (!mode) {
    bad |= (MFN_B((flags & MFN_M0_RES_ADD) != 0) &
            (MFN_B(s_i32_min(MFN_DIM(t1, 0), MFN_DIM(t3, 0)) < W) |
             MFN_B(s_i32_min(MFN_DIM(t1, 1), MFN_DIM(t3, 1)) < H))) |
           (MFN_B((flags & MFN_M0_EMIT_BF16) != 0) &
            (MFN_B(MFN_DIM(t6, 0) < W) | MFN_B(MFN_DIM(t6, 1) < H)));
  } else {
    const int sb = MFN_B((flags & MFN_M1_SCATTER_BF16) != 0);
    const int si = MFN_B((flags & MFN_M1_SCATTER_INT4) != 0);
    const int dr = MFN_B((flags & MFN_M1_DO_ROPE64) != 0);
    const int ds = sb | si;
    pos_d1  = s_i32_max(1, MFN_DIM(t1, 1));
    max_pos = MFN_DIM(t3, 1);
    btoks   = MFN_DIM(t7, 1);
    nblks   = MFN_DIM(t7, 3);
    max_lb  = MFN_DIM(t6, 0);
    nseqs   = s_i32_max(1, MFN_DIM(t6, 1));
    bad |= (sb & si) | (MFN_B((flags & MFN_M1_EMIT_LINEAR) == 0) & MFN_B(!ds)) |
           ((dr | ds) & MFN_B(MFN_DIM(t1, 0) < T)) |
           (dr & (MFN_B(rotary_dim != 64) | MFN_B(W < 64) | MFN_B(MFN_DIM(t3, 0) < 128) | MFN_B(max_pos <= 0))) |
           (ds & (MFN_B(btoks <= 0) | MFN_B((btoks & (btoks - 1)) != 0) | MFN_B(nblks <= 0) | MFN_B(max_lb <= 0) |
                  MFN_B(MFN_DIM(t7, 2) < H))) |
           (si & (MFN_B((flags & MFN_M1_INT4_SWZ) == 0) | MFN_B(W < 256) | MFN_B((W & 255) != 0) |
                  MFN_B(MFN_DIM(t7, 0) < (W >> 1)) | MFN_B(MFN_DIM(t5, 0) < (W >> 8))));
  }
  if (bad) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int h_b  = s_i32_max(beg[0], 0);
  const int h_e  = s_i32_min(end[0], H);
  const int t_b  = mode ? s_i32_max(beg[1], 0) : 0;
  const int t_e  = mode ? s_i32_min(end[1], T) : ((beg[1] == 0) ? 1 : 0);
  if (MFN_B(h_b >= h_e) | MFN_B(t_b >= t_e)) return;

  g_mcfg[0] = flags;
  g_mcfg[1] = mode;
  g_mcfg[2] = W;
  g_mcfg[3] = max_pos;
  g_mcfg[4] = (btoks > 0) ? (int)s_u32_find_first((unsigned int)btoks, SW_FIND_ONE | SW_LSB) : 0;
  g_mcfg[5] = btoks - 1;
  g_mcfg[6] = nblks;
  g_mcfg[7] = max_lb;

  const float safe_eps = (epsilon > MFN_EPS_FLOOR) ? epsilon : MFN_EPS_FLOOR;
  const float safe_wo  = (weight_offset == weight_offset) ? weight_offset : 0.0f;
  const float inv_w    = mfn_scalar_rcp_pos((float)W);

  const uint64 lid  = read_lane_id_4b_b();
  const int64 lane  = (int64)lid;
  const uint64 ev   = lid << 1u;
  const uint64 od   = ev + 1u;
  const uint64 g8_b = (128u + (lid & 7u)) * 0x01010101u;
  const uchar256 m4 = (uchar256)(g8_b ^ 0x04040404u);
  const uchar256 m2 = (uchar256)(g8_b ^ 0x02020202u);
  const uchar256 m1 = (uchar256)(g8_b ^ 0x01010101u);
  const float64 zf  = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int t = t_b; t < t_e; ++t) {
    float64 cos_v = zf, sin_v = zf;
    int pb = -1, sl = 0, scat_ok = 0;
    const int fl = g_mcfg[0];
    const int md = g_mcfg[1];
    const int ww = g_mcfg[2];

    if (md & MFN_B((fl & (MFN_M1_DO_ROPE64 | MFN_M1_SCATTER_BF16 | MFN_M1_SCATTER_INT4)) != 0)) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
      const int pk = MFN_B((fl & MFN_M1_PACKED_POS) != 0);
      const int pos = pk ? (raw_pos & 0x000FFFFF) : raw_pos;
      if (MFN_B(raw_pos < 0) | (MFN_B((fl & MFN_M1_DO_ROPE64) != 0) &
                                MFN_B((unsigned int)pos >= (unsigned int)g_mcfg[3]))) continue;
      if (fl & MFN_M1_DO_ROPE64) {
        cos_v = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, t3, 0);
        sin_v = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, t3, 0);
      }
      int seq_id = pk ? ((raw_pos >> 20) & 0x000007FF) : 0;
      if (MFN_B(!pk) & MFN_B(nseqs > 1) & MFN_B(pos_d1 >= 2)) {
        seq_id = s_i32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, t1));
      }
      const int lb = pos >> g_mcfg[4];
      if (MFN_B((fl & (MFN_M1_SCATTER_BF16 | MFN_M1_SCATTER_INT4)) != 0) &
          MFN_B((unsigned int)seq_id < (unsigned int)nseqs) &
          MFN_B((unsigned int)lb < (unsigned int)g_mcfg[7])) {
        sl = pos & g_mcfg[5];
        pb = s_i32_ld_g(gen_addr((int5){lb, seq_id, 0, 0, 0}, t6));
        scat_ok = MFN_B((unsigned int)pb < (unsigned int)g_mcfg[6]);
      }
      if (MFN_B((fl & MFN_M1_EMIT_LINEAR) == 0) & MFN_B(!scat_ok)) continue;
    }

    #pragma clang loop unroll(disable)
    for (int h = h_b; h < h_e; ++h) {
      // Pass 1: Load x (+ optional Mode 0 residual add), accumulate sum of squares.
      float64 s0 = zf, s1 = zf;
      int vi = 0;
      #pragma clang loop unroll(disable)
      for (int col = 0; col < ww; col += 128, vi += 2) {
        const int valid = s_i32_min(128, ww - col);
        const int5 pos  = {col, h, t, 0, 0};
        float128 xf = mfn_ld_bf16_eo(t0, pos, valid, ev, od);
        if (MFN_B(!md) & MFN_B((fl & MFN_M0_RES_ADD) != 0)) {
          const float128 rf = mfn_ld_bf16_eo(t1, pos, valid, ev, od);
          const bfloat128 sb = convert_float128_to_bfloat128(
              (float128){mfn_san_f32(xf.v1 + rf.v1), mfn_san_f32(xf.v2 + rf.v2)}, SW_RHNE);
          v_bf16_st_tnsr_partial(pos, t3, sb, (char)(valid - 1), 0, 0);
          xf = v_convert_bf16_to_f32_all_b(sb);
        }
        g_mfn_f32[vi]     = xf.v1;
        g_mfn_f32[vi + 1] = xf.v2;
        s0 = v_f32_mac_b(xf.v1, xf.v1, s0, 0);
        s1 = v_f32_mac_b(xf.v2, xf.v2, s1, 0);
      }

      // Pass 2: SINGLE shared rolled 4-step NR RMSNorm across Mode 0 & Mode 1 (0 SFU LUTs).
      float64 vmax = zf;
      if (MFN_B(!md) | MFN_B((fl & MFN_M1_DO_NORM) != 0)) {
        const float64 tot  = mfn_san_f32(mfn_red_add_m(s0 + s1, m4, m2, m1));
        const float64 rrms = mfn_rsqrt_pos_compact(v_f32_mac_b(tot, inv_w, safe_eps, 0));
        vi = 0;
        #pragma clang loop unroll(disable)
        for (int col = 0; col < ww; col += 128, vi += 2) {
          const int valid = s_i32_min(128, ww - col);
          const float128 wf = mfn_ld_bf16_eo(t2, (int5){col, 0, 0, 0, 0}, valid, ev, od);
          // OOB tail lanes were already zeroed in Pass 1 and rrms/wf/safe_wo are finite.
          const float64 y0 = mfn_san_f32((g_mfn_f32[vi]     * rrms) * (wf.v1 + safe_wo));
          const float64 y1 = mfn_san_f32((g_mfn_f32[vi + 1] * rrms) * (wf.v2 + safe_wo));
          g_mfn_f32[vi]     = y0;
          g_mfn_f32[vi + 1] = y1;
          vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(y0), v_f32_abs_b(y1)));
        }
      }

      // Pass 3 (shared BF16 emit + Mode 1 NeoX RoPE-64 on col==0 + BF16 snap for INT4).
      const int do_i4 = md & scat_ok & MFN_B((fl & MFN_M1_SCATTER_INT4) != 0);
      const int do_p3 = md | MFN_B((fl & MFN_M0_EMIT_BF16) != 0);
      if (do_p3) {
        vi = 0;
        #pragma clang loop unroll(disable)
        for (int col = 0; col < ww; col += 128, vi += 2) {
          const int valid = s_i32_min(128, ww - col);
          bfloat128 ob = convert_float128_to_bfloat128(
              (float128){g_mfn_f32[vi], g_mfn_f32[vi + 1]}, SW_RHNE);
          if (md & MFN_B(col == 0) & MFN_B((fl & MFN_M1_DO_ROPE64) != 0)) {
            const float128 xf = convert_bfloat128_to_float128(ob, SW_LINEAR);
            const float64 xs = v_f32_mov_dual_group_all_b(
                xf.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 yr = mfn_san_f32(
                v_f32_mac_b(v_f32_sel_less_i32_b(lane, 32, -xs, xs), sin_v, xf.v1 * cos_v, 0));
            ob = convert_float128_to_bfloat128((float128){yr, xf.v2}, SW_LINEAR | SW_RHNE);
          }
          if (MFN_B(!md) & MFN_B((fl & MFN_M0_EMIT_BF16) != 0)) {
            v_bf16_st_tnsr_partial((int5){col, h, 0, 0, 0}, t6, ob, (char)(valid - 1), 0, 0);
          }
          if (md & MFN_B((fl & MFN_M1_EMIT_LINEAR) != 0)) {
            v_bf16_st_tnsr_partial((int5){col, h, t, 0, 0}, t4, ob, (char)(valid - 1), 0, 0);
          }
          if (md & scat_ok & MFN_B((fl & MFN_M1_SCATTER_BF16) != 0)) {
            v_bf16_st_tnsr_partial((int5){col, sl, h, pb, 0}, t7, ob, (char)(valid - 1), 0, 0);
          }
          if (do_i4) g_mfn_f32[col >> 7] = (float64)ob;
        }
      }

      // Pass 4: SINGLE shared butterfly max + rolled 3-step NR rcp + scale store (FP8 & INT4).
      const int n_q = (!md) ? 1 : (do_i4 ? (ww >> 8) : 0);
      #pragma clang loop unroll(disable)
      for (int qi = 0; qi < n_q; ++qi) {
        const bfloat128 b0 = (bfloat128)g_mfn_f32[qi << 1];
        const bfloat128 b1 = (bfloat128)g_mfn_f32[(qi << 1) + 1];
        float64 src_am = vmax;
        if (md) {
          const float128 fm = v_convert_bf16_to_f32_all_b(
              v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1)));
          src_am = v_f32_max_b(fm.v1, fm.v2);
        }
        const float64 amax = mfn_san_f32(mfn_red_max(src_am, m4, m2, m1));
        const float64 raw_sc = amax * (md ? MFN_INV_7 : MFN_INV_FP8_MAX);
        const float64 sbf = v_convert_bf16_to_f32_all_b(
            convert_float128_to_bfloat128((float128){raw_sc, raw_sc}, SW_RHNE)).v1;
        const float64 sc_v = md ? v_f32_sel_grt_f32_b(sbf, 0.0f, sbf, (float64)1.0f)
                                : v_f32_max_b(raw_sc, MFN_SCALE_FLOOR);
        const int5 sc_pos = md ? (int5){qi, sl, h, pb, 0} : (int5){h, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(sc_pos, t5, sc_v, 0, 0, 0);
        float64 isc = mfn_rcp_pos(sc_v);
        if (md) isc = v_f32_sel_grt_f32_b(sbf, 0.0f, isc, zf);

        if (!md) {
          vi = 0;
          #pragma clang loop unroll(disable)
          for (int col = 0; col < ww; col += 256, vi += 4) {
            const int rem = s_i32_min(256, ww - col);
            const bfloat128 q0 = mfn_scale_clamp_eo(g_mfn_f32[vi], g_mfn_f32[vi + 1], isc);
            const bfloat128 q1 = mfn_scale_clamp_eo((rem > 128) ? g_mfn_f32[vi + 2] : zf,
                                                    (rem > 128) ? g_mfn_f32[vi + 3] : zf, isc);
            const uchar256 out8 = (uchar256)convert_bfloat256_to_minifloat256(
                (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            if (rem == 256) v_u8_st_tnsr((int5){col, h, 0, 0, 0}, t4, out8, 0);
            else            v_u8_st_tnsr_partial((int5){col, h, 0, 0, 0}, t4, out8, (char)(rem - 1), 0, 0);
          }
        } else {
          short128 slo = (short128)0, shi = (short128)0;
          #pragma clang loop unroll(disable)
          for (int hf = 0; hf < 2; ++hf) {
            const float128 fh = convert_bfloat128_to_float128((hf == 0) ? b0 : b1, SW_LINEAR);
            const int64 qa = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(fh.v1 * isc, SW_RHNE), -7), 7) & 0x0F;
            const int64 qb = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(fh.v2 * isc, SW_RHNE), -7), 7) & 0x0F;
            const short128 sh = convert_int128_to_short128((int128){qa, qb}, SW_LINEAR);
            if (hf == 0) slo = sh; else shi = sh;
          }
          // Pre-swizzled split-halves g256 INT4 (byte[j] = (q[j]&0xF) | ((q[j+128]&0xF)<<4)).
          // Exact inverse of banz_decode_slim_splitkv_bf16.o & banz_int4_kv_quant_bf16.o (-T).
          const ushort128 pt = ((ushort128)slo) | (((ushort128)shi) << (unsigned short)4);
          const uchar256 u8 = convert_ushort256_to_uchar256((ushort256){pt, (ushort128)0}, SW_LINEAR);
          v_u8_st_tnsr_partial((int5){qi << 7, sl, h, pb, 0}, t7, u8, 127, 0, 0);
        }
      }
    }
  }
}

#elif defined(BANZ_HOST_VALIDATOR)

#include <stdint.h>

typedef struct BanzMegaFusedHostArgs {
  int32_t mode;
  int32_t flags;
  int32_t dim0;
  int32_t dim1;
  int32_t dim2;
  int32_t gamma_dim0;
  int32_t rotary_dim;
  int32_t rope_dim0;
  int32_t rope_dim1;
  int32_t block_tokens;
  int32_t num_blocks;
  int32_t max_lb;
  int32_t kv_sc_dim0;
  int32_t small_vlm;
} BanzMegaFusedHostArgs;

static inline int banz_validate_megafused_norm_rope_f8(const BanzMegaFusedHostArgs* a) {
  if (!a || a->small_vlm != 0 || a->dim0 <= 0 || a->dim1 <= 0) return 0;
  if (a->mode == 0) {
    if (a->dim0 > 8192) return 0;
    if (a->gamma_dim0 < a->dim0) return 0;
    return 1;
  }
  if (a->mode == 1) {
    const int do_norm   = (a->flags & 1) != 0;
    const int do_rope   = (a->flags & 2) != 0;
    const int emit_lin  = (a->flags & 4) != 0;
    const int scat_bf16 = (a->flags & 8) != 0;
    const int scat_int4 = (a->flags & 16) != 0;
    if (a->dim0 > 4096 || a->dim2 <= 0) return 0;
    if (scat_bf16 && scat_int4) return 0;
    if (!emit_lin && !scat_bf16 && !scat_int4) return 0;
    if (do_norm && a->gamma_dim0 < a->dim0) return 0;
    if (do_rope && (a->rotary_dim != 64 || a->dim0 < 64 || a->rope_dim0 < 128 || a->rope_dim1 <= 0)) {
      return 0;
    }
    if (scat_bf16 || scat_int4) {
      if (a->block_tokens <= 0 || (a->block_tokens & (a->block_tokens - 1)) != 0) return 0;
      if (a->num_blocks <= 0 || a->max_lb <= 0) return 0;
      if (scat_int4 && ((a->flags & 32) == 0 || a->dim0 < 256 || (a->dim0 & 255) != 0 ||
                        a->kv_sc_dim0 < (a->dim0 / 256))) {
        return 0;
      }
    }
    return 1;
  }
  return 0;
}

#endif
