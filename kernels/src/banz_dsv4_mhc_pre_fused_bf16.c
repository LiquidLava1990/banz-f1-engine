// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused 3-in-1 DeepSeek V4.1 mHC Pre Stage (`banz_dsv4_mhc_pre_fused_bf16`).
//
// Fuses all three TPC kernels of `mhc_pre_<stage>_collapse` into ONE Gaudi 2 TPC launch with
// zero HBM intermediates (`mixes` and `ms` stay in VRFs/VLM) and 0-ULP bit-exact parity against
// `banz_dsv4_hc_mixes_f32` + `mhc_sinkhorn_f32` + `banz_dsv4_hc_norm_q32_bf16` (flags == 7):
//   1. FP32 mixes & mean-square over flattened 4-copy stream x [D, 4, T] and FP32 fn [4*D, 24]
//   2. 4-way quad-interleaved Sinkhorn -> pre_out [T, 4], post_out [T, 4], comb_out [T, 16]
//   3. 4-copy hc_pre collapse using pre_in [T, 4] (previous stage's pre!) + RMSNorm + exact
//      per-32 UE8M0 E4M3FN fake-quant -> out [D, T] (BF16) and out_q [D, T] (FP8 grid BF16)
//
// Low-batch path (nt == 1 per TPC, covers T <= 24): reads x from HBM ONCE across both hc_mixes
// and hc_pre collapse while computing sum(y^2) inline.
// Multi-row path (nt > 1 per TPC, tiles up to MPF_TBLK = 6 rows): reads fn from HBM ONCE per
// tile, executes Sinkhorn for all nt rows in a single VPU vector wave, and caches weight in VLM.
//
// Tensors (dim 0 fastest, 11 tensors <= 16 HW limit):
//   0 x        BF16 [D, 4, T]   4-copy hyper-connection input stream (D % 128 == 0)
//   1 fn       F32  [4*D, 24]   FP32 hc_fn projection weights
//   2 scale    F32  [3]         Sinkhorn (pre_scale, post_scale, res_scale)
//   3 base     F32  [24]        Sinkhorn (pre_bias[4], post_bias[4], res_bias[16])
//   4 pre_in   F32  [T, 4]      Input pre mix for hc_pre collapse (token fastest)
//   5 weight   BF16 [D]         RMSNorm weight
//   6 pre_out  F32  [T, 4]      Output Sinkhorn pre_t (token fastest)
//   7 post_out F32  [T, 4]      Output Sinkhorn post_t (token fastest)
//   8 comb_out F32  [T, 16]     Output Sinkhorn comb_t (token fastest)
//   9 out      BF16 [D, T]      Normed BF16 rows
//  10 out_q    BF16 [D, T]      FP8 block-32 fake-quantized normed rows
//
// SRFs (7):
//   rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters, norm_eps, flags
//
// Index space: {T, 1, 1} with box {ceil(T / 24), 1, 1}.
// Pure VPU: 0 SFU LUTs (.tpc_metadata[4] == 0x00), 0 B .rodata, <= 51 KiB VLM, 0 SW_L0CS on stores.

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define MPF_NMIX           24
#define MPF_TBLK           6
#define MPF_VLM_MAX_CHUNKS 64

typedef union {
  // Multi-row tile workspace: 144 + 6 + 6 + 6 = 162 vectors = 40.5 KiB.
  struct {
    float64 acc[MPF_NMIX * MPF_TBLK];
    float64 sq[MPF_TBLK];
    float64 xv1[MPF_TBLK];
    float64 xv2[MPF_TBLK];
  } tile;
  // Single-row fused-x workspace: 64 + 64 = 128 vectors = 32.0 KiB.
  // y0.bf16 sits at offset 0 of g_mpf, aliasing norm.y directly for shared Phase 3 writeback.
  struct {
    union {
      float64   v1[MPF_VLM_MAX_CHUNKS];
      bfloat128 bf16[MPF_VLM_MAX_CHUNKS];
    } y0;
    float64 y_v2[MPF_VLM_MAX_CHUNKS];
  } fuse1;
  // Multi-row norm workspace: 64 + 64 = 128 vectors = 32.0 KiB.
  struct {
    bfloat128 y[MPF_VLM_MAX_CHUNKS];
    bfloat128 w[MPF_VLM_MAX_CHUNKS];
  } norm;
} mpf_vlm_t;

#ifdef __TPC__
static __local__ mpf_vlm_t g_mpf;
static __local__ float64   g_sink_mix[MPF_NMIX]; // 6.0 KiB
static __local__ float64   g_sink_c[16];         // 4.0 KiB
static float               g_sink_b[MPF_NMIX];   // 96 B SLM
#define MPF_LD_FN(at, t)   v_f32_ld_tnsr_b((at), (t), SW_L0CS)
#define MPF_LD_X(at, t)    v_bf16_ld_tnsr_b((at), (t), SW_L0CS)
#else
static mpf_vlm_t g_mpf;
static float64   g_sink_mix[MPF_NMIX];
static float64   g_sink_c[16];
static float     g_sink_b[MPF_NMIX];
#define MPF_LD_FN(at, t)   v_f32_ld_tnsr_b((at), (t))
#define MPF_LD_X(at, t)    v_bf16_ld_tnsr_b((at), (t))
#endif

typedef struct {
  float p0, p1, p2, p3;
} mpf_mix;

typedef struct {
  float64 ms;
  float64 sumsq;
} mpf_p1_res;

// ---------------------------------------------------------------------------
// Phase 1 helpers: exact 0-ULP butterfly reductions matching banz_dsv4_hc_mixes_f32.c
// ---------------------------------------------------------------------------

static inline float64 mpf_pack4_dg(float64 s0, float64 s1, float64 s2, float64 s3) {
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

static inline float128 mpf_reduce_pair_dg(float64 p0, float64 p1,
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

static inline float64 mpf_all_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float128 mpf_sq_acc(bfloat128 yb, float128 acc) {
#ifdef __TPC__
  return v_bf16_mac_acc32_b(yb, yb, acc);
#else
  const float128 y = convert_bfloat128_to_float128(yb, 0);
  acc.v1 = v_f32_mac_b(y.v1, y.v1, acc.v1, 0);
  acc.v2 = v_f32_mac_b(y.v2, y.v2, acc.v2, 0);
  return acc;
#endif
}

// ---------------------------------------------------------------------------
// Phase 1A: Single-row fused sweep (reads x ONCE across hc_mixes + hc_pre + sumsq)
// ---------------------------------------------------------------------------

static inline mpf_p1_res mpf_phase1_single(tensor x, tensor fn, int row, int dim,
                                           mpf_mix pm, int fuse_y,
                                           uchar256 m4, uchar256 m2, uchar256 m1) {
  const float p_arr[4] = {pm.p0, pm.p1, pm.p2, pm.p3};

  // All 24 FP32 mix accumulators + sq stay in VRFs (25 VRFs) across all 4 streams.
  float64 a0 = 0.0f,  a1 = 0.0f,  a2 = 0.0f,  a3 = 0.0f;
  float64 a4 = 0.0f,  a5 = 0.0f,  a6 = 0.0f,  a7 = 0.0f;
  float64 a8 = 0.0f,  a9 = 0.0f,  a10 = 0.0f, a11 = 0.0f;
  float64 a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
  float64 a16 = 0.0f, a17 = 0.0f, a18 = 0.0f, a19 = 0.0f;
  float64 a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
  float64 sq = 0.0f;
  float128 ss0, ss1;
  ss0.v1 = 0.0f; ss0.v2 = 0.0f;
  ss1.v1 = 0.0f; ss1.v2 = 0.0f;

  #pragma clang loop unroll(disable)
  for (int c = 0; c < 4; ++c) {
    const int c_off = c * dim;
    const float pc = p_arr[c];
    #pragma clang loop unroll(disable)
    for (int col = 0; col < dim; col += 128) {
      const int cf = c_off + col;
      const int cf_hi = cf + 64;
      const bfloat128 xb = MPF_LD_X(((int5){col, c, row, 0, 0}), x);
      const float128 vl = convert_bfloat128_to_float128(xb, SW_LINEAR);

      #define MPF_MAC4(J0, A0, A1, A2, A3) do {                                        \
        const float64 _l0 = MPF_LD_FN(((int5){cf, (J0) + 0, 0, 0, 0}), fn);            \
        const float64 _l1 = MPF_LD_FN(((int5){cf, (J0) + 1, 0, 0, 0}), fn);            \
        const float64 _l2 = MPF_LD_FN(((int5){cf, (J0) + 2, 0, 0, 0}), fn);            \
        const float64 _l3 = MPF_LD_FN(((int5){cf, (J0) + 3, 0, 0, 0}), fn);            \
        const float64 _h0 = MPF_LD_FN(((int5){cf_hi, (J0) + 0, 0, 0, 0}), fn);         \
        const float64 _h1 = MPF_LD_FN(((int5){cf_hi, (J0) + 1, 0, 0, 0}), fn);         \
        const float64 _h2 = MPF_LD_FN(((int5){cf_hi, (J0) + 2, 0, 0, 0}), fn);         \
        const float64 _h3 = MPF_LD_FN(((int5){cf_hi, (J0) + 3, 0, 0, 0}), fn);         \
        (A0) = v_f32_mac_b(vl.v1, _l0, (A0), 0);                                       \
        (A1) = v_f32_mac_b(vl.v1, _l1, (A1), 0);                                       \
        (A2) = v_f32_mac_b(vl.v1, _l2, (A2), 0);                                       \
        (A3) = v_f32_mac_b(vl.v1, _l3, (A3), 0);                                       \
        (A0) = v_f32_mac_b(vl.v2, _h0, (A0), 0);                                       \
        (A1) = v_f32_mac_b(vl.v2, _h1, (A1), 0);                                       \
        (A2) = v_f32_mac_b(vl.v2, _h2, (A2), 0);                                       \
        (A3) = v_f32_mac_b(vl.v2, _h3, (A3), 0);                                       \
      } while (0)

      MPF_MAC4(0,  a0,  a1,  a2,  a3);
      MPF_MAC4(4,  a4,  a5,  a6,  a7);
      MPF_MAC4(8,  a8,  a9,  a10, a11);
      MPF_MAC4(12, a12, a13, a14, a15);
      MPF_MAC4(16, a16, a17, a18, a19);
      MPF_MAC4(20, a20, a21, a22, a23);
      #undef MPF_MAC4

      sq = v_f32_mac_b(vl.v1, vl.v1, sq, 0);
      sq = v_f32_mac_b(vl.v2, vl.v2, sq, 0);

      if (fuse_y) {
        const float128 xf = convert_bfloat128_to_float128(xb, 0);
        const int ci = col >> 7;
        if (c == 0) {
          g_mpf.fuse1.y0.v1[ci] = 0.0f + (pc * xf.v1);
          g_mpf.fuse1.y_v2[ci]  = 0.0f + (pc * xf.v2);
        } else if (c < 3) {
          g_mpf.fuse1.y0.v1[ci] = g_mpf.fuse1.y0.v1[ci] + (pc * xf.v1);
          g_mpf.fuse1.y_v2[ci]  = g_mpf.fuse1.y_v2[ci]  + (pc * xf.v2);
        } else {
          float128 y;
          y.v1 = g_mpf.fuse1.y0.v1[ci] + (pc * xf.v1);
          y.v2 = g_mpf.fuse1.y_v2[ci]  + (pc * xf.v2);
          const bfloat128 yb = convert_float128_to_bfloat128(y, SW_RHNE);
          g_mpf.fuse1.y0.bf16[ci] = yb;
          if ((ci & 1) == 0) {
            ss0 = mpf_sq_acc(yb, ss0);
          } else {
            ss1 = mpf_sq_acc(yb, ss1);
          }
        }
      }
    }
  }

  // Stage raw lane accumulators into g_sink_mix[0..23] for shared reduction below.
  g_sink_mix[0]  = a0;  g_sink_mix[1]  = a1;  g_sink_mix[2]  = a2;  g_sink_mix[3]  = a3;
  g_sink_mix[4]  = a4;  g_sink_mix[5]  = a5;  g_sink_mix[6]  = a6;  g_sink_mix[7]  = a7;
  g_sink_mix[8]  = a8;  g_sink_mix[9]  = a9;  g_sink_mix[10] = a10; g_sink_mix[11] = a11;
  g_sink_mix[12] = a12; g_sink_mix[13] = a13; g_sink_mix[14] = a14; g_sink_mix[15] = a15;
  g_sink_mix[16] = a16; g_sink_mix[17] = a17; g_sink_mix[18] = a18; g_sink_mix[19] = a19;
  g_sink_mix[20] = a20; g_sink_mix[21] = a21; g_sink_mix[22] = a22; g_sink_mix[23] = a23;

  mpf_p1_res res;
  res.ms = sq;
  res.sumsq = fuse_y ? mpf_all_add((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2), m4, m2, m1) : (float64)0.0f;
  return res;
}

// ---------------------------------------------------------------------------
// Phase 1B: Multi-row tiled sweep (loads fn ONCE across nt rows)
// ---------------------------------------------------------------------------

static inline void mpf_phase1_tile(tensor x, tensor fn, int t0, int nt, int dim) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < MPF_NMIX; ++j) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < nt; ++i) g_mpf.tile.acc[j * MPF_TBLK + i] = 0.0f;
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < nt; ++i) g_mpf.tile.sq[i] = 0.0f;

  #pragma clang loop unroll(disable)
  for (int c = 0; c < 4; ++c) {
    const int c_off = c * dim;
    #pragma clang loop unroll(disable)
    for (int col = 0; col < dim; col += 128) {
      const int cf = c_off + col;
      const int cf_hi = cf + 64;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < nt; ++i) {
        const float128 v = convert_bfloat128_to_float128(MPF_LD_X(((int5){col, c, t0 + i, 0, 0}), x), SW_LINEAR);
        g_mpf.tile.xv1[i] = v.v1;
        g_mpf.tile.xv2[i] = v.v2;
        float64 sq = g_mpf.tile.sq[i];
        sq = v_f32_mac_b(v.v1, v.v1, sq, 0);
        g_mpf.tile.sq[i] = v_f32_mac_b(v.v2, v.v2, sq, 0);
      }
      #pragma clang loop unroll(disable)
      for (int j = 0; j < MPF_NMIX; ++j) {
        const float64 flo = MPF_LD_FN(((int5){cf, j, 0, 0, 0}), fn);
        const float64 fhi = MPF_LD_FN(((int5){cf_hi, j, 0, 0, 0}), fn);
        const int base = j * MPF_TBLK;
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i + 3 < nt; i += 4) {
          float64 a0 = g_mpf.tile.acc[base + i + 0], a1 = g_mpf.tile.acc[base + i + 1];
          float64 a2 = g_mpf.tile.acc[base + i + 2], a3 = g_mpf.tile.acc[base + i + 3];
          a0 = v_f32_mac_b(g_mpf.tile.xv1[i + 0], flo, a0, 0);
          a1 = v_f32_mac_b(g_mpf.tile.xv1[i + 1], flo, a1, 0);
          a2 = v_f32_mac_b(g_mpf.tile.xv1[i + 2], flo, a2, 0);
          a3 = v_f32_mac_b(g_mpf.tile.xv1[i + 3], flo, a3, 0);
          a0 = v_f32_mac_b(g_mpf.tile.xv2[i + 0], fhi, a0, 0);
          a1 = v_f32_mac_b(g_mpf.tile.xv2[i + 1], fhi, a1, 0);
          a2 = v_f32_mac_b(g_mpf.tile.xv2[i + 2], fhi, a2, 0);
          a3 = v_f32_mac_b(g_mpf.tile.xv2[i + 3], fhi, a3, 0);
          g_mpf.tile.acc[base + i + 0] = a0; g_mpf.tile.acc[base + i + 1] = a1;
          g_mpf.tile.acc[base + i + 2] = a2; g_mpf.tile.acc[base + i + 3] = a3;
        }
        #pragma clang loop unroll(disable)
        for (; i < nt; ++i) {
          float64 acc = g_mpf.tile.acc[base + i];
          acc = v_f32_mac_b(g_mpf.tile.xv1[i], flo, acc, 0);
          g_mpf.tile.acc[base + i] = v_f32_mac_b(g_mpf.tile.xv2[i], fhi, acc, 0);
        }
      }
    }
  }
}

// Shared Phase 1 -> Phase 2 reduction & lane packing (single copy in .text for both nt==1 and nt>1).
static inline float64 mpf_reduce_and_pack(int nt, int width, float64 single_sq,
                                          uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 sq_vec = 0.0f;
  const int64 lid = (int64)read_lane_id_4b_b();
  if (nt > 1) {
    #pragma clang loop unroll(disable)
    for (int j = 0; j < MPF_NMIX; ++j) g_sink_mix[j] = 0.0f;
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < nt; ++i) {
    #pragma clang loop unroll(disable)
    for (int jb = 0; jb < 3; ++jb) {
      const int j0 = jb << 3;
      float64 r0, r1, r2, r3, r4, r5, r6, r7;
      if (nt == 1) {
        r0 = g_sink_mix[j0 + 0]; r1 = g_sink_mix[j0 + 1];
        r2 = g_sink_mix[j0 + 2]; r3 = g_sink_mix[j0 + 3];
        r4 = g_sink_mix[j0 + 4]; r5 = g_sink_mix[j0 + 5];
        r6 = g_sink_mix[j0 + 6]; r7 = g_sink_mix[j0 + 7];
      } else {
        r0 = g_mpf.tile.acc[(j0 + 0) * MPF_TBLK + i];
        r1 = g_mpf.tile.acc[(j0 + 1) * MPF_TBLK + i];
        r2 = g_mpf.tile.acc[(j0 + 2) * MPF_TBLK + i];
        r3 = g_mpf.tile.acc[(j0 + 3) * MPF_TBLK + i];
        r4 = g_mpf.tile.acc[(j0 + 4) * MPF_TBLK + i];
        r5 = g_mpf.tile.acc[(j0 + 5) * MPF_TBLK + i];
        r6 = g_mpf.tile.acc[(j0 + 6) * MPF_TBLK + i];
        r7 = g_mpf.tile.acc[(j0 + 7) * MPF_TBLK + i];
      }
      const float64 p0 = mpf_pack4_dg(r0, r1, r2, r3);
      const float64 p1 = mpf_pack4_dg(r4, r5, r6, r7);
      const float128 rp = mpf_reduce_pair_dg(p0, p1, m4, m2, m1);
      const float64 v0 = v_f32_mov_dual_group_all_b(rp.v1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const float64 v1 = v_f32_mov_dual_group_all_b(rp.v1, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      const float64 v2 = v_f32_mov_dual_group_all_b(rp.v1, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      const float64 v3 = v_f32_mov_dual_group_all_b(rp.v1, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      const float64 v4 = v_f32_mov_dual_group_all_b(rp.v2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const float64 v5 = v_f32_mov_dual_group_all_b(rp.v2, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      const float64 v6 = v_f32_mov_dual_group_all_b(rp.v2, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      const float64 v7 = v_f32_mov_dual_group_all_b(rp.v2, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      if (nt == 1) {
        g_sink_mix[j0 + 0] = v0; g_sink_mix[j0 + 1] = v1;
        g_sink_mix[j0 + 2] = v2; g_sink_mix[j0 + 3] = v3;
        g_sink_mix[j0 + 4] = v4; g_sink_mix[j0 + 5] = v5;
        g_sink_mix[j0 + 6] = v6; g_sink_mix[j0 + 7] = v7;
      } else {
        g_sink_mix[j0 + 0] = v_f32_sel_eq_i32_b(lid, i, v0, g_sink_mix[j0 + 0]);
        g_sink_mix[j0 + 1] = v_f32_sel_eq_i32_b(lid, i, v1, g_sink_mix[j0 + 1]);
        g_sink_mix[j0 + 2] = v_f32_sel_eq_i32_b(lid, i, v2, g_sink_mix[j0 + 2]);
        g_sink_mix[j0 + 3] = v_f32_sel_eq_i32_b(lid, i, v3, g_sink_mix[j0 + 3]);
        g_sink_mix[j0 + 4] = v_f32_sel_eq_i32_b(lid, i, v4, g_sink_mix[j0 + 4]);
        g_sink_mix[j0 + 5] = v_f32_sel_eq_i32_b(lid, i, v5, g_sink_mix[j0 + 5]);
        g_sink_mix[j0 + 6] = v_f32_sel_eq_i32_b(lid, i, v6, g_sink_mix[j0 + 6]);
        g_sink_mix[j0 + 7] = v_f32_sel_eq_i32_b(lid, i, v7, g_sink_mix[j0 + 7]);
      }
    }
    const float64 sq_i = mpf_all_add((nt == 1) ? single_sq : g_mpf.tile.sq[i], m4, m2, m1);
    sq_vec = (nt == 1) ? sq_i : v_f32_sel_eq_i32_b(lid, i, sq_i, sq_vec);
  }
  return dsv4_div(sq_vec, (float64)(float)width);
}

// ---------------------------------------------------------------------------
// Phase 2: Exact 0-ULP Sinkhorn (single site in .text)
// ---------------------------------------------------------------------------

#define MPF_QUAD_RCP_POS(X0, X1, X2, X3, O0, O1, O2, O3)                                       \
  do {                                                                                         \
    const float64 _one = (float64)1.0f;                                                        \
    const float64 _s0 = v_f32_sel_grt_f32_b((X0), 0.0f, (X0), _one);                           \
    const float64 _s1 = v_f32_sel_grt_f32_b((X1), 0.0f, (X1), _one);                           \
    const float64 _s2 = v_f32_sel_grt_f32_b((X2), 0.0f, (X2), _one);                           \
    const float64 _s3 = v_f32_sel_grt_f32_b((X3), 0.0f, (X3), _one);                           \
    const float64 _ns0 = -_s0, _ns1 = -_s1, _ns2 = -_s2, _ns3 = -_s3;                          \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                         \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                         \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                         \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (int _k = 0; _k < 3; ++_k) {                                                           \
      const float64 _e0 = v_f32_mac_b(_ns0, _y0, _one, 0);                                     \
      const float64 _e1 = v_f32_mac_b(_ns1, _y1, _one, 0);                                     \
      const float64 _e2 = v_f32_mac_b(_ns2, _y2, _one, 0);                                     \
      const float64 _e3 = v_f32_mac_b(_ns3, _y3, _one, 0);                                     \
      _y0 = v_f32_mac_b(_y0, _e0, _y0, 0);                                                     \
      _y1 = v_f32_mac_b(_y1, _e1, _y1, 0);                                                     \
      _y2 = v_f32_mac_b(_y2, _e2, _y2, 0);                                                     \
      _y3 = v_f32_mac_b(_y3, _e3, _y3, 0);                                                     \
    }                                                                                          \
    (O0) = v_f32_sel_grt_f32_b((X0), 0.0f, _y0, (float64)0.0f);                                \
    (O1) = v_f32_sel_grt_f32_b((X1), 0.0f, _y1, (float64)0.0f);                                \
    (O2) = v_f32_sel_grt_f32_b((X2), 0.0f, _y2, (float64)0.0f);                                \
    (O3) = v_f32_sel_grt_f32_b((X3), 0.0f, _y3, (float64)0.0f);                                \
  } while (0)

static inline void mpf_run_sinkhorn(int t0, int nt, float64 ms_vec,
                                    float s0, float s1, float s2,
                                    tensor pre_out, tensor post_out, tensor comb_out,
                                    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                                    float post_mult, int sinkhorn_iters) {
  const char count = (char)(nt - 1);
  const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
  const float64 inv = tpc_rsqrt_f32_safe(ms_vec + rms_eps);

  #pragma clang loop unroll(disable)
  for (int pp = 0; pp < 2; ++pp) {
    const int r0 = pp << 2;
    const float sc = (pp == 0) ? s0 : s1;
    const float64 x0 = (g_sink_mix[r0 + 0] * inv) * sc + g_sink_b[r0 + 0];
    const float64 x1 = (g_sink_mix[r0 + 1] * inv) * sc + g_sink_b[r0 + 1];
    const float64 x2 = (g_sink_mix[r0 + 2] * inv) * sc + g_sink_b[r0 + 2];
    const float64 x3 = (g_sink_mix[r0 + 3] * inv) * sc + g_sink_b[r0 + 3];
    float64 o0, o1, o2, o3;
    TPC_SIGMOID_F32_QUAD(x0, x1, x2, x3, o0, o1, o2, o3);
    if (pp == 0) {
      v_f32_st_tnsr_partial((int5){t0, 0, 0, 0, 0}, pre_out, o0 + hc_pre_eps, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 1, 0, 0, 0}, pre_out, o1 + hc_pre_eps, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 2, 0, 0, 0}, pre_out, o2 + hc_pre_eps, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 3, 0, 0, 0}, pre_out, o3 + hc_pre_eps, count, 0, 0);
    } else {
      v_f32_st_tnsr_partial((int5){t0, 0, 0, 0, 0}, post_out, post_mult * o0, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 1, 0, 0, 0}, post_out, post_mult * o1, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 2, 0, 0, 0}, post_out, post_mult * o2, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t0, 3, 0, 0, 0}, post_out, post_mult * o3, count, 0, 0);
    }
  }

  float64 rm[4];
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 4; ++r) {
    const int idx = r << 2;
    const float64 v0 = (g_sink_mix[idx + 8]  * inv) * s2 + g_sink_b[idx + 8];
    const float64 v1 = (g_sink_mix[idx + 9]  * inv) * s2 + g_sink_b[idx + 9];
    const float64 v2 = (g_sink_mix[idx + 10] * inv) * s2 + g_sink_b[idx + 10];
    const float64 v3 = (g_sink_mix[idx + 11] * inv) * s2 + g_sink_b[idx + 11];
    g_sink_c[idx + 0] = v0;
    g_sink_c[idx + 1] = v1;
    g_sink_c[idx + 2] = v2;
    g_sink_c[idx + 3] = v3;
    rm[r] = v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3));
  }
  if (!use_entry_floor) {
    const float64 mg = v_f32_max_b(v_f32_max_b(rm[0], rm[1]), v_f32_max_b(rm[2], rm[3]));
    rm[0] = mg; rm[1] = mg; rm[2] = mg; rm[3] = mg;
  }
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 4; ++r) {
    const int idx = r << 2;
    const float64 mr = rm[r];
    float64 e0, e1, e2, e3;
    TPC_EXP_NEG_F32_QUAD(g_sink_c[idx + 0] - mr, g_sink_c[idx + 1] - mr,
                         g_sink_c[idx + 2] - mr, g_sink_c[idx + 3] - mr,
                         e0, e1, e2, e3);
    g_sink_c[idx + 0] = e0;
    g_sink_c[idx + 1] = e1;
    g_sink_c[idx + 2] = e2;
    g_sink_c[idx + 3] = e3;
  }

  float64 c0  = g_sink_c[0],  c1  = g_sink_c[1],  c2  = g_sink_c[2],  c3  = g_sink_c[3];
  float64 c4  = g_sink_c[4],  c5  = g_sink_c[5],  c6  = g_sink_c[6],  c7  = g_sink_c[7];
  float64 c8  = g_sink_c[8],  c9  = g_sink_c[9],  c10 = g_sink_c[10], c11 = g_sink_c[11];
  float64 c12 = g_sink_c[12], c13 = g_sink_c[13], c14 = g_sink_c[14], c15 = g_sink_c[15];

  if (use_entry_floor) {
    float64 r0, r1, r2, r3;
    MPF_QUAD_RCP_POS((c0 + c1) + (c2 + c3),
                     (c4 + c5) + (c6 + c7),
                     (c8 + c9) + (c10 + c11),
                     (c12 + c13) + (c14 + c15), r0, r1, r2, r3);
    c0  = c0  * r0 + hc_pre_eps; c1  = c1  * r0 + hc_pre_eps; c2  = c2  * r0 + hc_pre_eps; c3  = c3  * r0 + hc_pre_eps;
    c4  = c4  * r1 + hc_pre_eps; c5  = c5  * r1 + hc_pre_eps; c6  = c6  * r1 + hc_pre_eps; c7  = c7  * r1 + hc_pre_eps;
    c8  = c8  * r2 + hc_pre_eps; c9  = c9  * r2 + hc_pre_eps; c10 = c10 * r2 + hc_pre_eps; c11 = c11 * r2 + hc_pre_eps;
    c12 = c12 * r3 + hc_pre_eps; c13 = c13 * r3 + hc_pre_eps; c14 = c14 * r3 + hc_pre_eps; c15 = c15 * r3 + hc_pre_eps;
  }

  #pragma clang loop unroll(disable)
  for (int iter = 0; iter < sinkhorn_iters; ++iter) {
    if (iter != 0 || !use_entry_floor) {
      float64 r0, r1, r2, r3;
      MPF_QUAD_RCP_POS(((c0 + c1) + (c2 + c3)) + hc_sinkhorn_eps,
                       ((c4 + c5) + (c6 + c7)) + hc_sinkhorn_eps,
                       ((c8 + c9) + (c10 + c11)) + hc_sinkhorn_eps,
                       ((c12 + c13) + (c14 + c15)) + hc_sinkhorn_eps,
                       r0, r1, r2, r3);
      c0  = c0  * r0; c1  = c1  * r0; c2  = c2  * r0; c3  = c3  * r0;
      c4  = c4  * r1; c5  = c5  * r1; c6  = c6  * r1; c7  = c7  * r1;
      c8  = c8  * r2; c9  = c9  * r2; c10 = c10 * r2; c11 = c11 * r2;
      c12 = c12 * r3; c13 = c13 * r3; c14 = c14 * r3; c15 = c15 * r3;
    }
    float64 k0, k1, k2, k3;
    MPF_QUAD_RCP_POS(((c0 + c4) + (c8 + c12)) + hc_sinkhorn_eps,
                     ((c1 + c5) + (c9 + c13)) + hc_sinkhorn_eps,
                     ((c2 + c6) + (c10 + c14)) + hc_sinkhorn_eps,
                     ((c3 + c7) + (c11 + c15)) + hc_sinkhorn_eps,
                     k0, k1, k2, k3);
    c0  = c0  * k0; c1  = c1  * k1; c2  = c2  * k2; c3  = c3  * k3;
    c4  = c4  * k0; c5  = c5  * k1; c6  = c6  * k2; c7  = c7  * k3;
    c8  = c8  * k0; c9  = c9  * k1; c10 = c10 * k2; c11 = c11 * k3;
    c12 = c12 * k0; c13 = c13 * k1; c14 = c14 * k2; c15 = c15 * k3;
  }

  v_f32_st_tnsr_partial((int5){t0, 0,  0, 0, 0}, comb_out, c0,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 1,  0, 0, 0}, comb_out, c1,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 2,  0, 0, 0}, comb_out, c2,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 3,  0, 0, 0}, comb_out, c3,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 4,  0, 0, 0}, comb_out, c4,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 5,  0, 0, 0}, comb_out, c5,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 6,  0, 0, 0}, comb_out, c6,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 7,  0, 0, 0}, comb_out, c7,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 8,  0, 0, 0}, comb_out, c8,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 9,  0, 0, 0}, comb_out, c9,  count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 10, 0, 0, 0}, comb_out, c10, count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 11, 0, 0, 0}, comb_out, c11, count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 12, 0, 0, 0}, comb_out, c12, count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 13, 0, 0, 0}, comb_out, c13, count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 14, 0, 0, 0}, comb_out, c14, count, 0, 0);
  v_f32_st_tnsr_partial((int5){t0, 15, 0, 0, 0}, comb_out, c15, count, 0, 0);
}

// ---------------------------------------------------------------------------
// Phase 3: Exact 0-ULP RMSNorm + Q32 (single site in .text)
// ---------------------------------------------------------------------------

static inline float64 mpf_dg_max_m(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline bfloat128 mpf_y_bf16_one(tensor x, int col, int row, mpf_mix m) {
  const bfloat128 r0 = MPF_LD_X(((int5){col, 0, row, 0, 0}), x);
  const bfloat128 r1 = MPF_LD_X(((int5){col, 1, row, 0, 0}), x);
  const bfloat128 r2 = MPF_LD_X(((int5){col, 2, row, 0, 0}), x);
  const bfloat128 r3 = MPF_LD_X(((int5){col, 3, row, 0, 0}), x);
  const float128 x0 = convert_bfloat128_to_float128(r0, 0);
  const float128 x1 = convert_bfloat128_to_float128(r1, 0);
  const float128 x2 = convert_bfloat128_to_float128(r2, 0);
  const float128 x3 = convert_bfloat128_to_float128(r3, 0);
  float128 y;
  y.v1 = (((0.0f + (m.p0 * x0.v1)) + (m.p1 * x1.v1)) + (m.p2 * x2.v1)) + (m.p3 * x3.v1);
  y.v2 = (((0.0f + (m.p0 * x0.v2)) + (m.p1 * x1.v2)) + (m.p2 * x2.v2)) + (m.p3 * x3.v2);
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

static inline float64 mpf_up(float64 x) { return (float64)((uint64)x + 1u); }
static inline float64 mpf_dn(float64 x) { return (float64)((uint64)x - 1u); }

static inline float64 mpf_div_rn(float64 a, float64 d, float64 r) {
  const float64 q0 = a * r;
  const float64 q = v_f32_mac_b(v_f32_mac_b(-q0, d, a, 0), r, q0, 0);
  const float64 up = mpf_up(q);
  const float64 dn = mpf_dn(q);
  const float64 e = v_f32_mac_b(-q, d, a, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, d * ((up - q) * 0.5f), up, q);
  const float64 rn = v_f32_sel_less_f32_b(e, -(d * ((q - dn) * 0.5f)), dn, pick);
  return v_f32_sel_eq_u32_b((uint64)a, 0x7F800000u, a, rn);
}

static inline float64 mpf_sqrt_rn(float64 v, float64 y) {
  const float64 h = 0.5f * y;
  const float64 s0 = v * y;
  const float64 s = v_f32_mac_b(v_f32_mac_b(-s0, s0, v, 0), h, s0, 0);
  const float64 up = mpf_up(s);
  const float64 dn = mpf_dn(s);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-s, up, v, 0), 0.0f, up, s);
  return v_f32_sel_leq_f32_b(v_f32_mac_b(-s, dn, v, 0), 0.0f, dn, pick);
}

static inline float64 mpf_rcp_rn(float64 s, float64 r0) {
  const float64 r = v_f32_mac_b(v_f32_mac_b(-s, r0, 1.0f, 0), r0, r0, 0);
  const float64 up = mpf_up(r);
  const float64 dn = mpf_dn(r);
  const float64 e = v_f32_mac_b(-s, r, 1.0f, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, s * ((up - r) * 0.5f), up, r);
  return v_f32_sel_less_f32_b(e, -(s * ((r - dn) * 0.5f)), dn, pick);
}

static inline float64 mpf_rstd(float64 sumsq, float64 d, float64 inv_d_seed, float eps) {
  const float64 ms = mpf_div_rn(sumsq, d, inv_d_seed);
#ifdef __TPC__
  const float64 v = v_f32_add_b(ms, eps);
#else
  const float64 v = ms + eps;
#endif
  const float64 s = mpf_sqrt_rn(v, tpc_rsqrt_f32_safe(v));
  const float64 r = mpf_rcp_rn(s, tpc_rcp_nonneg_f32(s));
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, r);
}

static inline bfloat128 mpf_q32_one(bfloat128 nb, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float128 f = convert_bfloat128_to_float128(nb, 0);
  const float64 amax = mpf_dg_max_m(v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)), m4, m2, m1);
  const uint64 e = dsv4_q32_exp(amax);
  const float64 s = (float64)(e << 23u);
  const float64 inv = (float64)((254u - e) << 23u);
  float128 q;
  q.v1 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f.v1 * inv, -448.0f), 448.0f)) * s;
  q.v2 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f.v2 * inv, -448.0f), 448.0f)) * s;
  return convert_float128_to_bfloat128(q, SW_RHNE);
}

static inline float64 mpf_sumsq_hc(tensor x, int row, int dim, mpf_mix m, int use_cache,
                                   uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 ss0, ss1;
  ss0.v1 = 0.0f; ss0.v2 = 0.0f;
  ss1.v1 = 0.0f; ss1.v2 = 0.0f;
  int col = 0;

  if (dim >= 256) {
    #pragma clang loop unroll(disable)
    for (; col + 256 <= dim; col += 256) {
      const bfloat128 a0 = MPF_LD_X(((int5){col, 0, row, 0, 0}), x);
      const bfloat128 b0 = MPF_LD_X(((int5){col + 128, 0, row, 0, 0}), x);
      const bfloat128 a1 = MPF_LD_X(((int5){col, 1, row, 0, 0}), x);
      const bfloat128 b1 = MPF_LD_X(((int5){col + 128, 1, row, 0, 0}), x);
      const bfloat128 a2 = MPF_LD_X(((int5){col, 2, row, 0, 0}), x);
      const bfloat128 b2 = MPF_LD_X(((int5){col + 128, 2, row, 0, 0}), x);
      const bfloat128 a3 = MPF_LD_X(((int5){col, 3, row, 0, 0}), x);
      const bfloat128 b3 = MPF_LD_X(((int5){col + 128, 3, row, 0, 0}), x);
      const float128 fa0 = convert_bfloat128_to_float128(a0, 0);
      const float128 fb0 = convert_bfloat128_to_float128(b0, 0);
      float128 ya, yb;
      ya.v1 = 0.0f + (m.p0 * fa0.v1);
      ya.v2 = 0.0f + (m.p0 * fa0.v2);
      yb.v1 = 0.0f + (m.p0 * fb0.v1);
      yb.v2 = 0.0f + (m.p0 * fb0.v2);
      const float128 fa1 = convert_bfloat128_to_float128(a1, 0);
      const float128 fb1 = convert_bfloat128_to_float128(b1, 0);
      ya.v1 = ya.v1 + (m.p1 * fa1.v1);
      ya.v2 = ya.v2 + (m.p1 * fa1.v2);
      yb.v1 = yb.v1 + (m.p1 * fb1.v1);
      yb.v2 = yb.v2 + (m.p1 * fb1.v2);
      const float128 fa2 = convert_bfloat128_to_float128(a2, 0);
      const float128 fb2 = convert_bfloat128_to_float128(b2, 0);
      ya.v1 = ya.v1 + (m.p2 * fa2.v1);
      ya.v2 = ya.v2 + (m.p2 * fa2.v2);
      yb.v1 = yb.v1 + (m.p2 * fb2.v1);
      yb.v2 = yb.v2 + (m.p2 * fb2.v2);
      const float128 fa3 = convert_bfloat128_to_float128(a3, 0);
      const float128 fb3 = convert_bfloat128_to_float128(b3, 0);
      ya.v1 = ya.v1 + (m.p3 * fa3.v1);
      ya.v2 = ya.v2 + (m.p3 * fa3.v2);
      yb.v1 = yb.v1 + (m.p3 * fb3.v1);
      yb.v2 = yb.v2 + (m.p3 * fb3.v2);
      const bfloat128 yba = convert_float128_to_bfloat128(ya, SW_RHNE);
      const bfloat128 ybb = convert_float128_to_bfloat128(yb, SW_RHNE);
      if (use_cache) {
        const int ci = col >> 7;
        g_mpf.norm.y[ci]     = yba;
        g_mpf.norm.y[ci + 1] = ybb;
      }
      ss0 = mpf_sq_acc(yba, ss0);
      ss1 = mpf_sq_acc(ybb, ss1);
    }
  }

  #pragma clang loop unroll(disable)
  for (; col < dim; col += 128) {
    const bfloat128 yba = mpf_y_bf16_one(x, col, row, m);
    if (use_cache) g_mpf.norm.y[col >> 7] = yba;
    ss0 = mpf_sq_acc(yba, ss0);
  }
  return mpf_all_add((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2), m4, m2, m1);
}

static inline void mpf_norm_write(tensor x, tensor weight, tensor out, tensor out_q,
                                  int row, int dim, int flags, float64 rstd, mpf_mix m,
                                  int use_cache, int use_w_cache,
                                  uchar256 m4, uchar256 m2, uchar256 m1) {
  const int do_out = flags & 2;
  const int do_q = flags & 4;
  int col = 0;

  if (use_cache) {
    // 2-way (256-elem = 4 x 64-lane vectors) interleaved RMSNorm + Q32: fills all 4 VPU stages
    // while keeping .text compact (< 56 KiB total).
    #pragma clang loop unroll(disable)
    for (; col + 256 <= dim; col += 256) {
      const int ci = col >> 7;
      bfloat128 wb0, wb1;
      if (use_w_cache) {
        wb0 = g_mpf.norm.w[ci];
        wb1 = g_mpf.norm.w[ci + 1];
      } else {
        wb0 = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
        wb1 = v_bf16_ld_tnsr_b((int5){col + 128, 0, 0, 0, 0}, weight);
      }
      const bfloat128 yb0 = g_mpf.norm.y[ci];
      const bfloat128 yb1 = g_mpf.norm.y[ci + 1];
      const float128 y0 = convert_bfloat128_to_float128(yb0, 0);
      const float128 y1 = convert_bfloat128_to_float128(yb1, 0);
      const float128 w0 = convert_bfloat128_to_float128(wb0, 0);
      const float128 w1 = convert_bfloat128_to_float128(wb1, 0);
      float128 n0, n1;
      n0.v1 = w0.v1 * (y0.v1 * rstd);
      n0.v2 = w0.v2 * (y0.v2 * rstd);
      n1.v1 = w1.v1 * (y1.v1 * rstd);
      n1.v2 = w1.v2 * (y1.v2 * rstd);
      const bfloat128 nb0 = convert_float128_to_bfloat128(n0, SW_RHNE);
      const bfloat128 nb1 = convert_float128_to_bfloat128(n1, SW_RHNE);
      const int5 at0 = {col, row, 0, 0, 0};
      const int5 at1 = {col + 128, row, 0, 0, 0};
      if (do_out) {
        v_bf16_st_tnsr(at0, out, nb0);
        v_bf16_st_tnsr(at1, out, nb1);
      }
      if (do_q) {
        const float128 f0 = convert_bfloat128_to_float128(nb0, 0);
        const float128 f1 = convert_bfloat128_to_float128(nb1, 0);
        float64 am0 = v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2));
        float64 am1 = v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2));
        am0 = v_f32_max_b(am0, v_f32_mov_group_b(am0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
        am1 = v_f32_max_b(am1, v_f32_mov_group_b(am1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
        am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m4, 0, 0));
        am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m4, 0, 0));
        am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m2, 0, 0));
        am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m2, 0, 0));
        am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m1, 0, 0));
        am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m1, 0, 0));
        const uint64 tb0 = (uint64)(v_f32_max_b(am0, 1e-4f) * (1.0f / 448.0f));
        const uint64 tb1 = (uint64)(v_f32_max_b(am1, 1e-4f) * (1.0f / 448.0f));
        const uint64 e0 = ((tb0 >> 23u) & 0xFFu) + v_u32_sel_grt_u32_b(tb0 & 0x7FFFFFu, 0u, 1u, 0u);
        const uint64 e1 = ((tb1 >> 23u) & 0xFFu) + v_u32_sel_grt_u32_b(tb1 & 0x7FFFFFu, 0u, 1u, 0u);
        const float64 sc0 = (float64)(e0 << 23u);
        const float64 inv0 = (float64)((254u - e0) << 23u);
        const float64 sc1 = (float64)(e1 << 23u);
        const float64 inv1 = (float64)((254u - e1) << 23u);
        float128 q0, q1;
        q0.v1 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f0.v1 * inv0, -448.0f), 448.0f)) * sc0;
        q0.v2 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f0.v2 * inv0, -448.0f), 448.0f)) * sc0;
        q1.v1 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f1.v1 * inv1, -448.0f), 448.0f)) * sc1;
        q1.v2 = dsv4_round_e4m3(v_f32_min_b(v_f32_max_b(f1.v2 * inv1, -448.0f), 448.0f)) * sc1;
        v_bf16_st_tnsr(at0, out_q, convert_float128_to_bfloat128(q0, SW_RHNE));
        v_bf16_st_tnsr(at1, out_q, convert_float128_to_bfloat128(q1, SW_RHNE));
      }
    }
  }

  #pragma clang loop unroll(disable)
  for (; col < dim; col += 128) {
    const int ci = col >> 7;
    const bfloat128 yb = use_cache ? g_mpf.norm.y[ci] : mpf_y_bf16_one(x, col, row, m);
    const bfloat128 wb = use_w_cache ? g_mpf.norm.w[ci] : v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    const float128 y = convert_bfloat128_to_float128(yb, 0);
    const float128 w = convert_bfloat128_to_float128(wb, 0);
    float128 n;
    n.v1 = w.v1 * (y.v1 * rstd);
    n.v2 = w.v2 * (y.v2 * rstd);
    const bfloat128 nb = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (do_out) v_bf16_st_tnsr(at, out, nb);
    if (do_q) v_bf16_st_tnsr(at, out_q, mpf_q32_one(nb, m4, m2, m1));
  }
}

void main(tensor x, tensor fn, tensor scale, tensor base, tensor pre_in, tensor weight,
          tensor pre_out, tensor post_out, tensor comb_out, tensor out, tensor out_q,
          float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
          float post_mult, int sinkhorn_iters, float norm_eps, int flags) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int dim    = get_dim_size(x, 0);
  const int hc     = get_dim_size(x, 1);
  const int tokens = get_dim_size(x, 2);
  const int width  = dim * hc;
  if (dim <= 0 || (dim & 127) != 0 || hc != 4 || tokens <= 0 ||
      (int)get_dim_size(fn, 0) != width || (int)get_dim_size(fn, 1) != MPF_NMIX ||
      (int)get_dim_size(scale, 0) < 3 || (int)get_dim_size(base, 0) < MPF_NMIX ||
      (flags & 1) == 0 || (flags & 6) == 0) {
    return;
  }

  const int r_beg = s_i32_max(begin[0], 0);
  const int r_end = s_i32_min(end[0], tokens);
  if (r_beg >= r_end) return;

  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float s2 = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  #pragma clang loop unroll(disable)
  for (int i = 0; i < MPF_NMIX; ++i) {
    g_sink_b[i] = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, base));
  }

  const int use_cache = (dim <= MPF_VLM_MAX_CHUNKS * 128);
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);

  #pragma clang loop unroll(disable)
  for (int t = r_beg; t < r_end;) {
    int nt = r_end - t;
    if (nt > MPF_TBLK) nt = MPF_TBLK;

    float64 single_sq = 0.0f;
    float64 single_sumsq = 0.0f;
    mpf_mix single_pm = {0.0f, 0.0f, 0.0f, 0.0f};
    int have_fused_y = 0;

    if (nt == 1) {
      single_pm.p0 = s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, pre_in));
      single_pm.p1 = s_f32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, pre_in));
      single_pm.p2 = s_f32_ld_g(gen_addr((int5){t, 2, 0, 0, 0}, pre_in));
      single_pm.p3 = s_f32_ld_g(gen_addr((int5){t, 3, 0, 0, 0}, pre_in));
      have_fused_y = use_cache;
      const mpf_p1_res p1 = mpf_phase1_single(x, fn, t, dim, single_pm, have_fused_y, m4, m2, m1);
      single_sq = p1.ms;
      single_sumsq = p1.sumsq;
    } else {
      mpf_phase1_tile(x, fn, t, nt, dim);
    }

    const float64 ms_vec = mpf_reduce_and_pack(nt, width, single_sq, m4, m2, m1);

    mpf_run_sinkhorn(t, nt, ms_vec, s0, s1, s2, pre_out, post_out, comb_out,
                     rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters);

    const int use_w_cache = (nt > 1 && use_cache);
    if (use_w_cache) {
      int col = 0;
      #pragma clang loop unroll(disable)
      for (; col + 512 <= dim; col += 512) {
        const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
        const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col + 128, 0, 0, 0, 0}, weight);
        const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){col + 256, 0, 0, 0, 0}, weight);
        const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){col + 384, 0, 0, 0, 0}, weight);
        const int ci = col >> 7;
        g_mpf.norm.w[ci]     = w0;
        g_mpf.norm.w[ci + 1] = w1;
        g_mpf.norm.w[ci + 2] = w2;
        g_mpf.norm.w[ci + 3] = w3;
      }
      #pragma clang loop unroll(disable)
      for (; col < dim; col += 128) {
        g_mpf.norm.w[col >> 7] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
      }
    }

    const float d_scalar = (float)dim;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < nt; ++i) {
      const int row = t + i;
      mpf_mix pm;
      float64 sumsq;
      if (have_fused_y) {
        pm = single_pm;
        sumsq = single_sumsq;
      } else {
        pm.p0 = s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, pre_in));
        pm.p1 = s_f32_ld_g(gen_addr((int5){row, 1, 0, 0, 0}, pre_in));
        pm.p2 = s_f32_ld_g(gen_addr((int5){row, 2, 0, 0, 0}, pre_in));
        pm.p3 = s_f32_ld_g(gen_addr((int5){row, 3, 0, 0, 0}, pre_in));
        sumsq = mpf_sumsq_hc(x, row, dim, pm, use_cache, m4, m2, m1);
      }
      const float64 d_vec = d_scalar;
      const float64 rstd = mpf_rstd(sumsq, d_vec, tpc_rcp_nonneg_f32(d_vec), norm_eps);
      mpf_norm_write(x, weight, out, out_q, row, dim, flags, rstd, pm, use_cache, use_w_cache, m4, m2, m1);
    }

    t += nt;
  }
}
