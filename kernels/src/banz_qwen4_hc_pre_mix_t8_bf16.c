// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Wave-8 Qwen4 Weight-Stationary
// Multi-Token Fused HC Pre-Mix Kernel (`hc_silu + w_up_T + hc_gmean [+ optional DFlash2 tap]`).
//
// Eliminates 2 barriers + 2 launches per HC mix x 81 mixes/step = -162 barriers/step
// (19.4% of Qwen4 verify!) and 10.6 MiB/step of `s_hc_up` HBM write+read traffic.
// Fixes old `qwen4_hc_pre_fused_bf16.c` Mode 4's +2.53 ms regression at T=8: old Mode 4 put
// `for (r)` outside `for (k)`, re-reading the 4 MiB `w_up_T` matrix 8 times (2,592 MiB/step).
// This kernel inverts the loop to process up to 8 tokens simultaneously in registers
// (16 accumulator VRFs + 2 ping-pong weight VRFs = 18/40 VRFs, 0 spills!), reading each
// `[128, hc_rank]` slice of `w_up_T` from HBM EXACTLY ONCE per 8-token tile (324 MiB/step,
// 8.0x lower HBM traffic, matching MME!).
//
// Exact 0-ULP bit-for-bit parity with `qwen4_hc_pre_fused_bf16.c` Mode 4 (and <= 1 ULP vs
// unfused MME `w_up`):
//   1. dn_q[k, r] = bf16_rhne(z * tpc_sigmoid_f32_safe(z)), z = f32(hc_dn[k, r]) * silu_scale
//   2. acc[s, c, r] = sum_{k=0..hc_rank-1} f32(w_up_t[s*H+c, k]) * f32(dn_q[k, r])  (linear k)
//   3. up[s, c, r] = f32(bf16_rhne(acc[s, c, r]))
//   4. mixed_out[c, r] = bf16_rhne(mean_scale * sum_{s=0..3} sigmoid(up[s, c, r]) * f32(h_norm[s*H+c, r]))
//   5. Optional tap_out[c, r] = mixed_out[c, r] when (flags & 1) != 0 (strided dim1 ok).
//
// Tensors (5 tensors, t0..t4):
//   t0  hc_dn      BF16 [hc_rank, T]     low-rank HC down-projection output (hc_rank in {128, 256})
//   t1  w_up_t     BF16 [4*H, hc_rank]   N-fastest transposed w_up (`--build-w-up-t`)
//   t2  h_norm     BF16 [4*H, T]         4-stream grouped RMSNorm output
//   t3  mixed_out  BF16 [H, T]           collapsed mixed output (s_mixed)
//   t4  tap_out    BF16 [H, T]           optional DFlash2 tap copy (flags & 1, strided dim1 ok; else dummy)
//
// SRFs (6 scalar arguments):
//   0: H           (int)   per-stream hidden dim (2048; H > 0, H % 128 == 0, H <= 0x1FFFFFFF)
//   1: hc_rank     (int)   low-rank dim (128 or 256)
//   2: num_rows    (int)   tokens T to process (if 0, inferred from min tensor dim1)
//   3: flags       (int)   bit0 = write_tap (1). All other bits fail closed.
//   4: silu_scale  (float) pre-SiLU scale (0.25f; must be finite)
//   5: mean_scale  (float) output mean scale (0.25f; must be finite)
//
// Recommended Grid / Box:
//   T=1 decode:  grid = {H/128, 1, 1}, box = {1, 1, 1}   (4-stream single-token fast path)
//   T=8 verify:  grid = {H/128, 8, 1}, box = {1, 8, 1}   (16 TPCs, 1.0x HBM weight read!)
//   T>8 batched: grid = {H/128, T, 1}, box = {1, 8, 1}   (24/24 TPCs, 8x weight reuse!)
//
// VLM footprint: 208 * 256 B = 52 KiB static VLM (`small_vlm = false`, < 64 KiB / 80 KiB Big-VLM).
//   g_dn[16]  (4 KiB): 8 tokens x 2 bfloat128 linear BF16-rounded silu(hc_dn) (256 elems/tok)
//   g_xb[128](32 KiB): K_BLK=16 micro-tile (1 dual-group) x 8 toks pre-broadcast reused 4x!
//   g_acc[64](16 KiB): 4 streams x 8 tokens x 2 float64 FP32 accumulators (non-linear MME/TPC layout)
//
// Hardware hygiene: .text < 24,576 B, .rodata == 0, meta[4] == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 SW_LANE_*, 0 variable-stride LOOPs, 0 VRF spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_qwen4_hc_pre_mix_t8_bf16.c -o banz_qwen4_hc_pre_mix_t8_bf16.o

#include "../common/tpc_math_safe.h"

#define Q4PM_FLAG_WRITE_TAP (1 << 0)
#define Q4PM_K_BLK          16

// 208 * 256 B = 52 KiB static VLM (requires small_vlm = false; < 64 KiB / 80 KiB Big-VLM).
static __local__ float64 g_pm_vlm[208];

// Offsets inside g_pm_vlm:
//   [0..15]    : g_dn  (8 tokens x 2 bfloat128)
//   [16..143]  : g_xb  (16 K steps x 8 tokens bfloat128)
//   [144..207] : g_acc (4 streams x 8 tokens x 2 float64)
#define PM_DN_OFF  0
#define PM_XB_OFF  16
#define PM_ACC_OFF 144

static inline int pm_not_finite(float x) {
  union {
    float f;
    unsigned int u;
  } uu;
  uu.f = x;
  return (int)((uu.u & 0x7FFFFFFFu) >= 0x7F800000u);
}

// Branchless dual-group broadcast (0 jmpr delay slots).
static inline float64 pm_bcast_dg(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 lo = v_f32_sel_eq_i32_b((int64)dg, 0, d0, d1);
  const float64 hi = v_f32_sel_eq_i32_b((int64)dg, 2, d2, d3);
  return v_f32_sel_less_i32_b((int64)dg, 2, lo, hi);
}

// Exact compact single-vector sigmoid matching tpc_sigmoid_f32_safe & TPC_SIGMOID_F32_QUAD 0-ULP.
static inline float64 pm_sigmoid_f32(float64 x) {
  const uint64 xabs = (uint64)x & 0x7FFFFFFFu;
  const float64 in = -(float64)xabs;
  const float64 xc = v_f32_max_b(in, -87.33654022f);
  int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  ni = v_i32_shl_b(ni, 23);
  const float64 s = r * r;
  const float64 f = s * s;
  const float64 a = v_f32_mac_b(s, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  float64 b = v_f32_mac_b(s, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  b = v_f32_mac_b(f, a, b, 0);
  const float64 e = v_f32_sel_less_f32_b(in, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)b, ni));
  const float64 d = 1.0f + e;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  }
  const float64 res = v_f32_sel_geq_f32_b(x, 0.0f, y, e * y);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}

void main(tensor hc_dn,
          tensor w_up_t,
          tensor h_norm,
          tensor mixed_out,
          tensor tap_out,
          int H,
          int hc_rank,
          int num_rows,
          int flags,
          float silu_scale,
          float mean_scale) {
  const int write_tap = ((flags & Q4PM_FLAG_WRITE_TAP) != 0) ? 1 : 0;
  const int rank_bad = (int)(hc_rank != 128) * (int)(hc_rank != 256);
  if ((flags & ~Q4PM_FLAG_WRITE_TAP) != 0 || rank_bad != 0 ||
      H <= 0 || (H & 127) != 0 || H > 0x1FFFFFFF || num_rows < 0 ||
      pm_not_finite(silu_scale) != 0 || pm_not_finite(mean_scale) != 0) {
    return;
  }
  const int H4 = H << 2;
  int r_cap = s_i32_min((int)get_dim_size(hc_dn, 1),
                        s_i32_min((int)get_dim_size(h_norm, 1), (int)get_dim_size(mixed_out, 1)));
  if (write_tap != 0) {
    r_cap = s_i32_min(r_cap, (int)get_dim_size(tap_out, 1));
  }
  const int T = (num_rows > 0) ? num_rows : r_cap;
  const int bad = (int)(T <= 0) + (int)(T > r_cap) +
                  (int)((int)get_dim_size(hc_dn, 0) < hc_rank) +
                  (int)((int)get_dim_size(w_up_t, 0) < H4) +
                  (int)((int)get_dim_size(w_up_t, 1) < hc_rank) +
                  (int)((int)get_dim_size(h_norm, 0) < H4) +
                  (int)((int)get_dim_size(mixed_out, 0) < H) +
                  write_tap * (int)((int)get_dim_size(tap_out, 0) < H);
  if (bad != 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_b = s_i32_max(beg[0], 0);
  const int t_e = s_i32_min(end[0], H >> 7);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], T);
  if (t_b >= t_e || r_b >= r_e) return;

  const float64 zf = (float64)0.0f;
  const int n_hi = hc_rank >> 7; // 1 for 128, 2 for 256
  const int n_kb = hc_rank >> 4; // 8 for 128, 16 for 256 (K_BLK = 16 = 1 full dual-group)

  // Outer loop over 8-token register tiles (reuses silu(hc_dn) across col tiles; reads w_up_t 1x per 8 toks!).
  #pragma clang loop unroll(disable)
  for (int rb = r_b; rb < r_e; rb += 8) {
    const int rcnt = s_i32_min(8, r_e - rb);

    // Stage 1: Compute exact BF16-rounded silu(silu_scale * hc_dn[0..hc_rank-1, rb..rb+rcnt-1]) into g_dn[0..15].
    #pragma clang loop unroll(disable)
    for (int ri = 0; ri < rcnt; ++ri) {
      const int r = rb + ri;
      #pragma clang loop unroll(disable)
      for (int hi = 0; hi < n_hi; ++hi) {
        const float128 xf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){hi << 7, r, 0, 0, 0}, hc_dn, SW_L0CS), SW_LINEAR);
        float64 o0 = zf, o1 = zf;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const float64 z = ((p == 0) ? xf.v1 : xf.v2) * silu_scale;
          const float64 y = z * pm_sigmoid_f32(z);
          if (p == 0) o0 = y;
          else        o1 = y;
        }
        // Store linear BF16-rounded activations (matches unfused hc_silu rounding boundary 0-ULP!).
        const bfloat128 ob = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
        g_pm_vlm[PM_DN_OFF + (ri << 1) + hi] = (float64)ob;
      }
    }

    // Stage 2: Weight-stationary GEMM + fused hc_gmean per 128-col output tile.
    #pragma clang loop unroll(disable)
    for (int tl = t_b; tl < t_e; ++tl) {
      const int col = tl << 7;

      if (rcnt == 1) {
        // Single-token decode fast path (T=1): all 4 streams stay live in 8 accumulator VRFs, 0 VLM reload!
        float128 a0 = {zf, zf}, a1 = {zf, zf}, a2 = {zf, zf}, a3 = {zf, zf};
        const int c0 = col;
        const int c1 = col + H;
        const int c2 = col + (H << 1);
        const int c3 = col + H * 3;
        #pragma clang loop unroll(disable)
        for (int kb = 0; kb < n_kb; ++kb) {
          const int hi = kb >> 3;
          const int q  = (kb >> 2) & 1;
          const int dg = kb & 3;
          const float128 dnf = convert_bfloat128_to_float128(
              (bfloat128)g_pm_vlm[PM_DN_OFF + hi], SW_LINEAR);
          const float64 dgv = pm_bcast_dg((q == 0) ? dnf.v1 : dnf.v2, dg);
          const int k0 = kb << 4;
          #pragma clang loop unroll(disable)
          for (int l = 0; l < Q4PM_K_BLK; ++l) {
            const int k = k0 + l;
            const unsigned int gbit = (unsigned int)((l & 8) << 2);
            const uchar256 sm = (uchar256)((0x80u | gbit | (unsigned int)(l & 7)) * 0x01010101u);
            const float64 xs = v_f32_shuffle_b(dgv, sm, 0, 0);
            const bfloat128 xv = convert_float128_to_bfloat128((float128){xs, xs}, SW_RHNE);
            const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){c0, k, 0, 0, 0}, w_up_t, SW_L0CS);
            const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){c1, k, 0, 0, 0}, w_up_t, SW_L0CS);
            const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){c2, k, 0, 0, 0}, w_up_t, SW_L0CS);
            const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){c3, k, 0, 0, 0}, w_up_t, SW_L0CS);
            a0 = v_bf16_mac_acc32_b(w0, xv, a0);
            a1 = v_bf16_mac_acc32_b(w1, xv, a1);
            a2 = v_bf16_mac_acc32_b(w2, xv, a2);
            a3 = v_bf16_mac_acc32_b(w3, xv, a3);
          }
        }
        g_pm_vlm[PM_ACC_OFF + 0] = a0.v1; g_pm_vlm[PM_ACC_OFF + 1] = a0.v2;
        g_pm_vlm[PM_ACC_OFF + 16] = a1.v1; g_pm_vlm[PM_ACC_OFF + 17] = a1.v2;
        g_pm_vlm[PM_ACC_OFF + 32] = a2.v1; g_pm_vlm[PM_ACC_OFF + 33] = a2.v2;
        g_pm_vlm[PM_ACC_OFF + 48] = a3.v1; g_pm_vlm[PM_ACC_OFF + 49] = a3.v2;
      } else {
        // Multi-token (2..8) weight-stationary path:
        // Pre-broadcast K_BLK=16 (1 dual-group) activations ONCE into g_xb[128], then stream each
        // w_up_t weight vector ONCE from HBM across all 8 independent FP32 accumulators (0 RAW stalls!).
        #pragma clang loop unroll(disable)
        for (int kb = 0; kb < n_kb; ++kb) {
          const int hi = kb >> 3;
          const int q  = (kb >> 2) & 1;
          const int dg = kb & 3;
          #pragma clang loop unroll(disable)
          for (int ri = 0; ri < rcnt; ++ri) {
            const float128 dnf = convert_bfloat128_to_float128(
                (bfloat128)g_pm_vlm[PM_DN_OFF + (ri << 1) + hi], SW_LINEAR);
            const float64 dgv = pm_bcast_dg((q == 0) ? dnf.v1 : dnf.v2, dg);
            #pragma clang loop unroll(disable)
            for (int l = 0; l < Q4PM_K_BLK; ++l) {
              const unsigned int gbit = (unsigned int)((l & 8) << 2);
              const uchar256 sm = (uchar256)((0x80u | gbit | (unsigned int)(l & 7)) * 0x01010101u);
              const float64 xs = v_f32_shuffle_b(dgv, sm, 0, 0);
              const bfloat128 xv = convert_float128_to_bfloat128((float128){xs, xs}, SW_RHNE);
              g_pm_vlm[PM_XB_OFF + (l << 3) + ri] = (float64)xv;
            }
          }

          const int k0 = kb << 4;
          #pragma clang loop unroll(disable)
          for (int s = 0; s < 4; ++s) {
            const int ao = PM_ACC_OFF + (s << 4);
            float128 a0 = {zf, zf}, a1 = {zf, zf}, a2 = {zf, zf}, a3 = {zf, zf};
            float128 a4 = {zf, zf}, a5 = {zf, zf}, a6 = {zf, zf}, a7 = {zf, zf};
            if (kb != 0) {
              a0.v1 = g_pm_vlm[ao + 0];  a0.v2 = g_pm_vlm[ao + 1];
              a1.v1 = g_pm_vlm[ao + 2];  a1.v2 = g_pm_vlm[ao + 3];
              a2.v1 = g_pm_vlm[ao + 4];  a2.v2 = g_pm_vlm[ao + 5];
              a3.v1 = g_pm_vlm[ao + 6];  a3.v2 = g_pm_vlm[ao + 7];
              a4.v1 = g_pm_vlm[ao + 8];  a4.v2 = g_pm_vlm[ao + 9];
              a5.v1 = g_pm_vlm[ao + 10]; a5.v2 = g_pm_vlm[ao + 11];
              a6.v1 = g_pm_vlm[ao + 12]; a6.v2 = g_pm_vlm[ao + 13];
              a7.v1 = g_pm_vlm[ao + 14]; a7.v2 = g_pm_vlm[ao + 15];
            }
            const int cs = col + s * H;
            // Branchless predicated 1-ahead SW-pipelined HBM weight load (0 jmpr in inner loop!).
            int5 wc = {cs, k0, 0, 0, 0};
            bfloat128 w_cur = v_bf16_ld_tnsr_b(wc, w_up_t, SW_L0CS);
            wc[1] = k0 + 1;
            #pragma clang loop unroll(disable)
            for (int l = 0; l < Q4PM_K_BLK; ++l) {
              const int xo = PM_XB_OFF + (l << 3);
              const bfloat128 w_nxt =
                  v_bf16_ld_tnsr_b(wc, w_up_t, SW_L0CS, w_cur, (bool)(l < Q4PM_K_BLK - 1), 0);
              wc[1] += 1;
              const bfloat128 x0 = (bfloat128)g_pm_vlm[xo + 0];
              const bfloat128 x1 = (bfloat128)g_pm_vlm[xo + 1];
              const bfloat128 x2 = (bfloat128)g_pm_vlm[xo + 2];
              const bfloat128 x3 = (bfloat128)g_pm_vlm[xo + 3];
              const bfloat128 x4 = (bfloat128)g_pm_vlm[xo + 4];
              const bfloat128 x5 = (bfloat128)g_pm_vlm[xo + 5];
              const bfloat128 x6 = (bfloat128)g_pm_vlm[xo + 6];
              const bfloat128 x7 = (bfloat128)g_pm_vlm[xo + 7];
              a0 = v_bf16_mac_acc32_b(w_cur, x0, a0);
              a1 = v_bf16_mac_acc32_b(w_cur, x1, a1);
              a2 = v_bf16_mac_acc32_b(w_cur, x2, a2);
              a3 = v_bf16_mac_acc32_b(w_cur, x3, a3);
              a4 = v_bf16_mac_acc32_b(w_cur, x4, a4);
              a5 = v_bf16_mac_acc32_b(w_cur, x5, a5);
              a6 = v_bf16_mac_acc32_b(w_cur, x6, a6);
              a7 = v_bf16_mac_acc32_b(w_cur, x7, a7);
              w_cur = w_nxt;
            }
            g_pm_vlm[ao + 0]  = a0.v1; g_pm_vlm[ao + 1]  = a0.v2;
            g_pm_vlm[ao + 2]  = a1.v1; g_pm_vlm[ao + 3]  = a1.v2;
            g_pm_vlm[ao + 4]  = a2.v1; g_pm_vlm[ao + 5]  = a2.v2;
            g_pm_vlm[ao + 6]  = a3.v1; g_pm_vlm[ao + 7]  = a3.v2;
            g_pm_vlm[ao + 8]  = a4.v1; g_pm_vlm[ao + 9]  = a4.v2;
            g_pm_vlm[ao + 10] = a5.v1; g_pm_vlm[ao + 11] = a5.v2;
            g_pm_vlm[ao + 12] = a6.v1; g_pm_vlm[ao + 13] = a6.v2;
            g_pm_vlm[ao + 14] = a7.v1; g_pm_vlm[ao + 15] = a7.v2;
          }
        }
      }

      // Stage 3: Shared hc_gmean epilogue (only valid rows ri < rcnt touched!).
      #pragma clang loop unroll(disable)
      for (int ri = 0; ri < rcnt; ++ri) {
        const int r = rb + ri;
        float64 out_v1 = zf, out_v2 = zf;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
          const int ao = PM_ACC_OFF + (s << 4) + (ri << 1);
          const float128 as = {g_pm_vlm[ao], g_pm_vlm[ao + 1]};
          // Match unfused w_up MME BF16 output rounding boundary & packed lane layout!
          const bfloat128 ubf = convert_float128_to_bfloat128(as, SW_RHNE);
          const float128 uf = v_convert_bf16_to_f32_all_b(ubf);
          const float128 hnf = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){col + s * H, r, 0, 0, 0}, h_norm, SW_L0CS));
          #pragma clang loop unroll(disable)
          for (int p = 0; p < 2; ++p) {
            const float64 uv = (p == 0) ? uf.v1 : uf.v2;
            const float64 hv = (p == 0) ? hnf.v1 : hnf.v2;
            const float64 gv = pm_sigmoid_f32(uv);
            if (p == 0) out_v1 = v_f32_mac_b(gv, hv, out_v1, 0);
            else        out_v2 = v_f32_mac_b(gv, hv, out_v2, 0);
          }
        }
        const bfloat128 obf = convert_float128_to_bfloat128(
            (float128){out_v1 * mean_scale, out_v2 * mean_scale}, SW_RHNE);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, mixed_out, obf, 0);
        if (write_tap != 0) {
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, tap_out, obf, 0);
        }
      }
    }
  }
}
