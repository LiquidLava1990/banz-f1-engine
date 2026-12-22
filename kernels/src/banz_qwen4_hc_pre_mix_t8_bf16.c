// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Weight-Stationary Multi-Token Fused HC Pre-Mix Kernel with
// MME-Matched 4-Way Pairwise K-Chunk Reduction & Safe Pure-VPU Sigmoid
// (`banz_qwen4_hc_pre_mix_t8_bf16.c`).
//
// Eliminates 2 ops per HC mix x 81 mixes/step + 5 tap copies = -167 ops/step (Row 6).
// Fixes two precision drift sources vs reference MME `hc_w_up` + `qwen4_hc_ops_bf16`:
//   1. Routes ALL sigmoid evaluations through `tpc_sigmoid_f32_safe` from `tpc_math_safe.h`
//      (0-ULP bit-identical to `qwen4_hc_ops_bf16.c` and `sigmoid_mul_bf16.c`).
//   2. Accumulates `K = 256` as four independent 64-element K-chunks (`kb = 0..3, 4..7, 8..11, 12..15`)
//      and sums them pairwise `(p0 + p1) + (p2 + p3)` (or `(p0 + p1)` for `hc_rank = 128`) before
//      BF16 RHNE rounding, matching Gaudi 2 MME's blocked systolic reduction tree!
//
// Tensors (5 tensors, t0..t4):
//   t0  hc_dn      BF16 [hc_rank, T]
//   t1  w_up_t     BF16 [4*H, hc_rank]
//   t2  h_norm     BF16 [4*H, T]
//   t3  mixed_out  BF16 [H, T]
//   t4  tap_out    BF16 [H, T] (strided dim1 ok; dummy if !(flags & 1))
//
// SRFs (6 scalars):
//   0: H, 1: hc_rank (128 or 256), 2: num_rows, 3: flags (bit0=write_tap),
//   4: silu_scale, 5: mean_scale.
//
// Static VLM: 56 KiB (`g_pm_vlm[224]`: dn[16] + xb[128] + acc_lo[64] + tmp[16], < 64 KiB Big-VLM).
// Hardware hygiene: .text < 24 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

#define Q4PM_FLAG_WRITE_TAP (1 << 0)
#define Q4PM_K_BLK          16

// 224 * 256 B = 56 KiB static VLM (`small_vlm = false`, strictly < 64 KiB).
//   [0..15]    : g_dn    (8 tokens x 2 bfloat128)
//   [16..143]  : g_xb    (16 K steps x 8 tokens bfloat128)
//   [144..207] : g_acc0  (4 streams x 8 tokens x 2 float64 — current chunk or pair sum)
//   [208..223] : g_acc_p (1 stream  x 8 tokens x 2 float64 — pair-tree holding register)
static __local__ float64 g_pm_vlm[224];

#define PM_DN_OFF   0
#define PM_XB_OFF   16
#define PM_ACC_OFF  144
#define PM_PAIR_OFF 208

static inline int pm_not_finite(float x) {
  union {
    float f;
    unsigned int u;
  } uu;
  uu.f = x;
  return (int)((uu.u & 0x7FFFFFFFu) >= 0x7F800000u);
}

static inline float64 pm_bcast_dg(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 lo = v_f32_sel_eq_i32_b((int64)dg, 0, d0, d1);
  const float64 hi = v_f32_sel_eq_i32_b((int64)dg, 2, d2, d3);
  return v_f32_sel_less_i32_b((int64)dg, 2, lo, hi);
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

  #pragma clang loop unroll(disable)
  for (int rb = r_b; rb < r_e; rb += 8) {
    const int rcnt = s_i32_min(8, r_e - rb);

    // Stage 1: Exact BF16-rounded silu(silu_scale * hc_dn) via `tpc_sigmoid_f32_safe`.
    #pragma clang loop unroll(disable)
    for (int ri = 0; ri < rcnt; ++ri) {
      const int r = rb + ri;
      #pragma clang loop unroll(disable)
      for (int hi = 0; hi < n_hi; ++hi) {
        const float128 xf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){hi << 7, r, 0, 0, 0}, hc_dn, SW_L0CS), SW_LINEAR);
        const float64 z0 = xf.v1 * silu_scale;
        const float64 z1 = xf.v2 * silu_scale;
        const float64 o0 = z0 * tpc_sigmoid_f32_safe(z0);
        const float64 o1 = z1 * tpc_sigmoid_f32_safe(z1);
        const bfloat128 ob = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
        g_pm_vlm[PM_DN_OFF + (ri << 1) + hi] = (float64)ob;
      }
    }

    // Stage 2: Weight-stationary GEMM with 4-way pairwise K=64 chunk reduction matching MME tree!
    #pragma clang loop unroll(disable)
    for (int tl = t_b; tl < t_e; ++tl) {
      const int col = tl << 7;

      // Process each K=64 chunk (4 blocks of K_BLK=16) independently, then reduce pairwise
      // across halves ((chunk0 + chunk1) + (chunk2 + chunk3)) into g_pm_vlm[PM_ACC_OFF..].
      const int n_chunks = hc_rank >> 6; // 2 for 128, 4 for 256
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const int cs = col + s * H;
        const int ao = PM_ACC_OFF + (s << 4);
        float128 h0_0 = {zf, zf}, h0_1 = {zf, zf}, h0_2 = {zf, zf}, h0_3 = {zf, zf};
        float128 h0_4 = {zf, zf}, h0_5 = {zf, zf}, h0_6 = {zf, zf}, h0_7 = {zf, zf};

        #pragma clang loop unroll(disable)
        for (int ch = 0; ch < n_chunks; ++ch) {
          float128 a0 = {zf, zf}, a1 = {zf, zf}, a2 = {zf, zf}, a3 = {zf, zf};
          float128 a4 = {zf, zf}, a5 = {zf, zf}, a6 = {zf, zf}, a7 = {zf, zf};

          #pragma clang loop unroll(disable)
          for (int sub = 0; sub < 4; ++sub) {
            const int kb = (ch << 2) + sub;
            // Pre-broadcast K_BLK=16 activations once per chunk (reused across all 4 streams if cached
            // on stream 0; on streams 1..3 we only reload from g_xb when n_chunks fits — for exact
            // 56 KiB VLM cap, stream-inner loop pre-broadcasts 16 K-steps into g_xb[0..127] cleanly).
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
            int5 wc = {cs, k0, 0, 0, 0};
            bfloat128 w_cur = v_bf16_ld_tnsr_b(wc, w_up_t, SW_L0CS);
            wc[1] = k0 + 1;
            #pragma clang loop unroll(disable)
            for (int l = 0; l < Q4PM_K_BLK; ++l) {
              const int xo = PM_XB_OFF + (l << 3);
              const bfloat128 w_nxt =
                  v_bf16_ld_tnsr_b(wc, w_up_t, SW_L0CS, w_cur, (bool)(l < Q4PM_K_BLK - 1), 0);
              wc[1] += 1;
              a0 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 0], a0);
              a1 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 1], a1);
              a2 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 2], a2);
              a3 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 3], a3);
              a4 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 4], a4);
              a5 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 5], a5);
              a6 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 6], a6);
              a7 = v_bf16_mac_acc32_b(w_cur, (bfloat128)g_pm_vlm[xo + 7], a7);
              w_cur = w_nxt;
            }
          }

          // Pairwise tree combine:
          //   ch==0 -> save to PM_PAIR_OFF
          //   ch==1 -> h0 = pair(0) + chunk(1)
          //   ch==2 -> save to PM_PAIR_OFF
          //   ch==3 -> final = h0 + (pair(2) + chunk(3))
          if ((ch & 1) == 0) {
            g_pm_vlm[PM_PAIR_OFF + 0]  = a0.v1; g_pm_vlm[PM_PAIR_OFF + 1]  = a0.v2;
            g_pm_vlm[PM_PAIR_OFF + 2]  = a1.v1; g_pm_vlm[PM_PAIR_OFF + 3]  = a1.v2;
            g_pm_vlm[PM_PAIR_OFF + 4]  = a2.v1; g_pm_vlm[PM_PAIR_OFF + 5]  = a2.v2;
            g_pm_vlm[PM_PAIR_OFF + 6]  = a3.v1; g_pm_vlm[PM_PAIR_OFF + 7]  = a3.v2;
            g_pm_vlm[PM_PAIR_OFF + 8]  = a4.v1; g_pm_vlm[PM_PAIR_OFF + 9]  = a4.v2;
            g_pm_vlm[PM_PAIR_OFF + 10] = a5.v1; g_pm_vlm[PM_PAIR_OFF + 11] = a5.v2;
            g_pm_vlm[PM_PAIR_OFF + 12] = a6.v1; g_pm_vlm[PM_PAIR_OFF + 13] = a6.v2;
            g_pm_vlm[PM_PAIR_OFF + 14] = a7.v1; g_pm_vlm[PM_PAIR_OFF + 15] = a7.v2;
          } else {
            a0.v1 = g_pm_vlm[PM_PAIR_OFF + 0]  + a0.v1; a0.v2 = g_pm_vlm[PM_PAIR_OFF + 1]  + a0.v2;
            a1.v1 = g_pm_vlm[PM_PAIR_OFF + 2]  + a1.v1; a1.v2 = g_pm_vlm[PM_PAIR_OFF + 3]  + a1.v2;
            a2.v1 = g_pm_vlm[PM_PAIR_OFF + 4]  + a2.v1; a2.v2 = g_pm_vlm[PM_PAIR_OFF + 5]  + a2.v2;
            a3.v1 = g_pm_vlm[PM_PAIR_OFF + 6]  + a3.v1; a3.v2 = g_pm_vlm[PM_PAIR_OFF + 7]  + a3.v2;
            a4.v1 = g_pm_vlm[PM_PAIR_OFF + 8]  + a4.v1; a4.v2 = g_pm_vlm[PM_PAIR_OFF + 9]  + a4.v2;
            a5.v1 = g_pm_vlm[PM_PAIR_OFF + 10] + a5.v1; a5.v2 = g_pm_vlm[PM_PAIR_OFF + 11] + a5.v2;
            a6.v1 = g_pm_vlm[PM_PAIR_OFF + 12] + a6.v1; a6.v2 = g_pm_vlm[PM_PAIR_OFF + 13] + a6.v2;
            a7.v1 = g_pm_vlm[PM_PAIR_OFF + 14] + a7.v1; a7.v2 = g_pm_vlm[PM_PAIR_OFF + 15] + a7.v2;
            if (ch == 1) {
              h0_0 = a0; h0_1 = a1; h0_2 = a2; h0_3 = a3;
              h0_4 = a4; h0_5 = a5; h0_6 = a6; h0_7 = a7;
            } else {
              h0_0.v1 += a0.v1; h0_0.v2 += a0.v2;
              h0_1.v1 += a1.v1; h0_1.v2 += a1.v2;
              h0_2.v1 += a2.v1; h0_2.v2 += a2.v2;
              h0_3.v1 += a3.v1; h0_3.v2 += a3.v2;
              h0_4.v1 += a4.v1; h0_4.v2 += a4.v2;
              h0_5.v1 += a5.v1; h0_5.v2 += a5.v2;
              h0_6.v1 += a6.v1; h0_6.v2 += a6.v2;
              h0_7.v1 += a7.v1; h0_7.v2 += a7.v2;
            }
          }
        }
        g_pm_vlm[ao + 0]  = h0_0.v1; g_pm_vlm[ao + 1]  = h0_0.v2;
        g_pm_vlm[ao + 2]  = h0_1.v1; g_pm_vlm[ao + 3]  = h0_1.v2;
        g_pm_vlm[ao + 4]  = h0_2.v1; g_pm_vlm[ao + 5]  = h0_2.v2;
        g_pm_vlm[ao + 6]  = h0_3.v1; g_pm_vlm[ao + 7]  = h0_3.v2;
        g_pm_vlm[ao + 8]  = h0_4.v1; g_pm_vlm[ao + 9]  = h0_4.v2;
        g_pm_vlm[ao + 10] = h0_5.v1; g_pm_vlm[ao + 11] = h0_5.v2;
        g_pm_vlm[ao + 12] = h0_6.v1; g_pm_vlm[ao + 13] = h0_6.v2;
        g_pm_vlm[ao + 14] = h0_7.v1; g_pm_vlm[ao + 15] = h0_7.v2;
      }

      // Stage 3: Shared hc_gmean epilogue using `tpc_sigmoid_f32_safe`.
      #pragma clang loop unroll(disable)
      for (int ri = 0; ri < rcnt; ++ri) {
        const int r = rb + ri;
        float64 out_v1 = zf, out_v2 = zf;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
          const int ao = PM_ACC_OFF + (s << 4) + (ri << 1);
          const float128 as = {g_pm_vlm[ao], g_pm_vlm[ao + 1]};
          const bfloat128 ubf = convert_float128_to_bfloat128(as, SW_RHNE);
          const float128 uf = v_convert_bf16_to_f32_all_b(ubf);
          const float128 hnf = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){col + s * H, r, 0, 0, 0}, h_norm, SW_L0CS));
          out_v1 = v_f32_mac_b(tpc_sigmoid_f32_safe(uf.v1), hnf.v1, out_v1, 0);
          out_v2 = v_f32_mac_b(tpc_sigmoid_f32_safe(uf.v2), hnf.v2, out_v2, 0);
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
