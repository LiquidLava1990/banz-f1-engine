// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 32 KiB .text) Gaudi 2 TPC-C Helper Kernel
// for Parallel Chunked WY Blockwise GDN (scalar per-head decay, asymmetric GQA)
// and KDA (per-K-channel decay, safe-gate & softplus) Prefill.
//
// Chunk sizes: C in {16, 64}, head dims K == 128, V == 128.
// VLM footprint: 144 * 256 B = 36 KiB static VLM (requires small_vlm = 0 -> 80 KiB Large-VLM).
//   - GDN prep keeps G[0..63] & beta[0..63] 100% resident in 1-cycle VLM (zero HBM roundtrips,
//     zero intra-kernel scalar/vector cache coherency hazards!).
//   - Mask+inv runs tail-free 2-accumulator unrolled-by-2 FP32 unit lower-tri inverse in VLM.
//
// Modes (SRF 0 = mode):
//   0 = wy_prep_gdn: L2-norm q/k (eps=1e-6, q*=q_scale), optional softplus/sigmoid gating,
//       inclusive chunk cumsum G[i], pad tail (t >= seq_end) with exact identity tokens.
//       t0=q, t1=k, t2=v, t3=a_g(FP32[HV,T]), t4=b_beta(FP32[HV,T]), t5=A_log, t6=dt_bias,
//       t7=q_norm, t8=k_norm, t9=q_g, t10=k_bg, t11=v_b, t12=k_end,
//       t13=g_cum(FP32[C+1,B_ch], index C holds pre-exponentiated exp(G_end)),
//       t14=beta_buf(FP32[C,B_ch]). Grid: dim0=HV, dim1=N_c.
//   1 = wy_mask_inv: Applies GDN exp(G[i]-G[j]) & beta[i] when is_kda==0 (for KDA, raw
//       pivoted MME outputs already carry decay & beta), integer-lane causal mask (inclusive
//       A_qk, strict lower A_kk, sanitizing any upper-tri Inf/NaN), and unless (flags&1)
//       runs exact FP32 unit lower-triangular inverse T_inv = (I + A_kk)^-1 in VLM.
//       t0=kk_in(BF16), t1=qk_in(BF16), t2=g_cum, t3=beta_buf, t4=a_qk_out, t5=t_inv_or_a_kk.
//       p0=HV, p1=H, p2=n_chunks, p3=is_kda. flags&1=skip_inv. Grid: dim0=N_c*HV.
//   2 = wy_prep_kda: Per-K decay KDA prep (safe-gate lower_bound < 0 or softplus >= 0, or raw).
//       When (flags&2) && C==16 (midpoint pivot m = G[7, d]; |G[i]-m| <= 40 for lower_bound=-5):
//         t7=q_mid, t8=k_mid_l, t9=q_g, t10=k_bg, t11=v_b, t12=k_end, t13=k_mid_r, t14=decay_end.
//       When (flags&2)==0 (raw C=16 or C=64, pairs with kda_prefill_causal_bf16.o):
//         t7=q_norm, t8=k_norm, t9=q_g, t10=k_bg, t11=v_b, t12=k_end, t13=g_cum(FP32[128,C,B_ch]),
//         t14=decay_end(FP32[128,2*B_ch]). Grid: dim0=HV, dim1=N_c.
//   3 = wy_state_init: Copy/zero ssm_in[slot] -> H_f32 + H_bf16.
//       t0=src, t3=dst_f32, t4=dst_bf16. p0=HV, p1=slot, p2=has_init. Grid: dim0=128, dim1=HV.
//   4 = wy_sub_bf16: Delta = U - WH over BF16 [128, rows]. t0=U, t1=WH, t2=Delta. p0=rows. Grid: dim0=rows.
//   5 = wy_state_update: H_f32_out[slot_out] = H_f32_in * decay_end + dH (FP32),
//       optional H_bf16_out (unless flags&1). t0=H_in, t1=dH, t2=decay_src, t3=H_out, t4=H_bf16.
//       p0=HV, p1=chunk_c, p2=is_kda, p3=slot_out. Grid: dim0=128, dim1=HV.
//   6 = wy_out_add_scatter: out[start+c*C+i, hv, :] = bf16(O_inter + O_intra) for t < seq_end.
//       t0=O_inter, t1=O_intra, t2=out. p0=HV, p1=start, p2=seq_end, p3=n_chunks. Grid: dim0=HV, dim1=N_c.
//
// Hardware hygiene: .text < 32,768 B, .rodata == 0, meta4 == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 SW_LANE_*, explicit 0 offsets on *_partial, 0 inner-loop spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_wy_prefill_ops_bf16.c -o banz_wy_prefill_ops_bf16.o

#include "../common/tpc_math_safe.h"

#define WY_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define WY_SW_G0                                                                               \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define WY_SW_G1                                                                               \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 36 KiB static per-TPC VLM (80 KiB unlocked Large-VLM when small_vlm = 0):
//   0..63   : GDN G[0..63] broadcast | KDA C=16 G[0..15] (2 vecs/tok) | Mode 1 U[0..C-1]
//   64..127 : GDN beta[0..63] broadcast | KDA C=16 beta[0..15]
//   128..139: Rolled exp batch scratch [0..9] + ge0/ge1 at [10..11]
static __local__ float64 g_wy_vlm[144];

static inline float64 wy_bcast_dg_var(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 lo = v_f32_sel_eq_i32_b((int64)dg, 0, d0, d1);
  const float64 hi = v_f32_sel_eq_i32_b((int64)dg, 2, d2, d3);
  return v_f32_sel_less_i32_b((int64)dg, 2, lo, hi);
}

static inline float64 wy_exp_core(float64 x) {
  const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.33654022f), 88.37626266f);
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  const float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r2 * r2, q0, q1, 0);
  return v_f32_sel_less_f32_b(
      x, -87.33654022f, (float64)0.0f, (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23)));
}

static inline void wy_st_bf128(tensor t, int5 pos, float64 v0, float64 v1) {
  v_bf16_st_tnsr(pos, t, convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE), 0);
}

void main(tensor t0,  tensor t1,  tensor t2,  tensor t3,  tensor t4,
          tensor t5,  tensor t6,  tensor t7,  tensor t8,  tensor t9,
          tensor t10, tensor t11, tensor t12, tensor t13, tensor t14,
          int mode, int C, int p0, int p1, int p2, int p3, int flags,
          float f0, float f1) {
  const uint64 lid = read_lane_id_4b_b();
  const int64 col = (int64)lid;
  const uint64 g8 = lid & 7u;
  const float64 zf = (float64)0.0f;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if ((int)(mode == 0) + (int)(mode == 2)) {
    const int is_kda = (mode == 2) ? 1 : 0;
    const int H = (int)get_dim_size(t0, 1);
    const int HV = (int)get_dim_size(t2, 1);
    const int start = p0, seq_end = p1, n_chunks = p2, fuse_gating = p3;
    const int gqa = (H > 0) ? (HV / H) : 1;
    const int bad = (int)(C != 16) * (int)(C != 64) + (int)(H <= 0) + (int)(HV <= 0) +
                    (int)(gqa * H != HV) + (int)(seq_end > (int)get_dim_size(t0, 2));
    if (bad != 0) return;
    const int is_safe = is_kda * (int)(f1 < 0.0f);
    const int mid_mode = is_kda * ((flags >> 1) & 1) * (int)(C == 16);
    const int hv_end = s_i32_min(end[0], HV);
    const int c_end = s_i32_min(end[1], n_chunks);
    const int b_ch_tot = n_chunks * HV;
    const char c_m1 = (char)(C - 1);

    #pragma clang loop unroll(disable)
    for (int c = beg[1]; c < c_end; ++c) {
      const int tok0 = start + c * C;
      #pragma clang loop unroll(disable)
      for (int hv = beg[0]; hv < hv_end; ++hv) {
        const int h_qk = hv / gqa;
        const int write_qk = is_kda + (int)(hv == h_qk * gqa);
        const int ch = c * HV + hv;
        const int ch_qk = (is_kda != 0) ? ch : (c * H + h_qk);

        float64 exp_a_v = zf, dtb0 = zf, dtb1 = zf;
        if (fuse_gating != 0) {
          exp_a_v = v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, t5));
          if (is_kda != 0) {
            dtb0 = v_f32_ld_tnsr_b((int5){0,  hv, 0, 0, 0}, t6, SW_L0CS);
            dtb1 = v_f32_ld_tnsr_b((int5){64, hv, 0, 0, 0}, t6, SW_L0CS);
          } else {
            dtb0 = v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, t6));
          }
        }

        // Pass 1: inclusive chunk cumsum G[i] & beta[i] cached in 1-cycle VLM (ZERO HBM roundtrips!).
        // Also packs GDN G[0..C-1] & beta[0..C-1] into 2 single vector HBM stores instead of 128 partials.
        float64 ga0 = zf, ga1 = zf, pk_g = zf, pk_b = zf;
        #pragma clang loop unroll(disable)
        for (int i = 0; i < C; ++i) {
          const int t = tok0 + i;
          float64 bv = zf;
          if ((t < seq_end) || ((i == 0) && (fuse_gating != 0))) {
            const int valid_t = (t < seq_end) ? 1 : 0;
            const float64 raw_b = (valid_t != 0) ? v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, t4)) : zf;
            float128 fa = {zf, zf};
            if (valid_t != 0) {
              if (is_kda != 0) {
                fa = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, t3, SW_L0CS), SW_LINEAR);
              } else {
                fa.v1 = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, t3));
              }
            }
            float64 g0 = fa.v1, g1 = fa.v2;
            bv = raw_b;
            if (fuse_gating != 0) {
              const int st0 = (i == 0) ? -1 : 0;
              const int n_st = (valid_t != 0) ? ((is_kda != 0) ? 3 : 2) : 0;
              #pragma clang loop unroll(disable)
              for (int st = st0; st < n_st; ++st) {
                const int is_al = (st < 0) ? 1 : 0;
                const int do_sig = (int)(st == 0) + is_safe;
                const float64 xh = (st == 2) ? (fa.v2 + dtb1) : (fa.v1 + dtb0);
                const float64 zg = (is_safe != 0) ? (exp_a_v * xh) : xh;
                const float64 z = (st == 0) ? raw_b : zg;
                const uint64 zabs = (uint64)z & 0x7FFFFFFFu;
                const float64 e = wy_exp_core((is_al != 0) ? exp_a_v : -(float64)zabs);
                if (is_al != 0) { exp_a_v = e; continue; }
                const float64 den = ((do_sig != 0) ? 1.0f : 2.0f) + e;
                float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
                inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
                inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
                inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
                const float64 sig = v_f32_sel_geq_f32_b(z, 0.0f, inv, e * inv);
                const float64 r_sig = (st == 0) ? sig : ((float64)f1 * sig);
                const float64 s = e * inv, s2 = s * s;
                float64 poly = v_f32_mac_b(1.0f / 11.0f, s2, 1.0f / 9.0f, 0);
                poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
                poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
                poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
                poly = v_f32_mac_b(poly, s2, 1.0f, 0);
                const float64 sp = v_f32_sel_grt_f32_b(z, 20.0f, z, v_f32_max_b(z, 0.0f) + 2.0f * s * poly);
                const float64 res = (do_sig != 0) ? r_sig : ((-exp_a_v) * sp);
                bv = (st == 0) ? res : bv;
                g0 = (st == 1) ? res : g0;
                g1 = (st == 2) ? res : g1;
              }
            }
            if (valid_t != 0) { ga0 = ga0 + g0; ga1 = ga1 + g1; }
          }
          if (is_kda == 0) {
            g_wy_vlm[i]      = ga0;
            g_wy_vlm[64 + i] = bv;
            pk_g = v_f32_sel_eq_i32_b(col, i, ga0, pk_g);
            pk_b = v_f32_sel_eq_i32_b(col, i, bv,  pk_b);
          } else if (mid_mode != 0) {
            g_wy_vlm[i * 2]     = ga0;
            g_wy_vlm[i * 2 + 1] = ga1;
            g_wy_vlm[64 + i]    = bv;
          } else {
            v_f32_st_tnsr((int5){0,  i, ch, 0, 0}, t13, ga0, 0);
            v_f32_st_tnsr((int5){64, i, ch, 0, 0}, t13, ga1, 0);
            v_f32_st_tnsr_partial((int5){i, b_ch_tot + ch, 0, 0, 0}, t14, bv, 0, 0, 0);
          }
        }
        if (is_kda == 0) {
          v_f32_st_tnsr_partial((int5){0, ch, 0, 0, 0}, t13, pk_g, c_m1, 0, 0);
          v_f32_st_tnsr_partial((int5){0, ch, 0, 0, 0}, t14, pk_b, c_m1, 0, 0);
        }
        g_wy_vlm[138] = ga0;
        g_wy_vlm[139] = ga1;

        // Pass 2: L2-norm q/k + single rolled exp() reading G & beta from 1-cycle VLM!
        #pragma clang loop unroll(disable)
        for (int i = 0; i < C; ++i) {
          const int t = tok0 + i;
          float64 q0 = zf, q1 = zf, k0 = zf, k1 = zf, bv = zf;
          float64 eg0 = zf, ee0 = zf, eg1 = zf, ee1 = zf;
          float128 vf = {zf, zf};
          if (t < seq_end) {
            #pragma clang loop unroll(disable)
            for (int w = 0; w < 2; ++w) {
              const float128 fx = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, (w == 0) ? t0 : t1, SW_L0CS), SW_LINEAR);
              float64 ss = fx.v1 * fx.v1 + fx.v2 * fx.v2;
              ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
              ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
              ss = ss + v_f32_mov_group_b(ss, 0xFFFFFFFFu, WY_SWAP_GRP, 0);
              ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u), 0, 0);
              ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u), 0, 0);
              ss = ss + v_f32_shuffle_b(ss, (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u), 0, 0);
              const float64 sx = ss + 1e-6f;
              float64 yr = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
              const float64 hx = 0.5f * sx;
              yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
              yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
              yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
              yr = yr * v_f32_mac_b(-hx * yr, yr, 1.5f, 0);
              const float64 mul = yr * ((w == 0) ? f0 : 1.0f);
              if (w == 0) { q0 = fx.v1 * mul; q1 = fx.v2 * mul; }
              else        { k0 = fx.v1 * mul; k1 = fx.v2 * mul; }
            }
            vf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, t2, SW_L0CS), SW_LINEAR);

            float64 gi0, gi1;
            if (is_kda == 0) {
              gi0 = g_wy_vlm[i];
              gi1 = gi0;
              bv  = g_wy_vlm[64 + i];
            } else if (mid_mode != 0) {
              gi0 = g_wy_vlm[i * 2];
              gi1 = g_wy_vlm[i * 2 + 1];
              bv  = g_wy_vlm[64 + i];
            } else {
              gi0 = v_f32_ld_tnsr_b((int5){0,  i, ch, 0, 0}, t13, SW_L0CS);
              gi1 = v_f32_ld_tnsr_b((int5){64, i, ch, 0, 0}, t13, SW_L0CS);
              bv  = v_f32_ld_g(gen_addr((int5){i, b_ch_tot + ch, 0, 0, 0}, t14));
            }
            const float64 ge0 = g_wy_vlm[138], ge1 = g_wy_vlm[139];
            const float64 m0  = g_wy_vlm[14],  m1v = g_wy_vlm[15];
            g_wy_vlm[128] = gi0;       g_wy_vlm[129] = ge0 - gi0;
            g_wy_vlm[130] = (is_kda == 0) ? ge0 : gi1;
            g_wy_vlm[131] = ge1 - gi1;
            g_wy_vlm[132] = gi0 - m0;  g_wy_vlm[133] = gi1 - m1v;
            g_wy_vlm[134] = m0 - gi0;  g_wy_vlm[135] = m1v - gi1;
            if (i == 0) { g_wy_vlm[136] = ge0; g_wy_vlm[137] = ge1; }
            const int nexp = (is_kda == 0) ? ((i == 0) ? 3 : 2)
                                           : ((i == 0) ? 10 : ((mid_mode != 0) ? 8 : 4));
            #pragma clang loop unroll(disable)
            for (int ei = 0; ei < nexp; ++ei) {
              g_wy_vlm[128 + ei] = wy_exp_core(g_wy_vlm[128 + ei]);
            }
            if (i == 0) {
              if (is_kda != 0) {
                v_f32_st_tnsr((int5){0,  ch, 0, 0, 0}, t14, g_wy_vlm[136], 0);
                v_f32_st_tnsr((int5){64, ch, 0, 0, 0}, t14, g_wy_vlm[137], 0);
              } else {
                v_f32_st_tnsr_partial((int5){C, ch, 0, 0, 0}, t13, g_wy_vlm[130], 0, 0, 0);
              }
            }
            eg0 = g_wy_vlm[128]; ee0 = g_wy_vlm[129];
            eg1 = (is_kda != 0) ? g_wy_vlm[130] : eg0;
            ee1 = (is_kda != 0) ? g_wy_vlm[131] : ee0;
          }
          wy_st_bf128(t9,  (int5){0, i, ch, 0, 0}, q0 * eg0,        q1 * eg1);
          wy_st_bf128(t10, (int5){0, i, ch, 0, 0}, k0 * (eg0 * bv), k1 * (eg1 * bv));
          wy_st_bf128(t11, (int5){0, i, ch, 0, 0}, vf.v1 * bv,      vf.v2 * bv);
          wy_st_bf128(t12, (int5){0, i, ch, 0, 0}, k0 * ee0,        k1 * ee1);
          if (write_qk != 0) {
            const float64 mq0 = (mid_mode != 0) ? (q0 * g_wy_vlm[132]) : q0;
            const float64 mq1 = (mid_mode != 0) ? (q1 * g_wy_vlm[133]) : q1;
            const float64 mk0 = (mid_mode != 0) ? (k0 * (g_wy_vlm[132] * bv)) : k0;
            const float64 mk1 = (mid_mode != 0) ? (k1 * (g_wy_vlm[133] * bv)) : k1;
            wy_st_bf128(t7, (int5){0, i, ch_qk, 0, 0}, mq0, mq1);
            wy_st_bf128(t8, (int5){0, i, ch_qk, 0, 0}, mk0, mk1);
          }
          if (mid_mode != 0) {
            wy_st_bf128(t13, (int5){0, i, ch, 0, 0}, k0 * g_wy_vlm[134], k1 * g_wy_vlm[135]);
          }
        }
      }
    }
    return;
  }

  if (mode == 1) {
    const int HV = p0, H = p1, n_chunks = p2, is_kda = p3;
    const int gqa = (H > 0) ? (HV / H) : 1;
    if ((int)(C != 16) * (int)(C != 64) + (int)(HV <= 0) + (int)(H <= 0) + (int)(gqa * H != HV)) return;
    const int skip_inv = flags & 1;
    const char c_m1 = (char)(C - 1);
    const int ch_end = s_i32_min(end[0], n_chunks * HV);
    const float64 one_f = (float64)1.0f;

    #pragma clang loop unroll(disable)
    for (int ch = beg[0]; ch < ch_end; ++ch) {
      const int c = ch / HV;
      const int hv = ch - c * HV;
      const int ch_in = (is_kda != 0) ? ch : (c * H + (hv / gqa));
      const float64 g_vec = (is_kda == 0)
                                ? v_f32_ld_tnsr_partial_b((int5){0, ch, 0, 0, 0}, t2, c_m1, 0, 0)
                                : zf;
      #pragma clang loop unroll(disable)
      for (int z = 0; z < C; ++z) g_wy_vlm[z] = zf;

      #pragma clang loop unroll(disable)
      for (int i = 0; i < C; ++i) {
        float64 qk_r = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, i, ch_in, 0, 0}, t1, c_m1, 0, SW_L0CS), SW_LINEAR).v1;
        float64 kk_r = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, i, ch_in, 0, 0}, t0, c_m1, 0, SW_L0CS), SW_LINEAR).v1;
        if (is_kda == 0) {
          const float gi = s_f32_ld_g(gen_addr((int5){i, ch, 0, 0, 0}, t2));
          const float bi = s_f32_ld_g(gen_addr((int5){i, ch, 0, 0, 0}, t3));
          const float64 dec = wy_exp_core(v_f32_sel_less_i32_b(col, i + 1, (float64)gi - g_vec, zf));
          qk_r = qk_r * dec;
          kk_r = kk_r * (dec * bi);
        }
        const float64 qk_m = v_f32_sel_less_i32_b(col, i + 1, qk_r, zf);
        const float64 ai   = v_f32_sel_less_i32_b(col, i,     kk_r, zf);
        v_bf16_st_tnsr_partial((int5){0, i, ch, 0, 0}, t4,
            convert_float128_to_bfloat128((float128){qk_m, zf}, SW_LINEAR | SW_RHNE), c_m1, 0, 0);

        float64 out_v = ai;
        if (skip_inv == 0) {
          // Tail-free 2-accumulator unrolled-by-4 unit lower-triangular inverse (4x fewer branch stalls!).
          float64 u0 = v_f32_sel_eq_u32_b(lid, (unsigned int)i, one_f, zf);
          float64 u1 = zf;
          #pragma clang loop unroll(disable)
          for (int kg = 0; kg < i; kg += 8) {
            const float64 ai_dg = wy_bcast_dg_var(ai, kg >> 4);
            const float64 g0v = v_f32_mov_group_b(ai_dg, 0xFFFFFFFFu, WY_SW_G0, ai_dg);
            const float64 g1v = v_f32_mov_group_b(ai_dg, 0xFFFFFFFFu, WY_SW_G1, ai_dg);
            const float64 ag = v_f32_sel_eq_i32_b((int64)((kg >> 3) & 1), 0, g0v, g1v);
            #pragma clang loop unroll(disable)
            for (int m = 0; m < 8; m += 4) {
              const unsigned int mb = 0x80u | (unsigned int)m;
              const float64 a0 = v_f32_shuffle_b(ag, (uchar256)((mb + 0u) * 0x01010101u), 0, 0);
              const float64 a1 = v_f32_shuffle_b(ag, (uchar256)((mb + 1u) * 0x01010101u), 0, 0);
              const float64 a2 = v_f32_shuffle_b(ag, (uchar256)((mb + 2u) * 0x01010101u), 0, 0);
              const float64 a3 = v_f32_shuffle_b(ag, (uchar256)((mb + 3u) * 0x01010101u), 0, 0);
              u0 = v_f32_mac_b(a0, g_wy_vlm[kg + m + 0], u0, SW_NEG);
              u1 = v_f32_mac_b(a1, g_wy_vlm[kg + m + 1], u1, SW_NEG);
              u0 = v_f32_mac_b(a2, g_wy_vlm[kg + m + 2], u0, SW_NEG);
              u1 = v_f32_mac_b(a3, g_wy_vlm[kg + m + 3], u1, SW_NEG);
            }
          }
          const float64 ui = u0 + u1;
          g_wy_vlm[i] = ui;
          out_v = ui;
        }
        v_bf16_st_tnsr_partial((int5){0, i, ch, 0, 0}, t5,
            convert_float128_to_bfloat128((float128){out_v, zf}, SW_LINEAR | SW_RHNE), c_m1, 0, 0);
      }
    }
    return;
  }

  if ((int)(mode == 3) + (int)(mode == 5)) {
    const int HV = p0;
    const int r_end = s_i32_min(end[0], 128);
    const int hv_end = s_i32_min(end[1], HV);
    const int in_slot  = (mode == 3) ? p1 : 0;
    const int out_slot = (mode == 3) ? 0 : p3;
    const int load_in  = (int)(mode == 5) + (int)(p2 != 0);
    const int write_bf = ((flags & 1) == 0);
    #pragma clang loop unroll(disable)
    for (int hv = beg[1]; hv < hv_end; ++hv) {
      float64 d0 = (float64)1.0f, d1 = (float64)1.0f;
      if (mode == 5) {
        const int ch = p1 * HV + hv;
        if (p2 != 0) {
          d0 = v_f32_ld_tnsr_b((int5){0,  ch, 0, 0, 0}, t2, SW_L0CS);
          d1 = v_f32_ld_tnsr_b((int5){64, ch, 0, 0, 0}, t2, SW_L0CS);
        } else {
          d0 = v_f32_ld_g(gen_addr((int5){C, ch, 0, 0, 0}, t2));
          d1 = d0;
        }
      }
      #pragma clang loop unroll(disable)
      for (int vr = beg[0]; vr < r_end; ++vr) {
        float64 n0 = zf, n1 = zf;
        if (load_in != 0) {
          n0 = v_f32_ld_tnsr_b((int5){0,  vr, hv, in_slot, 0}, t0, SW_L0CS);
          n1 = v_f32_ld_tnsr_b((int5){64, vr, hv, in_slot, 0}, t0, SW_L0CS);
        }
        if (mode == 5) {
          const float64 u0 = v_f32_ld_tnsr_b((int5){0,  vr, hv, 0, 0}, t1, SW_L0CS);
          const float64 u1 = v_f32_ld_tnsr_b((int5){64, vr, hv, 0, 0}, t1, SW_L0CS);
          n0 = v_f32_mac_b(n0, d0, u0, 0);
          n1 = v_f32_mac_b(n1, d1, u1, 0);
        }
        v_f32_st_tnsr((int5){0,  vr, hv, out_slot, 0}, t3, n0, 0);
        v_f32_st_tnsr((int5){64, vr, hv, out_slot, 0}, t3, n1, 0);
        if (write_bf != 0) wy_st_bf128(t4, (int5){0, vr, hv, 0, 0}, n0, n1);
      }
    }
    return;
  }

  if ((int)(mode == 4) + (int)(mode == 6)) {
    const int is_add = (mode == 6) ? 1 : 0;
    const float sgn = (is_add != 0) ? 1.0f : -1.0f;
    const int d0_end = (is_add != 0) ? s_i32_min(end[0], p0)
                                     : s_i32_min(end[0], s_i32_min(p0, (int)get_dim_size(t2, 1)));
    const int d1_beg = (is_add != 0) ? beg[1] : 0;
    const int d1_end = (is_add != 0) ? s_i32_min(end[1], p3) : 1;
    const int seq_lim = (is_add != 0) ? s_i32_min(p2, (int)get_dim_size(t2, 2)) : 1;
    #pragma clang loop unroll(disable)
    for (int c = d1_beg; c < d1_end; ++c) {
      const int tok0 = p1 + c * C;
      const int i_end = (is_add != 0) ? s_i32_min(C, seq_lim - tok0) : 1;
      #pragma clang loop unroll(disable)
      for (int x = beg[0]; x < d0_end; ++x) {
        const int ch = c * p0 + x;
        #pragma clang loop unroll(disable)
        for (int i = 0; i < i_end; ++i) {
          const int5 sp = (is_add != 0) ? (int5){0, i, ch, 0, 0} : (int5){0, x, 0, 0, 0};
          const int5 dp = (is_add != 0) ? (int5){0, x, tok0 + i, 0, 0} : (int5){0, x, 0, 0, 0};
          const float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(sp, t0, SW_L0CS), SW_LINEAR);
          const float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(sp, t1, SW_L0CS), SW_LINEAR);
          wy_st_bf128(t2, dp, v_f32_mac_b(b.v1, sgn, a.v1, 0), v_f32_mac_b(b.v2, sgn, a.v2, 0));
        }
      }
    }
  }
}
