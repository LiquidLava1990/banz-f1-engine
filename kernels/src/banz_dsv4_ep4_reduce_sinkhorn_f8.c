// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused EP4 MoE Down Reduce + Shared Expert Epilogue + 4-Stream mHC Sinkhorn
// (`kernels/src/banz_dsv4_ep4_reduce_sinkhorn_f8.c`).
//
// Eliminates the standalone 1-TPC `mhc_sinkhorn_f32` launch + cold I-cache swap on every FFN
// layer (40x/step) by running exact 4-stream Sinkhorn (`pre_mix_va`, `ffn_hc_post`, `ffn_hc_comb`)
// on workgroup 0 alongside the 24-TPC EP4 MoE rescaled reduce + shared expert epilogue.
//
// Tensors (16 tensors == exact Gaudi 2 TPC max, dim 0 fastest):
//   0  t_y_w2         BF16 [H=5120, M_cap, k_sram]  linear MME w2 output
//   1  t_cscale_w2    F32  [H=5120, E_local]        linear FP32 per-channel scales (`cs2`)
//   2  t_exp_as       F32  [64, k_sram] or [64, M_cap, k_sram]  SwiGLU FP8 row scales
//   3  t_tok_em       I32  [64, J=6, R]             (e << 8) | m for valid local hits, < 0 otherwise
//   4  t_exp_meta     I32  [64, 2]                  row 0: local expert id l_e for slot e
//   5  t_y_out        BF16 [H=5120, R]              destination BF16 (e.g. comm_tx_va)
//   6  t_se_out_hbm   BF16 [H=5120, R]              optional shared_down output (untouched if !(flags&1))
//   7  t_se_hs_hbm    F32  [R] or [64, R]           optional shared_down row scale (untouched if !(flags&2))
//   8  t_sh_col_scale F32  [H=5120]                 optional shared_down col scale (untouched if !(flags&2))
//   9  mixes_t        F32  [R, 24]                  mHC raw mixes from hc_proj_bf16 (untouched if !(flags&16))
//  10  ms             F32  [R]                      4-stream mean square
//  11  scale          F32  [3]                      Sinkhorn (pre_scale, post_scale, res_scale)
//  12  base           F32  [24]                     Sinkhorn (pre_bias[4], post_bias[4], res_bias[16])
//  13  pre_t          F32  [R, 4]                   Output pre_mix_va (next layer attn pre)
//  14  post_t         F32  [R, 4]                   Output ffn_hc_post
//  15  comb_t         F32  [R, 16]                  Output ffn_hc_comb
//
// SRFs (7 scalar arguments):
//   0  g_shift         int    slices per token = 1 << g_shift (default 2 -> grid {R << 2, 1, 1})
//   1  flags           int    bit 0: add_shared, bit 1: sh_rescale, bit 2: bf16_round_each,
//                             bit 3: accum_out, bit 4 (16): do_sinkhorn
//   2  rms_eps         float  Sinkhorn rsqrt epsilon
//   3  hc_pre_eps      float  Sinkhorn pre floor epsilon
//   4  hc_sinkhorn_eps float  Sinkhorn row/col norm denominator epsilon
//   5  post_mult       float  Sinkhorn post multiplier (2.0f)
//   6  sinkhorn_iters  int    Sinkhorn iteration count (20)
//
// Hardware Hygiene:
//   - `.text < 40 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 5 KiB VLM
//     (`small_vlm = 1` safe), 0 spills, 0 `st_g`, NEVER `SW_L0CS` on stores.

#pragma clang fp contract(off)

#include "banz_dsv4_sinkhorn_inline.h"

#define EP4RS_MAX_TOPK 8

// 5 KiB static VLM for Sinkhorn 4x4 matrix (small_vlm = 1 safe).
static __local__ float64 g_ep4rs_c[16];
static __local__ float64 g_ep4rs_rm[4];

static inline int ep4rs_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline int ep4rs_ld_i32_3d(tensor t, int d0, int d1, int d2) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, d2, 0, 0}, t));
}

static inline float ep4rs_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float ep4rs_ld_f32_3d(tensor t, int d0, int d1, int d2) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, d2, 0, 0}, t));
}

static inline float128 ep4rs_rescale_bf16_round(bfloat128 raw, float64 cs0, float64 cs1, float64 rs) {
  const float128 f  = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const bfloat128 b = convert_float128_to_bfloat128(
      (float128){(f.v1 * cs0) * rs, (f.v2 * cs1) * rs}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR);
}

static inline void ep4rs_store_128(tensor t_y_out, tensor t_se_out_hbm, tensor t_sh_col_scale,
                                   int c, int t, float64 a0, float64 a1,
                                   int add_shared, int sh_rescale, float64 sh_rs, int accum_out) {
  if (add_shared) {
    const bfloat128 sb = v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, t_se_out_hbm, SW_L0CS);
    const float128 sf  = convert_bfloat128_to_float128(sb, SW_LINEAR);
    if (sh_rescale) {
      const float64 sc0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, t_sh_col_scale, 0);
      const float64 sc1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t_sh_col_scale, 0);
      a0 = a0 + (sf.v1 * sc0) * sh_rs;
      a1 = a1 + (sf.v2 * sc1) * sh_rs;
    } else {
      a0 = a0 + sf.v1;
      a1 = a1 + sf.v2;
    }
  }
  if (accum_out) {
    const bfloat128 pb = v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, t_y_out, SW_L0CS);
    const float128 pf  = convert_bfloat128_to_float128(pb, SW_LINEAR);
    a0 = a0 + pf.v1;
    a1 = a1 + pf.v2;
  }
  v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, t_y_out,
                 convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE), 0);
}

void main(tensor t_y_w2, tensor t_cscale_w2, tensor t_exp_as, tensor t_tok_em,
          tensor t_exp_meta, tensor t_y_out, tensor t_se_out_hbm, tensor t_se_hs_hbm,
          tensor t_sh_col_scale, tensor mixes_t, tensor ms, tensor scale, tensor base,
          tensor pre_t, tensor post_t, tensor comb_t,
          int g_shift, int flags, float rms_eps, float hc_pre_eps,
          float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  if (st[0] >= en[0]) return;

  const int h_dim = get_dim_size(t_y_out, 0);
  const int rows  = get_dim_size(t_y_out, 1);
  const int ng    = h_dim >> 8;
  int jj          = get_dim_size(t_tok_em, 1);
  if (jj > EP4RS_MAX_TOPK) jj = EP4RS_MAX_TOPK;
  if (ng <= 0 || rows <= 0) return;

  // Workgroup 0 runs exact 4-stream Sinkhorn across all rows (zero cross-TPC cacheline sharing).
  if ((flags & 16) != 0 && st[0] == 0) {
    bsh_run_sinkhorn_all(mixes_t, ms, scale, base, pre_t, post_t, comb_t,
                         rows, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters,
                         g_ep4rs_c, g_ep4rs_rm);
  }

  const int g_sh   = (g_shift > 0 && g_shift < 8) ? g_shift : 0;
  const int n_gsl  = 1 << g_sh;
  const int g_mask = n_gsl - 1;
  const int g_blk  = (ng + n_gsl - 1) >> g_sh;

  const int add_shared      = flags & 1;
  const int sh_rescale      = (add_shared && ((flags >> 1) & 1)) ? 1 : 0;
  const int bf16_round_each = (flags >> 2) & 1;
  const int accum_out       = (flags >> 3) & 1;

  const int meta_lim = get_dim_size(t_exp_meta, 0);
  const int cs_multi = (get_dim_size(t_cscale_w2, 1) > 1) ? 1 : 0;
  const int as_is_3d = (get_dim_size(t_exp_as, 2) > 1) ? 1 : 0;
  const int sh_is_2d = (sh_rescale && get_dim_size(t_se_hs_hbm, 1) > 1) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int pp = st[0]; pp < en[0]; ++pp) {
    const int t = pp >> g_sh;
    if (t >= rows) continue;
    const int sl    = pp & g_mask;
    const int g_beg = sl * g_blk;
    const int g_end = s_i32_min(g_beg + g_blk, ng);
    if (g_beg >= g_end) continue;

    const int cb_beg = g_beg << 1;
    const int cb_end = g_end << 1;

    int   e_act[EP4RS_MAX_TOPK];
    int   le_act[EP4RS_MAX_TOPK];
    int   m_act[EP4RS_MAX_TOPK];
    float as_act[EP4RS_MAX_TOPK];
    int   n_act = 0;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < jj; ++j) {
      const int em = ep4rs_ld_i32_3d(t_tok_em, 0, j, t);
      if (em < 0) continue;
      const int e = em >> 8;
      const int m = em & 0xFF;
      if (e < 0 || e >= meta_lim) continue;
      const int le = ep4rs_ld_i32_2d(t_exp_meta, e, 0);
      if (le < 0) continue;
      e_act[n_act]  = e;
      le_act[n_act] = cs_multi ? le : 0;
      m_act[n_act]  = m;
      as_act[n_act] = as_is_3d ? ep4rs_ld_f32_3d(t_exp_as, 0, m, e)
                               : ep4rs_ld_f32_2d(t_exp_as, m, e);
      ++n_act;
    }

    float64 sh_rs = (float64)1.0f;
    if (sh_rescale) {
      const float s = sh_is_2d ? ep4rs_ld_f32_2d(t_se_hs_hbm, 0, t)
                               : ep4rs_ld_f32_2d(t_se_hs_hbm, t, 0);
      sh_rs = (float64)s;
    }

    if (n_act == 0) {
      const float64 zf = (float64)0.0f;
      if (!add_shared && accum_out) continue;
      #pragma clang loop unroll(disable)
      for (int cb = cb_beg; cb < cb_end; ++cb) {
        ep4rs_store_128(t_y_out, t_se_out_hbm, t_sh_col_scale,
                        cb << 7, t, zf, zf, add_shared, sh_rescale, sh_rs, accum_out);
      }
      continue;
    }

    const int c_init = cb_beg << 7;
    bfloat128 cur_y  = v_bf16_ld_tnsr_b((int5){c_init,      m_act[0], e_act[0], 0, 0}, t_y_w2, SW_L0CS);
    float64   cur_c0 = v_f32_ld_tnsr_b((int5){c_init,       le_act[0], 0, 0, 0}, t_cscale_w2, 0);
    float64   cur_c1 = v_f32_ld_tnsr_b((int5){c_init + 64,  le_act[0], 0, 0, 0}, t_cscale_w2, 0);

    #pragma clang loop unroll(disable)
    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int c = cb << 7;
      float64 acc0 = (float64)0.0f;
      float64 acc1 = (float64)0.0f;

      #pragma clang loop unroll(disable)
      for (int a = 0; a < n_act; ++a) {
        const bfloat128 y_now  = cur_y;
        const float64   c0_now = cur_c0;
        const float64   c1_now = cur_c1;

        const int has_next_a = (a + 1 < n_act);
        if (has_next_a || (cb + 1 < cb_end)) {
          const int na = has_next_a ? (a + 1) : 0;
          const int nc = has_next_a ? c : ((cb + 1) << 7);
          cur_y  = v_bf16_ld_tnsr_b((int5){nc,      m_act[na], e_act[na], 0, 0}, t_y_w2, SW_L0CS);
          cur_c0 = v_f32_ld_tnsr_b((int5){nc,       le_act[na], 0, 0, 0}, t_cscale_w2, 0);
          cur_c1 = v_f32_ld_tnsr_b((int5){nc + 64,  le_act[na], 0, 0, 0}, t_cscale_w2, 0);
        }

        const float64 asa = (float64)as_act[a];
        if (bf16_round_each) {
          const float128 term = ep4rs_rescale_bf16_round(y_now, c0_now, c1_now, asa);
          acc0 = acc0 + term.v1;
          acc1 = acc1 + term.v2;
        } else {
          const float128 f = convert_bfloat128_to_float128(y_now, SW_LINEAR);
          acc0 = v_f32_mac_b(f.v1, c0_now * asa, acc0, 0);
          acc1 = v_f32_mac_b(f.v2, c1_now * asa, acc1, 0);
        }
      }

      ep4rs_store_128(t_y_out, t_se_out_hbm, t_sh_col_scale,
                      c, t, acc0, acc1, add_shared, sh_rescale, sh_rs, accum_out);
    }
  }
}
