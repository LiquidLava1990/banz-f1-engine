// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave-3): LUT-Free Fused `op9_dn_scale_scatter + sh_gate_add + hc_post +
// next_hc_norm (+1 GemmaRMSNorm)` TPC Epilogue Kernel (`banz_qwen4_op9_epilogue_bf16.c`).
//
// Replaces 3 serial TPC launches per MoE layer under `kWaveMmeOp9`:
//   1. `banz_moe_dn_scale_scatter_bf16` (`40` ops)
//   2. `banz_qwen4_mega_post_f8_bf16` Mode 0 (`40` ops)
//   3. `banz_qwen4_mega_post_f8_bf16` Mode 1 (`39` ops)
// with ONE single 1-pass kernel (`40` ops, `-79` TPC ops & `-79` SOB barriers per step,
// eliminating 100% of intermediate `S.sub_out` and `S.mega_ss_part` SRAM round-trips!).
//
// Tensor ABI (14 tensors, <= 16 Gaudi 2 limit):
//   0:  dn_bkt      BF16  [H, m_tot]       raw MME DN output (streamed via SW_L0CS)
//   1:  w_scales    FP32  [H/128, >=1, E]  per_nblk128 C2 DN weight scales (kb=0)
//   2:  slot_exp    INT32 [m_tot]          per-row expert ID (`-1` = pad/skip)
//   3:  tok_slot    INT32 [K, B]           packed row index per (k, r) (unused if flags & 2)
//   4:  topk_w      FP32  [K, B]           router weights per (k, r)
//   5:  mid_sc      FP32  [m_tot]          per-row FP8 mid activation scale
//   6:  mixed       BF16  [H, B]           pre-MoE mixed input for shared gate dot
//   7:  sh_gate_w   BF16  [H, 1]           shared expert gate weight
//   8:  sh_out      BF16  [H, B]           shared expert down output
//   9:  h_in        BF16  [4H, B]          4-stream HC residual input
//   10: raw_inj     BF16  [4, B]           4-stream HC injection logits (supports strided dim1)
//   11: next_gamma  BF16  [4H]             next-layer grouped GemmaRMSNorm gamma (if flags & 1)
//   12: h_out       BF16  [4H, B]          4-stream HC residual output (may alias h_in)
//   13: h_norm_out  BF16  [4H, B]          next-layer normed output (if flags & 1; MUST NOT alias h_in/h_out)
//
// Scalar SRFs (7 SRFs):
//   0: H          int    hidden width (2048, positive multiple of 128, <= 4096)
//   1: K          int    top_k (8, 1..32)
//   2: flags      int    bit 0 (1): do_norm (emit h_norm_out)
//                        bit 1 (2): identity_slots (sl = r * K + k)
//   3: inj_scale  float  HC injection pre-sigmoid scale (0.25f)
//   4: eps        float  RMSNorm epsilon (1e-6f)
//   5: rout_scale float  global routed multiplier (1.0f)
//   6: w_off      float  RMSNorm gamma offset (1.0f for GemmaRMSNorm)
//
// Grid: `{4, B, 1}`, box: `{1, ceil(B / 6), 1}` -> saturates all 24 TPCs for B in {8, 12, 16}.
// Hardware hygiene: `.text < 32 KiB`, `.rodata == 0 B`, `.tpc_metadata[4] == 0x00` (0 SFU LUTs),
// 0 VRF spills, 0 `SW_L0CS` on stores, `small_vlm = 0` (8 KiB static VLM for `saved[32]`).

#include "tpc_math_safe.h"

#define OP9EPI_FLAG_DO_NORM  (1 << 0)
#define OP9EPI_FLAG_ID_SLOTS (1 << 1)
#define OP9EPI_MAX_K         32
#define OP9EPI_MAX_BLKS      32 // H <= 4096 -> 32 x 128 BF16 = 8 KiB VLM

static inline float64 op9epi_reduce_add_f32(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

void main(tensor dn_bkt,
          tensor w_scales,
          tensor slot_exp,
          tensor tok_slot,
          tensor topk_w,
          tensor mid_sc,
          tensor mixed,
          tensor sh_gate_w,
          tensor sh_out,
          tensor h_in,
          tensor raw_inj,
          tensor next_gamma,
          tensor h_out,
          tensor h_norm_out,
          int H,
          int K,
          int flags,
          float inj_scale,
          float eps,
          float rout_scale,
          float w_off) {
  if (H <= 0 || (H & 127) != 0 || H > 4096 || K <= 0 || K > OP9EPI_MAX_K) return;

  // Ensure scalar L0 D-cache sees fresh metadata written by earlier TPC ops in the same chain.
  cache_invalidate(SW_D | SW_RST_D_PREF);

  const int n_blks    = H >> 7;
  const int H4        = H << 2;
  const int do_norm   = ((flags & OP9EPI_FLAG_DO_NORM) != 0) ? 1 : 0;
  const int id_slots  = ((flags & OP9EPI_FLAG_ID_SLOTS) != 0) ? 1 : 0;

  if ((int)get_dim_size(dn_bkt, 0) < H ||
      (int)get_dim_size(w_scales, 0) < n_blks ||
      (int)get_dim_size(w_scales, 1) < 1 ||
      (int)get_dim_size(topk_w, 0) < K ||
      (int)get_dim_size(mixed, 0) < H ||
      (int)get_dim_size(sh_gate_w, 0) < H ||
      (int)get_dim_size(sh_out, 0) < H ||
      (int)get_dim_size(h_in, 0) < H4 ||
      (int)get_dim_size(raw_inj, 0) < 4 ||
      (int)get_dim_size(h_out, 0) < H4) {
    return;
  }
  if (!id_slots && (int)get_dim_size(tok_slot, 0) < K) return;
  const int num_e = (int)get_dim_size(w_scales, 2);
  if (num_e <= 0) return;

  int B = s_i32_min((int)get_dim_size(topk_w, 1), (int)get_dim_size(mixed, 1));
  B = s_i32_min(B, s_i32_min((int)get_dim_size(sh_out, 1), (int)get_dim_size(h_in, 1)));
  B = s_i32_min(B, s_i32_min((int)get_dim_size(raw_inj, 1), (int)get_dim_size(h_out, 1)));
  if (!id_slots) {
    B = s_i32_min(B, (int)get_dim_size(tok_slot, 1));
  }
  if (do_norm != 0) {
    if ((int)get_dim_size(next_gamma, 0) < H4 || (int)get_dim_size(h_norm_out, 0) < H4) return;
    B = s_i32_min(B, (int)get_dim_size(h_norm_out, 1));
  }
  if (B <= 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int s_b = s_i32_max(beg[0], 0);
  const int s_e = s_i32_min(end[0], 4);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], B);
  if (s_b >= s_e || r_b >= r_e) return;

  const int m_max    = (int)get_dim_size(dn_bkt, 1);
  const int sexp_max = (int)get_dim_size(slot_exp, 0);
  const int msc_max  = (int)get_dim_size(mid_sc, 0);
  const float64 inv_h = tpc_rcp_nonneg_f32((float64)(float)H);
  const float64 zf    = (float64)0.0f;

  int sl_cache[OP9EPI_MAX_K];
  int eid_cache[OP9EPI_MAX_K];
  float w_ms_cache[OP9EPI_MAX_K];
  float comb_cache[OP9EPI_MAX_K];
  bfloat128 saved[OP9EPI_MAX_BLKS];

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    // 1. Pre-load active op9 route slots, expert IDs, and (topk_w * rout_scale * mid_sc) once per token.
    int n_act = 0;
    const int base_sl = r * K;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < K; ++k) {
      const int sl = id_slots
                         ? (base_sl + k)
                         : s_i32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, tok_slot));
      if (sl >= 0 && sl < m_max) {
        const int eid = (sl < sexp_max) ? s_i32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, slot_exp)) : 0;
        if (eid >= 0 && eid < num_e) {
          const float tw = s_f32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, topk_w)) * rout_scale;
          const float ms = (sl < msc_max) ? s_f32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, mid_sc)) : 1.0f;
          sl_cache[n_act]   = sl;
          eid_cache[n_act]  = eid;
          w_ms_cache[n_act] = tw * ms;
          ++n_act;
        }
      }
    }

    // 2. Compute shared gate dot + pack 4 HC injection logits into ONE pure-VPU sigmoid call.
    float64 gacc0 = zf, gacc1 = zf;
    #pragma clang loop unroll(disable)
    for (int d = 0; d < H; d += 128) {
      const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, mixed));
      const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, sh_gate_w));
      gacc0 = v_f32_mac_b(xf.v1, wf.v1, gacc0, 0);
      gacc1 = v_f32_mac_b(xf.v2, wf.v2, gacc1, 0);
    }
    const float64 dot_v = op9epi_reduce_add_f32(gacc0 + gacc1);
    const bfloat128 ri_all = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, raw_inj, 3, 0);
    const float64 ri_f = convert_bfloat128_to_float128(ri_all, SW_LINEAR).v1 * inj_scale;
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 sig_in = v_f32_sel_eq_i32_b(lane, 4, dot_v, ri_f);
    const float64 sig_out = tpc_sigmoid_f32_safe(sig_in);
    float64 sg = v_f32_mov_dual_group_all_b(sig_out, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    sg = v_f32_mov_group_b(sg, 0xFFFFFFFFu,
                           SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                           sg);
    const float64 sh_gate = v_f32_shuffle_b(sg, (uchar256)((uint64)(0x84u * 0x01010101u)), 0, 0);

    // 3. Per-stream fused op9 scatter + gated shared add + HC post + optional next GemmaRMSNorm.
    #pragma clang loop unroll(disable)
    for (int s = s_b; s < s_e; ++s) {
      const int base_d = s * H;
      const unsigned int sm = (0x80u + (unsigned int)s) * 0x01010101u;
      const float64 w_s = 2.0f * v_f32_shuffle_b(sg, (uchar256)((uint64)sm), 0, 0);
      float128 ss = {zf, zf};

      #pragma clang loop unroll(disable)
      for (int nb = 0; nb < n_blks; ++nb) {
        const int d = nb << 7;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          const float ws = s_f32_ld_g(gen_addr((int5){nb, 0, eid_cache[k], 0, 0}, w_scales));
          comb_cache[k] = ws * w_ms_cache[k];
        }
        float64 m0 = zf, m1 = zf;
        int5 dp = (int5){d, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          dp[1] = sl_cache[k];
          const float128 ef = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
          const float comb = comb_cache[k];
          m0 = v_f32_mac_b(ef.v1, comb, m0);
          m1 = v_f32_mac_b(ef.v2, comb, m1);
        }
        // Match exact BF16 boundaries of `dn_scale_scatter` -> `hc_post_norm` for 0-ULP greedy parity.
        const bfloat128 routed_bf = convert_float128_to_bfloat128((float128){m0, m1}, SW_RHNE);
        const float128 routed_f = v_convert_bf16_to_f32_all_b(routed_bf);
        const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, sh_out));
        const bfloat128 sub_bf = convert_float128_to_bfloat128(
            (float128){v_f32_mac_b(sh_gate, sf.v1, routed_f.v1, 0),
                       v_f32_mac_b(sh_gate, sf.v2, routed_f.v2, 0)},
            SW_RHNE);
        const float128 sub_f = v_convert_bf16_to_f32_all_b(sub_bf);
        const int col = base_d + d;
        const float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h_in));
        const bfloat128 hnew_bf = convert_float128_to_bfloat128(
            (float128){v_f32_mac_b(w_s, sub_f.v1, hf.v1, 0),
                       v_f32_mac_b(w_s, sub_f.v2, hf.v2, 0)},
            SW_RHNE);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, h_out, hnew_bf);
        if (do_norm != 0) {
          saved[nb] = hnew_bf;
          ss = v_bf16_mac_acc32_b(hnew_bf, hnew_bf, ss);
        }
      }

      if (do_norm != 0) {
        const float64 total_sq = op9epi_reduce_add_f32(ss.v1 + ss.v2);
        const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_h + eps);
        #pragma clang loop unroll(disable)
        for (int nb = 0; nb < n_blks; ++nb) {
          const int col = base_d + (nb << 7);
          const float128 xv = v_convert_bf16_to_f32_all_b(saved[nb]);
          const float128 wg = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, next_gamma));
          const float128 out_f = {(xv.v1 * inv_rms) * (wg.v1 + w_off),
                                  (xv.v2 * inv_rms) * (wg.v2 + w_off)};
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, h_norm_out,
                         convert_float128_to_bfloat128(out_f, SW_RHNE));
        }
      }
    }
  }
}
