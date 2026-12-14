// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (W20 Die Lever #4): LUT-Free Fused `dn_scale + scatter_acc` TPC Kernel
// (`banz_moe_dn_scale_scatter_bf16.c`).
//
// Fuses `dn_scale_m2` (per-N-block-128 weight dequant scale + per-slot mid_sc) directly with
// `scatter_m4` (race-free token-owned top-K router-weighted FP32 accumulation) AND optional
// `shared_out` + residual `x` addition in ONE SINGLE pass over raw MME DN output `[H, U]` BF16.
//
// Eliminates per MoE layer:
//   - 1 full TPC kernel launch + barrier (`dn_scale_m2` eliminated; 40/step Qwen4, 42/step GLM-5.3)
//   - 1 full `[H, U]` BF16 HBM writeback + 1 full `[H, U]` BF16 HBM re-read
//   - Intermediate BF16 quantization rounding between DN scale and weighted scatter-add!
//   - Optional 1-2 extra residual/shared elementwise launches when `add_shared` / `add_residual` set
//
// Supported shapes:
//   - Qwen4-35B-A3B:    H = 2048, E = 256, K = 8
//   - GLM-5.3-Flash:    H = 4096, E = 288, K = 8
//   - Generic MoE:      any H > 0 with H % 128 == 0, any K in [1..32]
//
// LUT-Free & Direct-SCAL Guarantees:
//   - 0 SFU LUTs (`.tpc_metadata[4] == 0x00`, 0 `lookup_*` / `calc_fp_special` instructions)
//   - 0 `.rodata`, 0 ELF relocations, `.text` << 64 KiB I-cache limit
//   - 0 static VLM required (tiny scalar caches in SLM)
//   - Exact `per_nblk128` scale indexing: `gen_addr((int5){nb, 0, eid, 0, 0}, w_scales)`
//
// Tensor ABI (9 tensors):
//   t0: dn_bkt      BF16   [H, U]           (raw MME DN output; streamed via SW_L0CS)
//   t1: w_scales    FP32   [H/128, >=1, E]  (per_nblk128 DN weight scales, kb=0; l0cd=0)
//   t2: slot_exp    INT32  [U]              (s_topk_ids / slot_exp expert ID per slot; l0cd=0)
//   t3: tok_slot    INT32  [K, T]           (slot index for (k, t); skipped if flags & 8; l0cd=0)
//   t4: tok_w       FP32   [K, T]           (s_topk_w router weight for (k, t); l0cd=0)
//   t5: mid_sc      FP32   [U]              (per-slot FP8 mid activation scale; skipped if flags & 1; l0cd=0)
//   t6: shared_out  BF16   [H, T]           (optional shared expert output; added if flags & 2)
//   t7: residual_in BF16   [H, T]           (optional residual x; added if flags & 4; may alias x_out!)
//   t8: x_out       BF16   [H, T]           (final BF16 output [H, T])
//
// Scalar SRFs:
//   h_dim      : hidden width H (positive multiple of 128)
//   num_tok    : number of tokens T
//   top_k      : active routed experts per token K (1..32)
//   flags      : bit 0 (1)  = skip_mid_sc (treat mid_sc[sl] = 1.0f)
//                bit 1 (2)  = add_shared  (accumulate shared_out[col, t] in FP32)
//                bit 2 (4)  = add_residual (accumulate residual_in[col, t] in FP32)
//                bit 3 (8)  = identity_slots (sl = t * top_k + k, skip tok_slot load)
//                bit 4 (16) = bf16_round_mid (diagnostic parity: round dn*ws*ms to BF16 before *tw)
//   rout_scale : global routed output multiplier (1.0f default; e.g. 2.5f if not pre-folded into tok_w)
//
// Grid:
//   dim0 = H / 128, dim1 = T, dim2 = 1; balanced across 24 TPCs (matches `choose_scatter_add_boxes`).

void main(tensor dn_bkt,
          tensor w_scales,
          tensor slot_exp,
          tensor tok_slot,
          tensor tok_w,
          tensor mid_sc,
          tensor shared_out,
          tensor residual_in,
          tensor x_out,
          int h_dim,
          int num_tok,
          int top_k,
          int flags,
          float rout_scale) {
  if (h_dim <= 0 || (h_dim & 127) != 0 || num_tok <= 0 || top_k <= 0 || top_k > 32) {
    return;
  }

  const int n_blks = h_dim >> 7;
  const int skip_msc = (flags & 1) != 0;
  const int add_shared = (flags & 2) != 0;
  const int add_residual = (flags & 4) != 0;
  const int identity_slots = (flags & 8) != 0;
  const int bf16_round_mid = (flags & 16) != 0;
  const int flat_1d_grid = (flags & 32) != 0;

  if ((int)get_dim_size(dn_bkt, 0) < h_dim ||
      (int)get_dim_size(x_out, 0) < h_dim ||
      (int)get_dim_size(w_scales, 0) < n_blks ||
      (int)get_dim_size(w_scales, 1) < 1 ||
      (int)get_dim_size(tok_w, 0) < top_k) {
    return;
  }
  if (!identity_slots && (int)get_dim_size(tok_slot, 0) < top_k) {
    return;
  }
  if (add_shared && (int)get_dim_size(shared_out, 0) < h_dim) {
    return;
  }
  if (add_residual && (int)get_dim_size(residual_in, 0) < h_dim) {
    return;
  }

  const int num_e = (int)get_dim_size(w_scales, 2);
  if (num_e <= 0) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  int t_lim = s_i32_min(num_tok, s_i32_min((int)get_dim_size(x_out, 1),
                                           (int)get_dim_size(tok_w, 1)));
  if (!identity_slots) {
    t_lim = s_i32_min(t_lim, (int)get_dim_size(tok_slot, 1));
  }
  if (add_shared) {
    t_lim = s_i32_min(t_lim, (int)get_dim_size(shared_out, 1));
  }
  if (add_residual) {
    t_lim = s_i32_min(t_lim, (int)get_dim_size(residual_in, 1));
  }

  const int m_max = (int)get_dim_size(dn_bkt, 1);
  const int sexp_max = (int)get_dim_size(slot_exp, 0);
  const int msc_max = (int)get_dim_size(mid_sc, 0);
  const float64 zf = (float64)0.0f;

  int sl_cache[32];
  int eid_cache[32];
  float tw_cache[32];
  float ms_cache[32];
  float w_ms_cache[32];
  // ==== BEGIN ADDED: per-tile combined scale cache (n_act <= top_k <= 32, guarded at entry) ====
  float comb_cache[32];
  // ==== END ADDED ====

  if (flat_1d_grid && (n_blks == 16 || n_blks == 32)) {
    const int n_shift = (n_blks == 32) ? 5 : 4;
    const int n_mask  = n_blks - 1;
    const int wi_beg  = s_i32_max(beg[0], 0);
    const int wi_end  = s_i32_min(end[0], t_lim << n_shift);
    int prev_t = -1;
    int n_act = 0;
    #pragma clang loop unroll(disable)
    for (int wi = wi_beg; wi < wi_end; ++wi) {
      const int t  = wi >> n_shift;
      const int nb = wi & n_mask;
      if (t != prev_t) {
        prev_t = t;
        n_act = 0;
        const int base_sl = t * top_k;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < top_k; ++k) {
          const int sl = identity_slots
                             ? (base_sl + k)
                             : s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot));
          if (sl >= 0 && sl < m_max) {
            const int eid = (sl < sexp_max) ? s_i32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, slot_exp)) : 0;
            if (eid >= 0 && eid < num_e) {
              const float tw = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_w)) * rout_scale;
              const float ms = (skip_msc || sl >= msc_max) ? 1.0f
                                                           : s_f32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, mid_sc));
              sl_cache[n_act] = sl;
              eid_cache[n_act] = eid;
              tw_cache[n_act] = tw;
              ms_cache[n_act] = ms;
              w_ms_cache[n_act] = tw * ms;
              ++n_act;
            }
          }
        }
      }
      const int5 op = (int5){nb << 7, t, 0, 0, 0};
      int5 dp = (int5){nb << 7, 0, 0, 0, 0};
      float64 a0 = zf;
      float64 a1 = zf;
      if (add_residual) {
        const float128 res = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, residual_in, 0));
        a0 = res.v1; a1 = res.v2;
      }
      if (add_shared) {
        const float128 sh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, shared_out, 0));
        a0 = a0 + sh.v1; a1 = a1 + sh.v2;
      }
      // ==== BEGIN ADDED: hoisted scalar scale loads (flat grid, !bf16_round_mid) ====
      if (!bf16_round_mid) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          const float ws = s_f32_ld_g(gen_addr((int5){nb, 0, eid_cache[k], 0, 0}, w_scales));
          comb_cache[k] = ws * w_ms_cache[k];
        }
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          dp[1] = sl_cache[k];
          const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
          const float comb = comb_cache[k];
          a0 = v_f32_mac_b(v.v1, comb, a0);
          a1 = v_f32_mac_b(v.v2, comb, a1);
        }
      } else {
      // ==== END ADDED (original loop below kept byte-identical; runs for bf16_round_mid) ====
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        dp[1] = sl_cache[k];
        const float ws = s_f32_ld_g(gen_addr((int5){nb, 0, eid_cache[k], 0, 0}, w_scales));
        const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
        if (bf16_round_mid) {
          const float s_mid = ws * ms_cache[k];
          const bfloat128 mid_bf = convert_float128_to_bfloat128((float128){v.v1 * s_mid, v.v2 * s_mid}, SW_RHNE);
          const float128 mid_f = v_convert_bf16_to_f32_all_b(mid_bf);
          const float tw = tw_cache[k];
          a0 = v_f32_mac_b(mid_f.v1, tw, a0);
          a1 = v_f32_mac_b(mid_f.v2, tw, a1);
        } else {
          const float comb = ws * w_ms_cache[k];
          a0 = v_f32_mac_b(v.v1, comb, a0);
          a1 = v_f32_mac_b(v.v2, comb, a1);
        }
      }
      // ==== BEGIN ADDED: close else ====
      }
      // ==== END ADDED ====
      v_bf16_st_tnsr(op, x_out, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
    }
    return;
  }

  const int nb_beg = s_i32_max(beg[0], 0);
  const int nb_end = s_i32_min(end[0], n_blks);
  const int tb = s_i32_max(beg[1], 0);
  const int te = s_i32_min(end[1], t_lim);

  #pragma clang loop unroll(disable)
  for (int t = tb; t < te; ++t) {
    // Hoist scalar slot, expert ID, router weight, and mid_sc loads ONCE per token
    // (amortized across all H/128 tiles: 16 tiles Qwen4, 32 tiles GLM-5.3).
    int n_act = 0;
    const int base_sl = t * top_k;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < top_k; ++k) {
      const int sl = identity_slots
                         ? (base_sl + k)
                         : s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot));
      if (sl >= 0 && sl < m_max) {
        const int eid =
            (sl < sexp_max) ? s_i32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, slot_exp)) : 0;
        if (eid >= 0 && eid < num_e) {
          const float tw = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_w)) * rout_scale;
          const float ms = (skip_msc || sl >= msc_max)
                               ? 1.0f
                               : s_f32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, mid_sc));
          sl_cache[n_act] = sl;
          eid_cache[n_act] = eid;
          tw_cache[n_act] = tw;
          ms_cache[n_act] = ms;
          w_ms_cache[n_act] = tw * ms;
          ++n_act;
        }
      }
    }

    int5 op = (int5){nb_beg << 7, t, 0, 0, 0};
    int5 dp = (int5){nb_beg << 7, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int nb = nb_beg; nb < nb_end; ++nb) {
      float64 a0 = zf;
      float64 a1 = zf;

      if (add_residual) {
        const float128 res = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, residual_in, 0));
        a0 = res.v1;
        a1 = res.v2;
      }
      if (add_shared) {
        const float128 sh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, shared_out, 0));
        a0 = a0 + sh.v1;
        a1 = a1 + sh.v2;
      }

      // ==== BEGIN ADDED: hoisted scalar scale loads (2D grid, !bf16_round_mid) ====
      if (!bf16_round_mid) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          const float ws = s_f32_ld_g(gen_addr((int5){nb, 0, eid_cache[k], 0, 0}, w_scales));
          comb_cache[k] = w_ms_cache[k] * ws;
        }
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          dp[1] = sl_cache[k];
          const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
          const float sc = comb_cache[k];
          a0 = v_f32_mac_b(v.v1, sc, a0, 0);
          a1 = v_f32_mac_b(v.v2, sc, a1, 0);
        }
      } else {
      // ==== END ADDED (original loop below kept byte-identical; runs for bf16_round_mid) ====
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        dp[1] = sl_cache[k];
        const float ws = s_f32_ld_g(gen_addr((int5){nb, 0, eid_cache[k], 0, 0}, w_scales));
        const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
        if (bf16_round_mid) {
          const float s_mid = ws * ms_cache[k];
          const float128 r = v_convert_bf16_to_f32_all_b(
              convert_float128_to_bfloat128((float128){v.v1 * s_mid, v.v2 * s_mid}, SW_RHNE));
          const float tw = tw_cache[k];
          a0 = v_f32_mac_b(r.v1, tw, a0, 0);
          a1 = v_f32_mac_b(r.v2, tw, a1, 0);
        } else {
          const float sc = w_ms_cache[k] * ws;
          a0 = v_f32_mac_b(v.v1, sc, a0, 0);
          a1 = v_f32_mac_b(v.v2, sc, a1, 0);
        }
      }
      // ==== BEGIN ADDED: close else ====
      }
      // ==== END ADDED ====

      v_bf16_st_tnsr(op, x_out, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
      op[0] += 128;
      dp[0] += 128;
    }
  }
}
