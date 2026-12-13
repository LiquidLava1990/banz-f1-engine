// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Qwen4 Multi-Mode Fused Decode Kernel
// (`qwen4_hc_pre_fused_bf16`).
//
// Strictly LUT-free Direct-SCAL hardware guarantees:
//   * Zero SFU LUTs (`.tpc_metadata[4] == 0x00`, full 80 KiB Big VLM unlocked).
//   * Zero `.rodata`, zero `SW_LANE_k`, zero `SW_L0CS` on stores.
//   * Explicit `0` element-offset on every `*_partial` op.
//   * Strict `get_dim_size` bounds guards on every accessed tensor operand.
//
// Tensor ABI (8 input slots + 2 output slots = 10 slots; unused slots hold dummy desc):
//   mode = 0: Fused `moe_sum + sh_add + hc_post + optional next_hc_norm (+1 GemmaRMSNorm)`
//             Cuts 4 serial TPC launches -> 1 launch (eliminates 119 launches/step on 40L!).
//             t0=exp_outs[H, K, B] BF16, t1=topk_w[K, B] FP32, t2=mixed[H, B] BF16,
//             t3=sh_gate_w[H, 1] BF16, t4=sh_out[H, B] BF16, t5=h[4H, B] BF16,
//             t6=raw_inj[4, B] BF16, t7=next_gamma[4H] BF16,
//             out0=h_out[4H, B] BF16 (may alias t5),
//             out1=h_norm_out[4H, B] BF16 (MUST NOT alias t5 or out0 when do_norm != 0).
//             p0=H (2048, mult of 128, <= 4096), p1=K (8), p2=do_norm (0 or 1),
//             s0=inj_scale (0.25f), s1=eps (1e-6f).
//             grid: [4, B] (4 streams x B tokens).
//
//   mode = 1: Fused `gdn_norm (plain w, D=128) + gdn_sig (y * sigmoid(z))`
//             Cuts 30 launches/barriers per decode step.
//             t0=gdn_out[H_g*128, B] BF16 (32*128=4096), t1=gdn_norm_w[128] BF16,
//             t2=z[H_g*128, B] BF16 (may have stride1=12288 inside s_qkvz),
//             out0=gdn_out[H_g*128, B] BF16 (may alias t0).
//             p0=num_heads (32), s0=weight_offset (0.0f), s1=eps (1e-6f).
//             grid: [num_heads, B].
//
//   mode = 2: Fused `qsa_rmsnorm (D=256) + neox_head64_rope (rotary_dim=64)`
//             Cuts 20 launches/barriers per decode step (10 Q + 10 K).
//             t0=in[256, H, B] BF16 (supports strided s1=512 inside s_qsa_qg for Q!),
//             t1=gamma[256] BF16, t2=positions[B] INT32, t3=rope_table[128, max_pos] FP32,
//             out0=out[256, H, B] BF16 (may alias t0 when contiguous).
//             p0=num_heads (16 or 2), s0=weight_offset (1.0f), s1=eps (1e-6f).
//             grid: [num_heads, B].
//
//   mode = 3: Fused `k_split` reduction (`k_split in 1..4`) + `swiglu` (no clamp)
//             Reduces `k_split` BF16 partials from `qwen4_prmoe_g2f8_fast` in FP32 and
//             immediately emits `silu(gate) * up` (zero extra launch for k_split!).
//             t0=partials[2*I, nr * k_split] BF16,
//             out0=act[I, nr] BF16 (MUST NOT alias t0).
//             p0=nr (T * topk), p1=k_split (1..4), p2=I (512, mult of 128).
//             grid: [I / 128, nr].
//
//   mode = 4: Fused `hc_silu (scale=0.25) + w_up_T ([B,256]x[256,8192]) + hc_gmean (scale=0.25)`
//             Replaces 3 launches (`hc_silu` + MME `w_up` + `hc_gmean`) with 1 TPC launch!
//             Zero butterfly reductions via N-fastest `w_up_T` + 4-stream dual-acc VLIW loop.
//             t0=hc_dn[256, B] BF16, t1=w_up_T[4*H, 256] BF16 (row-major [256, 4H]),
//             t2=h_norm[4*H, B] BF16,
//             out0=mixed[H, B] BF16,
//             out1=opt_tap[H, B] BF16 (written iff p2 != 0, e.g. DFlash2 tap capture!).
//             p0=H (2048, mult of 128), p1=hc_rank (256), p2=write_tap (0 or 1),
//             s0=silu_scale (0.25f), s1=mean_scale (0.25f).
//             grid: [H / 128, B] (16 tiles x B, 4 streams per tile, 0 reductions!).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c qwen4_hc_pre_fused_bf16.c -o qwen4_hc_pre_fused_bf16.o

#include "../common/tpc_math_safe.h"

static inline float64 q4f_reduce_add_f32(float64 x) {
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

static inline void run_mode0_moe_post_norm(tensor exp_outs,
                                           tensor topk_w,
                                           tensor mixed,
                                           tensor sh_gate_w,
                                           tensor sh_out,
                                           tensor h,
                                           tensor raw_inj,
                                           tensor next_gamma,
                                           tensor h_out,
                                           tensor h_norm_out,
                                           int H,
                                           int K,
                                           int do_norm,
                                           float inj_scale,
                                           float eps,
                                           int5 beg,
                                           int5 end) {
  if (H <= 0 || (H & 127) != 0 || H > 4096 || K <= 0) return;
  const int H4 = H << 2;
  if ((int)get_dim_size(exp_outs, 0) < H || (int)get_dim_size(exp_outs, 1) < K ||
      (int)get_dim_size(topk_w, 0) < K || (int)get_dim_size(mixed, 0) < H ||
      (int)get_dim_size(sh_gate_w, 0) < H || (int)get_dim_size(sh_out, 0) < H ||
      (int)get_dim_size(h, 0) < H4 || (int)get_dim_size(raw_inj, 0) < 4 ||
      (int)get_dim_size(h_out, 0) < H4) {
    return;
  }
  int B = s_i32_min(s_i32_min((int)get_dim_size(exp_outs, 2), (int)get_dim_size(topk_w, 1)),
                    s_i32_min((int)get_dim_size(mixed, 1), (int)get_dim_size(sh_out, 1)));
  B = s_i32_min(B, s_i32_min((int)get_dim_size(h, 1),
                             s_i32_min((int)get_dim_size(raw_inj, 1), (int)get_dim_size(h_out, 1))));
  if (do_norm != 0) {
    if ((int)get_dim_size(next_gamma, 0) < H4 || (int)get_dim_size(h_norm_out, 0) < H4) return;
    B = s_i32_min(B, (int)get_dim_size(h_norm_out, 1));
  }
  if (B <= 0) return;
  const int s_b = s_i32_max(beg[0], 0);
  const int s_e = s_i32_min(end[0], 4);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], B);
  if (s_b >= s_e || r_b >= r_e) return;

  const float64 inv_h = tpc_rcp_nonneg_f32((float64)(float)H);
  bfloat128 saved[32];

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    float64 gacc0 = 0.0f, gacc1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int d = 0; d < H; d += 128) {
      const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, mixed));
      const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, sh_gate_w));
      gacc0 = v_f32_mac_b(xf.v1, wf.v1, gacc0, 0);
      gacc1 = v_f32_mac_b(xf.v2, wf.v2, gacc1, 0);
    }
    const float64 dot_v = q4f_reduce_add_f32(gacc0 + gacc1);
    const bfloat128 ri_all = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, raw_inj, 3, 0);
    const float64 ri_f = convert_bfloat128_to_float128(ri_all, SW_LINEAR).v1 * inj_scale;
    // Pack lane 4 = dot_v and lanes 0..3 = raw_inj[0..3]*inj_scale into ONE sigmoid call!
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 sig_in = v_f32_sel_eq_i32_b(lane, 4, dot_v, ri_f);
    const float64 sig_out = tpc_sigmoid_f32_safe(sig_in);
    float64 sg = v_f32_mov_dual_group_all_b(sig_out, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    sg = v_f32_mov_group_b(sg, 0xFFFFFFFFu,
                           SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                           sg);
    const float64 sh_gate = v_f32_shuffle_b(sg, (uchar256)((uint64)(0x84u * 0x01010101u)), 0, 0);

    #pragma clang loop unroll(disable)
    for (int s = s_b; s < s_e; ++s) {
      const int base_d = s * H;
      const unsigned int sm = (0x80u + (unsigned int)s) * 0x01010101u;
      const float64 w_s = 2.0f * v_f32_shuffle_b(sg, (uchar256)((uint64)sm), 0, 0);
      float128 ss = {(float64)0.0f, (float64)0.0f};

      #pragma clang loop unroll(disable)
      for (int d = 0; d < H; d += 128) {
        float64 m0 = 0.0f, m1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < K; ++k) {
          const float64 wk = (float64)s_f32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, topk_w));
          const float128 ef = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){d, k, r, 0, 0}, exp_outs));
          m0 = v_f32_mac_b(wk, ef.v1, m0, 0);
          m1 = v_f32_mac_b(wk, ef.v2, m1, 0);
        }
        // Match unfused BF16 rounding boundaries exactly for 100% token parity.
        const bfloat128 routed_bf = convert_float128_to_bfloat128((float128){m0, m1}, SW_RHNE);
        const float128 routed_f = v_convert_bf16_to_f32_all_b(routed_bf);
        const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, sh_out));
        const bfloat128 sub_bf = convert_float128_to_bfloat128(
            (float128){v_f32_mac_b(sh_gate, sf.v1, routed_f.v1, 0),
                       v_f32_mac_b(sh_gate, sf.v2, routed_f.v2, 0)},
            SW_RHNE);
        const float128 sub_f = v_convert_bf16_to_f32_all_b(sub_bf);
        const int col = base_d + d;
        const float128 hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, h));
        const bfloat128 hnew_bf = convert_float128_to_bfloat128(
            (float128){v_f32_mac_b(w_s, sub_f.v1, hf.v1, 0),
                       v_f32_mac_b(w_s, sub_f.v2, hf.v2, 0)},
            SW_RHNE);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, h_out, hnew_bf);
        if (do_norm != 0) {
          saved[d >> 7] = hnew_bf;
          ss = v_bf16_mac_acc32_b(hnew_bf, hnew_bf, ss);
        }
      }

      if (do_norm != 0) {
        const float64 total_sq = q4f_reduce_add_f32(ss.v1 + ss.v2);
        const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_h + eps);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < H; d += 128) {
          const int col = base_d + d;
          const float128 xv = v_convert_bf16_to_f32_all_b(saved[d >> 7]);
          const float128 wg = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, next_gamma));
          const float128 out_f = {(xv.v1 * inv_rms) * (wg.v1 + 1.0f),
                                  (xv.v2 * inv_rms) * (wg.v2 + 1.0f)};
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, h_norm_out,
                         convert_float128_to_bfloat128(out_f, SW_RHNE));
        }
      }
    }
  }
}

static inline void run_mode1_gdn_norm_sig(tensor gdn_in,
                                          tensor norm_w,
                                          tensor z_gate,
                                          tensor gdn_out,
                                          int num_heads,
                                          float w_off,
                                          float eps,
                                          int5 beg,
                                          int5 end) {
  const int W = num_heads << 7;
  if (num_heads <= 0 || (int)get_dim_size(gdn_in, 0) < W || (int)get_dim_size(norm_w, 0) < 128 ||
      (int)get_dim_size(z_gate, 0) < W || (int)get_dim_size(gdn_out, 0) < W) {
    return;
  }
  const int B = s_i32_min((int)get_dim_size(gdn_in, 1),
                          s_i32_min((int)get_dim_size(z_gate, 1), (int)get_dim_size(gdn_out, 1)));
  if (B <= 0) return;
  const int h_b = s_i32_max(beg[0], 0);
  const int h_e = s_i32_min(end[0], num_heads);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], B);
  if (h_b >= h_e || r_b >= r_e) return;

  const float128 wg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w));
  const float64 w0 = wg.v1 + w_off;
  const float64 w1 = wg.v2 + w_off;
  const float64 inv128 = (float64)(1.0f / 128.0f);

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    #pragma clang loop unroll(disable)
    for (int hd = h_b; hd < h_e; ++hd) {
      const int col = hd << 7;
      const int5 pos = {col, r, 0, 0, 0};
      const bfloat128 x_bf = v_bf16_ld_tnsr_b(pos, gdn_in);
      const float128 ss = v_bf16_mac_acc32_b(x_bf, x_bf, (float128){(float64)0.0f, (float64)0.0f});
      const float64 inv = tpc_rsqrt_f32_safe(q4f_reduce_add_f32(ss.v1 + ss.v2) * inv128 + eps);
      const float128 xf = v_convert_bf16_to_f32_all_b(x_bf);
      // Match rms_norm_bf16 two-step BF16 rounding when w_off == 0.0f (bit-exact!).
      float128 scaled_x = {xf.v1 * inv, xf.v2 * inv};
      if (w_off == 0.0f) {
        scaled_x = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(scaled_x, SW_RHNE));
      }
      const bfloat128 n_bf = convert_float128_to_bfloat128(
          (float128){scaled_x.v1 * w0, scaled_x.v2 * w1}, SW_RHNE);
      const float128 nf = v_convert_bf16_to_f32_all_b(n_bf);
      const float128 zf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, z_gate));
      float64 o0 = 0.0f, o1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < 2; ++p) {
        const float64 nv = (p == 0) ? nf.v1 : nf.v2;
        const float64 zv = (p == 0) ? zf.v1 : zf.v2;
        const float64 yv = nv * tpc_sigmoid_f32_safe(zv);
        if (p == 0) o0 = yv;
        else        o1 = yv;
      }
      v_bf16_st_tnsr(pos, gdn_out, convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE));
    }
  }
}

static inline void run_mode2_qsa_norm_rope(tensor in_x,
                                           tensor gamma,
                                           tensor positions,
                                           tensor rope_tab,
                                           tensor out_y,
                                           int num_heads,
                                           float w_off,
                                           float eps,
                                           int5 beg,
                                           int5 end) {
  if (num_heads <= 0 || (int)get_dim_size(in_x, 0) < 256 || (int)get_dim_size(out_y, 0) < 256 ||
      (int)get_dim_size(in_x, 1) < num_heads || (int)get_dim_size(out_y, 1) < num_heads ||
      (int)get_dim_size(gamma, 0) < 256 || (int)get_dim_size(rope_tab, 0) < 128) {
    return;
  }
  const int B = s_i32_min(s_i32_min((int)get_dim_size(in_x, 2), (int)get_dim_size(out_y, 2)),
                          (int)get_dim_size(positions, 0));
  const int max_pos = (int)get_dim_size(rope_tab, 1);
  if (B <= 0 || max_pos <= 0) return;
  const int h_b = s_i32_max(beg[0], 0);
  const int h_e = s_i32_min(end[0], num_heads);
  const int t_b = s_i32_max(beg[1], 0);
  const int t_e = s_i32_min(end[1], B);
  if (h_b >= h_e || t_b >= t_e) return;

  const float128 g0 = convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma), SW_LINEAR);
  const float128 g1 = v_convert_bf16_to_f32_all_b(
      v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, gamma));
  const float64 w0a = g0.v1 + w_off, w0b = g0.v2 + w_off;
  const float64 w1a = g1.v1 + w_off, w1b = g1.v2 + w_off;
  const float64 inv256 = (float64)(1.0f / 256.0f);
  const int64 lane = (int64)read_lane_id_4b_b();

  #pragma clang loop unroll(disable)
  for (int t = t_b; t < t_e; ++t) {
    const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
    if (pos < 0 || pos >= max_pos) continue;
    const float64 cos_v = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, rope_tab);
    const float64 sin_v = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, rope_tab);

    #pragma clang loop unroll(disable)
    for (int hd = h_b; hd < h_e; ++hd) {
      const int5 p0 = {0, hd, t, 0, 0};
      const int5 p1 = {128, hd, t, 0, 0};
      const bfloat128 x0_bf = v_bf16_ld_tnsr_b(p0, in_x);
      const bfloat128 x1_bf = v_bf16_ld_tnsr_b(p1, in_x);
      float128 ss = v_bf16_mac_acc32_b(x0_bf, x0_bf, (float128){(float64)0.0f, (float64)0.0f});
      ss = v_bf16_mac_acc32_b(x1_bf, x1_bf, ss);
      const float64 inv = tpc_rsqrt_f32_safe(q4f_reduce_add_f32(ss.v1 + ss.v2) * inv256 + eps);

      const float128 x0_lin = convert_bfloat128_to_float128(x0_bf, SW_LINEAR);
      const bfloat128 n0_bf = convert_float128_to_bfloat128(
          (float128){(x0_lin.v1 * inv) * w0a, (x0_lin.v2 * inv) * w0b}, SW_LINEAR | SW_RHNE);
      const float128 n0_f = convert_bfloat128_to_float128(n0_bf, SW_LINEAR);
      const float64 x_swap = v_f32_mov_dual_group_all_b(
          n0_f.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
      const float64 rot_half = v_f32_sel_less_i32_b(lane, 32, -x_swap, x_swap);
      const float64 y_rot = v_f32_mac_b(rot_half, sin_v, n0_f.v1 * cos_v, 0);
      v_bf16_st_tnsr(p0, out_y,
                     convert_float128_to_bfloat128((float128){y_rot, n0_f.v2}, SW_LINEAR | SW_RHNE));

      const float128 x1_f = v_convert_bf16_to_f32_all_b(x1_bf);
      v_bf16_st_tnsr(p1, out_y,
                     convert_float128_to_bfloat128(
                         (float128){(x1_f.v1 * inv) * w1a, (x1_f.v2 * inv) * w1b}, SW_RHNE));
    }
  }
}

static inline void run_mode3_ksplit_swiglu(tensor partials,
                                           tensor out_act,
                                           int nr,
                                           int k_split,
                                           int half_n,
                                           int5 beg,
                                           int5 end) {
  if (nr <= 0 || k_split < 1 || k_split > 4 || half_n <= 0 || (half_n & 127) != 0) return;
  if ((int)get_dim_size(partials, 0) < (half_n << 1) ||
      (int)get_dim_size(partials, 1) < nr * k_split ||
      (int)get_dim_size(out_act, 0) < half_n || (int)get_dim_size(out_act, 1) < nr) {
    return;
  }
  const int t_b = s_i32_max(beg[0], 0);
  const int t_e = s_i32_min(end[0], half_n >> 7);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], nr);
  if (t_b >= t_e || r_b >= r_e) return;

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    #pragma clang loop unroll(disable)
    for (int tl = t_b; tl < t_e; ++tl) {
      const int col = tl << 7;
      float64 g0 = 0.0f, g1 = 0.0f;
      float64 u0 = 0.0f, u1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int ks = 0; ks < k_split; ++ks) {
        const int row = r + ks * nr;
        const float128 gf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, partials));
        const float128 uf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){half_n + col, row, 0, 0, 0}, partials));
        g0 += gf.v1; g1 += gf.v2;
        u0 += uf.v1; u1 += uf.v2;
      }
      float64 o0 = 0.0f, o1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < 2; ++p) {
        const float64 gv = (p == 0) ? g0 : g1;
        const float64 uv = (p == 0) ? u0 : u1;
        const float64 yv = (gv * tpc_sigmoid_f32_safe(gv)) * uv;
        if (p == 0) o0 = yv;
        else        o1 = yv;
      }
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out_act,
                     convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE));
    }
  }
}

static inline float64 q4f_bcast_dg_f32(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline void run_mode4_hc_silu_wup_gmean(tensor hc_dn,
                                               tensor w_up_t,
                                               tensor h_norm,
                                               tensor mixed_out,
                                               tensor tap_out,
                                               int H,
                                               int hc_rank,
                                               int write_tap,
                                               float silu_scale,
                                               float mean_scale,
                                               int5 beg,
                                               int5 end) {
  if (hc_rank != 256 || H <= 0 || (H & 127) != 0) return;
  const int H4 = H << 2;
  if ((int)get_dim_size(hc_dn, 0) < 256 || (int)get_dim_size(w_up_t, 0) < H4 ||
      (int)get_dim_size(w_up_t, 1) < 256 || (int)get_dim_size(h_norm, 0) < H4 ||
      (int)get_dim_size(mixed_out, 0) < H) {
    return;
  }
  int B = s_i32_min((int)get_dim_size(hc_dn, 1),
                    s_i32_min((int)get_dim_size(h_norm, 1), (int)get_dim_size(mixed_out, 1)));
  if (write_tap != 0) {
    if ((int)get_dim_size(tap_out, 0) < H) return;
    B = s_i32_min(B, (int)get_dim_size(tap_out, 1));
  }
  if (B <= 0) return;
  const int t_b = s_i32_max(beg[0], 0);
  const int t_e = s_i32_min(end[0], H >> 7);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], B);
  if (t_b >= t_e || r_b >= r_e) return;

  const float64 zf = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    // Compute BF16-rounded silu(silu_scale * hc_dn[r, 0..255]) in 4 linear float64 chunks.
    float64 dn_q0 = zf, dn_q1 = zf, dn_q2 = zf, dn_q3 = zf;
    #pragma clang loop unroll(disable)
    for (int hi = 0; hi < 2; ++hi) {
      const float128 xf = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){hi << 7, r, 0, 0, 0}, hc_dn), SW_LINEAR);
      float64 o0 = zf, o1 = zf;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < 2; ++p) {
        const float64 z = ((p == 0) ? xf.v1 : xf.v2) * silu_scale;
        const float64 y = z * tpc_sigmoid_f32_safe(z);
        if (p == 0) o0 = y;
        else        o1 = y;
      }
      // Match unfused hc_silu BF16 rounding boundary.
      const float128 ob_f = convert_bfloat128_to_float128(
          convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE), SW_LINEAR);
      if (hi == 0) { dn_q0 = ob_f.v1; dn_q1 = ob_f.v2; }
      else         { dn_q2 = ob_f.v1; dn_q3 = ob_f.v2; }
    }

    #pragma clang loop unroll(disable)
    for (int tl = t_b; tl < t_e; ++tl) {
      const int col = tl << 7;
      const int c0 = col;
      const int c1 = col + H;
      const int c2 = col + (H << 1);
      const int c3 = col + H * 3;
      float128 a0 = {zf, zf}, a1 = {zf, zf}, a2 = {zf, zf}, a3 = {zf, zf};

      #pragma clang loop unroll(disable)
      for (int q = 0; q < 4; ++q) {
        const float64 qv = (q == 0) ? dn_q0 : ((q == 1) ? dn_q1 : ((q == 2) ? dn_q2 : dn_q3));
        const int k_q = q << 6;
        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 4; ++dg) {
          const float64 dgv = q4f_bcast_dg_f32(qv, dg);
          const int k_dg = k_q + (dg << 4);
          #pragma clang loop unroll(disable)
          for (int g = 0; g < 2; ++g) {
            const unsigned int gbit = (unsigned int)(g << 5);
            const int k_g = k_dg + (g << 3);
            #pragma clang loop unroll(disable)
            for (int l = 0; l < 8; ++l) {
              const int k = k_g + l;
              const uchar256 sm = (uchar256)((0x80u | gbit | (unsigned int)l) * 0x01010101u);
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
        }
      }

      float64 out_v1 = zf, out_v2 = zf;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const float128 as = (s == 0) ? a0 : ((s == 1) ? a1 : ((s == 2) ? a2 : a3));
        const bfloat128 ubf = convert_float128_to_bfloat128(as, SW_RHNE);
        const float128 uf = v_convert_bf16_to_f32_all_b(ubf);
        const float128 hnf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){col + s * H, r, 0, 0, 0}, h_norm));
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const float64 uv = (p == 0) ? uf.v1 : uf.v2;
          const float64 hv = (p == 0) ? hnf.v1 : hnf.v2;
          const float64 gv = tpc_sigmoid_f32_safe(uv);
          if (p == 0) out_v1 = v_f32_mac_b(gv, hv, out_v1, 0);
          else        out_v2 = v_f32_mac_b(gv, hv, out_v2, 0);
        }
      }
      const bfloat128 obf = convert_float128_to_bfloat128(
          (float128){out_v1 * mean_scale, out_v2 * mean_scale}, SW_RHNE);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, mixed_out, obf);
      if (write_tap != 0) {
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, tap_out, obf);
      }
    }
  }
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
          tensor t6,
          tensor t7,
          tensor out0,
          tensor out1,
          int mode,
          int p0,
          int p1,
          int p2,
          float s0,
          float s1) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
#ifdef BANZ_HC_EPILOGUE_ONLY
  if (mode != 0) return;
#endif
  if (mode == 0) {
    run_mode0_moe_post_norm(t0, t1, t2, t3, t4, t5, t6, t7, out0, out1, p0, p1, p2, s0, s1, beg, end);
  } else if (mode == 1) {
    run_mode1_gdn_norm_sig(t0, t1, t2, out0, p0, s0, s1, beg, end);
  } else if (mode == 2) {
    run_mode2_qsa_norm_rope(t0, t1, t2, t3, out0, p0, s0, s1, beg, end);
  } else if (mode == 3) {
    run_mode3_ksplit_swiglu(t0, out0, p0, p1, p2, beg, end);
  } else if (mode == 4) {
    run_mode4_hc_silu_wup_gmean(t0, t1, t2, out0, out1, p0, p1, p2, s0, s1, beg, end);
  }
}
