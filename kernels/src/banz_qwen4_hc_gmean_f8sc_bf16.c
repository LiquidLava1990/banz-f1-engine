// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Dense-FP8 `w_up` Post-Scale + HC Gated Mean4 [+ Optional DFlash2 Tap]
// (`banz_qwen4_hc_gmean_f8sc_bf16.c`).
//
// Eliminates 81 standalone `p_dense_fp8_post_scale(s_hc_up)` launches + 5 tap copies = -86 TPC ops
// in All-FP8 Dense Direct-SCAL Decode while preserving 100% 0-ULP bit-for-bit parity with:
//   1. `banz_moe_mme_ops_bf16` Mode 2 (per-N-block-128 or per-channel FP8 post-scale):
//        up[s*H+d, r] = bf16_rhne(mac(raw[s*H+d, r], w_sc[(s*H+d)/128], 0) * x_sc[r])
//   2. `qwen4_hc_ops_bf16` Mode 1 (`hc_gated_mean4_bf16`):
//        mixed[d, r]  = bf16_rhne(mean_scale * sum_{s=0..3}(sigmoid(up[s*H+d, r]) * h_norm[s*H+d, r]))
//   3. Optional DFlash2 tap copy (`flags & 1`):
//        tap[d, r]    = mixed[d, r] (strided dim1_stride OK, e.g. 5*H = 10240)
//
// Tensors (6 tensors):
//   t0 hc_up_raw  BF16 [4*H, R]  raw FP8 MME w_up output
//   t1 h_norm     BF16 [4*H, R]  4-stream grouped RMSNorm output
//   t2 w_sc       FP32 [4*H/128] (per-nblk128) or [4*H] (per-channel when flags & 2)
//   t3 x_sc       FP32 [R]       activation x-scale of w_up MME (`S.hc_dn_sc`)
//   t4 mixed_out  BF16 [H, R]    collapsed mixed output (`S.mixed`)
//   t5 tap_out    BF16 [H, R]    optional DFlash2 tap (strided OK; dummy if !(flags & 1))
//
// SRFs (3 scalars):
//   0: H          (int)   per-stream hidden dim (2048; H > 0, H % 128 == 0)
//   1: flags      (int)   bit0(1)=write_tap, bit1(2)=per_channel_scale
//   2: mean_scale (float) output mean scale (0.25f)
//
// Grid: `{H / 128, R, 1}`, `box = {ceil((H/128)*R / 24), 1, 1}` -> 24/24 TPCs!
//
// Hardware hygiene: .text < 12 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 static VLM (`small_vlm = 1` safe), 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

#define HGM_FLAG_WRITE_TAP   (1 << 0)
#define HGM_FLAG_PER_CHANNEL (1 << 1)
#define HGM_FLAGS_VALID      (HGM_FLAG_WRITE_TAP | HGM_FLAG_PER_CHANNEL)

void main(tensor hc_up_raw,
          tensor h_norm,
          tensor w_sc,
          tensor x_sc,
          tensor mixed_out,
          tensor tap_out,
          int H,
          int flags,
          float mean_scale) {
  if ((flags & ~HGM_FLAGS_VALID) != 0 || H <= 0 || (H & 127) != 0) return;
  const int write_tap = (flags & HGM_FLAG_WRITE_TAP) ? 1 : 0;
  const int per_ch    = (flags & HGM_FLAG_PER_CHANNEL) ? 1 : 0;
  const int H4 = H << 2;
  const int need_sc = per_ch ? H4 : (H4 >> 7);

  int rows = s_i32_min(s_i32_min((int)get_dim_size(hc_up_raw, 1), (int)get_dim_size(h_norm, 1)),
                       s_i32_min((int)get_dim_size(mixed_out, 1), (int)get_dim_size(x_sc, 0)));
  if (write_tap != 0) {
    rows = s_i32_min(rows, (int)get_dim_size(tap_out, 1));
  }
  if (rows <= 0 || (int)get_dim_size(hc_up_raw, 0) < H4 || (int)get_dim_size(h_norm, 0) < H4 ||
      (int)get_dim_size(w_sc, 0) < need_sc || (int)get_dim_size(mixed_out, 0) < H ||
      (write_tap != 0 && (int)get_dim_size(tap_out, 0) < H)) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_b = s_i32_max(beg[0], 0);
  const int t_e = s_i32_min(end[0], H >> 7);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], rows);
  if (t_b >= t_e || r_b >= r_e) return;

  const float64 zf = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    const float xs = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, x_sc));
    #pragma clang loop unroll(disable)
    for (int tl = t_b; tl < t_e; ++tl) {
      const int col = tl << 7;
      float64 acc0 = zf;
      float64 acc1 = zf;

      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const int c_s = s * H + col;
        const float128 pf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){c_s, r, 0, 0, 0}, hc_up_raw, SW_L0CS), SW_LINEAR);
        float64 a0, a1;
        if (per_ch != 0) {
          const float64 ws0 = v_f32_ld_tnsr_b((int5){c_s,      0, 0, 0, 0}, w_sc);
          const float64 ws1 = v_f32_ld_tnsr_b((int5){c_s + 64, 0, 0, 0, 0}, w_sc);
          a0 = v_f32_mac_b(pf.v1, ws0, zf, 0) * xs;
          a1 = v_f32_mac_b(pf.v2, ws1, zf, 0) * xs;
        } else {
          const float ws = s_f32_ld_g(gen_addr((int5){c_s >> 7, 0, 0, 0, 0}, w_sc));
          a0 = v_f32_mac_b(pf.v1, (float64)ws, zf, 0) * xs;
          a1 = v_f32_mac_b(pf.v2, (float64)ws, zf, 0) * xs;
        }
        // Match banz_moe_mme_ops_bf16 Mode 2 BF16 rounding boundary 0-ULP!
        const bfloat128 ubf = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
        const float128 uf = v_convert_bf16_to_f32_all_b(ubf);
        const float128 hf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){c_s, r, 0, 0, 0}, h_norm, SW_L0CS));
        acc0 = v_f32_mac_b(tpc_sigmoid_f32_safe(uf.v1), hf.v1, acc0, 0);
        acc1 = v_f32_mac_b(tpc_sigmoid_f32_safe(uf.v2), hf.v2, acc1, 0);
      }

      const bfloat128 obf = convert_float128_to_bfloat128(
          (float128){acc0 * mean_scale, acc1 * mean_scale}, SW_RHNE);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, mixed_out, obf);
      if (write_tap != 0) {
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, tap_out, obf);
      }
    }
  }
}
