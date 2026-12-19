// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Prefill-only parallel-in-T branch-free 2x-unrolled TPC_SIGMOID_F32_QUAD
// Gaudi 2 TPC-C Causal Depthwise 1D Conv (k=4, optional SiLU).
// Handles t < 4 in a scalar prologue, then runs a completely branch-free t >= 4 hot loop
// keeping 4 packed BF16 weights + 3 packed BF16 history tokens in 1.75 KiB static VLM slots
// (Wait: zero HBM reloads, zero tensor load stalls, zero inner-loop branches!).
// Also uses 0-overhead full-width v_bf16_ld_tnsr_b when channels % 128 == 0.

#include "../common/tpc_math_safe.h"

static inline bfloat128 load_bf16(tensor t, int5 coord, int valid) {
  return (valid == 128)
             ? v_bf16_ld_tnsr_b(coord, t)
             : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0);
}

static inline void store_f32_as_bf16(tensor t, int5 coord, float128 val, int valid) {
  const bfloat128 out = convert_float128_to_bfloat128(val, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(coord, t, out);
  } else {
    v_bf16_st_tnsr_partial(coord, t, out, (char)(valid - 1), 0);
  }
}

void main(tensor in_x,
          tensor weight,
          tensor conv_state_in,
          tensor out_y,
          int apply_silu,
          int has_init_state,
          int t_chunk,
          int channels) {
  const int T = get_dim_size(in_x, 1);
  if (T <= 0 || channels <= 0 || t_chunk <= 0) {
    return;
  }

  // 7 tiny VLM slots (1.75 KiB total): w[0..3], s[0..2] kept out of VRFs across TPC_SIGMOID_F32_QUAD.
  bfloat128 w_vlm[4];
  bfloat128 s_vlm[3];

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  for (int c_tile = begin[0]; c_tile < end[0]; ++c_tile) {
    const int c0 = c_tile * 128;
    const int valid = s_i32_min(128, channels - c0);
    if (valid <= 0) {
      continue;
    }

    w_vlm[0] = load_bf16(weight, (int5){c0, 0, 0, 0, 0}, valid);
    w_vlm[1] = load_bf16(weight, (int5){c0, 1, 0, 0, 0}, valid);
    w_vlm[2] = load_bf16(weight, (int5){c0, 2, 0, 0, 0}, valid);
    w_vlm[3] = load_bf16(weight, (int5){c0, 3, 0, 0, 0}, valid);

    for (int tc = begin[1]; tc < end[1]; ++tc) {
      const int t_start = tc * t_chunk;
      if (t_start >= T) {
        continue;
      }
      const int t_end = s_i32_min(t_start + t_chunk, T);

      bfloat128 sb0 = (bfloat128)0, sb1 = (bfloat128)0, sb2 = (bfloat128)0;
      if (t_start >= 3) {
        sb0 = load_bf16(in_x, (int5){c0, t_start - 3, 0, 0, 0}, valid);
        sb1 = load_bf16(in_x, (int5){c0, t_start - 2, 0, 0, 0}, valid);
        sb2 = load_bf16(in_x, (int5){c0, t_start - 1, 0, 0, 0}, valid);
      } else if (has_init_state != 0) {
        if (t_start == 0) {
          sb0 = load_bf16(conv_state_in, (int5){c0, 0, 0, 0, 0}, valid);
          sb1 = load_bf16(conv_state_in, (int5){c0, 1, 0, 0, 0}, valid);
          sb2 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
        } else if (t_start == 1) {
          sb0 = load_bf16(conv_state_in, (int5){c0, 1, 0, 0, 0}, valid);
          sb1 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
        } else {
          sb0 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
          sb1 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 1, 0, 0, 0}, valid);
        }
      } else {
        if (t_start == 1) sb2 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
        else if (t_start == 2) {
          sb1 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 1, 0, 0, 0}, valid);
        }
      }
      s_vlm[0] = sb0;
      s_vlm[1] = sb1;
      s_vlm[2] = sb2;

      int t = t_start;
      // Fast branch-free full-128 path (always true for Qwen4 channels=8192)
      if (valid == 128 && apply_silu != 0) {
        #pragma clang loop unroll(disable)
        for (; t + 1 < t_end; t += 2) {
          const bfloat128 x0b = v_bf16_ld_tnsr_b((int5){c0, t,     0, 0, 0}, in_x, SW_L0CS);
          const bfloat128 x1b = v_bf16_ld_tnsr_b((int5){c0, t + 1, 0, 0, 0}, in_x, SW_L0CS);
          float64 a0, a1, b0, b1;
          {
            const float128 w = v_convert_bf16_to_f32_all_b(w_vlm[0]);
            const float128 f0 = v_convert_bf16_to_f32_all_b(s_vlm[0]);
            const float128 f1 = v_convert_bf16_to_f32_all_b(s_vlm[1]);
            a0 = v_f32_mac_b(f0.v1, w.v1, (float64)0.0f, 0);
            a1 = v_f32_mac_b(f0.v2, w.v2, (float64)0.0f, 0);
            b0 = v_f32_mac_b(f1.v1, w.v1, (float64)0.0f, 0);
            b1 = v_f32_mac_b(f1.v2, w.v2, (float64)0.0f, 0);
          }
          {
            const float128 w = v_convert_bf16_to_f32_all_b(w_vlm[1]);
            const float128 f1 = v_convert_bf16_to_f32_all_b(s_vlm[1]);
            const float128 f2 = v_convert_bf16_to_f32_all_b(s_vlm[2]);
            a0 = v_f32_mac_b(f1.v1, w.v1, a0, 0);
            a1 = v_f32_mac_b(f1.v2, w.v2, a1, 0);
            b0 = v_f32_mac_b(f2.v1, w.v1, b0, 0);
            b1 = v_f32_mac_b(f2.v2, w.v2, b1, 0);
          }
          const bfloat128 old_s2 = s_vlm[2];
          s_vlm[0] = old_s2;
          s_vlm[1] = x0b;
          s_vlm[2] = x1b;
          {
            const float128 w = v_convert_bf16_to_f32_all_b(w_vlm[2]);
            const float128 f2 = v_convert_bf16_to_f32_all_b(old_s2);
            const float128 f3 = v_convert_bf16_to_f32_all_b(x0b);
            a0 = v_f32_mac_b(f2.v1, w.v1, a0, 0);
            a1 = v_f32_mac_b(f2.v2, w.v2, a1, 0);
            b0 = v_f32_mac_b(f3.v1, w.v1, b0, 0);
            b1 = v_f32_mac_b(f3.v2, w.v2, b1, 0);
          }
          {
            const float128 w = v_convert_bf16_to_f32_all_b(w_vlm[3]);
            const float128 f3 = v_convert_bf16_to_f32_all_b(x0b);
            const float128 f4 = v_convert_bf16_to_f32_all_b(x1b);
            a0 = v_f32_mac_b(f3.v1, w.v1, a0, 0);
            a1 = v_f32_mac_b(f3.v2, w.v2, a1, 0);
            b0 = v_f32_mac_b(f4.v1, w.v1, b0, 0);
            b1 = v_f32_mac_b(f4.v2, w.v2, b1, 0);
          }
          float64 sig0, sig1, sig2, sig3;
          TPC_SIGMOID_F32_QUAD(a0, a1, b0, b1, sig0, sig1, sig2, sig3);
          v_bf16_st_tnsr((int5){c0, t,     0, 0, 0}, out_y,
                         convert_float128_to_bfloat128((float128){a0 * sig0, a1 * sig1}, SW_RHNE));
          v_bf16_st_tnsr((int5){c0, t + 1, 0, 0, 0}, out_y,
                         convert_float128_to_bfloat128((float128){b0 * sig2, b1 * sig3}, SW_RHNE));
        }
      }

      for (; t < t_end; ++t) {
        const bfloat128 xtb = load_bf16(in_x, (int5){c0, t, 0, 0, 0}, valid);
        const float128 w0 = v_convert_bf16_to_f32_all_b(w_vlm[0]);
        const float128 w1 = v_convert_bf16_to_f32_all_b(w_vlm[1]);
        const float128 w2 = v_convert_bf16_to_f32_all_b(w_vlm[2]);
        const float128 w3 = v_convert_bf16_to_f32_all_b(w_vlm[3]);
        const float128 s0 = v_convert_bf16_to_f32_all_b(s_vlm[0]);
        const float128 s1 = v_convert_bf16_to_f32_all_b(s_vlm[1]);
        const float128 s2 = v_convert_bf16_to_f32_all_b(s_vlm[2]);
        const float128 xt = v_convert_bf16_to_f32_all_b(xtb);
        float64 y0 = v_f32_mac_b(s0.v1, w0.v1, (float64)0.0f, 0);
        float64 y1 = v_f32_mac_b(s0.v2, w0.v2, (float64)0.0f, 0);
        y0 = v_f32_mac_b(s1.v1, w1.v1, y0, 0);
        y1 = v_f32_mac_b(s1.v2, w1.v2, y1, 0);
        y0 = v_f32_mac_b(s2.v1, w2.v1, y0, 0);
        y1 = v_f32_mac_b(s2.v2, w2.v2, y1, 0);
        y0 = v_f32_mac_b(xt.v1, w3.v1, y0, 0);
        y1 = v_f32_mac_b(xt.v2, w3.v2, y1, 0);
        if (apply_silu != 0) {
          y0 = y0 * tpc_sigmoid_f32_safe(y0);
          y1 = y1 * tpc_sigmoid_f32_safe(y1);
        }
        store_f32_as_bf16(out_y, (int5){c0, t, 0, 0, 0}, (float128){y0, y1}, valid);
        s_vlm[0] = s_vlm[1];
        s_vlm[1] = s_vlm[2];
        s_vlm[2] = xtb;
      }
    }
  }
}
