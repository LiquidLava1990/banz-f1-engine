// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Dilated (d=3, k=4) Causal Depthwise 1D Conv + SiLU (BF16)
// for Qwen4-35B-A3B Layer-1 PLE / Engram (`ple.conv1d`, rolling state `[D, 9, B]`).
//
// Taps: `c[t, d] = w[d, 0]*x[t-9, d] + w[d, 1]*x[t-6, d] + w[d, 2]*x[t-3, d] + w[d, 3]*x[t, d]`
// State layout `conv_state [D, 9, B]`: slot 0 = t-9, 1 = t-8, ..., 3 = t-6, ..., 6 = t-3, ..., 8 = t-1.
// Weight layout `weight [D, 4]` (channel-fastest; transpose checkpoint `[8192, 1, 4]` at load time).
//
// Zero SFU LUT usage (`.tpc_metadata[4] == 0x00`), zero `SW_L0CS` on stores, zero `SW_LANE_k`,
// zero VLM spills (keeps all 9 BF16 state tiles directly in VRF registers).
//
// Tensor 0 (in_x):       BF16 [D, T, B]
// Tensor 1 (weight):     BF16 [D, 4]      (row 0=t-9, row 1=t-6, row 2=t-3, row 3=t)
// Tensor 2 (conv_state): BF16 [D, 9, B]   rolling state updated according to SRF 3 (`commit_mode`)
// Tensor 3 (out_y):      BF16 [D, T, B]   (may alias in_x)
// SRF 0 (apply_silu):    int              non-zero applies SiLU(y) = y * sigmoid(y)
// SRF 1 (has_init_state):int              non-zero loads initial 9-slot state (else zero-init)
// SRF 2 (seq_len):       int              <= 0 defaults to dim1(in_x)
// SRF 3 (commit_mode):   int              internal Qwen4 P1-1 speculative rollback control (4 SRFs total).
//                                         REQUIRED: ALL callers MUST pass all 4 SRFs explicitly
//                                         (set commit_mode = 0 for normal commit-all). `scal_packets.cpp`
//                                         sets `num_valid_srfs = n`, so omitting SRF 3 leaves HW SRF 3
//                                         unloaded with stale data from the previous kernel!
//                                           0   = commit all T tokens (normal full-step commit)
//                                          <0   = dry verify (leave conv_state completely untouched!)
//                                          k>0  = commit exact 9-token ring after token min(k, T) - 1
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c qwen4_ple_conv1d_d3_bf16.c -o qwen4_ple_conv1d_d3_bf16.o

#include "../common/tpc_math_safe.h"

static inline bfloat128 ple_ld_bf16(tensor t, int5 pos, int valid) {
  return (valid == 128)
             ? v_bf16_ld_tnsr_b(pos, t)
             : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
}

static inline void ple_st_bf16(tensor t, int5 pos, bfloat128 v, int valid) {
  if (valid == 128) {
    v_bf16_st_tnsr(pos, t, v);
  } else {
    v_bf16_st_tnsr_partial(pos, t, v, (char)(valid - 1), 0);
  }
}

void main(tensor in_x,
          tensor weight,
          tensor conv_state,
          tensor out_y,
          int apply_silu,
          int has_init_state,
          int seq_len,
          int commit_mode) {
  const int channels = s_i32_min(get_dim_size(in_x, 0),
                                 s_i32_min(get_dim_size(weight, 0),
                                           s_i32_min(get_dim_size(conv_state, 0), get_dim_size(out_y, 0))));
  const int max_t = s_i32_min(get_dim_size(in_x, 1), get_dim_size(out_y, 1));
  const int T = (seq_len > 0) ? s_i32_min(seq_len, max_t) : max_t;
  const int in_b = s_i32_max(1, get_dim_size(in_x, 2));
  const int st_b = s_i32_max(1, get_dim_size(conv_state, 2));
  const int B = s_i32_min(in_b, st_b);
  if (channels <= 0 || T <= 0 || B <= 0 ||
      get_dim_size(weight, 1) < 4 || get_dim_size(conv_state, 1) < 9) {
    return;
  }

  // ABI-safe rollback target: 0 = dry verify (no state store), 1..T = snapshot after token commit_k-1.
  const int commit_k = (commit_mode < 0)
                           ? 0
                           : ((commit_mode == 0 || commit_mode >= T) ? T : commit_mode);

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int t_end  = s_i32_min(end[0], (channels + 127) >> 7);
  const int b_end  = s_i32_min(s_i32_max(end[1], (begin[1] == 0) ? 1 : begin[1]), B);
  const bfloat128 zero_bf = (bfloat128)0;

  #pragma clang loop unroll(disable)
  for (int b = begin[1]; b < b_end; ++b) {
    #pragma clang loop unroll(disable)
    for (int tile = begin[0]; tile < t_end; ++tile) {
      const int c0 = tile << 7;
      const int valid = s_i32_min(128, channels - c0);
      if (valid <= 0) continue;

      const float128 w0 = v_convert_bf16_to_f32_all_b(ple_ld_bf16(weight, (int5){c0, 0, 0, 0, 0}, valid));
      const float128 w1 = v_convert_bf16_to_f32_all_b(ple_ld_bf16(weight, (int5){c0, 1, 0, 0, 0}, valid));
      const float128 w2 = v_convert_bf16_to_f32_all_b(ple_ld_bf16(weight, (int5){c0, 2, 0, 0, 0}, valid));
      const float128 w3 = v_convert_bf16_to_f32_all_b(ple_ld_bf16(weight, (int5){c0, 3, 0, 0, 0}, valid));

      bfloat128 s0 = zero_bf, s1 = zero_bf, s2 = zero_bf;
      bfloat128 s3 = zero_bf, s4 = zero_bf, s5 = zero_bf;
      bfloat128 s6 = zero_bf, s7 = zero_bf, s8 = zero_bf;
      if (has_init_state != 0) {
        s0 = ple_ld_bf16(conv_state, (int5){c0, 0, b, 0, 0}, valid);
        s1 = ple_ld_bf16(conv_state, (int5){c0, 1, b, 0, 0}, valid);
        s2 = ple_ld_bf16(conv_state, (int5){c0, 2, b, 0, 0}, valid);
        s3 = ple_ld_bf16(conv_state, (int5){c0, 3, b, 0, 0}, valid);
        s4 = ple_ld_bf16(conv_state, (int5){c0, 4, b, 0, 0}, valid);
        s5 = ple_ld_bf16(conv_state, (int5){c0, 5, b, 0, 0}, valid);
        s6 = ple_ld_bf16(conv_state, (int5){c0, 6, b, 0, 0}, valid);
        s7 = ple_ld_bf16(conv_state, (int5){c0, 7, b, 0, 0}, valid);
        s8 = ple_ld_bf16(conv_state, (int5){c0, 8, b, 0, 0}, valid);
      }

      #pragma clang loop unroll(disable)
      for (int t = 0; t < T; ++t) {
        const bfloat128 xt_bf = ple_ld_bf16(in_x, (int5){c0, t, b, 0, 0}, valid);
        const float128 f0 = v_convert_bf16_to_f32_all_b(s0);
        const float128 f1 = v_convert_bf16_to_f32_all_b(s3);
        const float128 f2 = v_convert_bf16_to_f32_all_b(s6);
        const float128 f3 = v_convert_bf16_to_f32_all_b(xt_bf);

        float64 y0 = f0.v1 * w0.v1;
        float64 y1 = f0.v2 * w0.v2;
        y0 = v_f32_mac_b(f1.v1, w1.v1, y0, 0);
        y1 = v_f32_mac_b(f1.v2, w1.v2, y1, 0);
        y0 = v_f32_mac_b(f2.v1, w2.v1, y0, 0);
        y1 = v_f32_mac_b(f2.v2, w2.v2, y1, 0);
        y0 = v_f32_mac_b(f3.v1, w3.v1, y0, 0);
        y1 = v_f32_mac_b(f3.v2, w3.v2, y1, 0);

        if (apply_silu != 0) {
          #pragma clang loop unroll(disable)
          for (int hi = 0; hi < 2; ++hi) {
            const float64 yh = (hi == 0) ? y0 : y1;
            const float64 sy = yh * tpc_sigmoid_f32_safe(yh);
            if (hi == 0) y0 = sy;
            else         y1 = sy;
          }
        }

        const bfloat128 obf = convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);
        ple_st_bf16(out_y, (int5){c0, t, b, 0, 0}, obf, valid);

        s0 = s1; s1 = s2; s2 = s3;
        s3 = s4; s4 = s5; s5 = s6;
        s6 = s7; s7 = s8; s8 = xt_bf;

        // Zero extra VRF registers (0 spills): snapshot ring inline right after token `commit_k - 1`.
        // When `commit_k == 0` (`commit_mode < 0`), `t + 1 >= 1 != 0`, so `conv_state` is untouched.
        if (t + 1 == commit_k) {
          ple_st_bf16(conv_state, (int5){c0, 0, b, 0, 0}, s0, valid);
          ple_st_bf16(conv_state, (int5){c0, 1, b, 0, 0}, s1, valid);
          ple_st_bf16(conv_state, (int5){c0, 2, b, 0, 0}, s2, valid);
          ple_st_bf16(conv_state, (int5){c0, 3, b, 0, 0}, s3, valid);
          ple_st_bf16(conv_state, (int5){c0, 4, b, 0, 0}, s4, valid);
          ple_st_bf16(conv_state, (int5){c0, 5, b, 0, 0}, s5, valid);
          ple_st_bf16(conv_state, (int5){c0, 6, b, 0, 0}, s6, valid);
          ple_st_bf16(conv_state, (int5){c0, 7, b, 0, 0}, s7, valid);
          ple_st_bf16(conv_state, (int5){c0, 8, b, 0, 0}, s8, valid);
        }
      }
    }
  }
}
