// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Gaudi 2 TPC-C fused Engram conditional-memory residual gate kernel (BF16).
//
// Fuses host-RAM N-gram memory vectors prefetched via Direct-SCAL async PDMA H2D into
// the residual hidden stream:
//
//   gate[t]      = sigmoid( dot(h_in[t, :], k_engram[t, :]) * inv_sqrt_d )
//   h_out[t, d]  = h_in[t, d] + gate[t] * v_engram[t, d]
//
// Zero SFU LUT usage (pure-VPU Cody-Waite + Newton-Raphson sigmoid via `tpc_math_safe.h`)
// so the full 64 KiB VLM stays unlocked on Gaudi 2. Supports arbitrary hidden dimension D
// (fast aligned 128-BF16 path + partial tail) and in-place aliasing (`h_out == h_in`).
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c engram_gate_fuse_bf16.c
//
// Tensor 0 (h_in):     BF16 [D, T]  residual hidden state input
// Tensor 1 (k_engram): BF16 [D, T]  host-PDMA-prefetched Engram key vector
// Tensor 2 (v_engram): BF16 [D, T]  host-PDMA-prefetched Engram value vector
// Tensor 3 (h_out):    BF16 [D, T]  fused residual hidden state output (may alias h_in)
// SRF 0 (num_tokens):  int          active token rows T
// SRF 1 (inv_sqrt_d):  float        1.0f / sqrt((float)D) scaling factor

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly reduction (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
static inline float64 banz_reduce_add_f32_nolut(float64 x) {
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

void main(tensor h_in,
          tensor k_engram,
          tensor v_engram,
          tensor h_out,
          int num_tokens,
          float inv_sqrt_d) {
  const int hidden_dim = get_dim_size(h_in, 0);
  const int eff_tokens = s_i32_min(num_tokens, get_dim_size(h_in, 1));
  if (hidden_dim <= 0 || eff_tokens <= 0) {
    return;
  }
  const int64 lanes = (int64)read_lane_id_4b_b();
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int full_end = hidden_dim & ~127;
  const int tail = hidden_dim - full_end;

  for (int t = idx_start[0]; t < idx_end[0]; ++t) {
    if (t >= eff_tokens) {
      continue;
    }

    // Pass 1: FP32 dot(h_in[t, :], k_engram[t, :]) across D
    float64 acc0 = 0.0f;
    float64 acc1 = 0.0f;

    for (int d = 0; d < full_end; d += 128) {
      const int5 coord = {d, t, 0, 0, 0};
      const bfloat128 h_bf = v_bf16_ld_tnsr_b(coord, h_in);
      const bfloat128 k_bf = v_bf16_ld_tnsr_b(coord, k_engram);
      const float128 hf = v_convert_bf16_to_f32_all_b(h_bf);
      const float128 kf = v_convert_bf16_to_f32_all_b(k_bf);
      acc0 = v_f32_mac_b(hf.v1, kf.v1, acc0, 0);
      acc1 = v_f32_mac_b(hf.v2, kf.v2, acc1, 0);
    }

    if (tail > 0) {
      const int5 coord = {full_end, t, 0, 0, 0};
      const char partial_cnt = (char)(tail - 1);
      const bfloat128 h_bf = v_bf16_ld_tnsr_partial_b(coord, h_in, partial_cnt, 0);
      const bfloat128 k_bf = v_bf16_ld_tnsr_partial_b(coord, k_engram, partial_cnt, 0);
      const float128 hf = convert_bfloat128_to_float128(h_bf, SW_LINEAR);
      const float128 kf = convert_bfloat128_to_float128(k_bf, SW_LINEAR);
      const float64 p0 = v_f32_sel_less_i32_b(lanes, tail, hf.v1 * kf.v1, 0.0f);
      const float64 p1 = v_f32_sel_less_i32_b(lanes + 64, tail, hf.v2 * kf.v2, 0.0f);
      acc0 += p0;
      acc1 += p1;
    }

    // Horizontal 64-lane reduction + pure-VPU sigmoid(dot * inv_sqrt_d)
    const float64 dot_v = banz_reduce_add_f32_nolut(acc0 + acc1);
    const float64 gate_v = tpc_sigmoid_f32_safe(dot_v * inv_sqrt_d);

    // Pass 2: Fused residual update h_out = h_in + gate * v_engram (lane-local fast converts)
    for (int d = 0; d < full_end; d += 128) {
      const int5 coord = {d, t, 0, 0, 0};
      const bfloat128 h_bf = v_bf16_ld_tnsr_b(coord, h_in);
      const bfloat128 v_bf = v_bf16_ld_tnsr_b(coord, v_engram);
      const float128 hf = v_convert_bf16_to_f32_all_b(h_bf);
      const float128 vf = v_convert_bf16_to_f32_all_b(v_bf);
      float128 out_f;
      out_f.v1 = v_f32_mac_b(gate_v, vf.v1, hf.v1, 0);
      out_f.v2 = v_f32_mac_b(gate_v, vf.v2, hf.v2, 0);
      const bfloat128 out_bf = convert_float128_to_bfloat128(out_f, SW_RHNE);
      v_bf16_st_tnsr(coord, h_out, out_bf);
    }

    if (tail > 0) {
      const int5 coord = {full_end, t, 0, 0, 0};
      const char partial_cnt = (char)(tail - 1);
      const bfloat128 h_bf = v_bf16_ld_tnsr_partial_b(coord, h_in, partial_cnt, 0);
      const bfloat128 v_bf = v_bf16_ld_tnsr_partial_b(coord, v_engram, partial_cnt, 0);
      const float128 hf = convert_bfloat128_to_float128(h_bf, SW_LINEAR);
      const float128 vf = convert_bfloat128_to_float128(v_bf, SW_LINEAR);
      float128 out_f;
      out_f.v1 = v_f32_mac_b(gate_v, vf.v1, hf.v1, 0);
      out_f.v2 = v_f32_mac_b(gate_v, vf.v2, hf.v2, 0);
      const bfloat128 out_bf = convert_float128_to_bfloat128(out_f, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial(coord, h_out, out_bf, partial_cnt, 0);
    }
  }
}
