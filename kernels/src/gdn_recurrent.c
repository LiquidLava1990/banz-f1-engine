// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pure-VPU Gated Delta Net (GDN) linear-attention recurrence entry point
// (scalar per-head decay + asymmetric key/value head GQA, e.g. Qwen4-35B-A3B: 16 K / 32 V heads,
// head_dim=128, FP32 state, plus optional (1+K) CoW per-draft-position state slots).
// Zero SFU LUTs -> full 64 KiB VLM unlocked; strictly < 64 KiB .text.
// Pure-VPU 6-step butterfly add reduction (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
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
#define v_f32_reduce_add(x) banz_reduce_add_f32_nolut(x)

#define GDN_IS_KDA 0
#include "gdn_recurrent_body.h"

void main(tensor q, tensor k, tensor v, tensor a_or_g, tensor b_or_beta,
          tensor A_log, tensor dt_bias, tensor query_start_loc, tensor cache_indices,
          tensor has_initial_state, tensor ssm_in, tensor ssm_out, tensor out,
          tensor cow_slot_table,
          int batch_size, int fuse_gating, int pad_slot_id, float q_scale, int b_stride,
          int cow_mode) {
  gdn_recurrent_kernel_body(
      q, k, v, a_or_g, b_or_beta, A_log, dt_bias, query_start_loc, cache_indices,
      has_initial_state, ssm_in, ssm_out, out, cow_slot_table,
      batch_size, fuse_gating, pad_slot_id, q_scale, b_stride, 0.0f, cow_mode);
}
