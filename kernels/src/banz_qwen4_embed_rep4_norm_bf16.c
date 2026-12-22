// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Qwen4 Input Embedding + 4-Stream Repeat + Layer-0 Grouped GemmaRMSNorm
// (`banz_qwen4_embed_rep4_norm_bf16.c`).
//
// Replaces 3 sequential prologue TPC ops (`embedding_lookup_bf16` + `repeat4` + `grouped_rmsnorm_1p`)
// with ONE launch (`grid = {4, rows, 1}`, `box = {1, ceil(rows / 6), 1}` -> 24 TPCs at rows=8).
// Preserves exact BF16 rounding points and 0-ULP parity with `embedding_lookup_bf16` (OOB clamp
// to [0, vocab-1]) + `qwen4_hc_ops_bf16` Mode 3 & Mode 7.
//
// Tensors (4 tensors):
//   t0 embed_w  BF16  [H, vocab]   embedding table (H = 2048, H % 128 == 0)
//   t1 tok_ids  INT32 [R]          input token IDs
//   t2 gamma    BF16  [4*H]        Layer-0 attn_hc.hc_norm gamma
//   t3 h_res    BF16  [4*H, R]     4-stream repeated residual output
//   t4 h_norm   BF16  [4*H, R]     Layer-0 4-stream GemmaRMSNorm output
//
// SRFs (4 scalars):
//   0: H       (int)   stream hidden dim (2048; H > 0, H % 128 == 0)
//   1: rows    (int)   active rows R (0 infers from tok_ids/h_res/h_norm)
//   2: eps     (float) RMSNorm epsilon (1e-6f)
//   3: w_off   (float) GemmaRMSNorm offset (1.0f)
//
// Hardware hygiene: .text < 8 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 static VLM (`small_vlm = 1` safe), 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

static inline float64 ern_reduce_add_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

void main(tensor embed_w,
          tensor tok_ids,
          tensor gamma,
          tensor h_res,
          tensor h_norm,
          int H,
          int num_rows,
          float eps,
          float w_off) {
  const int vocab = (int)get_dim_size(embed_w, 1);
  if (H <= 0 || (H & 127) != 0 || vocab <= 0) return;
  const int H4 = H << 2;
  if ((int)get_dim_size(embed_w, 0) < H || (int)get_dim_size(gamma, 0) < H4 ||
      (int)get_dim_size(h_res, 0) < H4 || (int)get_dim_size(h_norm, 0) < H4) {
    return;
  }
  const int r_cap = s_i32_min((int)get_dim_size(tok_ids, 0),
                              s_i32_min((int)get_dim_size(h_res, 1), (int)get_dim_size(h_norm, 1)));
  const int R = (num_rows > 0) ? s_i32_min(num_rows, r_cap) : r_cap;
  if (R <= 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int s_b = s_i32_max(beg[0], 0);
  const int s_e = s_i32_min(end[0], 4);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], R);
  if (s_b >= s_e || r_b >= r_e) return;

  const float64 inv_h = tpc_rcp_nonneg_f32((float64)(float)H);

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    int tid = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, tok_ids));
    if (tid < 0) tid = 0;
    if (tid >= vocab) tid = vocab - 1;

    // Pass 1: Read embedding row once, accumulate exact BF16 sum-of-squares, and write
    // this box's owned stream(s) into h_res.
    float128 ss = {(float64)0.0f, (float64)0.0f};
    #pragma clang loop unroll(disable)
    for (int d = 0; d < H; d += 128) {
      const bfloat128 xv = v_bf16_ld_tnsr_b((int5){d, tid, 0, 0, 0}, embed_w);
      ss = v_bf16_mac_acc32_b(xv, xv, ss);
      #pragma clang loop unroll(disable)
      for (int s = s_b; s < s_e; ++s) {
        v_bf16_st_tnsr((int5){s * H + d, r, 0, 0, 0}, h_res, xv);
      }
    }
    const float64 sum = ern_reduce_add_f32(ss.v1 + ss.v2);
    const float64 inv = tpc_rsqrt_f32_safe(sum * inv_h + eps);

    // Pass 2: Normalize each owned stream using its own gamma slice (exact Mode 7 order).
    #pragma clang loop unroll(disable)
    for (int s = s_b; s < s_e; ++s) {
      const int base_d = s * H;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < H; d += 128) {
        const int col = base_d + d;
        const float128 xf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){d, tid, 0, 0, 0}, embed_w));
        const float128 wf = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, gamma));
        const float128 of = {
            (xf.v1 * inv) * (wf.v1 + w_off),
            (xf.v2 * inv) * (wf.v2 + w_off),
        };
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, h_norm, convert_float128_to_bfloat128(of, SW_RHNE));
      }
    }
  }
}
