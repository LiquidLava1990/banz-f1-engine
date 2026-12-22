// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Layer-1 PLE Norms & Residual-Add+L1-Norm (`banz_qwen4_ple_fuse_bf16.c`).
//
// Two ultra-compact modes eliminating 2 TPC launches at Layer-1 PLE (Row 5b + 5c):
//   - Mode 0 (`grid = {8, R, 1}`): Disjoint owners combine `norm_key` (s=0..3, reading strided
//     `ple_k_in` -> contiguous `ple_k_out`) and `norm_query` (s=4..7, reading `h_res` -> `ple_qn`).
//   - Mode 1 (`grid = {4, R, 1}`): Combines `ple_fuse_add` (`h_res = bf16_rhne(gv + conv + h_res)`)
//     and Layer-1 `attn_hc.hc_norm` (`h_norm = grouped_rmsnorm_1p(h_res, gamma)`) in ONE pass!
//
// Preserves exact 0-ULP rounding boundaries of `qwen4_hc_ops_bf16.c` Mode 7 and
// `qwen4_ple_gate_bf16.c` Mode 1.
//
// Tensors (6 tensors):
//   Mode 0:
//     t0 a_in   BF16 [4*H, R]  ple_k (strided dim1_stride OK, e.g. 10240 for joined PLE K/V)
//     t1 b_in   BF16 [4*H, R]  h_res
//     t2 g_a    BF16 [4*H]     ple_w.norm_key
//     t3 g_b    BF16 [4*H]     ple_w.norm_query
//     t4 out_a  BF16 [4*H, R]  S.ple_k (contiguous 8192)
//     t5 out_b  BF16 [4*H, R]  S.ple_qn (contiguous 8192)
//   Mode 1:
//     t0 a_in   BF16 [4*H, R]  S.ple_gv
//     t1 b_in   BF16 [4*H, R]  S.ple_conv
//     t2 g_a    BF16 [4*H, R]  S.h_res (in-place read; aliases out_a safely per stream)
//     t3 g_b    BF16 [4*H]     layers[1].attn_hc.hc_norm gamma
//     t4 out_a  BF16 [4*H, R]  S.h_res (updated residual)
//     t5 out_b  BF16 [4*H, R]  S.h_norm (Layer-1 normalized input)
//
// SRFs (4 scalars):
//   0: mode   (int)   0 = dual_norm_kq, 1 = fuse_add_l1_norm
//   1: H      (int)   per-stream dim (2048; H > 0, H % 128 == 0)
//   2: eps    (float) RMSNorm epsilon (1e-6f)
//   3: w_off  (float) GemmaRMSNorm offset (1.0f)
//
// Hardware hygiene: .text < 12 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 static VLM (`small_vlm = 1` safe), 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

static inline float64 plf_reduce_add_f32(float64 x) {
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

static inline void plf_norm_stream(tensor x_in,
                                   tensor gamma,
                                   tensor y_out,
                                   int base_d,
                                   int r,
                                   int H,
                                   float64 inv_h,
                                   float eps,
                                   float w_off) {
  float128 ss = {(float64)0.0f, (float64)0.0f};
  #pragma clang loop unroll(disable)
  for (int d = 0; d < H; d += 128) {
    const bfloat128 xv = v_bf16_ld_tnsr_b((int5){base_d + d, r, 0, 0, 0}, x_in);
    ss = v_bf16_mac_acc32_b(xv, xv, ss);
  }
  const float64 sum = plf_reduce_add_f32(ss.v1 + ss.v2);
  const float64 inv = tpc_rsqrt_f32_safe(sum * inv_h + eps);
  #pragma clang loop unroll(disable)
  for (int d = 0; d < H; d += 128) {
    const int col = base_d + d;
    const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, x_in));
    const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, gamma));
    const float128 of = {
        (xf.v1 * inv) * (wf.v1 + w_off),
        (xf.v2 * inv) * (wf.v2 + w_off),
    };
    v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, y_out, convert_float128_to_bfloat128(of, SW_RHNE));
  }
}

void main(tensor a_in,
          tensor b_in,
          tensor g_a,
          tensor g_b,
          tensor out_a,
          tensor out_b,
          int mode,
          int H,
          float eps,
          float w_off) {
  if ((unsigned int)mode > 1u || H <= 0 || (H & 127) != 0) return;
  const int H4 = H << 2;
  const int rows = s_i32_min(s_i32_min((int)get_dim_size(a_in, 1), (int)get_dim_size(b_in, 1)),
                             s_i32_min((int)get_dim_size(out_a, 1), (int)get_dim_size(out_b, 1)));
  if (rows <= 0 || (int)get_dim_size(a_in, 0) < H4 || (int)get_dim_size(b_in, 0) < H4 ||
      (int)get_dim_size(out_a, 0) < H4 || (int)get_dim_size(out_b, 0) < H4 ||
      (int)get_dim_size(g_a, 0) < H4 || (int)get_dim_size(g_b, 0) < H4) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], rows);
  if (r_b >= r_e) return;

  const float64 inv_h = tpc_rcp_nonneg_f32((float64)(float)H);

  if (mode == 0) {
    const int s_b = s_i32_max(beg[0], 0);
    const int s_e = s_i32_min(end[0], 8);
    if (s_b >= s_e) return;
    #pragma clang loop unroll(disable)
    for (int r = r_b; r < r_e; ++r) {
      #pragma clang loop unroll(disable)
      for (int u = s_b; u < s_e; ++u) {
        if (u < 4) {
          plf_norm_stream(a_in, g_a, out_a, u * H, r, H, inv_h, eps, w_off);
        } else {
          plf_norm_stream(b_in, g_b, out_b, (u - 4) * H, r, H, inv_h, eps, w_off);
        }
      }
    }
    return;
  }

  // Mode 1: fuse_add (gv + conv + h_res -> out_a) + Layer-1 grouped GemmaRMSNorm -> out_b
  if ((int)get_dim_size(g_a, 1) < rows) return;
  const int s_b = s_i32_max(beg[0], 0);
  const int s_e = s_i32_min(end[0], 4);
  if (s_b >= s_e) return;

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    #pragma clang loop unroll(disable)
    for (int s = s_b; s < s_e; ++s) {
      const int base_d = s * H;
      float128 ss = {(float64)0.0f, (float64)0.0f};
      #pragma clang loop unroll(disable)
      for (int d = 0; d < H; d += 128) {
        const int5 pos = {base_d + d, r, 0, 0, 0};
        const float128 gvf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, a_in));
        const float128 cvf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, b_in));
        const float128 hf  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, g_a));
        const float128 df  = {(gvf.v1 + cvf.v1) + hf.v1, (gvf.v2 + cvf.v2) + hf.v2};
        const bfloat128 h_new = convert_float128_to_bfloat128(df, SW_RHNE);
        v_bf16_st_tnsr(pos, out_a, h_new);
        ss = v_bf16_mac_acc32_b(h_new, h_new, ss);
      }
      const float64 sum = plf_reduce_add_f32(ss.v1 + ss.v2);
      const float64 inv = tpc_rsqrt_f32_safe(sum * inv_h + eps);
      #pragma clang loop unroll(disable)
      for (int d = 0; d < H; d += 128) {
        const int col = base_d + d;
        const int5 pos = {col, r, 0, 0, 0};
        const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, out_a));
        const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, g_b));
        const float128 of = {
            (xf.v1 * inv) * (wf.v1 + w_off),
            (xf.v2 * inv) * (wf.v2 + w_off),
        };
        v_bf16_st_tnsr(pos, out_b, convert_float128_to_bfloat128(of, SW_RHNE));
      }
    }
  }
}
