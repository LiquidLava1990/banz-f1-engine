// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Qwen4 dense-FP8 HC low-rank epilogue (`banz_qwen4_hc_silu_f8_bf16.c`).
//
// Fuses the three standalone decode ops that sit between the dense FP8 `w_down` and `w_up`
// MMEs of every Qwen4 HyperConnection block into ONE launch, bit-identical to the chain
//   1. banz_moe_mme_ops_bf16 mode 2 (num_kb=1, flags=0): per-N-block-128 post-scale
//        h = bf16_rne(mac(raw, w_sc[d/128], 0) * x_sc[t])
//   2. qwen4_hc_ops_bf16 mode 0: silu_scale
//        y = bf16_rne((h * s) * sigmoid(h * s))
//   3. banz_swiglu_f8quant_bf16 mode 2: dynamic per-row FP8_143 quant
//        row_sc[t] = max(absmax(y) / 240, 1e-12);  q = fp8_143(clamp(y / row_sc, +-240))
//
// Tensors:
//   t0 raw    BF16 [D, T]  FP8 MME output (D == 256)
//   t1 w_sc   FP32 [D/128] per-N-block-128 weight scales
//   t2 x_sc   FP32 [T]     activation x-scale of the w_down MME (read only)
//   t3 out    U8   [D, T]  FP8_143 activation for the w_up MME
//   t4 row_sc FP32 [T]     FP8 row scale of `out` (separate buffer: no tensor is both read and written)
// SRFs: s0 = D (must be 256), s1 = silu pre-scale.
// Grid: [1, T], box [1, ceil(T / 24)].
//
// Hygiene: 0 SFU LUTs (pure-VPU sigmoid), no SW_L0CS on stores, all indices bounded by tensor dims.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I. -I../common -c banz_qwen4_hc_silu_f8_bf16.c -o banz_qwen4_hc_silu_f8_bf16.o

#include "../common/tpc_math_safe.h"

static inline float64 hsf_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 hsf_reduce_max_f32(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline bfloat128 hsf_scale_clamp_bf16(float64 v_ev, float64 v_od, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v_ev * isc, -240.0f), 240.0f);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v_od * isc, -240.0f), 240.0f);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
}

// One 128-column chunk: post-scale -> bf16 -> silu -> bf16 -> f32 (sanitized), mirroring the
// HBM round trips of the three standalone kernels exactly.
static inline float128 hsf_chunk(tensor raw, int col, int r, float ws, float xs, float s) {
  const float64 zf = (float64)0.0f;
  const float128 pf = convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, raw, 0), SW_LINEAR);
  float64 a0 = v_f32_mac_b(pf.v1, (float64)ws, zf, 0);
  float64 a1 = v_f32_mac_b(pf.v2, (float64)ws, zf, 0);
  a0 = a0 * xs;
  a1 = a1 * xs;
  const bfloat128 hbf = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
  const float128 hf = v_convert_bf16_to_f32_all_b(hbf);
  float64 y0 = zf, y1 = zf;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 2; ++k) {
    const float64 z = ((k == 0) ? hf.v1 : hf.v2) * s;
    const float64 y = z * tpc_sigmoid_f32_safe(z);
    if (k == 0) y0 = y;
    else        y1 = y;
  }
  const bfloat128 ybf = convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);
  float128 yf = v_convert_bf16_to_f32_all_b(ybf);
  yf.v1 = hsf_sanitize_f32(yf.v1);
  yf.v2 = hsf_sanitize_f32(yf.v2);
  return yf;
}

void main(tensor raw, tensor w_sc, tensor x_sc, tensor out, tensor row_sc, int d_dim,
          float silu_scale) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  if (d_dim != 256 || begin[0] != 0) return;
  if ((int)get_dim_size(raw, 0) < 256 || (int)get_dim_size(out, 0) < 256 ||
      (int)get_dim_size(w_sc, 0) < 2) {
    return;
  }
  const int rows = s_i32_min(s_i32_min((int)get_dim_size(raw, 1), (int)get_dim_size(out, 1)),
                             s_i32_min((int)get_dim_size(x_sc, 0), (int)get_dim_size(row_sc, 0)));
  if (rows <= 0) return;
  const int r_beg = s_i32_max(begin[1], 0);
  const int r_end = s_i32_min(end[1], rows);
  const float ws0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, w_sc));
  const float ws1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, w_sc));
  const float64 zf = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    const float xs = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, x_sc));
    float128 y0 = {zf, zf};
    float128 y1 = {zf, zf};
    #pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
      const float128 yh = hsf_chunk(raw, h << 7, r, (h == 0) ? ws0 : ws1, xs, silu_scale);
      if (h == 0) y0 = yh;
      else        y1 = yh;
    }
    float64 vmax = zf;
    vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(y0.v1), v_f32_abs_b(y0.v2)));
    vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(y1.v1), v_f32_abs_b(y1.v2)));
    const float64 rmax = hsf_sanitize_f32(hsf_reduce_max_f32(vmax));
    const float64 sc_v = v_f32_max_b(rmax * (1.0f / 240.0f), 1e-12f);
    const float64 isc  = tpc_rcp_nonneg_f32(sc_v);
    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, row_sc, sc_v, 0, 0, 0);
    const bfloat128 q0 = hsf_scale_clamp_bf16(y0.v1, y0.v2, isc);
    const bfloat128 q1 = hsf_scale_clamp_bf16(y1.v1, y1.v2, isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    v_u8_st_tnsr((int5){0, r, 0, 0, 0}, out, (uchar256)mf, 0);
  }
}
