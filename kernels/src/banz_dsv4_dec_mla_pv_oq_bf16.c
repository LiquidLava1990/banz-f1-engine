// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused MLA Decode PV Finalize + Inverse RoPE + O-Group FP8_143 Quant
// (`banz_dsv4_dec_mla_pv_oq_bf16.c`).
//
// Pure-VPU, zero-LUT, zero-.rodata, zero-spill (< 16 KiB .text, 8 KiB VLM -> small_vlm = 1 safe)
// fused attention epilogue eliminating the BF16 O round-trip and separate `o_rope_inv` +
// `oa_quant` launches across all 40 decode layers:
//   - Scales FP32 MME `PV` tile (`[512, 16*R]`) by pre-inverted `inv_l` (or pure-VPU `1/l`
//     when `flags & 8`), optionally merging window `O_acc` (`[512, 16*R]`) when `flags & 1`
//     (with optional `alpha` rescale factor when `flags & 16`).
//   - Applies tail-64 inverse RoPE using `banz-f1`'s standard `[128, max_pos]` cos/sin table
//     (bypassable via `flags & 2`), plus optional block-32 E4M3FN UE8M0 fake-quant (`flags & 4`).
//   - Computes exact per-(row, group) dynamic `FP8_143` row scale (`max(amax, 1e-30f) / 240.0f`)
//     and emits single-rounded round-to-odd BF16 -> RHNE `FP8_143` (`<= 240.0f`, zero `exp==15`)
//     directly into `[4096, 2, R]` (3D BGEMM layout, default) or split `[4096, R]` g0 + g1
//     (`flags & 32`), plus `[R, 2]` FP32 `row_scale`.
//
// Tensor Bindings (9 tensors, dim 0 fastest):
//   0  t_pv          FP32    [512, 16*R]           final PV tile from MME in SRAM/HBM
//   1  t_o_acc       FP32    [512, 16*R]           window O_acc (unread when (flags & 1) == 0)
//   2  t_alpha       FP32    [16*R] or [1, 16*R]   O_acc rescale (unread unless (flags & 17) == 17)
//   3  t_inv_l       FP32    [16*R] or [1, 16*R]   pre-inverted 1/l (or raw l if flags & 8)
//   4  t_positions   I32     [R]                   query positions (< 0 or >= max_pos skips RoPE)
//   5  t_rope_tab    FP32    [128, max_pos]        [0..63] cos, [64..127] sin, right-aligned
//   6  t_o_f8        FP8_143 [4096, 2, R]          default 3D O-group FP8 (or [4096, R] g0 if flags & 32)
//   7  t_o_row_scale FP32    [R, 2]                per-(row, group) FP32 scale written at {r, g}
//   8  t_o_g1_f8     FP8_143 [4096, R]             group 1 FP8 (ONLY accessed when flags & 32)
//
// Scalar SRFs (2):
//   SRF 0 (flags):    int  bit 0: merge O_acc + PV (0 = single-tile window-only PV * inv_l)
//                          bit 1: skip inverse RoPE (0 = apply tail-64 inverse RoPE)
//                          bit 2: apply block-32 E4M3FN UE8M0 fake-quant before FP8_143 quant
//                          bit 3: t_inv_l holds raw l (compute pure-VPU 1 / max(l, 1e-30f))
//                          bit 4: when bit 0 set, multiply O_acc by t_alpha before adding PV
//                          bit 5: split 2D outputs t_o_f8 [4096, R] (g0) + t_o_g1_f8 [4096, R] (g1)
//   SRF 1 (rope_dim): int  RoPE tail dims (<= 0 defaults to 64; clamped to [0, 128])
//
// Grid Geometry:
//   dim 0 = item in [0, 2*R) where r = item >> 1, g = item & 1.
//   Recommended grid_size = {2*R, 1, 1}, box_size = {ceil((2*R) / 24), 1, 1}.

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define PVOQ_FP8_MAX      240.0f
#define PVOQ_INV_FP8_MAX  (1.0f / 240.0f)
#define PVOQ_AMAX_FLOOR   1.0e-30f

// 8 heads x 4 bfloat128 chunks = 32 x 256 B = 8 KiB VLM (small_vlm = 1 safe, 0 VLM spills).
static __local__ bfloat128 g_pvoq_buf[32];

static inline float pvoq_ld_scalar(tensor t, int rh, int is_2d) {
  const int5 at = is_2d ? (int5){0, rh, 0, 0, 0} : (int5){rh, 0, 0, 0, 0};
  return s_f32_ld_g(gen_addr(at, t));
}

static inline bfloat128 pvoq_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 pvoq_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 pvoq_all_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, x));
}

// Load 128 linear FP32 elements of PV (+ optional O_acc merge), scale, and convert to linear BF16.
static inline bfloat128 pvoq_finalize_128(tensor t_pv, tensor t_o_acc,
                                          int col, int rh,
                                          float64 inv_l, float64 a_sc,
                                          int merge_oacc) {
  float64 v0 = v_f32_ld_tnsr_b((int5){col,      rh, 0, 0, 0}, t_pv, SW_L0CS) * inv_l;
  float64 v1 = v_f32_ld_tnsr_b((int5){col + 64, rh, 0, 0, 0}, t_pv, SW_L0CS) * inv_l;
  if (merge_oacc) {
    const float64 o0 = v_f32_ld_tnsr_b((int5){col,      rh, 0, 0, 0}, t_o_acc, SW_L0CS);
    const float64 o1 = v_f32_ld_tnsr_b((int5){col + 64, rh, 0, 0, 0}, t_o_acc, SW_L0CS);
    v0 = v_f32_mac_b(o0, a_sc, v0, 0);
    v1 = v_f32_mac_b(o1, a_sc, v1, 0);
  }
  return convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
}

// Tail inverse RoPE on a 128-element linear BF16 chunk matching `banz_dsv4_kv_prep_fused_bf16.c`.
static inline bfloat128 pvoq_inv_rope_128(bfloat128 raw, float64 cv, float64 neg_sv,
                                          int64 lane, int skip_pairs) {
  const float128 x = v_convert_bf16_to_f32_all_b(raw);
  const float64 ev = x.v1 * cv - x.v2 * neg_sv;
  const float64 od = x.v2 * cv + x.v1 * neg_sv;
  float128 y;
  if (skip_pairs > 0) {
    y.v1 = v_f32_sel_less_i32_b(lane, skip_pairs, x.v1, ev);
    y.v2 = v_f32_sel_less_i32_b(lane, skip_pairs, x.v2, od);
  } else {
    y.v1 = ev;
    y.v2 = od;
  }
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

// Exact block-32 E4M3FN UE8M0 fake-quant of one 128-BF16 chunk (pure VPU, 0 LUTs).
static inline bfloat128 pvoq_fq_b32_128(bfloat128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m4, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m2, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m1, 0, t);
  a = v_f32_max_b(a, t);
  const float64 ratio = v_f32_max_b(a, 1.0e-4f) * (1.0f / 448.0f);
  const float64 sc    = (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)sc);
  const float64 a1    = v_f32_min_b(v_f32_abs_b(x.v1 * inv_s), 448.0f);
  const float64 a2    = v_f32_min_b(v_f32_abs_b(x.v2 * inv_s), 448.0f);
  const float64 g1    = v_f32_max_b((float64)((uint64)a1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2    = v_f32_max_b((float64)((uint64)a2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r1    = ((a1 + g1) - g1) * sc;
  const float64 r2    = ((a2 + g2) - g2) * sc;
  x.v1 = v_f32_form_fp_num_b(r1, x.v1, r1, 0);
  x.v2 = v_f32_form_fp_num_b(r2, x.v2, r2, 0);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// Single-rounded FP32 -> round-to-odd BF16 (`<= 240.0f`) matching `banz_dsv4_bf16_to_f8_row.c`.
static inline bfloat128 pvoq_rto_bf16(bfloat128 x, float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -PVOQ_FP8_MAX), PVOQ_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -PVOQ_FP8_MAX), PVOQ_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

void main(tensor t_pv, tensor t_o_acc, tensor t_alpha, tensor t_inv_l,
          tensor t_positions, tensor t_rope_tab,
          tensor t_o_f8, tensor t_o_row_scale, tensor t_o_g1_f8,
          int flags, int rope_dim) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  if (beg[0] >= end[0]) return;

  const int merge_oacc   = flags & 1;
  const int do_inv_rope  = ((flags >> 1) & 1) == 0;
  const int apply_q32_fq = (flags >> 2) & 1;
  const int raw_l        = (flags >> 3) & 1;
  const int use_alpha    = (flags >> 4) & 1;
  const int split_groups = (flags >> 5) & 1;

  const int total_rh = get_dim_size(t_pv, 1);
  const int r_eff    = total_rh >> 4;
  if (r_eff <= 0 || get_dim_size(t_pv, 0) < 512) return;

  const int max_pos = do_inv_rope ? get_dim_size(t_rope_tab, 1) : 0;
  const int pos_len = do_inv_rope ? get_dim_size(t_positions, 0) : 0;
  const int rdim    = (rope_dim <= 0) ? 64 : s_i32_min(rope_dim, 128);
  const int skip_p  = (128 - rdim) >> 1;

  const int inv_l_2d = ((int)get_dim_size(t_inv_l, 0) == 1 && (int)get_dim_size(t_inv_l, 1) >= total_rh);
  const int alpha_2d = (merge_oacc && use_alpha)
                           ? ((int)get_dim_size(t_alpha, 0) == 1 && (int)get_dim_size(t_alpha, 1) >= total_rh)
                           : 0;

  const uchar256 m4   = dsv4_xor_mask(4u);
  const uchar256 m2   = dsv4_xor_mask(2u);
  const uchar256 m1   = dsv4_xor_mask(1u);
  const int64 lane    = (int64)read_lane_id_4b_b();
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;

  int cached_r = -1;
  int cached_do_rp = 0;
  float64 cv = 1.0f;
  float64 neg_sv = 0.0f;

  const int item_end = s_i32_min(end[0], r_eff << 1);
  #pragma clang loop unroll(disable)
  for (int item = beg[0]; item < item_end; ++item) {
    const int r = item >> 1;
    const int g = item & 1;

    if (do_inv_rope && r != cached_r) {
      const int pos = (r < pos_len)
                          ? s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t_positions))
                          : -1;
      cached_do_rp = (pos >= 0 && pos < max_pos);
      if (cached_do_rp) {
        cv     = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, t_rope_tab, 0);
        neg_sv = -v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, t_rope_tab, 0);
      }
      cached_r = r;
    }

    const int row_base = (r << 4) + (g << 3);
    bfloat128 vmax_bf  = zbf;

    #pragma clang loop unroll(disable)
    for (int h = 0; h < 8; ++h) {
      const int rh = row_base + h;
      const int vi = h << 2;

      const float l_s = pvoq_ld_scalar(t_inv_l, rh, inv_l_2d);
      const float64 inv_l = raw_l
                                ? tpc_rcp_nonneg_f32(v_f32_max_b((float64)l_s, PVOQ_AMAX_FLOOR))
                                : (float64)l_s;
      float64 a_sc = inv_l;
      if (merge_oacc && use_alpha) {
        a_sc = (float64)pvoq_ld_scalar(t_alpha, rh, alpha_2d) * inv_l;
      }

      bfloat128 b0 = pvoq_finalize_128(t_pv, t_o_acc, 0,   rh, inv_l, a_sc, merge_oacc);
      bfloat128 b1 = pvoq_finalize_128(t_pv, t_o_acc, 128, rh, inv_l, a_sc, merge_oacc);
      bfloat128 b2 = pvoq_finalize_128(t_pv, t_o_acc, 256, rh, inv_l, a_sc, merge_oacc);
      bfloat128 b3 = pvoq_finalize_128(t_pv, t_o_acc, 384, rh, inv_l, a_sc, merge_oacc);

      if (cached_do_rp) {
        b3 = pvoq_inv_rope_128(b3, cv, neg_sv, lane, skip_p);
      }

      if (apply_q32_fq) {
        b0 = pvoq_fq_b32_128(pvoq_sanitize_bf16(b0), m4, m2, m1);
        b1 = pvoq_fq_b32_128(pvoq_sanitize_bf16(b1), m4, m2, m1);
        b2 = pvoq_fq_b32_128(pvoq_sanitize_bf16(b2), m4, m2, m1);
        b3 = pvoq_fq_b32_128(pvoq_sanitize_bf16(b3), m4, m2, m1);
      }

      b0 = pvoq_sanitize_bf16(b0);
      b1 = pvoq_sanitize_bf16(b1);
      b2 = pvoq_sanitize_bf16(b2);
      b3 = pvoq_sanitize_bf16(b3);

      g_pvoq_buf[vi + 0] = b0;
      g_pvoq_buf[vi + 1] = b1;
      g_pvoq_buf[vi + 2] = b2;
      g_pvoq_buf[vi + 3] = b3;

      const bfloat128 m01 = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
      const bfloat128 m23 = v_bf16_max_b(v_bf16_abs_b(b2), v_bf16_abs_b(b3));
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_max_b(m01, m23));
    }

    const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
    const float64 amax = pvoq_sanitize_f32(pvoq_all_max(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
    const float64 sc   = v_f32_max_b(amax, PVOQ_AMAX_FLOOR) * PVOQ_INV_FP8_MAX;
    const float64 isc  = tpc_rcp_nonneg_f32(sc);
    v_f32_st_tnsr_partial((int5){r, g, 0, 0, 0}, t_o_row_scale, sc, 0, 0, 0);

    #pragma clang loop unroll(disable)
    for (int k = 0; k < 16; ++k) {
      const bfloat128 q0    = pvoq_rto_bf16(g_pvoq_buf[(k << 1) + 0], isc);
      const bfloat128 q1    = pvoq_rto_bf16(g_pvoq_buf[(k << 1) + 1], isc);
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      const int col = k << 8;
      if (split_groups) {
        if (g == 0) {
          v_f8_st_tnsr((int5){col, r, 0, 0, 0}, t_o_f8, mf, 0);
        } else {
          v_f8_st_tnsr((int5){col, r, 0, 0, 0}, t_o_g1_f8, mf, 0);
        }
      } else {
        v_f8_st_tnsr((int5){col, g, r, 0, 0}, t_o_f8, mf, 0);
      }
    }
  }
}
