// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Rescaled Clamped SwiGLU * top_w + Dynamic Per-Row FP8_143 Quantizer
// for TP4 SRAM Ping-Pong MoE (`banz_dsv4_sram_swiglu_f8.c`).
//
// Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill (< 32 KiB .text,
// 4.5 KiB VLM -> small_vlm = 1 safe):
//   - Grid `{k_chunk, 1, 1}`: each work-item `k` owns ALL active token rows `m in [0, cnt)` of
//     compact expert slot `meta_k = k_off + k`. Because one expert's `act_exp[:, :, e]` occupies
//     `576 * 8 = 4,608 B = 18 * 256 B` and `exp_as[:, e]` occupies `256 B`, ALL stores across
//     all 24 TPCs are strictly 256B-cacheline-disjoint (zero cross-TPC L0D hazard on K=576!).
//   - Consumes Banz's native LINEAR BF16 `moe_y_w13 [2*I, M_cap, K_y]` (`[0..I-1]` = gate,
//     `[I..2*I-1]` = up) and LINEAR FP32 `c_scale_w13 [2*I, E_all]` (NOT 256-col interleaved BF16).
//   - Evaluates bit-exact post-MME rescale, clamped SiLU(gate) * up * top_w, optional block-32
//     E4M3FN UE8M0 fake-quant (`flags & 1`), and round-to-odd dynamic per-row FP8_143 quantization
//     matching `banz_dsv4_dec_rmw_2op_f8.c`.
//   - Supports BOTH 2D `exp_as [64, k_sram]` (1 vector store per expert) and 3D `exp_as [64, M_cap, k_sram]`,
//     and BOTH full `moe_y_w13 [1152, 8, k_sram]` and staged `moe_y_w13 [1152, 8, k_chunk]`.
//
// Tensor Bindings (8 tensors, dim 0 fastest):
//   0  t_y_w13       BF16    [2*I, M_cap, K_y]    linear MME w13 output (I=576 -> 2*I=1152)
//   1  t_cscale_w13  F32     [2*I, E_all]         linear FP32 per-channel scales (`cs13`)
//   2  t_exp_cnt     I32     [64, k_sram]         active token count per compact slot e
//   3  t_exp_tw      F32     [64, k_sram]         lane m = routing weight (dim0 >= 64)
//   4  t_exp_sx      F32     [64, k_sram]         lane m = input activation FP8 scale (dim0 >= 64)
//   5  t_exp_meta    I32     [64, 2]              row 0: global/layer expert id g_e, row 1: slot e (or -1)
//   6  t_act_exp     FP8/U8  [I, M_cap, k_sram]   output linear FP8_143 activations (`[576, 8, 36]`)
//   7  t_exp_as      F32     [64, k_sram] or [64, M_cap, k_sram]  output per-row FP8 scales
//
// Scalar SRFs (4):
//   SRF 0 (limit):   float  SwiGLU clip limit (10.0f for DSv4.1; <= 0 disables clamp)
//   SRF 1 (k_off):   int    starting slot offset in `t_exp_meta` (0 for full sweep, 4*b for staged)
//   SRF 2 (k_chunk): int    number of slots covered by this launch (36 full or 4 per W13 stage)
//   SRF 3 (flags):   int    bit 0: apply block-32 E4M3FN UE8M0 fake-quant after SwiGLU
//                           bit 1: skip exp_tw multiply (default 0 applies tw inside SwiGLU)
//
// Grid Geometry:
//   grid_size = {k_chunk, 1, 1}, box_size = {1, 1, 1}.

#include "tpc_math_safe.h"

#define SWF8_FP8_MAX      240.0f
#define SWF8_INV_FP8_MAX  (1.0f / 240.0f)
#define SWF8_AMAX_FLOOR   1.0e-30f
#define SWF8_VLM_VECS     18   // 18 x 256 B = 4.5 KiB VLM (supports I <= 2304; small_vlm = 1 safe)
#define SWF8_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

static __local__ bfloat128 g_swf8_act[SWF8_VLM_VECS];

static inline int swf8_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float swf8_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline bfloat128 swf8_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 swf8_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline uint64 swf8_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

static inline float64 swf8_all_max(float64 x, uint64 bm) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, SWF8_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, x));
}

// Pure-VPU positive-input reciprocal (0 SFU LUTs, <= 1 ULP).
static inline float64 swf8_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return y;
}

// 2-way interleaved pure-VPU sigmoid(x) (0 SFU LUTs, max_rel <= 8.86e-8).
static inline float128 swf8_sigmoid_pair(float64 x0, float64 x1) {
  const uint64 ab0 = (uint64)x0 & 0x7FFFFFFFu;
  const uint64 ab1 = (uint64)x1 & 0x7FFFFFFFu;
  float64 e0, e1;
  TPC_EXP_NEG_F32_PAIR(-(float64)ab0, -(float64)ab1, e0, e1);
  const float64 d0 = 1.0f + e0;
  const float64 d1 = 1.0f + e1;
  float64 y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d0);
  float64 y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d1);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  const float64 r0 = v_f32_sel_geq_f32_b(x0, 0.0f, y0, e0 * y0);
  const float64 r1 = v_f32_sel_geq_f32_b(x1, 0.0f, y1, e1 * y1);
  float128 res;
  res.v1 = v_f32_sel_grt_u32_b(ab0, 0x7F800000u, x0, r0);
  res.v2 = v_f32_sel_grt_u32_b(ab1, 0x7F800000u, x1, r1);
  return res;
}

// Linear post-MME rescale: bf16_rhne((fp32(raw) * col_scale) * row_scale).
static inline float128 swf8_rescale_to_f32(bfloat128 raw, float64 cs0, float64 cs1, float64 rs) {
  const float128 f  = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const bfloat128 b = convert_float128_to_bfloat128(
      (float128){(f.v1 * cs0) * rs, (f.v2 * cs1) * rs}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR);
}

static inline bfloat128 swf8_fq_b32_128(bfloat128 v, uint64 bm) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a  = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t  = v_f32_mov_group_b(a, 0xFFFFFFFFu, SWF8_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x04040404u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x02020202u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x01010101u), 0, t);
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

static inline bfloat128 swf8_rto_bf16(bfloat128 x, float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -SWF8_FP8_MAX), SWF8_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -SWF8_FP8_MAX), SWF8_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

void main(tensor t_y_w13, tensor t_cscale_w13, tensor t_exp_cnt, tensor t_exp_tw,
          tensor t_exp_sx, tensor t_exp_meta, tensor t_act_exp, tensor t_exp_as,
          float limit, int k_off, int k_chunk, int flags) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int kc  = (k_chunk > 0) ? k_chunk : 1;
  const int k_end = s_i32_min(en[0], kc);
  if (st[0] >= k_end) return;

  const int inter      = get_dim_size(t_act_exp, 0);
  const int m_cap      = get_dim_size(t_act_exp, 1);
  const int n_ch       = inter >> 7;
  const int has_tail64 = ((inter & 127) == 64) ? 1 : 0;
  if (inter <= 0 || (inter & 63) != 0 || (n_ch + has_tail64) > SWF8_VLM_VECS) return;

  const int meta_lim    = get_dim_size(t_exp_meta, 0);
  const int y_dim2      = get_dim_size(t_y_w13, 2);
  const int cs_multi    = (get_dim_size(t_cscale_w13, 1) > 1) ? 1 : 0;
  const int as_is_3d    = (get_dim_size(t_exp_as, 2) > 1) ? 1 : 0;
  const int apply_q32   = flags & 1;
  const int use_tw      = ((flags >> 1) & 1) ? 0 : 1;
  const int do_clip     = (limit > 0.0f) ? 1 : 0;
  const float nlim      = -limit;
  const uint64 bm       = swf8_base_xor_mask();
  const int64 lanes     = (int64)read_lane_id_4b_b();
  const bfloat128 zbf   = (bfloat128)(bf16)0.0f;

  #pragma clang loop unroll(disable)
  for (int k = st[0]; k < k_end; ++k) {
    const int meta_k = k_off + k;
    if (meta_k < 0 || meta_k >= meta_lim) continue;

    const int e = swf8_ld_i32_2d(t_exp_meta, meta_k, 1);
    if (e < 0) continue;
    const int g_e = swf8_ld_i32_2d(t_exp_meta, meta_k, 0);
    if (g_e < 0) continue;

    int cnt = swf8_ld_i32_2d(t_exp_cnt, 0, e);
    if (cnt <= 0) continue;
    if (cnt > m_cap) cnt = m_cap;

    const int e_cs = cs_multi ? g_e : 0;
    const int y_k  = (meta_k < y_dim2) ? meta_k : k;
    float64 v_as   = (float64)0.0f;

    #pragma clang loop unroll(disable)
    for (int m = 0; m < cnt; ++m) {
      const float64 xs = (float64)swf8_ld_f32_2d(t_exp_sx, m, e);
      const float64 rw = use_tw ? (float64)swf8_ld_f32_2d(t_exp_tw, m, e) : (float64)1.0f;
      bfloat128 vmax_bf = zbf;

      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < n_ch; ++ci) {
        const int c0 = ci << 7;
        const float64 gcs0 = v_f32_ld_tnsr_b((int5){c0,      e_cs, 0, 0, 0}, t_cscale_w13, 0);
        const float64 gcs1 = v_f32_ld_tnsr_b((int5){c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
        float128 g = swf8_rescale_to_f32(
            v_bf16_ld_tnsr_b((int5){c0, m, y_k, 0, 0}, t_y_w13, SW_L0CS), gcs0, gcs1, xs);
        if (do_clip) {
          g.v1 = v_f32_min_b(g.v1, limit);
          g.v2 = v_f32_min_b(g.v2, limit);
        }

        const float128 sg = swf8_sigmoid_pair(g.v1, g.v2);
        const float64 s0  = g.v1 * sg.v1;
        const float64 s1  = g.v2 * sg.v2;

        // Note: `inter + c0` is 128B-aligned (not 256B) for I=576 -> keep L0-cached (0, no SW_L0CS).
        const float64 ucs0 = v_f32_ld_tnsr_b((int5){inter + c0,      e_cs, 0, 0, 0}, t_cscale_w13, 0);
        const float64 ucs1 = v_f32_ld_tnsr_b((int5){inter + c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
        float128 u = swf8_rescale_to_f32(
            v_bf16_ld_tnsr_b((int5){inter + c0, m, y_k, 0, 0}, t_y_w13, 0), ucs0, ucs1, xs);
        if (do_clip) {
          u.v1 = v_f32_max_b(v_f32_min_b(u.v1, limit), nlim);
          u.v2 = v_f32_max_b(v_f32_min_b(u.v2, limit), nlim);
        }

        float128 h = {s0 * u.v1, s1 * u.v2};
        if (use_tw) {
          h.v1 = rw * h.v1;
          h.v2 = rw * h.v2;
        }

        bfloat128 b = convert_float128_to_bfloat128(h, SW_LINEAR | SW_RHNE);
        if (apply_q32) {
          b = swf8_fq_b32_128(swf8_sanitize_bf16(b), bm);
        }
        b = swf8_sanitize_bf16(b);
        g_swf8_act[ci] = b;
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(b));
      }

      if (has_tail64) {
        const int c0 = n_ch << 7;
        const float64 zf   = (float64)0.0f;
        const float64 gcs0 = v_f32_ld_tnsr_b((int5){c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
        float128 g = swf8_rescale_to_f32(
            v_bf16_ld_tnsr_b((int5){c0, m, y_k, 0, 0}, t_y_w13, 0), gcs0, zf, xs);
        if (do_clip) g.v1 = v_f32_min_b(g.v1, limit);
        const float128 sg = swf8_sigmoid_pair(g.v1, zf);
        const float64 s0  = g.v1 * sg.v1;

        const float64 ucs0 = v_f32_ld_tnsr_b((int5){inter + c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
        float128 u = swf8_rescale_to_f32(
            v_bf16_ld_tnsr_b((int5){inter + c0, m, y_k, 0, 0}, t_y_w13, 0), ucs0, zf, xs);
        if (do_clip) u.v1 = v_f32_max_b(v_f32_min_b(u.v1, limit), nlim);

        float128 h = {use_tw ? (rw * (s0 * u.v1)) : (s0 * u.v1), zf};
        bfloat128 b = convert_float128_to_bfloat128(h, SW_LINEAR | SW_RHNE);
        if (apply_q32) {
          b = swf8_fq_b32_128(swf8_sanitize_bf16(b), bm);
        }
        b = swf8_sanitize_bf16(b);
        g_swf8_act[n_ch] = b;
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(b));
      }

      const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
      const float64 amax = swf8_sanitize_f32(swf8_all_max(v_f32_max_b(vf.v1, vf.v2), bm));
      const float64 sc   = v_f32_max_b(amax, SWF8_AMAX_FLOOR) * SWF8_INV_FP8_MAX;
      const float64 isc  = swf8_rcp_pos(sc);

      if (as_is_3d) {
        v_f32_st_tnsr((int5){0, m, e, 0, 0}, t_exp_as, sc, 0);
      } else {
        v_as = v_f32_sel_eq_i32_b(lanes, m, sc, v_as);
      }

      #pragma clang loop unroll(disable)
      for (int ci = 0; ci < n_ch + has_tail64; ++ci) {
        g_swf8_act[ci] = swf8_rto_bf16(g_swf8_act[ci], isc);
      }

      #pragma clang loop unroll(disable)
      for (int ci = 0; ci + 1 < n_ch; ci += 2) {
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){g_swf8_act[ci], g_swf8_act[ci + 1]}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr((int5){ci << 7, m, e, 0, 0}, t_act_exp, mf, 0);
      }
      if (n_ch & 1) {
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){g_swf8_act[n_ch - 1], zbf}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr_partial((int5){(n_ch - 1) << 7, m, e, 0, 0}, t_act_exp, mf, 127, 0, 0);
      }
      if (has_tail64) {
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){g_swf8_act[n_ch], zbf}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr_partial((int5){n_ch << 7, m, e, 0, 0}, t_act_exp, mf, 63, 0, 0);
      }
    }

    if (!as_is_3d) {
      v_f32_st_tnsr((int5){0, e, 0, 0, 0}, t_exp_as, v_as, 0);
    }
  }
}
