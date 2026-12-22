// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Per-Row BF16 -> Native `FP8_143` Activation Quantizer
// & Post-MME Per-Row/Per-Channel Rescale Kernel (`banz_dsv4_bf16_to_f8_row.c`).
//
// Companion activation quantizer and post-MME epilogue for DeepSeek-V4.1 native 865-TFLOPS
// `FP8_143` MME GEMMs (both dense `banz_dsv4_mxfp8_to_f8_pc` projections and routed MXFP4
// `banz_dsv4_mxfp4_unpack_sram_f8_pc` experts).
//
// Execution Modes (SRF 0 `mode`):
//   - mode == 0 (Dynamic Per-Row Activation Quantization: BF16 -> FP8_143 + FP32 row_scale):
//       Computes per token row `t`:
//         `amax         = max_{k in [0..K)} |sanitize(x[k, t])|`
//         `row_scale[t] = max(amax, 1e-30f) / 240.0f`
//         `out_f8[k, t] = fp8_143_rhne(clamp(x[k, t] / row_scale[t], -240.0f, 240.0f))`
//       * Caches up to `K <= 6144` BF16 activations in 12 KiB per-TPC VLM (`g_bf16_row[48]`,
//         fits inside even `small_vlm = 1` 16 KiB budget with 0 spills!) for a SINGLE HBM read
//         per row across ALL DeepSeek-V4.1 hidden widths (`512, 576, 1536, 2304, 5120, 6144`).
//       * Clean 2-pass streaming fallback for arbitrary `K > 6144`.
//       * Computes exact absmax at full 128-lane BF16 width (`v_bf16_abs_b` + `v_bf16_max_b`,
//         100% bit-identical to FP32 absmax on BF16 inputs), followed by 6-step pure-VPU FP32
//         butterfly max reduction and 3-step Newton-Raphson reciprocal (`tpc_rcp_nonneg_f32`).
//       * Single-rounded FP32 -> round-to-odd BF16 (`SW_RZ`) -> RHNE `fp8_143` (`SW_CLIP_FP`),
//         guaranteeing ZERO double rounding and ZERO `exp == 15` codes!
//   - mode == 1 (Post-MME Rescale — BF16 MME output -> BF16 output, in-place safe):
//       `out_bf16[n, t] = bf16_rhne((fp32(mme_out[n, t]) * c_scale[n]) * row_scale[t])`
//       2D grid `(ceil(N / 128), T)` keeps all 24 TPCs active even at decode `T = 1`!
//   - mode == 2 (Post-MME Rescale — FP32 MME output -> BF16 output):
//       `out_bf16[n, t] = bf16_rhne((mme_out_f32[n, t] * c_scale[n]) * row_scale[t])`
//       Same 2D grid `(ceil(N / 128), T)` for full 24-TPC utilization at any batch size!
//   - mode == 3 (Fused Q32 UE8M0 E4M3FN Fake-Quant + Dynamic Per-Row BF16 -> FP8_143 Quant):
//       Applies exact `act_quant(x, 32, "ue8m0")` (bit-exact with `fp8_fake_quant_b32_bf16.c`)
//       on load before dynamic per-row `FP8_143` + `FP32 row_scale` emission.
//       Requires `K % 32 == 0`; caches `K <= 6144` in 12 KiB VLM for a single HBM read, with a
//       clean 2-pass streaming fallback for `K > 6144`.
//
// Gaudi 2 TPC Hardware Hygiene:
//   - Strictly `< 64 KiB` `.text`, `0 B` `.rodata`, `0` SFU LUTs (`.tpc_metadata[4] == 0x00`),
//     `12 KiB` static VLM (`0` VLM spills, safe for both `small_vlm = 0` and `small_vlm = 1`),
//     NEVER `SW_L0CS` on stores or sub-256B partial loads, all `*_partial` counts strictly in
//     `[0..127]` with explicit `0` offset.
//
// Tensor Bindings (dim 0 fastest):
//   Tensor 0 (t_in):        BF16   [K, T, (B)] (modes 0, 3) | BF16 [N, T, (B)] (mode 1) | FP32 [N, T, (B)] (mode 2)
//   Tensor 1 (t_out):       FP8/U8 [K, T, (B)] (modes 0, 3) | BF16 [N, T, (B)] (modes 1, 2; may alias `t_in` in mode 1)
//   Tensor 2 (t_row_scale): FP32   [T, (B)]    (modes 0, 3: output `row_scale[t, b]`; modes 1, 2: input `row_scale[t, b]`)
//   Tensor 3 (t_col_scale): FP32   [N]         (modes 1, 2: input `c_scale[n]`; dummy >=1 elem in modes 0, 3)
//
// SRF Arguments:
//   SRF 0 (mode):     int   0 = BF16->FP8_143 quant, 1 = BF16 post-MME rescale, 2 = FP32 post-MME rescale,
//                           3 = fused Q32 fake-quant + BF16->FP8_143 quant
//   SRF 1 (num_rows): int   <= 0: use tensor `dim1` (`T`) | > 0: clamped to tensor `dim1`
//   SRF 2 (num_cols): int   <= 0: use tensor `dim0` (`K` or `N`) | > 0: clamped to tensor `dim0`
//
// Grid Geometry:
//   - Modes 0,3: `dim 0 = t in [0, T)`, `dim 1 = b in [0, B)` (`1` for 2D).
//                Recommended `box_size = {ceil(T / 24), 1}`.
//   - Modes 1,2: `dim 0 = col_chunk in [0, ceil(N / 128))`, `dim 1 = t in [0, T)`, `dim 2 = b in [0, B)`.
//                Recommended `box_size = {ceil(ceil(N/128) / 24), 1, 1}` at `T = 1`, or split across `T` at large `T`.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_bf16_to_f8_row.c -o banz_dsv4_bf16_to_f8_row.o

#include "../common/tpc_math_safe.h"

#define F8R_FP8_MAX     240.0f
#define F8R_INV_FP8_MAX (1.0f / 240.0f)
#define F8R_AMAX_FLOOR  1.0e-30f
#define F8R_VLM_MAX_K   6144
#define F8R_VLM_VECS    (F8R_VLM_MAX_K / 128)  // 48 x 256 B = 12,288 B (12 KiB < 16 KiB small_vlm!)
#define F8R_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// 12 KiB per-TPC VLM cache for 1-pass HBM activation quantization up to K = 6144.
static __local__ bfloat128 g_bf16_row[F8R_VLM_VECS];

// Flush NaN and +-Inf BF16 lanes to exact +0.0 so non-finite inputs cannot poison `row_scale`.
static inline bfloat128 f8r_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

// Flush NaN and +-Inf FP32 lanes to 0.0f.
static inline float64 f8r_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Load up to 128 BF16 elements, sanitize NaN/Inf, and zero any lanes >= valid.
static inline bfloat128 f8r_load_bf16_clean(tensor t,
                                            const int col,
                                            const int row,
                                            const int b,
                                            const int valid,
                                            const ushort128 lid16) {
  const int5 pos = {col, row, b, 0, 0};
  bfloat128 x = (valid == 128)
                    ? v_bf16_ld_tnsr_b(pos, t, SW_L0CS)
                    : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, 0);
  x = f8r_sanitize_bf16(x);
  if (valid < 128) {
    x = v_bf16_sel_less_u16_b(lid16, (unsigned short)valid, x, (bfloat128)(bf16)0.0f);
  }
  return x;
}

// Pure-VPU 6-step butterfly max reduction across all 64 FP32 lanes (0 SFU LUTs).
static inline float64 f8r_reduce_max_f32(float64 x) {
  const uint64 g    = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, F8R_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, x));
  return x;
}

// Round-to-odd FP32 -> BF16 (even/odd paired matching `v_convert_bf16_to_f32_all_b`)
// so subsequent RHNE BF16 -> `fp8_143` is strictly single-rounded with zero double rounding.
static inline bfloat128 f8r_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f  = v_convert_bf16_to_f32_all_b(x);
  const float64 c0  = v_f32_min_b(v_f32_max_b(f.v1 * isc, -F8R_FP8_MAX), F8R_FP8_MAX);
  const float64 c1  = v_f32_min_b(v_f32_max_b(f.v2 * isc, -F8R_FP8_MAX), F8R_FP8_MAX);
  const uint64 u0   = (uint64)c0;
  const uint64 u1   = (uint64)c1;
  const uint64 r0   = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1   = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Quantize & store full 256 elements (two `bfloat128` chunks) as native `fp8_143`.
static inline void f8r_store_f8_256(tensor t_out,
                                    const int col,
                                    const int row,
                                    const int b,
                                    const bfloat128 x0,
                                    const bfloat128 x1,
                                    const float64 isc) {
  const bfloat128 q0    = f8r_scale_clamp_rto_bf16(x0, isc);
  const bfloat128 q1    = f8r_scale_clamp_rto_bf16(x1, isc);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){col, row, b, 0, 0}, t_out, mf, 0);
}

// Quantize & store tail `rem in [1..255]` elements, splitting at 128 so partial `size` is always in [0..127].
static inline void f8r_store_f8_tail(tensor t_out,
                                     const int col,
                                     const int row,
                                     const int b,
                                     const int rem,
                                     const bfloat128 x0,
                                     const bfloat128 x1,
                                     const float64 isc) {
  const int v0          = s_i32_min(128, rem);
  const bfloat128 q0    = f8r_scale_clamp_rto_bf16(x0, isc);
  const minifloat256 m0 = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr_partial((int5){col, row, b, 0, 0}, t_out, m0, (char)(v0 - 1), 0, 0);
  if (rem > 128) {
    const int v1          = rem - 128;  // strictly in [1..127]
    const bfloat128 q1    = f8r_scale_clamp_rto_bf16(x1, isc);
    const minifloat256 m1 = convert_bfloat256_to_minifloat256(
        (bfloat256){q1, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    v_f8_st_tnsr_partial((int5){col + 128, row, b, 0, 0}, t_out, m1, (char)(v1 - 1), 0, 0);
  }
}

// Finalize `row_scale[row, b] = max(amax, 1e-30f) / 240.0f`, store to `t_row_scale`, return `1 / row_scale`.
static inline float64 f8r_finalize_row_scale(tensor t_row_scale,
                                             const int row,
                                             const int b,
                                             const bfloat128 vmax_bf) {
  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = f8r_sanitize_f32(f8r_reduce_max_f32(v_f32_max_b(vf.v1, vf.v2)));
  const float64 sc   = v_f32_max_b(amax, F8R_AMAX_FLOOR) * F8R_INV_FP8_MAX;
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){row, b, 0, 0, 0}, t_row_scale, sc, 0, 0, 0);
  return isc;
}

// Exact Q32 UE8M0 E4M3FN fake quant of one 128-elem BF16 chunk (bit-exact with `fp8_fake_quant_b32_bf16.c`).
static inline bfloat128 f8r_q32_chunk(const bfloat128 v,
                                      const uchar256 m4,
                                      const uchar256 m2,
                                      const uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a  = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  a          = v_f32_max_b(a, v_f32_mov_group_b(a, 0xFFFFFFFFu, F8R_SWAP_GRP, 0));
  a          = v_f32_max_b(a, v_f32_shuffle_b(a, m4, 0, a));
  a          = v_f32_max_b(a, v_f32_shuffle_b(a, m2, 0, a));
  a          = v_f32_max_b(a, v_f32_shuffle_b(a, m1, 0, a));
  const float64 ratio = v_f32_max_b(a, 1.0e-4f) * (1.0f / 448.0f);
  const float64 s     = (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)s);
  const float64 a0    = v_f32_min_b(v_f32_abs_b(x.v1 * inv_s), 448.0f);
  const float64 a1    = v_f32_min_b(v_f32_abs_b(x.v2 * inv_s), 448.0f);
  const float64 g0    = v_f32_max_b((float64)((uint64)a0 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g1    = v_f32_max_b((float64)((uint64)a1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r0    = ((a0 + g0) - g0) * s;
  const float64 r1    = ((a1 + g1) - g1) * s;
  x.v1                = v_f32_form_fp_num_b(r0, x.v1, r0, 0);
  x.v2                = v_f32_form_fp_num_b(r1, x.v2, r1, 0);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// Load up to 128 BF16 elements, apply exact Q32 UE8M0 fake quant, sanitize, and zero lanes >= valid.
static inline bfloat128 f8r_load_q32_clean(tensor t,
                                           const int col,
                                           const int row,
                                           const int b,
                                           const int valid,
                                           const ushort128 lid16,
                                           const uchar256 m4,
                                           const uchar256 m2,
                                           const uchar256 m1) {
  const int5 pos = {col, row, b, 0, 0};
  const bfloat128 raw =
      (valid == 128)
          ? v_bf16_ld_tnsr_b(pos, t, SW_L0CS)
          : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, 0);
  bfloat128 q = f8r_sanitize_bf16(f8r_q32_chunk(raw, m4, m2, m1));
  if (valid < 128) {
    q = v_bf16_sel_less_u16_b(lid16, (unsigned short)valid, q, (bfloat128)(bf16)0.0f);
  }
  return q;
}

// Modes 0 & 3: Quantize one row `(row, b)` from BF16 -> `FP8_143` + FP32 `row_scale`.
// When `do_q32 != 0` (mode 3), applies exact Q32 UE8M0 E4M3FN fake-quant on load before FP8 quant.
static inline void f8r_quant_row(tensor t_in,
                                 tensor t_out,
                                 tensor t_row_scale,
                                 const int K,
                                 const int row,
                                 const int b,
                                 const ushort128 lid16,
                                 const int do_q32,
                                 const uchar256 m4,
                                 const uchar256 m2,
                                 const uchar256 m1) {
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;
  bfloat128 vmax_bf   = zbf;

  // 1-pass HBM read via 12 KiB VLM cache for all K <= 6144.
  if (K <= F8R_VLM_MAX_K) {
    int col = 0;
    int vi  = 0;
    if (!do_q32) {
      #pragma clang loop unroll(disable)
      for (; col + 128 <= K; col += 128, ++vi) {
        const bfloat128 x = f8r_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col, row, b, 0, 0}, t_in, SW_L0CS));
        g_bf16_row[vi]    = x;
        vmax_bf           = v_bf16_max_b(vmax_bf, v_bf16_abs_b(x));
      }
      if (col < K) {
        const int valid   = K - col;
        const bfloat128 x = f8r_load_bf16_clean(t_in, col, row, b, valid, lid16);
        g_bf16_row[vi]    = x;
        vmax_bf           = v_bf16_max_b(vmax_bf, v_bf16_abs_b(x));
      }
    } else {
      #pragma clang loop unroll(disable)
      for (; col + 128 <= K; col += 128, ++vi) {
        const bfloat128 raw = v_bf16_ld_tnsr_b((int5){col, row, b, 0, 0}, t_in, SW_L0CS);
        const bfloat128 q   = f8r_sanitize_bf16(f8r_q32_chunk(raw, m4, m2, m1));
        g_bf16_row[vi]      = q;
        vmax_bf             = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
      }
      if (col < K) {
        const int valid   = K - col;
        const bfloat128 q = f8r_load_q32_clean(t_in, col, row, b, valid, lid16, m4, m2, m1);
        g_bf16_row[vi]    = q;
        vmax_bf           = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
      }
    }

    const float64 isc = f8r_finalize_row_scale(t_row_scale, row, b, vmax_bf);

    col = 0;
    vi  = 0;
    #pragma clang loop unroll(disable)
    for (; col + 256 <= K; col += 256, vi += 2) {
      f8r_store_f8_256(t_out, col, row, b, g_bf16_row[vi], g_bf16_row[vi + 1], isc);
    }
    if (col < K) {
      const int rem      = K - col;
      const bfloat128 x0 = g_bf16_row[vi];
      const bfloat128 x1 = (rem > 128) ? g_bf16_row[vi + 1] : zbf;
      f8r_store_f8_tail(t_out, col, row, b, rem, x0, x1, isc);
    }
    return;
  }

  // Arbitrary K > 6144 streaming 2-pass fallback (zero VLM pressure).
  #pragma clang loop unroll(disable)
  for (int col = 0; col < K; col += 128) {
    const int valid   = s_i32_min(128, K - col);
    const bfloat128 x = do_q32 ? f8r_load_q32_clean(t_in, col, row, b, valid, lid16, m4, m2, m1)
                               : f8r_load_bf16_clean(t_in, col, row, b, valid, lid16);
    vmax_bf           = v_bf16_max_b(vmax_bf, v_bf16_abs_b(x));
  }
  const float64 isc = f8r_finalize_row_scale(t_row_scale, row, b, vmax_bf);

  #pragma clang loop unroll(disable)
  for (int col = 0; col < K; col += 256) {
    const int rem      = s_i32_min(256, K - col);
    const int v0       = s_i32_min(128, rem);
    const bfloat128 x0 = do_q32 ? f8r_load_q32_clean(t_in, col, row, b, v0, lid16, m4, m2, m1)
                                : f8r_load_bf16_clean(t_in, col, row, b, v0, lid16);
    const bfloat128 x1 =
        (rem > 128)
            ? (do_q32 ? f8r_load_q32_clean(t_in, col + 128, row, b, rem - 128, lid16, m4, m2, m1)
                      : f8r_load_bf16_clean(t_in, col + 128, row, b, rem - 128, lid16))
            : zbf;
    if (rem == 256) {
      f8r_store_f8_256(t_out, col, row, b, x0, x1, isc);
    } else {
      f8r_store_f8_tail(t_out, col, row, b, rem, x0, x1, isc);
    }
  }
}

// Modes 1 & 2: Post-MME rescale `out_bf16[n, t, b] = (mme_out[n, t, b] * c_scale[n]) * row_scale[t, b]`.
static inline void f8r_post_mme_rescale(tensor t_in,
                                        tensor t_out,
                                        tensor t_row_scale,
                                        tensor t_col_scale,
                                        const int N,
                                        const int T,
                                        const int B,
                                        const int is_f32_in) {
  const int5 beg     = get_index_space_offset();
  const int5 end     = beg + get_index_space_size();
  const int n_chunks = (N + 127) >> 7;
  const int c_begin  = s_i32_max(beg[0], 0);
  const int c_end    = s_i32_min(end[0], n_chunks);
  const int t_begin  = s_i32_max(beg[1], 0);
  const int t_end    = s_i32_min(end[1], T);
  const int b_begin  = (B > 1) ? s_i32_max(beg[2], 0) : 0;
  const int b_end    = (B > 1) ? s_i32_min(end[2], B) : ((beg[2] == 0) ? 1 : 0);
  if (c_begin >= c_end || t_begin >= t_end || b_begin >= b_end) {
    return;
  }

  const float64 zf   = (float64)0.0f;
  const int cs_has_b = (get_dim_size(t_col_scale, 1) > 1) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int b = b_begin; b < b_end; ++b) {
    const int cs_b = cs_has_b ? b : 0;
    #pragma clang loop unroll(disable)
    for (int t = t_begin; t < t_end; ++t) {
      const float rs_s   = s_f32_ld_g(gen_addr((int5){t, b, 0, 0, 0}, t_row_scale));
      const float64 rs_v = (float64)rs_s;

      #pragma clang loop unroll(disable)
      for (int ch = c_begin; ch < c_end; ++ch) {
        const int col   = ch << 7;
        const int valid = s_i32_min(128, N - col);
        const int v0    = s_i32_min(64, valid);

        // Keep L0 caching enabled on `t_col_scale` so all rows `t` reuse the same `c_scale[N, cs_b]`.
        const float64 cs0 =
            (v0 == 64)
                ? v_f32_ld_tnsr_b((int5){col, cs_b, 0, 0, 0}, t_col_scale, 0)
                : v_f32_ld_tnsr_partial_b((int5){col, cs_b, 0, 0, 0}, t_col_scale, (char)(v0 - 1), 0, 0);
        const float64 cs1 =
            (valid > 64)
                ? ((valid == 128)
                       ? v_f32_ld_tnsr_b((int5){col + 64, cs_b, 0, 0, 0}, t_col_scale, 0)
                       : v_f32_ld_tnsr_partial_b((int5){col + 64, cs_b, 0, 0, 0}, t_col_scale,
                                                 (char)(valid - 65), 0, 0))
                : zf;

        float128 mme_f;
        if (is_f32_in) {
          mme_f.v1 =
              (v0 == 64)
                  ? v_f32_ld_tnsr_b((int5){col, t, b, 0, 0}, t_in, SW_L0CS)
                  : v_f32_ld_tnsr_partial_b((int5){col, t, b, 0, 0}, t_in, (char)(v0 - 1), 0, 0);
          mme_f.v2 =
              (valid > 64)
                  ? ((valid == 128)
                         ? v_f32_ld_tnsr_b((int5){col + 64, t, b, 0, 0}, t_in, SW_L0CS)
                         : v_f32_ld_tnsr_partial_b((int5){col + 64, t, b, 0, 0}, t_in,
                                                   (char)(valid - 65), 0, 0))
                  : zf;
        } else {
          const bfloat128 raw =
              (valid == 128)
                  ? v_bf16_ld_tnsr_b((int5){col, t, b, 0, 0}, t_in, SW_L0CS)
                  : v_bf16_ld_tnsr_partial_b((int5){col, t, b, 0, 0}, t_in, (char)(valid - 1), 0, 0);
          // SW_LINEAR aligns lanes [0..63] with `cs0` and [64..127] with `cs1`!
          mme_f = convert_bfloat128_to_float128(raw, SW_LINEAR);
        }

        const float64 y0       = (mme_f.v1 * cs0) * rs_v;
        const float64 y1       = (mme_f.v2 * cs1) * rs_v;
        const bfloat128 out_bf = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);

        if (valid == 128) {
          v_bf16_st_tnsr((int5){col, t, b, 0, 0}, t_out, out_bf, 0);
        } else {
          v_bf16_st_tnsr_partial((int5){col, t, b, 0, 0}, t_out, out_bf, (char)(valid - 1), 0, 0);
        }
      }
    }
  }
}

// Mode 4: grouped post-MME rescale (mode 1) + Q32 + row FP8 (mode 3) in one launch, no intermediate store.
// t_in BF16 [K, R], t_col_scale FP32 [K], t_in_row_scale FP32 [R, 2]: columns [0, K/2) use group 0.
static inline void f8r_rescale_q32_rows(tensor t_in, tensor t_out, tensor t_row_scale, tensor t_col_scale,
                                        tensor t_in_row_scale, const int K, const int rows) {
  if ((K & 255) != 0 || K > F8R_VLM_MAX_K || (int)get_dim_size(t_col_scale, 0) < K) return;
  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int r_e     = s_i32_min(end[0], rows);
  const int n_half  = K >> 8;
  const uint64 g8   = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  #pragma clang loop unroll(disable)
  for (int row = s_i32_max(beg[0], 0); row < r_e; ++row) {
    bfloat128 vmax = (bfloat128)(bf16)0.0f;
    #pragma clang loop unroll(disable)
    for (int vi = 0; vi < 2 * n_half; ++vi) {
      const int col       = vi << 7;
      const int grp       = (vi >= n_half) ? 1 : 0;
      const float64 rs    = (float64)s_f32_ld_g(gen_addr((int5){row, grp, 0, 0, 0}, t_in_row_scale));
      const float64 cs0   = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_col_scale, 0);
      const float64 cs1   = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, t_col_scale, 0);
      const float128 f    = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, t_in, SW_L0CS), SW_LINEAR);
      const bfloat128 y   = convert_float128_to_bfloat128(
          (float128){(f.v1 * cs0) * rs, (f.v2 * cs1) * rs}, SW_LINEAR | SW_RHNE);
      const bfloat128 q   = f8r_sanitize_bf16(f8r_q32_chunk(y, m4, m2, m1));
      g_bf16_row[vi]      = q;
      vmax                = v_bf16_max_b(vmax, v_bf16_abs_b(q));
    }
    const float64 isc = f8r_finalize_row_scale(t_row_scale, row, 0, vmax);
    #pragma clang loop unroll(disable)
    for (int vi = 0; vi < 2 * n_half; vi += 2) {
      f8r_store_f8_256(t_out, vi << 7, row, 0, g_bf16_row[vi], g_bf16_row[vi + 1], isc);
    }
  }
}

void main(tensor t_in,
          tensor t_out,
          tensor t_row_scale,
          tensor t_col_scale,
          tensor t_in_row_scale,
          int mode,
          int num_rows,
          int num_cols) {
  if (mode < 0 || mode > 4) {
    return;
  }

  const int in_d0  = (int)get_dim_size(t_in, 0);
  const int in_d1  = (int)get_dim_size(t_in, 1);
  const int out_d0 = (int)get_dim_size(t_out, 0);
  const int out_d1 = (int)get_dim_size(t_out, 1);
  const int rs_d0  = (int)get_dim_size(t_row_scale, 0);
  if (in_d0 <= 0 || in_d1 <= 0 || out_d0 <= 0 || out_d1 <= 0 || rs_d0 <= 0) {
    return;
  }

  int cols = s_i32_min(in_d0, out_d0);
  int rows = s_i32_min(in_d1, s_i32_min(out_d1, rs_d0));
  if (num_cols > 0) {
    cols = s_i32_min(cols, num_cols);
  }
  if (num_rows > 0) {
    rows = s_i32_min(rows, num_rows);
  }
  if (cols <= 0 || rows <= 0) {
    return;
  }

  const int out_b = (int)get_dim_size(t_out, 2);
  int max_b = 1;
  if (out_b > 1) {
    max_b = s_i32_min(out_b, s_i32_min((int)get_dim_size(t_in, 2), (int)get_dim_size(t_row_scale, 1)));
    if (max_b <= 0) {
      return;
    }
  }

  if (mode == 4) {
    f8r_rescale_q32_rows(t_in, t_out, t_row_scale, t_col_scale, t_in_row_scale, cols, rows);
    return;
  }

  if (mode == 1 || mode == 2) {
    if ((int)get_dim_size(t_col_scale, 0) < cols) {
      return;
    }
    f8r_post_mme_rescale(t_in, t_out, t_row_scale, t_col_scale, cols, rows, max_b, (mode == 2) ? 1 : 0);
    return;
  }

  // Modes 0 & 3: Dynamic per-row BF16 -> FP8_143 + FP32 row_scale (mode 3 adds Q32 UE8M0 fake-quant).
  if (mode == 3 && (cols & 31) != 0) {
    return;
  }
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_b  = s_i32_max(beg[0], 0);
  const int r_e  = s_i32_min(end[0], rows);
  const int b_b  = (max_b > 1) ? s_i32_max(beg[1], 0) : 0;
  const int b_e  = (max_b > 1) ? s_i32_min(end[1], max_b) : ((beg[1] == 0) ? 1 : 0);
  if (r_b >= r_e || b_b >= b_e) {
    return;
  }

  const ushort128 lid16 = (ushort128)read_lane_id_2b_b();
  const uint64 g        = read_lane_id_4b_b() & 7u;
  const uchar256 m4     = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2     = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1     = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  const int do_q32      = (mode == 3) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e; ++b) {
    #pragma clang loop unroll(disable)
    for (int row = r_b; row < r_e; ++row) {
      f8r_quant_row(t_in, t_out, t_row_scale, cols, row, b, lid16, do_q32, m4, m2, m1);
    }
  }
}
