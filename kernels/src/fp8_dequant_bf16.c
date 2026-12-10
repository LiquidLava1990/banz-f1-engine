// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pure-VPU FP8 E4M3 Block/Channel Scale Dequantizer & Dynamic Row Quantizer.
//
// Unified FP8 E4M3 utility supporting all Banz F1 FP8 checkpoints:
//   - fp8_fmt == 0 (OCP_E4M3FN, default):
//       OCP / PyTorch `float8_e4m3fn` (bias 7, 0x7F/0xFF NaN only, NO Inf, max 448.0).
//       Used by GLM-5.3-Flash, DeepSeek-V3/V4, and Qwen4-35B-A3B block-128 checkpoints.
//       Exact integer 16-bit lane bit-decode (magnitudes 256..448 decode accurately!).
//   - fp8_fmt == 1 (FNUZ_E4M3):
//       `float8_e4m3fnuz` (bias 8, 0x80 NaN only, NO -0, NO Inf, max 240.0).
//       Used by MiniMax-M3 checkpoints (avoids the 2x bias-7 scaling error and -0/NaN swap).
//   - fp8_fmt == 2 (GAUDI2_IEEE_143):
//       Native Gaudi 2 hardware `fp8_143` (bias 7, exp=15 Inf/NaN, max 240.0) via
//       `SW_UNPACK | SW_UNPCK_8_TO_16` + `v_convert_f8_to_bf16_b`.
//
// Execution modes (`mode` SRF):
//   - mode == 0: Block-128x128 FP8 E4M3 -> BF16 dequant
//                  src_f8 [K, N], scales [ceil(K/128), ceil(N/128)] -> dst_bf16 [K, N]
//   - mode == 1: Per-row / per-channel FP8 E4M3 -> BF16 dequant
//                  src_f8 [K, N], scales [1, N] -> dst_bf16 [K, N]
//   - mode == 2: Dynamic per-row BF16 -> native Gaudi 2 FP8 (`fp8_143`) activation quant
//                  src_bf16 [K, R] -> dst_f8 [K, R] + dst_scales [1, R]
//                  Computes scale[r] = max(absmax(row) / safe_max, 1e-12f) and uses
//                  round-to-odd (FP32 -> BF16) before RHNE (BF16 -> FP8) to avoid
//                  double rounding at FP8 midpoints.
//
// Zero SFU LUT usage (pure-VPU via `tpc_math_safe.h`) so full 64 KiB VLM stays unlocked.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c fp8_dequant_bf16.c -o fp8_dequant_bf16.o
//
// Tensor 0 (src):        FP8/UINT8 (mode 0/1) or BF16 (mode 2) [K, N]
// Tensor 1 (scales):     FP32 [ceil(K/128), ceil(N/128)] (mode 0) or [1, N] (mode 1/2)
// Tensor 2 (dst):        BF16 (mode 0/1) or FP8 (mode 2) [K, N]
// SRF 0 (mode):          int    0 = block128x128 dequant, 1 = per-row channel dequant, 2 = dynamic row quant
// SRF 1 (fp8_max):       float  max representable FP8 value for mode 2 (clamped to (1, 240] for fp8_143)
// SRF 2 (fp8_fmt):       int    0 = OCP_E4M3FN, 1 = FNUZ_E4M3, 2 = GAUDI2_IEEE_143

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly max reduction (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
static inline float64 banz_reduce_max_f32_nolut(float64 x) {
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

#define BANZ_FP8_FMT_OCP_E4M3FN      0
#define BANZ_FP8_FMT_FNUZ_E4M3       1
#define BANZ_FP8_FMT_GAUDI2_IEEE_143 2

// Exact integer 128-lane decode: OCP FP8 E4M3FN (bias 7, 0x7F/0xFF NaN only, no Inf, max 448) -> BF16.
// Every finite E4M3FN value is exactly representable in BF16 (zero rounding error).
static inline bfloat128 e4m3fn_to_bf16(ushort128 b) {
  const ushort128 s = (b & (unsigned short)0x80u) << (unsigned short)8u;
  const ushort128 e = (b >> (unsigned short)3u) & (unsigned short)0x0Fu;
  const ushort128 m = b & (unsigned short)0x07u;

  ushort128 bits = s |
                   ((e + (unsigned short)120u) << (unsigned short)7u) |
                   (m << (unsigned short)4u);

  // Subnormals (e == 0): (-1)^s * m * 2^-9 -> exact BF16 bit patterns for m = 0..7.
  const ushort128 sub =
      v_u16_sel_eq_u16_b(m, (unsigned short)0u, (unsigned short)0x0000u,
      v_u16_sel_eq_u16_b(m, (unsigned short)1u, (unsigned short)0x3B00u,
      v_u16_sel_eq_u16_b(m, (unsigned short)2u, (unsigned short)0x3B80u,
      v_u16_sel_eq_u16_b(m, (unsigned short)3u, (unsigned short)0x3BC0u,
      v_u16_sel_eq_u16_b(m, (unsigned short)4u, (unsigned short)0x3C00u,
      v_u16_sel_eq_u16_b(m, (unsigned short)5u, (unsigned short)0x3C20u,
      v_u16_sel_eq_u16_b(m, (unsigned short)6u, (unsigned short)0x3C40u,
                                                (unsigned short)0x3C60u)))))));

  bits = v_u16_sel_eq_u16_b(e, (unsigned short)0u, s | sub, bits);
  bits = v_u16_sel_eq_u16_b(
      b & (unsigned short)0x7Fu, (unsigned short)0x7Fu, (unsigned short)0x7FC0u, bits);
  return (bfloat128)bits;
}

// Exact integer 128-lane decode: FP8 E4M3FNUZ (bias 8, 0x80 NaN only, no -0, max 240) -> BF16.
// Both 0x7F (+240.0) and 0xFF (-240.0) are valid finite normals in E4M3FNUZ.
static inline bfloat128 e4m3fnuz_to_bf16(ushort128 b) {
  const ushort128 s = (b & (unsigned short)0x80u) << (unsigned short)8u;
  const ushort128 e = (b >> (unsigned short)3u) & (unsigned short)0x0Fu;
  const ushort128 m = b & (unsigned short)0x07u;

  ushort128 bits = s |
                   ((e + (unsigned short)119u) << (unsigned short)7u) |
                   (m << (unsigned short)4u);

  // Subnormals (e == 0): (-1)^s * m * 2^-10 -> exact BF16 bit patterns for m = 0..7.
  const ushort128 sub =
      v_u16_sel_eq_u16_b(m, (unsigned short)0u, (unsigned short)0x0000u,
      v_u16_sel_eq_u16_b(m, (unsigned short)1u, (unsigned short)0x3A80u,
      v_u16_sel_eq_u16_b(m, (unsigned short)2u, (unsigned short)0x3B00u,
      v_u16_sel_eq_u16_b(m, (unsigned short)3u, (unsigned short)0x3B40u,
      v_u16_sel_eq_u16_b(m, (unsigned short)4u, (unsigned short)0x3B80u,
      v_u16_sel_eq_u16_b(m, (unsigned short)5u, (unsigned short)0x3BA0u,
      v_u16_sel_eq_u16_b(m, (unsigned short)6u, (unsigned short)0x3BC0u,
                                                (unsigned short)0x3BE0u)))))));

  bits = v_u16_sel_eq_u16_b(e, (unsigned short)0u, s | sub, bits);
  // 0x80 is the sole NaN encoding in FNUZ (there is no -0.0).
  bits = v_u16_sel_eq_u16_b(b, (unsigned short)0x80u, (unsigned short)0x7FC0u, bits);
  return (bfloat128)bits;
}

static inline bfloat128 load_fp8_tile_as_bf16(tensor src,
                                              int5 pos,
                                              int valid,
                                              char cnt,
                                              int fp8_fmt) {
  if (fp8_fmt == BANZ_FP8_FMT_GAUDI2_IEEE_143) {
    const minifloat256 packed =
        (valid == 128)
            ? v_f8_ld_tnsr_b(pos, src, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1)
            : v_f8_ld_tnsr_partial_b(pos, src, cnt, 0, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    return v_convert_f8_to_bf16_b(packed);
  }
  // Load raw unsigned FP8 bytes (valid in [1..128], cnt in [0..127]) into linear ushort128.
  const uchar256 raw = v_u8_ld_tnsr_partial_b(pos, src, cnt, 0, SW_L0CS);
  const ushort128 b16 = convert_uchar256_to_ushort256(raw, SW_LINEAR).v1;
  if (fp8_fmt == BANZ_FP8_FMT_FNUZ_E4M3) {
    return e4m3fnuz_to_bf16(b16);
  }
  return e4m3fn_to_bf16(b16);
}

// Round-to-odd FP32 -> BF16 (matching `v_convert_bf16_to_f32_all_b` even/odd lane pairing)
// so a subsequent RHNE BF16 -> FP8 conversion never suffers double rounding at FP8 midpoints.
static inline bfloat128 f32_to_bf16_rto_paired(float128 qf) {
  const uint64 u0 = (uint64)qf.v1;
  const uint64 u1 = (uint64)qf.v2;
  const uint64 r0 = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1 = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

void main(tensor src,
          tensor scales,
          tensor dst,
          int mode,
          float fp8_max,
          int fp8_fmt) {
  const int width = get_dim_size(src, 0);
  const int rows = get_dim_size(src, 1);
  if (width <= 0 || rows <= 0) {
    return;
  }
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  if (mode == 0) {
    // Mode 0: Block-128x128 FP8 -> BF16 dequant
    const int sc_dim0 = get_dim_size(scales, 0);
    const int sc_dim1 = get_dim_size(scales, 1);
    for (int n_blk = begin[1]; n_blk < end[1]; ++n_blk) {
      const int row0 = n_blk * 128;
      if (row0 >= rows || n_blk >= sc_dim1) {
        continue;
      }
      const int row_end = s_i32_min(row0 + 128, rows);
      for (int k_blk = begin[0]; k_blk < end[0]; ++k_blk) {
        const int col0 = k_blk * 128;
        const int valid = s_i32_min(128, width - col0);
        if (valid <= 0 || k_blk >= sc_dim0) {
          continue;
        }
        const char cnt = (char)(valid - 1);
        const float blk_scale = s_f32_ld_g(gen_addr((int5){k_blk, n_blk, 0, 0, 0}, scales));
        for (int r = row0; r < row_end; ++r) {
          const int5 pos = {col0, r, 0, 0, 0};
          const bfloat128 w_bf = load_fp8_tile_as_bf16(src, pos, valid, cnt, fp8_fmt);
          float128 wf = v_convert_bf16_to_f32_all_b(w_bf);
          wf.v1 *= blk_scale;
          wf.v2 *= blk_scale;
          const bfloat128 out_bf = convert_float128_to_bfloat128(wf, SW_RHNE);
          if (valid == 128) {
            v_bf16_st_tnsr(pos, dst, out_bf);
          } else {
            v_bf16_st_tnsr_partial(pos, dst, out_bf, cnt, 0);
          }
        }
      }
    }
    return;
  }

  if (mode == 1) {
    // Mode 1: Per-row / per-channel FP8 -> BF16 dequant
    const int sc_rows = get_dim_size(scales, 1);
    for (int r = begin[1]; r < end[1]; ++r) {
      if (r >= rows || r >= sc_rows) {
        continue;
      }
      const float row_scale = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, scales));
      for (int k_tile = begin[0]; k_tile < end[0]; ++k_tile) {
        const int col0 = k_tile * 128;
        const int valid = s_i32_min(128, width - col0);
        if (valid <= 0) {
          continue;
        }
        const char cnt = (char)(valid - 1);
        const int5 pos = {col0, r, 0, 0, 0};
        const bfloat128 w_bf = load_fp8_tile_as_bf16(src, pos, valid, cnt, fp8_fmt);
        float128 wf = v_convert_bf16_to_f32_all_b(w_bf);
        wf.v1 *= row_scale;
        wf.v2 *= row_scale;
        const bfloat128 out_bf = convert_float128_to_bfloat128(wf, SW_RHNE);
        if (valid == 128) {
          v_bf16_st_tnsr(pos, dst, out_bf);
        } else {
          v_bf16_st_tnsr_partial(pos, dst, out_bf, cnt, 0);
        }
      }
    }
    return;
  }

  // Mode 2: Dynamic per-row BF16 -> native Gaudi 2 `fp8_143` quantization helper (for MME).
  // Clamp fp8_max into (1.0f, 240.0f] for Gaudi 2 native bias-7 minifloat256.
  const float safe_max = (fp8_max > 1.0f && fp8_max <= 240.0f) ? fp8_max : 240.0f;
  const float64 inv_fp8_max = tpc_rcp_nonneg_f32((float64)safe_max);
  const int64 lanes = (int64)read_lane_id_4b_b();

  for (int r = begin[0]; r < end[0]; ++r) {
    if (r >= rows) {
      continue;
    }

    // Pass 1: Row absmax in FP32
    float64 amax0 = 0.0f;
    float64 amax1 = 0.0f;
    for (int col = 0; col < width; col += 128) {
      const int valid = s_i32_min(128, width - col);
      const int5 pos = {col, r, 0, 0, 0};
      const bfloat128 raw = (valid == 128)
                                ? v_bf16_ld_tnsr_b(pos, src)
                                : v_bf16_ld_tnsr_partial_b(pos, src, (char)(valid - 1), 0);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      float64 a0 = (float64)((uint64)xf.v1 & 0x7fffffffu);
      float64 a1 = (float64)((uint64)xf.v2 & 0x7fffffffu);
      if (valid < 128) {
        a0 = v_f32_sel_less_i32_b(lanes, valid, a0, 0.0f);
        a1 = v_f32_sel_less_i32_b(lanes + 64, valid, a1, 0.0f);
      }
      amax0 = v_f32_max_b(amax0, a0);
      amax1 = v_f32_max_b(amax1, a1);
    }

    const float64 row_amax = banz_reduce_max_f32_nolut(v_f32_max_b(amax0, amax1));
    const float64 row_scale_v = v_f32_max_b(row_amax * inv_fp8_max, 1e-12f);
    const float64 inv_scale_v = tpc_rcp_nonneg_f32(row_scale_v);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, scales, row_scale_v, 0, 0);

    // Pass 2: Scale + clip + round-to-odd BF16 + RHNE pack 256 -> 256 FP8 (single rounding!)
    int col = 0;
    for (; col + 256 <= width; col += 256) {
      const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, src));
      const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, src));
      const float128 q0f = {v_f32_min_b(v_f32_max_b(f0.v1 * inv_scale_v, -safe_max), safe_max),
                            v_f32_min_b(v_f32_max_b(f0.v2 * inv_scale_v, -safe_max), safe_max)};
      const float128 q1f = {v_f32_min_b(v_f32_max_b(f1.v1 * inv_scale_v, -safe_max), safe_max),
                            v_f32_min_b(v_f32_max_b(f1.v2 * inv_scale_v, -safe_max), safe_max)};
      const bfloat128 b0 = f32_to_bf16_rto_paired(q0f);
      const bfloat128 b1 = f32_to_bf16_rto_paired(q1f);
      const minifloat256 mf = convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                                SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr((int5){col, r, 0, 0, 0}, dst, mf);
    }

    if (col < width) {
      const int rem = width - col;
      const int n0 = s_i32_min(128, rem);
      const bfloat128 r0 = (n0 == 128)
                               ? v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, src)
                               : v_bf16_ld_tnsr_partial_b((int5){col, r, 0, 0, 0}, src, (char)(n0 - 1), 0);
      const float128 f0 = v_convert_bf16_to_f32_all_b(r0);
      const float128 q0f = {v_f32_min_b(v_f32_max_b(f0.v1 * inv_scale_v, -safe_max), safe_max),
                            v_f32_min_b(v_f32_max_b(f0.v2 * inv_scale_v, -safe_max), safe_max)};
      const bfloat128 b0 = f32_to_bf16_rto_paired(q0f);
      const minifloat256 mf0 = convert_bfloat256_to_minifloat256((bfloat256){b0, (bfloat128)0},
                                                                 SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr_partial((int5){col, r, 0, 0, 0}, dst, mf0, (char)(n0 - 1), 0);

      if (rem > 128) {
        const int n1 = rem - 128; // strictly in [1..127]
        const bfloat128 r1 =
            v_bf16_ld_tnsr_partial_b((int5){col + 128, r, 0, 0, 0}, src, (char)(n1 - 1), 0);
        const float128 f1 = v_convert_bf16_to_f32_all_b(r1);
        const float128 q1f = {v_f32_min_b(v_f32_max_b(f1.v1 * inv_scale_v, -safe_max), safe_max),
                              v_f32_min_b(v_f32_max_b(f1.v2 * inv_scale_v, -safe_max), safe_max)};
        const bfloat128 b1 = f32_to_bf16_rto_paired(q1f);
        const minifloat256 mf1 = convert_bfloat256_to_minifloat256((bfloat256){b1, (bfloat128)0},
                                                                   SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr_partial((int5){col + 128, r, 0, 0, 0}, dst, mf1, (char)(n1 - 1), 0);
      }
    }
  }
}
