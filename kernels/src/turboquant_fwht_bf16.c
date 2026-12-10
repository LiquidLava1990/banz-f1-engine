// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Vectorized Gaudi 2 TPC-C Fast Walsh-Hadamard Transform (FWHT)
// for TurboQuant sub-4-bit KV cache (`X_FLASH_MLA_TILED_FWHT_1105`).
//
// Features:
//   - Normalized orthogonal block sizes B_fwht = 64 and B_fwht = 128
//     (self-inverse when scaled by 1/sqrt(64) = 0.125f, 1/sqrt(128) = 0.0883883476f).
//   - Optional deterministic randomized-sign pre/post flip matching `ge::quantize_turboquant_fwht`
//     (`sign_mode = 0`: pure self-inverse FWHT; `1`: pre-flip forward; `-1`: post-flip inverse).
//   - Pure FP32 butterfly accumulation inside VPU registers (`float64` pairs):
//       * Strides 1, 2, 4 via `v_f32_shuffle_b` (preserving bit 5 `source-group` per half-DG!).
//       * Stride 8 via `v_f32_mov_group_b` (swapping 8-lane groups inside each 16-lane dual group).
//       * Strides 16, 32 via `v_f32_mov_dual_group_all_b` across the 4 dual groups.
//       * Stride 64 (B_fwht == 128) via register-pair `(lo + hi, lo - hi)` with zero shuffles.
//   - Output rounded via `convert_float128_to_bfloat128(..., SW_LINEAR | SW_RHNE)`.
//   - ZERO SFU LUTs (`calc_fp_special`), ZERO `SW_LANE_k` swizzles, ZERO VLM spills, <.text 64 KiB.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c turboquant_fwht_bf16.c -o turboquant_fwht_bf16.o
//
// Tensor 0 (in_x):    BF16 [B_fwht, num_blocks, num_rows] (row-major [num_rows, num_blocks, B_fwht])
// Tensor 1 (out_y):   BF16 [B_fwht, num_blocks, num_rows] (may alias in_x for in-place transform)
// SRF 0 (num_rows):   int  outer row count
// SRF 1 (num_blocks): int  number of B_fwht blocks per row
// SRF 2 (block_size): int  64 or 128 (other values safely return no-op)
// SRF 3 (sign_mode):  int  0 = pure self-inverse FWHT, 1 = pre-flip fwd, -1 = post-flip inv

#define FWHT_INV_SQRT64  0.125f
#define FWHT_INV_SQRT128 0.0883883476f
#define FWHT_KNUTH_HASH  2654435761u

#define FWHT_SW_SWAP_GRP                                                                   \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                   \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Single-stage XOR butterfly:
//   even lane ((lane & d) == 0): x[i] + x[i ^ d]  = p[i] + (+x[i])
//   odd  lane ((lane & d) != 0): x[i ^ d] - x[i]  = p[i] + (-x[i])
// Bit-exact IEEE-754 addition/subtraction for all finite inputs using 1 XOR + 1 ADD.
static inline float64 fwht_butterfly_step(float64 x, float64 partner, uint64 sgn_mask) {
  const float64 signed_x = (float64)((uint64)x ^ sgn_mask);
  return partner + signed_x;
}

// Interleaved 64-point unnormalized FWHT on a pair of `float64` vectors `(a, b)`
// to hide VPU shuffle/add latency with zero stack/VLM spills.
static inline float128 fwht64_pair_unnorm(float64 a,
                                          float64 b,
                                          uchar256 m_xor1,
                                          uchar256 m_xor2,
                                          uchar256 m_xor4,
                                          uint64 sgn1,
                                          uint64 sgn2,
                                          uint64 sgn4,
                                          uint64 sgn8,
                                          uint64 sgn16,
                                          uint64 sgn32) {
  // Stage 0: stride 1 (within 8-lane group, source-group bit 5 preserved)
  float64 pa = v_f32_shuffle_b(a, m_xor1, 0, 0);
  float64 pb = v_f32_shuffle_b(b, m_xor1, 0, 0);
  a = fwht_butterfly_step(a, pa, sgn1);
  b = fwht_butterfly_step(b, pb, sgn1);

  // Stage 1: stride 2
  pa = v_f32_shuffle_b(a, m_xor2, 0, 0);
  pb = v_f32_shuffle_b(b, m_xor2, 0, 0);
  a = fwht_butterfly_step(a, pa, sgn2);
  b = fwht_butterfly_step(b, pb, sgn2);

  // Stage 2: stride 4
  pa = v_f32_shuffle_b(a, m_xor4, 0, 0);
  pb = v_f32_shuffle_b(b, m_xor4, 0, 0);
  a = fwht_butterfly_step(a, pa, sgn4);
  b = fwht_butterfly_step(b, pb, sgn4);

  // Stage 3: stride 8 (swap 8-lane group 0 <-> group 1 inside every 16-lane dual group)
  pa = v_f32_mov_group_b(a, 0xffffffffu, FWHT_SW_SWAP_GRP, 0);
  pb = v_f32_mov_group_b(b, 0xffffffffu, FWHT_SW_SWAP_GRP, 0);
  a = fwht_butterfly_step(a, pa, sgn8);
  b = fwht_butterfly_step(b, pb, sgn8);

  // Stage 4: stride 16 (swap DG0 <-> DG1 and DG2 <-> DG3)
  pa = v_f32_mov_dual_group_all_b(a, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(b, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = fwht_butterfly_step(a, pa, sgn16);
  b = fwht_butterfly_step(b, pb, sgn16);

  // Stage 5: stride 32 (swap DG0 <-> DG2 and DG1 <-> DG3)
  pa = v_f32_mov_dual_group_all_b(a, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(b, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = fwht_butterfly_step(a, pa, sgn32);
  b = fwht_butterfly_step(b, pb, sgn32);

  const float128 res = {a, b};
  return res;
}

// Single 64-point unnormalized FWHT for odd trailing B_fwht == 64 blocks.
static inline float64 fwht64_single_unnorm(float64 a,
                                           uchar256 m_xor1,
                                           uchar256 m_xor2,
                                           uchar256 m_xor4,
                                           uint64 sgn1,
                                           uint64 sgn2,
                                           uint64 sgn4,
                                           uint64 sgn8,
                                           uint64 sgn16,
                                           uint64 sgn32) {
  a = fwht_butterfly_step(a, v_f32_shuffle_b(a, m_xor1, 0, 0), sgn1);
  a = fwht_butterfly_step(a, v_f32_shuffle_b(a, m_xor2, 0, 0), sgn2);
  a = fwht_butterfly_step(a, v_f32_shuffle_b(a, m_xor4, 0, 0), sgn4);
  a = fwht_butterfly_step(a, v_f32_mov_group_b(a, 0xffffffffu, FWHT_SW_SWAP_GRP, 0), sgn8);
  a = fwht_butterfly_step(
      a, v_f32_mov_dual_group_all_b(a, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0), sgn16);
  a = fwht_butterfly_step(
      a, v_f32_mov_dual_group_all_b(a, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0), sgn32);
  return a;
}

// Exact unsigned 32-bit low product (x * c) bit 31 via 16-bit split (no target mul quirks).
static inline uint64 knuth_sign_mask_u32(uint64 idx) {
  const unsigned int c_lo = FWHT_KNUTH_HASH & 0xFFFFu;
  const unsigned int c_hi = FWHT_KNUTH_HASH >> 16u;
  // idx is in [0, 127], so idx_hi == 0.
  const uint64 prod = (idx * c_lo) + ((idx * c_hi) << 16u);
  return prod & 0x80000000u;
}

void main(tensor in_x,
          tensor out_y,
          int num_rows,
          int num_blocks,
          int block_size,
          int sign_mode) {
  if (num_rows <= 0 || num_blocks <= 0) {
    return;
  }
  if (block_size != 64 && block_size != 128) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const int blk_begin = begin[0];
  const int blk_end   = s_i32_min(end[0], num_blocks);
  const int row_begin = begin[1];
  const int row_end   = s_i32_min(end[1], num_rows);
  if (blk_begin >= blk_end || row_begin >= row_end) {
    return;
  }

  // Construct Gaudi 2 SHUFFLE.F32 direction masks:
  //   bit 7 (0x80): shuffle-enabled
  //   bit 5 (0x20): source-group within each 16-lane dual group (0=lanes 0..7, 1=lanes 8..15)
  //   bits 2..0:    source-element within the 8-lane group
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);

  // Per-stage IEEE-754 sign-flip masks for lower butterfly halves ((lid & stride) != 0).
  const uint64 sgn1  = (lid << 31u) & 0x80000000u;
  const uint64 sgn2  = (lid << 30u) & 0x80000000u;
  const uint64 sgn4  = (lid << 29u) & 0x80000000u;
  const uint64 sgn8  = (lid << 28u) & 0x80000000u;
  const uint64 sgn16 = (lid << 27u) & 0x80000000u;
  const uint64 sgn32 = (lid << 26u) & 0x80000000u;

  // Deterministic TurboQuant sign-flip masks (zero when sign_mode == 0).
  const int do_pre_flip  = (sign_mode > 0) ? 1 : 0;
  const int do_post_flip = (sign_mode < 0) ? 1 : 0;
  const uint64 flip_lo   = (sign_mode != 0) ? knuth_sign_mask_u32(lid) : (uint64)0u;
  const uint64 flip_hi   = (sign_mode != 0) ? knuth_sign_mask_u32(lid + 64u) : (uint64)0u;

  if (block_size == 128) {
    #pragma clang loop unroll(disable)
    for (int row = row_begin; row < row_end; ++row) {
      #pragma clang loop unroll(disable)
      for (int blk = blk_begin; blk < blk_end; ++blk) {
        const int5 coord = {0, blk, row, 0, 0};
        const bfloat128 raw = v_bf16_ld_tnsr_b(coord, in_x, SW_L0CS);
        const float128 xf   = convert_bfloat128_to_float128(raw, SW_LINEAR);

        float64 lo = xf.v1;
        float64 hi = xf.v2;
        if (do_pre_flip != 0) {
          lo = (float64)((uint64)lo ^ flip_lo);
          hi = (float64)((uint64)hi ^ flip_hi);
        }

        const float128 h64 = fwht64_pair_unnorm(
            lo, hi, m_xor1, m_xor2, m_xor4, sgn1, sgn2, sgn4, sgn8, sgn16, sgn32);

        // Stage 6: stride 64 across the float64 pair + orthogonal normalization 1/sqrt(128).
        float64 out_lo = (h64.v1 + h64.v2) * FWHT_INV_SQRT128;
        float64 out_hi = (h64.v1 - h64.v2) * FWHT_INV_SQRT128;

        if (do_post_flip != 0) {
          out_lo = (float64)((uint64)out_lo ^ flip_lo);
          out_hi = (float64)((uint64)out_hi ^ flip_hi);
        }

        const float128 y_pair = {out_lo, out_hi};
        v_bf16_st_tnsr(coord, out_y,
                       convert_float128_to_bfloat128(y_pair, SW_LINEAR | SW_RHNE));
      }
    }
    return;
  }

  // block_size == 64: interleave 2 blocks per iteration for full VPU pipeline occupancy.
  const float64 zero_v = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int row = row_begin; row < row_end; ++row) {
    int blk = blk_begin;
    #pragma clang loop unroll(disable)
    for (; blk + 1 < blk_end; blk += 2) {
      const int5 c0 = {0, blk,     row, 0, 0};
      const int5 c1 = {0, blk + 1, row, 0, 0};
      const bfloat128 r0 = v_bf16_ld_tnsr_partial_b(c0, in_x, 63, 0, SW_L0CS);
      const bfloat128 r1 = v_bf16_ld_tnsr_partial_b(c1, in_x, 63, 0, SW_L0CS);
      float64 a = convert_bfloat128_to_float128(r0, SW_LINEAR).v1;
      float64 b = convert_bfloat128_to_float128(r1, SW_LINEAR).v1;

      if (do_pre_flip != 0) {
        a = (float64)((uint64)a ^ flip_lo);
        b = (float64)((uint64)b ^ flip_lo);
      }

      const float128 h64 = fwht64_pair_unnorm(
          a, b, m_xor1, m_xor2, m_xor4, sgn1, sgn2, sgn4, sgn8, sgn16, sgn32);

      float64 oa = h64.v1 * FWHT_INV_SQRT64;
      float64 ob = h64.v2 * FWHT_INV_SQRT64;

      if (do_post_flip != 0) {
        oa = (float64)((uint64)oa ^ flip_lo);
        ob = (float64)((uint64)ob ^ flip_lo);
      }

      v_bf16_st_tnsr_partial(
          c0, out_y,
          convert_float128_to_bfloat128((float128){oa, zero_v}, SW_LINEAR | SW_RHNE),
          63, 0);
      v_bf16_st_tnsr_partial(
          c1, out_y,
          convert_float128_to_bfloat128((float128){ob, zero_v}, SW_LINEAR | SW_RHNE),
          63, 0);
    }

    if (blk < blk_end) {
      const int5 c0 = {0, blk, row, 0, 0};
      const bfloat128 r0 = v_bf16_ld_tnsr_partial_b(c0, in_x, 63, 0, SW_L0CS);
      float64 a = convert_bfloat128_to_float128(r0, SW_LINEAR).v1;
      if (do_pre_flip != 0) {
        a = (float64)((uint64)a ^ flip_lo);
      }
      float64 oa = fwht64_single_unnorm(
                       a, m_xor1, m_xor2, m_xor4, sgn1, sgn2, sgn4, sgn8, sgn16, sgn32) *
                   FWHT_INV_SQRT64;
      if (do_post_flip != 0) {
        oa = (float64)((uint64)oa ^ flip_lo);
      }
      v_bf16_st_tnsr_partial(
          c0, out_y,
          convert_float128_to_bfloat128((float128){oa, zero_v}, SW_LINEAR | SW_RHNE),
          63, 0);
    }
  }
}
