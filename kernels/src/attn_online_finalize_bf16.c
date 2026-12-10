// SPDX-License-Identifier: Apache-2.0
#include "../common/tpc_math_safe.h"

// Finalize unnormalized FP32 online-softmax accumulator into normalized BF16 output
// (supports 3D and 4D layouts and arbitrary head widths including 64, 128, 256, 512, 576).
// Contract: `accumulator` MUST hold UNNORMALIZED FP32 sums (e.g. from FlashAttention
// prefill or `mla_dsa_attn_decode_bf16` with `emit_unnormalized != 0`), and `sums` MUST
// hold the matching FP32 softmax denominators `l_i` (do NOT chain after an already-
// normalized BF16 attention output!).
void main(tensor sums, tensor accumulator, tensor result) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int width = get_dim_size(accumulator, 0);
  const int rows = get_dim_size(accumulator, 1);
  if (width <= 0 || rows <= 0) {
    return;
  }
  for (int kv_h = begin[3]; kv_h < end[3]; ++kv_h) {
    for (int head = begin[0]; head < end[0]; ++head) {
      for (int block = begin[1]; block < end[1]; ++block) {
        const int first = block * 64;
        const int last = s_i32_min(rows - first, 64);
        if (last <= 0) {
          continue;
        }
        int5 stat = {first, head, kv_h, 0, 0};
        float64 denominator =
            (last == 64)
                ? v_f32_ld_tnsr_b(stat, sums)
                : v_f32_ld_tnsr_partial_b(stat, sums, (char)(last - 1), 0);
        float64 inverse = tpc_rcp_nonneg_f32(denominator);
        int item = 0;
        if (width == 128) {
          for (; item + 1 < last; item += 2) {
            float64 r0 = v_broadcast_element_f32(inverse, item);
            float64 r1 = v_broadcast_element_f32(inverse, item + 1);
            int5 p0 = {0, first + item, head, kv_h, 0};
            int5 p1 = {0, first + item + 1, head, kv_h, 0};
            float64 a0 = v_f32_ld_tnsr_b(p0, accumulator); p0[0] = 64;
            float64 b0 = v_f32_ld_tnsr_b(p0, accumulator); p0[0] = 0;
            float64 a1 = v_f32_ld_tnsr_b(p1, accumulator); p1[0] = 64;
            float64 b1 = v_f32_ld_tnsr_b(p1, accumulator); p1[0] = 0;
            float128 pair0 = {a0 * r0, b0 * r0};
            float128 pair1 = {a1 * r1, b1 * r1};
            v_bf16_st_tnsr(p0, result, convert_float128_to_bfloat128(pair0, SW_LINEAR | SW_RHNE));
            v_bf16_st_tnsr(p1, result, convert_float128_to_bfloat128(pair1, SW_LINEAR | SW_RHNE));
          }
          for (; item < last; ++item) {
            float64 r = v_broadcast_element_f32(inverse, item);
            int5 p = {0, first + item, head, kv_h, 0};
            float64 a = v_f32_ld_tnsr_b(p, accumulator); p[0] = 64;
            float64 b = v_f32_ld_tnsr_b(p, accumulator); p[0] = 0;
            float128 pair = {a * r, b * r};
            v_bf16_st_tnsr(p, result, convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE));
          }
        } else if (width == 256) {
          for (; item < last; ++item) {
            float64 r = v_broadcast_element_f32(inverse, item);
            int5 p0 = {0, first + item, head, kv_h, 0};
            int5 p1 = {64, first + item, head, kv_h, 0};
            int5 p2 = {128, first + item, head, kv_h, 0};
            int5 p3 = {192, first + item, head, kv_h, 0};
            float128 pair0 = {v_f32_ld_tnsr_b(p0, accumulator) * r, v_f32_ld_tnsr_b(p1, accumulator) * r};
            float128 pair1 = {v_f32_ld_tnsr_b(p2, accumulator) * r, v_f32_ld_tnsr_b(p3, accumulator) * r};
            v_bf16_st_tnsr(p0, result, convert_float128_to_bfloat128(pair0, SW_LINEAR | SW_RHNE));
            v_bf16_st_tnsr(p2, result, convert_float128_to_bfloat128(pair1, SW_LINEAR | SW_RHNE));
          }
        } else {
          // General arbitrary-width path (covers 64, 192, 384, MLA 512, 576, and tails).
          for (; item < last; ++item) {
            float64 r = v_broadcast_element_f32(inverse, item);
            for (int col = 0; col < width; col += 128) {
              const int valid = s_i32_min(128, width - col);
              const int n0 = s_i32_min(64, valid);
              const int n1 = (valid > 64) ? (valid - 64) : 0;
              int5 p0 = {col, first + item, head, kv_h, 0};
              float64 a = (n0 == 64)
                              ? v_f32_ld_tnsr_b(p0, accumulator)
                              : v_f32_ld_tnsr_partial_b(p0, accumulator, (char)(n0 - 1), 0);
              float64 b = (float64)0.0f;
              if (n1 > 0) {
                int5 p1 = {col + 64, first + item, head, kv_h, 0};
                b = (n1 == 64)
                        ? v_f32_ld_tnsr_b(p1, accumulator)
                        : v_f32_ld_tnsr_partial_b(p1, accumulator, (char)(n1 - 1), 0);
              }
              float128 pair = {a * r, b * r};
              bfloat128 output = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
              if (valid == 128) {
                v_bf16_st_tnsr(p0, result, output);
              } else {
                v_bf16_st_tnsr_partial(p0, result, output, (char)(valid - 1), 0);
              }
            }
          }
        }
      }
    }
  }
}
