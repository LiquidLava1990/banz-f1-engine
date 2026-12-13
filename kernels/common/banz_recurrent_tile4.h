// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each FP32 state row has two independent 64-column address streams.
// Advance each stream only after consuming its current row.
#define BANZ_TILE4_LOAD_NEXT(state, lo, hi, a, b) do { \
  (lo)[1] += 1; \
  (a) = v_f32_ld_tnsr_b((lo), (state), 0); \
  (hi)[1] += 1; \
  (b) = v_f32_ld_tnsr_b((hi), (state), 0); \
} while (0)

#define BANZ_TILE4_STORE_NEXT(state, lo, hi, a, b) do { \
  (lo)[1] += 1; \
  v_f32_st_tnsr((lo), (state), (a), 0); \
  (hi)[1] += 1; \
  v_f32_st_tnsr((hi), (state), (b), 0); \
} while (0)

// Four FP32 state rows per vector, one 16-column slice per dual group.
// Transposing row and slice coordinates is its own inverse. Each pair of
// vectors still covers the original low/high 64 columns in the same order.
#define BANZ_TILE4_DG(x, j, mask, old) \
  v_f32_mov_dual_group_all_b((x), 0xffffffffu, j, j, j, j, mask, (old))

#define BANZ_TILE4_COL(out, j, a, b, c, d) do { \
  (out) = BANZ_TILE4_DG(a, j, MkWrA(3,0,0,0), (float64)0.0f); \
  (out) = BANZ_TILE4_DG(b, j, MkWrA(0,3,0,0), out); \
  (out) = BANZ_TILE4_DG(c, j, MkWrA(0,0,3,0), out); \
  (out) = BANZ_TILE4_DG(d, j, MkWrA(0,0,0,3), out); \
} while (0)

#define BANZ_TILE4_TRANSPOSE(a, b, c, d) do { \
  float64 t0, t1, t2, t3; \
  BANZ_TILE4_COL(t0, 0, a,b,c,d); \
  BANZ_TILE4_COL(t1, 1, a,b,c,d); \
  BANZ_TILE4_COL(t2, 2, a,b,c,d); \
  BANZ_TILE4_COL(t3, 3, a,b,c,d); \
  (a)=t0; (b)=t1; (c)=t2; (d)=t3; \
} while (0)

#define BANZ_TILE4_EXPAND(dst, lo, hi, j) do { \
  (dst)[2*(j)]   = BANZ_TILE4_DG(lo, j, MkWrA(3,3,3,3), (float64)0.0f); \
  (dst)[2*(j)+1] = BANZ_TILE4_DG(hi, j, MkWrA(3,3,3,3), (float64)0.0f); \
} while (0)

static inline float64 banz_tile4_dot(
    float64 a0, float64 a1, float64 b0, float64 b1,
    float64 c0, float64 c1, float64 d0, float64 d1,
    __local__ float64* x, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 a = v_f32_mac_b(a1, x[1], a0*x[0], 0);
  const float64 b = v_f32_mac_b(b1, x[3], b0*x[2], 0);
  const float64 c = v_f32_mac_b(c1, x[5], c0*x[4], 0);
  const float64 d = v_f32_mac_b(d1, x[7], d0*x[6], 0);
  // Keep the original XOR reduction tree across columns 32,16,8,4,2,1.
  float64 sum = (a+c)+(b+d);
  sum += v_f32_mov_group_b(sum, 0xffffffffu, SW_GROUP0_EN | SW_GROUP1_EN |
      SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, sum);
  sum += v_f32_shuffle_b(sum, m4, 0, sum);
  sum += v_f32_shuffle_b(sum, m2, 0, sum);
  return sum + v_f32_shuffle_b(sum, m1, 0, sum);
}
