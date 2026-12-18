// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Exact Rank-Order 4-Rank FP32 Sum Kernel.
//
// Computes strict left-associative FP32 IEEE-754 RNE summation:
//   out[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i]
// matching `rank_order_collective` bit-for-bit with no reassociation.
//
// Properties:
//   - Race-free in-place `out == r[local_rank]`: all four rank vectors are loaded
//     before writing `out` for each 64-element tile.
//   - Uses sequential `v_f32_add_b` intrinsics so tree reassociation cannot occur.
//   - Preserves `-0.0 + -0.0 = -0.0`, subnormals, infinities, and NaN payloads per IEEE-754.
//   - Pure VPU: 0 SFU LUTs, `.tpc_metadata[4] == 0x00`, 0 static VLM, 0 `.rodata`, 0 spills.
//   - Streaming `SW_L0CS` on aligned 64-wide (256 B) full loads only; zero `SW_L0CS` on stores.
//   - Explicit `0` element offset on `*_partial` tail loads/stores for odd `n` without OOB writes.
//
// Tensors (1-D F32, dim 0 fastest):
//   0 r0  F32 [n]
//   1 r1  F32 [n]
//   2 r2  F32 [n]
//   3 r3  F32 [n]
//   4 out F32 [n]
// SRF:
//   0 n   int >= 1 (element count)
// Index space:
//   {ceil(n / 64)}: each member processes 64 FP32 elements (1 float64 vector).

#define S4_DIM0(T) ((int)get_dim_size((T), 0))

static inline float64 s4_add4(float64 v0, float64 v1, float64 v2, float64 v3) {
  float64 s = v_f32_add_b(v0, v1);
  s = v_f32_add_b(s, v2);
  s = v_f32_add_b(s, v3);
  return s;
}

static inline void s4_step_full(tensor r0, tensor r1, tensor r2, tensor r3,
                                tensor out, int col) {
  const int5 at = {col, 0, 0, 0, 0};
  const float64 v0 = v_f32_ld_tnsr_b(at, r0, SW_L0CS);
  const float64 v1 = v_f32_ld_tnsr_b(at, r1, SW_L0CS);
  const float64 v2 = v_f32_ld_tnsr_b(at, r2, SW_L0CS);
  const float64 v3 = v_f32_ld_tnsr_b(at, r3, SW_L0CS);
  v_f32_st_tnsr(at, out, s4_add4(v0, v1, v2, v3), 0);
}

static inline void s4_step_tail(tensor r0, tensor r1, tensor r2, tensor r3,
                                tensor out, int col, char last_idx) {
  const int5 at = {col, 0, 0, 0, 0};
  const float64 v0 = v_f32_ld_tnsr_partial_b(at, r0, last_idx, 0);
  const float64 v1 = v_f32_ld_tnsr_partial_b(at, r1, last_idx, 0);
  const float64 v2 = v_f32_ld_tnsr_partial_b(at, r2, last_idx, 0);
  const float64 v3 = v_f32_ld_tnsr_partial_b(at, r3, last_idx, 0);
  v_f32_st_tnsr_partial(at, out, s4_add4(v0, v1, v2, v3), last_idx, 0);
}

void main(tensor r0, tensor r1, tensor r2, tensor r3, tensor out, int n) {
  if (n <= 0) return;
  if (S4_DIM0(r0) < n || S4_DIM0(r1) < n || S4_DIM0(r2) < n ||
      S4_DIM0(r3) < n || S4_DIM0(out) < n) {
    return;
  }
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int total_tiles = (int)(((unsigned int)n + 63u) >> 6u);
  const int full_tiles = n >> 6;
  const int t_end = s_i32_min(end[0], total_tiles);
  const int fast_end = s_i32_min(t_end, full_tiles);
  int tile = s_i32_max(begin[0], 0);
  #pragma clang loop unroll(disable)
  for (; tile < fast_end; ++tile) {
    s4_step_full(r0, r1, r2, r3, out, tile << 6);
  }
  if (tile < t_end) {
    const int col = tile << 6;
    const int valid = s_i32_min(64, n - col);
    if (valid > 0) {
      s4_step_tail(r0, r1, r2, r3, out, col, (char)(valid - 1));
    }
  }
}
