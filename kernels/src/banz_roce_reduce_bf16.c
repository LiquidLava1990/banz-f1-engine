// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Zero-Self-Copy RoCE BF16 All-Reduce Kernel (Pass-6 P6-17,
// `kernels/src/banz_roce_reduce_bf16.c`).
//
// Computes exact canonical fixed-order left-to-right FP32 RNE -> BF16 reduction:
//   float acc = fp32(t0[i]);
//   for (int r = 1; r < world_size; ++r) acc += fp32(t[r][i]);
//   if (flags & 1) acc += fp32(residual[i]);
//   out[i] = bf16_rhne(acc);
//
// Properties:
//   - Zero local self-copy: t0..t7 are independent 64-bit tensor base VAs (`t[rank] == src_va`).
//   - Race-free in-place `out == t[local_rank]` (all W inputs + optional residual are loaded
//     before writing `out` for each 128-element tile; each tile is owned by one TPC core).
//   - Exact `acc = fp32(t0) + fp32(t1)` initialization preserves `-0.0 + -0.0 = -0.0` (bit-identical
//     to `ge::FastArShmReducer::sum_bf16_n`).
//   - Pure VPU: 0 SFU LUTs, `.tpc_metadata[4] == 0x00`, 0 static VLM, 0 `.rodata`, 0 spills.
//   - Zero `SW_L0CS` on stores; streaming `SW_L0CS` on aligned 128-wide full loads only.
//   - Explicit `0` element offset on `*_partial` tail loads/stores (supports arbitrary odd `numel`).
//   - Fail-closed `int32` dimension bounds check on active tensors only (unused `t[W..7]` and
//     unreferenced `residual` descriptors are never queried or loaded).
//
// Tensor ABI (matches `banz::build_roce_reduce_tpc_params(BanzRoceReduceBf16, ...)`):
//   t0..t7   : BF16 1D [numel] per-sender rank slot buffers (unused t[W..7] point to dummy 1-elem);
//              in `flags & 4` (unary cast FP32->BF16), t0 is FP32 1D [numel] and t1..t7 are unread.
//   t8 (out) : BF16 1D [numel] (or FP32 1D [numel] when `(flags & 2) != 0` or `(flags & 8) != 0`)
//   t9 (res) : BF16 1D [numel] optional residual buffer (queried/read only when `(flags & 1) != 0`)
// SRF ABI:
//   SRF 0 (world_size) : int in [2, 8] (ignored in unary cast modes `flags & 4` / `flags & 8`)
//   SRF 1 (numel)      : int >= 1
//   SRF 2 (flags)      : int bitmask:
//                          bit 0 (1): fuse BF16 residual add (reduce modes)
//                          bit 1 (2): store FP32 output (BF16 inputs -> FP32 `out`)
//                          bit 2 (4): unary cast FP32 `t0` -> BF16 `out` (in-chain kSob TX cast)
//                          bit 3 (8): unary cast BF16 `t0` -> FP32 `out` (in-chain kSob RS+AG out)
// Grid:
//   grid_size = {ceil(numel / 128), 1, 1, 1, 1}
//   box_size  = {max(1, ceil(grid_size[0] / 24)), 1, 1, 1, 1}
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_roce_reduce_bf16.c -o banz_roce_reduce_bf16.o

#define RR_DIM0(T) ((int)get_dim_size((T), 0))

static inline float128 rr_ld_bf16_full(tensor t, int col) {
  const bfloat128 raw = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t, SW_L0CS);
  return v_convert_bf16_to_f32_all_b(raw);
}

static inline float128 rr_ld_bf16_full_lin(tensor t, int col) {
  const bfloat128 raw = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t, SW_L0CS);
  return convert_bfloat128_to_float128(raw, SW_LINEAR);
}

static inline float128 rr_ld_bf16_part(tensor t, int col, char last_idx) {
  const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, t, last_idx, 0);
  return convert_bfloat128_to_float128(raw, SW_LINEAR);
}

static inline float128 rr_add_f128(float128 a, float128 b) {
  return (float128){a.v1 + b.v1, a.v2 + b.v2};
}

static inline void rr_st_f32_part(tensor out, int col, float128 acc, int valid) {
  const int n0 = s_i32_min(valid, 64);
  v_f32_st_tnsr_partial((int5){col, 0, 0, 0, 0}, out, acc.v1, (char)(n0 - 1), 0);
  if (valid > 64) {
    v_f32_st_tnsr_partial((int5){col + 64, 0, 0, 0, 0}, out, acc.v2, (char)(valid - 65), 0);
  }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          tensor out, tensor residual,
          int world_size, int numel, int flags) {
  if (numel <= 0) return;
  const int cast_f32_to_bf16 = flags & 4;
  const int cast_bf16_to_f32 = flags & 8;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int total_tiles = (int)(((unsigned int)numel + 127u) >> 7u);
  const int full_tiles  = numel >> 7;
  const int t_end       = s_i32_min(end[0], total_tiles);
  const int fast_end    = s_i32_min(t_end, full_tiles);
  int tile = s_i32_max(begin[0], 0);

  if (cast_f32_to_bf16 != 0) {
    // Unary FP32 t0 -> BF16 out (in-chain pre-RDMA cast for BF16-wire FP32 AllReduce).
    if (RR_DIM0(t0) < numel || RR_DIM0(out) < numel) return;
    #pragma clang loop unroll(disable)
    for (; tile < fast_end; ++tile) {
      const int col = tile << 7;
      const float64 v0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t0, SW_L0CS);
      const float64 v1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, t0, SW_L0CS);
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE));
    }
    if (tile < t_end) {
      const int col = tile << 7;
      const int valid = s_i32_min(128, numel - col);
      if (valid > 0) {
        const int n0 = s_i32_min(valid, 64);
        const float64 v0 = v_f32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, t0, (char)(n0 - 1), 0);
        float64 v1 = 0.0f;
        if (valid > 64) {
          v1 = v_f32_ld_tnsr_partial_b((int5){col + 64, 0, 0, 0, 0}, t0, (char)(valid - 65), 0);
        }
        v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, out,
                               convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE),
                               (char)(valid - 1), 0);
      }
    }
    return;
  }

  if (cast_bf16_to_f32 != 0) {
    // Unary BF16 t0 -> FP32 out (in-chain post-AG cast for BF16-wire RS+AG AllReduce).
    if (RR_DIM0(t0) < numel || RR_DIM0(out) < numel) return;
    #pragma clang loop unroll(disable)
    for (; tile < fast_end; ++tile) {
      const int col = tile << 7;
      const float128 acc = rr_ld_bf16_full_lin(t0, col);
      v_f32_st_tnsr((int5){col, 0, 0, 0, 0}, out, acc.v1);
      v_f32_st_tnsr((int5){col + 64, 0, 0, 0, 0}, out, acc.v2);
    }
    if (tile < t_end) {
      const int col = tile << 7;
      const int valid = s_i32_min(128, numel - col);
      if (valid > 0) {
        const float128 acc = rr_ld_bf16_part(t0, col, (char)(valid - 1));
        rr_st_f32_part(out, col, acc, valid);
      }
    }
    return;
  }

  if (world_size < 2 || world_size > 8) return;
  const int add_res  = flags & 1;
  const int out_fp32 = flags & 2;

  // Fail-closed descriptor bounds checks (query active rank slots and residual ONLY).
  if (RR_DIM0(t0) < numel || RR_DIM0(t1) < numel || RR_DIM0(out) < numel) return;
  if (world_size > 2 && RR_DIM0(t2) < numel) return;
  if (world_size > 3 && RR_DIM0(t3) < numel) return;
  if (world_size > 4 && RR_DIM0(t4) < numel) return;
  if (world_size > 5 && RR_DIM0(t5) < numel) return;
  if (world_size > 6 && RR_DIM0(t6) < numel) return;
  if (world_size > 7 && RR_DIM0(t7) < numel) return;
  if (add_res != 0 && RR_DIM0(residual) < numel) return;

  if (out_fp32 != 0) {
    // BF16 inputs -> FP32 output (canonical left-to-right FP32 reduction, linear lane order).
    if (world_size == 4 && add_res == 0) {
      #pragma clang loop unroll(disable)
      for (; tile < fast_end; ++tile) {
        const int col = tile << 7;
        const float128 a0 = rr_ld_bf16_full_lin(t0, col);
        const float128 a1 = rr_ld_bf16_full_lin(t1, col);
        const float128 a2 = rr_ld_bf16_full_lin(t2, col);
        const float128 a3 = rr_ld_bf16_full_lin(t3, col);
        float128 acc = rr_add_f128(a0, a1);
        acc = rr_add_f128(acc, a2);
        acc = rr_add_f128(acc, a3);
        v_f32_st_tnsr((int5){col, 0, 0, 0, 0}, out, acc.v1);
        v_f32_st_tnsr((int5){col + 64, 0, 0, 0, 0}, out, acc.v2);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (; tile < fast_end; ++tile) {
        const int col = tile << 7;
        float128 acc = rr_add_f128(rr_ld_bf16_full_lin(t0, col), rr_ld_bf16_full_lin(t1, col));
        if (world_size > 2) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t2, col));
        if (world_size > 3) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t3, col));
        if (world_size > 4) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t4, col));
        if (world_size > 5) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t5, col));
        if (world_size > 6) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t6, col));
        if (world_size > 7) acc = rr_add_f128(acc, rr_ld_bf16_full_lin(t7, col));
        if (add_res != 0)   acc = rr_add_f128(acc, rr_ld_bf16_full_lin(residual, col));
        v_f32_st_tnsr((int5){col, 0, 0, 0, 0}, out, acc.v1);
        v_f32_st_tnsr((int5){col + 64, 0, 0, 0, 0}, out, acc.v2);
      }
    }
    if (tile < t_end) {
      const int col = tile << 7;
      const int valid = s_i32_min(128, numel - col);
      if (valid > 0) {
        const char last_idx = (char)(valid - 1);
        float128 acc = rr_add_f128(rr_ld_bf16_part(t0, col, last_idx),
                                   rr_ld_bf16_part(t1, col, last_idx));
        if (world_size > 2) acc = rr_add_f128(acc, rr_ld_bf16_part(t2, col, last_idx));
        if (world_size > 3) acc = rr_add_f128(acc, rr_ld_bf16_part(t3, col, last_idx));
        if (world_size > 4) acc = rr_add_f128(acc, rr_ld_bf16_part(t4, col, last_idx));
        if (world_size > 5) acc = rr_add_f128(acc, rr_ld_bf16_part(t5, col, last_idx));
        if (world_size > 6) acc = rr_add_f128(acc, rr_ld_bf16_part(t6, col, last_idx));
        if (world_size > 7) acc = rr_add_f128(acc, rr_ld_bf16_part(t7, col, last_idx));
        if (add_res != 0)   acc = rr_add_f128(acc, rr_ld_bf16_part(residual, col, last_idx));
        rr_st_f32_part(out, col, acc, valid);
      }
    }
    return;
  }

  if (world_size == 4 && add_res == 0) {
    // Hot TP4 fast path: parallel 4-slot loads + strict left-to-right (((t0 + t1) + t2) + t3).
    #pragma clang loop unroll(disable)
    for (; tile < fast_end; ++tile) {
      const int col = tile << 7;
      const float128 a0 = rr_ld_bf16_full(t0, col);
      const float128 a1 = rr_ld_bf16_full(t1, col);
      const float128 a2 = rr_ld_bf16_full(t2, col);
      const float128 a3 = rr_ld_bf16_full(t3, col);
      float128 acc = rr_add_f128(a0, a1);
      acc = rr_add_f128(acc, a2);
      acc = rr_add_f128(acc, a3);
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(acc, SW_RHNE));
    }
  } else if (world_size == 4) {
    // Hot TP4 + fused residual path: strict left-to-right ((((t0 + t1) + t2) + t3) + residual).
    #pragma clang loop unroll(disable)
    for (; tile < fast_end; ++tile) {
      const int col = tile << 7;
      const float128 a0 = rr_ld_bf16_full(t0, col);
      const float128 a1 = rr_ld_bf16_full(t1, col);
      const float128 a2 = rr_ld_bf16_full(t2, col);
      const float128 a3 = rr_ld_bf16_full(t3, col);
      const float128 ar = rr_ld_bf16_full(residual, col);
      float128 acc = rr_add_f128(a0, a1);
      acc = rr_add_f128(acc, a2);
      acc = rr_add_f128(acc, a3);
      acc = rr_add_f128(acc, ar);
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(acc, SW_RHNE));
    }
  } else {
    // General TP2..TP8 canonical left-to-right FP32 RNE reduction.
    #pragma clang loop unroll(disable)
    for (; tile < fast_end; ++tile) {
      const int col = tile << 7;
      float128 acc = rr_add_f128(rr_ld_bf16_full(t0, col), rr_ld_bf16_full(t1, col));
      if (world_size > 2) acc = rr_add_f128(acc, rr_ld_bf16_full(t2, col));
      if (world_size > 3) acc = rr_add_f128(acc, rr_ld_bf16_full(t3, col));
      if (world_size > 4) acc = rr_add_f128(acc, rr_ld_bf16_full(t4, col));
      if (world_size > 5) acc = rr_add_f128(acc, rr_ld_bf16_full(t5, col));
      if (world_size > 6) acc = rr_add_f128(acc, rr_ld_bf16_full(t6, col));
      if (world_size > 7) acc = rr_add_f128(acc, rr_ld_bf16_full(t7, col));
      if (add_res != 0)   acc = rr_add_f128(acc, rr_ld_bf16_full(residual, col));
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(acc, SW_RHNE));
    }
  }

  // Odd / non-128-multiple tail tile (if owned by this TPC core).
  if (tile < t_end) {
    const int col = tile << 7;
    const int valid = s_i32_min(128, numel - col);
    if (valid > 0) {
      const char last_idx = (char)(valid - 1);
      float128 acc = rr_add_f128(rr_ld_bf16_part(t0, col, last_idx),
                                 rr_ld_bf16_part(t1, col, last_idx));
      if (world_size > 2) acc = rr_add_f128(acc, rr_ld_bf16_part(t2, col, last_idx));
      if (world_size > 3) acc = rr_add_f128(acc, rr_ld_bf16_part(t3, col, last_idx));
      if (world_size > 4) acc = rr_add_f128(acc, rr_ld_bf16_part(t4, col, last_idx));
      if (world_size > 5) acc = rr_add_f128(acc, rr_ld_bf16_part(t5, col, last_idx));
      if (world_size > 6) acc = rr_add_f128(acc, rr_ld_bf16_part(t6, col, last_idx));
      if (world_size > 7) acc = rr_add_f128(acc, rr_ld_bf16_part(t7, col, last_idx));
      if (add_res != 0)   acc = rr_add_f128(acc, rr_ld_bf16_part(residual, col, last_idx));
      v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, out,
                             convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE),
                             last_idx, 0);
    }
  }
}
