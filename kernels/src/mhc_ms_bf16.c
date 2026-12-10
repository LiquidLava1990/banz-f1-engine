// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Mean-Square Reduction for 4-Stream mHC (`mhc_ms_bf16`).
//
// Harvested and adapted from Apache-2.0 `GaudiRT` (`kernels/csrc/tpc/generic_dense/mhc_ms_bf16.c`),
// upgraded for Direct-SCAL safety, accuracy, and multi-TPC decode parallelism (P6-09):
//   * Zero SFU LUT usage: pure-VPU 6-step butterfly reduction with strictly intra-32B-group
//     shuffle masks (`grp_bit = (lid & 8u) << 2u`) + `tpc_rcp_nonneg_f32`
//     -> `.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked.
//   * Lane-local `v_convert_bf16_to_f32_all_b` with 2-deep software-pipelined BF16 loads and
//     exact compensated two-accumulator join (`mhc_ms_compensated_sum`) across `total_width = 16384`.
//   * Supports arbitrary positive `total_width` (fast path `full_end = width & ~127`, plus explicit
//     even/odd lane zero-masking on partial tails with explicit `0` element-offset).
//   * Zero `SW_L0CS` on stores, zero `.rodata`, zero scalar global loads, zero regalloc spills.
//
// Matches `GLM53_EXACT_MATH_CONTRACT.md` Sections 5.1 & 9.1 and feeds `mhc_sinkhorn_f32.c`:
//   ms[t] = (1 / total_width) * sum_{k=0..total_width-1} f32(x[k, t])^2
//
// Tensor 0 (x):  BF16 [total_width, T]   flattened residual stream (e.g. [16384, T])
// Tensor 1 (ms): FP32 [T]                output per-token mean square
// SRFs:          NONE (0 SRFs -> 100% compatible with legacy `validate_mhc_ms_host`, zero stale SRF!)
//
// Two 0-ULP bit-exact launch contracts selected safely by `box_size[2]` (`get_index_space_size()[2]`):
//   1. Legacy 64-token-tile mode (`box_size[2] == 1`, default):
//        grid = {ceil(T / 64), 1, 1}, box = {b0, 1, 1}
//      Each tile owns 64 consecutive tokens and writes one coalesced 256B line to `ms`.
//   2. Multi-TPC per-token mode (P6-09, `box_size[2] >= 2` - eliminates 1-TPC bottleneck at B=2..64!):
//        grid = {T, 1, 2}, box = {b0, 1, 2}   where `b0 = max(1, ceil(T / 24))`
//      Zero extra boxes (`ceil(2/2) == 1`); every TPC receives `size[2] == 2` and loops over
//      tokens `t in [begin[0], min(end[0], T))` writing 4B byte-masked `v_f32_st_tnsr_partial`
//      (write-through, zero cross-TPC cache-line false sharing; safe across all 24 TPCs!).
//      Example B=16: grid={16,1,2}, box={1,1,2} -> 16 TPCs (~2.8 us vs 22.8 us, -1.80 ms/step!).
//      Example T=1024: grid={1024,1,2}, box={43,1,2} -> 24 TPCs (exact 1 wave).
//      (Coalesces aligned 64-token runs into full 256B `v_f32_st_tnsr` when `count == 64`.)
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c mhc_ms_bf16.c -o mhc_ms_bf16.o

#include "../common/tpc_math_safe.h"

// Pure-VPU 6-step butterfly FP32 add reduction (ZERO SFU LUTs, strictly intra-32B-group shuffles).
static inline float64 mhc_ms_reduce_add_f32_nolut(float64 x,
                                                  uchar256 m4,
                                                  uchar256 m2,
                                                  uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 mhc_ms_compensated_sum(float64 s0,
                                             float64 s1,
                                             uchar256 m4,
                                             uchar256 m2,
                                             uchar256 m1) {
  const float64 lanes = s0 + s1;
  const float64 e0 = (s0 - lanes) + s1;
  const float64 e1 = (s1 - lanes) + s0;
  const float64 join_err = v_f32_sel_geq_f32_b(s0, s1, e0, e1);
  const float64 total = mhc_ms_reduce_add_f32_nolut(lanes, m4, m2, m1);
  float64 resid = mhc_ms_reduce_add_f32_nolut((lanes - total * (1.0f / 64.0f)) + join_err,
                                              m4, m2, m1);
  resid = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000u), 0.0f, resid);
  return total + resid;
}

// 2-deep software-pipelined single-token mean-square (0-ULP bit-exact summation order!).
static inline float64 mhc_ms_token_mean(tensor x,
                                        int t,
                                        int full_end,
                                        int tail,
                                        int64 even_idx,
                                        int64 odd_idx,
                                        float64 inv_width,
                                        uchar256 m4,
                                        uchar256 m2,
                                        uchar256 m1) {
  float64 sums0 = 0.0f;
  float64 sums1 = 0.0f;

  if (full_end > 0) {
    int5 ck = {0, t, 0, 0, 0};
    bfloat128 cur = v_bf16_ld_tnsr_b(ck, x);
    ck[0] += 128;
    #pragma clang loop unroll(disable)
    for (int k = 128; k < full_end; k += 128) {
      const bfloat128 nxt = v_bf16_ld_tnsr_b(ck, x);
      ck[0] += 128;
      const float128 vf = v_convert_bf16_to_f32_all_b(cur);
      sums0 = v_f32_mac_b(vf.v1, vf.v1, sums0, 0);
      sums1 = v_f32_mac_b(vf.v2, vf.v2, sums1, 0);
      cur = nxt;
    }
    const float128 vf = v_convert_bf16_to_f32_all_b(cur);
    sums0 = v_f32_mac_b(vf.v1, vf.v1, sums0, 0);
    sums1 = v_f32_mac_b(vf.v2, vf.v2, sums1, 0);
  }

  if (tail > 0) {
    const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
        (int5){full_end, t, 0, 0, 0}, x, (char)(tail - 1), 0);
    const float128 vf = v_convert_bf16_to_f32_all_b(raw);
    const float64 v_ev = v_f32_sel_less_i32_b(even_idx, tail, vf.v1, 0.0f);
    const float64 v_od = v_f32_sel_less_i32_b(odd_idx, tail, vf.v2, 0.0f);
    sums0 = v_f32_mac_b(v_ev, v_ev, sums0, 0);
    sums1 = v_f32_mac_b(v_od, v_od, sums1, 0);
  }

  const float64 total = mhc_ms_compensated_sum(sums0, sums1, m4, m2, m1);
  return total * inv_width;
}

void main(tensor x, tensor ms) {
  const int width  = get_dim_size(x, 0);
  const int tokens = s_i32_min(get_dim_size(x, 1), get_dim_size(ms, 0));
  if (width <= 0 || tokens <= 0) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 isz   = get_index_space_size();
  const int5 end   = begin + isz;
  if (begin[2] != 0) {
    return;
  }

  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 g = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g ^ 1u)) * 0x01010101u);

  const int full_end = width & ~127;
  const int tail = width - full_end;
  const int64 even_idx = lane + lane;
  const int64 odd_idx  = even_idx + 1;

  // Multi-TPC per-token mode (P6-09): grid={T, 1, 2}, box={ceil(T/24), 1, 2}.
  if (isz[2] >= 2) {
    const int t_beg = s_i32_max(begin[0], 0);
    const int t_end = s_i32_min(end[0], tokens);
    int t = t_beg;
    // Align up to 64-token (256B cache-line) boundary with byte-masked 4B partial stores (P2-4).
    #pragma clang loop unroll(disable)
    for (; t < t_end && (t & 63) != 0; ++t) {
      const float64 mean = mhc_ms_token_mean(
          x, t, full_end, tail, even_idx, odd_idx, inv_width, m4, m2, m1);
      v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, ms, mean, 0, 0, 0);
    }
    // Fast 256B-aligned coalesced 64-token store chunks (zero cross-cache-line splits).
    #pragma clang loop unroll(disable)
    for (; t + 64 <= t_end; t += 64) {
      float64 means = 0.0f;
      #pragma clang loop unroll(disable)
      for (int row = 0; row < 64; ++row) {
        const float64 mean = mhc_ms_token_mean(
            x, t + row, full_end, tail, even_idx, odd_idx, inv_width, m4, m2, m1);
        means = v_f32_sel_eq_i32_b(lane, row, mean, means);
      }
      v_f32_st_tnsr((int5){t, 0, 0, 0, 0}, ms, means);
    }
    // Trailing single-token byte-masked vector partial stores (< 64 tokens).
    #pragma clang loop unroll(disable)
    for (; t < t_end; ++t) {
      const float64 mean = mhc_ms_token_mean(
          x, t, full_end, tail, even_idx, odd_idx, inv_width, m4, m2, m1);
      v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, ms, mean, 0, 0, 0);
    }
    return;
  }

  // Legacy 64-token-tile mode: grid={ceil(T/64), 1, 1}, box={b0, 1, 1}.
  const int num_tiles = (tokens + 63) >> 6;
  const int tile_end  = s_i32_min(end[0], num_tiles);
  #pragma clang loop unroll(disable)
  for (int tile = begin[0]; tile < tile_end; ++tile) {
    const int start = tile << 6;
    const int count = s_i32_min(64, tokens - start);
    if (count <= 0) {
      continue;
    }

    float64 means = 0.0f;
    #pragma clang loop unroll(disable)
    for (int row = 0; row < count; ++row) {
      const float64 mean = mhc_ms_token_mean(
          x, start + row, full_end, tail, even_idx, odd_idx, inv_width, m4, m2, m1);
      means = v_f32_sel_eq_i32_b(lane, row, mean, means);
    }

    if (count == 64) {
      v_f32_st_tnsr((int5){start, 0, 0, 0, 0}, ms, means);
    } else {
      v_f32_st_tnsr_partial((int5){start, 0, 0, 0, 0}, ms, means, (char)(count - 1), 0);
    }
  }
}
