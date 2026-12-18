// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Vectorized BF16 -> Symmetric INT4 Packed KV Write Kernel.
//
// Exact inverse of `banz_int4_kv_dequant_bf16.c` (100% ZERO SFU LUT `lookup_*` ops -> Direct-SCAL safe!):
//   - Replaces `v_f32_reduce_max` (which in Habana `tpc-clang` 2.7.33 silently emits `lookup_1c/2c 0x11f`
//     causing a PMMU page fault at `va 0x1a480` when Direct-SCAL runs without SFU LUT tables) with a
//     pure-VPU 6-step dual-group/group/shuffle butterfly reduction. Full 64 KiB VLM stays unlocked.
//   - Computes tile absmax in 128-wide BF16 first (exact, zero rounding error) before FP32 reduction.
//   - 2x unrolls along `tile` to coalesce two 128-byte tiles into a SINGLE full 256-byte cache-line
//     `v_u8_st_tnsr` write (zero partial-store RMW on even tile counts!).
//   - 100% ABI-compatible 2-SRF signature supporting BOTH nibble layouts via `num_tokens` sign:
//       * `num_tokens > 0`: Standard linear interleaved nibbles
//           `byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)`.
//       * `num_tokens < 0`: Pre-swizzled split-halves fast path (`T = -num_tokens`)
//           `byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)`
//           directly eliminating `convert_short256_to_char256` on quant AND all `unpack.i8`/`mov_dg`
//           on `banz_int4_kv_dequant_bf16` (`v_convert_i8_to_bf16_all_b`, exact `max_err = 0.000000`!).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c banz_int4_kv_quant_bf16.c
//
// Tensor 0 (in_bf16):    [D, T]     bfloat16 (input KV activations, D % 256 == 0)
// Tensor 1 (out_packed): [D/2, T]   uint8    (2 signed 4-bit two's-complement nibbles per byte)
// Tensor 2 (out_scales): [D/256, T] float32  (1 symmetric BF16-exact RHNE scale per 256-elem tile, P1-1)
// SRF 0 (num_tiles):     int        D / 256
// SRF 1 (num_tokens):    int        +T = linear interleaved, -T = pre-swizzled split-halves fast path

#include "../common/tpc_math_safe.h"

// Lane-local FP32 -> BF16 (RHNE) -> FP32 scale rounding (zero SW_LINEAR shuffle penalty, zero LUTs).
// Valid because all 64 lanes of `x` hold the identical broadcast tile scale from `banz_reduce_max_f32_nolut`.
static inline float64 banz_round_scale_bf16_local(const float64 x) {
  const float128 pair = {x, x};
  const bfloat128 bf = convert_float128_to_bfloat128(pair, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(bf).v1;
}

static inline float64 banz_reduce_max_f32_nolut(float64 x,
                                                const uchar256 m4,
                                                const uchar256 m2,
                                                const uchar256 m1) {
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

static inline ushort128 quant_tile_linear(const bfloat128 b0,
                                          const bfloat128 b1,
                                          const uchar256 m4,
                                          const uchar256 m2,
                                          const uchar256 m1,
                                          const float inv_7,
                                          tensor out_scales,
                                          const int5 cs) {
  const bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
  const float128 fm = convert_bfloat128_to_float128(bmax, SW_LINEAR);
  const float64 amax_v = banz_reduce_max_f32_nolut(v_f32_max_b(fm.v1, fm.v2), m4, m2, m1);

  // internal Track B P1-1 (Gate B): round scale to exact BF16 RHNE before storing so `dequant`
  // (`bf16(q * bf16(s))`) hits 0 inv_mis (0.00%) and matches the exact reciprocal used below.
  const float64 scale_bf = banz_round_scale_bf16_local(amax_v * inv_7);
  const float64 scale_v = v_f32_sel_grt_f32_b(scale_bf, 0.0f, scale_bf, 1.0f);
  v_f32_st_tnsr_partial(cs, out_scales, scale_v, 0, 0);
  const float64 inv_scale_v =
      v_f32_sel_grt_f32_b(scale_bf, 0.0f, tpc_rcp_nonneg_f32(scale_v), 0.0f);

  const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);

  const int64 q0 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q1 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q2 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q3 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;

  const int128 iq_lo = {q0, q1};
  const int128 iq_hi = {q2, q3};
  const short128 sq_lo = convert_int128_to_short128(iq_lo, SW_LINEAR);
  const short128 sq_hi = convert_int128_to_short128(iq_hi, SW_LINEAR);

  const short256 sq_all = {sq_lo, sq_hi};
  const ushort128 u16 = (ushort128)convert_short256_to_char256(sq_all, SW_LINEAR);
  return (u16 & (unsigned short)0x000Fu) | ((u16 >> (unsigned short)4) & (unsigned short)0x00F0u);
}

static inline ushort128 quant_tile_swizzled(const bfloat128 b0,
                                            const bfloat128 b1,
                                            const uchar256 m4,
                                            const uchar256 m2,
                                            const uchar256 m1,
                                            const float inv_7,
                                            tensor out_scales,
                                            const int5 cs) {
  const bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
  const float128 fm = convert_bfloat128_to_float128(bmax, SW_LINEAR);
  const float64 amax_v = banz_reduce_max_f32_nolut(v_f32_max_b(fm.v1, fm.v2), m4, m2, m1);

  // internal Track B P1-1 (Gate B): round scale to exact BF16 RHNE before storing so `dequant`
  // (`bf16(q * bf16(s))`) hits 0 inv_mis (0.00%) and matches the exact reciprocal used below.
  const float64 scale_bf = banz_round_scale_bf16_local(amax_v * inv_7);
  const float64 scale_v = v_f32_sel_grt_f32_b(scale_bf, 0.0f, scale_bf, 1.0f);
  v_f32_st_tnsr_partial(cs, out_scales, scale_v, 0, 0);
  const float64 inv_scale_v =
      v_f32_sel_grt_f32_b(scale_bf, 0.0f, tpc_rcp_nonneg_f32(scale_v), 0.0f);

  const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);

  const int64 q0 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q1 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q2 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q3 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;

  const int128 iq_lo = {q0, q1};
  const int128 iq_hi = {q2, q3};
  // Split-halves pack: low nibble = q[0..127], high nibble = q[128..255].
  // Eliminates convert_short256_to_char256 here AND all unpack.i8/mov_dg in dequant!
  const ushort128 u_lo = (ushort128)convert_int128_to_short128(iq_lo, SW_LINEAR);
  const ushort128 u_hi = (ushort128)convert_int128_to_short128(iq_hi, SW_LINEAR);
  return u_lo | (u_hi << (unsigned short)4);
}

void main(tensor in_bf16,
          tensor out_packed,
          tensor out_scales,
          int num_tiles,
          int num_tokens) {
  const int is_swizzled = (num_tokens < 0) ? 1 : 0;
  const int total_tokens = is_swizzled ? (-num_tokens) : num_tokens;

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int t_begin    = idx_start[1];
  const int t_end      = s_i32_min(idx_end[1], total_tokens);
  const int tile_begin = idx_start[0];
  const int tile_end   = s_i32_min(idx_end[0], num_tiles);

  const float inv_7 = 1.0f / 7.0f;
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);

  if (is_swizzled) {
    for (int t = t_begin; t < t_end; ++t) {
      int tile = tile_begin;
      int5 ci = {tile << 8, t, 0, 0, 0};
      int5 cp = {tile << 7, t, 0, 0, 0};
      int5 cs = {tile,      t, 0, 0, 0};

      for (; tile + 1 < tile_end; tile += 2) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
        const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
        const bfloat128 b2 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
        const bfloat128 b3 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;

        const ushort128 p0 = quant_tile_swizzled(b0, b1, m4, m2, m1, inv_7, out_scales, cs); cs[0] += 1;
        const ushort128 p1 = quant_tile_swizzled(b2, b3, m4, m2, m1, inv_7, out_scales, cs); cs[0] += 1;

        // Full 256-byte cache-line store (zero partial-store RMW!).
        const ushort256 pair = {p0, p1};
        v_u8_st_tnsr(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR));
        cp[0] += 256;
      }
      if (tile < tile_end) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
        const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16);
        const ushort128 p0 = quant_tile_swizzled(b0, b1, m4, m2, m1, inv_7, out_scales, cs);
        const ushort256 pair = {p0, (ushort128)0};
        v_u8_st_tnsr_partial(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR), 127, 0);
      }
    }
    return;
  }

  for (int t = t_begin; t < t_end; ++t) {
    int tile = tile_begin;
    int5 ci = {tile << 8, t, 0, 0, 0};
    int5 cp = {tile << 7, t, 0, 0, 0};
    int5 cs = {tile,      t, 0, 0, 0};

    for (; tile + 1 < tile_end; tile += 2) {
      const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b2 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b3 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;

      const ushort128 p0 = quant_tile_linear(b0, b1, m4, m2, m1, inv_7, out_scales, cs); cs[0] += 1;
      const ushort128 p1 = quant_tile_linear(b2, b3, m4, m2, m1, inv_7, out_scales, cs); cs[0] += 1;

      const ushort256 pair = {p0, p1};
      v_u8_st_tnsr(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR));
      cp[0] += 256;
    }
    if (tile < tile_end) {
      const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16);
      const ushort128 p0 = quant_tile_linear(b0, b1, m4, m2, m1, inv_7, out_scales, cs);
      const ushort256 pair = {p0, (ushort128)0};
      v_u8_st_tnsr_partial(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR), 127, 0);
    }
  }
}

