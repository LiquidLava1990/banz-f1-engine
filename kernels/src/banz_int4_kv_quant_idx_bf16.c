// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Index-Addressed BF16 -> Symmetric INT4 Packed KV Write Kernel.
//
// Fable Wave 2 sibling of `banz_int4_kv_quant_bf16.c` (original left untouched for backward compatibility).
// Reads destination row indices from an INT32 `dst_pos` tensor and writes directly into the full KV arena
// (`out_packed`, `out_scales`), allowing callers (e.g. `banz_qwen4_runner.cpp`) to pre-register a single
// static TPC descriptor via `get_or_prep_tpc` once without descriptor patching or splitting the chain.
//
// Exact 0-ULP inverse of `banz_int4_kv_dequant_bf16.c` and bit-identical to `banz_int4_kv_quant_bf16.c`:
//   - Zero SFU LUT `lookup_*` ops (pure-VPU 6-step butterfly max with explicit intra-32B `grp_bit`).
//   - BF16 absmax -> FP32 reduction -> exact BF16 RHNE tile scale (`0` inv_mis on dequant).
//   - Pure-VPU scaled Newton-Raphson `tpc_rcp_nonneg_f32` (`tpc_math_safe.h`).
//   - 2x unrolled along `tile` to coalesce two 128-byte tiles into ONE full 256-byte `v_u8_st_tnsr`
//     (zero partial-store RMW on `D=512` TP1!) AND ONE coalesced 2-F32 `v_f32_st_tnsr_partial`
//     scale write. Odd trailing tile (including `D=256` TP2/TP4) uses clean partial stores.
//   - Supports BOTH nibble layouts via `num_tokens` sign:
//       * `num_tokens > 0`: linear interleaved `byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)`.
//       * `num_tokens < 0`: pre-swizzled split-halves `byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)`.
//   - Supports direct AND strided multi-sequence row addressing:
//       * `slot_stride == 0`: `dst_row = dst_pos[t]`
//           (decode B=1 using `s_positions`, or decode B>1 ragged `slot_ids` using `slot*max_seq+pos`).
//       * `slot_stride > 0`:  `dst_row = (t / rps) * slot_stride + dst_pos[t]`
//           where `rps = (rows_per_seq > 1) ? rows_per_seq : 1` and `0 <= dst_pos[t] < slot_stride`
//           (decode B>1 contiguous slots: `slot_stride = max_seq, rows_per_seq = 1`;
//            verify T = blk * B: `slot_stride = max_seq, rows_per_seq = blk`).
//     Any out-of-range row (`pos < 0`, `pos >= slot_stride`, overflow, or `dst_row >= row_cap`) is skipped.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_int4_kv_quant_idx_bf16.c -o banz_int4_kv_quant_idx_bf16.o
//
// Tensor 0 (in_bf16):    [D, T]                  bfloat16 (input KV activations, D = num_tiles * 256)
// Tensor 1 (dst_pos):    [T]                     int32    (per-token position or direct arena row)
// Tensor 2 (out_packed): [D/2, total_dst_rows]   uint8    (full KV packed INT4 arena base)
// Tensor 3 (out_scales): [D/256, total_dst_rows] float32  (full KV FP32 BF16-rounded scale arena base)
// SRF 0 (num_tiles):     int   D / 256 (>= 1; 2 for D=512 TP1, 1 for D=256 TP2/TP4)
// SRF 1 (num_tokens):    int   +T = linear interleaved, -T = pre-swizzled split-halves (0/INT_MIN rejected)
// SRF 2 (total_dst_rows):int   logical arena row cap (clamped to min(dim1(out_packed), dim1(out_scales)))
// SRF 3 (slot_stride):   int   0 = direct dst_pos[t]; >0 = max_seq stride per sequence (<0 rejected)
// SRF 4 (rows_per_seq):  int   <=1 treated as 1 (decode); blk (e.g. 8) for batched verify T = blk * B
//
// Recommended Grid / Box:
//   grid = {num_tiles, T, 1}, box = {num_tiles, max(1, (T + 23) / 24), 1}

#include "../common/tpc_math_safe.h"

static inline int kvqi_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) {
    x -= d;
    ++q;
  }
  return q;
}

// Overflow-free checked unsigned multiply: returns a * b if a * b < cap, else -1.
// Requires a >= 0, b > 0, cap > 0 (zero 64-bit runtime libcalls).
static inline int kvqi_mul_checked(int a, int b, int cap) {
  if (a <= 0) return 0;
  unsigned int ua = (unsigned int)a;
  unsigned int ub = (unsigned int)b;
  const unsigned int ucap = (unsigned int)cap;
  unsigned int acc = 0u;
  #pragma clang loop unroll(disable)
  while (ua != 0u) {
    if ((ua & 1u) != 0u) {
      if (ub >= ucap || ucap - acc <= ub) return -1;
      acc += ub;
    }
    ua >>= 1u;
    if (ua != 0u) {
      if (ub >= ucap || ucap - ub <= ub) return -1;
      ub += ub;
    }
  }
  return (int)acc;
}

// Lane-local FP32 -> BF16 (RHNE) -> FP32 scale rounding (zero SW_LINEAR shuffle penalty, zero LUTs).
static inline float64 kvqi_round_scale_bf16_local(const float64 x) {
  const float128 pair = {x, x};
  const bfloat128 bf = convert_float128_to_bfloat128(pair, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(bf).v1;
}

static inline float64 kvqi_reduce_max_f32_nolut(float64 x,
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

static inline float64 kvqi_tile_scale_bf(const bfloat128 b0,
                                         const bfloat128 b1,
                                         const uchar256 m4,
                                         const uchar256 m2,
                                         const uchar256 m1,
                                         const float inv_7) {
  const bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
  const float128 fm = convert_bfloat128_to_float128(bmax, SW_LINEAR);
  const float64 amax_v = kvqi_reduce_max_f32_nolut(v_f32_max_b(fm.v1, fm.v2), m4, m2, m1);
  // Round tile scale to exact BF16 RHNE (matches banz_int4_kv_quant_bf16.c bit-for-bit).
  return kvqi_round_scale_bf16_local(amax_v * inv_7);
}

static inline ushort128 kvqi_pack_tile(const bfloat128 b0,
                                       const bfloat128 b1,
                                       const float64 inv_scale_v,
                                       const int is_swizzled) {
  const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);

  const int64 q0 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q1 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q2 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q3 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;

  const int128 iq_lo = {q0, q1};
  const int128 iq_hi = {q2, q3};
  const short128 sq_lo = convert_int128_to_short128(iq_lo, SW_LINEAR);
  const short128 sq_hi = convert_int128_to_short128(iq_hi, SW_LINEAR);

  if (is_swizzled) {
    const ushort128 u_lo = (ushort128)sq_lo;
    const ushort128 u_hi = (ushort128)sq_hi;
    return u_lo | (u_hi << (unsigned short)4);
  }
  const short256 sq_all = {sq_lo, sq_hi};
  const ushort128 u16 = (ushort128)convert_short256_to_char256(sq_all, SW_LINEAR);
  return (u16 & (unsigned short)0x000Fu) | ((u16 >> (unsigned short)4) & (unsigned short)0x00F0u);
}

void main(tensor in_bf16,
          tensor dst_pos,
          tensor out_packed,
          tensor out_scales,
          int num_tiles,
          int num_tokens,
          int total_dst_rows,
          int slot_stride,
          int rows_per_seq) {
  // Fail-closed parameter and int32 overflow guards.
  if (num_tiles <= 0 || num_tiles > (0x7FFFFFFF >> 8)) return;
  if (num_tokens == 0 || num_tokens == (-2147483647 - 1)) return;
  if (total_dst_rows <= 0 || slot_stride < 0) return;

  const int is_swizzled = (num_tokens < 0) ? 1 : 0;
  const int total_tokens = is_swizzled ? (-num_tokens) : num_tokens;

  if ((int)get_dim_size(in_bf16, 0) < (num_tiles << 8) ||
      (int)get_dim_size(in_bf16, 1) < total_tokens ||
      (int)get_dim_size(dst_pos, 0) < total_tokens ||
      (int)get_dim_size(out_packed, 0) < (num_tiles << 7) ||
      (int)get_dim_size(out_scales, 0) < num_tiles) {
    return;
  }

  const int row_cap = s_i32_min(
      total_dst_rows,
      s_i32_min((int)get_dim_size(out_packed, 1), (int)get_dim_size(out_scales, 1)));
  if (row_cap <= 0) return;

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int t_begin    = s_i32_max(idx_start[1], 0);
  const int t_end      = s_i32_min(idx_end[1], total_tokens);
  const int tile_begin = s_i32_max(idx_start[0], 0);
  const int tile_end   = s_i32_min(idx_end[0], num_tiles);
  if (t_begin >= t_end || tile_begin >= tile_end) return;

  const int rps    = (rows_per_seq > 1) ? rows_per_seq : 1;
  const int rps_p2 = ((rps & (rps - 1)) == 0) ? 1 : 0;
  const int rps_sh = rps_p2 ? (int)s_u32_find_first((unsigned int)rps, SW_FIND_ONE | SW_LSB) : 0;

  const float inv_7 = 1.0f / 7.0f;
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  #pragma clang loop unroll(disable)
  for (int t = t_begin; t < t_end; ++t) {
    const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, dst_pos));
    int dst_row = pos;
    if (slot_stride > 0) {
      if ((unsigned int)pos >= (unsigned int)slot_stride) continue;
      const int seq_b = kvqi_div(t, rps, rps_p2, rps_sh);
      const int seq_base = kvqi_mul_checked(seq_b, slot_stride, row_cap);
      if (seq_base < 0) continue;
      if ((unsigned int)pos >= (unsigned int)(row_cap - seq_base)) continue;
      dst_row = seq_base + pos;
    } else {
      if ((unsigned int)dst_row >= (unsigned int)row_cap) continue;
    }

    int tile = tile_begin;
    int5 ci = {tile << 8, t,       0, 0, 0};
    int5 cp = {tile << 7, dst_row, 0, 0, 0};
    int5 cs = {tile,      dst_row, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (; tile + 1 < tile_end; tile += 2) {
      const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b2 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b3 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;

      const float64 sb0 = kvqi_tile_scale_bf(b0, b1, m4, m2, m1, inv_7);
      const float64 sc0 = v_f32_sel_grt_f32_b(sb0, 0.0f, sb0, 1.0f);
      const float64 is0 = v_f32_sel_grt_f32_b(sb0, 0.0f, tpc_rcp_nonneg_f32(sc0), 0.0f);
      const ushort128 p0 = kvqi_pack_tile(b0, b1, is0, is_swizzled);

      const float64 sb1 = kvqi_tile_scale_bf(b2, b3, m4, m2, m1, inv_7);
      const float64 sc1 = v_f32_sel_grt_f32_b(sb1, 0.0f, sb1, 1.0f);
      const float64 is1 = v_f32_sel_grt_f32_b(sb1, 0.0f, tpc_rcp_nonneg_f32(sc1), 0.0f);
      const ushort128 p1 = kvqi_pack_tile(b2, b3, is1, is_swizzled);

      // Coalesced 2-F32 scale write (lanes 0, 1) and full 256-byte cache-line packed write.
      const float64 sc_pair = v_f32_sel_eq_u32_b(lid, 0u, sc0, sc1);
      v_f32_st_tnsr_partial(cs, out_scales, sc_pair, 1, 0, 0);
      cs[0] += 2;

      const ushort256 pair = {p0, p1};
      v_u8_st_tnsr(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR));
      cp[0] += 256;
    }

    if (tile < tile_end) {
      const bfloat128 b0 = v_bf16_ld_tnsr_b(ci, in_bf16); ci[0] += 128;
      const bfloat128 b1 = v_bf16_ld_tnsr_b(ci, in_bf16);

      const float64 sb0 = kvqi_tile_scale_bf(b0, b1, m4, m2, m1, inv_7);
      const float64 sc0 = v_f32_sel_grt_f32_b(sb0, 0.0f, sb0, 1.0f);
      const float64 is0 = v_f32_sel_grt_f32_b(sb0, 0.0f, tpc_rcp_nonneg_f32(sc0), 0.0f);
      const ushort128 p0 = kvqi_pack_tile(b0, b1, is0, is_swizzled);
      v_f32_st_tnsr_partial(cs, out_scales, sc0, 0, 0, 0);

      const ushort256 pair = {p0, (ushort128)0};
      v_u8_st_tnsr_partial(cp, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR), 127, 0);
    }
  }
}
