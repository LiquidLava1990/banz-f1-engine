// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Index-Addressed Symmetric INT4 -> BF16 KV Dequant Kernel.
//
// Fable Phase 3 companion to `banz_int4_kv_quant_idx_bf16.c` (original `banz_int4_kv_dequant_bf16.c`
// left untouched for backward compatibility).
// Reads row indices from an INT32 `dst_pos` tensor (`s_positions` or precomputed flat rows) and
// dequantizes ONLY those `T` rows from the full INT4 KV arena (`in_packed`, `in_scales`) directly
// into the persistent per-layer BF16 KV buffer (`out_bf16`) at the matching row index.
// Eliminates ALL remaining 20 `kv_dpatch` raw barriers and per-step ECB DMA patches when
// `incr_kv_deq=on` (`segs=1, raw=0, unreg=0`!).
//
// Bit-exact (0-ULP) match with `banz_int4_kv_dequant_bf16.c`:
//   - Keeps L0 caching enabled (`SW_UNPACK | SW_UNPCK_4_TO_8`, NO `SW_L0CS`, host `l0cd=0`) so
//     consecutive 128B packed loads coalesce into full 256B HBM cache lines.
//   - Zero SFU LUTs (`.tpc_metadata[4] == 0x00`), zero `.rodata`, zero `SW_L0CS` on stores, zero spills.
//   - 2x pipelined along `tile` (matches `D=512` TP1 `num_tiles=2` in a single coalesced wave!)
//     plus clean single-tile tail (`D=256` TP2/TP4 `num_tiles=1`, or odd `num_tiles`).
//   - Supports BOTH nibble layouts via `num_tokens` sign:
//       * `num_tokens > 0`: linear interleaved `byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)`
//           via `convert_char256_to_bfloat256(si, SW_LINEAR)`.
//       * `num_tokens < 0`: pre-swizzled split-halves `byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)`
//           via `v_convert_i8_to_bf16_all_b(si, 0)`.
//   - Supports direct AND strided multi-sequence row addressing (identical to `banz_int4_kv_quant_idx_bf16`):
//       * `slot_stride == 0`: `row = dst_pos[t]`
//           (decode B=1 using `s_positions`, or ragged B>1 using flat `slot*max_seq + pos`).
//       * `slot_stride > 0`:  `row = (t / rps) * slot_stride + dst_pos[t]`
//           where `rps = (rows_per_seq > 1) ? rows_per_seq : 1` and `0 <= dst_pos[t] < slot_stride`
//           (decode B>1 contiguous slots: `slot_stride = max_seq, rows_per_seq = 1`;
//            verify T = blk * B: `slot_stride = max_seq, rows_per_seq = blk`).
//     Out-of-range rows (`pos < 0`, `pos >= slot_stride`, overflow, or `row >= row_cap`) are skipped.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_int4_kv_dequant_idx_bf16.c -o banz_int4_kv_dequant_idx_bf16.o
//
// Tensor 0 (in_packed):  [D/2, total_rows]   uint8    (full INT4 KV arena base, host l0cd=0)
// Tensor 1 (in_scales):  [D/256, total_rows] float32  (full FP32 scale arena base)
// Tensor 2 (dst_pos):    [T]                 int32    (per-token position or direct arena row)
// Tensor 3 (out_bf16):   [D, total_rows]     bfloat16 (persistent per-layer BF16 KV arena base)
// SRF 0 (num_tiles):     int   D / 256 (>= 1; 2 for D=512 TP1, 1 for D=256 TP2/TP4)
// SRF 1 (num_tokens):    int   +T = linear interleaved, -T = pre-swizzled split-halves (0/INT_MIN rejected)
// SRF 2 (total_rows):    int   logical arena row cap (clamped to min(dim1(t0), dim1(t1), dim1(t3)))
// SRF 3 (slot_stride):   int   0 = direct dst_pos[t]; >0 = max_seq stride per sequence (<0 rejected)
// SRF 4 (rows_per_seq):  int   <=1 treated as 1 (decode); blk (e.g. 8) for batched verify T = blk * B
//
// Recommended Grid / Box:
//   grid = {num_tiles, T, 1}, box = {num_tiles, max(1, (T + 23) / 24), 1}

static inline int kvdi_div(int x, int d, int p2, int sh) {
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
static inline int kvdi_mul_checked(int a, int b, int cap) {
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

static inline void kvdi_store_tile(const uchar256 u,
                                   const bf16 s,
                                   const int is_swizzled,
                                   tensor out_bf16,
                                   int5 co) {
  const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
  const bfloat256 bf = is_swizzled
                           ? v_convert_i8_to_bf16_all_b(si, 0)
                           : convert_char256_to_bfloat256(si, SW_LINEAR);
  v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v1, s));
  co[0] += 128;
  v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v2, s));
}

void main(tensor in_packed,
          tensor in_scales,
          tensor dst_pos,
          tensor out_bf16,
          int num_tiles,
          int num_tokens,
          int total_rows,
          int slot_stride,
          int rows_per_seq) {
  // Fail-closed parameter and int32 overflow guards.
  if (num_tiles <= 0 || num_tiles > (0x7FFFFFFF >> 8)) return;
  if (num_tokens == 0 || num_tokens == (-2147483647 - 1)) return;
  if (total_rows <= 0 || slot_stride < 0) return;

  const int is_swizzled  = (num_tokens < 0) ? 1 : 0;
  const int total_tokens = is_swizzled ? (-num_tokens) : num_tokens;

  if ((int)get_dim_size(in_packed, 0) < (num_tiles << 7) ||
      (int)get_dim_size(in_scales, 0) < num_tiles ||
      (int)get_dim_size(dst_pos, 0) < total_tokens ||
      (int)get_dim_size(out_bf16, 0) < (num_tiles << 8)) {
    return;
  }

  const int row_cap = s_i32_min(
      total_rows,
      s_i32_min((int)get_dim_size(in_packed, 1),
                s_i32_min((int)get_dim_size(in_scales, 1), (int)get_dim_size(out_bf16, 1))));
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
  const int ld_sw  = SW_UNPACK | SW_UNPCK_4_TO_8;

  #pragma clang loop unroll(disable)
  for (int t = t_begin; t < t_end; ++t) {
    const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, dst_pos));
    int row = pos;
    if (slot_stride > 0) {
      if ((unsigned int)pos >= (unsigned int)slot_stride) continue;
      const int seq_b = kvdi_div(t, rps, rps_p2, rps_sh);
      const int seq_base = kvdi_mul_checked(seq_b, slot_stride, row_cap);
      if (seq_base < 0) continue;
      if ((unsigned int)pos >= (unsigned int)(row_cap - seq_base)) continue;
      row = seq_base + pos;
    } else {
      if ((unsigned int)row >= (unsigned int)row_cap) continue;
    }

    int tile = tile_begin;
    int5 cp = {tile << 7, row, 0, 0, 0};
    int5 cs = {tile,      row, 0, 0, 0};
    int5 co = {tile << 8, row, 0, 0, 0};

    // 2x pipelined wave: hides HBM load latency and hits a single 256B cache line for D=512 (TP1).
    #pragma clang loop unroll(disable)
    for (; tile + 1 < tile_end; tile += 2) {
      const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
      const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
      const float f0 = s_f32_ld_g(gen_addr(cs, in_scales)); cs[0] += 1;
      const float f1 = s_f32_ld_g(gen_addr(cs, in_scales)); cs[0] += 1;
      const bf16 s0 = s_convert_f32_to_bf16(f0, SW_RHNE);
      const bf16 s1 = s_convert_f32_to_bf16(f1, SW_RHNE);
      kvdi_store_tile(u0, s0, is_swizzled, out_bf16, co); co[0] += 256;
      kvdi_store_tile(u1, s1, is_swizzled, out_bf16, co); co[0] += 256;
    }

    // Odd trailing tile (handles D=256 TP2/TP4 num_tiles=1 or odd num_tiles).
    if (tile < tile_end) {
      const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw);
      const bf16 s0 = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE);
      kvdi_store_tile(u0, s0, is_swizzled, out_bf16, co);
    }
  }
}
