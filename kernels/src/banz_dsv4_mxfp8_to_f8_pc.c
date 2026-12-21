// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Boot-Time `Fp8Block32` (OCP E4M3FN + UE8M0) ->
// Native Per-Channel Tight Power-of-Two `FP8_143` Dense Weight Converter
// (`banz_dsv4_mxfp8_to_f8_pc.c`).
//
// Run ONCE at boot on 24 TPCs to convert DeepSeek-V4.1's `[32, 32]` block-scaled OCP E4M3FN +
// UE8M0 dense projections (`qkv_a`, `q_b`, `wo_b`, `dsv4_shared_up`, `dsv4_shared_down`,
// `engram_wkv`, `idx_wq_b`) directly into contiguous native Gaudi 2 `FP8_143` `[K, N]`
// (IEEE bias 7, max normal <= 240.0, ZERO `exp == 15` codes!) + per-channel FP32 `c_scale[N]`
// using tight Power-of-Two scaling (`p = ceil(log2(peak / 240.0))`).
//
// Eliminates `BANZ_DSV41_CACHE_DENSE_BF16=1`'s 5.49 GiB/rank BF16 weight cache, freeing
// +5.49 GiB HBM/card while unlocking 865-TFLOPS native FP8 MME on ALL dense projections!
//
// Exact Bit-Level Power-of-Two Conversion Math (0 ULP Mantissa Loss on Normals):
//   - Every non-zero finite OCP E4M3FN code `x` has an exact normalized representation:
//       `|E4M3FN(x)| = (1 + m_norm / 8) * 2^(e_norm - 7)`, `e_norm in [-2..15]`, `m_norm in [0..7]`
//     (covering both normals `e4 in [1..15]` including `256..448`, and subnormals `e4 == 0, m3 in [1..7]`).
//   - With UE8M0 block scale `bs in [0..254]` (`2^(bs - 127)`):
//       `|w| = (1 + m_norm / 8) * 2^(e_norm + bs - 7 - 127)`.
//   - Because `(1 + m_max / 8) / 1.875` is strictly in `(0.5, 1.0]` for ALL `m_max in [0..7]`:
//       `p = ceil(log2(peak / 240.0)) = max(e_norm + bs) - 14 - 127`
//       `p_biased = clamp(max(e_norm + bs) - 14, 1, 254)`
//       `c_scale[n] = 2^(p_biased - 127)` (always normal FP32!)
//   - Dividing each weight by `c_scale[n]` is a pure integer exponent shift:
//       `e_out = e_norm + bs - p_biased`
//     * `1 <= e_out <= 14`: exact normal `fp8_143 = sign | (e_out << 3) | m_norm` (all 3 mantissa
//       bits preserved losslessly, ZERO clipping, ZERO `exp == 15`!).
//     * `e_out <= 0`: exact IEEE-754 RHNE (round-to-nearest-ties-to-even) subnormal / underflow.
//     * `e_out >= 15` (only if `p_biased` clamped at 254): clamped cleanly to `0x77` (240.0).
//     * Zero codes preserve exact signed zero; E4M3FN NaN (`0x7F`/`0xFF`) or UE8M0 NaN (`255`)
//       are excluded from peak scan and map to Gaudi 2 `fp8_143` NaN (`0x7F`).
//
// Execution Modes (SRF 0 `mode`):
//   - mode == 0 (Single-launch full convert — for single-K-piece GEMMs: `qkv_a`, `q_b`, `wo_b`,
//                `dsv4_shared_up`, `engram_wkv`, `idx_wq_b`):
//       Scans full K per row `n`, writes `c_scale[n] = 2^p` (`1.0f` for all-zero rows) and
//       converts full `[K, N]` into `out_f8[K, N]` in one launch.
//   - mode == 1 (Multi-K-piece Pass 1 `accum_scale` — for K-sharded GEMMs like `dsv4_shared_down`):
//       Computes piece tight scale `2^p_piece` (`0.0f` if all-zero); writes directly when
//       `flags == 0` (piece 0) or max-accumulates `max(c_scale[n], 2^p_piece)` when `flags != 0`.
//       Because `2^ceil(log2(x / 240.0))` is monotone, `max_i` across K-pieces equals the exact
//       full-K scale with zero extra scratch buffers or finalize passes!
//   - mode == 2 (Multi-K-piece Pass 2 `apply_scale`):
//       Reads finalized `c_scale[n]` (if `== 0.0f`, writes exact `0x00`) and converts this K-piece
//       into strided `out_f8[K_piece, N]`.
//
// Gaudi 2 TPC Hardware Hygiene:
//   - Strictly `< 64 KiB` `.text`, `0 B` `.rodata`, `0` SFU LUTs (`.tpc_metadata[4] == 0x00`),
//     `0` VLM spills (`small_vlm = 1` safe), NEVER `SW_L0CS` on stores, all `*_partial` counts
//     strictly in `[0..127]` with explicit `0` offset.
//
// Tensor Bindings (dim 0 fastest):
//   Tensor 0 (in_w):      UINT8  [K,    N]     OCP E4M3FN codes (`[out, in]` row-major)
//   Tensor 1 (in_scale):  UINT8  [K/32, N/32]  UE8M0 scale bytes (`[out/32, in/32]` row-major)
//   Tensor 2 (out_f8):    FP8/U8 [K,    N]     Native Gaudi 2 `fp8_143` (may be strided; dummy in mode 1)
//   Tensor 3 (t_c_scale): FP32   [N]           Per-channel Power-of-Two FP32 scale `2^p`
//
// SRF Arguments:
//   SRF 0 (mode):  int   0 = full convert, 1 = accum_scale (Pass 1), 2 = apply_scale (Pass 2)
//   SRF 1 (flags): int   mode 1 only: 0 = overwrite (piece 0), != 0 = max-accumulate (pieces 1..P-1)
//
// Grid Geometry:
//   dim 0 = row n in [0, N) (1 output channel per work-item; `box_size = {ceil(N / 24), 1}`).
//   Handles any `K > 0` (including `K = 576`, `288`, `512`, `1536`, `2304`, `5120`, `25600`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp8_to_f8_pc.c -o banz_dsv4_mxfp8_to_f8_pc.o

#include "../common/tpc_math_safe.h"

#define MX8PC_LD_U16 (SW_UNPACK | SW_UNPCK_8_TO_16)
#define MX8PC_SWAP_GRP                                                                      \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

typedef struct {
  ushort128 e_off;   // normalized biased exponent + 3: in [1..18] for non-zero finite, 0 for zero
  ushort128 m_norm;  // normalized 3-bit mantissa in [0..7]
  ushort128 ax;      // x & 0x7F
  ushort128 sign;    // x & 0x80
} mx8pc_norm;

// Pure-VPU 6-step butterfly max reduction across all 64 `uint` lanes (0 SFU LUTs).
static inline uint64 mx8pc_reduce_max_u32(uint64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = v_u32_max_b(x, v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_u32_max_b(x, v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_u32_max_b(x, v_u32_mov_group_b(x, 0xFFFFFFFFu, MX8PC_SWAP_GRP, 0));
  x = v_u32_max_b(x, v_u32_shuffle_b(x, m4, 0, x));
  x = v_u32_max_b(x, v_u32_shuffle_b(x, m2, 0, x));
  x = v_u32_max_b(x, v_u32_shuffle_b(x, m1, 0, x));
  return x;
}

// Load up to 128 OCP E4M3FN bytes at `(col, row)` into linear `ushort128` (`0..255` per lane).
static inline ushort128 mx8pc_load_w128(tensor in_w, const int col, const int row, const int valid) {
  const int5 cw = {col, row, 0, 0, 0};
  const uchar256 raw = (valid == 128)
                           ? v_u8_ld_tnsr_b(cw, in_w, MX8PC_LD_U16)
                           : v_u8_ld_tnsr_partial_b(cw, in_w, (char)(valid - 1), 0, MX8PC_LD_U16);
  return ((ushort128)raw) & (unsigned short)0x00FFu;
}

// Load the 1..4 UE8M0 scale bytes for block-row `nb = row >> 5`, starting at block column `col >> 5`,
// and broadcast each scale across its 32-lane group inside `ushort128`.
static inline ushort128 mx8pc_load_sc128(tensor in_scale,
                                         const uchar256 grp_ix,
                                         const int col,
                                         const int nb,
                                         const int valid) {
  const int valid_sb = (valid + 31) >> 5;  // strictly in [1..4]
  const int5 cs      = {col >> 5, nb, 0, 0, 0};
  const ushort128 e  = ((ushort128)v_u8_ld_tnsr_partial_b(
                            cs, in_scale, (char)(valid_sb - 1), 0, MX8PC_LD_U16)) &
                       (unsigned short)0x00FFu;
  const ushort128 dg = v_u16_mov_dual_group_all_b(e, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), e);
  return v_u16_shuffle_b(dg, grp_ix, 0, dg);
}

// Normalize 128 OCP E4M3FN codes into exact `(e_off = e_norm + 3, m_norm)`.
static inline mx8pc_norm mx8pc_normalize_e4m3fn(const ushort128 x) {
  const ushort128 sign = x & (unsigned short)0x80u;
  const ushort128 ax   = x & (unsigned short)0x7Fu;
  const ushort128 e4   = ax >> (unsigned short)3u;
  const ushort128 m3   = ax & (unsigned short)7u;

  // Subnormal (e4 == 0, m3 in 1..7) exact normalization:
  //   m3: 0->0, 1->(e_off=1, m=0), 2->(2, 0), 3->(2, 4), 4->(3, 0), 5->(3, 2), 6->(3, 4), 7->(3, 6).
  ushort128 sub_e = (ushort128)(unsigned short)3u;
  sub_e = v_u16_sel_less_u16_b(m3, (unsigned short)4u, (ushort128)(unsigned short)2u, sub_e);
  sub_e = v_u16_sel_less_u16_b(m3, (unsigned short)2u, m3, sub_e);

  ushort128 sub_m = (m3 - (unsigned short)4u) << (unsigned short)1u;
  sub_m = v_u16_sel_less_u16_b(m3, (unsigned short)4u, (ushort128)(unsigned short)0u, sub_m);
  sub_m = v_u16_sel_eq_u16_b(m3, (unsigned short)3u, (ushort128)(unsigned short)4u, sub_m);

  mx8pc_norm r;
  r.e_off  = v_u16_sel_eq_u16_b(e4, (unsigned short)0u, sub_e, e4 + (unsigned short)3u);
  r.m_norm = v_u16_sel_eq_u16_b(e4, (unsigned short)0u, sub_m, m3);
  r.ax     = ax;
  r.sign   = sign;
  return r;
}

// Pass 1 helper: scan row `n` across all `K` weights and return `max((e_norm + bs + 3) << 3 | m_norm)`
// broadcast across all 64 lanes of `uint64` (returns `0` iff all finite weights in row `n` are zero).
static inline uint64 mx8pc_scan_row_peak_key(tensor in_w,
                                             tensor in_scale,
                                             const uchar256 grp_ix,
                                             const ushort128 lid16,
                                             const int K,
                                             const int n) {
  const int nb = n >> 5;
  ushort128 vmax16 = (ushort128)(unsigned short)0u;

  #pragma clang loop unroll(disable)
  for (int c = 0; c < K; c += 128) {
    const int valid       = s_i32_min(128, K - c);
    const ushort128 x     = mx8pc_load_w128(in_w, c, n, valid);
    const ushort128 bs    = mx8pc_load_sc128(in_scale, grp_ix, c, nb, valid);
    const mx8pc_norm nm   = mx8pc_normalize_e4m3fn(x);
    ushort128 key         = ((nm.e_off + bs) << (unsigned short)3u) | nm.m_norm;
    key = v_u16_sel_eq_u16_b(nm.ax, (unsigned short)0u,    (ushort128)(unsigned short)0u, key);
    key = v_u16_sel_eq_u16_b(nm.ax, (unsigned short)0x7Fu, (ushort128)(unsigned short)0u, key);
    key = v_u16_sel_eq_u16_b(bs,    (unsigned short)255u,  (ushort128)(unsigned short)0u, key);
    if (valid < 128) {
      key = v_u16_sel_less_u16_b(lid16, (unsigned short)valid, key, (ushort128)(unsigned short)0u);
    }
    vmax16 = v_u16_max_b(vmax16, key);
  }

  const uint128 u = convert_ushort128_to_uint128(vmax16, 0);
  return mx8pc_reduce_max_u32(v_u32_max_b(u.v1, u.v2));
}

// Convert 128 OCP E4M3FN weights + UE8M0 scales using tight per-channel exponent `pb3_v = p_biased + 3`
// into native Gaudi 2 `fp8_143` (1 byte in low 8 bits of each `ushort` lane, ZERO `exp == 15`!).
static inline ushort128 mx8pc_convert_128(const ushort128 x,
                                          const ushort128 bs,
                                          const short128 pb3_v) {
  const mx8pc_norm nm  = mx8pc_normalize_e4m3fn(x);
  const short128 e_out = (short128)(nm.e_off + bs) - pb3_v;

  // Normal path (`1 <= e_out <= 14`, clamped to `0x77` == 240.0 if `e_out >= 15`):
  const ushort128 norm_raw = ((ushort128)e_out << (unsigned short)3u) | nm.m_norm;
  const ushort128 norm_c =
      (ushort128)v_i16_sel_grt_i16_b(e_out, (short)14, (short128)(short)0x77, (short128)norm_raw);

  // Exact IEEE-754 RHNE subnormal / underflow path (`e_out <= 0`):
  const ushort128 sig = nm.m_norm | (unsigned short)8u;
  const ushort128 q0  = sig >> (unsigned short)1u;
  const ushort128 s0  = q0 + (sig & q0 & (unsigned short)1u);

  const ushort128 q1  = sig >> (unsigned short)2u;
  const ushort128 r1  = sig & (unsigned short)3u;
  const ushort128 u1  = v_u16_sel_grt_u16_b(
      r1, (unsigned short)2u, (ushort128)(unsigned short)1u,
      v_u16_sel_eq_u16_b(r1, (unsigned short)2u, q1 & (unsigned short)1u, (ushort128)(unsigned short)0u));
  const ushort128 s1  = q1 + u1;

  const ushort128 s2  = v_u16_sel_geq_u16_b(
      nm.m_norm, (unsigned short)4u, (ushort128)(unsigned short)2u, (ushort128)(unsigned short)1u);
  const ushort128 s3  = v_u16_sel_grt_u16_b(
      nm.m_norm, (unsigned short)0u, (ushort128)(unsigned short)1u, (ushort128)(unsigned short)0u);

  ushort128 sub_c = (ushort128)(unsigned short)0u;
  sub_c = (ushort128)v_i16_sel_eq_i16_b(e_out, (short)(-3), (short128)s3, (short128)sub_c);
  sub_c = (ushort128)v_i16_sel_eq_i16_b(e_out, (short)(-2), (short128)s2, (short128)sub_c);
  sub_c = (ushort128)v_i16_sel_eq_i16_b(e_out, (short)(-1), (short128)s1, (short128)sub_c);
  sub_c = (ushort128)v_i16_sel_eq_i16_b(e_out, (short)0,    (short128)s0, (short128)sub_c);

  ushort128 mag_c = (ushort128)v_i16_sel_geq_i16_b(e_out, (short)1, (short128)norm_c, (short128)sub_c);
  mag_c = v_u16_sel_eq_u16_b(nm.ax, (unsigned short)0u, (ushort128)(unsigned short)0u, mag_c);
  ushort128 res = nm.sign | mag_c;
  res = v_u16_sel_eq_u16_b(nm.ax, (unsigned short)0x7Fu, (ushort128)(unsigned short)0x7Fu, res);
  res = v_u16_sel_eq_u16_b(bs,    (unsigned short)255u,  (ushort128)(unsigned short)0x7Fu, res);
  return res;
}

// Pass 2 helper: emit converted `fp8_143` row `n` (256B full stores + split <=128B partial tail).
static inline void mx8pc_emit_row(tensor in_w,
                                  tensor in_scale,
                                  tensor out_f8,
                                  const uchar256 grp_ix,
                                  const short128 pb3_v,
                                  const int is_zero_row,
                                  const int K,
                                  const int n) {
  const int nb         = n >> 5;
  const minifloat256 z = (minifloat256)(uchar256)(unsigned char)0u;
  int c = 0;

  #pragma clang loop unroll(disable)
  for (; c + 256 <= K; c += 256) {
    if (is_zero_row) {
      v_f8_st_tnsr((int5){c, n, 0, 0, 0}, out_f8, z, 0);
    } else {
      const ushort128 x0 = mx8pc_load_w128(in_w, c, n, 128);
      const ushort128 s0 = mx8pc_load_sc128(in_scale, grp_ix, c, nb, 128);
      const ushort128 x1 = mx8pc_load_w128(in_w, c + 128, n, 128);
      const ushort128 s1 = mx8pc_load_sc128(in_scale, grp_ix, c + 128, nb, 128);
      const ushort128 r0 = mx8pc_convert_128(x0, s0, pb3_v);
      const ushort128 r1 = mx8pc_convert_128(x1, s1, pb3_v);
      const uchar256 pk  = convert_ushort256_to_uchar256((ushort256){r0, r1}, SW_LINEAR);
      v_f8_st_tnsr((int5){c, n, 0, 0, 0}, out_f8, (minifloat256)pk, 0);
    }
  }

  if (c < K) {
    const int rem = K - c;  // in [1..255]
    const int v0  = s_i32_min(128, rem);
    if (is_zero_row) {
      v_f8_st_tnsr_partial((int5){c, n, 0, 0, 0}, out_f8, z, (char)(v0 - 1), 0, 0);
      if (rem > 128) {
        v_f8_st_tnsr_partial((int5){c + 128, n, 0, 0, 0}, out_f8, z, (char)(rem - 129), 0, 0);
      }
    } else {
      const ushort128 x0 = mx8pc_load_w128(in_w, c, n, v0);
      const ushort128 s0 = mx8pc_load_sc128(in_scale, grp_ix, c, nb, v0);
      const ushort128 r0 = mx8pc_convert_128(x0, s0, pb3_v);
      const uchar256 pk0 = convert_ushort256_to_uchar256((ushort256){r0, r0}, SW_LINEAR);
      v_f8_st_tnsr_partial((int5){c, n, 0, 0, 0}, out_f8, (minifloat256)pk0, (char)(v0 - 1), 0, 0);
      if (rem > 128) {
        const int v1       = rem - 128;  // strictly in [1..127]
        const ushort128 x1 = mx8pc_load_w128(in_w, c + 128, n, v1);
        const ushort128 s1 = mx8pc_load_sc128(in_scale, grp_ix, c + 128, nb, v1);
        const ushort128 r1 = mx8pc_convert_128(x1, s1, pb3_v);
        const uchar256 pk1 = convert_ushort256_to_uchar256((ushort256){r1, r1}, SW_LINEAR);
        v_f8_st_tnsr_partial((int5){c + 128, n, 0, 0, 0}, out_f8, (minifloat256)pk1,
                             (char)(v1 - 1), 0, 0);
      }
    }
  }
}

void main(tensor in_w, tensor in_scale, tensor out_f8, tensor t_c_scale, int mode, int flags) {
  if (mode < 0 || mode > 2) {
    return;
  }

  const int K = (int)get_dim_size(in_w, 0);
  const int N = (int)get_dim_size(in_w, 1);
  if (K <= 0 || N <= 0) {
    return;
  }
  const int req_sb_k = (K + 31) >> 5;
  const int req_sb_n = (N + 31) >> 5;
  if ((int)get_dim_size(in_scale, 0) < req_sb_k ||
      (int)get_dim_size(in_scale, 1) < req_sb_n ||
      (int)get_dim_size(t_c_scale, 0) < N) {
    return;
  }
  if (mode != 1 && ((int)get_dim_size(out_f8, 0) < K || (int)get_dim_size(out_f8, 1) < N)) {
    return;
  }

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  const int n_begin    = s_i32_max(idx_start[0], 0);
  const int n_end      = s_i32_min(idx_end[0], N);
  if (n_begin >= n_end) {
    return;
  }

  const ushort128 lid16 = (ushort128)read_lane_id_2b_b();
  const ushort128 grp   = lid16 >> (unsigned short)5u;
  const ushort128 sel   = grp | (unsigned short)0x0080u;
  const uchar256 grp_ix = (uchar256)(sel | (sel << (unsigned short)8u));

  #pragma clang loop unroll(disable)
  for (int n = n_begin; n < n_end; ++n) {
    if (mode == 2) {
      const unsigned int cs_u = s_u32_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_c_scale));
      const unsigned int ab   = cs_u & 0x7FFFFFFFu;
      if (ab == 0u) {
        mx8pc_emit_row(in_w, in_scale, out_f8, grp_ix, (short128)(short)130, 1, K, n);
      } else {
        int pb_s = (int)((ab >> 23u) & 0xFFu);
        if ((ab & 0x7FFFFFu) != 0u) {
          pb_s += 1;
        }
        pb_s = s_i32_min(s_i32_max(pb_s, 1), 254);
        mx8pc_emit_row(in_w, in_scale, out_f8, grp_ix, (short128)(short)(pb_s + 3), 0, K, n);
      }
      continue;
    }

    // Pass 1: find exact row peak key `max((e_norm + bs + 3) << 3 | m_norm)`.
    const uint64 key_max = mx8pc_scan_row_peak_key(in_w, in_scale, grp_ix, lid16, K, n);
    const uint64 e_plus3 = key_max >> 3u;
    uint64 pb            = v_u32_sel_grt_u32_b(e_plus3, 18u, e_plus3 - 17u, 1u);
    pb                   = v_u32_min_b(pb, 254u);

    if (mode == 1) {
      // Multi-K-piece Pass 1: all-zero piece writes `0.0f` so max-accumulate never biases tiny rows.
      const float64 piece_sc = (float64)v_u32_sel_eq_u32_b(key_max, 0u, 0u, pb << 23u);
      float64 out_sc         = piece_sc;
      if (flags != 0) {
        const float64 prev = v_f32_ld_tnsr_partial_b((int5){n, 0, 0, 0, 0}, t_c_scale, 0, 0, SW_L0CS);
        out_sc = v_f32_max_b(prev, piece_sc);
      }
      v_f32_st_tnsr_partial((int5){n, 0, 0, 0, 0}, t_c_scale, out_sc, 0, 0, 0);
      continue;
    }

    // Mode 0: write final `c_scale[n]` (`1.0f` for all-zero rows) and emit converted row.
    const uint64 cs_bits = v_u32_sel_eq_u32_b(key_max, 0u, 0x3F800000u, pb << 23u);
    v_f32_st_tnsr_partial((int5){n, 0, 0, 0, 0}, t_c_scale, (float64)cs_bits, 0, 0, 0);

    const uint64 pb_use  = v_u32_sel_eq_u32_b(key_max, 0u, 127u, pb);
    const uint64 pb3_u   = pb_use + 3u;
    const short128 pb3_v = (short128)convert_uint128_to_ushort128((uint128){pb3_u, pb3_u}, 0);
    mx8pc_emit_row(in_w, in_scale, out_f8, grp_ix, pb3_v, 0, K, n);
  }
}
