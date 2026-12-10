// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C 4-Bit (INT4 / OCP MXFP4) -> FP8 E4M3 (`fp8_143`)
// Direct-to-48-MiB-SRAM Unpack Kernel (2x Smaller SRAM Footprint + 865 TFLOPS FP8 MME!).
//
// Unpacks 4-bit compressed weights straight into native Gaudi 2 FP8 E4M3 (`minifloat256`,
// IEEE bias 7, max normal 240.0, 1 byte/weight instead of 2 bytes BF16) plus a per-256-elem-tile
// FP32 `super_scale` such that `weight ~= fp8_val * super_scale` without dynamic-range clipping.
//
// STATUS: GATED OFF (`P1-9`) pending a K=256-chunked MME accumulate consumer (or per-column
// super-scale conversion): Gaudi 2 MME FP8 GEMM supports a single per-tensor power-of-2 scale
// and cannot apply `super_scale[K/256, N]` varying along K inside a single GEMM pass.
//
// Execution modes (`mode` SRF; modes outside [0..2] return early immediately):
//   - mode == 0 (Symmetric signed INT4 [-8..7], G=256 — BIT-EXACT):
//       Every integer in [-8..7] is 100% BIT-EXACT in `fp8_143` (0 ULP error!).
//       A SINGLE `v_u8_shuffle_b` maps 256 unpacked nibbles -> `minifloat256` directly!
//       Vectorized `v_f32_ld_tnsr_b` loads 64 scales at once (16,384 weights/load).
//       `super_scale[tile, n] = in_scales[tile, n]`.
//   - mode == 1 (OCP MXFP4 E2M1 + UE8M0 per-32 block — exact RHNE fp8_143):
//       100% full-256-lane integer 8-bit conversion — ZERO 16/32-bit weight expansion,
//       ZERO scalar `s_u8_ld_g` in hot OR tail loops (`v_u8_ld_tnsr_b` loads 256 UE8M0 bytes
//       = 32 tiles = 8,192 weights at once!), zero dynamic-range clipping at top of tile.
//       For each 256-elem tile (8 blocks of 32 with exponents e_0..e_7):
//         * e_max = max_{b: e_b < 255} e_b
//         * e_ss  = (e_max > 5) ? (e_max - 5) : 1   (ALWAYS normal FP32: 2^-126 .. 2^122!)
//         * super_scale = 2^(e_ss - 127)            (NaN 0x7FC00000 if all 8 blocks == 255)
//         * shift_b = e_b - e_ss <= +5              (max |w| = 6 * 2^5 = 192.0 <= 240.0!)
//         * Handles UE8M0 `e == 0` (2^-127) BIT-EXACTLY (shift = -1 -> fp8 normal 0.25..3.0,
//           even 0.5 * 2^-127 = 0.25 * 2^-126 suffers zero FTZ loss) and `e == 255` -> NaN (0x7F).
//         * Note (P2-12): blocks > ~12 binades below tile `e_max` flush to fp8_143 subnormals
//           or zero under exact IEEE-754 RHNE rounding (standard MX dynamic-range trade-off;
//           0-ULP lossless within 12 binades of tile `e_max`, NOT lossless beyond that spread).
//   - mode == 2 (Symmetric signed INT4 [-8..7], G=128 — LOSSY by design, P1-10):
//       2 scales `(s_lo, s_hi)` per 256-elem tile -> `super_scale = max(|s_lo|, |s_hi|) / 30.0f`
//       (maps max |w| = 8 * max_s -> 240.0f without overflow clipping), single-rounded via
//       FP32 -> round-to-odd BF16 -> RHNE `fp8_143` (avoids double rounding), vectorized
//       `v_f32_ld_tnsr_b` scale loads.
//       WARNING (LOSSY): unlike native INT4 G=128 (or BF16 dequant), `q * (s / super_scale)`
//       is generally not representable in E4M3 — worst-case rounding error is 0.5 ULP = 2^-4
//       (~3.1% relative error per weight). MUST pass C840 perplexity/KL gate before live use!
//
// Key Gaudi 2 hardware hygiene:
//   - Keeps L0 caching enabled on 128B 4->8 unpack loads (`SW_UNPACK | SW_UNPCK_4_TO_8`,
//     NO `SW_L0CS`, host `l0cd=0`) so adjacent 128B halves coalesce into 256B HBM cache lines.
//   - Software-pipelined waves hide HBM load latency.
//   - Strictly < 64 KiB .text, ZERO SFU LUTs (`lookup_1c/2c == 0`, `calc_fp_special == 0`,
//     `.tpc_metadata[4] == 0`), ZERO `.rodata`, ZERO `SW_LANE_k`, ZERO VLM/SLM spills,
//     explicit `(cnt, 0, SW_L0CS)` on loads (`cnt` in [0..127]) and `(cnt, 0, 0)` on stores
//     (never `SW_L0CS` on stores, which aliases `SW_PACK_DT`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c fp4_to_fp8_unpack_sram.c -o fp4_to_fp8_unpack_sram.o
//
// Tensor 0 (in_packed_w):      UINT8 [K/2, N]    (2 4-bit nibbles/byte, linear interleaved, l0cd=0)
// Tensor 1 (in_scales):        FP32  [K/256, N]  (mode 0) OR
//                              UINT8 [K/32, N]   (mode 1, OCP UE8M0) OR
//                              FP32  [K/128, N]  (mode 2)
// Tensor 2 (out_sram_fp8):     FP8   [K, N]      (48 MiB SRAM ring destination, Gaudi 2 fp8_143)
// Tensor 3 (out_super_scales): FP32  [K/256, N]  (per-256-elem-tile FP32 super-scale)
// SRF 0 (num_tiles_k):         int               K / 256
// SRF 1 (num_cols_n):          int               N
// SRF 2 (mode):                int               0=INT4 G256, 1=OCP MXFP4, 2=INT4 G128
//
// Index space:
//   dim 0 = K-tile index in [0, num_tiles_k), dim 1 = column n in [0, num_cols_n).

#include "../common/tpc_math_safe.h"

// Build 16-entry signed INT4 (two's complement 0..15 -> 0..7, -8..-1) -> Gaudi 2 fp8_143 LUT
// replicated identically in every 16-byte sub-block of `uchar256` (zero `.rodata`!).
static inline uchar256 fp4_build_int4_to_fp8_lut(uchar256 lid) {
  const uchar256 g = lid & (unsigned char)15u;
  const uchar256 is_neg = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 mag = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)16u - g, g);
  // Exact fp8_143 codes (bias 7):
  //   0->0x00, 1->0x38, 2->0x40, 3->0x44, 4->0x48, 5->0x4A, 6->0x4C, 7->0x4E, 8->0x50
  uchar256 code = (unsigned char)0x50u;  // mag == 8 (-8 -> 0xD0)
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)7u, (unsigned char)0x4Eu, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)6u, (unsigned char)0x4Cu, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)5u, (unsigned char)0x4Au, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)4u, (unsigned char)0x48u, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x44u, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x40u, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x38u, code);
  code = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, code);
  return is_neg | code;
}

// Build 16-entry OCP E2M1 -> unbiased fp8_143 base exponent (exp_w + 7):
//   mag 0->0, 1(0.5)->6, 2(1.0)->7, 3(1.5)->7, 4(2.0)->8, 5(3.0)->8, 6(4.0)->9, 7(6.0)->9.
static inline uchar256 fp4_build_e2m1_exp_lut(uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 be = (unsigned char)9u;
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)5u, (unsigned char)8u, be);
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)4u, (unsigned char)8u, be);
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)7u, be);
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)7u, be);
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)6u, be);
  be = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0u, be);
  return be;
}

// Build 16-entry OCP E2M1 -> 3-bit fp8_143 mantissa (4 for 1.5, 3.0, 6.0; else 0).
static inline uchar256 fp4_build_e2m1_m3_lut(uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 m3 = (unsigned char)0u;
  m3 = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)4u, m3);
  m3 = v_u8_sel_eq_u8_b(mag, (unsigned char)5u, (unsigned char)4u, m3);
  m3 = v_u8_sel_eq_u8_b(mag, (unsigned char)7u, (unsigned char)4u, m3);
  return m3;
}

// Convert 256 unpacked E2M1 nibbles (`u`, each byte in 0..15) + broadcast block UE8M0 bytes
// (`eb_vec`) + broadcast tile super-scale exponent (`ess_vec`, in 1..249) into IEEE-754 RHNE
// BIT-EXACT Gaudi 2 `fp8_143` (`minifloat256`) at full 256-lane 8-bit width!
static inline minifloat256 fp4_mxfp4_tile_to_fp8(uchar256 u,
                                                 uchar256 eb_vec,
                                                 uchar256 ess_vec,
                                                 uchar256 exp_lut,
                                                 uchar256 m3_lut) {
  const uchar256 shuf_idx = u | (unsigned char)0x80u;
  const uchar256 sign     = (u & (unsigned char)8u) << (unsigned char)4u;
  const uchar256 mag      = u & (unsigned char)7u;
  const uchar256 base_exp = v_u8_shuffle_b(exp_lut, shuf_idx, 0, exp_lut);
  const uchar256 m3       = v_u8_shuffle_b(m3_lut, shuf_idx, 0, m3_lut);

  // Signed shift = clamp(eb - ess, -20, +5); fits cleanly in int8 with zero overflow.
  const uchar256 ge_mask  = v_u8_sel_geq_u8_b(eb_vec, ess_vec, (unsigned char)1u, (unsigned char)0u);
  const uchar256 pos_d    = v_u8_min_b(eb_vec - ess_vec, (unsigned char)5u);
  const uchar256 neg_d    = v_u8_min_b(ess_vec - eb_vec, (unsigned char)20u);
  const char256 shift_s   = (char256)v_u8_sel_eq_u8_b(
      ge_mask, (unsigned char)1u, pos_d, (unsigned char)0u - neg_d);
  const char256 e_raw     = (char256)base_exp + shift_s;  // in [-14 .. +14]

  // Normal path (e_raw >= 1): exact `sign | (e_raw << 3) | m3`.
  const uchar256 norm_code = ((uchar256)e_raw << (unsigned char)3u) | m3;

  // Subnormal + underflow path (IEEE-754 RHNE bit-exact for both m3 == 0 and m3 == 4):
  //   e_raw ==  0: 4 + (m3 >> 1) -> 0x04 (2^-7) or 0x06 (1.5 * 2^-7)
  //   e_raw == -1: 2 + (m3 >> 2) -> 0x02 (2^-8) or 0x03 (1.5 * 2^-8)
  //   e_raw == -2: 1 + (m3 >> 2) -> 0x01 (2^-9) or 0x02 (1.5 * 2^-9 ties-to-even -> 2 * 2^-9)
  //   e_raw == -3: (m3 == 4) ? 1 : 0  (0.75 * 2^-9 -> 1 * 2^-9; 0.5 * 2^-9 ties-to-even -> 0)
  //   e_raw <= -4: 0
  const uchar256 m_is_4 = m3 >> (unsigned char)2u;  // 1 if m3 == 4 else 0
  uchar256 sub = (unsigned char)0u;
  sub = (uchar256)v_i8_sel_eq_i8_b(e_raw, (char)(-3), (char256)m_is_4, (char256)sub);
  sub = (uchar256)v_i8_sel_eq_i8_b(e_raw, (char)(-2), (char256)((unsigned char)1u + m_is_4), (char256)sub);
  sub = (uchar256)v_i8_sel_eq_i8_b(e_raw, (char)(-1), (char256)((unsigned char)2u + m_is_4), (char256)sub);
  sub = (uchar256)v_i8_sel_eq_i8_b(e_raw, (char)0,    (char256)((unsigned char)4u + (m3 >> (unsigned char)1u)), (char256)sub);

  uchar256 mag_code = (uchar256)v_i8_sel_geq_i8_b(e_raw, (char)1, (char256)norm_code, (char256)sub);
  // Zero nibbles (mag == 0) stay exact signed zero (0x00 / 0x80).
  mag_code = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0u, mag_code);
  uchar256 res = sign | mag_code;
  // OCP MX Spec v1.0: UE8M0 == 255 encodes NaN -> Gaudi 2 fp8_143 NaN (0x7F).
  res = v_u8_sel_eq_u8_b(eb_vec, (unsigned char)255u, (unsigned char)0x7Fu, res);
  return (minifloat256)res;
}

// Compute 8-tile `e_ss` vector (replicated per 8-byte tile group in every DG) and store
// `n_store` (1..8) normal FP32 super-scales to `out_super_scales`.
// Rebuilds shuffle masks on the fly (once per 2,048 weights!) to keep VRF pressure minimal
// and achieve ZERO VLM spills inside the hot unpack loop.
static inline uchar256 fp4_mxfp4_emit_8_scales(uchar256 sc_dg,
                                               int n_store,
                                               tensor out_super_scales,
                                               int5 css,
                                               uchar256 lid) {
  const uchar256 l6      = lid & (unsigned char)63u;
  const uchar256 mx_xor4 = (unsigned char)0x80u | (l6 ^ (unsigned char)4u);
  const uchar256 mx_xor2 = (unsigned char)0x80u | (l6 ^ (unsigned char)2u);
  const uchar256 mx_xor1 = (unsigned char)0x80u | (l6 ^ (unsigned char)1u);
  const uchar256 gath4   = (unsigned char)0x80u | ((lid & (unsigned char)3u) << (unsigned char)3u);
  const uchar256 lid8    = lid & (unsigned char)7u;
  const int swap_grp     = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  const uchar256 is_nan  = v_u8_sel_eq_u8_b(sc_dg, (unsigned char)255u, (unsigned char)1u, (unsigned char)0u);
  uchar256 e_fin         = v_u8_sel_eq_u8_b(is_nan, (unsigned char)1u, (unsigned char)0u, sc_dg);
  uchar256 any_fin       = (unsigned char)1u - is_nan;

  // 3-step intra-8-byte butterfly reduction simultaneously across ALL 8 tiles in the DG!
  e_fin   = v_u8_max_b(e_fin,   v_u8_shuffle_b(e_fin,   mx_xor4, 0, e_fin));
  any_fin = v_u8_max_b(any_fin, v_u8_shuffle_b(any_fin, mx_xor4, 0, any_fin));
  e_fin   = v_u8_max_b(e_fin,   v_u8_shuffle_b(e_fin,   mx_xor2, 0, e_fin));
  any_fin = v_u8_max_b(any_fin, v_u8_shuffle_b(any_fin, mx_xor2, 0, any_fin));
  e_fin   = v_u8_max_b(e_fin,   v_u8_shuffle_b(e_fin,   mx_xor1, 0, e_fin));
  any_fin = v_u8_max_b(any_fin, v_u8_shuffle_b(any_fin, mx_xor1, 0, any_fin));

  // Clamp e_ss = max(e_max - 5, 1) -> ALWAYS normal IEEE FP32 (2^-126 .. 2^122, zero FTZ!).
  const uchar256 e_ss = v_u8_sel_grt_u8_b(
      e_fin, (unsigned char)5u, e_fin - (unsigned char)5u, (unsigned char)1u);

  // Gather the 8 tile super-scale exponents into lanes 0..7 using strictly intra-Group-0 shuffles
  // (swap G0<->G1 via `v_u8_mov_group_b` so tiles 4..7 never rely on mixed bit-5 inside a 32B group)
  // and store vectorized FP32!
  const uchar256 e_ss_sw = v_u8_mov_group_b(e_ss,    0xFFFFFFFFu, swap_grp, e_ss);
  const uchar256 fin_sw  = v_u8_mov_group_b(any_fin, 0xFFFFFFFFu, swap_grp, any_fin);
  const uchar256 ss_lo   = v_u8_shuffle_b(e_ss,    gath4, 0, e_ss);
  const uchar256 ss_hi   = v_u8_shuffle_b(e_ss_sw, gath4, 0, e_ss_sw);
  const uchar256 fin_lo  = v_u8_shuffle_b(any_fin, gath4, 0, any_fin);
  const uchar256 fin_hi  = v_u8_shuffle_b(fin_sw,  gath4, 0, fin_sw);
  const uchar256 ss_g    = v_u8_sel_less_u8_b(lid8, (unsigned char)4u, ss_lo,  ss_hi);
  const uchar256 fin_g   = v_u8_sel_less_u8_b(lid8, (unsigned char)4u, fin_lo, fin_hi);
  const uint64 ss_u32    = convert_uchar256_to_uint256(ss_g, SW_LINEAR).v1;
  const uint64 fin_u32   = convert_uchar256_to_uint256(fin_g, SW_LINEAR).v1;
  const uint64 fp32_b    = v_u32_sel_eq_u32_b(fin_u32, 0u, 0x7FC00000u, ss_u32 << 23u);
  v_f32_st_tnsr_partial(css, out_super_scales, (float64)fp32_b, (char)(n_store - 1), 0, 0);
  return e_ss;
}

// Round-to-odd FP32 -> BF16 (matching `v_convert_bf16_to_f32_all_b` even/odd pairing)
// so subsequent RHNE BF16 -> `fp8_143` avoids double rounding.
static inline bfloat128 fp4_f32_to_bf16_rto_paired(float128 qf) {
  const uint64 u0 = (uint64)qf.v1;
  const uint64 u1 = (uint64)qf.v2;
  const uint64 r0 = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1 = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

#define FP4_MX_STEP(U_V, SC_DG, ESS_DG, IDX_SUB, EXP_L, M3_L, OUT_T, CO)        \
  do {                                                                          \
    const uchar256 _eb  = v_u8_shuffle_b((SC_DG),  (IDX_SUB), 0, (SC_DG));      \
    const uchar256 _ess = v_u8_shuffle_b((ESS_DG), (IDX_SUB), 0, (ESS_DG));     \
    const minifloat256 _mf =                                                    \
        fp4_mxfp4_tile_to_fp8((U_V), _eb, _ess, (EXP_L), (M3_L));               \
    v_f8_st_tnsr((CO), (OUT_T), _mf);                                           \
    (CO)[0] += 256;                                                             \
  } while (0)

void main(tensor in_packed_w,
          tensor in_scales,
          tensor out_sram_fp8,
          tensor out_super_scales,
          int num_tiles_k,
          int num_cols_n,
          int mode) {
  if (num_tiles_k <= 0 || num_cols_n <= 0 || mode < 0 || mode > 2) {
    return;
  }
  // Guard shift overflow and validate all 4 tensor shapes against (num_tiles_k, num_cols_n) (P2-10).
  const unsigned int tk_u = (unsigned int)num_tiles_k;
  const unsigned int nc_u = (unsigned int)num_cols_n;
  if (tk_u > 0x00FFFFFFu) {
    return;
  }
  if (get_dim_size(in_packed_w, 0) < (tk_u << 7u) ||
      get_dim_size(in_packed_w, 1) < nc_u ||
      get_dim_size(out_sram_fp8, 0) < (tk_u << 8u) ||
      get_dim_size(out_sram_fp8, 1) < nc_u ||
      get_dim_size(out_super_scales, 0) < tk_u ||
      get_dim_size(out_super_scales, 1) < nc_u ||
      get_dim_size(in_scales, 1) < nc_u) {
    return;
  }
  const unsigned int req_sc_dim0 =
      (mode == 1) ? (tk_u << 3u) : ((mode == 2) ? (tk_u << 1u) : tk_u);
  if (get_dim_size(in_scales, 0) < req_sc_dim0) {
    return;
  }

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  const int tile_begin = s_i32_max(idx_start[0], 0);
  const int tile_end   = s_i32_min(idx_end[0], num_tiles_k);
  const int n_begin    = s_i32_max(idx_start[1], 0);
  const int n_end      = s_i32_min(idx_end[1], num_cols_n);
  if (tile_begin >= tile_end || n_begin >= n_end) {
    return;
  }

  // Keep L0 caching enabled (NO SW_L0CS) on 128B 4->8 unpack reads so pairs coalesce into 256B lines!
  const int ld_sw    = SW_UNPACK | SW_UNPCK_4_TO_8;
  const uchar256 lid = read_lane_id_1b_b();

  // ---------------------------------------------------------------------------
  // Mode 0: Symmetric signed INT4 [-8..7], G=256 -> BIT-EXACT fp8_143 (0 ULP!).
  // Single `v_u8_shuffle_b` per 256 weights + vectorized 64-scale passthrough.
  // ---------------------------------------------------------------------------
  if (mode == 0) {
    const uchar256 int4_lut = fp4_build_int4_to_fp8_lut(lid);

    #pragma clang loop unroll(disable)
    for (int n = n_begin; n < n_end; ++n) {
      int tile = tile_begin;
      int5 cp  = {tile << 7, n, 0, 0, 0};
      int5 cs  = {tile,      n, 0, 0, 0};
      int5 co  = {tile << 8, n, 0, 0, 0};

      // Vectorized super-scale copy (64 FP32 scales per vector load/store; zero scalar ld_g!).
      int st = tile_begin;
      #pragma clang loop unroll(disable)
      for (; st + 63 < tile_end; st += 64) {
        const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, SW_L0CS);
        v_f32_st_tnsr(cs, out_super_scales, sv, 0);
        cs[0] += 64;
      }
      if (st < tile_end) {
        const char cnt = (char)(tile_end - st - 1);
        const float64 sv = v_f32_ld_tnsr_partial_b(cs, in_scales, cnt, 0, SW_L0CS);
        v_f32_st_tnsr_partial(cs, out_super_scales, sv, cnt, 0, 0);
      }

      // Software-pipelined 4-tile waves for 256-lane bit-exact INT4 -> fp8_143!
      if (tile + 3 < tile_end) {
        uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
        uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
        uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
        uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
        tile += 4;

        #pragma clang loop unroll(disable)
        for (; tile + 3 < tile_end; tile += 4) {
          const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u0 | (unsigned char)0x80u, 0, int4_lut));
          co[0] += 256;
          const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u1 | (unsigned char)0x80u, 0, int4_lut));
          co[0] += 256;
          const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u2 | (unsigned char)0x80u, 0, int4_lut));
          co[0] += 256;
          const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u3 | (unsigned char)0x80u, 0, int4_lut));
          co[0] += 256;
          u0 = n0; u1 = n1; u2 = n2; u3 = n3;
        }
        v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u0 | (unsigned char)0x80u, 0, int4_lut)); co[0] += 256;
        v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u1 | (unsigned char)0x80u, 0, int4_lut)); co[0] += 256;
        v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u2 | (unsigned char)0x80u, 0, int4_lut)); co[0] += 256;
        v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u3 | (unsigned char)0x80u, 0, int4_lut)); co[0] += 256;
      }
      #pragma clang loop unroll(disable)
      for (; tile < tile_end; ++tile) {
        const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
        v_f8_st_tnsr(co, out_sram_fp8, (minifloat256)v_u8_shuffle_b(int4_lut, u | (unsigned char)0x80u, 0, int4_lut));
        co[0] += 256;
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 1: OCP MXFP4 (E2M1 + UE8M0 per 32 elems) -> BIT-EXACT RHNE fp8_143!
  // ONE `v_u8_ld_tnsr_b` loads 256 UE8M0 bytes = 32 tiles = 8,192 weights!
  // ZERO scalar `s_u8_ld_g` in hot OR tail loops!
  // ---------------------------------------------------------------------------
  if (mode == 1) {
    const uchar256 exp_lut = fp4_build_e2m1_exp_lut(lid);
    const uchar256 m3_lut  = fp4_build_e2m1_m3_lut(lid);
    // Broadcast 8 block scales (32 weights each) for tile `sub` in [0..7] inside a DG:
    //   blk_id = lid >> 5 (0..7); bit 5 (0x20 == 32) automatically selects group 1 for sub >= 4!
    const uchar256 blk_id  = (lid >> (unsigned char)5u) | (unsigned char)0x80u;

    #pragma clang loop unroll(disable)
    for (int n = n_begin; n < n_end; ++n) {
      int tile = tile_begin;
      int5 cp  = {tile << 7, n, 0, 0, 0};
      int5 cs  = {tile << 3, n, 0, 0, 0};
      int5 css = {tile,      n, 0, 0, 0};
      int5 co  = {tile << 8, n, 0, 0, 0};

      // Hot loop: 32 tiles (8,192 weights) per SINGLE `v_u8_ld_tnsr_b` scale fetch!
      // Rolled over 4 dual-groups x double-buffered 2-tile waves -> 0 VLM spills & tiny .text!
      #pragma clang loop unroll(disable)
      for (; tile + 31 < tile_end; tile += 32) {
        const uchar256 raw_sc = v_u8_ld_tnsr_b(cs, in_scales, 0);
        cs[0] += 256;

        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 4; ++dg) {
          uchar256 sd;
          if (dg == 0) {
            sd = v_u8_mov_dual_group_all_b(raw_sc, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
          } else if (dg == 1) {
            sd = v_u8_mov_dual_group_all_b(raw_sc, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
          } else if (dg == 2) {
            sd = v_u8_mov_dual_group_all_b(raw_sc, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
          } else {
            sd = v_u8_mov_dual_group_all_b(raw_sc, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
          }
          const uchar256 ed = fp4_mxfp4_emit_8_scales(sd, 8, out_super_scales, css, lid);
          css[0] += 8;

          uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
          uchar256 idx_cur = blk_id;

          #pragma clang loop unroll(disable)
          for (int w = 0; w < 3; ++w) {
            const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
            FP4_MX_STEP(u0, sd, ed, idx_cur, exp_lut, m3_lut, out_sram_fp8, co);
            idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
            const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
            FP4_MX_STEP(u1, sd, ed, idx_cur, exp_lut, m3_lut, out_sram_fp8, co);
            idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
            u0 = n0;
            u1 = n1;
          }
          FP4_MX_STEP(u0, sd, ed, idx_cur, exp_lut, m3_lut, out_sram_fp8, co);
          idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
          FP4_MX_STEP(u1, sd, ed, idx_cur, exp_lut, m3_lut, out_sram_fp8, co);
        }
      }

      // Vectorized tail loop (1..8 tiles per chunk, cnt in [7..63] <= 127, ZERO scalar s_u8_ld_g!).
      #pragma clang loop unroll(disable)
      for (; tile < tile_end; ) {
        const int chunk = s_i32_min(8, tile_end - tile);
        const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(
            cs, in_scales, (char)((chunk << 3) - 1), 0, SW_L0CS);
        cs[0] += (chunk << 3);

        const uchar256 sd = v_u8_mov_dual_group_all_b(raw_sc, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const uchar256 ed = fp4_mxfp4_emit_8_scales(sd, chunk, out_super_scales, css, lid);
        css[0] += chunk;

        uchar256 idx_cur = blk_id;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < chunk; ++s) {
          const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw);
          cp[0] += 128;
          FP4_MX_STEP(u, sd, ed, idx_cur, exp_lut, m3_lut, out_sram_fp8, co);
          idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
        }
        tile += chunk;
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 2: Symmetric signed INT4 [-8..7], G=128 (2 scales per 256-elem tile).
  // Vectorized `v_f32_ld_tnsr_b` loads 16 scales (8 tiles) at once; ZERO scalar loads!
  // Single-rounded FP32 -> round-to-odd BF16 -> RHNE `fp8_143`, zero clipping.
  // ---------------------------------------------------------------------------
  if (mode == 2) {
    const uint64 lid32   = read_lane_id_4b_b();
    const float64 zero_f = (float64)0.0f;
    const float inv_30   = 8.0f / 240.0f;
    const float safe_max = 240.0f;

    // Shuffle masks for pairing even/odd scales (2*t, 2*t+1) inside DG0 (16 FP32 lanes = 8 tiles).
    const uint64 pair_g = (lid32 & 7u) << 1u;  // 0, 2, 4, 6, 8, 10, 12, 14
    const uchar256 ev_sc_idx =
        (uchar256)((0x80u | ((pair_g & 8u) << 2u) | (pair_g & 7u)) * 0x01010101u);
    const uchar256 od_sc_idx =
        (uchar256)((0x80u | (((pair_g + 1u) & 8u) << 2u) | ((pair_g + 1u) & 7u)) * 0x01010101u);

    #pragma clang loop unroll(disable)
    for (int n = n_begin; n < n_end; ++n) {
      int tile = tile_begin;
      int5 cp  = {tile << 7, n, 0, 0, 0};
      int5 cs  = {tile << 1, n, 0, 0, 0};
      int5 css = {tile,      n, 0, 0, 0};
      int5 co  = {tile << 8, n, 0, 0, 0};

      #pragma clang loop unroll(disable)
      for (; tile < tile_end; ) {
        const int chunk = s_i32_min(8, tile_end - tile);
        const float64 raw_s = v_f32_ld_tnsr_partial_b(
            cs, in_scales, (char)((chunk << 1) - 1), 0, SW_L0CS);
        cs[0] += (chunk << 1);

        const float64 s_dg  = v_f32_mov_dual_group_all_b(raw_s, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);
        const float64 s_lo  = v_f32_shuffle_b(s_dg, ev_sc_idx, 0, s_dg);
        const float64 s_hi  = v_f32_shuffle_b(s_dg, od_sc_idx, 0, s_dg);
        const float64 amax  = v_f32_max_b(v_f32_abs_b(s_lo), v_f32_abs_b(s_hi));
        const float64 ss    = amax * inv_30;
        const float64 invss = tpc_rcp_nonneg_f32(ss);
        const float64 r_lo  = s_lo * invss;  // in [-30.0 .. +30.0]
        const float64 r_hi  = s_hi * invss;  // in [-30.0 .. +30.0]

        v_f32_st_tnsr_partial(css, out_super_scales, ss, (char)(chunk - 1), 0, 0);
        css[0] += chunk;

        #pragma clang loop unroll(disable)
        for (int s = 0; s < chunk; ++s) {
          const uchar256 idx_s = (uchar256)(unsigned char)(0x80u | (unsigned int)s);
          const float64 rl = v_f32_shuffle_b(r_lo, idx_s, 0, r_lo);
          const float64 rh = v_f32_shuffle_b(r_hi, idx_s, 0, r_hi);

          const uchar256 u   = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw);
          cp[0] += 128;
          const char256 si   = ((char256)(u << (unsigned char)4u)) >> (char)4;
          const bfloat256 bf = convert_char256_to_bfloat256(si, SW_LINEAR);
          const float128 f0  = v_convert_bf16_to_f32_all_b(bf.v1);
          const float128 f1  = v_convert_bf16_to_f32_all_b(bf.v2);
          const float128 q0  = {v_f32_min_b(v_f32_max_b(f0.v1 * rl, -safe_max), safe_max),
                                v_f32_min_b(v_f32_max_b(f0.v2 * rl, -safe_max), safe_max)};
          const float128 q1  = {v_f32_min_b(v_f32_max_b(f1.v1 * rh, -safe_max), safe_max),
                                v_f32_min_b(v_f32_max_b(f1.v2 * rh, -safe_max), safe_max)};
          const bfloat128 b0 = fp4_f32_to_bf16_rto_paired(q0);
          const bfloat128 b1 = fp4_f32_to_bf16_rto_paired(q1);
          const minifloat256 mf = convert_bfloat256_to_minifloat256(
              (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr(co, out_sram_fp8, mf);
          co[0] += 256;
        }
        tile += chunk;
      }
    }
  }
}
