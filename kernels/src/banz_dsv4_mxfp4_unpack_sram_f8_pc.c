// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C OCP MXFP4 -> Per-Channel Tight Power-of-Two
// Native FP8_143 Direct-to-48-MiB-SRAM Unpack Kernel (`banz_dsv4_mxfp4_unpack_sram_f8_pc.c`).
//
// Unpacks SWZ 0x100 (split-halves) or linear OCP MXFP4 (`E2M1` 4-bit nibbles + per-32
// `UE8M0` block exponents) weights directly into contiguous per-channel scaled Gaudi 2
// `FP8_143` (`minifloat256`, IEEE bias 7, max normal 240.0, 1 byte/weight -> 11.5 MiB SRAM
// tile instead of 23 MiB BF16), enabling a SINGLE full-K 865-TFLOPS FP8 MME GEMM without
// K=256 splitting!
//
// Per-channel Power-of-Two scaling math:
//   - Each MXFP4 weight is `w = w_e2m1 * 2^(bs - 127)` where `w_e2m1 in {0, +-0.5..+-6.0}`
//     and `bs in [0..254]` (`bs == 255` encodes OCP MX NaN -> `0x7F`).
//   - Mode 0 (`compute_chan_scale`, run ONCE at boot over all local experts):
//       Scans `bs[kb, n, e]` across `kb in [0, K/32)` per channel `(n, e)`:
//         `e_max = max_{kb: bs < 255} bs`
//         `c_code[n, e]  = clamp(e_max + 1, 7, 254)`  (u8; equals `min(e_max + 1, 254)` for all e_max >= 6)
//         `c_scale[n, e] = 2^(c_code - 127 - 6)`      (normal FP32, biased exp `c_code - 6 in [1..248]`)
//       Then `w / c_scale = w_e2m1 * 2^(6 - (c_code - bs))`:
//         * For `bs == e_max` (`diff = c_code - bs == 1`): max `|w / c_scale| = 6.0 * 2^5 = 192.0 <= 240.0`.
//         * Pure exponent shift with ZERO clipping, ZERO `exp == 15` codes, and 0-ULP lossless
//           mantissa preservation across the top 12 binades below channel peak!
//   - Mode 1 (`unpack_sram_f8`, hot runtime on 24 TPCs, SWZ 0x100 split-halves layout):
//       Each 128-byte tile stores `byte[k] = lo(w[k]) | (hi(w[k+128]) << 4)` for `k in [0..127]`.
//       Loads full 256-byte cache lines (2 tiles = 512 weights per HBM load) with 4-tile (1,024-weight)
//       lockstep VPU interleaving to eliminate 4-cycle VPU pipeline stall bubbles, register-built
//       period-8 magnitude LUT + period-16 sign LUT (so `lo = b | 0x80` skips `& 0x0F` and per-tile
//       `| 0x80`), hoisted scale-shuffle index vectors `ix0..ix3`, coalesced L0-cached sub-256B scale/tail
//       loads (NEVER `SW_L0CS` on partial loads), and cross-column software-pipelined prefetching!
//       For all `c_code < 254` columns (100% of finite weights with `e_max <= 252`), `diff >= 1`
//       guarantees `sat_sub(mag_top, sh) <= 0x74 <= 0x77`, eliminating the redundant `min(0x77)` clamp;
//       columns with `c_code >= 254` fall back to the clamped path for 100% bit-exactness on `bs == 254`.
//       `bs == 255` (OCP MX NaN -> `0x7F`) is preserved bit-exact on all paths.
//   - Mode 2 (`unpack_sram_f8_linear`, linear nibble fallback):
//       Same math as Mode 1 for linear packed nibbles `byte[m] = lo(w[2m]) | (hi(w[2m+1]) << 4)`
//       using hardware `SW_UNPACK | SW_UNPCK_4_TO_8` loads (L0-cached so 128B halves coalesce).
//   - Mode 3 (`unpack_sram_f8_dual_w13`, fused dual-matrix SWZ 0x100 unpack):
//       Unpacks BOTH matrix A (`T0..T3`) and matrix B (`T5..T8`) simultaneously in a SINGLE 24-TPC launch
//       across combined column space `col in [0, 2 * num_cols_n)`.
//       * Up `w1 + w3` (`K=5120`, `n_tiles=20`, `N=2304` or contiguous 2-expert `w1+w3` pair `N=4608`):
//         `box_size = {20, 192}` (or `{20, 384}`), TPCs `0..11` unpack A and TPCs `12..23` unpack B via
//         the cross-column software-pipelined `mx4pc_unpack_swz_k20` fast path.
//       * Down `w2` 2-expert pair (`K=2304`, `n_tiles=9`, `N=5120`):
//         `box_size = {9, 427}`, TPCs `0..11` unpack Expert A `w2` into SRAM slot 0 and TPCs `11..23` unpack
//         Expert B `w2` into SRAM slot 1 via the cross-column software-pipelined `mx4pc_unpack_swz_k9` path.
//       Zero inner-loop branches and 0-ULP bit-exact output identical to two Mode 1 launches.
//       Tensors `T5..T8` are never touched when `mode != 3`, preserving 100% ABI compatibility with
//       5-tensor callers on Modes 0, 1, and 2.
//
//   - 64 wide K tail (Modes 1, 2, 3; `K = n * 256 + 64`, e.g. the 576 wide w2 of a TP-sharded expert:
//     `in_packed_w` dim 0 = `num_tiles_k * 128 + 32`, 18 scale bytes a column): after its whole tiles the member
//     that holds the last tile unpacks the 32 tail bytes of each of its columns into 64 `FP8_143` values. The tail
//     is stored in linear nibbles in every mode (the boot swizzle converts whole 128 byte tiles only), so one
//     clamped linear path serves SWZ and linear launches. A K without a tail never enters it.
//
// Gaudi 2 TPC Hardware Hygiene:
//   - Strictly `< 64 KiB` `.text`, `0 B` `.rodata`, `0` SFU LUTs (`.tpc_metadata[4] == 0x00`),
//     `0` VLM spills (`small_vlm = 1` safe), NEVER `SW_L0CS` on stores or sub-256B partial loads,
//     all `*_partial` counts strictly in `[0..127]` with explicit `0` offset.
//
// Tensor Bindings (dim 0 fastest):
//   Tensor 0 (in_packed_w):    UINT8   [K/2,  N]      (Modes 1, 2, 3: w1 packed E2M1 nibbles; dummy >=1 in Mode 0)
//   Tensor 1 (in_scales):      UINT8   [K/32, N, (E)] (UE8M0 scales; 3D `[K/32, N, E]` or 2D `[K/32, N]`)
//   Tensor 2 (out_sram_f8):    FP8/U8  [K,    N]      (Modes 1, 2, 3: w1 48 MiB SRAM dst; dummy in Mode 0)
//   Tensor 3 (t_c_code):       UINT8   [N, (E)]       (Mode 0: output `c_code[n, e]`; Modes 1, 2, 3: w1 input `c_code[n]`)
//   Tensor 4 (t_c_scale):      FP32    [N, (E)]       (Mode 0: output `c_scale[n, e]`; dummy >=1 in Modes 1, 2, 3)
//   Tensor 5 (in_packed_w3):   UINT8   [K/2,  N]      (Mode 3 only: w3 packed SWZ 0x100 nibbles; untouched in Modes 0..2)
//   Tensor 6 (in_scales3):     UINT8   [K/32, N]      (Mode 3 only: w3 UE8M0 scales; untouched in Modes 0..2)
//   Tensor 7 (out_sram_f8_w3): FP8/U8  [K,    N]      (Mode 3 only: w3 48 MiB SRAM dst; untouched in Modes 0..2)
//   Tensor 8 (t_c_code3):      UINT8   [N]            (Mode 3 only: w3 input `c_code[n]`; untouched in Modes 0..2)
//
// SRF Arguments:
//   SRF 0 (num_tiles_k): int   K / 256 (Mode 0: if <= 0, uses `get_dim_size(in_scales, 0)` directly)
//   SRF 1 (num_cols_n):  int   N per matrix (if <= 0, uses `get_dim_size(in_scales, 1)`)
//   SRF 2 (mode):        int   0 = compute_chan_scale, 1 (or 0x101) = SWZ 0x100 unpack,
//                              2 = linear unpack, 3 (or 0x103) = fused dual w1+w3 SWZ 0x100 unpack
//
// Grid Geometry:
//   - Mode 0:    `dim 0 = n in [0, N)`, `dim 1 = e in [0, E)` (1 channel per work-item; 24 TPCs split `E` or `N`).
//   - Modes 1,2: `dim 0 = k_tile in [0, num_tiles_k)`, `dim 1 = n in [0, num_cols_n)`
//                (recommended `box_size = {num_tiles_k, ceil(N / 24)}` so each TPC streams full K per column).
//   - Mode 3:    `dim 0 = k_tile in [0, num_tiles_k)`, `dim 1 = col in [0, 2 * num_cols_n)`
//                (recommended `box_size = {num_tiles_k, ceil((2 * N) / 24)}`; for N=2304, box1=192 cleanly assigns
//                 TPCs 0..11 to w1 and TPCs 12..23 to w3).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp4_unpack_sram_f8_pc.c -o banz_dsv4_mxfp4_unpack_sram_f8_pc.o

#include "../common/tpc_math_safe.h"

#define MX4PC_SWAP_GRP                                                                      \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// Build period-8 E2M1 -> top-shifted 7-bit fp8_143 magnitude LUT (`w_e2m1 * 2^6`, bit 7 == 0)
// replicated across every 8-byte block of `uchar256` (register-only, 0 B `.rodata`!):
//   mag 0 (0.0) -> 0x00
//   mag 1 (0.5) -> 0x60 (exp 12, m 0)
//   mag 2 (1.0) -> 0x68 (exp 13, m 0)
//   mag 3 (1.5) -> 0x6C (exp 13, m 4)
//   mag 4 (2.0) -> 0x70 (exp 14, m 0)
//   mag 5 (3.0) -> 0x74 (exp 14, m 4)
//   mag 6 (4.0) -> 0x78 (exp 15, m 0)  [always shifted down by diff >= 1 -> exp <= 14]
//   mag 7 (6.0) -> 0x7C (exp 15, m 4)  [always shifted down by diff >= 1 -> exp <= 14]
// Because it repeats every 8 bytes, `v_u8_shuffle_b` depends ONLY on `idx[2:0]` (with `idx[7]==1`).
static inline uchar256 mx4pc_build_top_mag_lut(const uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (unsigned char)0x7Cu;  // mag == 7
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)6u, (unsigned char)0x78u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)5u, (unsigned char)0x74u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)4u, (unsigned char)0x70u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x6Cu, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x68u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x60u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
  return lut;
}

// Build period-16 sign LUT (`(lid & 8) ? 0x80 : 0x00`) in registers (0 B `.rodata`).
// Because it repeats every 16 bytes, `v_u8_shuffle_b` depends ONLY on `idx[3]` (with `idx[7]==1`),
// ignoring `idx[6:4]` so `lo = raw | 0x80` can feed BOTH `top_mag_lut` and `sign_lut` directly!
static inline uchar256 mx4pc_build_sign_lut(const uchar256 lid) {
  return v_u8_sel_eq_u8_b(lid & (unsigned char)8u, (unsigned char)0u,
                          (unsigned char)0u, (unsigned char)0x80u);
}

// Pure-VPU 8-step butterfly max reduction across all 256 `uchar` lanes (0 SFU LUTs).
// Every intra-group shuffle keeps bit 5 equal to the lane's own group bit (zero cross-group mix).
static inline uchar256 mx4pc_reduce_max_u8(uchar256 x, const uchar256 lid) {
  const uchar256 l6 = lid & (unsigned char)63u;
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_group_b(x, 0xFFFFFFFFu, MX4PC_SWAP_GRP, 0));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)16u), 0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)8u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)4u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)2u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)1u),  0, x));
  return x;
}

// Precompute per-block shift bytes `(min(sat_sub(c_code, bs), 16) << 3)` for 256 UE8M0 blocks
// (= 32 tiles = 8,192 weights) at once. Encodes `bs == 255` (OCP MX NaN) as sentinel `0xFF`
// (all valid shifts are even multiples of 8 in `[0..128]`, so `0xFF` never collides).
static inline uchar256 mx4pc_make_shifts(const uchar256 cc_vec, const uchar256 raw_sc) {
  const uchar256 diff    = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 d_clamp = v_u8_min_b(diff, (unsigned char)16u);
  const uchar256 sh      = d_clamp << (unsigned char)3u;
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (unsigned char)0xFFu, sh);
}

// Convert 256 contiguous E2M1 nibbles (`u`, each byte in 0..15) + broadcast block shifts
// (`shift_tile`) into native Gaudi 2 `fp8_143` (`minifloat256`), including `<= 0x77` clamp
// for `cc_b >= 254` / linear fallback.
static inline minifloat256 mx4pc_convert_tile(const uchar256 u,
                                              const uchar256 shift_tile,
                                              const uchar256 top_mag_lut) {
  const uchar256 mag_top = v_u8_shuffle_b(top_mag_lut, u | (unsigned char)0x80u, 0, top_mag_lut);
  const uchar256 mag_sub = v_u8_sub_b(mag_top, shift_tile, SW_SAT);
  const uchar256 mag_ok  = v_u8_min_b(mag_sub, (unsigned char)0x77u);
  const uchar256 sign    = v_u8_sel_grt_u8_b(u, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 res     = v_u8_sel_eq_u8_b(shift_tile, (unsigned char)0xFFu, (unsigned char)0x7Fu, mag_ok | sign);
  return (minifloat256)res;
}

// Lockstep 4-tile (1,024-weight) SWZ 0x100 fast unpack for `c_code < 254` columns:
//   - 34 VPU ops / 34 VPU cycles (zero 4-cycle pipeline stall bubbles, zero VLM spills)
//   - Dead-income shuffles reuse consumed vectors (B0/B1/hi0/hi1/lo0/h0e/lo1/h1e/mt0..3,
//     never equal to index operand) to eliminate redundant VRF copy MOVs and keep live VRFs <= 26
//   - Period-8 `top_mag_lut` + period-16 `sign_lut` let `_lo = B | 0x80` skip `& 0x0F` and per-tile `| 0x80`
//   - `c_code < 254` guarantees `diff >= 1` -> `sh >= 8` -> `sat_sub(mag_top, sh) <= 0x74 <= 0x77` (no min clamp)
//   - Preserves `bs == 255 -> 0x7F` (OCP MX NaN) bit-exact!
//   - Stores keep switches == 0 (never SW_L0CS).
#define MX4PC_EMIT_SWZ_QUAD_FAST(B0, B1, SH_DG, IX0, IX1, IX2, IX3, LUT, SLUT, CNAN, OUT_T, CO) \
  do {                                                                                           \
    const uchar256 _q_lo0 = (B0) | (unsigned char)0x80u;                                         \
    const uchar256 _q_lo1 = (B1) | (unsigned char)0x80u;                                         \
    const uchar256 _q_hi0 = (B0) >> (unsigned char)4u;                                           \
    const uchar256 _q_hi1 = (B1) >> (unsigned char)4u;                                           \
    const uchar256 _q_h0e = _q_hi0 | (unsigned char)0x80u;                                       \
    const uchar256 _q_h1e = _q_hi1 | (unsigned char)0x80u;                                       \
    const uchar256 _q_sh0 = v_u8_shuffle_b((SH_DG), (IX0), 0, (B0));                             \
    const uchar256 _q_sh1 = v_u8_shuffle_b((SH_DG), (IX1), 0, (B1));                             \
    const uchar256 _q_u0  = v_u8_mov_dual_group_all_b(_q_h0e, 0xFFFFFFFFu, 0, 0, 0, 1,           \
                                                      MkWrA(0, 0, 3, 3), _q_lo0);                \
    const uchar256 _q_u1  = v_u8_mov_dual_group_all_b(_q_lo0, 0xFFFFFFFFu, 2, 3, 0, 0,           \
                                                      MkWrA(3, 3, 0, 0), _q_h0e);                \
    const uchar256 _q_u2  = v_u8_mov_dual_group_all_b(_q_h1e, 0xFFFFFFFFu, 0, 0, 0, 1,           \
                                                      MkWrA(0, 0, 3, 3), _q_lo1);                \
    const uchar256 _q_u3  = v_u8_mov_dual_group_all_b(_q_lo1, 0xFFFFFFFFu, 2, 3, 0, 0,           \
                                                      MkWrA(3, 3, 0, 0), _q_h1e);                \
    const uchar256 _q_sh2 = v_u8_shuffle_b((SH_DG), (IX2), 0, _q_hi0);                           \
    const uchar256 _q_sh3 = v_u8_shuffle_b((SH_DG), (IX3), 0, _q_hi1);                           \
    const uchar256 _q_mt0 = v_u8_shuffle_b((LUT), _q_u0, 0, _q_lo0);                             \
    const uchar256 _q_mt1 = v_u8_shuffle_b((LUT), _q_u1, 0, _q_h0e);                             \
    const uchar256 _q_mt2 = v_u8_shuffle_b((LUT), _q_u2, 0, _q_lo1);                             \
    const uchar256 _q_mt3 = v_u8_shuffle_b((LUT), _q_u3, 0, _q_h1e);                             \
    const uchar256 _q_sg0 = v_u8_shuffle_b((SLUT), _q_u0, 0, (SLUT));                            \
    const uchar256 _q_ms0 = v_u8_sub_b(_q_mt0, _q_sh0, SW_SAT);                                  \
    const uchar256 _q_sg1 = v_u8_shuffle_b((SLUT), _q_u1, 0, _q_mt0);                            \
    const uchar256 _q_ms1 = v_u8_sub_b(_q_mt1, _q_sh1, SW_SAT);                                  \
    const uchar256 _q_sg2 = v_u8_shuffle_b((SLUT), _q_u2, 0, _q_mt1);                            \
    const uchar256 _q_ms2 = v_u8_sub_b(_q_mt2, _q_sh2, SW_SAT);                                  \
    const uchar256 _q_sg3 = v_u8_shuffle_b((SLUT), _q_u3, 0, _q_mt2);                            \
    const uchar256 _q_ms3 = v_u8_sub_b(_q_mt3, _q_sh3, SW_SAT);                                  \
    const uchar256 _q_ps0 = _q_ms0 | _q_sg0;                                                     \
    const uchar256 _q_ps1 = _q_ms1 | _q_sg1;                                                     \
    const uchar256 _q_ps2 = _q_ms2 | _q_sg2;                                                     \
    const uchar256 _q_ps3 = _q_ms3 | _q_sg3;                                                     \
    const uchar256 _q_r0  = v_u8_sel_eq_u8_b(_q_sh0, (unsigned char)0xFFu, (CNAN), _q_ps0);      \
    const uchar256 _q_r1  = v_u8_sel_eq_u8_b(_q_sh1, (unsigned char)0xFFu, (CNAN), _q_ps1);      \
    const uchar256 _q_r2  = v_u8_sel_eq_u8_b(_q_sh2, (unsigned char)0xFFu, (CNAN), _q_ps2);      \
    const uchar256 _q_r3  = v_u8_sel_eq_u8_b(_q_sh3, (unsigned char)0xFFu, (CNAN), _q_ps3);      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_q_r0, 0); (CO)[0] += 256;                         \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_q_r1, 0); (CO)[0] += 256;                         \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_q_r2, 0); (CO)[0] += 256;                         \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_q_r3, 0); (CO)[0] += 256;                         \
  } while (0)

// 2-tile (512-weight) SWZ 0x100 fast unpack for `c_code < 254` (17 VPU ops, zero min clamp).
#define MX4PC_EMIT_SWZ_PAIR_FAST(B_RAW, SH_DG, IXA, IXB, LUT, SLUT, CNAN, OUT_T, CO)             \
  do {                                                                                           \
    const uchar256 _p_lo  = (B_RAW) | (unsigned char)0x80u;                                      \
    const uchar256 _p_hi  = (B_RAW) >> (unsigned char)4u;                                        \
    const uchar256 _p_he  = _p_hi | (unsigned char)0x80u;                                        \
    const uchar256 _p_sh0 = v_u8_shuffle_b((SH_DG), (IXA), 0, (B_RAW));                          \
    const uchar256 _p_sh1 = v_u8_shuffle_b((SH_DG), (IXB), 0, _p_hi);                            \
    const uchar256 _p_u0  = v_u8_mov_dual_group_all_b(_p_he, 0xFFFFFFFFu, 0, 0, 0, 1,            \
                                                      MkWrA(0, 0, 3, 3), _p_lo);                 \
    const uchar256 _p_u1  = v_u8_mov_dual_group_all_b(_p_lo, 0xFFFFFFFFu, 2, 3, 0, 0,            \
                                                      MkWrA(3, 3, 0, 0), _p_he);                 \
    const uchar256 _p_mt0 = v_u8_shuffle_b((LUT), _p_u0, 0, _p_lo);                              \
    const uchar256 _p_mt1 = v_u8_shuffle_b((LUT), _p_u1, 0, _p_he);                              \
    const uchar256 _p_sg0 = v_u8_shuffle_b((SLUT), _p_u0, 0, (SLUT));                            \
    const uchar256 _p_ms0 = v_u8_sub_b(_p_mt0, _p_sh0, SW_SAT);                                  \
    const uchar256 _p_sg1 = v_u8_shuffle_b((SLUT), _p_u1, 0, _p_mt0);                            \
    const uchar256 _p_ms1 = v_u8_sub_b(_p_mt1, _p_sh1, SW_SAT);                                  \
    const uchar256 _p_ps0 = _p_ms0 | _p_sg0;                                                     \
    const uchar256 _p_ps1 = _p_ms1 | _p_sg1;                                                     \
    const uchar256 _p_r0  = v_u8_sel_eq_u8_b(_p_sh0, (unsigned char)0xFFu, (CNAN), _p_ps0);      \
    const uchar256 _p_r1  = v_u8_sel_eq_u8_b(_p_sh1, (unsigned char)0xFFu, (CNAN), _p_ps1);      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_p_r0, 0); (CO)[0] += 256;                         \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_p_r1, 0); (CO)[0] += 256;                         \
  } while (0)

// 1-tile (256-weight) SWZ 0x100 fast unpack for `c_code < 254` (9 VPU ops).
#define MX4PC_EMIT_SWZ_SINGLE_FAST(B_HALF, SH_DG, IX, LUT, SLUT, CNAN, OUT_T, CO)                \
  do {                                                                                           \
    const uchar256 _s_lo  = (B_HALF) | (unsigned char)0x80u;                                     \
    const uchar256 _s_hi  = ((B_HALF) >> (unsigned char)4u) | (unsigned char)0x80u;              \
    const uchar256 _s_sh  = v_u8_shuffle_b((SH_DG), (IX), 0, (B_HALF));                          \
    const uchar256 _s_u0  = v_u8_mov_dual_group_all_b(_s_hi, 0xFFFFFFFFu, 0, 0, 0, 1,            \
                                                      MkWrA(0, 0, 3, 3), _s_lo);                 \
    const uchar256 _s_mt  = v_u8_shuffle_b((LUT), _s_u0, 0, _s_lo);                              \
    const uchar256 _s_sg  = v_u8_shuffle_b((SLUT), _s_u0, 0, _s_hi);                             \
    const uchar256 _s_ms  = v_u8_sub_b(_s_mt, _s_sh, SW_SAT);                                    \
    const uchar256 _s_ps  = _s_ms | _s_sg;                                                       \
    const uchar256 _s_res = v_u8_sel_eq_u8_b(_s_sh, (unsigned char)0xFFu, (CNAN), _s_ps);        \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_s_res, 0);                                        \
    (CO)[0] += 256;                                                                              \
  } while (0)

// Emit 8 SWZ 0x100 tiles (2,048 weights = 4x 256B streaming loads with SW_L0CS) using two
// 4-tile lockstep quads with only 4 index registers (`ix0..ix3`) + 1 group-swap (`sh_hi`).
#define MX4PC_EMIT_SWZ_8TILES_FAST(CP, IN_W, SH_DG, IX0, IX1, IX2, IX3, LUT, SLUT, CNAN, OUT_T, CO) \
  do {                                                                                               \
    const uchar256 _e8_b0 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                   \
    const uchar256 _e8_b1 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                   \
    const uchar256 _e8_b2 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                   \
    const uchar256 _e8_b3 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                   \
    const uchar256 _e8_hi = v_u8_mov_group_b((SH_DG), 0xFFFFFFFFu, MX4PC_SWAP_GRP, 0);               \
    MX4PC_EMIT_SWZ_QUAD_FAST(_e8_b0, _e8_b1, (SH_DG), (IX0), (IX1), (IX2), (IX3),                    \
                             (LUT), (SLUT), (CNAN), (OUT_T), (CO));                                  \
    MX4PC_EMIT_SWZ_QUAD_FAST(_e8_b2, _e8_b3, _e8_hi, (IX0), (IX1), (IX2), (IX3),                     \
                             (LUT), (SLUT), (CNAN), (OUT_T), (CO));                                  \
  } while (0)

// Emit 1..7 SWZ 0x100 tail tiles for `c_code < 254` using only `ix0..ix3` + group-swap for tiles >= 4.
// Sub-256B odd tail load keeps switches == 0 (never SW_L0CS).
#define MX4PC_EMIT_SWZ_TAIL_FAST(CP, IN_W, SH_DG, CHUNK, IX0, IX1, IX2, IX3, LUT, SLUT, CNAN, OUT_T, CO) \
  do {                                                                                                    \
    uchar256 _tf_sh = (SH_DG);                                                                            \
    int _tf_rem = (CHUNK);                                                                                \
    if (_tf_rem >= 4) {                                                                                   \
      const uchar256 _tf_b0 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                      \
      const uchar256 _tf_b1 = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                      \
      MX4PC_EMIT_SWZ_QUAD_FAST(_tf_b0, _tf_b1, _tf_sh, (IX0), (IX1), (IX2), (IX3),                        \
                               (LUT), (SLUT), (CNAN), (OUT_T), (CO));                                     \
      _tf_sh = v_u8_mov_group_b(_tf_sh, 0xFFFFFFFFu, MX4PC_SWAP_GRP, 0);                                  \
      _tf_rem -= 4;                                                                                       \
    }                                                                                                     \
    int _tf_s = 0;                                                                                        \
    if (_tf_rem >= 2) {                                                                                   \
      const uchar256 _tf_bp = v_u8_ld_tnsr_b((CP), (IN_W), SW_L0CS); (CP)[0] += 256;                      \
      MX4PC_EMIT_SWZ_PAIR_FAST(_tf_bp, _tf_sh, (IX0), (IX1), (LUT), (SLUT), (CNAN), (OUT_T), (CO));       \
      _tf_s = 2;                                                                                          \
      _tf_rem -= 2;                                                                                       \
    }                                                                                                     \
    if (_tf_rem > 0) {                                                                                    \
      const uchar256 _tf_bh = v_u8_ld_tnsr_partial_b((CP), (IN_W), 127, 0, 0);                            \
      (CP)[0] += 128;                                                                                     \
      const uchar256 _tf_ix = (_tf_s == 0) ? (IX0) : (IX2);                                               \
      MX4PC_EMIT_SWZ_SINGLE_FAST(_tf_bh, _tf_sh, _tf_ix, (LUT), (SLUT), (CNAN), (OUT_T), (CO));           \
    }                                                                                                     \
  } while (0)

// Emit 8 linear tiles (2,048 weights = 8x 128B L0-cached 4->8 unpack loads).
#define MX4PC_EMIT_LIN_8TILES(CP, IN_W, LD_SW, SH_DG, BLK_ID, LUT, OUT_T, CO)                 \
  do {                                                                                        \
    uchar256 _u0 = v_u8_ld_tnsr_b((CP), (IN_W), (LD_SW)); (CP)[0] += 128;                     \
    uchar256 _u1 = v_u8_ld_tnsr_b((CP), (IN_W), (LD_SW)); (CP)[0] += 128;                     \
    uchar256 _ix = (BLK_ID);                                                                  \
    _Pragma("clang loop unroll(disable)")                                                     \
    for (int _w = 0; _w < 3; ++_w) {                                                          \
      const uchar256 _n0 = v_u8_ld_tnsr_b((CP), (IN_W), (LD_SW)); (CP)[0] += 128;             \
      const uchar256 _s0 = v_u8_shuffle_b((SH_DG), _ix, 0, (SH_DG));                          \
      v_f8_st_tnsr((CO), (OUT_T), mx4pc_convert_tile(_u0, _s0, (LUT)), 0);                    \
      (CO)[0] += 256;                                                                         \
      _ix = v_u8_add_b(_ix, (unsigned char)8u);                                               \
      const uchar256 _n1 = v_u8_ld_tnsr_b((CP), (IN_W), (LD_SW)); (CP)[0] += 128;             \
      const uchar256 _s1 = v_u8_shuffle_b((SH_DG), _ix, 0, (SH_DG));                          \
      v_f8_st_tnsr((CO), (OUT_T), mx4pc_convert_tile(_u1, _s1, (LUT)), 0);                    \
      (CO)[0] += 256;                                                                         \
      _ix = v_u8_add_b(_ix, (unsigned char)8u);                                               \
      _u0 = _n0;                                                                              \
      _u1 = _n1;                                                                              \
    }                                                                                         \
    const uchar256 _s0 = v_u8_shuffle_b((SH_DG), _ix, 0, (SH_DG));                            \
    v_f8_st_tnsr((CO), (OUT_T), mx4pc_convert_tile(_u0, _s0, (LUT)), 0);                      \
    (CO)[0] += 256;                                                                           \
    _ix = v_u8_add_b(_ix, (unsigned char)8u);                                                 \
    const uchar256 _s1 = v_u8_shuffle_b((SH_DG), _ix, 0, (SH_DG));                            \
    v_f8_st_tnsr((CO), (OUT_T), mx4pc_convert_tile(_u1, _s1, (LUT)), 0);                      \
    (CO)[0] += 256;                                                                           \
  } while (0)

// Cold bit-exact SWZ fallback for rare `c_code >= 254` columns (e.g. `e_max == 254`, `diff == 0`):
// keeps explicit `v_u8_min_b(..., 0x77u)` clamp and `bs == 255 -> 0x7F` NaN handling.
static inline void mx4pc_emit_swz_col_safe(tensor in_packed_w,
                                           tensor in_scales,
                                           tensor out_sram_f8,
                                           const int tile_begin,
                                           const int tile_end,
                                           const int n,
                                           const uchar256 cc_vec,
                                           const uchar256 top_mag_lut,
                                           const uchar256 blk_id) {
  int tile = tile_begin;
  int5 cp  = {tile << 7, n, 0, 0, 0};
  int5 cs  = {tile << 3, n, 0, 0, 0};
  int5 co  = {tile << 8, n, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (; tile < tile_end;) {
    const int rem = tile_end - tile;
    const int take = (rem >= 8) ? 8 : rem;
    const uchar256 raw_sc =
        v_u8_ld_tnsr_partial_b(cs, in_scales, (char)((take << 3) - 1), 0, 0);
    cs[0] += (take << 3);
    const uchar256 shift_all = mx4pc_make_shifts(cc_vec, raw_sc);
    const uchar256 sh_dg =
        v_u8_mov_dual_group_all_b(shift_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    uchar256 idx_cur = blk_id;
    int s = 0;
    #pragma clang loop unroll(disable)
    for (; s + 1 < take; s += 2) {
      const uchar256 b_raw = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS);
      cp[0] += 256;
      const uchar256 lo = b_raw & (unsigned char)0x0Fu;
      const uchar256 hi = b_raw >> (unsigned char)4u;
      const uchar256 u0 = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
      const uchar256 u1 = v_u8_mov_dual_group_all_b(lo, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), hi);
      const uchar256 sh0 = v_u8_shuffle_b(sh_dg, idx_cur, 0, sh_dg);
      idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
      const uchar256 sh1 = v_u8_shuffle_b(sh_dg, idx_cur, 0, sh_dg);
      idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
      v_f8_st_tnsr(co, out_sram_f8, mx4pc_convert_tile(u0, sh0, top_mag_lut), 0);
      co[0] += 256;
      v_f8_st_tnsr(co, out_sram_f8, mx4pc_convert_tile(u1, sh1, top_mag_lut), 0);
      co[0] += 256;
    }
    if (s < take) {
      const uchar256 b_half = v_u8_ld_tnsr_partial_b(cp, in_packed_w, 127, 0, 0);
      cp[0] += 128;
      const uchar256 lo  = b_half & (unsigned char)0x0Fu;
      const uchar256 hi  = b_half >> (unsigned char)4u;
      const uchar256 u0  = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
      const uchar256 sh0 = v_u8_shuffle_b(sh_dg, idx_cur, 0, sh_dg);
      v_f8_st_tnsr(co, out_sram_f8, mx4pc_convert_tile(u0, sh0, top_mag_lut), 0);
      co[0] += 256;
    }
    tile += take;
  }
}

// Specialized cross-column software-pipelined SWZ 0x100 hot path for K=5120 (`n_tiles == 20`, Up w1/w3):
//   - 2 L0-cached partial scale loads (`128B + 32B`, ZERO sub-256B SW_L0CS!), both prefetched across columns
//   - Lockstep `shift0` + `shift1` computation hides VPU latency; 2-iteration 8-tile loop + final quad
//     keeps live VRFs <= 28 with ZERO VLM spills and ZERO inner-loop NOPs!
// Parameterized on tensor IDs so Mode 1 (w1) and Mode 3 (fused w1+w3) emit identical zero-branch inner loops.
static inline void mx4pc_unpack_swz_k20(tensor in_packed_w,
                                        tensor in_scales,
                                        tensor out_sram_f8,
                                        tensor t_c_code,
                                        const int tile_begin,
                                        const int tile_end,
                                        const int col_begin,
                                        const int col_end,
                                        const uchar256 top_mag_lut,
                                        const uchar256 sign_lut,
                                        const uchar256 c_nan,
                                        const uchar256 blk_id,
                                        const uchar256 ix0,
                                        const uchar256 ix1,
                                        const uchar256 ix2,
                                        const uchar256 ix3) {
  const int p_base = tile_begin << 7;
  const int s_base = tile_begin << 3;
  const int o_base = tile_begin << 8;
  unsigned char cc_b = s_u8_ld_g(gen_addr((int5){col_begin, 0, 0, 0, 0}, t_c_code));
  uchar256 sc0       = v_u8_ld_tnsr_partial_b((int5){s_base, col_begin, 0, 0, 0}, in_scales, 127, 0, 0);
  uchar256 sc1       = v_u8_ld_tnsr_partial_b((int5){s_base + 128, col_begin, 0, 0, 0}, in_scales, 31, 0, 0);
  uchar256 b0        = v_u8_ld_tnsr_b((int5){p_base, col_begin, 0, 0, 0}, in_packed_w, SW_L0CS);
  uchar256 b1        = v_u8_ld_tnsr_b((int5){p_base + 256, col_begin, 0, 0, 0}, in_packed_w, SW_L0CS);

  #pragma clang loop unroll(disable)
  for (int n = col_begin; n < col_end; ++n) {
    const int n_next = s_i32_min(n + 1, col_end - 1);
    const uchar256 cc_vec = (uchar256)cc_b;
    if (cc_b >= (unsigned char)254u) {
      mx4pc_emit_swz_col_safe(in_packed_w, in_scales, out_sram_f8,
                              tile_begin, tile_end, n, cc_vec, top_mag_lut, blk_id);
      cc_b = s_u8_ld_g(gen_addr((int5){n_next, 0, 0, 0, 0}, t_c_code));
      sc0  = v_u8_ld_tnsr_partial_b((int5){s_base, n_next, 0, 0, 0}, in_scales, 127, 0, 0);
      sc1  = v_u8_ld_tnsr_partial_b((int5){s_base + 128, n_next, 0, 0, 0}, in_scales, 31, 0, 0);
      b0   = v_u8_ld_tnsr_b((int5){p_base, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
      b1   = v_u8_ld_tnsr_b((int5){p_base + 256, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
      continue;
    }

    int5 cp = {p_base + 512, n, 0, 0, 0};
    int5 co = {o_base, n, 0, 0, 0};

    // Lockstep shift computation for both sc0 (tiles 0..15) and sc1 (tiles 16..19).
    const uchar256 diff0  = v_u8_sub_b(cc_vec, sc0, SW_SAT);
    const uchar256 diff1  = v_u8_sub_b(cc_vec, sc1, SW_SAT);
    const uchar256 dcl0   = v_u8_min_b(diff0, (unsigned char)16u);
    const uchar256 dcl1   = v_u8_min_b(diff1, (unsigned char)16u);
    const uchar256 sh0_t  = dcl0 << (unsigned char)3u;
    const uchar256 sh1_t  = dcl1 << (unsigned char)3u;
    const uchar256 shift0 = v_u8_sel_eq_u8_b(sc0, (unsigned char)255u, (unsigned char)0xFFu, sh0_t);
    const uchar256 shift1 = v_u8_sel_eq_u8_b(sc1, (unsigned char)255u, (unsigned char)0xFFu, sh1_t);
    uchar256 sh_cur       = v_u8_mov_dual_group_all_b(shift0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg1 = v_u8_mov_dual_group_all_b(shift0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg2 = v_u8_mov_dual_group_all_b(shift1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    // Quads 0..3 (tiles 0..15): 2-iteration 8-tile loop (73 cyc/8 tiles, 0 NOPs, 0 VLM spills).
    uchar256 cur_b0 = b0;
    uchar256 cur_b1 = b1;
    #pragma clang loop unroll(disable)
    for (int dg = 0; dg < 2; ++dg) {
      const uchar256 sh_hi  = v_u8_mov_group_b(sh_cur, 0xFFFFFFFFu, MX4PC_SWAP_GRP, 0);
      const uchar256 mid_b0 = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
      const uchar256 mid_b1 = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
      MX4PC_EMIT_SWZ_QUAD_FAST(cur_b0, cur_b1, sh_cur, ix0, ix1, ix2, ix3,
                               top_mag_lut, sign_lut, c_nan, out_sram_f8, co);

      const uchar256 nxt_b0 = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
      const uchar256 nxt_b1 = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
      MX4PC_EMIT_SWZ_QUAD_FAST(mid_b0, mid_b1, sh_hi, ix0, ix1, ix2, ix3,
                               top_mag_lut, sign_lut, c_nan, out_sram_f8, co);

      cur_b0 = nxt_b0;
      cur_b1 = nxt_b1;
      sh_cur = sh_dg1;
    }

    // Quad 4 (tiles 16..19): sh_dg2 is already ready; prefetch next column's c_code, sc0, sc1, b0, b1.
    const unsigned char next_cc = s_u8_ld_g(gen_addr((int5){n_next, 0, 0, 0, 0}, t_c_code));
    const uchar256 next_sc0     = v_u8_ld_tnsr_partial_b((int5){s_base, n_next, 0, 0, 0}, in_scales, 127, 0, 0);
    const uchar256 next_sc1     = v_u8_ld_tnsr_partial_b((int5){s_base + 128, n_next, 0, 0, 0}, in_scales, 31, 0, 0);
    const uchar256 next_b0      = v_u8_ld_tnsr_b((int5){p_base, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
    const uchar256 next_b1      = v_u8_ld_tnsr_b((int5){p_base + 256, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
    MX4PC_EMIT_SWZ_QUAD_FAST(cur_b0, cur_b1, sh_dg2, ix0, ix1, ix2, ix3,
                             top_mag_lut, sign_lut, c_nan, out_sram_f8, co);

    cc_b = next_cc;
    sc0  = next_sc0;
    sc1  = next_sc1;
    b0   = next_b0;
    b1   = next_b1;
  }
}

// Specialized cross-column software-pipelined SWZ 0x100 hot path for K=2304 (`n_tiles == 9`, Down w2):
//   - ONE single L0-cached 72B partial scale load (`71, 0, 0`) covers all 9 tiles
//   - L0-cached 128B tail weight load (`127, 0, 0`, ZERO SW_L0CS!) coalesces across adjacent columns
//   - 2 lockstep 4-tile quads + 1 fast single tile (ZERO VLM spills, only 4 index regs ix0..ix3)
//   - Next column's `c_code`, `sc0`, and `b0, b1` prefetched during the second quad + tail!
// Parameterized on tensor IDs so Mode 1 (single w2) and Mode 3 (2-expert paired w2) share identical inner loops.
static inline void mx4pc_unpack_swz_k9(tensor in_packed_w,
                                       tensor in_scales,
                                       tensor out_sram_f8,
                                       tensor t_c_code,
                                       const int tile_begin,
                                       const int tile_end,
                                       const int col_begin,
                                       const int col_end,
                                       const uchar256 top_mag_lut,
                                       const uchar256 sign_lut,
                                       const uchar256 c_nan,
                                       const uchar256 blk_id,
                                       const uchar256 ix0,
                                       const uchar256 ix1,
                                       const uchar256 ix2,
                                       const uchar256 ix3) {
  const int p_base = tile_begin << 7;
  const int s_base = tile_begin << 3;
  const int o_base = tile_begin << 8;
  unsigned char cc_b = s_u8_ld_g(gen_addr((int5){col_begin, 0, 0, 0, 0}, t_c_code));
  uchar256 sc0       = v_u8_ld_tnsr_partial_b((int5){s_base, col_begin, 0, 0, 0}, in_scales, 71, 0, 0);
  uchar256 b0        = v_u8_ld_tnsr_b((int5){p_base, col_begin, 0, 0, 0}, in_packed_w, SW_L0CS);
  uchar256 b1        = v_u8_ld_tnsr_b((int5){p_base + 256, col_begin, 0, 0, 0}, in_packed_w, SW_L0CS);

  #pragma clang loop unroll(disable)
  for (int n = col_begin; n < col_end; ++n) {
    const int n_next = s_i32_min(n + 1, col_end - 1);
    const uchar256 cc_vec = (uchar256)cc_b;
    if (cc_b >= (unsigned char)254u) {
      mx4pc_emit_swz_col_safe(in_packed_w, in_scales, out_sram_f8,
                              tile_begin, tile_end, n, cc_vec, top_mag_lut, blk_id);
      cc_b = s_u8_ld_g(gen_addr((int5){n_next, 0, 0, 0, 0}, t_c_code));
      sc0  = v_u8_ld_tnsr_partial_b((int5){s_base, n_next, 0, 0, 0}, in_scales, 71, 0, 0);
      b0   = v_u8_ld_tnsr_b((int5){p_base, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
      b1   = v_u8_ld_tnsr_b((int5){p_base + 256, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
      continue;
    }

    int5 cp = {p_base + 512, n, 0, 0, 0};
    int5 co = {o_base, n, 0, 0, 0};

    const uchar256 shift0 = mx4pc_make_shifts(cc_vec, sc0);
    const uchar256 sh_dg0 =
        v_u8_mov_dual_group_all_b(shift0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_hi0 = v_u8_mov_group_b(sh_dg0, 0xFFFFFFFFu, MX4PC_SWAP_GRP, 0);
    const uchar256 sh_dg1 =
        v_u8_mov_dual_group_all_b(shift0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);

    // Prefetch tiles 4..7 (256B SW_L0CS) + tile 8 (128B L0-cached) while computing tiles 0..3.
    const uchar256 b2     = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
    const uchar256 b3     = v_u8_ld_tnsr_b(cp, in_packed_w, SW_L0CS); cp[0] += 256;
    const uchar256 b_tail = v_u8_ld_tnsr_partial_b(cp, in_packed_w, 127, 0, 0);
    MX4PC_EMIT_SWZ_QUAD_FAST(b0, b1, sh_dg0, ix0, ix1, ix2, ix3,
                             top_mag_lut, sign_lut, c_nan, out_sram_f8, co);

    // Prefetch next column's c_code, 72B scales, and first 2 weight lines during tiles 4..8.
    const unsigned char next_cc = s_u8_ld_g(gen_addr((int5){n_next, 0, 0, 0, 0}, t_c_code));
    const uchar256 next_sc0     = v_u8_ld_tnsr_partial_b((int5){s_base, n_next, 0, 0, 0}, in_scales, 71, 0, 0);
    const uchar256 next_b0      = v_u8_ld_tnsr_b((int5){p_base, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
    const uchar256 next_b1      = v_u8_ld_tnsr_b((int5){p_base + 256, n_next, 0, 0, 0}, in_packed_w, SW_L0CS);
    MX4PC_EMIT_SWZ_QUAD_FAST(b2, b3, sh_hi0, ix0, ix1, ix2, ix3,
                             top_mag_lut, sign_lut, c_nan, out_sram_f8, co);
    MX4PC_EMIT_SWZ_SINGLE_FAST(b_tail, sh_dg1, ix0, top_mag_lut, sign_lut, c_nan, out_sram_f8, co);

    cc_b = next_cc;
    sc0  = next_sc0;
    b0   = next_b0;
    b1   = next_b1;
  }
}

// 64 wide K tail of column `n` behind `tiles_k` whole tiles: 2 UE8M0 scale bytes, 32 packed bytes in linear nibbles
// (the 128 byte unpack load runs past them, only 64 values are stored), clamped convert for every `c_code`.
static inline void mx4pc_emit_tail64(tensor in_packed_w,
                                     tensor in_scales,
                                     tensor out_sram_f8,
                                     tensor t_c_code,
                                     const int tiles_k,
                                     const int n,
                                     const uchar256 top_mag_lut,
                                     const uchar256 blk_id) {
  const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_c_code));
  const int5 cp = {tiles_k << 7, n, 0, 0, 0};
  const int5 cs = {tiles_k << 3, n, 0, 0, 0};
  const int5 co = {tiles_k << 8, n, 0, 0, 0};
  const uchar256 raw_sc    = v_u8_ld_tnsr_partial_b(cs, in_scales, 1, 0, 0);
  const uchar256 shift_all = mx4pc_make_shifts((uchar256)cc_b, raw_sc);
  const uchar256 sh_dg =
      v_u8_mov_dual_group_all_b(shift_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const uchar256 u_lin = v_u8_ld_tnsr_b(cp, in_packed_w, SW_UNPACK | SW_UNPCK_4_TO_8);
  const uchar256 sh0   = v_u8_shuffle_b(sh_dg, blk_id, 0, sh_dg);
  v_f8_st_tnsr_partial(co, out_sram_f8, mx4pc_convert_tile(u_lin, sh0, top_mag_lut), 63, 0, 0);
}

// Mode 0: Boot-time per-channel scale scan across all local experts.
static inline void mx4pc_compute_chan_scale(tensor in_scales,
                                            tensor t_c_code,
                                            tensor t_c_scale,
                                            const int num_tiles_k,
                                            const int num_cols_n,
                                            const uchar256 lid) {
  const int sc_dim0 = (int)get_dim_size(in_scales, 0);
  const int sc_dim1 = (int)get_dim_size(in_scales, 1);
  const int sc_dim2 = (int)get_dim_size(in_scales, 2);
  const int num_kb  = (num_tiles_k > 0) ? (num_tiles_k << 3) : sc_dim0;
  const int cols_n  = (num_cols_n > 0) ? num_cols_n : sc_dim1;
  const int num_e   = (sc_dim2 > 0) ? sc_dim2 : 1;

  if (num_kb <= 0 || cols_n <= 0 || sc_dim0 < num_kb || sc_dim1 < cols_n) {
    return;
  }
  if ((int)get_dim_size(t_c_code, 0) < cols_n || (int)get_dim_size(t_c_scale, 0) < cols_n) {
    return;
  }
  if (num_e > 1 &&
      ((int)get_dim_size(t_c_code, 1) < num_e || (int)get_dim_size(t_c_scale, 1) < num_e)) {
    return;
  }

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  const int n_begin    = s_i32_max(idx_start[0], 0);
  const int n_end      = s_i32_min(idx_end[0], cols_n);
  const int e_begin    = s_i32_max(idx_start[1], 0);
  const int e_end      = s_i32_min(idx_end[1], num_e);
  if (n_begin >= n_end || e_begin >= e_end) {
    return;
  }

  #pragma clang loop unroll(disable)
  for (int e = e_begin; e < e_end; ++e) {
    #pragma clang loop unroll(disable)
    for (int n = n_begin; n < n_end; ++n) {
      uchar256 vmax = (uchar256)(unsigned char)0u;
      int kb = 0;

      #pragma clang loop unroll(disable)
      for (; kb + 256 <= num_kb; kb += 256) {
        uchar256 v = v_u8_ld_tnsr_b((int5){kb, n, e, 0, 0}, in_scales, SW_L0CS);
        v = v_u8_sel_eq_u8_b(v, (unsigned char)255u, (unsigned char)0u, v);
        vmax = v_u8_max_b(vmax, v);
      }
      if (kb + 128 <= num_kb) {
        uchar256 v = v_u8_ld_tnsr_partial_b((int5){kb, n, e, 0, 0}, in_scales, 127, 0, 0);
        v = v_u8_sel_less_u8_b(lid, (unsigned char)128u, v, (unsigned char)0u);
        v = v_u8_sel_eq_u8_b(v, (unsigned char)255u, (unsigned char)0u, v);
        vmax = v_u8_max_b(vmax, v);
        kb += 128;
      }
      if (kb < num_kb) {
        const int rem = num_kb - kb;  // strictly in [1..127]
        uchar256 v = v_u8_ld_tnsr_partial_b((int5){kb, n, e, 0, 0}, in_scales,
                                            (char)(rem - 1), 0, 0);
        v = v_u8_sel_less_u8_b(lid, (unsigned char)rem, v, (unsigned char)0u);
        v = v_u8_sel_eq_u8_b(v, (unsigned char)255u, (unsigned char)0u, v);
        vmax = v_u8_max_b(vmax, v);
      }

      const uchar256 emax     = mx4pc_reduce_max_u8(vmax, lid);
      const uchar256 cc_plus1 = v_u8_add_b(emax, (unsigned char)1u);
      const uchar256 cc_hi    = v_u8_min_b(cc_plus1, (unsigned char)254u);
      const uchar256 cc_v     = v_u8_max_b(cc_hi, (unsigned char)7u);
      v_u8_st_tnsr_partial((int5){n, e, 0, 0, 0}, t_c_code, cc_v, 0, 0, 0);

      // c_scale = 2^(c_code - 127 - 6): IEEE FP32 biased exponent = c_code - 6 in [1..248].
      const uint64 cc_u32 = convert_uchar256_to_uint256(cc_v, SW_LINEAR).v1;
      const float64 cs_v  = (float64)((cc_u32 - 6u) << 23u);
      v_f32_st_tnsr_partial((int5){n, e, 0, 0, 0}, t_c_scale, cs_v, 0, 0, 0);
    }
  }
}

void main(tensor in_packed_w,
          tensor in_scales,
          tensor out_sram_f8,
          tensor t_c_code,
          tensor t_c_scale,
          tensor in_packed_w3,
          tensor in_scales3,
          tensor out_sram_f8_w3,
          tensor t_c_code3,
          int num_tiles_k,
          int num_cols_n,
          int mode) {
  const uchar256 lid = read_lane_id_1b_b();

  if (mode == 0) {
    mx4pc_compute_chan_scale(in_scales, t_c_code, t_c_scale, num_tiles_k, num_cols_n, lid);
    return;
  }

  const int is_dual = (mode == 3 || mode == 0x103) ? 1 : 0;
  const int is_swz  = (mode == 1 || mode == 0x101 || is_dual) ? 1 : 0;
  if (!is_swz && mode != 2) {
    return;
  }

  const int tiles_k = (num_tiles_k > 0) ? num_tiles_k : ((int)get_dim_size(in_packed_w, 0) >> 7);
  const int cols_n  = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
  if (tiles_k <= 0 || cols_n <= 0) {
    return;
  }

  const unsigned int tk_u = (unsigned int)tiles_k;
  const unsigned int nc_u = (unsigned int)cols_n;
  if (tk_u > 0x00FFFFFFu) {
    return;
  }
  if (get_dim_size(in_packed_w, 0) < (tk_u << 7u) ||
      get_dim_size(in_packed_w, 1) < nc_u ||
      get_dim_size(in_scales, 0) < (tk_u << 3u) ||
      get_dim_size(in_scales, 1) < nc_u ||
      get_dim_size(out_sram_f8, 0) < (tk_u << 8u) ||
      get_dim_size(out_sram_f8, 1) < nc_u ||
      get_dim_size(t_c_code, 0) < nc_u) {
    return;
  }
  // A 64 wide K tail behind the whole tiles: 32 more packed bytes a column than `tiles_k` tiles hold.
  const int has_tail64 = (get_dim_size(in_packed_w, 0) == (tk_u << 7u) + 32u) ? 1 : 0;
  if (has_tail64 &&
      (get_dim_size(in_scales, 0) < (tk_u << 3u) + 2u || get_dim_size(out_sram_f8, 0) < (tk_u << 8u) + 64u)) {
    return;
  }
  if (has_tail64 && is_dual &&
      (get_dim_size(in_packed_w3, 0) < (tk_u << 7u) + 32u || get_dim_size(in_scales3, 0) < (tk_u << 3u) + 2u ||
       get_dim_size(out_sram_f8_w3, 0) < (tk_u << 8u) + 64u)) {
    return;
  }
  if (is_dual) {
    if (nc_u > 0x3FFFFFFFu ||
        get_dim_size(in_packed_w3, 0) < (tk_u << 7u) ||
        get_dim_size(in_packed_w3, 1) < nc_u ||
        get_dim_size(in_scales3, 0) < (tk_u << 3u) ||
        get_dim_size(in_scales3, 1) < nc_u ||
        get_dim_size(out_sram_f8_w3, 0) < (tk_u << 8u) ||
        get_dim_size(out_sram_f8_w3, 1) < nc_u ||
        get_dim_size(t_c_code3, 0) < nc_u) {
      return;
    }
  }

  const int total_cols = is_dual ? (cols_n << 1) : cols_n;
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  const int tile_begin = s_i32_max(idx_start[0], 0);
  const int tile_end   = s_i32_min(idx_end[0], tiles_k);
  const int n_begin    = s_i32_max(idx_start[1], 0);
  const int n_end      = s_i32_min(idx_end[1], total_cols);
  if (tile_begin >= tile_end || n_begin >= n_end) {
    return;
  }

  const int w1_begin = n_begin;
  const int w1_end   = s_i32_min(n_end, cols_n);
  const int w3_begin = s_i32_max(n_begin - cols_n, 0);
  const int w3_end   = s_i32_min(n_end - cols_n, cols_n);

  const uchar256 top_mag_lut = mx4pc_build_top_mag_lut(lid);
  const uchar256 sign_lut    = mx4pc_build_sign_lut(lid);
  const uchar256 c_nan       = (uchar256)(unsigned char)0x7Fu;
  const uchar256 blk_id      = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ix0         = blk_id;
  const uchar256 ix1         = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2         = v_u8_add_b(ix1, (unsigned char)8u);
  const uchar256 ix3         = v_u8_add_b(ix2, (unsigned char)8u);
  const int n_tiles          = tile_end - tile_begin;

  // 64 wide K tail: the member that holds the last tile emits it for its columns (w1, and w3 in Mode 3).
  if (has_tail64 && tile_end == tiles_k) {
    #pragma clang loop unroll(disable)
    for (int n = w1_begin; n < w1_end; ++n) {
      mx4pc_emit_tail64(in_packed_w, in_scales, out_sram_f8, t_c_code, tiles_k, n, top_mag_lut, blk_id);
    }
    if (is_dual) {
      #pragma clang loop unroll(disable)
      for (int n = w3_begin; n < w3_end; ++n) {
        mx4pc_emit_tail64(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, tiles_k, n, top_mag_lut, blk_id);
      }
    }
  }

  // Specialized cross-column software-pipelined hot path for K=5120 (`n_tiles == 20`, Up w1/w3):
  // In Mode 3 (N=2304, box1=192), TPCs 0..11 enter only w1 and TPCs 12..23 enter only w3.
  if (is_swz && n_tiles == 20) {
    if (w1_begin < w1_end) {
      mx4pc_unpack_swz_k20(in_packed_w, in_scales, out_sram_f8, t_c_code,
                           tile_begin, tile_end, w1_begin, w1_end,
                           top_mag_lut, sign_lut, c_nan, blk_id, ix0, ix1, ix2, ix3);
    }
    if (is_dual && w3_begin < w3_end) {
      mx4pc_unpack_swz_k20(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3,
                           tile_begin, tile_end, w3_begin, w3_end,
                           top_mag_lut, sign_lut, c_nan, blk_id, ix0, ix1, ix2, ix3);
    }
    return;
  }

  // Specialized cross-column software-pipelined hot path for K=2304 (`n_tiles == 9`, Down w2):
  // Supports both Mode 1 (single w2) and Mode 3 (2-expert paired w2 into two SRAM slots in one 24-TPC launch).
  if (is_swz && n_tiles == 9) {
    if (w1_begin < w1_end) {
      mx4pc_unpack_swz_k9(in_packed_w, in_scales, out_sram_f8, t_c_code,
                          tile_begin, tile_end, w1_begin, w1_end,
                          top_mag_lut, sign_lut, c_nan, blk_id, ix0, ix1, ix2, ix3);
    }
    if (is_dual && w3_begin < w3_end) {
      mx4pc_unpack_swz_k9(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3,
                          tile_begin, tile_end, w3_begin, w3_end,
                          top_mag_lut, sign_lut, c_nan, blk_id, ix0, ix1, ix2, ix3);
    }
    return;
  } else {
    // General path: arbitrary K (SWZ 0x100 or Mode 2 linear) using 32-tile / 16-tile / 1..15-tile
    // coalesced L0-cached partial scale loads (never SW_L0CS on sub-256B loads).
    const int ld_lin_sw = SW_UNPACK | SW_UNPCK_4_TO_8;

    #pragma clang loop unroll(disable)
    for (int n = w1_begin; n < w1_end; ++n) {
      const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_c_code));
      const uchar256 cc_vec    = (uchar256)cc_b;

      if (is_swz && cc_b >= (unsigned char)254u) {
        mx4pc_emit_swz_col_safe(in_packed_w, in_scales, out_sram_f8,
                                tile_begin, tile_end, n, cc_vec, top_mag_lut, blk_id);
        continue;
      }

      int tile = tile_begin;
      int5 cp  = {tile << 7, n, 0, 0, 0};
      int5 cs  = {tile << 3, n, 0, 0, 0};
      int5 co  = {tile << 8, n, 0, 0, 0};

      // Unified 8-tile / 1..7-tile loop (coalesced L0-cached partial scale loads, count in [7..63] <= 127).
      #pragma clang loop unroll(disable)
      for (; tile < tile_end;) {
        const int rem            = tile_end - tile;
        const int take           = (rem >= 8) ? 8 : rem;
        const uchar256 raw_sc    = v_u8_ld_tnsr_partial_b(cs, in_scales, (char)((take << 3) - 1), 0, 0);
        cs[0]                   += (take << 3);
        const uchar256 shift_all = mx4pc_make_shifts(cc_vec, raw_sc);
        const uchar256 sh_dg0 =
            v_u8_mov_dual_group_all_b(shift_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

        if (take == 8) {
          if (is_swz) {
            MX4PC_EMIT_SWZ_8TILES_FAST(cp, in_packed_w, sh_dg0,
                                       ix0, ix1, ix2, ix3,
                                       top_mag_lut, sign_lut, c_nan, out_sram_f8, co);
          } else {
            MX4PC_EMIT_LIN_8TILES(cp, in_packed_w, ld_lin_sw, sh_dg0, blk_id, top_mag_lut, out_sram_f8, co);
          }
        } else {
          if (is_swz) {
            MX4PC_EMIT_SWZ_TAIL_FAST(cp, in_packed_w, sh_dg0, take,
                                     ix0, ix1, ix2, ix3,
                                     top_mag_lut, sign_lut, c_nan, out_sram_f8, co);
          } else {
            uchar256 idx_cur = blk_id;
            #pragma clang loop unroll(disable)
            for (int s = 0; s < take; ++s) {
              const uchar256 u   = v_u8_ld_tnsr_b(cp, in_packed_w, ld_lin_sw);
              cp[0] += 128;
              const uchar256 sh0 = v_u8_shuffle_b(sh_dg0, idx_cur, 0, sh_dg0);
              v_f8_st_tnsr(co, out_sram_f8, mx4pc_convert_tile(u, sh0, top_mag_lut), 0);
              co[0] += 256;
              idx_cur = v_u8_add_b(idx_cur, (unsigned char)8u);
            }
          }
        }
        tile += take;
      }
    }
  }

  // Mode 3 arbitrary-K fallback for w3 (`n_tiles != 20`; keeps `.text << 64 KiB` while remaining
  // 0-ULP bit-exact for every K and every `c_code in [7..254]` + `bs == 255 -> 0x7F`).
  if (is_dual && w3_begin < w3_end) {
    #pragma clang loop unroll(disable)
    for (int n = w3_begin; n < w3_end; ++n) {
      const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_c_code3));
      mx4pc_emit_swz_col_safe(in_packed_w3, in_scales3, out_sram_f8_w3,
                              tile_begin, tile_end, n, (uchar256)cc_b, top_mag_lut, blk_id);
    }
  }
}
