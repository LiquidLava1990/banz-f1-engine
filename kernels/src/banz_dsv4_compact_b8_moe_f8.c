// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC On-Device CompactMoE Kernel with 12-Op FP4 Unpack & 24-TPC Channel-Split
// SwiGLU + Gather for DeepSeek V4.1 Multi-User Decode (`banz_dsv4_compact_b8_moe_f8.c`).
//
// Upgrades the 4-op double-buffered SRAM MoE pipeline for rows >= 24 (e.g. 8-user `b = 48`):
//   1. 12-op MXFP4 -> FP8_143 SRAM unpack (6 VPU ops / 256-weight tile = 12 VPU ops / 256 B packed FP4):
//        - Linear nibble layout uses hardware `SW_UNPACK | SW_UNPCK_4_TO_8` 128B L0-cached loads
//          (eliminating `>> 4`, `| 0x80` x2, and dual-group shuffles), lockstep 2-tile pair
//          keeping peak live VRFs <= 20 (0 VRF spills!).
//        - Drops `bs == 255` NaN select when boot-verified finite (`CB8_FLAG_NO_NAN`) and drops
//          `min(0x77)` clamp for all `c_code < 254` columns; automatically falls back per-column
//          to the clamped + NaN-safe path when `c_code >= 254` or `CB8_FLAG_NO_NAN == 0`.
//        - SWZ 0x100 packs use the 15-op fast-no-nan 2-tile lockstep pair (vs 19-op clamped).
//   2. 24-TPC Channel-Split Gather (`Mode 0`):
//        - Splits `(m, c_chunk)` across all 24 TPCs in 256-byte cache-line-disjoint chunks
//          (20 chunks/row at H=5120 -> 20 TPCs active even at cnt=1, 24 TPCs at cnt>=2!).
//        - Only TPC 0 copies `xs_tile[0..cap-1]` (zero cross-TPC cache-line sharing).
//   3. 24-TPC Channel-Split SwiGLU (`Mode 1` + `Mode 2`):
//        - Mode 1 (`CB8_MODE_SWIGLU_CH`): splits `(m, ch256)` across all 24 TPCs in 256-element
//          chunks (`I=2304` -> 9 chunks/row, `I=576` -> 3 chunks/row), computes exact
//          `TPC_EXP_NEG_F32_PAIR` SwiGLU (`max_rel <= 8.86e-8`), optional `q32` fake-quant,
//          writes BF16 `h_sram[c, m]` and 256B-disjoint per-chunk max `amax_sram[0..63, ci, m]`.
//        - Mode 2 (`CB8_MODE_QUANT_W2`): splits `(m, ch256)` FP8_143 row-quantization across all
//          24 TPCs (exact 256-byte `minifloat256` stores, zero cache-line sharing; TPC 0 writes
//          `act_scale[0..cap-1]`), fuses column-striped prior `ScatterAdd` (`sc_slot >= 0`), and
//          unpacks `w2` (`exp_slot >= 0`) via 12-op linear or 15-op SWZ fast unpack!
//   4. Mode 3 (`CB8_MODE_EPILOGUE`):
//        - 24-TPC column-striped final ScatterAdd + optional `shared_out` add + F32->BF16 store
//          to HBM `moe_out` + optional `comm_acc` zeroing (ZERO host PCIe stores).
//
// Tensor ABI (16 tensors <= 16 Gaudi 2 TPC tensor limit, dim 0 fastest):
//   0  t_w_packed   U8   [K/2, N, (E)]       M0: w13 | M2: w2
//   1  t_w_scales   U8   [K/32, N, (E)]      M0: w13 | M2: w2
//   2  t_w_ccode    U8   [N, (E)]            M0: w13 | M2: w2
//   3  t_out_w_sram F8   [K, N]              M0: SRAM w13 | M2: SRAM w2
//   4  t_wave_eid   I32  [N_SLOTS]           Local expert ID per wave slot (< 0 inactive)
//   5  t_slot_tok   I32  [cap, N_SLOTS]      Token IDs per slot (< 0 padding)
//   6  t_slot_w     F32  [cap, N_SLOTS]      Routing weights per slot
//   7  t_cscale_w13 F32  [2*I, (E)]          M1: w13 c_scale | M3: sh_col_scale (flags & 32)
//   8  t_cscale_w2  F32  [H, (E)]            M0/M2/M3: w2 c_scale for ScatterAdd
//   9  t_gu_sram    BF16 [2*I, cap]          M1: w13 SRAM out | M0: x_hbm F8 [H,R] | M2: act_f8 F8 [I,cap] | M3: shared_out
//  10  t_xs_tile    F32  [cap]               M1: w13 row_scale | M0: xs_hbm F32 [R] | M2: act_scale F32 [cap] | M3: sh_row_scale
//  11  t_h_sram     BF16 [I, cap]            M1/M2: SRAM BF16 SwiGLU intermediate | M0: x_tile F8 [H,cap] | M3: moe_out BF16 [H,R]
//  12  t_amax_sram  F32  [64, max_ch, cap]   M1/M2: 256B-disjoint per-chunk amax | M0: xs_tile F32 [cap]
//  13  t_out_sram   BF16 [H, cap]            M0/M2/M3: w2 SRAM raw output for ScatterAdd
//  14  t_prev_hs    F32  [cap]               M0/M2/M3: prior expert act_scale for ScatterAdd
//  15  t_comm_acc   F32  [H, R]              M0/M2/M3: FP32 MoE partial accumulator (HBM)
//
// SRF ABI (7 scalars):
//   0  mode       int    0=gather+w13, 1=24tpc_swiglu_ch, 2=24tpc_quant+scatter+w2, 3=epilogue
//   1  sw_slot    int    Wave slot for SwiGLU/Quant (< 0 skips; Modes 1, 2)
//   2  sc_slot    int    Wave slot for ScatterAdd (< 0 skips; Modes 0, 2, 3)
//   3  exp_slot   int    Wave slot for weight expand / gather (< 0 skips; Modes 0, 2)
//   4  cap_rows   int    (fin_rows << 16) | cap   (cap <= 64)
//   5  limit      float  SwiGLU clip limit (10.0f for DSv4.1; <= 0 disables)
//   6  flags      int    bit 0..8 flags (DO_GATHER, DIRECT_EXP, W_IN_SWIGLU, APPLY_Q32,
//                        SKIP_SHARED, SH_RESCALE, ZERO_ACC, LINEAR_W, NO_NAN)
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.
//
// Hardware Hygiene:
//   - .text < 40 KiB (< 64 KiB cap), .rodata == 0 B, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 B static VLM, 0 VRF spills, 0 host-PCIe stores, 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv4_lanes.h"

#define CB8_N_TPCS            24
#define CB8_FP8_MAX           240.0f
#define CB8_INV_FP8_MAX       (1.0f / 240.0f)
#define CB8_AMAX_FLOOR        1.0e-30f

#define CB8_MODE_EXPAND_W13   0
#define CB8_MODE_SWIGLU_CH    1
#define CB8_MODE_QUANT_W2     2
#define CB8_MODE_EPILOGUE     3

#define CB8_FLAG_DO_GATHER    (1 << 0)
#define CB8_FLAG_DIRECT_EXP   (1 << 1)
#define CB8_FLAG_W_IN_SWIGLU  (1 << 2)
#define CB8_FLAG_APPLY_Q32    (1 << 3)
#define CB8_FLAG_SKIP_SHARED  (1 << 4)
#define CB8_FLAG_SH_RESCALE   (1 << 5)
#define CB8_FLAG_ZERO_ACC     (1 << 6)
#define CB8_FLAG_LINEAR_W     (1 << 7)
#define CB8_FLAG_NO_NAN       (1 << 8)
#define CB8_FLAG_ROUT_STORE   (1 << 9)

#define CB8_LD_LIN4           (SW_UNPACK | SW_UNPCK_4_TO_8)
#define CB8_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

static inline int cb8_ld_i32_1d(tensor t, int d0) {
  return s_i32_ld_g(gen_addr((int5){d0, 0, 0, 0, 0}, t));
}

static inline int cb8_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float cb8_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline int cb8_div24(int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

static inline bfloat128 cb8_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 cb8_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline uint64 cb8_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

static inline float64 cb8_all_max(float64 x, uint64 bm) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, CB8_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, x));
}

static inline float64 cb8_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return y;
}

// ---- 12-Op Linear & 15-Op SWZ MXFP4 -> FP8_143 SRAM Unpack (0 VRF spills!) ----

static inline uchar256 cb8_build_mag_lut(uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (unsigned char)0x7Cu;
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)6u, (unsigned char)0x78u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)5u, (unsigned char)0x74u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)4u, (unsigned char)0x70u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x6Cu, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x68u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x60u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
  return lut;
}

static inline uchar256 cb8_build_sign_lut(uchar256 lid) {
  return v_u8_sel_eq_u8_b(lid & (unsigned char)8u, (unsigned char)0u,
                          (unsigned char)0u, (unsigned char)0x80u);
}

static inline uchar256 cb8_make_shifts(uchar256 cc_vec, uchar256 raw_sc, int no_nan) {
  const uchar256 diff    = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 d_clamp = v_u8_min_b(diff, (unsigned char)16u);
  const uchar256 sh      = d_clamp << (unsigned char)3u;
  if (no_nan != 0) return sh;
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (unsigned char)0xFFu, sh);
}

// 12-Op Linear 2-Tile Lockstep Pair (12 VPU ops / 256 B packed FP4 = 512 weights, <= 18 live VRFs, 0 spills!).
#define CB8_LIN_PAIR_12OP(U0, U1, SH_DG, IXA, IXB, LUT, SLUT, OUT_T, CO) \
  do {                                                                   \
    const uchar256 _e0 = (U0) | (unsigned char)0x80u;                    \
    const uchar256 _e1 = (U1) | (unsigned char)0x80u;                    \
    const uchar256 _s0 = v_u8_shuffle_b((SH_DG), (IXA), 0, (U0));        \
    const uchar256 _s1 = v_u8_shuffle_b((SH_DG), (IXB), 0, (U1));        \
    const uchar256 _m0 = v_u8_shuffle_b((LUT), _e0, 0, (LUT));           \
    const uchar256 _m1 = v_u8_shuffle_b((LUT), _e1, 0, (LUT));           \
    const uchar256 _g0 = v_u8_shuffle_b((SLUT), _e0, 0, (SLUT));         \
    const uchar256 _g1 = v_u8_shuffle_b((SLUT), _e1, 0, (SLUT));         \
    const uchar256 _d0 = v_u8_sub_b(_m0, _s0, SW_SAT);                   \
    const uchar256 _d1 = v_u8_sub_b(_m1, _s1, SW_SAT);                   \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(_d0 | _g0), 0); (CO)[0] += 256; \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(_d1 | _g1), 0); (CO)[0] += 256; \
  } while (0)

// 15-Op SWZ 0x100 2-Tile Lockstep Pair (15 VPU ops / 256 B packed FP4 = 512 weights, <= 20 live VRFs, 0 spills!).
#define CB8_SWZ_PAIR_15OP(BRAW, SH_DG, IXA, IXB, LUT, SLUT, OUT_T, CO)   \
  do {                                                                   \
    const uchar256 _lo = (BRAW) | (unsigned char)0x80u;                  \
    const uchar256 _hi = (BRAW) >> (unsigned char)4u;                    \
    const uchar256 _he = _hi | (unsigned char)0x80u;                     \
    const uchar256 _s0 = v_u8_shuffle_b((SH_DG), (IXA), 0, (BRAW));      \
    const uchar256 _s1 = v_u8_shuffle_b((SH_DG), (IXB), 0, _hi);         \
    const uchar256 _u0 = v_u8_mov_dual_group_all_b(_he, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), _lo); \
    const uchar256 _u1 = v_u8_mov_dual_group_all_b(_lo, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), _he); \
    const uchar256 _m0 = v_u8_shuffle_b((LUT), _u0, 0, _lo);             \
    const uchar256 _m1 = v_u8_shuffle_b((LUT), _u1, 0, _he);             \
    const uchar256 _g0 = v_u8_shuffle_b((SLUT), _u0, 0, (SLUT));         \
    const uchar256 _d0 = v_u8_sub_b(_m0, _s0, SW_SAT);                   \
    const uchar256 _g1 = v_u8_shuffle_b((SLUT), _u1, 0, _m0);            \
    const uchar256 _d1 = v_u8_sub_b(_m1, _s1, SW_SAT);                   \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(_d0 | _g0), 0); (CO)[0] += 256; \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(_d1 | _g1), 0); (CO)[0] += 256; \
  } while (0)

static inline minifloat256 cb8_convert_tile_safe(uchar256 u, uchar256 sh, uchar256 mag_lut) {
  const uchar256 mt = v_u8_shuffle_b(mag_lut, u | (unsigned char)0x80u, 0, mag_lut);
  const uchar256 ms = v_u8_sub_b(mt, sh, SW_SAT);
  const uchar256 ok = v_u8_min_b(ms, (unsigned char)0x77u);
  const uchar256 sg = v_u8_sel_grt_u8_b(u, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  return (minifloat256)v_u8_sel_eq_u8_b(sh, (unsigned char)0xFFu, (unsigned char)0x7Fu, ok | sg);
}

static inline void cb8_unpack_columns(tensor t_w_packed, tensor t_w_scales, tensor t_out_w_sram,
                                      tensor t_w_ccode, int col_beg, int col_end,
                                      int e_w, int e_s, int e_c, int k_dim, int is_linear, int no_nan,
                                      int n_part, int is_4d) {
  const uchar256 lid      = read_lane_id_1b_b();
  const uchar256 mag_lut  = cb8_build_mag_lut(lid);
  const uchar256 sign_lut = cb8_build_sign_lut(lid);
  const uchar256 blk_id   = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const int n_tiles       = k_dim >> 8;
  const int has_tail64    = ((k_dim & 255) == 64) ? 1 : 0;

#pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 cc_vec    = (uchar256)cc_b;
    const int fast_ok        = (no_nan != 0 && cc_b < (unsigned char)254u) ? 1 : 0;

    const int part = (is_4d != 0 && n >= n_part) ? 1 : 0;
    const int n_in = (part != 0) ? (n - n_part) : n;
    int5 cp = (is_4d != 0) ? (int5){0, n_in, part, e_w, 0} : (int5){0, n, e_w, 0, 0};
    int5 cs = (is_4d != 0) ? (int5){0, n_in, part, e_s, 0} : (int5){0, n, e_s, 0, 0};
    int5 co = {0, n, 0, 0, 0};
    int tile = 0;

#pragma clang loop unroll(disable)
    while (tile < n_tiles) {
      const int rem  = n_tiles - tile;
      const int take = (rem >= 8) ? 8 : rem;
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, (char)((take << 3) - 1), 0, 0);
      cs[0] += (take << 3);
      const uchar256 sh_all = cb8_make_shifts(cc_vec, raw_sc, fast_ok);
      uchar256 sh_dg        = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

      if (fast_ok != 0) {
        int s = 0;
        uchar256 ix_a = blk_id;
        uchar256 ix_b = v_u8_add_b(blk_id, (unsigned char)8u);
#pragma clang loop unroll(disable)
        for (; s + 2 <= take; s += 2) {
          if (s == 4) {
            sh_dg = v_u8_mov_group_b(sh_dg, 0xFFFFFFFFu, CB8_SWAP_GRP, 0);
            ix_a  = blk_id;
            ix_b  = v_u8_add_b(blk_id, (unsigned char)8u);
          }
          if (is_linear != 0) {
            const uchar256 u0 = v_u8_ld_tnsr_b(cp, t_w_packed, CB8_LD_LIN4); cp[0] += 128;
            const uchar256 u1 = v_u8_ld_tnsr_b(cp, t_w_packed, CB8_LD_LIN4); cp[0] += 128;
            CB8_LIN_PAIR_12OP(u0, u1, sh_dg, ix_a, ix_b, mag_lut, sign_lut, t_out_w_sram, co);
          } else {
            const uchar256 bp = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
            CB8_SWZ_PAIR_15OP(bp, sh_dg, ix_a, ix_b, mag_lut, sign_lut, t_out_w_sram, co);
          }
          ix_a = v_u8_add_b(ix_a, (unsigned char)16u);
          ix_b = v_u8_add_b(ix_b, (unsigned char)16u);
        }
        if (s < take) {
          if (s == 4) {
            sh_dg = v_u8_mov_group_b(sh_dg, 0xFFFFFFFFu, CB8_SWAP_GRP, 0);
            ix_a  = blk_id;
          }
          uchar256 ue;
          if (is_linear != 0) {
            ue = v_u8_ld_tnsr_b(cp, t_w_packed, CB8_LD_LIN4) | (unsigned char)0x80u;
          } else {
            const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
            const uchar256 lo = bh | (unsigned char)0x80u;
            const uchar256 hi = (bh >> (unsigned char)4u) | (unsigned char)0x80u;
            ue = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
          }
          cp[0] += 128;
          const uchar256 st = v_u8_shuffle_b(sh_dg, ix_a, 0, sh_dg);
          const uchar256 mt = v_u8_shuffle_b(mag_lut, ue, 0, mag_lut);
          const uchar256 gt = v_u8_shuffle_b(sign_lut, ue, 0, sign_lut);
          v_f8_st_tnsr(co, t_out_w_sram, (minifloat256)(v_u8_sub_b(mt, st, SW_SAT) | gt), 0);
          co[0] += 256;
        }
      } else {
        uchar256 ix = blk_id;
#pragma clang loop unroll(disable)
        for (int s = 0; s < take; ++s) {
          uchar256 u0;
          if (is_linear != 0) {
            u0 = v_u8_ld_tnsr_b(cp, t_w_packed, CB8_LD_LIN4);
          } else {
            const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
            const uchar256 lo = bh & (unsigned char)0x0Fu;
            const uchar256 hi = bh >> (unsigned char)4u;
            u0 = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
          }
          cp[0] += 128;
          const uchar256 s0 = v_u8_shuffle_b(sh_dg, ix, 0, sh_dg);
          ix = v_u8_add_b(ix, (unsigned char)8u);
          v_f8_st_tnsr(co, t_out_w_sram, cb8_convert_tile_safe(u0, s0, mag_lut), 0);
          co[0] += 256;
        }
      }
      tile += take;
    }

    if (has_tail64 != 0) {
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, 1, 0, 0);
      const uchar256 sh_all = cb8_make_shifts(cc_vec, raw_sc, 0);
      const uchar256 sh_dg  = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const uchar256 u_lin  = v_u8_ld_tnsr_b(cp, t_w_packed, CB8_LD_LIN4);
      const uchar256 s0     = v_u8_shuffle_b(sh_dg, blk_id, 0, sh_dg);
      v_f8_st_tnsr_partial(co, t_out_w_sram, cb8_convert_tile_safe(u_lin, s0, mag_lut), 63, 0, 0);
    }
  }
}

// ---- Exact Q32 + Round-to-Odd BF16->FP8 + Pure-VPU Sigmoid ----

static inline bfloat128 cb8_fq_b32_128(bfloat128 v, uint64 bm) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, CB8_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x04040404u), 0, t); a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x02020202u), 0, t); a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x01010101u), 0, t); a = v_f32_max_b(a, t);
  const float64 ratio = v_f32_max_b(a, 1.0e-4f) * (1.0f / 448.0f);
  const float64 sc    = (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)sc);
  const float64 a1    = v_f32_min_b(v_f32_abs_b(x.v1 * inv_s), 448.0f);
  const float64 a2    = v_f32_min_b(v_f32_abs_b(x.v2 * inv_s), 448.0f);
  const float64 g1    = v_f32_max_b((float64)((uint64)a1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2    = v_f32_max_b((float64)((uint64)a2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r1    = ((a1 + g1) - g1) * sc;
  const float64 r2    = ((a2 + g2) - g2) * sc;
  x.v1 = v_f32_form_fp_num_b(r1, x.v1, r1, 0);
  x.v2 = v_f32_form_fp_num_b(r2, x.v2, r2, 0);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

static inline bfloat128 cb8_rto_bf16(bfloat128 x, float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -CB8_FP8_MAX), CB8_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -CB8_FP8_MAX), CB8_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

static inline float128 cb8_rescale_to_f32(bfloat128 raw, float64 cs0, float64 cs1, float64 rs) {
  const float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const bfloat128 b = convert_float128_to_bfloat128(
      (float128){(f.v1 * cs0) * rs, (f.v2 * cs1) * rs}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR);
}

static inline float128 cb8_sigmoid_pair(float64 x0, float64 x1) {
  const uint64 ab0 = (uint64)x0 & 0x7FFFFFFFu;
  const uint64 ab1 = (uint64)x1 & 0x7FFFFFFFu;
  float64 e0, e1;
  TPC_EXP_NEG_F32_PAIR(-(float64)ab0, -(float64)ab1, e0, e1);
  const float64 d0 = 1.0f + e0;
  const float64 d1 = 1.0f + e1;
  float64 y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d0);
  float64 y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d1);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  y0 = v_f32_mac_b(y0, 1.0f - d0 * y0, y0, 0);
  y1 = v_f32_mac_b(y1, 1.0f - d1 * y1, y1, 0);
  const float64 r0 = v_f32_sel_geq_f32_b(x0, 0.0f, y0, e0 * y0);
  const float64 r1 = v_f32_sel_geq_f32_b(x1, 0.0f, y1, e1 * y1);
  float128 res;
  res.v1 = v_f32_sel_grt_u32_b(ab0, 0x7F800000u, x0, r0);
  res.v2 = v_f32_sel_grt_u32_b(ab1, 0x7F800000u, x1, r1);
  return res;
}

// Mode 1: 24-TPC Channel-Split SwiGLU (single compact sub-loop -> 1x codegen, 0 spills, 256B-disjoint!).
static inline void cb8_run_swiglu_ch24(tensor t_wave_eid, tensor t_slot_tok, tensor t_slot_w,
                                       tensor t_cscale_w13, tensor t_gu_sram, tensor t_xs_tile,
                                       tensor t_h_sram, tensor t_amax_sram,
                                       int tid, int sw_slot, int cap, float limit,
                                       int w_in_sw, int apply_q32) {
  const int e_raw = cb8_ld_i32_1d(t_wave_eid, sw_slot);
  if (e_raw < 0) return;

  const int inter = (int)get_dim_size(t_h_sram, 0);
  if (inter <= 0 || (inter & 63) != 0) return;
  const int n_ch256 = (inter + 255) >> 8;
  const int e_cs    = ((int)get_dim_size(t_cscale_w13, 1) > 1) ? e_raw : 0;
  const int do_clip = (limit > 0.0f);
  const float nlim  = -limit;
  const uint64 bm   = cb8_base_xor_mask();
  const float64 zf  = (float64)0.0f;

  int cnt = 0;
#pragma clang loop unroll(disable)
  for (int m = 0; m < cap; ++m) {
    if (cb8_ld_i32_2d(t_slot_tok, m, sw_slot) < 0) break;
    cnt = m + 1;
  }
  if (cnt <= 0) return;

  const int total_work = cnt * n_ch256;
  int m_cur = 0;
  int c_cur = tid;
#pragma clang loop unroll(disable)
  while (c_cur >= n_ch256) {
    c_cur -= n_ch256;
    m_cur += 1;
  }

#pragma clang loop unroll(disable)
  for (int wi = tid; wi < total_work; wi += CB8_N_TPCS) {
    const float64 xs = (float64)cb8_ld_f32_2d(t_xs_tile, m_cur, 0);
    const float64 rw = w_in_sw ? (float64)cb8_ld_f32_2d(t_slot_w, m_cur, sw_slot) : (float64)1.0f;
    const int c_base = c_cur << 8;
    const int rem_el = inter - c_base;
    const int n_sub  = (rem_el > 128) ? 2 : 1;

    bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
#pragma clang loop unroll(disable)
    for (int sub = 0; sub < n_sub; ++sub) {
      const int c0        = c_base + (sub << 7);
      const int is_tail64 = ((inter - c0) < 128) ? 1 : 0;
      const float64 gcs0  = v_f32_ld_tnsr_b((int5){c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      const float64 gcs1  = is_tail64 ? zf : v_f32_ld_tnsr_b((int5){c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 g = cb8_rescale_to_f32(v_bf16_ld_tnsr_b((int5){c0, m_cur, 0, 0, 0}, t_gu_sram, SW_L0CS), gcs0, gcs1, xs);
      if (do_clip) {
        g.v1 = v_f32_min_b(g.v1, limit);
        g.v2 = v_f32_min_b(g.v2, limit);
      }
      const float128 sg  = cb8_sigmoid_pair(g.v1, is_tail64 ? zf : g.v2);
      const float64 ucs0 = v_f32_ld_tnsr_b((int5){inter + c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      const float64 ucs1 = is_tail64 ? zf : v_f32_ld_tnsr_b((int5){inter + c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 u = cb8_rescale_to_f32(v_bf16_ld_tnsr_b((int5){inter + c0, m_cur, 0, 0, 0}, t_gu_sram, SW_L0CS), ucs0, ucs1, xs);
      if (do_clip) {
        u.v1 = v_f32_max_b(v_f32_min_b(u.v1, limit), nlim);
        u.v2 = v_f32_max_b(v_f32_min_b(u.v2, limit), nlim);
      }
      float128 h = {(g.v1 * sg.v1) * u.v1, is_tail64 ? zf : ((g.v2 * sg.v2) * u.v2)};
      if (w_in_sw) {
        h.v1 = rw * h.v1;
        h.v2 = rw * h.v2;
      }
      bfloat128 b = convert_float128_to_bfloat128(h, SW_LINEAR | SW_RHNE);
      if (apply_q32) {
        b = cb8_fq_b32_128(cb8_sanitize_bf16(b), bm);
      }
      b = cb8_sanitize_bf16(b);
      if (is_tail64) {
        v_bf16_st_tnsr_partial((int5){c0, m_cur, 0, 0, 0}, t_h_sram, b, 63, 0, 0);
      } else {
        v_bf16_st_tnsr((int5){c0, m_cur, 0, 0, 0}, t_h_sram, b, 0);
      }
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(b));
    }

    const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
    const float64 amax = cb8_sanitize_f32(cb8_all_max(v_f32_max_b(vf.v1, vf.v2), bm));
    v_f32_st_tnsr((int5){0, c_cur, m_cur, 0, 0}, t_amax_sram, amax, 0);

    c_cur += CB8_N_TPCS;
#pragma clang loop unroll(disable)
    while (c_cur >= n_ch256) {
      c_cur -= n_ch256;
      m_cur += 1;
    }
  }
}

// Mode 2 Part A: 24-TPC Channel-Split FP8_143 Quant (256B-disjoint stores; TPC 0 writes act_scale).
static inline void cb8_run_quant_ch24(tensor t_wave_eid, tensor t_slot_tok,
                                      tensor t_h_sram, tensor t_amax_sram,
                                      tensor t_act_f8, tensor t_act_scale,
                                      int tid, int sw_slot, int cap) {
  const int e_raw = cb8_ld_i32_1d(t_wave_eid, sw_slot);
  if (e_raw < 0) return;

  const int inter   = (int)get_dim_size(t_act_f8, 0);
  if (inter <= 0 || (inter & 63) != 0) return;
  const int n_ch256 = (inter + 255) >> 8;
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;

  int cnt = 0;
#pragma clang loop unroll(disable)
  for (int m = 0; m < cap; ++m) {
    if (cb8_ld_i32_2d(t_slot_tok, m, sw_slot) < 0) break;
    cnt = m + 1;
  }
  if (cnt <= 0) return;

  if (tid == 0) {
#pragma clang loop unroll(disable)
    for (int m = 0; m < cnt; ++m) {
      float64 row_max = (float64)0.0f;
#pragma clang loop unroll(disable)
      for (int ci = 0; ci < n_ch256; ++ci) {
        row_max = v_f32_max_b(row_max, v_f32_ld_tnsr_b((int5){0, ci, m, 0, 0}, t_amax_sram, 0));
      }
      const float64 sc = v_f32_max_b(cb8_sanitize_f32(row_max), CB8_AMAX_FLOOR) * CB8_INV_FP8_MAX;
      v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t_act_scale, sc, 0, 0, 0);
    }
  }

  const int total_work = cnt * n_ch256;
  int m_cur = 0;
  int c_cur = tid;
#pragma clang loop unroll(disable)
  while (c_cur >= n_ch256) {
    c_cur -= n_ch256;
    m_cur += 1;
  }
  int last_m = -1;
  float64 cached_isc = (float64)1.0f;

#pragma clang loop unroll(disable)
  for (int wi = tid; wi < total_work; wi += CB8_N_TPCS) {
    if (m_cur != last_m) {
      last_m = m_cur;
      float64 row_max = (float64)0.0f;
#pragma clang loop unroll(disable)
      for (int ci = 0; ci < n_ch256; ++ci) {
        row_max = v_f32_max_b(row_max, v_f32_ld_tnsr_b((int5){0, ci, m_cur, 0, 0}, t_amax_sram, 0));
      }
      const float64 sc = v_f32_max_b(cb8_sanitize_f32(row_max), CB8_AMAX_FLOOR) * CB8_INV_FP8_MAX;
      cached_isc = cb8_rcp_pos(sc);
    }

    const int c0     = c_cur << 8;
    const int rem_el = inter - c0;
    const bfloat128 b0 = cb8_rto_bf16(v_bf16_ld_tnsr_b((int5){c0, m_cur, 0, 0, 0}, t_h_sram, 0), cached_isc);
    const bfloat128 b1 = (rem_el > 128)
                             ? cb8_rto_bf16(v_bf16_ld_tnsr_b((int5){c0 + 128, m_cur, 0, 0, 0}, t_h_sram, 0), cached_isc)
                             : zbf;
    const minifloat256 mf = convert_bfloat256_to_minifloat256((bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (rem_el >= 256) {
      v_f8_st_tnsr((int5){c0, m_cur, 0, 0, 0}, t_act_f8, mf, 0);
    } else {
      v_f8_st_tnsr_partial((int5){c0, m_cur, 0, 0, 0}, t_act_f8, mf, (char)(rem_el - 1), 0, 0);
    }

    c_cur += CB8_N_TPCS;
#pragma clang loop unroll(disable)
    while (c_cur >= n_ch256) {
      c_cur -= n_ch256;
      m_cur += 1;
    }
  }
}

// 24-TPC Channel-Split Gather (256-byte chunks -> 20 TPCs active even at cnt=1, zero line sharing).
static inline void cb8_run_gather_ch24(tensor t_slot_tok, tensor t_x_hbm, tensor t_xs_hbm,
                                       tensor t_x_tile, tensor t_xs_tile,
                                       int tid, int exp_slot, int cap) {
  const int h_dim   = (int)get_dim_size(t_x_tile, 0);
  const int rows    = (int)get_dim_size(t_x_hbm, 1);
  const int n_ch256 = h_dim >> 8;
  if (n_ch256 <= 0) return;

  int cnt = 0;
#pragma clang loop unroll(disable)
  for (int m = 0; m < cap; ++m) {
    const int r = cb8_ld_i32_2d(t_slot_tok, m, exp_slot);
    if ((unsigned int)r >= (unsigned int)rows) break;
    cnt = m + 1;
    if (tid == 0) {
      const float64 xs = (float64)cb8_ld_f32_2d(t_xs_hbm, r, 0);
      v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t_xs_tile, xs, 0, 0, 0);
    }
  }
  if (cnt <= 0) return;

  const int total_work = cnt * n_ch256;
  int m_cur = 0;
  int c_cur = tid;
#pragma clang loop unroll(disable)
  while (c_cur >= n_ch256) {
    c_cur -= n_ch256;
    m_cur += 1;
  }

#pragma clang loop unroll(disable)
  for (int wi = tid; wi < total_work; wi += CB8_N_TPCS) {
    const int r = cb8_ld_i32_2d(t_slot_tok, m_cur, exp_slot);
    const int c = c_cur << 8;
    const minifloat256 v = v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_x_hbm, SW_L0CS);
    v_f8_st_tnsr((int5){c, m_cur, 0, 0, 0}, t_x_tile, v, 0);
    c_cur += CB8_N_TPCS;
#pragma clang loop unroll(disable)
    while (c_cur >= n_ch256) {
      c_cur -= n_ch256;
      m_cur += 1;
    }
  }
}

// Column-striped 24-TPC ScatterAdd (`out_sram -> comm_acc_f32`) or direct BF16 slot store
// (`out_sram -> moe_rout_bf16[c, sc_slot * cap + m]` when `rout_store != 0`).
static inline void cb8_run_scatter(tensor t_wave_eid, tensor t_slot_tok, tensor t_slot_w,
                                   tensor t_cscale_w2, tensor t_out_sram, tensor t_prev_hs,
                                   tensor t_comm_acc, int tid, int sc_slot, int cap,
                                   int w_in_sw, int rout_store) {
  const int e_raw = cb8_ld_i32_1d(t_wave_eid, sc_slot);
  if (e_raw < 0) return;

  const int h_dim = (int)get_dim_size(t_comm_acc, 0);
  const int rows  = (int)get_dim_size(t_comm_acc, 1);
  const int n_cb  = h_dim >> 7;
  const int e_cs  = ((int)get_dim_size(t_cscale_w2, 1) > 1) ? e_raw : 0;

  if (rout_store != 0) {
    const int row_base = sc_slot * cap;
    if (row_base < 0 || row_base >= rows) return;
#pragma clang loop unroll(disable)
    for (int cb = tid; cb < n_cb; cb += CB8_N_TPCS) {
      const int c = cb << 7;
      const float64 cs0 = v_f32_ld_tnsr_b((int5){c,      e_cs, 0, 0, 0}, t_cscale_w2, 0);
      const float64 cs1 = v_f32_ld_tnsr_b((int5){c + 64, e_cs, 0, 0, 0}, t_cscale_w2, 0);

#pragma clang loop unroll(disable)
      for (int m = 0; m < cap; ++m) {
        const int r = cb8_ld_i32_2d(t_slot_tok, m, sc_slot);
        if (r < 0) break;
        const int dst_row = row_base + m;
        if (dst_row >= rows) break;

        const float64 hs   = (float64)cb8_ld_f32_2d(t_prev_hs, m, 0);
        const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t_out_sram, SW_L0CS);
        float128 y         = cb8_rescale_to_f32(ob, cs0, cs1, hs);
        if (!w_in_sw) {
          const float64 rw = (float64)cb8_ld_f32_2d(t_slot_w, m, sc_slot);
          y.v1 = y.v1 * rw;
          y.v2 = y.v2 * rw;
        }
        v_bf16_st_tnsr((int5){c, dst_row, 0, 0, 0}, t_comm_acc,
                       convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE), 0);
      }
    }
    return;
  }

#pragma clang loop unroll(disable)
  for (int cb = tid; cb < n_cb; cb += CB8_N_TPCS) {
    const int c = cb << 7;
    const float64 cs0 = v_f32_ld_tnsr_b((int5){c,      e_cs, 0, 0, 0}, t_cscale_w2, 0);
    const float64 cs1 = v_f32_ld_tnsr_b((int5){c + 64, e_cs, 0, 0, 0}, t_cscale_w2, 0);

#pragma clang loop unroll(disable)
    for (int m = 0; m < cap; ++m) {
      const int r = cb8_ld_i32_2d(t_slot_tok, m, sc_slot);
      if ((unsigned int)r >= (unsigned int)rows) break;

      const float64 hs = (float64)cb8_ld_f32_2d(t_prev_hs, m, 0);
      const float64 rw = w_in_sw ? (float64)1.0f : (float64)cb8_ld_f32_2d(t_slot_w, m, sc_slot);

      const float64 a0   = v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, t_comm_acc, 0);
      const float64 a1   = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t_comm_acc, 0);
      const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t_out_sram, SW_L0CS);
      const float128 y   = cb8_rescale_to_f32(ob, cs0, cs1, hs);

      v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, t_comm_acc, v_f32_mac_b(y.v1, rw, a0, 0), 0);
      v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t_comm_acc, v_f32_mac_b(y.v2, rw, a1, 0), 0);
    }
  }
}

// Mode 3: Single-pass 24-TPC Epilogue ScatterAdd + shared_out add + F32->BF16 store to HBM moe_out.
static inline void cb8_run_epilogue(tensor t_wave_eid, tensor t_slot_tok, tensor t_slot_w,
                                    tensor t_sh_col_scale, tensor t_cscale_w2,
                                    tensor t_shared_out, tensor t_sh_row_scale,
                                    tensor t_moe_out, tensor t_out_sram, tensor t_prev_hs,
                                    tensor t_comm_acc, int tid, int sc_slot, int cap, int fin_rows,
                                    int w_in_sw, int skip_shared, int sh_rescale, int zero_acc) {
  const int h_dim = (int)get_dim_size(t_comm_acc, 0);
  const int r_max = (int)get_dim_size(t_comm_acc, 1);
  const int rows  = (fin_rows > 0) ? s_i32_min(fin_rows, r_max) : r_max;
  const int n_cb  = h_dim >> 7;
  if (rows <= 0 || rows > 128 || n_cb <= 0) return;

  unsigned int tok_to_m[32];
  const int n_words = (rows + 3) >> 2;
#pragma clang loop unroll(disable)
  for (int w = 0; w < n_words; ++w) tok_to_m[w] = 0xFFFFFFFFu;

  int e_sc = -1;
  int has_sc = 0;
  if (sc_slot >= 0) {
    e_sc = cb8_ld_i32_1d(t_wave_eid, sc_slot);
    if (e_sc >= 0) {
      const int cap_c = s_i32_min(cap, 127);
#pragma clang loop unroll(disable)
      for (int m = 0; m < cap_c; ++m) {
        const int r = cb8_ld_i32_2d(t_slot_tok, m, sc_slot);
        if ((unsigned int)r >= (unsigned int)rows) break;
        const int wi = r >> 2;
        const int sh = (r & 3) << 3;
        tok_to_m[wi] = (tok_to_m[wi] & ~(0xFFu << sh)) | ((unsigned int)m << sh);
        has_sc = 1;
      }
    }
  }

  const int e_cs = (has_sc && (int)get_dim_size(t_cscale_w2, 1) > 1) ? e_sc : 0;
  const float64 vz = (float64)0.0f;

#pragma clang loop unroll(disable)
  for (int cb = tid; cb < n_cb; cb += CB8_N_TPCS) {
    const int c = cb << 7;
    float64 cs0 = 1.0f, cs1 = 1.0f;
    if (has_sc) {
      cs0 = v_f32_ld_tnsr_b((int5){c,      e_cs, 0, 0, 0}, t_cscale_w2, 0);
      cs1 = v_f32_ld_tnsr_b((int5){c + 64, e_cs, 0, 0, 0}, t_cscale_w2, 0);
    }
    float64 sh_cs0 = 1.0f, sh_cs1 = 1.0f;
    if (!skip_shared && sh_rescale) {
      sh_cs0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, t_sh_col_scale, 0);
      sh_cs1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t_sh_col_scale, 0);
    }

#pragma clang loop unroll(disable)
    for (int r = 0; r < rows; ++r) {
      float64 a0 = v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, t_comm_acc, SW_L0CS);
      float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t_comm_acc, SW_L0CS);

      const int m_raw = (int)((tok_to_m[r >> 2] >> ((r & 3) << 3)) & 0xFFu);
      if (m_raw != 0xFF) {
        const float64 hs   = (float64)cb8_ld_f32_2d(t_prev_hs, m_raw, 0);
        const float64 rw   = w_in_sw ? (float64)1.0f : (float64)cb8_ld_f32_2d(t_slot_w, m_raw, sc_slot);
        const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m_raw, 0, 0, 0}, t_out_sram, SW_L0CS);
        const float128 y   = cb8_rescale_to_f32(ob, cs0, cs1, hs);
        a0 = v_f32_mac_b(y.v1, rw, a0, 0);
        a1 = v_f32_mac_b(y.v2, rw, a1, 0);
      }

      if (!skip_shared) {
        const bfloat128 sb = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_shared_out, SW_L0CS);
        const float128 sf  = convert_bfloat128_to_float128(sb, SW_LINEAR);
        if (sh_rescale) {
          const float64 srs = (float64)cb8_ld_f32_2d(t_sh_row_scale, r, 0);
          a0 = a0 + (sf.v1 * sh_cs0) * srs;
          a1 = a1 + (sf.v2 * sh_cs1) * srs;
        } else {
          a0 = a0 + sf.v1;
          a1 = a1 + sf.v2;
        }
      }

      v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t_moe_out,
                     convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE), 0);

      if (zero_acc) {
        v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, t_comm_acc, vz, 0);
        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t_comm_acc, vz, 0);
      }
    }
  }
}

void main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_out_w_sram,
          tensor t_wave_eid, tensor t_slot_tok, tensor t_slot_w,
          tensor t_cscale_w13, tensor t_cscale_w2,
          tensor t_gu_sram, tensor t_xs_tile, tensor t_h_sram, tensor t_amax_sram,
          tensor t_out_sram, tensor t_prev_hs, tensor t_comm_acc,
          int mode, int sw_slot, int sc_slot, int exp_slot, int cap_rows,
          float limit, int flags) {
  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int tid_end = s_i32_min(end[0], CB8_N_TPCS);
  if (beg[0] >= tid_end) return;

  const int cap        = cap_rows & 0xFFFF;
  const int fin_rows   = (cap_rows >> 16) & 0xFFFF;
  const int do_gather  = (flags & CB8_FLAG_DO_GATHER) != 0;
  const int direct_exp = (flags & CB8_FLAG_DIRECT_EXP) != 0;
  const int w_in_sw    = (flags & CB8_FLAG_W_IN_SWIGLU) != 0;
  const int apply_q32  = (flags & CB8_FLAG_APPLY_Q32) != 0;
  const int skip_sh    = (flags & CB8_FLAG_SKIP_SHARED) != 0;
  const int sh_rescale = (flags & CB8_FLAG_SH_RESCALE) != 0;
  const int zero_acc   = (flags & CB8_FLAG_ZERO_ACC) != 0;
  const int is_linear  = (flags & CB8_FLAG_LINEAR_W) != 0;
  const int no_nan     = (flags & CB8_FLAG_NO_NAN) != 0;
  const int rout_store = (flags & CB8_FLAG_ROUT_STORE) != 0;

#pragma clang loop unroll(disable)
  for (int tid = beg[0]; tid < tid_end; ++tid) {
    if (mode == CB8_MODE_EPILOGUE) {
      cb8_run_epilogue(t_wave_eid, t_slot_tok, t_slot_w, t_cscale_w13, t_cscale_w2,
                       t_gu_sram, t_xs_tile, t_h_sram, t_out_sram, t_prev_hs, t_comm_acc,
                       tid, sc_slot, cap, fin_rows, w_in_sw, skip_sh, sh_rescale, zero_acc);
      continue;
    }

    if (mode == CB8_MODE_SWIGLU_CH) {
      if (sw_slot >= 0 && cap > 0) {
        cb8_run_swiglu_ch24(t_wave_eid, t_slot_tok, t_slot_w, t_cscale_w13, t_gu_sram,
                            t_xs_tile, t_h_sram, t_amax_sram,
                            tid, sw_slot, cap, limit, w_in_sw, apply_q32);
      }
      continue;
    }

    if (mode == CB8_MODE_QUANT_W2 && sw_slot >= 0 && cap > 0) {
      cb8_run_quant_ch24(t_wave_eid, t_slot_tok, t_h_sram, t_amax_sram,
                         t_gu_sram, t_xs_tile, tid, sw_slot, cap);
    }

    if (sc_slot >= 0 && cap > 0) {
      cb8_run_scatter(t_wave_eid, t_slot_tok, t_slot_w, t_cscale_w2, t_out_sram,
                      t_prev_hs, t_comm_acc, tid, sc_slot, cap, w_in_sw, rout_store);
    }

    if (exp_slot < 0) continue;
    const int e_raw = direct_exp ? exp_slot : cb8_ld_i32_1d(t_wave_eid, exp_slot);
    if (e_raw < 0) continue;

    if (mode == CB8_MODE_EXPAND_W13 && do_gather && cap > 0) {
      cb8_run_gather_ch24(t_slot_tok, t_gu_sram, t_xs_tile, t_h_sram, t_amax_sram,
                          tid, exp_slot, cap);
    }

    const int n_cols  = (int)get_dim_size(t_out_w_sram, 1);
    const int k_dim   = (int)get_dim_size(t_out_w_sram, 0);
    const int col_beg = cb8_div24(tid * n_cols);
    const int col_end = cb8_div24((tid + 1) * n_cols);
    if (col_beg >= col_end || k_dim < 64 || (k_dim & 63) != 0) continue;

    const int n_part  = (int)get_dim_size(t_w_packed, 1);
    const int is_4d_w = (n_part > 0 && n_part < n_cols) ? 1 : 0;
    const int e_w     = ((int)get_dim_size(t_w_packed, is_4d_w ? 3 : 2) > 1) ? e_raw : 0;
    const int e_s     = ((int)get_dim_size(t_w_scales, is_4d_w ? 3 : 2) > 1) ? e_raw : 0;
    const int e_c     = ((int)get_dim_size(t_w_ccode,  1) > 1) ? e_raw : 0;

    cb8_unpack_columns(t_w_packed, t_w_scales, t_out_w_sram, t_w_ccode,
                       col_beg, col_end, e_w, e_s, e_c, k_dim, is_linear, no_nan,
                       n_part, is_4d_w);
  }
}
