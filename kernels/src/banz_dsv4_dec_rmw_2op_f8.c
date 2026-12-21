// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Single-ISA 3-OP 45 MiB SRAM Decode MoE RMW Kernel (`banz_dsv4_dec_rmw_2op_f8.c`).
//
// Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill (< 32 KiB .text,
// 8 KiB VLM -> small_vlm = 1 safe) single-ISA MoE decode kernel combining OCP MXFP4 SWZ 0x100
// -> FP8_143 linear SRAM unpack (bit-exact with `banz_dsv4_mxfp4_unpack_sram_f8_pc.c`),
// SwiGLU + FP8_143 quant, ScatterAdd, and epilogue F32->BF16 finalize directly to PCIe
// `fast_ar_send_va`:
//
//   Mode 0 (Expand w13 [+ optional Gather / ScatterAdd]):
//     - Optional ScatterAdd (`sc_slot >= 0`) and optional token Gather (`flags & 1`).
//     - Unpacks `w13` (`[5120, 4608]` MXFP4 SWZ 0x100 -> SRAM `FP8_143` linear) across 24 TPCs.
//
//   Mode 1 (SwiGLU + ScatterAdd + Expand w2):
//     - Fuses prior/current expert `SwiGLU + FP8_143 quant` (`sw_slot >= 0`, `gu_sram -> act_f8 + act_scale`),
//       prior expert `ScatterAdd` (`sc_slot >= 0`, `out_sram -> comm_acc_f32`), and `w2` SWZ 0x100 unpack
//       (`exp_slot >= 0`, `[2304, 5120]` -> SRAM `FP8_143`) in ONE 24-TPC launch.
//
//   Mode 2 (Epilogue ScatterAdd + shared_out add + F32->BF16 -> PCIe fast_ar_send_va):
//     - Single-pass column-striped finalize over `R <= 128` rows (uses 128 B packed 32-bit SLM map):
//       reads `comm_acc_f32` ONCE, applies final expert `ScatterAdd` (`sc_slot >= 0`), adds
//       `shared_out` (with optional post-MME rescale via `flags & 32`, skippable via `flags & 16`),
//       stores BF16 directly to PCIe `fast_ar_send_va`, and optionally zeroes `comm_acc_f32`
//       (`flags & 64`) for the next layer.
//
// Tensor Bindings (15 tensors <= 16 TPC limit, dim 0 fastest):
//   0  t_w_packed   U8   [K/2, N, (E)]       M0: w13 [2560, 4608, E]  | M1: w2 [1152, 5120, E]  | M2: unused
//   1  t_w_scales   U8   [K/32, N, (E)]      M0: w13 [160, 4608, E]   | M1: w2 [72, 5120, E]    | M2: unused
//   2  t_w_ccode    U8   [N, (E)]            M0: w13 [4608, E]        | M1: w2 [5120, E]        | M2: unused
//   3  t_out_w_sram F8   [K, N]              M0: SRAM w13 [5120, 4608]| M1: SRAM w2 [2304, 5120]| M2: unused
//   4  t_meta       I32  [cap + 1, N_SLOTS]  [0, s] = local_eid (<0 inactive), [1+m, s] = tok_idx (<0 end)
//   5  t_tok_w      F32  [cap, N_SLOTS]      routing weights [m, s]
//   6  t_cscale_w13 F32  [2*I, (E)]          M1: w13 c_scale          | M2: sh_col_scale [H] (flags & 32)
//   7  t_cscale_w2  F32  [H, (E)]            M0/M1/M2: w2 c_scale for ScatterAdd
//   8  t_gu_sram    BF16 [2*I, cap]          M1: w13 SRAM out | M0: x_hbm F8 [H,R] (flags&1) | M2: shared_out BF16 [H,R]
//   9  t_xs_tile    F32  [cap]               M1: w13 row_scale| M0: xs_hbm F32 [R] (flags&1) | M2: sh_row_scale F32 [R] (flags&32)
//  10  t_act_f8     F8   [I, cap]            M1: SwiGLU FP8   | M0: x_tile F8 [H,cap](flags&1)| M2: fast_ar_send BF16 [H,R]
//  11  t_act_scale  F32  [cap]               M1: SwiGLU scale | M0: xs_tile F32 [cap](flags&1)| M2: unused
//  12  t_out_sram   BF16 [H, cap]            M0/M1/M2: w2 SRAM raw output for ScatterAdd
//  13  t_prev_hs    F32  [cap]               M0/M1/M2: prior expert act_scale for ScatterAdd
//  14  t_comm_acc   F32  [H, R]              M0/M1/M2: FP32 MoE partial accumulator
//
// Scalar SRFs (7):
//   SRF 0 (mode):     int    0 = expand w13, 1 = SwiGLU + ScatterAdd + expand w2, 2 = epilogue finalize
//   SRF 1 (sw_slot):  int    meta slot for SwiGLU (< 0 skips; Mode 1)
//   SRF 2 (sc_slot):  int    meta slot for ScatterAdd (< 0 skips; Modes 0, 1, 2)
//   SRF 3 (exp_slot): int    meta slot for weight expand / gather (< 0 skips; Modes 0, 1)
//   SRF 4 (cap_rows): int    (fin_rows << 16) | cap   (cap <= 128; fin_rows <= 0 -> dim1(t_comm_acc))
//   SRF 5 (limit):    float  SwiGLU clip limit (10.0f for DSv4.1; <= 0 disables clamp)
//   SRF 6 (flags):    int    bit 0: Mode 0 also gather x_hbm -> x_tile
//                            bit 1: exp_slot is direct expert dim index (skip t_meta[0, exp_slot])
//                            bit 2: apply tok_w inside SwiGLU instead of ScatterAdd
//                            bit 3: apply block-32 E4M3FN UE8M0 fake-quant after SwiGLU
//                            bit 4: Mode 2 skip shared_out add
//                            bit 5: Mode 2 apply post-MME rescale on shared_out (T6=sh_col_scale, T9=sh_row_scale)
//                            bit 6: Mode 2 zero t_comm_acc after storing fast_ar_send
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1} (each TPC tid in [0, 24)).

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define RMW_N_TPCS       24
#define RMW_FP8_MAX      240.0f
#define RMW_INV_FP8_MAX  (1.0f / 240.0f)
#define RMW_AMAX_FLOOR   1.0e-30f
#define RMW_VLM_VECS     32   // 32 x 256 B = 8 KiB VLM (supports I <= 4096; small_vlm = 1 safe)
#define RMW_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

static __local__ bfloat128 g_rmw_act[RMW_VLM_VECS];

static inline int rmw_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float rmw_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline bfloat128 rmw_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 rmw_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline uint64 rmw_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

static inline float64 rmw_all_max(float64 x, uint64 bm) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, RMW_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, x));
}

// Pure-VPU positive-input reciprocal (0 SFU LUTs, <= 1 ULP for normal positive FP32).
static inline float64 rmw_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return y;
}

// Exact floor(x / 24) for all x in [0, 262143] without libcall or .rodata.
static inline int rmw_div24(int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

// ---- Pure-VPU MXFP4 SWZ 0x100 -> FP8_143 linear unpack (exact match to banz_dsv4_mxfp4_unpack_sram_f8_pc.c) ----

static inline uchar256 rmw_build_top_mag_lut(uchar256 lid) {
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

static inline uchar256 rmw_build_sign_lut(uchar256 lid) {
  return v_u8_sel_eq_u8_b(lid & (unsigned char)8u, (unsigned char)0u,
                          (unsigned char)0u, (unsigned char)0x80u);
}

static inline uchar256 rmw_make_shifts(uchar256 cc_vec, uchar256 raw_sc) {
  const uchar256 diff    = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 d_clamp = v_u8_min_b(diff, (unsigned char)16u);
  const uchar256 sh      = d_clamp << (unsigned char)3u;
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (unsigned char)0xFFu, sh);
}

static inline minifloat256 rmw_convert_tile_safe(uchar256 u, uchar256 sh, uchar256 mag_lut) {
  const uchar256 mt = v_u8_shuffle_b(mag_lut, u | (unsigned char)0x80u, 0, mag_lut);
  const uchar256 ms = v_u8_sub_b(mt, sh, SW_SAT);
  const uchar256 ok = v_u8_min_b(ms, (unsigned char)0x77u);
  const uchar256 sg = v_u8_sel_grt_u8_b(u, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  return (minifloat256)v_u8_sel_eq_u8_b(sh, (unsigned char)0xFFu, (unsigned char)0x7Fu, ok | sg);
}

// Lockstep 4-tile (1,024-weight) SWZ 0x100 unpack bit-exact for ALL c_code in [0..254] and bs==255 -> 0x7F.
#define RMW_SWZ_QUAD_CLAMPED(B0, B1, SH_DG, IX0, IX1, IX2, IX3, LUT, SLUT, CNAN, OUT_T, CO) \
  do {                                                                                       \
    const uchar256 _lo0 = (B0) | (unsigned char)0x80u;                                       \
    const uchar256 _lo1 = (B1) | (unsigned char)0x80u;                                       \
    const uchar256 _hi0 = (B0) >> (unsigned char)4u;                                         \
    const uchar256 _hi1 = (B1) >> (unsigned char)4u;                                         \
    const uchar256 _h0e = _hi0 | (unsigned char)0x80u;                                       \
    const uchar256 _h1e = _hi1 | (unsigned char)0x80u;                                       \
    const uchar256 _sh0 = v_u8_shuffle_b((SH_DG), (IX0), 0, (B0));                           \
    const uchar256 _sh1 = v_u8_shuffle_b((SH_DG), (IX1), 0, (B1));                           \
    const uchar256 _u0  = v_u8_mov_dual_group_all_b(_h0e, 0xFFFFFFFFu, 0, 0, 0, 1,           \
                                                    MkWrA(0, 0, 3, 3), _lo0);                \
    const uchar256 _u1  = v_u8_mov_dual_group_all_b(_lo0, 0xFFFFFFFFu, 2, 3, 0, 0,           \
                                                    MkWrA(3, 3, 0, 0), _h0e);                \
    const uchar256 _u2  = v_u8_mov_dual_group_all_b(_h1e, 0xFFFFFFFFu, 0, 0, 0, 1,           \
                                                    MkWrA(0, 0, 3, 3), _lo1);                \
    const uchar256 _u3  = v_u8_mov_dual_group_all_b(_lo1, 0xFFFFFFFFu, 2, 3, 0, 0,           \
                                                    MkWrA(3, 3, 0, 0), _h1e);                \
    const uchar256 _sh2 = v_u8_shuffle_b((SH_DG), (IX2), 0, _hi0);                           \
    const uchar256 _sh3 = v_u8_shuffle_b((SH_DG), (IX3), 0, _hi1);                           \
    const uchar256 _mt0 = v_u8_shuffle_b((LUT), _u0, 0, _lo0);                               \
    const uchar256 _mt1 = v_u8_shuffle_b((LUT), _u1, 0, _h0e);                               \
    const uchar256 _mt2 = v_u8_shuffle_b((LUT), _u2, 0, _lo1);                               \
    const uchar256 _mt3 = v_u8_shuffle_b((LUT), _u3, 0, _h1e);                               \
    const uchar256 _sg0 = v_u8_shuffle_b((SLUT), _u0, 0, (SLUT));                            \
    const uchar256 _ms0 = v_u8_min_b(v_u8_sub_b(_mt0, _sh0, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _sg1 = v_u8_shuffle_b((SLUT), _u1, 0, _mt0);                              \
    const uchar256 _ms1 = v_u8_min_b(v_u8_sub_b(_mt1, _sh1, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _sg2 = v_u8_shuffle_b((SLUT), _u2, 0, _mt1);                              \
    const uchar256 _ms2 = v_u8_min_b(v_u8_sub_b(_mt2, _sh2, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _sg3 = v_u8_shuffle_b((SLUT), _u3, 0, _mt2);                              \
    const uchar256 _ms3 = v_u8_min_b(v_u8_sub_b(_mt3, _sh3, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _r0  = v_u8_sel_eq_u8_b(_sh0, (unsigned char)0xFFu, (CNAN), _ms0 | _sg0); \
    const uchar256 _r1  = v_u8_sel_eq_u8_b(_sh1, (unsigned char)0xFFu, (CNAN), _ms1 | _sg1); \
    const uchar256 _r2  = v_u8_sel_eq_u8_b(_sh2, (unsigned char)0xFFu, (CNAN), _ms2 | _sg2); \
    const uchar256 _r3  = v_u8_sel_eq_u8_b(_sh3, (unsigned char)0xFFu, (CNAN), _ms3 | _sg3); \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r0, 0); (CO)[0] += 256;                       \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r1, 0); (CO)[0] += 256;                       \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r2, 0); (CO)[0] += 256;                       \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r3, 0); (CO)[0] += 256;                       \
  } while (0)

#define RMW_SWZ_SINGLE_CLAMPED(B_HALF, SH_DG, IX, LUT, SLUT, CNAN, OUT_T, CO)                \
  do {                                                                                       \
    const uchar256 _lo = (B_HALF) | (unsigned char)0x80u;                                    \
    const uchar256 _hi = ((B_HALF) >> (unsigned char)4u) | (unsigned char)0x80u;             \
    const uchar256 _sh = v_u8_shuffle_b((SH_DG), (IX), 0, (B_HALF));                         \
    const uchar256 _u0 = v_u8_mov_dual_group_all_b(_hi, 0xFFFFFFFFu, 0, 0, 0, 1,             \
                                                   MkWrA(0, 0, 3, 3), _lo);                  \
    const uchar256 _mt = v_u8_shuffle_b((LUT), _u0, 0, _lo);                                 \
    const uchar256 _sg = v_u8_shuffle_b((SLUT), _u0, 0, _hi);                                \
    const uchar256 _ms = v_u8_min_b(v_u8_sub_b(_mt, _sh, SW_SAT), (unsigned char)0x77u);     \
    const uchar256 _r  = v_u8_sel_eq_u8_b(_sh, (unsigned char)0xFFu, (CNAN), _ms | _sg);     \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r, 0);                                        \
    (CO)[0] += 256;                                                                          \
  } while (0)

// Unified compact SWZ 0x100 hot unpack for K=5120 (n_tiles=20, w13) and K=2304 (n_tiles=9, w2):
// single RMW_SWZ_QUAD_CLAMPED body, inner-loop next-quad prefetch, 0 VLM spills, 100% bit-exact.
static inline void rmw_unpack_swz_fast(tensor t_w_packed, tensor t_w_scales, tensor t_out_w_sram, tensor t_w_ccode,
                                       int col_beg, int col_end, int e_w, int e_s, int e_c, int is_k20,
                                       uchar256 mag_lut, uchar256 sign_lut, uchar256 c_nan,
                                       uchar256 ix0, uchar256 ix1, uchar256 ix2, uchar256 ix3) {
  const int n_quads  = is_k20 ? 5 : 2;
  const char sc0_cnt = is_k20 ? (char)127 : (char)71;

  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 sc0 = v_u8_ld_tnsr_partial_b((int5){0, n, e_s, 0, 0}, t_w_scales, sc0_cnt, 0, 0);
    const uchar256 sc1 = is_k20 ? v_u8_ld_tnsr_partial_b((int5){128, n, e_s, 0, 0}, t_w_scales, 31, 0, 0) : sc0;
    uchar256 cur_b0 = v_u8_ld_tnsr_b((int5){0,   n, e_w, 0, 0}, t_w_packed, SW_L0CS);
    uchar256 cur_b1 = v_u8_ld_tnsr_b((int5){256, n, e_w, 0, 0}, t_w_packed, SW_L0CS);

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sh0    = rmw_make_shifts(cc_vec, sc0);
    const uchar256 sh1    = is_k20 ? rmw_make_shifts(cc_vec, sc1) : sh0;
    uchar256 sh_cur       = v_u8_mov_dual_group_all_b(sh0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg1 = v_u8_mov_dual_group_all_b(sh0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg2 = is_k20 ? v_u8_mov_dual_group_all_b(sh1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)
                                   : sh_dg1;

    int5 cp = {512, n, e_w, 0, 0};
    int5 co = {0,   n, 0,   0, 0};
    uchar256 b_tail = cur_b0;

    #pragma clang loop unroll(disable)
    for (int q = 0; q < n_quads; ++q) {
      uchar256 nxt_b0 = cur_b0;
      uchar256 nxt_b1 = cur_b1;
      if (q + 1 < n_quads) {
        nxt_b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
        nxt_b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
      } else if (!is_k20) {
        b_tail = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
      }
      RMW_SWZ_QUAD_CLAMPED(cur_b0, cur_b1, sh_cur, ix0, ix1, ix2, ix3, mag_lut, sign_lut, c_nan, t_out_w_sram, co);
      cur_b0 = nxt_b0;
      cur_b1 = nxt_b1;
      if ((q & 1) == 0) {
        sh_cur = v_u8_mov_group_b(sh_cur, 0xFFFFFFFFu, RMW_SWAP_GRP, 0);
      } else {
        sh_cur = (q == 1) ? sh_dg1 : sh_dg2;
      }
    }

    if (!is_k20) {
      RMW_SWZ_SINGLE_CLAMPED(b_tail, sh_dg1, ix0, mag_lut, sign_lut, c_nan, t_out_w_sram, co);
    }
  }
}

// Compact arbitrary-K SWZ 0x100 fallback (only entered when n_tiles != 20 and n_tiles != 9).
static inline void rmw_emit_swz_col_general(tensor t_w_packed, tensor t_w_scales, tensor t_out_w_sram,
                                            int n, int e_w, int e_s, int k_dim,
                                            uchar256 cc_vec, uchar256 mag_lut, uchar256 blk_id) {
  const int n_tiles    = k_dim >> 8;
  const int has_tail64 = ((k_dim & 255) == 64) ? 1 : 0;
  int5 cp = {0, n, e_w, 0, 0};
  int5 cs = {0, n, e_s, 0, 0};
  int5 co = {0, n, 0,   0, 0};
  int tile = 0;
  #pragma clang loop unroll(disable)
  while (tile < n_tiles) {
    const int rem  = n_tiles - tile;
    const int take = (rem >= 8) ? 8 : rem;
    const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, (char)((take << 3) - 1), 0, 0);
    cs[0] += (take << 3);
    const uchar256 sh_all = rmw_make_shifts(cc_vec, raw_sc);
    const uchar256 sh_dg  = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    uchar256 ix = blk_id;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < take; ++s) {
      const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
      cp[0] += 128;
      const uchar256 lo = bh & (unsigned char)0x0Fu;
      const uchar256 hi = bh >> (unsigned char)4u;
      const uchar256 u0 = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
      const uchar256 s0 = v_u8_shuffle_b(sh_dg, ix, 0, sh_dg);
      ix = v_u8_add_b(ix, (unsigned char)8u);
      v_f8_st_tnsr(co, t_out_w_sram, rmw_convert_tile_safe(u0, s0, mag_lut), 0);
      co[0] += 256;
    }
    tile += take;
  }
  if (has_tail64) {
    const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, 1, 0, 0);
    const uchar256 sh_all = rmw_make_shifts(cc_vec, raw_sc);
    const uchar256 sh_dg  = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 u_lin  = v_u8_ld_tnsr_b(cp, t_w_packed, SW_UNPACK | SW_UNPCK_4_TO_8);
    const uchar256 s0     = v_u8_shuffle_b(sh_dg, blk_id, 0, sh_dg);
    v_f8_st_tnsr_partial(co, t_out_w_sram, rmw_convert_tile_safe(u_lin, s0, mag_lut), 63, 0, 0);
  }
}

// ---- Exact block-32 E4M3FN UE8M0 fake-quant + round-to-odd BF16 -> FP8_143 ----

static inline bfloat128 rmw_fq_b32_128(bfloat128 v, uint64 bm) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, RMW_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x04040404u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x02020202u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x01010101u), 0, t);
  a = v_f32_max_b(a, t);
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

static inline bfloat128 rmw_rto_bf16(bfloat128 x, float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -RMW_FP8_MAX), RMW_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -RMW_FP8_MAX), RMW_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Linear post-MME rescale: bf16_rhne((fp32(raw) * col_scale) * row_scale).
static inline float128 rmw_rescale_to_f32(bfloat128 raw, float64 cs0, float64 cs1, float64 rs) {
  const float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const bfloat128 b = convert_float128_to_bfloat128(
      (float128){(f.v1 * cs0) * rs, (f.v2 * cs1) * rs}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR);
}

// 2-way interleaved pure-VPU sigmoid(x) (0 SFU LUTs, max_rel <= 8.86e-8, compact .text).
static inline float128 rmw_sigmoid_pair(float64 x0, float64 x1) {
  const uint64 ab0 = (uint64)x0 & 0x7fffffffu;
  const uint64 ab1 = (uint64)x1 & 0x7fffffffu;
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
  res.v1 = v_f32_sel_grt_u32_b(ab0, 0x7f800000u, x0, r0);
  res.v2 = v_f32_sel_grt_u32_b(ab1, 0x7f800000u, x1, r1);
  return res;
}

// Mode 1: Fused w13 post-MME rescale + SwiGLU + optional Q32 + dynamic per-row FP8_143 quant.
static inline void rmw_run_swiglu(tensor t_meta, tensor t_tok_w, tensor t_cscale_w13,
                                  tensor t_gu_sram, tensor t_xs_tile,
                                  tensor t_act_f8, tensor t_act_scale,
                                  int tid, int sw_slot, int cap, float limit,
                                  int w_in_swiglu, int apply_q32) {
  const int e_raw = rmw_ld_i32_2d(t_meta, 0, sw_slot);
  if (e_raw < 0) return;

  const int inter      = get_dim_size(t_act_f8, 0);
  const int n_ch       = inter >> 7;
  const int has_tail64 = ((inter & 127) == 64) ? 1 : 0;
  if (inter <= 0 || (inter & 63) != 0 || (n_ch + has_tail64) > RMW_VLM_VECS) return;

  const int e_cs    = (get_dim_size(t_cscale_w13, 1) > 1) ? e_raw : 0;
  const int do_clip = (limit > 0.0f);
  const float nlim  = -limit;
  const uint64 bm   = rmw_base_xor_mask();
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;

  #pragma clang loop unroll(disable)
  for (int m = tid; m < cap; m += RMW_N_TPCS) {
    const int tok = rmw_ld_i32_2d(t_meta, 1 + m, sw_slot);
    if (tok < 0) break;

    const float64 xs = (float64)rmw_ld_f32_2d(t_xs_tile, m, 0);
    const float64 rw = w_in_swiglu ? (float64)rmw_ld_f32_2d(t_tok_w, m, sw_slot) : (float64)1.0f;
    bfloat128 vmax_bf = zbf;

    #pragma clang loop unroll(disable)
    for (int ci = 0; ci < n_ch; ++ci) {
      const int c0 = ci << 7;
      const float64 gcs0 = v_f32_ld_tnsr_b((int5){c0,      e_cs, 0, 0, 0}, t_cscale_w13, 0);
      const float64 gcs1 = v_f32_ld_tnsr_b((int5){c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 g = rmw_rescale_to_f32(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t_gu_sram, SW_L0CS), gcs0, gcs1, xs);
      if (do_clip) {
        g.v1 = v_f32_min_b(g.v1, limit);
        g.v2 = v_f32_min_b(g.v2, limit);
      }

      const float128 sg = rmw_sigmoid_pair(g.v1, g.v2);
      const float64 s0  = g.v1 * sg.v1;
      const float64 s1  = g.v2 * sg.v2;

      const float64 ucs0 = v_f32_ld_tnsr_b((int5){inter + c0,      e_cs, 0, 0, 0}, t_cscale_w13, 0);
      const float64 ucs1 = v_f32_ld_tnsr_b((int5){inter + c0 + 64, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 u = rmw_rescale_to_f32(v_bf16_ld_tnsr_b((int5){inter + c0, m, 0, 0, 0}, t_gu_sram, SW_L0CS), ucs0, ucs1, xs);
      if (do_clip) {
        u.v1 = v_f32_max_b(v_f32_min_b(u.v1, limit), nlim);
        u.v2 = v_f32_max_b(v_f32_min_b(u.v2, limit), nlim);
      }

      float128 h = {s0 * u.v1, s1 * u.v2};
      if (w_in_swiglu) {
        h.v1 = rw * h.v1;
        h.v2 = rw * h.v2;
      }

      bfloat128 b = convert_float128_to_bfloat128(h, SW_LINEAR | SW_RHNE);
      if (apply_q32) {
        b = rmw_fq_b32_128(rmw_sanitize_bf16(b), bm);
      }
      b = rmw_sanitize_bf16(b);
      g_rmw_act[ci] = b;
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(b));
    }
    if (has_tail64) {
      const int c0 = n_ch << 7;
      const float64 zf   = (float64)0.0f;
      const float64 gcs0 = v_f32_ld_tnsr_b((int5){c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 g = rmw_rescale_to_f32(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t_gu_sram, SW_L0CS), gcs0, zf, xs);
      if (do_clip) g.v1 = v_f32_min_b(g.v1, limit);
      const float128 sg = rmw_sigmoid_pair(g.v1, zf);
      const float64 s0  = g.v1 * sg.v1;
      const float64 ucs0 = v_f32_ld_tnsr_b((int5){inter + c0, e_cs, 0, 0, 0}, t_cscale_w13, 0);
      float128 u = rmw_rescale_to_f32(v_bf16_ld_tnsr_b((int5){inter + c0, m, 0, 0, 0}, t_gu_sram, SW_L0CS), ucs0, zf, xs);
      if (do_clip) u.v1 = v_f32_max_b(v_f32_min_b(u.v1, limit), nlim);
      float128 h = {w_in_swiglu ? (rw * (s0 * u.v1)) : (s0 * u.v1), zf};
      bfloat128 b = convert_float128_to_bfloat128(h, SW_LINEAR | SW_RHNE);
      if (apply_q32) {
        b = rmw_fq_b32_128(rmw_sanitize_bf16(b), bm);
      }
      b = rmw_sanitize_bf16(b);
      g_rmw_act[n_ch] = b;
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(b));
    }

    const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
    const float64 amax = rmw_sanitize_f32(rmw_all_max(v_f32_max_b(vf.v1, vf.v2), bm));
    const float64 sc   = v_f32_max_b(amax, RMW_AMAX_FLOOR) * RMW_INV_FP8_MAX;
    const float64 isc  = rmw_rcp_pos(sc);
    v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t_act_scale, sc, 0, 0, 0);

    #pragma clang loop unroll(disable)
    for (int ci = 0; ci < n_ch + has_tail64; ++ci) {
      g_rmw_act[ci] = rmw_rto_bf16(g_rmw_act[ci], isc);
    }
    #pragma clang loop unroll(disable)
    for (int ci = 0; ci + 1 < n_ch; ci += 2) {
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){g_rmw_act[ci], g_rmw_act[ci + 1]}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr((int5){ci << 7, m, 0, 0, 0}, t_act_f8, mf, 0);
    }
    if (n_ch & 1) {
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){g_rmw_act[n_ch - 1], zbf}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr_partial((int5){(n_ch - 1) << 7, m, 0, 0, 0}, t_act_f8, mf, 127, 0, 0);
    }
    if (has_tail64) {
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){g_rmw_act[n_ch], zbf}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr_partial((int5){n_ch << 7, m, 0, 0, 0}, t_act_f8, mf, 63, 0, 0);
    }
  }
}

// Column-striped ScatterAdd (zero SLM arrays, zero L1 hazard across distinct tokens in slot).
static inline void rmw_run_scatter(tensor t_meta, tensor t_tok_w, tensor t_cscale_w2,
                                   tensor t_out_sram, tensor t_prev_hs, tensor t_comm_acc,
                                   int tid, int sc_slot, int cap, int w_in_swiglu) {
  const int e_raw = rmw_ld_i32_2d(t_meta, 0, sc_slot);
  if (e_raw < 0) return;

  const int h_dim = get_dim_size(t_comm_acc, 0);
  const int rows  = get_dim_size(t_comm_acc, 1);
  const int n_cb  = h_dim >> 7;
  const int e_cs  = (get_dim_size(t_cscale_w2, 1) > 1) ? e_raw : 0;

  #pragma clang loop unroll(disable)
  for (int cb = tid; cb < n_cb; cb += RMW_N_TPCS) {
    const int c = cb << 7;
    const float64 cs0 = v_f32_ld_tnsr_b((int5){c,      e_cs, 0, 0, 0}, t_cscale_w2, 0);
    const float64 cs1 = v_f32_ld_tnsr_b((int5){c + 64, e_cs, 0, 0, 0}, t_cscale_w2, 0);

    #pragma clang loop unroll(disable)
    for (int m = 0; m < cap; ++m) {
      const int r = rmw_ld_i32_2d(t_meta, 1 + m, sc_slot);
      if ((unsigned int)r >= (unsigned int)rows) break;

      const float64 hs = (float64)rmw_ld_f32_2d(t_prev_hs, m, 0);
      const float64 rw = w_in_swiglu ? (float64)1.0f : (float64)rmw_ld_f32_2d(t_tok_w, m, sc_slot);

      const float64 a0 = v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, t_comm_acc, 0);
      const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t_comm_acc, 0);
      const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t_out_sram, SW_L0CS);
      const float128 y   = rmw_rescale_to_f32(ob, cs0, cs1, hs);

      const float64 n0 = v_f32_mac_b(y.v1, rw, a0, 0);
      const float64 n1 = v_f32_mac_b(y.v2, rw, a1, 0);
      v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, t_comm_acc, n0, 0);
      v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t_comm_acc, n1, 0);
    }
  }
}

// Mode 2: Single-pass Epilogue ScatterAdd + shared_out add + F32->BF16 store to PCIe fast_ar_send_va.
static inline void rmw_run_epilogue(tensor t_meta, tensor t_tok_w, tensor t_sh_col_scale,
                                    tensor t_cscale_w2, tensor t_shared_out, tensor t_sh_row_scale,
                                    tensor t_ar_send, tensor t_out_sram, tensor t_prev_hs,
                                    tensor t_comm_acc, int tid, int sc_slot, int cap, int fin_rows,
                                    int w_in_swiglu, int skip_shared, int sh_rescale, int zero_acc) {
  const int h_dim = get_dim_size(t_comm_acc, 0);
  const int r_max = get_dim_size(t_comm_acc, 1);
  const int rows  = (fin_rows > 0) ? s_i32_min(fin_rows, r_max) : r_max;
  const int n_cb  = h_dim >> 7;
  if (rows <= 0 || rows > 128 || n_cb <= 0) return;

  // 128-byte packed 32-bit SLM map r -> m (0xFF if token r not present in sc_slot); zero VLM, zero L1 hazard!
  unsigned int tok_to_m[32];
  const int n_words = (rows + 3) >> 2;
  #pragma clang loop unroll(disable)
  for (int w = 0; w < n_words; ++w) tok_to_m[w] = 0xFFFFFFFFu;

  int e_sc = -1;
  int has_sc = 0;
  if (sc_slot >= 0) {
    e_sc = rmw_ld_i32_2d(t_meta, 0, sc_slot);
    if (e_sc >= 0) {
      const int cap_c = s_i32_min(cap, 127);
      #pragma clang loop unroll(disable)
      for (int m = 0; m < cap_c; ++m) {
        const int r = rmw_ld_i32_2d(t_meta, 1 + m, sc_slot);
        if ((unsigned int)r >= (unsigned int)rows) break;
        const int wi = r >> 2;
        const int sh = (r & 3) << 3;
        tok_to_m[wi] = (tok_to_m[wi] & ~(0xFFu << sh)) | ((unsigned int)m << sh);
        has_sc = 1;
      }
    }
  }

  const int e_cs = (has_sc && get_dim_size(t_cscale_w2, 1) > 1) ? e_sc : 0;
  const float64 vz = 0.0f;

  #pragma clang loop unroll(disable)
  for (int cb = tid; cb < n_cb; cb += RMW_N_TPCS) {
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
        const int m        = m_raw;
        const float64 hs   = (float64)rmw_ld_f32_2d(t_prev_hs, m, 0);
        const float64 rw   = w_in_swiglu ? (float64)1.0f : (float64)rmw_ld_f32_2d(t_tok_w, m, sc_slot);
        const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t_out_sram, SW_L0CS);
        const float128 y   = rmw_rescale_to_f32(ob, cs0, cs1, hs);
        a0 = v_f32_mac_b(y.v1, rw, a0, 0);
        a1 = v_f32_mac_b(y.v2, rw, a1, 0);
      }

      if (!skip_shared) {
        const bfloat128 sb = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_shared_out, SW_L0CS);
        const float128 sf  = convert_bfloat128_to_float128(sb, SW_LINEAR);
        if (sh_rescale) {
          const float64 srs = (float64)rmw_ld_f32_2d(t_sh_row_scale, r, 0);
          a0 = a0 + (sf.v1 * sh_cs0) * srs;
          a1 = a1 + (sf.v2 * sh_cs1) * srs;
        } else {
          a0 = a0 + sf.v1;
          a1 = a1 + sf.v2;
        }
      }

      v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t_ar_send,
                     convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE), 0);

      if (zero_acc) {
        v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, t_comm_acc, vz, 0);
        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t_comm_acc, vz, 0);
      }
    }
  }
}

void main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_out_w_sram,
          tensor t_meta, tensor t_tok_w, tensor t_cscale_w13, tensor t_cscale_w2,
          tensor t_gu_sram, tensor t_xs_tile, tensor t_act_f8, tensor t_act_scale,
          tensor t_out_sram, tensor t_prev_hs, tensor t_comm_acc,
          int mode, int sw_slot, int sc_slot, int exp_slot, int cap_rows,
          float limit, int flags) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int tid_end = s_i32_min(end[0], RMW_N_TPCS);
  if (beg[0] >= tid_end) return;

  const int cap        = cap_rows & 0xFFFF;
  const int fin_rows   = (cap_rows >> 16) & 0xFFFF;
  const int do_gather  = flags & 1;
  const int direct_exp = (flags >> 1) & 1;
  const int w_in_sw    = (flags >> 2) & 1;
  const int apply_q32  = (flags >> 3) & 1;
  const int skip_sh    = (flags >> 4) & 1;
  const int sh_rescale = (flags >> 5) & 1;
  const int zero_acc   = (flags >> 6) & 1;

  #pragma clang loop unroll(disable)
  for (int tid = beg[0]; tid < tid_end; ++tid) {
    if (mode == 2) {
      rmw_run_epilogue(t_meta, t_tok_w, t_cscale_w13, t_cscale_w2,
                       t_gu_sram, t_xs_tile, t_act_f8, t_out_sram, t_prev_hs, t_comm_acc,
                       tid, sc_slot, cap, fin_rows, w_in_sw, skip_sh, sh_rescale, zero_acc);
      continue;
    }

    if (mode == 1 && sw_slot >= 0 && cap > 0) {
      rmw_run_swiglu(t_meta, t_tok_w, t_cscale_w13, t_gu_sram, t_xs_tile, t_act_f8, t_act_scale,
                     tid, sw_slot, cap, limit, w_in_sw, apply_q32);
    }

    if (sc_slot >= 0 && cap > 0) {
      rmw_run_scatter(t_meta, t_tok_w, t_cscale_w2, t_out_sram, t_prev_hs, t_comm_acc,
                      tid, sc_slot, cap, w_in_sw);
    }

    if (exp_slot < 0) continue;

    const int e_raw = direct_exp ? exp_slot : rmw_ld_i32_2d(t_meta, 0, exp_slot);
    if (e_raw < 0) continue;

    if (mode == 0 && do_gather && cap > 0) {
      const int h_dim = get_dim_size(t_act_f8, 0);
      const int rows  = get_dim_size(t_gu_sram, 1);
      #pragma clang loop unroll(disable)
      for (int m = tid; m < cap; m += RMW_N_TPCS) {
        const int r = rmw_ld_i32_2d(t_meta, 1 + m, exp_slot);
        if ((unsigned int)r >= (unsigned int)rows) break;
        const float64 xs = (float64)rmw_ld_f32_2d(t_xs_tile, r, 0);
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t_act_scale, xs, 0, 0, 0);
        #pragma clang loop unroll(disable)
        for (int c = 0; c < h_dim; c += 256) {
          const minifloat256 v = v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_gu_sram, SW_L0CS);
          v_f8_st_tnsr((int5){c, m, 0, 0, 0}, t_act_f8, v, 0);
        }
      }
    }

    const int n_cols  = get_dim_size(t_out_w_sram, 1);
    const int k_dim   = get_dim_size(t_out_w_sram, 0);
    const int n_tiles = k_dim >> 8;
    const int col_beg = rmw_div24(tid * n_cols);
    const int col_end = rmw_div24((tid + 1) * n_cols);
    if (col_beg >= col_end || n_tiles <= 0) continue;

    const int e_w = (get_dim_size(t_w_packed, 2) > 1) ? e_raw : 0;
    const int e_s = (get_dim_size(t_w_scales, 2) > 1) ? e_raw : 0;
    const int e_c = (get_dim_size(t_w_ccode,  1) > 1) ? e_raw : 0;

    const uchar256 lid      = read_lane_id_1b_b();
    const uchar256 mag_lut  = rmw_build_top_mag_lut(lid);
    const uchar256 sign_lut = rmw_build_sign_lut(lid);
    const uchar256 c_nan    = (uchar256)(unsigned char)0x7Fu;
    const uchar256 blk_id   = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
    const uchar256 ix0      = blk_id;
    const uchar256 ix1      = v_u8_add_b(ix0, (unsigned char)8u);
    const uchar256 ix2      = v_u8_add_b(ix1, (unsigned char)8u);
    const uchar256 ix3      = v_u8_add_b(ix2, (unsigned char)8u);

    if ((k_dim & 255) == 0 && (n_tiles == 20 || n_tiles == 9)) {
      rmw_unpack_swz_fast(t_w_packed, t_w_scales, t_out_w_sram, t_w_ccode,
                          col_beg, col_end, e_w, e_s, e_c, (n_tiles == 20) ? 1 : 0,
                          mag_lut, sign_lut, c_nan, ix0, ix1, ix2, ix3);
    } else if ((k_dim & 63) == 0) {
      #pragma clang loop unroll(disable)
      for (int n = col_beg; n < col_end; ++n) {
        const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
        rmw_emit_swz_col_general(t_w_packed, t_w_scales, t_out_w_sram,
                                 n, e_w, e_s, k_dim, (uchar256)cc_b, mag_lut, blk_id);
      }
    }
  }
}
