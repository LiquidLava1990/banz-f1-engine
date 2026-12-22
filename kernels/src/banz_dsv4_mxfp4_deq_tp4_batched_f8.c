// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Dynamic-Batch 24-TPC K-Fastest SWZ-0x100 MXFP4 -> FP8_143 SRAM Dequantizer
// (`banz_dsv4_mxfp4_deq_tp4_batched_f8.c`).
//
// Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill (< 32 KiB .text,
// 0 B static VLM -> small_vlm = 1 safe):
//   - Dequantizes up to B active experts from `t_exp_meta[slot_base .. slot_base + B - 1, 0]`
//     into a K-fastest linear FP8_143 SRAM ping-pong bank:
//       * W13 (`B <= 4`): `K=5120, N=1152` -> `22.5 MiB` SRAM bank (`4 x 5.625 MiB`)
//       * W2  (`B <= 8`): `K=576` (2 SWZ tiles + 64 linear tail), `N=5120` -> `22.5 MiB` SRAM bank
//         (`8 x 2.8125 MiB`)
//   - Instant early exit (~0.3 us) when `n_valid == 0` (no active experts in this stage).
//   - Dynamically load-balances `(n_valid * (N / 4))` 4-column cacheline-aligned blocks across all
//     24 TPCs: 4 columns of K=576 occupy exactly 2,304 B = 9 x 256 B cache lines, guaranteeing 100%
//     256B-cacheline-disjoint stores across all 24 TPCs for BOTH K=5120 and K=576!
//   - Bit-exact with `banz_dsv4_dec_rmw_2op_f8.c` and `banz_dsv4_mxfp4_unpack_sram_f8_pc.c` across
//     all `c_code in [0..254]` and OCP MX `bs == 255 -> 0x7F` NaN preservation.
//
// Tensor Bindings (5 tensors, dim 0 fastest):
//   0  t_w_packed  U8      [K/2,  N, E_all]  W13: [2560, 1152, E] | W2: [288, 5120, E] (SWZ-0x100 + linear tail64)
//   1  t_w_scales  U8      [K/32, N, E_all]  W13: [160,  1152, E] | W2: [18,  5120, E] (UE8M0 block-32 scales)
//   2  t_w_ccode   U8      [N, E_all]        W13: [1152, E]       | W2: [5120, E]      (PoT per-channel c_code)
//   3  t_exp_meta  I32     [E_meta, (2)]     row 0: expert index `e >= 0`, or `< 0` if inactive
//   4  t_out_sram  FP8/U8  [K, N, B]         W13: [5120, 1152, 4] | W2: [576, 5120, 8] (linear FP8_143 SRAM bank)
//
// Scalar SRFs (2):
//   SRF 0 (slot_base): int  starting slot index into `t_exp_meta` (0, 4, 8, ... W13; 0, 8, 16, ... W2)
//   SRF 1 (batch_B):   int  batch size B (4 for W13, 8 for W2; clamped to [1..min(8, dim2(t_out_sram))])
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.

#include "tpc_math_safe.h"

#define DEQ_N_TPCS 24
#define DEQ_MAX_B  8
#define DEQ_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// Exact floor(x / 24) for all x in [0, 262143] (0 libcalls, 0 .rodata).
static inline int deq_div24(int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

static inline uchar256 deq_build_top_mag_lut(uchar256 lid) {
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

static inline uchar256 deq_build_sign_lut(uchar256 lid) {
  return v_u8_sel_eq_u8_b(lid & (unsigned char)8u, (unsigned char)0u,
                          (unsigned char)0u, (unsigned char)0x80u);
}

static inline uchar256 deq_make_shifts(uchar256 cc_vec, uchar256 raw_sc) {
  const uchar256 diff    = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 d_clamp = v_u8_min_b(diff, (unsigned char)16u);
  const uchar256 sh      = d_clamp << (unsigned char)3u;
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (unsigned char)0xFFu, sh);
}

static inline minifloat256 deq_convert_tile_safe(uchar256 u, uchar256 sh, uchar256 mag_lut) {
  const uchar256 mt = v_u8_shuffle_b(mag_lut, u | (unsigned char)0x80u, 0, mag_lut);
  const uchar256 ms = v_u8_sub_b(mt, sh, SW_SAT);
  const uchar256 ok = v_u8_min_b(ms, (unsigned char)0x77u);
  const uchar256 sg = v_u8_sel_grt_u8_b(u, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  return (minifloat256)v_u8_sel_eq_u8_b(sh, (unsigned char)0xFFu, (unsigned char)0x7Fu, ok | sg);
}

// Lockstep 4-tile (1,024-weight) SWZ-0x100 unpack (0 VLM spills, bit-exact for all c_code & NaN).
#define DEQ_SWZ_QUAD_CLAMPED(B0, B1, SH_DG, IX0, IX1, IX2, IX3, LUT, SLUT, CNAN, OUT_T, CO) \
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

// Lockstep 2-tile (512-weight) SWZ-0x100 unpack for K=576 W2 fast path.
#define DEQ_SWZ_PAIR_CLAMPED(B_RAW, SH_DG, IX0, IX1, LUT, SLUT, CNAN, OUT_T, CO)             \
  do {                                                                                       \
    const uchar256 _lo  = (B_RAW) | (unsigned char)0x80u;                                    \
    const uchar256 _hi  = (B_RAW) >> (unsigned char)4u;                                      \
    const uchar256 _he  = _hi | (unsigned char)0x80u;                                        \
    const uchar256 _sh0 = v_u8_shuffle_b((SH_DG), (IX0), 0, (B_RAW));                        \
    const uchar256 _sh1 = v_u8_shuffle_b((SH_DG), (IX1), 0, _hi);                            \
    const uchar256 _u0  = v_u8_mov_dual_group_all_b(_he, 0xFFFFFFFFu, 0, 0, 0, 1,            \
                                                    MkWrA(0, 0, 3, 3), _lo);                 \
    const uchar256 _u1  = v_u8_mov_dual_group_all_b(_lo, 0xFFFFFFFFu, 2, 3, 0, 0,            \
                                                    MkWrA(3, 3, 0, 0), _he);                 \
    const uchar256 _mt0 = v_u8_shuffle_b((LUT), _u0, 0, _lo);                                \
    const uchar256 _mt1 = v_u8_shuffle_b((LUT), _u1, 0, _he);                                \
    const uchar256 _sg0 = v_u8_shuffle_b((SLUT), _u0, 0, (SLUT));                            \
    const uchar256 _ms0 = v_u8_min_b(v_u8_sub_b(_mt0, _sh0, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _sg1 = v_u8_shuffle_b((SLUT), _u1, 0, _mt0);                              \
    const uchar256 _ms1 = v_u8_min_b(v_u8_sub_b(_mt1, _sh1, SW_SAT), (unsigned char)0x77u);  \
    const uchar256 _r0  = v_u8_sel_eq_u8_b(_sh0, (unsigned char)0xFFu, (CNAN), _ms0 | _sg0); \
    const uchar256 _r1  = v_u8_sel_eq_u8_b(_sh1, (unsigned char)0xFFu, (CNAN), _ms1 | _sg1); \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r0, 0); (CO)[0] += 256;                       \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)_r1, 0); (CO)[0] += 256;                       \
  } while (0)

// Hot path for W13 (`K=5120`, 20 SWZ-0x100 tiles, 256B-aligned K=2560 packed rows -> SW_L0CS safe).
static inline void deq_unpack_swz_k5120(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                        tensor t_out_sram, int col_beg, int col_end,
                                        int e_w, int e_s, int e_c, int side,
                                        uchar256 mag_lut, uchar256 sign_lut, uchar256 c_nan,
                                        uchar256 ix0, uchar256 ix1, uchar256 ix2, uchar256 ix3) {
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 sc0 = v_u8_ld_tnsr_partial_b((int5){0,   n, e_s, 0, 0}, t_w_scales, 127, 0, 0);
    const uchar256 sc1 = v_u8_ld_tnsr_partial_b((int5){128, n, e_s, 0, 0}, t_w_scales, 31,  0, 0);
    uchar256 cur_b0 = v_u8_ld_tnsr_b((int5){0,   n, e_w, 0, 0}, t_w_packed, SW_L0CS);
    uchar256 cur_b1 = v_u8_ld_tnsr_b((int5){256, n, e_w, 0, 0}, t_w_packed, SW_L0CS);

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sh0    = deq_make_shifts(cc_vec, sc0);
    const uchar256 sh1    = deq_make_shifts(cc_vec, sc1);
    uchar256 sh_cur       = v_u8_mov_dual_group_all_b(sh0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg1 = v_u8_mov_dual_group_all_b(sh0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sh_dg2 = v_u8_mov_dual_group_all_b(sh1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    int5 cp = {512, n, e_w,  0, 0};
    int5 co = {0,   n, side, 0, 0};

    #pragma clang loop unroll(disable)
    for (int q = 0; q < 5; ++q) {
      uchar256 nxt_b0 = cur_b0;
      uchar256 nxt_b1 = cur_b1;
      if (q < 4) {
        nxt_b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
        nxt_b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
      }
      DEQ_SWZ_QUAD_CLAMPED(cur_b0, cur_b1, sh_cur, ix0, ix1, ix2, ix3,
                           mag_lut, sign_lut, c_nan, t_out_sram, co);
      cur_b0 = nxt_b0;
      cur_b1 = nxt_b1;
      if ((q & 1) == 0) {
        sh_cur = v_u8_mov_group_b(sh_cur, 0xFFFFFFFFu, DEQ_SWAP_GRP, 0);
      } else {
        sh_cur = (q == 1) ? sh_dg1 : sh_dg2;
      }
    }
  }
}

// Hot path for W2 (`K=576`, 2 SWZ-0x100 tiles + 64-weight linear tail, 18 scale bytes/col).
// Note: `w_packed` dim0 = 288 B (not 256B-aligned per col), so all loads stay L0-cached (no SW_L0CS)
// to coalesce adjacent columns across 256B HBM cache lines with zero amplification.
static inline void deq_unpack_swz_k576(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                       tensor t_out_sram, int col_beg, int col_end,
                                       int e_w, int e_s, int e_c, int side,
                                       uchar256 mag_lut, uchar256 sign_lut, uchar256 c_nan,
                                       uchar256 ix0, uchar256 ix1, uchar256 ix2) {
  unsigned char cc_b = s_u8_ld_g(gen_addr((int5){col_beg, e_c, 0, 0, 0}, t_w_ccode));
  uchar256 sc0       = v_u8_ld_tnsr_partial_b((int5){0, col_beg, e_s, 0, 0}, t_w_scales, 17, 0, 0);
  uchar256 b_pair    = v_u8_ld_tnsr_b((int5){0, col_beg, e_w, 0, 0}, t_w_packed, 0);
  uchar256 u_tail    = v_u8_ld_tnsr_b((int5){256, col_beg, e_w, 0, 0}, t_w_packed,
                                      SW_UNPACK | SW_UNPCK_4_TO_8);

  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int n_next = s_i32_min(n + 1, col_end - 1);
    const uchar256 sh_all = deq_make_shifts((uchar256)cc_b, sc0);
    const uchar256 sh_dg0 = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    const unsigned char nxt_cc = s_u8_ld_g(gen_addr((int5){n_next, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 nxt_sc      = v_u8_ld_tnsr_partial_b((int5){0, n_next, e_s, 0, 0}, t_w_scales, 17, 0, 0);
    const uchar256 nxt_bp      = v_u8_ld_tnsr_b((int5){0, n_next, e_w, 0, 0}, t_w_packed, 0);
    const uchar256 nxt_ut      = v_u8_ld_tnsr_b((int5){256, n_next, e_w, 0, 0}, t_w_packed,
                                                SW_UNPACK | SW_UNPCK_4_TO_8);

    int5 co = {0, n, side, 0, 0};
    DEQ_SWZ_PAIR_CLAMPED(b_pair, sh_dg0, ix0, ix1, mag_lut, sign_lut, c_nan, t_out_sram, co);

    const uchar256 sh_tail = v_u8_shuffle_b(sh_dg0, ix2, 0, sh_dg0);
    v_f8_st_tnsr_partial(co, t_out_sram, deq_convert_tile_safe(u_tail, sh_tail, mag_lut), 63, 0, 0);

    cc_b   = nxt_cc;
    sc0    = nxt_sc;
    b_pair = nxt_bp;
    u_tail = nxt_ut;
  }
}

// Compact arbitrary-K (multiple of 64) fallback for non-5120 / non-576 test or EP4 shapes.
static inline void deq_unpack_swz_general(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                          tensor t_out_sram, int col_beg, int col_end,
                                          int e_w, int e_s, int e_c, int side, int k_dim,
                                          uchar256 mag_lut, uchar256 blk_id) {
  const int n_tiles    = k_dim >> 8;
  const int has_tail64 = ((k_dim & 255) == 64) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 cc_vec = (uchar256)cc_b;
    int5 cp = {0, n, e_w,  0, 0};
    int5 cs = {0, n, e_s,  0, 0};
    int5 co = {0, n, side, 0, 0};
    int tile = 0;
    #pragma clang loop unroll(disable)
    while (tile < n_tiles) {
      const int rem  = n_tiles - tile;
      const int take = (rem >= 8) ? 8 : rem;
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, (char)((take << 3) - 1), 0, 0);
      cs[0] += (take << 3);
      const uchar256 sh_all = deq_make_shifts(cc_vec, raw_sc);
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
        v_f8_st_tnsr(co, t_out_sram, deq_convert_tile_safe(u0, s0, mag_lut), 0);
        co[0] += 256;
      }
      tile += take;
    }
    if (has_tail64) {
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, 1, 0, 0);
      const uchar256 sh_all = deq_make_shifts(cc_vec, raw_sc);
      const uchar256 sh_dg  = v_u8_mov_dual_group_all_b(sh_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const uchar256 u_lin  = v_u8_ld_tnsr_b(cp, t_w_packed, SW_UNPACK | SW_UNPCK_4_TO_8);
      const uchar256 s0     = v_u8_shuffle_b(sh_dg, blk_id, 0, sh_dg);
      v_f8_st_tnsr_partial(co, t_out_sram, deq_convert_tile_safe(u_lin, s0, mag_lut), 63, 0, 0);
    }
  }
}

void main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_exp_meta,
          tensor t_out_sram, int slot_base, int batch_B) {
  const int meta_lim = get_dim_size(t_exp_meta, 0);
  const int out_b    = get_dim_size(t_out_sram, 2);
  int B = (batch_B > DEQ_MAX_B) ? DEQ_MAX_B : ((batch_B < 1) ? 1 : batch_B);
  if (out_b > 0 && B > out_b) B = out_b;

  int e_tab[DEQ_MAX_B];
  int s_tab[DEQ_MAX_B];
  int n_valid = 0;
  #pragma clang loop unroll(disable)
  for (int b = 0; b < B; ++b) {
    const int idx = slot_base + b;
    if (idx < 0 || idx >= meta_lim) break;
    const int e = s_i32_ld_g(gen_addr((int5){idx, 0, 0, 0, 0}, t_exp_meta));
    if (e >= 0) {
      e_tab[n_valid] = e;
      s_tab[n_valid] = b;
      ++n_valid;
    }
  }
  if (n_valid == 0) return;

  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], DEQ_N_TPCS);
  if (st[0] >= tid_end) return;

  const int k_dim  = get_dim_size(t_out_sram, 0);
  const int n_cols = get_dim_size(t_out_sram, 1);
  if (k_dim <= 0 || (k_dim & 63) != 0 || n_cols <= 0) return;

  // Partition in 4-column blocks (4 * 576 B = 2,304 B = 9 * 256 B -> 100% cacheline-disjoint
  // across all 24 TPCs for both K=576 and K=5120!). Fall back to 1-col only if n_cols % 4 != 0.
  const int blk_shift  = ((n_cols & 3) == 0) ? 2 : 0;
  const int n_blks     = n_cols >> blk_shift;
  const int total_blks = n_valid * n_blks;
  if (total_blks <= 0) return;

  const int multi_ew = (get_dim_size(t_w_packed, 2) > 1) ? 1 : 0;
  const int multi_es = (get_dim_size(t_w_scales, 2) > 1) ? 1 : 0;
  const int multi_ec = (get_dim_size(t_w_ccode,  1) > 1) ? 1 : 0;

  const uchar256 lid      = read_lane_id_1b_b();
  const uchar256 mag_lut  = deq_build_top_mag_lut(lid);
  const uchar256 sign_lut = deq_build_sign_lut(lid);
  const uchar256 c_nan    = (uchar256)(unsigned char)0x7Fu;
  const uchar256 blk_id   = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ix0      = blk_id;
  const uchar256 ix1      = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2      = v_u8_add_b(ix1, (unsigned char)8u);
  const uchar256 ix3      = v_u8_add_b(ix2, (unsigned char)8u);

  const int is_k5120 = (k_dim == 5120) ? 1 : 0;
  const int is_k576  = (k_dim == 576)  ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    const int u_beg = deq_div24(tid * total_blks);
    const int u_end = (tid + 1 == DEQ_N_TPCS) ? total_blks : deq_div24((tid + 1) * total_blks);
    if (u_beg >= u_end) continue;

    // Locate starting (vi, blk) without software division.
    int vi  = 0;
    int blk = u_beg;
    #pragma clang loop unroll(disable)
    while (blk >= n_blks) {
      blk -= n_blks;
      ++vi;
    }

    int rem = u_end - u_beg;
    #pragma clang loop unroll(disable)
    while (rem > 0 && vi < n_valid) {
      const int avail   = n_blks - blk;
      const int take    = (rem < avail) ? rem : avail;
      const int col_beg = blk << blk_shift;
      const int col_end = (blk + take) << blk_shift;
      const int e_raw   = e_tab[vi];
      const int side    = s_tab[vi];
      const int e_w     = multi_ew ? e_raw : 0;
      const int e_s     = multi_es ? e_raw : 0;
      const int e_c     = multi_ec ? e_raw : 0;

      if (is_k5120) {
        deq_unpack_swz_k5120(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                             col_beg, col_end, e_w, e_s, e_c, side,
                             mag_lut, sign_lut, c_nan, ix0, ix1, ix2, ix3);
      } else if (is_k576) {
        deq_unpack_swz_k576(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                            col_beg, col_end, e_w, e_s, e_c, side,
                            mag_lut, sign_lut, c_nan, ix0, ix1, ix2);
      } else {
        deq_unpack_swz_general(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                               col_beg, col_end, e_w, e_s, e_c, side, k_dim,
                               mag_lut, blk_id);
      }

      rem -= take;
      blk  = 0;
      ++vi;
    }
  }
}
