// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 5-VPU-Op Linear Dynamic-Batch 24-TPC K-Fastest 4D-Strided MXFP4 -> FP8_143
// SRAM Dequantizer for DeepSeek V4.1 EP4 Ping-Pong (`banz_dsv4_mxfp4_deq_ep4_fast_f8.c`).
//
// Exact drop-in ABI companion to `banz_dsv4_mxfp4_deq_ep4_batched_f8.c` for native linear `.bnzw`
// MXFP4 weights (`BANZ_DSV41_A2_SRAM_UNPACK=1`):
//   - Cuts VPU unpack cost from 9.5 ops / 256 B (`deq_ep4_batched_f8`) to 5.0 ops / 256 B
//     via hardware `SW_UNPACK | SW_UNPCK_4_TO_8` + signed E2M1 LUT + native `mul.f8_143 acc_fp32`
//     + `convert.f32->f8_143 rhne clip_fp`.
//   - Zero boot weight repack, 0 extra HBM, 0 activation permutation.
//   - Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill, 0 B static VLM
//     (`small_vlm = 1` safe), < 20 KiB .text.
//
// Tensor Bindings (5 tensors, dim 0 fastest — identical to `banz_dsv4_mxfp4_deq_ep4_batched_f8.c`):
//   0  t_w_packed  U8      [K/2,  N_part, n_parts, E_local]  W13: [2560, 2304, 2, 96] | W2: [1152, 5120, 1, 96]
//   1  t_w_scales  U8      [K/32, N_part, n_parts, E_local]  W13: [160,  2304, 2, 96] | W2: [72,   5120, 1, 96]
//   2  t_w_ccode   U8      [N_total, E_local]                W13: [4608, 96]          | W2: [5120, 96]
//   3  t_exp_meta  I32     [E_meta, (2)]                     row 0: local expert index `e >= 0`, or `< 0`
//   4  t_out_sram  FP8/U8  [K, N_total, B]                   W13: [5120, 4608, 1]     | W2: [2304, 5120, 2]
//
// Scalar SRFs (2):
//   SRF 0 (slot_base): int  starting slot index into `t_exp_meta`
//   SRF 1 (batch_B):   int  batch size B (1 for W13, 2 for W2; clamped to [1..min(8, dim2(t_out_sram))])
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.

#include "banz_dsv4_f8_unpack_fast.h"

#define EP4F_N_TPCS 24
#define EP4F_MAX_B  8

// Exact floor(x / 24) for all x in [0, 262143] (0 libcalls, 0 .rodata).
static inline int ep4f_div24(const int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

// Hot path for W13 (`K=5120`, 20 linear 128B tiles = 5 pipelined quads, 160 scale bytes/col).
static inline void ep4f_unpack_lin_k5120(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                         tensor t_out_sram, const int col_beg, const int col_end,
                                         const int n_part_cols, const int n_parts,
                                         const int e_w, const int e_s, const int e_c, const int side,
                                         const uchar256 lut,
                                         const uchar256 ix0, const uchar256 ix1,
                                         const uchar256 ix2, const uchar256 ix3) {
  uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int part = (n_parts > 1 && n >= n_part_cols) ? 1 : 0;
    const int cn   = part ? (n - n_part_cols) : n;

    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 raw_sc0 = v_u8_ld_tnsr_partial_b((int5){0,   cn, part, e_s, 0}, t_w_scales, 127, 0, 0);
    const uchar256 raw_sc1 = v_u8_ld_tnsr_partial_b((int5){128, cn, part, e_s, 0}, t_w_scales, 31,  0, 0);

    int5 cp = {0, cn, part, e_w, 0};
    uchar256 u0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sc0    = f8u_make_pot_scales(cc_vec, raw_sc0);
    const uchar256 sc1    = f8u_make_pot_scales(cc_vec, raw_sc1);
    const uchar256 sc_q0  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q1  = v_u8_mov_group_b(sc_q0, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_q2  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q3  = v_u8_mov_group_b(sc_q2, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_q4  = v_u8_mov_dual_group_all_b(sc1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    int5 co = {0, n, side, 0, 0};

    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q0, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q1, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q2, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q3, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q4, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);
  }
}

// Hot path for W2 (`K=2304`, 9 linear 128B tiles = 2 pipelined quads + 1 tile, 72 scale bytes/col).
static inline void ep4f_unpack_lin_k2304(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                         tensor t_out_sram, const int col_beg, const int col_end,
                                         const int n_part_cols, const int n_parts,
                                         const int e_w, const int e_s, const int e_c, const int side,
                                         const uchar256 lut,
                                         const uchar256 ix0, const uchar256 ix1,
                                         const uchar256 ix2, const uchar256 ix3) {
  uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int part = (n_parts > 1 && n >= n_part_cols) ? 1 : 0;
    const int cn   = part ? (n - n_part_cols) : n;

    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 raw_sc0 = v_u8_ld_tnsr_partial_b((int5){0,  cn, part, e_s, 0}, t_w_scales, 63, 0, 0);
    const uchar256 raw_sc1 = v_u8_ld_tnsr_partial_b((int5){64, cn, part, e_s, 0}, t_w_scales, 7,  0, 0);

    int5 cp = {0, cn, part, e_w, 0};
    const uchar256 u0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u1 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u2 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u3 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sc0    = f8u_make_pot_scales(cc_vec, raw_sc0);
    const uchar256 sc1    = f8u_make_pot_scales(cc_vec, raw_sc1);
    const uchar256 sc_q0  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q1  = v_u8_mov_group_b(sc_q0, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_t8  = v_u8_mov_dual_group_all_b(sc1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    int5 co = {0, n, side, 0, 0};

    const uchar256 u4 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u5 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u6 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u7 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4); cp[0] += 128;
    F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q0, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);

    const uchar256 u8 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4);
    F8U_LIN_QUAD_5OP_D(u4, u5, u6, u7, sc_q1, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, t_out_sram, co);

    const uchar256 s8 = v_u8_shuffle_b(sc_t8, ix0, 0, d0);
    d0 = (uchar256)f8u_convert_tile(u8, s8, lut);
    v_f8_st_tnsr(co, t_out_sram, (minifloat256)d0, 0);
  }
}

// General arbitrary-K (multiple of 64) 4D-strided linear fallback.
static inline void ep4f_unpack_lin_general(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                           tensor t_out_sram, const int col_beg, const int col_end,
                                           const int n_part_cols, const int n_parts,
                                           const int e_w, const int e_s, const int e_c, const int side,
                                           const int k_dim, const uchar256 lut, const uchar256 blk_id) {
  const int n_tiles    = k_dim >> 8;
  const int has_tail64 = ((k_dim & 255) == 64) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int part = (n_parts > 1 && n >= n_part_cols) ? 1 : 0;
    const int cn   = part ? (n - n_part_cols) : n;

    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 cc_vec = (uchar256)cc_b;
    int5 cp = {0, cn, part, e_w, 0};
    int5 cs = {0, cn, part, e_s, 0};
    int5 co = {0, n,  side, 0,   0};
    int tile = 0;
    #pragma clang loop unroll(disable)
    while (tile < n_tiles) {
      const int rem  = n_tiles - tile;
      const int take = (rem >= 8) ? 8 : rem;
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, (char)((take << 3) - 1), 0, 0);
      cs[0] += (take << 3);
      const uchar256 sc_all = f8u_make_pot_scales(cc_vec, raw_sc);
      const uchar256 sc_dg  = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      uchar256 ix = blk_id;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < take; ++s) {
        const uchar256 u0 = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4);
        cp[0] += 128;
        const uchar256 s0 = v_u8_shuffle_b(sc_dg, ix, 0, sc_dg);
        ix = v_u8_add_b(ix, (unsigned char)8u);
        v_f8_st_tnsr(co, t_out_sram, f8u_convert_tile(u0, s0, lut), 0);
        co[0] += 256;
      }
      tile += take;
    }
    if (has_tail64) {
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, 1, 0, 0);
      const uchar256 sc_all = f8u_make_pot_scales(cc_vec, raw_sc);
      const uchar256 sc_dg  = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const uchar256 u_lin  = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4);
      const uchar256 s0     = v_u8_shuffle_b(sc_dg, blk_id, 0, sc_dg);
      v_f8_st_tnsr_partial(co, t_out_sram, f8u_convert_tile(u_lin, s0, lut), 63, 0, 0);
    }
  }
}

void main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_exp_meta,
          tensor t_out_sram, int slot_base, int batch_B) {
  const int meta_lim = get_dim_size(t_exp_meta, 0);
  const int out_b    = get_dim_size(t_out_sram, 2);
  int B = (batch_B > EP4F_MAX_B) ? EP4F_MAX_B : ((batch_B < 1) ? 1 : batch_B);
  if (out_b > 0 && B > out_b) B = out_b;

  int e_tab[EP4F_MAX_B];
  int s_tab[EP4F_MAX_B];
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
  const int tid_end = s_i32_min(en[0], EP4F_N_TPCS);
  if (st[0] >= tid_end) return;

  const int k_dim       = get_dim_size(t_out_sram, 0);
  const int n_cols      = get_dim_size(t_out_sram, 1);
  const int n_part_cols = get_dim_size(t_w_packed, 1);
  const int n_parts     = get_dim_size(t_w_packed, 2);
  if (k_dim <= 0 || (k_dim & 63) != 0 || n_cols <= 0 || n_part_cols <= 0) return;

  const int blk_shift  = ((n_cols & 3) == 0) ? 2 : 0;
  const int n_blks     = n_cols >> blk_shift;
  const int total_blks = n_valid * n_blks;
  if (total_blks <= 0) return;

  const int multi_ew = (get_dim_size(t_w_packed, 3) > 1) ? 1 : 0;
  const int multi_es = (get_dim_size(t_w_scales, 3) > 1) ? 1 : 0;
  const int multi_ec = (get_dim_size(t_w_ccode,  1) > 1) ? 1 : 0;

  const uchar256 lid    = read_lane_id_1b_b();
  const uchar256 lut    = f8u_build_signed_e2m1_lut(lid);
  const uchar256 blk_id = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ix0    = blk_id;
  const uchar256 ix1    = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2    = v_u8_add_b(ix1, (unsigned char)8u);
  const uchar256 ix3    = v_u8_add_b(ix2, (unsigned char)8u);

  const int is_k5120 = (k_dim == 5120) ? 1 : 0;
  const int is_k2304 = (k_dim == 2304) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    const int u_beg = ep4f_div24(tid * total_blks);
    const int u_end = (tid + 1 == EP4F_N_TPCS) ? total_blks : ep4f_div24((tid + 1) * total_blks);
    if (u_beg >= u_end) continue;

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
        ep4f_unpack_lin_k5120(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                              col_beg, col_end, n_part_cols, n_parts,
                              e_w, e_s, e_c, side, lut, ix0, ix1, ix2, ix3);
      } else if (is_k2304) {
        ep4f_unpack_lin_k2304(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                              col_beg, col_end, n_part_cols, n_parts,
                              e_w, e_s, e_c, side, lut, ix0, ix1, ix2, ix3);
      } else {
        ep4f_unpack_lin_general(t_w_packed, t_w_scales, t_w_ccode, t_out_sram,
                                col_beg, col_end, n_part_cols, n_parts,
                                e_w, e_s, e_c, side, k_dim, lut, blk_id);
      }

      rem -= take;
      blk  = 0;
      ++vi;
    }
  }
}
