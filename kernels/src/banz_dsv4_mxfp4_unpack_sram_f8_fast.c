// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC 5-VPU-Op Linear MXFP4 -> Per-Channel Tight PoT FP8_143 SRAM Unpacker
// (`banz_dsv4_mxfp4_unpack_sram_f8_fast.c`).
//
// Exact 100% drop-in ABI companion to `banz_dsv4_mxfp4_unpack_sram_f8_pc.c` when backbone routed
// expert weights stay in native linear `.bnzw` nibble layout (`BANZ_DSV41_A2_SRAM_UNPACK=1`):
//   - Cuts VPU unpack cost from 8.5-9.5 ops / 256 B (`unpack_sram_f8_pc`) to 5.0 ops / 256 B
//     via hardware `SW_UNPACK | SW_UNPCK_4_TO_8` + signed E2M1 LUT + native `mul.f8_143 acc_fp32`
//     + `convert.f32->f8_143 rhne clip_fp`.
//   - Supports ALL modes identically to `unpack_sram_f8_pc`:
//       * Mode 0:                 `compute_chan_scale` (`c_code` + `c_scale`, bit-exact)
//       * Mode 1 / 0x101 / 2:     single-matrix linear 5-op unpack (`K=5120`, `K=2304`, general + tail64)
//       * Mode 3 / 0x103:         fused dual-matrix `w1 + w3` or 2-expert paired `w2` linear 5-op unpack
//   - Unified fast path handles `c_code == 254` clip to `0x77` AND `bs == 255 -> 0x7F` NaN with 0 extra ops.
//   - Pure-VPU, 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00), 0 B static VLM (`small_vlm = 1`),
//     0 VRF spills, < 36 KiB .text.

#include "banz_dsv4_f8_unpack_fast.h"

static inline uchar256 f8s_reduce_max_u8(uchar256 x, const uchar256 lid) {
  const uchar256 l6 = lid & (unsigned char)63u;
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_group_b(x, 0xFFFFFFFFu, F8U_SWAP_GRP, 0));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)16u), 0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)8u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)4u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)2u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)1u),  0, x));
  return x;
}

static inline void f8s_compute_chan_scale(tensor in_scales,
                                          tensor t_c_code,
                                          tensor t_c_scale,
                                          const int num_tiles_k,
                                          const int num_cols_n,
                                          const uchar256 lid) {
  const int num_kb = (num_tiles_k > 0) ? (num_tiles_k << 3) : (int)get_dim_size(in_scales, 0);
  const int cols_n = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_scales, 1);
  const int num_e  = (int)get_dim_size(in_scales, 2);
  if (num_kb <= 0 || cols_n <= 0 || num_e <= 0) return;

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  const int n_begin    = s_i32_max(idx_start[0], 0);
  const int n_end      = s_i32_min(idx_end[0], cols_n);
  const int e_begin    = s_i32_max(idx_start[1], 0);
  const int e_end      = s_i32_min(idx_end[1], num_e);
  if (n_begin >= n_end || e_begin >= e_end) return;

  #pragma clang loop unroll(disable)
  for (int e = e_begin; e < e_end; ++e) {
    #pragma clang loop unroll(disable)
    for (int n = n_begin; n < n_end; ++n) {
      uchar256 vmax = (uchar256)(unsigned char)0u;
      int kb = 0;
      #pragma clang loop unroll(disable)
      for (; kb + 256 <= num_kb; kb += 256) {
        uchar256 v = v_u8_ld_tnsr_b((int5){kb, n, e, 0, 0}, in_scales, 0);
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
        const int rem = num_kb - kb;
        uchar256 v = v_u8_ld_tnsr_partial_b((int5){kb, n, e, 0, 0}, in_scales, (char)(rem - 1), 0, 0);
        v = v_u8_sel_less_u8_b(lid, (unsigned char)rem, v, (unsigned char)0u);
        v = v_u8_sel_eq_u8_b(v, (unsigned char)255u, (unsigned char)0u, v);
        vmax = v_u8_max_b(vmax, v);
      }
      const uchar256 emax     = f8s_reduce_max_u8(vmax, lid);
      const uchar256 cc_plus1 = v_u8_add_b(emax, (unsigned char)1u);
      const uchar256 cc_hi    = v_u8_min_b(cc_plus1, (unsigned char)254u);
      const uchar256 cc_v     = v_u8_max_b(cc_hi, (unsigned char)7u);
      v_u8_st_tnsr_partial((int5){n, e, 0, 0, 0}, t_c_code, cc_v, 0, 0, 0);
      const uint64 cc_u32 = convert_uchar256_to_uint256(cc_v, SW_LINEAR).v1;
      const float64 cs_v  = (float64)((cc_u32 - 6u) << 23u);
      v_f32_st_tnsr_partial((int5){n, e, 0, 0, 0}, t_c_scale, cs_v, 0, 0, 0);
    }
  }
}

// 64-weight linear tail behind whole 256-weight tiles (e.g., TP4-sharded w2 K=576).
static inline void f8s_emit_tail64(tensor in_w, tensor in_sc, tensor out_f8, tensor t_cc,
                                   const int tiles_k, const int n,
                                   const uchar256 lut, const uchar256 blk_id) {
  const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_cc));
  const uchar256 raw_sc = v_u8_ld_tnsr_partial_b((int5){tiles_k << 3, n, 0, 0, 0}, in_sc, 1, 0, 0);
  const uchar256 sc_all = f8u_make_pot_scales((uchar256)cc_b, raw_sc);
  const uchar256 sc_dg  = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const uchar256 u_lin  = v_u8_ld_tnsr_b((int5){tiles_k << 7, n, 0, 0, 0}, in_w, F8U_LD_LIN4);
  const uchar256 s0     = v_u8_shuffle_b(sc_dg, blk_id, 0, sc_dg);
  v_f8_st_tnsr_partial((int5){tiles_k << 8, n, 0, 0, 0}, out_f8, f8u_convert_tile(u_lin, s0, lut), 63, 0, 0);
}

// Hot path for W13 (`K=5120`, 20 linear tiles = 5 pipelined quads, 160 scale bytes/col).
static inline void f8s_unpack_lin_k20(tensor in_w, tensor in_sc, tensor out_f8, tensor t_cc,
                                      const int tile_begin, const int n_begin, const int n_end,
                                      const uchar256 lut,
                                      const uchar256 ix0, const uchar256 ix1,
                                      const uchar256 ix2, const uchar256 ix3) {
  const int cp0 = tile_begin << 7;
  const int cs0 = tile_begin << 3;
  const int co0 = tile_begin << 8;
  uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;

  #pragma clang loop unroll(disable)
  for (int n = n_begin; n < n_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_cc));
    const uchar256 raw_sc0 = v_u8_ld_tnsr_partial_b((int5){cs0,       n, 0, 0, 0}, in_sc, 127, 0, 0);
    const uchar256 raw_sc1 = v_u8_ld_tnsr_partial_b((int5){cs0 + 128, n, 0, 0, 0}, in_sc, 31,  0, 0);

    int5 cp = {cp0, n, 0, 0, 0};
    uchar256 u0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    uchar256 u3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sc0    = f8u_make_pot_scales(cc_vec, raw_sc0);
    const uchar256 sc1    = f8u_make_pot_scales(cc_vec, raw_sc1);
    const uchar256 sc_q0  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q1  = v_u8_mov_group_b(sc_q0, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_q2  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q3  = v_u8_mov_group_b(sc_q2, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_q4  = v_u8_mov_dual_group_all_b(sc1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    int5 co = {co0, n, 0, 0, 0};

    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q0, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q1, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q2, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    {
      const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
      F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q3, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
      u0 = n0; u1 = n1; u2 = n2; u3 = n3;
    }
    F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q4, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
  }
}

// Hot path for W2 (`K=2304`, 9 linear tiles = 2 pipelined quads + 1 tile, 72 scale bytes/col).
static inline void f8s_unpack_lin_k9(tensor in_w, tensor in_sc, tensor out_f8, tensor t_cc,
                                     const int tile_begin, const int n_begin, const int n_end,
                                     const uchar256 lut,
                                     const uchar256 ix0, const uchar256 ix1,
                                     const uchar256 ix2, const uchar256 ix3) {
  const int cp0 = tile_begin << 7;
  const int cs0 = tile_begin << 3;
  const int co0 = tile_begin << 8;
  uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;

  #pragma clang loop unroll(disable)
  for (int n = n_begin; n < n_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_cc));
    const uchar256 raw_sc0 = v_u8_ld_tnsr_partial_b((int5){cs0,      n, 0, 0, 0}, in_sc, 63, 0, 0);
    const uchar256 raw_sc1 = v_u8_ld_tnsr_partial_b((int5){cs0 + 64, n, 0, 0, 0}, in_sc, 7,  0, 0);

    int5 cp = {cp0, n, 0, 0, 0};
    const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;

    const uchar256 cc_vec = (uchar256)cc_b;
    const uchar256 sc0    = f8u_make_pot_scales(cc_vec, raw_sc0);
    const uchar256 sc1    = f8u_make_pot_scales(cc_vec, raw_sc1);
    const uchar256 sc_q0  = v_u8_mov_dual_group_all_b(sc0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 sc_q1  = v_u8_mov_group_b(sc_q0, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
    const uchar256 sc_t8  = v_u8_mov_dual_group_all_b(sc1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    int5 co = {co0, n, 0, 0, 0};

    const uchar256 u4 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u5 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u6 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    const uchar256 u7 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
    F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_q0, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);

    const uchar256 u8 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4);
    F8U_LIN_QUAD_5OP_D(u4, u5, u6, u7, sc_q1, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);

    const uchar256 s8 = v_u8_shuffle_b(sc_t8, ix0, 0, d0);
    d0 = (uchar256)f8u_convert_tile(u8, s8, lut);
    v_f8_st_tnsr(co, out_f8, (minifloat256)d0, 0);
  }
}

// General arbitrary-K linear 5-op unpack (handles any `n_tiles >= 1`, including TP4 K=576 `n_tiles=2`).
static inline void f8s_unpack_lin_general(tensor in_w, tensor in_sc, tensor out_f8, tensor t_cc,
                                          const int tile_begin, const int tile_end,
                                          const int n_begin, const int n_end,
                                          const uchar256 lut, const uchar256 blk_id,
                                          const uchar256 ix0, const uchar256 ix1,
                                          const uchar256 ix2, const uchar256 ix3) {
  uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;
  #pragma clang loop unroll(disable)
  for (int n = n_begin; n < n_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_cc));
    const uchar256 cc_vec = (uchar256)cc_b;
    int tile = tile_begin;
    int5 cp  = {tile << 7, n, 0, 0, 0};
    int5 cs  = {tile << 3, n, 0, 0, 0};
    int5 co  = {tile << 8, n, 0, 0, 0};

    #pragma clang loop unroll(disable)
    while (tile < tile_end) {
      const int rem  = tile_end - tile;
      const int take = (rem >= 8) ? 8 : rem;
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, in_sc, (char)((take << 3) - 1), 0, 0);
      cs[0] += (take << 3);
      const uchar256 sc_all = f8u_make_pot_scales(cc_vec, raw_sc);
      uchar256 sc_dg        = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

      int r = take;
      if (r >= 4) {
        const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_dg, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
        sc_dg = v_u8_mov_group_b(sc_dg, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
        r -= 4;
      }
      if (r >= 4) {
        const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u2 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        const uchar256 u3 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4); cp[0] += 128;
        F8U_LIN_QUAD_5OP_D(u0, u1, u2, u3, sc_dg, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out_f8, co);
        r -= 4;
      }
      uchar256 ix = blk_id;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < r; ++s) {
        const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_w, F8U_LD_LIN4);
        cp[0] += 128;
        const uchar256 s0 = v_u8_shuffle_b(sc_dg, ix, 0, d0);
        ix = v_u8_add_b(ix, (unsigned char)8u);
        d0 = (uchar256)f8u_convert_tile(u0, s0, lut);
        v_f8_st_tnsr(co, out_f8, (minifloat256)d0, 0);
        co[0] += 256;
      }
      tile += take;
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
    f8s_compute_chan_scale(in_scales, t_c_code, t_c_scale, num_tiles_k, num_cols_n, lid);
    return;
  }

  const int is_dual = (mode == 3 || mode == 0x103) ? 1 : 0;
  const int is_ok   = (mode == 1 || mode == 0x101 || mode == 2 || is_dual) ? 1 : 0;
  if (!is_ok) return;

  const int tiles_k = (num_tiles_k > 0) ? num_tiles_k : ((int)get_dim_size(in_packed_w, 0) >> 7);
  const int cols_n  = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
  if (tiles_k <= 0 || cols_n <= 0) return;

  const unsigned int tk_u = (unsigned int)tiles_k;
  const unsigned int nc_u = (unsigned int)cols_n;
  if (tk_u > 0x00FFFFFFu) return;
  if (get_dim_size(in_packed_w, 0) < (tk_u << 7u) ||
      get_dim_size(in_packed_w, 1) < nc_u ||
      get_dim_size(in_scales, 0) < (tk_u << 3u) ||
      get_dim_size(in_scales, 1) < nc_u ||
      get_dim_size(out_sram_f8, 0) < (tk_u << 8u) ||
      get_dim_size(out_sram_f8, 1) < nc_u ||
      get_dim_size(t_c_code, 0) < nc_u) {
    return;
  }
  const int has_tail64 = (get_dim_size(in_packed_w, 0) == (tk_u << 7u) + 32u) ? 1 : 0;
  if (has_tail64 &&
      (get_dim_size(in_scales, 0) < (tk_u << 3u) + 2u || get_dim_size(out_sram_f8, 0) < (tk_u << 8u) + 64u)) {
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
    if (has_tail64 &&
        (get_dim_size(in_packed_w3, 0) < (tk_u << 7u) + 32u ||
         get_dim_size(in_scales3, 0) < (tk_u << 3u) + 2u ||
         get_dim_size(out_sram_f8_w3, 0) < (tk_u << 8u) + 64u)) {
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
  if (tile_begin >= tile_end || n_begin >= n_end) return;

  const int w1_begin = n_begin;
  const int w1_end   = s_i32_min(n_end, cols_n);
  const int w3_begin = s_i32_max(n_begin - cols_n, 0);
  const int w3_end   = s_i32_min(n_end - cols_n, cols_n);

  const uchar256 lut    = f8u_build_signed_e2m1_lut(lid);
  const uchar256 blk_id = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ix0    = blk_id;
  const uchar256 ix1    = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2    = v_u8_add_b(ix1, (unsigned char)8u);
  const uchar256 ix3    = v_u8_add_b(ix2, (unsigned char)8u);
  const int n_tiles     = tile_end - tile_begin;

  if (has_tail64 && tile_end == tiles_k) {
    #pragma clang loop unroll(disable)
    for (int n = w1_begin; n < w1_end; ++n) {
      f8s_emit_tail64(in_packed_w, in_scales, out_sram_f8, t_c_code, tiles_k, n, lut, blk_id);
    }
    if (is_dual) {
      #pragma clang loop unroll(disable)
      for (int n = w3_begin; n < w3_end; ++n) {
        f8s_emit_tail64(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, tiles_k, n, lut, blk_id);
      }
    }
  }

  if (n_tiles == 20) {
    if (w1_begin < w1_end) {
      f8s_unpack_lin_k20(in_packed_w, in_scales, out_sram_f8, t_c_code,
                         tile_begin, w1_begin, w1_end, lut, ix0, ix1, ix2, ix3);
    }
    if (is_dual && w3_begin < w3_end) {
      f8s_unpack_lin_k20(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3,
                         tile_begin, w3_begin, w3_end, lut, ix0, ix1, ix2, ix3);
    }
    return;
  }

  if (n_tiles == 9) {
    if (w1_begin < w1_end) {
      f8s_unpack_lin_k9(in_packed_w, in_scales, out_sram_f8, t_c_code,
                        tile_begin, w1_begin, w1_end, lut, ix0, ix1, ix2, ix3);
    }
    if (is_dual && w3_begin < w3_end) {
      f8s_unpack_lin_k9(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3,
                        tile_begin, w3_begin, w3_end, lut, ix0, ix1, ix2, ix3);
    }
    return;
  }

  if (w1_begin < w1_end) {
    f8s_unpack_lin_general(in_packed_w, in_scales, out_sram_f8, t_c_code,
                           tile_begin, tile_end, w1_begin, w1_end, lut, blk_id, ix0, ix1, ix2, ix3);
  }
  if (is_dual && w3_begin < w3_end) {
    f8s_unpack_lin_general(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3,
                           tile_begin, tile_end, w3_begin, w3_end, lut, blk_id, ix0, ix1, ix2, ix3);
  }
}
