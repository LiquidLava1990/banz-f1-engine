// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC A2-Repacked MXFP4 -> Per-Channel Tight PoT FP8_143 SRAM Unpacker
// (`banz_dsv4_mxfp4_unpack_sram_f8_a2.c`).
//
// Exact 100% drop-in ABI companion to `banz_dsv4_mxfp4_unpack_sram_f8_pc.c` when routed expert
// weights are stored in-place in VMoE "A2" segment layout (`BANZ_DSV41_DD_VMOE_A2=1`), so
// CompactMoE prefill (`b=8..2048`) and VMoE A2 decode (`b=1..16`) share the EXACT SAME HBM
// weights with ZERO extra weight HBM and 0-ULP bit-exact FP8_143 output!
//
// Supported Modes (exact same tensor & SRF contract as `banz_dsv4_mxfp4_unpack_sram_f8_pc.c`):
//   - Mode 0:           `compute_chan_scale` (identical; scans `[K/32, N, E]` UE8M0 scales)
//   - Mode 1 (0x101):   single-matrix A2 unpack (`K=5120` 16+4 or `K=2304` 8+1) -> linear FP8 SRAM
//   - Mode 3 (0x103):   fused dual-matrix `w1 + w3` (or 2-expert `w2`) A2 unpack -> linear FP8 SRAM
//
// Gaudi 2 TPC Hardware Hygiene:
//   - < 16 KiB .text, 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00), 8 KiB static VLM,
//     0 compiler spills, NEVER SW_L0CS on stores or sub-256B loads.

#include "../common/banz_dsv4_vmoe_a2_common.h"

#define A2U_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

#define A2U_G0_TO_G1                                                                        \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |               \
   SW_DUAL_GROUP3_EN)

// 8.00 KiB static VLM: 16 primary + 16 scratch vectors for in-VLM inverse transpose.
static __local__ bfloat128 g_a2u_buf[32];

static inline uchar256 a2u_build_top_mag_lut(const uchar256 lid) {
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

static inline uchar256 a2u_reduce_max_u8(uchar256 x, const uchar256 lid) {
  const uchar256 l6 = lid & (unsigned char)63u;
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_u8_max_b(x, v_u8_mov_group_b(x, 0xFFFFFFFFu, A2U_SWAP_GRP, 0));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)16u), 0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)8u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)4u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)2u),  0, x));
  x = v_u8_max_b(x, v_u8_shuffle_b(x, (unsigned char)0x80u | (l6 ^ (unsigned char)1u),  0, x));
  return x;
}

static inline uchar256 a2u_make_shifts(const uchar256 cc_vec, const uchar256 raw_sc) {
  const uchar256 diff    = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 d_clamp = v_u8_min_b(diff, (unsigned char)16u);
  const uchar256 sh      = d_clamp << (unsigned char)3u;
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (unsigned char)0xFFu, sh);
}

static inline uchar256 a2u_convert_tile(const uchar256 u,
                                        const uchar256 shift_tile,
                                        const uchar256 top_mag_lut) {
  const uchar256 mag_top = v_u8_shuffle_b(top_mag_lut, u | (unsigned char)0x80u, 0, top_mag_lut);
  const uchar256 mag_sub = v_u8_sub_b(mag_top, shift_tile, SW_SAT);
  const uchar256 mag_ok  = v_u8_min_b(mag_sub, (unsigned char)0x77u);
  const uchar256 sign    = v_u8_sel_grt_u8_b(u, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  return v_u8_sel_eq_u8_b(shift_tile, (unsigned char)0xFFu, (unsigned char)0x7Fu, mag_ok | sign);
}

// Broadcast bytes `0..31` (Group 0 of DG0) into all 8 32-byte groups of a `uchar256`.
static inline uchar256 a2u_bcast_g0_all(const uchar256 raw) {
  const uchar256 dg0 = v_u8_mov_group_b(raw, 0xFFFFFFFFu, A2U_G0_TO_G1, raw);
  return v_u8_mov_dual_group_all_b(dg0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), dg0);
}

static inline void a2u_compute_chan_scale(tensor in_scales,
                                          tensor t_c_code,
                                          tensor t_c_scale,
                                          int num_tiles_k,
                                          int num_cols_n,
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
      const uchar256 emax     = a2u_reduce_max_u8(vmax, lid);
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

// Unpack one A2 segment `(t_beg, seg_len)` of column `n` using pre-expanded `shift_tile[0..255]`,
// run exact inverse VLM transpose `vmoe_a2_unpermute_segment_vlm`, and store linear FP8 to SRAM.
static inline void a2u_unpack_segment(tensor in_w,
                                      tensor out_f8,
                                      const int n,
                                      const int t_beg,
                                      const int seg_len,
                                      const int tile_begin,
                                      const int tile_end,
                                      const uchar256 shift_tile,
                                      const uchar256 top_mag_lut) {
  if (t_beg + seg_len <= tile_begin || t_beg >= tile_end) return;

  int5 cw = {t_beg << 7, n, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int t = 0; t < seg_len; ++t) {
    const uchar256 u = v_u8_ld_tnsr_b(cw, in_w, VMOE_A2_LD_W);
    cw[0] += 128;
    g_a2u_buf[t] = (bfloat128)a2u_convert_tile(u, shift_tile, top_mag_lut);
  }

  vmoe_a2_unpermute_segment_vlm(g_a2u_buf, 0, seg_len, 16);

  const int j_beg = s_i32_max(tile_begin - t_beg, 0);
  const int j_end = s_i32_min(tile_end - t_beg, seg_len);
  int5 co = {(t_beg + j_beg) << 8, n, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int j = j_beg; j < j_end; ++j) {
    v_u8_st_tnsr(co, out_f8, (uchar256)g_a2u_buf[j], 0);
    co[0] += 256;
  }
}

static inline void a2u_unpack_matrix(tensor in_w,
                                     tensor in_sc,
                                     tensor out_f8,
                                     tensor t_cc,
                                     const int is_k5120,
                                     const int tile_begin,
                                     const int tile_end,
                                     const int n_begin,
                                     const int n_end,
                                     const uchar256 top_mag_lut,
                                     const uchar256 m_w13_seg1,
                                     const uchar256 m_w2_seg1) {
  #pragma clang loop unroll(disable)
  for (int n = n_begin; n < n_end; ++n) {
    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, t_cc));
    const uchar256 cc_vec    = (uchar256)cc_b;

    if (is_k5120) {
      // Segment 0 (`L = 16`, 128 scale blocks `bs[0..127]` -> each repeated 2x across lanes 0..255).
      if (tile_begin < 16) {
        const uchar256 raw0 = v_u8_ld_tnsr_partial_b((int5){0, n, 0, 0, 0}, in_sc, 127, 0, 0);
        const ushort128 u0  = convert_uchar256_to_ushort256(raw0, SW_LINEAR).v1;
        const uchar256 sc0  = convert_ushort256_to_uchar256((ushort256){u0, u0}, 0);
        const uchar256 sh0  = a2u_make_shifts(cc_vec, sc0);
        a2u_unpack_segment(in_w, out_f8, n, 0, 16, tile_begin, tile_end, sh0, top_mag_lut);
      }
      // Segment 1 (`L = 4`, 32 scale blocks `bs[128..159]` -> each repeated 8x across lanes 0..255).
      if (tile_end > 16) {
        const uchar256 raw1 = v_u8_ld_tnsr_partial_b((int5){128, n, 0, 0, 0}, in_sc, 31, 0, 0);
        const uchar256 bc1  = a2u_bcast_g0_all(raw1);
        const uchar256 sc1  = v_u8_shuffle_b(bc1, m_w13_seg1, 0, bc1);
        const uchar256 sh1  = a2u_make_shifts(cc_vec, sc1);
        a2u_unpack_segment(in_w, out_f8, n, 16, 4, tile_begin, tile_end, sh1, top_mag_lut);
      }
    } else {
      // Segment 0 (`L = 8`, 64 scale blocks `bs[0..63]` -> each repeated 4x across lanes 0..255).
      if (tile_begin < 8) {
        const uchar256 raw0 = v_u8_ld_tnsr_partial_b((int5){0, n, 0, 0, 0}, in_sc, 63, 0, 0);
        const ushort128 u0  = convert_uchar256_to_ushort256(raw0, SW_LINEAR).v1;
        const uchar256 d0   = convert_ushort256_to_uchar256((ushort256){u0, u0}, 0);
        const ushort128 u1  = convert_uchar256_to_ushort256(d0, SW_LINEAR).v1;
        const uchar256 sc0  = convert_ushort256_to_uchar256((ushort256){u1, u1}, 0);
        const uchar256 sh0  = a2u_make_shifts(cc_vec, sc0);
        a2u_unpack_segment(in_w, out_f8, n, 0, 8, tile_begin, tile_end, sh0, top_mag_lut);
      }
      // Segment 1 (`L = 1`, 8 scale blocks `bs[64..71]` -> each repeated 32x, identity permutation).
      if (tile_end > 8) {
        const uchar256 raw1 = v_u8_ld_tnsr_partial_b((int5){64, n, 0, 0, 0}, in_sc, 7, 0, 0);
        const uchar256 bc1  = a2u_bcast_g0_all(raw1);
        const uchar256 sc1  = v_u8_shuffle_b(bc1, m_w2_seg1, 0, bc1);
        const uchar256 sh1  = a2u_make_shifts(cc_vec, sc1);
        a2u_unpack_segment(in_w, out_f8, n, 8, 1, tile_begin, tile_end, sh1, top_mag_lut);
      }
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
    a2u_compute_chan_scale(in_scales, t_c_code, t_c_scale, num_tiles_k, num_cols_n, lid);
    return;
  }

  const int is_dual = (mode == 3 || mode == 0x103) ? 1 : 0;
  const int is_ok   = (mode == 1 || mode == 0x101 || mode == 2 || is_dual) ? 1 : 0;
  if (!is_ok) return;

  const int tiles_k = (num_tiles_k > 0) ? num_tiles_k : ((int)get_dim_size(in_packed_w, 0) >> 7);
  const int cols_n  = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
  if ((tiles_k != 20 && tiles_k != 9) || cols_n <= 0) return;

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

  const uchar256 top_mag_lut = a2u_build_top_mag_lut(lid);
  const uchar256 m_w13_seg1  = (lid >> (unsigned char)3u) | (unsigned char)0x80u;
  const uchar256 m_w2_seg1   = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const int is_k5120         = (tiles_k == 20) ? 1 : 0;

  if (w1_begin < w1_end) {
    a2u_unpack_matrix(in_packed_w, in_scales, out_sram_f8, t_c_code, is_k5120,
                      tile_begin, tile_end, w1_begin, w1_end,
                      top_mag_lut, m_w13_seg1, m_w2_seg1);
  }
  if (is_dual && w3_begin < w3_end) {
    a2u_unpack_matrix(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, is_k5120,
                      tile_begin, tile_end, w3_begin, w3_end,
                      top_mag_lut, m_w13_seg1, m_w2_seg1);
  }
}
