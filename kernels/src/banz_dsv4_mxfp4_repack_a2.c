// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC Boot-Time In-Place MXFP4 -> VMoE "A2" Weight Repacker
// (`banz_dsv4_mxfp4_repack_a2.c`).
//
// Repacks 4D-strided OCP MXFP4 weights `[K/2, N, parts, E_local]` IN-PLACE into A2 segment layout
// with ZERO extra weight HBM (stages 16 vectors = 4 KiB per TPC in VLM -> `small_vlm = 1` safe):
//   - W13 (`K = 5120`, `kb = 2560`): Segment 0 (`L = 16`, 2048 B) + Segment 1 (`L = 4`, 512 B)
//   - W2  (`K = 2304`, `kb = 1152`): Segment 0 (`L = 8`,  1024 B) + Segment 1 (`L = 1`, 128 B)
//
// Supports BOTH input layouts via SRF 0 (`src_is_swz`):
//   - `src_is_swz != 0`: live SWZ-0x100 split-halves `.bnzw` weights (`byte[k] = w[k] | w[k+128]<<4`)
//   - `src_is_swz == 0`: linear packed nibbles (`byte[m] = w[2m] | w[2m+1]<<4`)
//
// Output A2 nibble layout per segment `(base, L)` (`t in [0..L-1]`, 128 B/tile):
//   `tile[t].byte[m] = code(base + L*(2*m) + t) | (code(base + L*(2*m+1) + t) << 4)`
//   so hardware `v_u8_ld_tnsr_b(..., SW_UNPACK | SW_UNPCK_4_TO_8)` places `code(base + L*l + t)`
//   directly in byte lane `l in [0..255]`.
//
// Gaudi 2 TPC Hardware Hygiene:
//   - < 12 KiB .text, 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00), 8 KiB VLM (`small_vlm=1`),
//     0 compiler spills, NEVER SW_L0CS on stores or sub-256B loads.
//
// Tensor Bindings (1 tensor, dim 0 fastest):
//   0  t_w  UINT8  [K/2, N, parts, E_local]  (K/2 == 2560 for W13, or 1152 for W2)
//
// Scalar SRFs (1):
//   SRF 0 (src_is_swz): int  1 = input is SWZ-0x100, 0 = input is linear nibbles
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.

#include "../common/banz_dsv4_vmoe_a2_common.h"

#define A2R_N_TPCS 24

// 8.00 KiB static VLM (`small_vlm = 1` safe): 16 primary + 16 scratch vectors.
static __local__ bfloat128 g_a2r_buf[32];

static inline int a2r_div24(int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

// Loads `seg_len` 128-byte tiles starting at byte offset `t_beg << 7` into `g_a2r_buf[0..seg_len-1]`
// as 256 linear 4-bit codes per vector, permutes in-VLM via `vmoe_a2_permute_segment_vlm`,
// repacks pairs of 128-byte tiles into 256-byte vectors, and stores back in-place.
static inline void a2r_repack_segment(tensor t_w, const int5 row_base,
                                      const int t_beg, const int seg_len,
                                      const int src_is_swz) {
  int5 cp = row_base;
  cp[0] = t_beg << 7;

  if (src_is_swz) {
    // Unpack SWZ-0x100 `byte[k] = lo(w[k]) | hi(w[k+128])<<4` -> linear `u[0..255]`.
    int t = 0;
    #pragma clang loop unroll(disable)
    for (; t + 1 < seg_len; t += 2) {
      const uchar256 b = v_u8_ld_tnsr_b(cp, t_w, 0);
      cp[0] += 256;
      const uchar256 lo = b & (unsigned char)0x0Fu;
      const uchar256 hi = b >> (unsigned char)4u;
      const uchar256 u0 = v_u8_mov_dual_group_all_b(
          hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
      const uchar256 u1 = v_u8_mov_dual_group_all_b(
          lo, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), hi);
      g_a2r_buf[t]     = (bfloat128)u0;
      g_a2r_buf[t + 1] = (bfloat128)u1;
    }
    if (t < seg_len) {
      const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w, 127, 0, 0);
      const uchar256 lo = bh & (unsigned char)0x0Fu;
      const uchar256 hi = bh >> (unsigned char)4u;
      const uchar256 u0 = v_u8_mov_dual_group_all_b(
          hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
      g_a2r_buf[t] = (bfloat128)u0;
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < seg_len; ++t) {
      g_a2r_buf[t] = (bfloat128)v_u8_ld_tnsr_b(cp, t_w, VMOE_A2_LD_W);
      cp[0] += 128;
    }
  }

  vmoe_a2_permute_segment_vlm(g_a2r_buf, 0, seg_len, 16);

  int5 cs = row_base;
  cs[0] = t_beg << 7;
  int t = 0;
  #pragma clang loop unroll(disable)
  for (; t + 1 < seg_len; t += 2) {
    const ushort256 p0 = convert_uchar256_to_ushort256((uchar256)g_a2r_buf[t], 0);
    const ushort256 p1 = convert_uchar256_to_ushort256((uchar256)g_a2r_buf[t + 1], 0);
    const ushort128 b0 = (p0.v1 & (ushort128)(unsigned short)0x0Fu) |
                         ((p0.v2 & (ushort128)(unsigned short)0x0Fu) << (ushort128)(unsigned short)4u);
    const ushort128 b1 = (p1.v1 & (ushort128)(unsigned short)0x0Fu) |
                         ((p1.v2 & (ushort128)(unsigned short)0x0Fu) << (ushort128)(unsigned short)4u);
    v_u8_st_tnsr(cs, t_w, convert_ushort256_to_uchar256((ushort256){b0, b1}, SW_LINEAR), 0);
    cs[0] += 256;
  }
  if (t < seg_len) {
    const ushort256 p0 = convert_uchar256_to_ushort256((uchar256)g_a2r_buf[t], 0);
    const ushort128 b0 = (p0.v1 & (ushort128)(unsigned short)0x0Fu) |
                         ((p0.v2 & (ushort128)(unsigned short)0x0Fu) << (ushort128)(unsigned short)4u);
    v_u8_st_tnsr_partial(cs, t_w, convert_ushort256_to_uchar256((ushort256){b0, b0}, SW_LINEAR),
                         127, 0, 0);
  }
}

void main(tensor t_w, int src_is_swz) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], A2R_N_TPCS);
  if (st[0] >= tid_end) return;

  const int kb      = get_dim_size(t_w, 0);
  const int n_dim   = get_dim_size(t_w, 1);
  const int parts   = get_dim_size(t_w, 2);
  const int e_local = get_dim_size(t_w, 3);
  if (n_dim <= 0 || parts <= 0 || e_local <= 0) return;

  const int is_k5120 = (kb == 2560) ? 1 : 0;
  const int is_k2304 = (kb == 1152) ? 1 : 0;
  if (!is_k5120 && !is_k2304) return;

  const int seg0_len = is_k5120 ? 16 : 8;
  const int seg1_len = is_k5120 ? 4  : 1;
  // Split evenly across `e_local` experts (e.g., 96 / 24 = 4 experts per TPC).
  // `tid * e_local <= 23 * 384 = 8,832` (never overflows 32-bit multiply in `a2r_div24`),
  // and each expert's HBM span is strictly 256B-cacheline-disjoint across all 24 TPCs.
  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    const int e_beg = a2r_div24(tid * e_local);
    const int e_end = (tid + 1 == A2R_N_TPCS) ? e_local : a2r_div24((tid + 1) * e_local);
    if (e_beg >= e_end) continue;

    #pragma clang loop unroll(disable)
    for (int e = e_beg; e < e_end; ++e) {
      #pragma clang loop unroll(disable)
      for (int part = 0; part < parts; ++part) {
        #pragma clang loop unroll(disable)
        for (int r = 0; r < n_dim; ++r) {
          const int5 rb = {0, r, part, e, 0};
          a2r_repack_segment(t_w, rb, 0, seg0_len, src_is_swz);
          a2r_repack_segment(t_w, rb, seg0_len, seg1_len, src_is_swz);
        }
      }
    }
  }
}
