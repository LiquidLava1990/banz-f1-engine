// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC Boot-Time TP4 Shared-Expert FP8/FP32 Weight Slicer
// (`banz_dsv4_slice_shared_tp4.c`).
//
// Slices one rank's contiguous TP4 shared-expert weights directly from the replicated
// full `DenseFp8Cache` native FP8_143 weights without modifying `DenseFp8Cache`:
//   - Mode 0 (`shared_up`):
//       src_w: FP8/U8 [H=5120, 2*I=4608]  ->  dst_w: FP8/U8 [H=5120, 2*I_loc=1152]
//       src_s: FP32   [2*I=4608]          ->  dst_s: FP32   [2*I_loc=1152]
//       Copies gate rows `[rank*I_loc .. (rank+1)*I_loc)` into `dst[0 .. I_loc)` and
//       up rows `[I + rank*I_loc .. I + (rank+1)*I_loc)` into `dst[I_loc .. 2*I_loc)`.
//   - Mode 1 (`shared_down`):
//       src_w: FP8/U8 [I=2304, H=5120]    ->  dst_w: FP8/U8 [I_loc=576, H=5120]
//       Copies columns `[rank*I_loc .. (rank+1)*I_loc)` of every row `h in [0..H-1]`.
//       `src_s` / `dst_s` are untouched in Mode 1 (`shared_down` c_scale `[H]` is identical).
//
// Gaudi 2 TPC Hardware Hygiene:
//   - < 8 KiB .text, 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00), 0 B VLM (`small_vlm=1`),
//     0 compiler spills, NEVER SW_L0CS on stores or sub-256B loads.
//
// Tensor Bindings (4 tensors, dim 0 fastest):
//   0  t_src_w   U8/FP8  Mode 0: [H, 2*I]    | Mode 1: [I, H]
//   1  t_dst_w   U8/FP8  Mode 0: [H, 2*I_loc]| Mode 1: [I_loc, H]
//   2  t_src_s   FP32    Mode 0: [2*I]       | Mode 1: dummy >= 1
//   3  t_dst_s   FP32    Mode 0: [2*I_loc]   | Mode 1: dummy >= 1
//
// Scalar SRFs (4):
//   SRF 0 (mode):        int  0 = slice shared_up (rows + scales), 1 = slice shared_down (cols)
//   SRF 1 (rank):        int  TP rank in [0 .. world_size - 1]
//   SRF 2 (world_size):  int  TP world size (default 4)
//   SRF 3 (full_inter):  int  full shared_inter (2304)
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.

#include "../common/tpc_math_safe.h"

#define SSTP4_N_TPCS 24

static inline int sstp4_div24(int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

void main(tensor t_src_w, tensor t_dst_w, tensor t_src_s, tensor t_dst_s,
          int mode, int rank, int world_size, int full_inter) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], SSTP4_N_TPCS);
  if (st[0] >= tid_end) return;

  if (world_size <= 0 || rank < 0 || rank >= world_size || full_inter <= 0) return;
  const int i_loc = (mode == 0) ? (get_dim_size(t_dst_w, 1) >> 1) : get_dim_size(t_dst_w, 0);
  if (i_loc <= 0 || (i_loc * world_size) != full_inter) return;
  const int r_off = rank * i_loc;

  if (mode == 0) {
    const int h_dim = get_dim_size(t_dst_w, 0);
    if (h_dim <= 0 || (h_dim & 255) != 0) return;
    const int total_rows = i_loc << 1;

    #pragma clang loop unroll(disable)
    for (int tid = st[0]; tid < tid_end; ++tid) {
      const int rb = sstp4_div24(tid * total_rows);
      const int re = (tid + 1 == SSTP4_N_TPCS) ? total_rows : sstp4_div24((tid + 1) * total_rows);
      #pragma clang loop unroll(disable)
      for (int dr = rb; dr < re; ++dr) {
        const int is_up = (dr >= i_loc) ? 1 : 0;
        const int sr    = is_up ? (full_inter + r_off + (dr - i_loc)) : (r_off + dr);
        int5 cs = {0, sr, 0, 0, 0};
        int5 cd = {0, dr, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int c = 0; c < h_dim; c += 256) {
          cs[0] = c;
          cd[0] = c;
          v_u8_st_tnsr(cd, t_dst_w, v_u8_ld_tnsr_b(cs, t_src_w, SW_L0CS), 0);
        }
      }

      // TPC 0 copies the 2*i_loc FP32 channel scales (1152 = 18 x 64).
      if (tid == 0) {
        #pragma clang loop unroll(disable)
        for (int h_part = 0; h_part < 2; ++h_part) {
          const int s_base = (h_part ? full_inter : 0) + r_off;
          const int d_base = h_part ? i_loc : 0;
          int c = 0;
          #pragma clang loop unroll(disable)
          for (; c + 64 <= i_loc; c += 64) {
            const float64 sv = v_f32_ld_tnsr_b((int5){s_base + c, 0, 0, 0, 0}, t_src_s, 0);
            v_f32_st_tnsr((int5){d_base + c, 0, 0, 0, 0}, t_dst_s, sv, 0);
          }
          if (c < i_loc) {
            const int rem = i_loc - c;
            const float64 sv = v_f32_ld_tnsr_partial_b(
                (int5){s_base + c, 0, 0, 0, 0}, t_src_s, (char)(rem - 1), 0, 0);
            v_f32_st_tnsr_partial((int5){d_base + c, 0, 0, 0, 0}, t_dst_s, sv, (char)(rem - 1), 0, 0);
          }
        }
      }
    }
    return;
  }

  if (mode == 1) {
    const int h_dim = get_dim_size(t_dst_w, 1);
    if (h_dim <= 0 || (i_loc & 63) != 0) return;
    // Split H in 4-row cacheline-disjoint blocks (`4 * 576 = 2304 = 9 * 256 B`) across all 24 TPCs.
    const int blk_shift = ((h_dim & 3) == 0) ? 2 : 0;
    const int n_blks    = h_dim >> blk_shift;

    #pragma clang loop unroll(disable)
    for (int tid = st[0]; tid < tid_end; ++tid) {
      const int bb = sstp4_div24(tid * n_blks);
      const int be = (tid + 1 == SSTP4_N_TPCS) ? n_blks : sstp4_div24((tid + 1) * n_blks);
      const int hb = bb << blk_shift;
      const int he = be << blk_shift;

      #pragma clang loop unroll(disable)
      for (int h = hb; h < he; ++h) {
        int c = 0;
        #pragma clang loop unroll(disable)
        for (; c + 256 <= i_loc; c += 256) {
          const uchar256 v = v_u8_ld_tnsr_b((int5){r_off + c, h, 0, 0, 0}, t_src_w, 0);
          v_u8_st_tnsr((int5){c, h, 0, 0, 0}, t_dst_w, v, 0);
        }
        #pragma clang loop unroll(disable)
        for (; c < i_loc; c += 128) {
          const int rem = s_i32_min(128, i_loc - c);
          const uchar256 v = v_u8_ld_tnsr_partial_b(
              (int5){r_off + c, h, 0, 0, 0}, t_src_w, (char)(rem - 1), 0, 0);
          v_u8_st_tnsr_partial((int5){c, h, 0, 0, 0}, t_dst_w, v, (char)(rem - 1), 0, 0);
        }
      }
    }
  }
}
