// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Decode Attention Dequant Send + 4-Stream mHC Sinkhorn
// (`kernels/src/banz_dsv4_dec_dq_sinkhorn_bf16.c`).
//
// Eliminates the standalone 1-TPC `mhc_sinkhorn_f32` launch + cold I-cache swap on every
// Attention layer (40x/step) by running exact 4-stream Sinkhorn (`attn_hc_pre/post/comb`)
// on workgroup 0 alongside the 24-TPC `o_b` FP8 dequant -> `comm_tx_va` BF16 store.
//
// Tensors (11 tensors <= 16 TPC limit, dim 0 fastest):
//   0  raw_out    BF16 [N=5120, R]   Raw o_b MME output in SRAM
//   1  row_scale  FP32 [R] or [1,R]  Per-row FP8 input scale of o_b
//   2  col_scale  FP32 [N=5120]      Per-column scale of o_b
//   3  out_bf16   BF16 [N=5120, R]   Destination BF16 (Host-ECB patched `kFinDstAddr`)
//   4  mixes_t    FP32 [R, 24]       mHC raw mixes from hc_proj_bf16 (untouched if !do_sinkhorn)
//   5  ms         FP32 [R]           4-stream mean square (untouched if !do_sinkhorn)
//   6  scale      FP32 [3]           Sinkhorn (pre_scale, post_scale, res_scale)
//   7  base       FP32 [24]          Sinkhorn (pre_bias[4], post_bias[4], res_bias[16])
//   8  pre_t      FP32 [R, 4]        Output attn_hc_pre
//   9  post_t     FP32 [R, 4]        Output attn_hc_post
//  10  comb_t     FP32 [R, 16]       Output attn_hc_comb
//
// SRFs (7 scalar arguments):
//   0  n_parts         int    Column partitions per row (4 for R<=8 -> 24 TPCs at R=6, 1 otherwise)
//   1  do_sinkhorn     int    Nonzero: workgroup 0 runs exact mHC Sinkhorn across all rows
//   2  rms_eps         float  Sinkhorn rsqrt epsilon
//   3  hc_pre_eps      float  Sinkhorn pre floor epsilon
//   4  hc_sinkhorn_eps float  Sinkhorn row/col norm denominator epsilon
//   5  post_mult       float  Sinkhorn post multiplier (2.0f)
//   6  sinkhorn_iters  int    Sinkhorn iteration count (20)
//
// Hardware Hygiene:
//   - `.text < 32 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 5 KiB VLM
//     (`small_vlm = 1` safe), 0 spills, 0 `st_g`, NEVER `SW_L0CS` on stores.

#pragma clang fp contract(off)

#include "banz_dsv4_sinkhorn_inline.h"

// 5 KiB static VLM for Sinkhorn 4x4 matrix (small_vlm = 1 safe).
static __local__ float64 g_dqs_c[16];
static __local__ float64 g_dqs_rm[4];

void main(tensor raw_out,
          tensor row_scale,
          tensor col_scale,
          tensor out_bf16,
          tensor mixes_t,
          tensor ms,
          tensor scale,
          tensor base,
          tensor pre_t,
          tensor post_t,
          tensor comb_t,
          int n_parts,
          int do_sinkhorn,
          float rms_eps,
          float hc_pre_eps,
          float hc_sinkhorn_eps,
          float post_mult,
          int sinkhorn_iters) {
  const int N = (int)get_dim_size(raw_out, 0);
  const int R = (int)get_dim_size(raw_out, 1);
  if (N <= 0 || (N & 127) != 0 || R <= 0) return;

  const int parts   = (n_parts > 0) ? n_parts : 1;
  const int total   = R * parts;
  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int it_beg  = s_i32_max(beg[0], 0);
  const int it_end  = s_i32_min(end[0], total);
  if (it_beg >= it_end) return;

  // Workgroup 0 runs exact 4-stream Sinkhorn across all rows (zero cross-TPC cacheline sharing).
  if (do_sinkhorn != 0 && it_beg == 0) {
    bsh_run_sinkhorn_all(mixes_t, ms, scale, base, pre_t, post_t, comb_t,
                         R, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters,
                         g_dqs_c, g_dqs_rm);
  }

  const int n_tiles   = N >> 7;
  const int t_per_p   = (n_tiles + parts - 1) / parts;
  const int rs_is_2d  = (get_dim_size(row_scale, 1) > 1u) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int it = it_beg; it < it_end; ++it) {
    int r = 0;
    int p = it;
    if (parts == 4) {
      r = it >> 2;
      p = it & 3;
    } else if (parts == 1) {
      r = it;
      p = 0;
    } else {
      r = it / parts;
      p = it - r * parts;
    }
    const int t0 = p * t_per_p;
    const int t1 = s_i32_min(t0 + t_per_p, n_tiles);
    if (t0 >= t1) continue;

    const int5 rs_at = rs_is_2d ? (int5){0, r, 0, 0, 0} : (int5){r, 0, 0, 0, 0};
    const float64 rs = (float64)s_f32_ld_g(gen_addr(rs_at, row_scale));

    #pragma clang loop unroll(disable)
    for (int t = t0; t < t1; ++t) {
      const int col = t << 7;
      const float64 cs0   = v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, col_scale, 0) * rs;
      const float64 cs1   = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, col_scale, 0) * rs;
      const bfloat128 raw = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, raw_out, SW_L0CS);
      const float128 val  = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const bfloat128 out = convert_float128_to_bfloat128(
          (float128){val.v1 * cs0, val.v2 * cs1}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out_bf16, out, 0);
    }
  }
}
