// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU BF16 Attention Output Sigmoid Gate Kernel (`sigmoid_mul_bf16`).
//
// Applies Qwen4-35B-A3B QSA / GDN (and Qwen3-Next) attention output gating:
//     out[d, r, b] = bf16_rhne(fp32(attn[d, r, b]) * sigmoid(fp32(gate_val)))
//
// Supported gate tensor layouts (`gate_mode` SRF):
//   - gate_mode == 0 (separate tensors):
//       `attn`: BF16 [D, R, (B)], `gate`: BF16 [D, R, (B)], `out`: BF16 [D, R, (B)]
//       Reads `gate[d, r, b]`. (`out` may alias `attn` for in-place gating.)
//   - gate_mode == 1 (contiguous packed split `[Q_attn, gate]`):
//       `attn`: BF16 [D, R, (B)], `gate`: BF16 [2*D, R, (B)], `out`: BF16 [D, R, (B)]
//       Reads `gate[d + D, r, b]`.
//   - gate_mode == 2 (interleaved per-head packed `[Q_h(0..Hd-1), gate_h(Hd..2*Hd-1)]` x H):
//       `attn`: BF16 [H*Hd, R, (B)], `gate`: BF16 [2*H*Hd, R, (B)], `out`: BF16 [H*Hd, R, (B)]
//       Reads `gate[h * (2 * Hd) + Hd + (d % Hd), r, b]` where `h = d / Hd`, `Hd = head_dim`
//       (e.g. `H = 16, Hd = 256, D = 4096` for Qwen4-35B-A3B SparseGQA).
//
// P6-29 Exact M=1 vs M=8 Rounding Parity Guarantee:
//   Both the 256-elem 4-way interleaved fast path and the 64-elem scalar/tail fallback execute
//   the EXACT SAME FP32 Cody-Waite + Estrin deg-6 exp(-|x|) and 3-step Newton-Raphson reciprocal
//   (`0x7EF127EA`, `y = v_f32_mac_b(y, 1.0f - d * y, y, 0)` x 3) on `d = 1 + exp(-|x|) in [1, 2]`.
//   This guarantees 0-ULP FP32 AND 0-ULP BF16 bit-exact identity between:
//     (1) quad fast path (`tile + 1 < fast_t_end`, e.g. M=8 verify with box0 >= 2),
//     (2) 64-elem tail path (e.g. M=1 decode with box0 == 1, odd box0, or unaligned width), and
//     (3) `tpc_sigmoid_f32_safe` (e.g. `qwen4_hc_pre_fused_bf16.o` and stock Pass-3 baseline).
//
// Hardware hygiene guarantees:
//   - Pure-VPU only (0 `calc_fp_special` / `lookup` SFU LUTs -> `.tpc_metadata[4] == 0x00`, 64 KiB VLM)
//   - Zero `SW_L0CS` on stores, zero lane-swizzle macros, explicit `0` offset on `*_partial`, 0 spills
//   - Compact `.text` strictly < 16 KiB
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c sigmoid_mul_bf16.c -o sigmoid_mul_bf16.o
//
// Tensor 0 (attn):      BF16 [D, R, (B)]
// Tensor 1 (gate):      BF16 [D, R, (B)] (mode 0) or [2*D, R, (B)] (mode 1/2)
// Tensor 2 (out):       BF16 [D, R, (B)] (may alias attn)
// SRF 0 (gate_mode):    int  0 = separate, 1 = packed split [Q, gate], 2 = interleaved per-head
// SRF 1 (head_dim):     int  head width Hd for gate_mode == 2 (ignored in mode 0/1)

#include "../common/tpc_math_safe.h"

// Uses shared 3-step NR `TPC_SIGMOID_F32_QUAD` (fast 256-elem path) and `tpc_sigmoid_f32_safe`
// (tail path) from `tpc_math_safe.h` - single source of truth, 0 / 65,536 FP32 & BF16 bit diffs!

void main(tensor attn,
          tensor gate,
          tensor out,
          int gate_mode,
          int head_dim) {
  const int width   = get_dim_size(out, 0);
  const int rows    = get_dim_size(out, 1);
  const int g_width = get_dim_size(gate, 0);
  const int need_gw = (gate_mode == 0) ? width : (width << 1);
  if (width <= 0 || rows <= 0 || gate_mode < 0 || gate_mode > 2 ||
      g_width < need_gw || (gate_mode == 2 && head_dim <= 0)) {
    return;
  }

  const int5 begin  = get_index_space_offset();
  const int5 end    = begin + get_index_space_size();
  const int batches = s_i32_max(1, get_dim_size(out, 2));
  const int b_end   = s_i32_min(s_i32_max(end[2], (begin[2] == 0) ? 1 : begin[2]), batches);
  const int r_end   = s_i32_min(end[1], rows);
  const int t_end   = s_i32_min(end[0], (width + 127) >> 7);

  // Power-of-2 head_dim >= 128 guarantees every 128-element aligned tile stays within one head
  // and computes `g_col = (2 * (c / Hd) + 1) * Hd + (c % Hd)` in O(1) bit ops (even for odd tiles).
  const int hd_fast_p2 = (gate_mode == 2 && head_dim >= 128 &&
                          (head_dim & (head_dim - 1)) == 0) ? 1 : 0;
  const int hd_msk     = hd_fast_p2 ? (head_dim - 1) : 0;
  const int can_quad   = (gate_mode == 0 || gate_mode == 1 || hd_fast_p2) ? 1 : 0;
  const int fast_t_end = can_quad ? s_i32_min(t_end, width >> 7) : begin[0];

  #pragma clang loop unroll(disable)
  for (int b = begin[2]; b < b_end; ++b) {
    #pragma clang loop unroll(disable)
    for (int row = begin[1]; row < r_end; ++row) {
      int tile = begin[0];
      // 256-element 4-way interleaved pure-VPU sigmoid fast path (3-step NR, 0 spills, 0-ULP exact).
      #pragma clang loop unroll(disable)
      for (; tile + 1 < fast_t_end; tile += 2) {
        const int c0 = tile << 7;
        const int c1 = c0 + 128;
        int g0 = (gate_mode == 1) ? (c0 + width) : c0;
        int g1 = (gate_mode == 1) ? (c1 + width) : c1;
        if (hd_fast_p2) {
          g0 = ((c0 & ~hd_msk) << 1) + head_dim + (c0 & hd_msk);
          g1 = ((c1 & ~hd_msk) << 1) + head_dim + (c1 & hd_msk);
        }
        const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){g0, row, b, 0, 0}, gate, SW_L0CS);
        const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){g1, row, b, 0, 0}, gate, SW_L0CS);
        const bfloat128 a0b = v_bf16_ld_tnsr_b((int5){c0, row, b, 0, 0}, attn, SW_L0CS);
        const bfloat128 a1b = v_bf16_ld_tnsr_b((int5){c1, row, b, 0, 0}, attn, SW_L0CS);
        const float128 gf0 = v_convert_bf16_to_f32_all_b(g0b);
        const float128 gf1 = v_convert_bf16_to_f32_all_b(g1b);
        float64 s00, s01, s10, s11;
        TPC_SIGMOID_F32_QUAD(gf0.v1, gf0.v2, gf1.v1, gf1.v2, s00, s01, s10, s11);
        const float128 af0 = v_convert_bf16_to_f32_all_b(a0b);
        const float128 af1 = v_convert_bf16_to_f32_all_b(a1b);
        v_bf16_st_tnsr((int5){c0, row, b, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){af0.v1 * s00, af0.v2 * s01}, SW_RHNE));
        v_bf16_st_tnsr((int5){c1, row, b, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){af1.v1 * s10, af1.v2 * s11}, SW_RHNE));
      }
      // Tail / odd-tile / box0==1 / general head_dim fallback (exact same 3-step NR FP32 sequence).
      #pragma clang loop unroll(disable)
      for (; tile < t_end; ++tile) {
        int col = tile << 7;
        const int tile_end = s_i32_min(col + 128, width);
        #pragma clang loop unroll(disable)
        while (col < tile_end) {
          int valid = s_i32_min(64, tile_end - col);
          int g_col = (gate_mode == 1) ? (col + width) : col;
          if (gate_mode == 2) {
            int d_in_h = col;
            if (hd_fast_p2) {
              d_in_h = col & hd_msk;
              g_col = ((col & ~hd_msk) << 1) + head_dim + d_in_h;
            } else {
              int h = 0;
              #pragma clang loop unroll(disable)
              while (d_in_h >= head_dim) {
                d_in_h -= head_dim;
                h += 1;
              }
              g_col = (h * 2 + 1) * head_dim + d_in_h;
            }
            valid = s_i32_min(valid, head_dim - d_in_h);
          }
          const char cnt = (char)(valid - 1);
          const int5 ap = {col, row, b, 0, 0};
          const int5 gp = {g_col, row, b, 0, 0};
          const float64 af = convert_bfloat128_to_float128(
                                 v_bf16_ld_tnsr_partial_b(ap, attn, cnt, 0), SW_LINEAR)
                                 .v1;
          const float64 gf = convert_bfloat128_to_float128(
                                 v_bf16_ld_tnsr_partial_b(gp, gate, cnt, 0), SW_LINEAR)
                                 .v1;
          const float64 yf = af * tpc_sigmoid_f32_safe(gf);
          const bfloat128 obf =
              convert_float128_to_bfloat128((float128){yf, (float64)0.0f}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr_partial(ap, out, obf, cnt, 0);
          col += valid;
        }
      }
    }
  }
}
