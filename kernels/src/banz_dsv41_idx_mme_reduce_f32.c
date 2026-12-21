// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 FP8 Matrix-Engine DSA Indexer Reduction Kernel
// (`banz_dsv41_idx_mme_reduce_f32.c`).
//
// 24-TPC epilogue kernel consuming SRAM MME dot-product tiles `dots` (BF16 or FP32) from
// `Q_f8 x K_f8^T`, applying per-key FP32 dequantization, ReLU, per-head fused effective
// weights `w_eff[h, r] = (idx_w[h, r] * w_scale) * q_scale[h, r]`, head summation in FP32,
// and exact per-row causal masking (`s >= n_valid[r] -> -inf`) to emit `scores_out[S_act, R]`
// in BF16 matching the existing `idx_allreduce` + `idx_select` ABI:
//
//   scores_out[s_start + j, r] =
//       bf16( sum_{h=0..H-1} relu(dots[j, h, r] * k_scale[j]) * w_eff[h, r] )   if valid
//       -inf (BF16 0xFF80)                                                       otherwise
//
// Supports both `[S_tile, H, R_tile]` (default, 2D MME `[R_tile*H, 128] x [S_tile, 128]^T`)
// and `[S_tile, R_tile, H]` (`IDX_RED_FLAG_HEAD_OUTER`, B=H BGEMM) layouts via a single flag.
//
// Tensor ABI (6 tensors, t0..t5):
//   t0  dots        BF16 or FP32 [S_tile, H * R_tile]  MME dot-product tile (SRAM)
//   t1  k_scale     FP32         [S_tile]              per-key FP8 dequant scale (SRAM)
//   t2  w_eff       FP32         [H, R_pad]            fused (w * w_scale * q_scale)
//   t3  positions   I32          [R_total]             row positions (or n_valid if FLAG_POS_IS_NVALID)
//   t4  cand        I32          [MC, R_total]         candidate blocks (read only if use_cand==1)
//   t5  scores_out  BF16         [S_act, R_total]      output indexer scores (HBM)
//
// SRF ABI (9 scalars):
//   SRF 0  H_local   int   local indexer heads (1..32, typically 8)
//   SRF 1  r_start   int   starting query row of this R_tile (>= 0)
//   SRF 2  r_tile    int   query rows covered by `dots` (e.g. 64)
//   SRF 3  r_total   int   total valid query rows in `scores_out` (<= scores_out.dim1)
//   SRF 4  s_start   int   starting slot offset in `scores_out` (multiple of 128)
//   SRF 5  s_tile    int   slot width of `dots` (positive multiple of 128: 128/256/512/1024)
//   SRF 6  ratio     int   KV compression ratio (>= 1)
//   SRF 7  use_cand  int   0 = dense compressed slots, 1 = candidate-pruned slots
//   SRF 8  flags     int   bit0=HEAD_OUTER, bit1=DOTS_FP32, bit2=POS_IS_NVALID
//
// Index Space:
//   1D `{r_tile * (s_tile / 128), 1}` with `box0 = ceil(dim0 / 24)` across all 24 TPCs.
//
// Hardware Hygiene:
//   - Zero SFU LUTs, zero .rodata, 0 B static VLM, 128 B static SLM, < 16 KiB .text.
//   - Zero SW_L0CS on stores; zero runtime hardware integer division.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/common -c kernels/src/banz_dsv41_idx_mme_reduce_f32.c

#include "../common/tpc_math_safe.h"

#define IDX_RED_FLAG_HEAD_OUTER    (1 << 0)
#define IDX_RED_FLAG_DOTS_FP32     (1 << 1)
#define IDX_RED_FLAG_POS_IS_NVALID (1 << 2)

// 128 B static SLM cache for active row's per-head weights across 128-slot chunks (0 B VLM).
static __local__ float g_red_w[32];

static inline int idx_red_pow2_shift(int x) {
  if (x <= 0 || (x & (x - 1)) != 0) return -1;
  int sh = 0;
  int v = x;
#pragma clang loop unroll(disable)
  while (v > 1) {
    v >>= 1;
    sh += 1;
  }
  return sh;
}

typedef struct {
  int q;
  int r;
} IdxRedDivMod;

static inline IdxRedDivMod idx_red_div_nonneg(int x, int d, int sh) {
  IdxRedDivMod dm;
  if (sh >= 0) {
    dm.q = x >> sh;
    dm.r = x & (d - 1);
    return dm;
  }
  int q = 0;
  int r = x;
#pragma clang loop unroll(disable)
  while (r >= d) {
    r -= d;
    q += 1;
  }
  dm.q = q;
  dm.r = r;
  return dm;
}

static inline float64 idx_red_f32_bits(unsigned int bits) {
  const uint64 u = bits;
  return (float64)u;
}

// Computes the row's valid slot cutoff in [s_start, s_start + s_tile] for candidate-pruned
// layers using at most 1-2 boundary probes on interior/masked tiles and <= 8-step binary search
// on the single causal diagonal tile (replaces 16 scalar HBM loads per 128-slot chunk).
// Candidate blocks cand[0..k-1, r] are strictly ascending non-negative followed by -1 sentinels.
static inline int idx_red_cand_row_valid_s(int s_start,
                                           int s_tile,
                                           int r,
                                           int C,
                                           int mc,
                                           tensor cand) {
  if (C <= 0) return s_start;
  const int cg_lo = s_start >> 3;
  const int cg_end = (s_start + s_tile) >> 3;
  const int hi_lim = (mc < cg_end) ? mc : cg_end;
  if (cg_lo >= hi_lim) return s_start;

  if (cg_end <= mc) {
    const int cg_last = cg_end - 1;
    const int cb_last = s_i32_ld_g(gen_addr((int5){cg_last, r, 0, 0, 0}, cand));
    if (cb_last >= 0) {
      const int ci_last = cb_last << 3;
      if (ci_last < C) {
        const int rem = C - ci_last;
        return (cg_last << 3) + ((rem < 8) ? rem : 8);
      }
    }
  }

  const int cb_lo = s_i32_ld_g(gen_addr((int5){cg_lo, r, 0, 0, 0}, cand));
  if (cb_lo < 0 || (cb_lo << 3) >= C) return s_start;

  int lo = cg_lo;
  int hi = (cg_end <= mc) ? (cg_end - 1) : hi_lim;
  int last_cb = cb_lo;
#pragma clang loop unroll(disable)
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    const int cb = s_i32_ld_g(gen_addr((int5){mid, r, 0, 0, 0}, cand));
    if (cb >= 0 && (cb << 3) < C) {
      lo = mid;
      last_cb = cb;
    } else {
      hi = mid;
    }
  }
  const int rem = C - (last_cb << 3);
  return (lo << 3) + ((rem < 8) ? rem : 8);
}

void main(tensor dots,
          tensor k_scale,
          tensor w_eff,
          tensor positions,
          tensor cand,
          tensor scores_out,
          int H,
          int r_start,
          int r_tile,
          int r_total,
          int s_start,
          int s_tile,
          int ratio,
          int use_cand,
          int flags) {
  if (H < 1 || H > 32 || r_start < 0 || r_tile <= 0 || r_total <= 0) return;
  if (s_start < 0 || s_tile < 128 || (s_tile & 127) != 0 || (s_start & 127) != 0) return;
  if (ratio < 1 || (use_cand != 0 && use_cand != 1)) return;

  const int dots_w = (int)get_dim_size(dots, 0);
  const int dots_h = (int)get_dim_size(dots, 1);
  const int s_act = (int)get_dim_size(scores_out, 0);
  const int sc_rows = (int)get_dim_size(scores_out, 1);
  const int pos_rows = (int)get_dim_size(positions, 0);
  if (dots_w < s_tile || dots_h < H * r_tile) return;
  if ((int)get_dim_size(k_scale, 0) < s_tile) return;
  if ((int)get_dim_size(w_eff, 0) < H || (int)get_dim_size(w_eff, 1) < r_start + r_tile) return;
  if (s_act < 128 || (s_act & 127) != 0) return;

  const int head_outer = (flags & IDX_RED_FLAG_HEAD_OUTER) != 0;
  const int dots_is_f32 = (flags & IDX_RED_FLAG_DOTS_FP32) != 0;
  const int pos_is_nvalid = (flags & IDX_RED_FLAG_POS_IS_NVALID) != 0;
  const int cand_active = (!pos_is_nvalid && use_cand != 0) ? 1 : 0;
  const int mc = cand_active ? (int)get_dim_size(cand, 0) : 0;
  const int cand_rows = cand_active ? (int)get_dim_size(cand, 1) : 0;
  if (cand_active != 0 && (mc < 1 || cand_rows < 1)) return;

  int r_lim = r_total;
  if (r_lim > sc_rows) r_lim = sc_rows;
  if (r_lim > pos_rows) r_lim = pos_rows;
  if (cand_active != 0 && r_lim > cand_rows) r_lim = cand_rows;

  const int n_chunks = s_tile >> 7;
  const int total_items = r_tile * n_chunks;
  const int5 off = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int idx_begin = off[0];
  int idx_end = off[0] + sz[0];
  if (idx_end > total_items) idx_end = total_items;
  if (idx_begin >= idx_end) return;

  const int chunks_sh = idx_red_pow2_shift(n_chunks);
  const int ratio_sh = idx_red_pow2_shift(ratio);
  const float64 zf = (float64)0.0f;
  const float64 neg_inf = idx_red_f32_bits(0xFF800000u);
  const bfloat128 neg_inf_bf = convert_float128_to_bfloat128(
      (float128){neg_inf, neg_inf}, SW_LINEAR | SW_RHNE);
  const int64 lane0 = (int64)read_lane_id_4b_b();
  const int64 lane1 = lane0 + 64;

  const int dot_stride = head_outer ? r_tile : 1;
  const IdxRedDivMod dm0 = idx_red_div_nonneg(idx_begin, n_chunks, chunks_sh);
  int rl = dm0.q;
  int chunk = dm0.r;
  int last_rl = -1;
  int row_valid = 0;
  int row_valid_s = 0;

#pragma clang loop unroll(disable)
  for (int idx = idx_begin; idx < idx_end;) {
    const int r = r_start + rl;
    if (rl != last_rl) {
      last_rl = rl;
      row_valid = 0;
      row_valid_s = s_start;
      if (r < r_lim) {
        const int pv = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pv >= 0) {
          row_valid = 1;
          const int row_reach =
              pos_is_nvalid ? pv : idx_red_div_nonneg(pv + 1, ratio, ratio_sh).q;
          row_valid_s =
              cand_active
                  ? idx_red_cand_row_valid_s(s_start, s_tile, r, row_reach, mc, cand)
                  : row_reach;
#pragma clang loop unroll(disable)
          for (int h = 0; h < H; ++h) {
            g_red_w[h] = s_f32_ld_g(gen_addr((int5){h, r, 0, 0, 0}, w_eff));
          }
        }
      }
    }

    const int s_loc = chunk << 7;
    const int s_global = s_start + s_loc;
    const int can_pair = (!dots_is_f32 && (idx + 1 < idx_end) && (chunk + 1 < n_chunks) &&
                          (s_global + 256 <= s_act))
                             ? 1
                             : 0;

    if (can_pair != 0) {
      if (row_valid != 0) {
        const int rem0 = row_valid_s - s_global;
        if (rem0 <= 0) {
          v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, neg_inf_bf, 0);
          v_bf16_st_tnsr((int5){s_global + 128, r, 0, 0, 0}, scores_out, neg_inf_bf, 0);
          idx += 2;
          chunk += 2;
          if (chunk >= n_chunks) {
            chunk = 0;
            rl += 1;
          }
          continue;
        }
        const int rem1 = rem0 - 128;
        if (rem1 > 0) {
          const int tile_nv1 = (rem1 >= 128) ? 128 : rem1;
          const float64 ksc0 = v_f32_ld_tnsr_b((int5){s_loc, 0, 0, 0, 0}, k_scale, 0);
          const float64 ksc1 = v_f32_ld_tnsr_b((int5){s_loc + 64, 0, 0, 0, 0}, k_scale, 0);
          const float64 ksc2 = v_f32_ld_tnsr_b((int5){s_loc + 128, 0, 0, 0, 0}, k_scale, 0);
          const float64 ksc3 = v_f32_ld_tnsr_b((int5){s_loc + 192, 0, 0, 0, 0}, k_scale, 0);
          float64 acc0 = zf;
          float64 acc1 = zf;
          float64 acc2 = zf;
          float64 acc3 = zf;

          int dot_row = head_outer ? rl : (rl * H);
          bfloat128 raw0 = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
          bfloat128 raw1 = v_bf16_ld_tnsr_b((int5){s_loc + 128, dot_row, 0, 0, 0}, dots, 0);

#pragma clang loop unroll(disable)
          for (int h = 0; h < H - 1; ++h) {
            const float128 df0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
            const float128 df1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
            dot_row += dot_stride;
            raw0 = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
            raw1 = v_bf16_ld_tnsr_b((int5){s_loc + 128, dot_row, 0, 0, 0}, dots, 0);
            const float64 wv = (float64)g_red_w[h];
            const float64 p0 = df0.v1 * ksc0;
            const float64 p1 = df0.v2 * ksc1;
            const float64 p2 = df1.v1 * ksc2;
            const float64 p3 = df1.v2 * ksc3;
            const float64 r0 = v_f32_max_b(p0, zf);
            const float64 r1 = v_f32_max_b(p1, zf);
            const float64 r2 = v_f32_max_b(p2, zf);
            const float64 r3 = v_f32_max_b(p3, zf);
            acc0 = v_f32_mac_b(r0, wv, acc0, 0);
            acc1 = v_f32_mac_b(r1, wv, acc1, 0);
            acc2 = v_f32_mac_b(r2, wv, acc2, 0);
            acc3 = v_f32_mac_b(r3, wv, acc3, 0);
          }

          {
            const float128 df0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
            const float128 df1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
            const float64 wv = (float64)g_red_w[H - 1];
            const float64 p0 = df0.v1 * ksc0;
            const float64 p1 = df0.v2 * ksc1;
            const float64 p2 = df1.v1 * ksc2;
            const float64 p3 = df1.v2 * ksc3;
            const float64 r0 = v_f32_max_b(p0, zf);
            const float64 r1 = v_f32_max_b(p1, zf);
            const float64 r2 = v_f32_max_b(p2, zf);
            const float64 r3 = v_f32_max_b(p3, zf);
            acc0 = v_f32_mac_b(r0, wv, acc0, 0);
            acc1 = v_f32_mac_b(r1, wv, acc1, 0);
            acc2 = v_f32_mac_b(r2, wv, acc2, 0);
            acc3 = v_f32_mac_b(r3, wv, acc3, 0);
          }

          if (tile_nv1 < 128) {
            acc2 = v_f32_sel_less_i32_b(lane0, tile_nv1, acc2, neg_inf);
            acc3 = v_f32_sel_less_i32_b(lane1, tile_nv1, acc3, neg_inf);
          }

          const bfloat128 out0 = convert_float128_to_bfloat128(
              (float128){acc0, acc1}, SW_LINEAR | SW_RHNE);
          const bfloat128 out1 = convert_float128_to_bfloat128(
              (float128){acc2, acc3}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, out0, 0);
          v_bf16_st_tnsr((int5){s_global + 128, r, 0, 0, 0}, scores_out, out1, 0);

          idx += 2;
          chunk += 2;
          if (chunk >= n_chunks) {
            chunk = 0;
            rl += 1;
          }
          continue;
        }
      } else {
        idx += 2;
        chunk += 2;
        if (chunk >= n_chunks) {
          chunk = 0;
          rl += 1;
        }
        continue;
      }
    }

    if (row_valid != 0 && s_global + 128 <= s_act) {
      const int rem = row_valid_s - s_global;
      const int tile_nv = (rem <= 0) ? 0 : ((rem >= 128) ? 128 : rem);

      if (tile_nv <= 0) {
        v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, neg_inf_bf, 0);
      } else {
        const float64 ksc0 = v_f32_ld_tnsr_b((int5){s_loc, 0, 0, 0, 0}, k_scale, 0);
        const float64 ksc1 = v_f32_ld_tnsr_b((int5){s_loc + 64, 0, 0, 0, 0}, k_scale, 0);
        float64 acc0 = zf;
        float64 acc1 = zf;
        int dot_row = head_outer ? rl : (rl * H);

        if (!dots_is_f32) {
          bfloat128 raw = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
#pragma clang loop unroll(disable)
          for (int h = 0; h < H - 1; ++h) {
            const float128 df = convert_bfloat128_to_float128(raw, SW_LINEAR);
            dot_row += dot_stride;
            raw = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
            const float64 wv = (float64)g_red_w[h];
            acc0 = v_f32_mac_b(v_f32_max_b(df.v1 * ksc0, zf), wv, acc0, 0);
            acc1 = v_f32_mac_b(v_f32_max_b(df.v2 * ksc1, zf), wv, acc1, 0);
          }
          {
            const float128 df = convert_bfloat128_to_float128(raw, SW_LINEAR);
            const float64 wv = (float64)g_red_w[H - 1];
            acc0 = v_f32_mac_b(v_f32_max_b(df.v1 * ksc0, zf), wv, acc0, 0);
            acc1 = v_f32_mac_b(v_f32_max_b(df.v2 * ksc1, zf), wv, acc1, 0);
          }
        } else {
#pragma clang loop unroll(disable)
          for (int h = 0; h < H; ++h) {
            const float64 d0 = v_f32_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
            const float64 d1 = v_f32_ld_tnsr_b((int5){s_loc + 64, dot_row, 0, 0, 0}, dots, 0);
            dot_row += dot_stride;
            const float64 wv = (float64)g_red_w[h];
            acc0 = v_f32_mac_b(v_f32_max_b(d0 * ksc0, zf), wv, acc0, 0);
            acc1 = v_f32_mac_b(v_f32_max_b(d1 * ksc1, zf), wv, acc1, 0);
          }
        }

        if (tile_nv < 128) {
          acc0 = v_f32_sel_less_i32_b(lane0, tile_nv, acc0, neg_inf);
          acc1 = v_f32_sel_less_i32_b(lane1, tile_nv, acc1, neg_inf);
        }

        const bfloat128 out_bf = convert_float128_to_bfloat128(
            (float128){acc0, acc1}, SW_LINEAR | SW_RHNE);
        v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, out_bf, 0);
      }
    }

    idx += 1;
    chunk += 1;
    if (chunk == n_chunks) {
      chunk = 0;
      rl += 1;
    }
  }
}
