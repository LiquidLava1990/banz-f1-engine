// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 Exact BF16 Matrix-Engine DSA Indexer Epilogue Kernel
// (`banz_dsv41_idx_mme_reduce_bf16.c`).
//
// 24-TPC epilogue kernel consuming SRAM BF16 (or FP32) MME dot-product tiles `dots` from
// `idx_q [R_tile*H, 128] x k_tile [S_tile, 128]^T` and reproducing the EXACT 0-ULP math of
// `banz_dsv41_idx_score_bf16.c`:
//
//   w_eff[h, r]  = bf16_rhne( f32(idx_w[h, r]) * w_scale )
//   dot_b[s,h,r] = bf16_rhne( dots[s, r_loc * H + h] )   (already BF16 when DOTS_FP32 == 0)
//   term[s,h,r]  = bf16_rhne( relu(dot_b[s, h, r]) * w_eff[h, r] )
//   score[s, r]  = bf16_rhne( sum_{h=0..H-1} f32(term[s, h, r]) )   if s < nv(r)
//                  -inf (BF16 0xFF80)                                if s >= nv(r)
//
// Also supports `IDX_BF16_FLAG_FILL_NEGINF` (fills `[s_start, s_start + s_tile)` with `-inf`
// for all active rows `positions[r] >= 0` in `[r_start, r_start + r_tile)` without reading
// `dots` or `idx_w`, enabling zero-MME causal upper-triangle tile skipping).
//
// Tensor ABI (5 tensors, t0..t4):
//   t0  dots        BF16 or FP32 [S_tile, H * R_tile]  MME dot-product tile (SRAM; unread if FILL_NEGINF)
//   t1  idx_w       BF16 or FP32 [H, R_total]          unscaled indexer head weights (HBM; unread if FILL_NEGINF)
//   t2  positions   I32          [R_total]             token positions (< 0: padding row untouched)
//   t3  cand        I32          [MC, R_total]         candidate blocks (read only if use_cand == 1)
//   t4  scores_out  BF16         [S_act, R_total]      output indexer scores (HBM)
//
// SRF ABI (10 scalars):
//   SRF 0  H         int    local indexer heads (1..32, typically 8 or 32)
//   SRF 1  r_start   int    starting query row of this R_tile (>= 0)
//   SRF 2  r_tile    int    query rows covered by `dots` (e.g. 64, 128, 256)
//   SRF 3  r_total   int    total valid query rows in `scores_out` (<= scores_out.dim1)
//   SRF 4  s_start   int    starting slot offset in `scores_out` (multiple of 128)
//   SRF 5  s_tile    int    slot width of this launch (positive multiple of 128)
//   SRF 6  ratio     int    KV compression ratio (>= 1)
//   SRF 7  use_cand  int    0 = dense compressed slots, 1 = candidate-pruned slots
//   SRF 8  w_scale   float  softmax_scale * index_n_heads^-0.5
//   SRF 9  flags     int    bit0=HEAD_OUTER, bit1=DOTS_FP32, bit2=W_FP32,
//                           bit3=POS_IS_NVALID, bit4=FILL_NEGINF, bit5=ACCUM_BF16
//
// Index Space:
//   1D `{r_tile * (s_tile / 128), 1}` with `box0 = ceil(dim0 / 24)` across all 24 TPCs.
//
// Hardware Hygiene:
//   - .text < 16 KiB, .rodata == 0 B, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 B static VLM, 128 B static SLM, 0 VRF spills, 0 host-PCIe stores,
//     0 SW_L0CS on stores, 0 runtime hardware integer division.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/common -c kernels/src/banz_dsv41_idx_mme_reduce_bf16.c

#include "../common/tpc_math_safe.h"

#define IDX_BF16_FLAG_HEAD_OUTER    (1 << 0)
#define IDX_BF16_FLAG_DOTS_FP32     (1 << 1)
#define IDX_BF16_FLAG_W_FP32        (1 << 2)
#define IDX_BF16_FLAG_POS_IS_NVALID (1 << 3)
#define IDX_BF16_FLAG_FILL_NEGINF   (1 << 4)
#define IDX_BF16_FLAG_ACCUM_BF16    (1 << 5)

// 128 B static SLM cache for active row's bf16-rounded effective head weights (0 B VLM).
static __local__ float g_ir_w[32];

typedef struct {
  int q;
  int r;
} IdxBf16DivMod;

static inline int idx_bf16_pow2_shift(int x) {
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

static inline IdxBf16DivMod idx_bf16_div_nonneg(int x, int d, int sh) {
  IdxBf16DivMod dm;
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

static inline float64 idx_bf16_f32_bits(unsigned int bits) {
  const uint64 u = bits;
  return (float64)u;
}

// Scalar exact IEEE-754 FP32 -> BF16 RHNE -> FP32 (bit-exact with HW SW_RHNE).
static inline float idx_bf16_scalar_round(float x) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = x;
  const unsigned int ab = v.u & 0x7FFFFFFFu;
  if (ab > 0x7F800000u) {
    v.u = (v.u | 0x00400000u) & 0xFFFF0000u;
    return v.f;
  }
  if (ab == 0x7F800000u) {
    return v.f;
  }
  const unsigned int r = v.u + 0x7FFFu + ((v.u >> 16) & 1u);
  v.u = r & 0xFFFF0000u;
  return v.f;
}

static inline float idx_bf16_load_w_scalar(tensor idx_w, int h, int r, int w_is_f32) {
  if (w_is_f32 != 0) {
    return s_f32_ld_g(gen_addr((int5){h, r, 0, 0, 0}, idx_w));
  }
  const unsigned short b16 = s_u16_ld_g(gen_addr((int5){h, r, 0, 0, 0}, idx_w));
  union {
    float f;
    unsigned int u;
  } v;
  v.u = ((unsigned int)b16) << 16;
  return v.f;
}

static inline float128 idx_bf16_vec_round(float64 v0, float64 v1) {
  const bfloat128 b = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR);
}

// Exact valid slot cutoff in [s_start, s_start + s_tile] for candidate-pruned layers.
static inline int idx_bf16_cand_row_valid_s(int s_start,
                                            int s_tile,
                                            int r,
                                            int C,
                                            int mc,
                                            tensor cand) {
  if (C <= 0) return s_start;
  const int cg_lo  = s_start >> 3;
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
          tensor idx_w,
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
          float w_scale,
          int flags) {
  if (H < 1 || H > 32 || r_start < 0 || r_tile <= 0 || r_total <= 0) return;
  if (s_start < 0 || s_tile < 128 || (s_tile & 127) != 0 || (s_start & 127) != 0) return;
  if (ratio < 1 || (use_cand != 0 && use_cand != 1)) return;

  const int head_outer    = (flags & IDX_BF16_FLAG_HEAD_OUTER) != 0;
  const int dots_is_f32   = (flags & IDX_BF16_FLAG_DOTS_FP32) != 0;
  const int w_is_f32      = (flags & IDX_BF16_FLAG_W_FP32) != 0;
  const int pos_is_nvalid = (flags & IDX_BF16_FLAG_POS_IS_NVALID) != 0;
  const int fill_neginf   = (flags & IDX_BF16_FLAG_FILL_NEGINF) != 0;
  const int accum_bf16    = (flags & IDX_BF16_FLAG_ACCUM_BF16) != 0;

  const int s_act    = (int)get_dim_size(scores_out, 0);
  const int sc_rows  = (int)get_dim_size(scores_out, 1);
  const int pos_rows = (int)get_dim_size(positions, 0);
  if (s_act < 128 || (s_act & 127) != 0) return;

  if (fill_neginf == 0) {
    if ((int)get_dim_size(dots, 0) < s_tile || (int)get_dim_size(dots, 1) < H * r_tile) return;
    if ((int)get_dim_size(idx_w, 0) < H || (int)get_dim_size(idx_w, 1) < r_start + r_tile) return;
  }

  const int cand_active = (fill_neginf == 0 && !pos_is_nvalid && use_cand != 0) ? 1 : 0;
  const int mc          = cand_active ? (int)get_dim_size(cand, 0) : 0;
  const int cand_rows   = cand_active ? (int)get_dim_size(cand, 1) : 0;
  if (cand_active != 0 && (mc < 1 || cand_rows < 1)) return;

  int r_lim = r_total;
  if (r_lim > sc_rows) r_lim = sc_rows;
  if (r_lim > pos_rows) r_lim = pos_rows;
  if (cand_active != 0 && r_lim > cand_rows) r_lim = cand_rows;

  const int n_chunks    = s_tile >> 7;
  const int total_items = r_tile * n_chunks;
  const int5 off        = get_index_space_offset();
  const int5 sz         = get_index_space_size();
  const int idx_begin   = off[0];
  int idx_end           = off[0] + sz[0];
  if (idx_end > total_items) idx_end = total_items;
  if (idx_begin >= idx_end) return;

  const int chunks_sh        = idx_bf16_pow2_shift(n_chunks);
  const int ratio_sh         = idx_bf16_pow2_shift(ratio);
  const float64 zf           = (float64)0.0f;
  const float64 neg_inf      = idx_bf16_f32_bits(0xFF800000u);
  const bfloat128 neg_inf_bf = convert_float128_to_bfloat128(
      (float128){neg_inf, neg_inf}, SW_LINEAR | SW_RHNE);
  const int64 lane0          = (int64)read_lane_id_4b_b();
  const int64 lane1          = lane0 + 64;
  const int dot_stride       = head_outer ? r_tile : 1;

  const IdxBf16DivMod dm0 = idx_bf16_div_nonneg(idx_begin, n_chunks, chunks_sh);
  int rl          = dm0.q;
  int chunk       = dm0.r;
  int last_rl     = -1;
  int row_valid   = 0;
  int row_valid_s = 0;

#pragma clang loop unroll(disable)
  for (int idx = idx_begin; idx < idx_end; ++idx) {
    const int r = r_start + rl;
    if (rl != last_rl) {
      last_rl     = rl;
      row_valid   = 0;
      row_valid_s = s_start;
      if (r < r_lim) {
        const int pv = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pv >= 0) {
          row_valid = 1;
          if (fill_neginf == 0) {
            const int row_reach =
                pos_is_nvalid ? pv : idx_bf16_div_nonneg(pv + 1, ratio, ratio_sh).q;
            row_valid_s =
                cand_active
                    ? idx_bf16_cand_row_valid_s(s_start, s_tile, r, row_reach, mc, cand)
                    : row_reach;
#pragma clang loop unroll(disable)
            for (int h = 0; h < H; ++h) {
              const float wf = idx_bf16_load_w_scalar(idx_w, h, r, w_is_f32);
              g_ir_w[h] = idx_bf16_scalar_round(wf * w_scale);
            }
          }
        }
      }
    }

    const int s_loc    = chunk << 7;
    const int s_global = s_start + s_loc;

    if (row_valid != 0 && s_global + 128 <= s_act) {
      if (fill_neginf != 0) {
        v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, neg_inf_bf, 0);
      } else {
        const int rem     = row_valid_s - s_global;
        const int tile_nv = (rem <= 0) ? 0 : ((rem >= 128) ? 128 : rem);

        if (tile_nv <= 0) {
          if (!accum_bf16) {
            v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out, neg_inf_bf, 0);
          }
        } else {
          float64 acc0 = zf, acc1 = zf;
          int dot_row = head_outer ? rl : (rl * H);

          if (!dots_is_f32) {
            bfloat128 raw = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
#pragma clang loop unroll(disable)
            for (int h = 0; h < H; ++h) {
              const float128 df = convert_bfloat128_to_float128(raw, SW_LINEAR);
              if (h + 1 < H) {
                dot_row += dot_stride;
                raw = v_bf16_ld_tnsr_b((int5){s_loc, dot_row, 0, 0, 0}, dots, 0);
              }
              const float64 wv  = (float64)g_ir_w[h];
              const float128 tf = idx_bf16_vec_round(v_f32_max_b(df.v1, zf) * wv,
                                                     v_f32_max_b(df.v2, zf) * wv);
              acc0 = acc0 + tf.v1;
              acc1 = acc1 + tf.v2;
            }
          } else {
#pragma clang loop unroll(disable)
            for (int h = 0; h < H; ++h) {
              const float64 d0  = v_f32_ld_tnsr_b((int5){s_loc,      dot_row, 0, 0, 0}, dots, 0);
              const float64 d1  = v_f32_ld_tnsr_b((int5){s_loc + 64, dot_row, 0, 0, 0}, dots, 0);
              dot_row += dot_stride;
              const float128 db = idx_bf16_vec_round(d0, d1);
              const float64 wv  = (float64)g_ir_w[h];
              const float128 tf = idx_bf16_vec_round(v_f32_max_b(db.v1, zf) * wv,
                                                     v_f32_max_b(db.v2, zf) * wv);
              acc0 = acc0 + tf.v1;
              acc1 = acc1 + tf.v2;
            }
          }

          if (accum_bf16) {
            const bfloat128 prev_b = v_bf16_ld_tnsr_b((int5){s_global, r, 0, 0, 0}, scores_out, 0);
            const float128 prev_f  = convert_bfloat128_to_float128(prev_b, SW_LINEAR);
            const float128 cur_f   = idx_bf16_vec_round(acc0, acc1);
            acc0 = prev_f.v1 + cur_f.v1;
            acc1 = prev_f.v2 + cur_f.v2;
          }

          if (tile_nv < 128) {
            acc0 = v_f32_sel_less_i32_b(lane0, tile_nv, acc0, neg_inf);
            acc1 = v_f32_sel_less_i32_b(lane1, tile_nv, acc1, neg_inf);
          }

          v_bf16_st_tnsr((int5){s_global, r, 0, 0, 0}, scores_out,
                         convert_float128_to_bfloat128((float128){acc0, acc1}, SW_LINEAR | SW_RHNE), 0);
        }
      }
    }

    chunk += 1;
    if (chunk == n_chunks) {
      chunk = 0;
      rl += 1;
    }
  }
}
