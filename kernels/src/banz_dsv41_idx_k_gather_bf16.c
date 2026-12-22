// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 BF16 Matrix-Engine DSA Indexer Key Gather & Candidate Probe
// (`banz_dsv41_idx_k_gather_bf16.c`).
//
// Two-mode 24-TPC kernel feeding exact BF16 MME indexer dot products
// (`idx_q [R_tile*H, 128] x k_tile [S_tile, 128]^T -> dots_bf16 [S_tile, R_tile*H]`):
//
//   Mode 0 (`IDX_KG_MODE_GATHER_BF16`, grid `{S_tile, 1}`):
//     - Gathers active paged indexer keys from `keys_pool` BF16 `[128, blk_size, 1, num_blks]`
//       via `block_tables` I32 `[MB, R_bt]` (and optional `cand` I32 `[MC, R_bt]` when
//       `IDX_KG_FLAG_USE_CAND` is set) for slot window `[s_start, s_start + s_tile)`.
//     - Writes contiguous BF16 keys into SRAM `k_out` BF16 `[128, s_tile]` with 4-key unrolled
//       loads and 4-key lookahead prefetch (reusing the `kv_gather` streaming pattern).
//     - Out-of-range or invalid slots emit exact BF16 `+0.0f`.
//
//   Mode 1 (`IDX_KG_MODE_CHECK_CAND`, grid `{24, 1}`):
//     - 24-TPC SIMD verifier checking that `cand` I32 `[MC, R]` is prefix-uniform across all
//       active rows `[0..ref_row]` (where `ref_row` is the last row with `positions[r] >= 0`).
//     - Writes one 256B cache-line-disjoint status vector per TPC (`probe_res` I32 `[64, 24]`):
//       lane0=tag, lane1=ok (1 or 0), lane2=ref_row, lane3=MC.
//
// Tensor ABI (4 tensors, t0..t3):
//   t0  src_data   Mode 0: keys_pool BF16 [128, B, 1, N] | Mode 1: positions I32 [R]
//   t1  src_bt     Mode 0: block_tables I32 [MB, R_bt]   | Mode 1: unused
//   t2  src_cand   Mode 0: cand I32 [MC, R_bt] (opt)     | Mode 1: cand I32 [MC, R]
//   t3  dst_out    Mode 0: k_out BF16 [128, S_tile]      | Mode 1: probe_res I32 [64, 24]
//
// SRF ABI (6 scalars):
//   SRF 0  mode     int  0 = gather_k_bf16, 1 = check_cand
//   SRF 1  p1       int  Mode 0: s_start (>= 0)     | Mode 1: MC (>= 1)
//   SRF 2  p2       int  Mode 0: s_tile (> 0)       | Mode 1: R (>= 1)
//   SRF 3  p3       int  Mode 0: s_valid_max (>= 0) | Mode 1: tag (non-zero)
//   SRF 4  bt_row   int  Mode 0: block_tables/cand row | Mode 1: unused (0)
//   SRF 5  flags    int  Mode 0: bit0=USE_CAND      | Mode 1: unused (0)
//
// Hardware Hygiene:
//   - .text < 16 KiB, .rodata == 0 B, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 B static VLM, 0 B static SLM, 0 VRF spills, 0 host-PCIe stores,
//     0 SW_L0CS on stores, 0 runtime hardware integer division.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/common -c kernels/src/banz_dsv41_idx_k_gather_bf16.c

#include "../common/tpc_math_safe.h"

#define IDX_KG_MODE_GATHER_BF16 0
#define IDX_KG_MODE_CHECK_CAND  1

#define IDX_KG_FLAG_USE_CAND    (1 << 0)

#define IDX_KG_SWAP_GRP                                                                     \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

typedef struct {
  int q;
  int r;
} IdxKgDivMod;

static inline int idx_kg_pow2_shift(int x) {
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

static inline IdxKgDivMod idx_kg_div_nonneg(int x, int d, int sh) {
  IdxKgDivMod dm;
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

static inline uchar256 idx_kg_xor_mask(unsigned int bit) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  return (uchar256)((128u + (g ^ bit)) * 0x01010101u);
}

static inline int64 idx_kg_red_max_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, IDX_KG_SWAP_GRP, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 idx_kg_red_min_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, IDX_KG_SWAP_GRP, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline uint64 idx_kg_red_or_u32(uint64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x | v_u32_mov_group_b(x, 0xFFFFFFFFu, IDX_KG_SWAP_GRP, 0);
  x = x | v_u32_shuffle_b(x, m4, 0, 0);
  x = x | v_u32_shuffle_b(x, m2, 0, 0);
  x = x | v_u32_shuffle_b(x, m1, 0, 0);
  return x;
}

#ifdef IDX_KG_FP4  // keys_pool U8 [256, lines, 1, pages]: bsz and kvq_tab are the gather's
#define IDX_KG_KEY_DIM KVQ_LINE
#define IDX_KG_LD_KEY(PB, BOFF) kvq_ld_key(keys_pool, (BOFF), (PB), bsz, kvq_tab)
#else
#define IDX_KG_KEY_DIM 128
#ifdef __TPC__
#define IDX_KG_LD_KEY(PB, BOFF) \
  v_bf16_ld_tnsr_b((int5){0, (BOFF), 0, (PB), 0}, keys_pool, SW_L0CS)
#else
#define IDX_KG_LD_KEY(PB, BOFF) v_bf16_ld_tnsr_b((int5){0, (BOFF), 0, (PB), 0}, keys_pool)
#endif
#endif

#define IDX_KG_RESOLVE(J_VAL, V_OUT, PB_OUT, BOFF_OUT)                                       \
  do {                                                                                       \
    const int _s = s_start + (J_VAL);                                                        \
    int _ci = _s;                                                                            \
    if (use_cand != 0) {                                                                     \
      const int _g = _s >> 3;                                                                \
      if (_g >= mc) {                                                                        \
        _ci = -1;                                                                            \
      } else {                                                                               \
        if (_g != last_g) {                                                                  \
          cached_cb = s_i32_ld_g(gen_addr((int5){_g, cand_r, 0, 0, 0}, cand));               \
          last_g = _g;                                                                       \
        }                                                                                    \
        _ci = (cached_cb < 0) ? -1 : ((cached_cb << 3) + (_s & 7));                          \
      }                                                                                      \
    }                                                                                        \
    int _v = (_ci >= 0 && _ci < s_valid_max) ? 1 : 0;                                        \
    int _bo = 0;                                                                             \
    int _pb = -1;                                                                            \
    if (_v != 0) {                                                                           \
      const IdxKgDivMod _dm = idx_kg_div_nonneg(_ci, bsz, bsz_sh);                           \
      const int _lb = _dm.q;                                                                 \
      _bo = _dm.r;                                                                           \
      if (_lb < 0 || _lb >= mb) {                                                            \
        _v = 0;                                                                              \
      } else {                                                                               \
        if (_lb != last_lb) {                                                                \
          cached_pb = s_i32_ld_g(gen_addr((int5){_lb, bt_r, 0, 0, 0}, block_tables));        \
          last_lb = _lb;                                                                     \
        }                                                                                    \
        _pb = cached_pb;                                                                     \
        if (_pb < 0 || _pb >= num_blks) _v = 0;                                              \
      }                                                                                      \
    }                                                                                        \
    (V_OUT) = _v;                                                                            \
    (PB_OUT) = _pb;                                                                          \
    (BOFF_OUT) = _bo;                                                                        \
  } while (0)

static void idx_kg_run_gather(tensor keys_pool,
                              tensor block_tables,
                              tensor cand,
                              tensor k_out,
                              int s_start,
                              int s_tile,
                              int s_valid_max,
                              int bt_row,
                              int flags) {
  if (s_start < 0 || s_tile <= 0) return;
#ifdef IDX_KG_FP4
  const int bsz      = kvq_key_rows(keys_pool);
  const bfloat128 kvq_tab = kvq_table(KVQ_KEY_HALF);
#else
  const int bsz      = (int)get_dim_size(keys_pool, 1);
#endif
  const int num_blks = (int)get_dim_size(keys_pool, 3);
  const int mb       = (int)get_dim_size(block_tables, 0);
  const int bt_rows  = (int)get_dim_size(block_tables, 1);
  if ((int)get_dim_size(keys_pool, 0) != IDX_KG_KEY_DIM || bsz < 1 || num_blks < 1 || mb < 1 || bt_rows < 1) {
    return;
  }
  if ((int)get_dim_size(k_out, 0) != 128 || (int)get_dim_size(k_out, 1) < s_tile) return;

  const int use_cand  = (flags & IDX_KG_FLAG_USE_CAND) != 0;
  const int mc        = use_cand ? (int)get_dim_size(cand, 0) : 0;
  const int cand_rows = use_cand ? (int)get_dim_size(cand, 1) : 0;
  if (use_cand != 0 && (mc < 1 || cand_rows < 1)) return;

  int bt_r = bt_row;
  if (bt_r < 0) bt_r = 0;
  if (bt_r >= bt_rows) bt_r = bt_rows - 1;
  int cand_r = bt_row;
  if (use_cand != 0) {
    if (cand_r < 0) cand_r = 0;
    if (cand_r >= cand_rows) cand_r = cand_rows - 1;
  }

  const int5 off = get_index_space_offset();
  const int5 sz  = get_index_space_size();
  const int j_begin = off[0];
  int j_end = off[0] + sz[0];
  if (j_end > s_tile) j_end = s_tile;
  if (j_begin >= j_end) return;

  const int bsz_sh = idx_kg_pow2_shift(bsz);
  const bfloat128 zb = (bfloat128)(bf16)0.0f;

  int last_g    = -1;
  int cached_cb = -1;
  int last_lb   = -1;
  int cached_pb = -1;

  int j = j_begin;
#pragma clang loop unroll(disable)
  for (; j + 4 <= j_end; j += 4) {
    int vv[4];
    int pp[4];
    int bb[4];
#pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
      int vk, pbk, bok;
      IDX_KG_RESOLVE(j + k, vk, pbk, bok);
      vv[k] = vk;
      pp[k] = pbk;
      bb[k] = bok;
    }

    if ((vv[0] & vv[1] & vv[2] & vv[3]) != 0) {
      const bfloat128 r0 = IDX_KG_LD_KEY(pp[0], bb[0]);
      const bfloat128 r1 = IDX_KG_LD_KEY(pp[1], bb[1]);
      const bfloat128 r2 = IDX_KG_LD_KEY(pp[2], bb[2]);
      const bfloat128 r3 = IDX_KG_LD_KEY(pp[3], bb[3]);
      v_bf16_st_tnsr((int5){0, j,     0, 0, 0}, k_out, r0, 0);
      v_bf16_st_tnsr((int5){0, j + 1, 0, 0, 0}, k_out, r1, 0);
      v_bf16_st_tnsr((int5){0, j + 2, 0, 0, 0}, k_out, r2, 0);
      v_bf16_st_tnsr((int5){0, j + 3, 0, 0, 0}, k_out, r3, 0);
    } else if ((vv[0] | vv[1] | vv[2] | vv[3]) == 0) {
      v_bf16_st_tnsr((int5){0, j,     0, 0, 0}, k_out, zb, 0);
      v_bf16_st_tnsr((int5){0, j + 1, 0, 0, 0}, k_out, zb, 0);
      v_bf16_st_tnsr((int5){0, j + 2, 0, 0, 0}, k_out, zb, 0);
      v_bf16_st_tnsr((int5){0, j + 3, 0, 0, 0}, k_out, zb, 0);
    } else {
#pragma clang loop unroll(disable)
      for (int k = 0; k < 4; ++k) {
        const bfloat128 rv = (vv[k] != 0) ? IDX_KG_LD_KEY(pp[k], bb[k]) : zb;
        v_bf16_st_tnsr((int5){0, j + k, 0, 0, 0}, k_out, rv, 0);
      }
    }
  }

#pragma clang loop unroll(disable)
  for (; j < j_end; ++j) {
    int valid, pb, boff;
    IDX_KG_RESOLVE(j, valid, pb, boff);
    const bfloat128 rv = (valid != 0) ? IDX_KG_LD_KEY(pb, boff) : zb;
    v_bf16_st_tnsr((int5){0, j, 0, 0, 0}, k_out, rv, 0);
  }
}

static void idx_kg_run_check_cand(tensor positions,
                                  tensor cand,
                                  tensor probe_res,
                                  int mc,
                                  int rows,
                                  int tag) {
  if (mc < 1 || rows < 1) return;
  if ((int)get_dim_size(positions, 0) < rows) return;
  if ((int)get_dim_size(cand, 0) < mc || (int)get_dim_size(cand, 1) < rows) return;
  if ((int)get_dim_size(probe_res, 0) < 64 || (int)get_dim_size(probe_res, 1) < 24) return;

  const int5 off = get_index_space_offset();
  const int tid = off[0];
  if (tid < 0 || tid >= 24) return;

  const uchar256 m4 = idx_kg_xor_mask(4u);
  const uchar256 m2 = idx_kg_xor_mask(2u);
  const uchar256 m1 = idx_kg_xor_mask(1u);
  const uint64 lid  = read_lane_id_4b_b();

  // Locate last active row (`positions[r] >= 0`).
  int ref_row = -1;
#pragma clang loop unroll(disable)
  for (int r = rows - 1; r >= 0; --r) {
    if (s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) >= 0) {
      ref_row = r;
      break;
    }
  }

  int ok = 1;
  if (ref_row >= 0) {
    // Partition active rows [0..ref_row] across 24 TPCs.
    int r_per = (ref_row + 24) / 24;
    if (r_per < 1) r_per = 1;
    const int r_beg = tid * r_per;
    int r_end = r_beg + r_per;
    if (r_end > ref_row + 1) r_end = ref_row + 1;

    uint64 bad_any = (uint64)0u;
#pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_end; ++r) {
      if (s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) continue;
      int seen_neg = 0;
#pragma clang loop unroll(disable)
      for (int c = 0; c < mc; c += 64) {
        const int rem = mc - c;
        const int64 vr = v_i32_ld_tnsr_b((int5){c, r, 0, 0, 0}, cand, 0);
        const int64 vf = v_i32_ld_tnsr_b((int5){c, ref_row, 0, 0, 0}, cand, 0);
        const uint64 in_rng = v_u32_sel_less_i32_b((int64)lid, rem, (uint64)1u, (uint64)0u);
        const uint64 nonneg = v_u32_sel_geq_i32_b(vr, 0, in_rng, (uint64)0u);
        const uint64 diff   = v_u32_sel_eq_i32_b(vr, vf, (uint64)0u, nonneg);
        bad_any = bad_any | diff;
        if (seen_neg != 0) {
          bad_any = bad_any | nonneg;
        }
        // Prefix continuity check within this 64-lane vector: max lane with nonneg < min lane with neg.
        const int64 pos_lane = v_i32_sel_eq_u32_b(nonneg, 1u, (int64)lid, (int64)-1);
        const uint64 is_neg  = v_u32_sel_less_i32_b(vr, 0, in_rng, (uint64)0u);
        const int64 neg_lane = v_i32_sel_eq_u32_b(is_neg, 1u, (int64)lid, (int64)64);
        const int64 max_pos  = idx_kg_red_max_i32(pos_lane, m4, m2, m1);
        const int64 min_neg  = idx_kg_red_min_i32(neg_lane, m4, m2, m1);
        const uint64 gap_bad = v_u32_sel_grt_i32_b(max_pos, min_neg, (uint64)1u, (uint64)0u);
        bad_any = bad_any | gap_bad;
        const uint64 any_neg_v = idx_kg_red_or_u32(is_neg, m4, m2, m1);
        if (s_i32_ld_g(gen_addr((int5){c + (rem < 64 ? rem - 1 : 63), r, 0, 0, 0}, cand)) < 0) {
          seen_neg = 1;
        }
        (void)any_neg_v;
      }
    }
    const uint64 bad_all = idx_kg_red_or_u32(bad_any, m4, m2, m1);
    const int64 ok_v = v_i32_sel_eq_u32_b(bad_all, 0u, (int64)1, (int64)0);
    int64 res = (int64)0;
    res = v_i32_sel_eq_u32_b(lid, 0u, (int64)tag, res);
    res = v_i32_sel_eq_u32_b(lid, 1u, ok_v, res);
    res = v_i32_sel_eq_u32_b(lid, 2u, (int64)ref_row, res);
    res = v_i32_sel_eq_u32_b(lid, 3u, (int64)mc, res);
    v_i32_st_tnsr((int5){0, tid, 0, 0, 0}, probe_res, res, 0);
    return;
  }

  int64 res = (int64)0;
  res = v_i32_sel_eq_u32_b(lid, 0u, (int64)tag, res);
  res = v_i32_sel_eq_u32_b(lid, 1u, (int64)ok, res);
  res = v_i32_sel_eq_u32_b(lid, 2u, (int64)ref_row, res);
  res = v_i32_sel_eq_u32_b(lid, 3u, (int64)mc, res);
  v_i32_st_tnsr((int5){0, tid, 0, 0, 0}, probe_res, res, 0);
}

void main(tensor src_data,
          tensor src_bt,
          tensor src_cand,
          tensor dst_out,
          int mode,
          int p1,
          int p2,
          int p3,
          int bt_row,
          int flags) {
  if (mode == IDX_KG_MODE_GATHER_BF16) {
    idx_kg_run_gather(src_data, src_bt, src_cand, dst_out, p1, p2, p3, bt_row, flags);
  } else if (mode == IDX_KG_MODE_CHECK_CAND) {
    idx_kg_run_check_cand(src_data, src_cand, dst_out, p1, p2, p3);
  }
}
