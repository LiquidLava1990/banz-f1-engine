// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Vectorized DSA `kpool=4` Key-Pool Compression +
// Vectorized 4-Pass 16-Way Exact BF16 Top-K Threshold Search & Bitmap-Emit Kernel
// (GLM-5.3 / DeepSeek-V4 Sparse Attention).
//
// Unified 2-mode kernel (`exec_mode` SRF, 100% ABI- & bit-exact-compatible):
//   - exec_mode == 0: DSA `kpool=4` Key-Pool Compression (`pool_mode`: 0 = max, 1 = mean).
//       * `pool_mode == 0` (max): pure 128-wide BF16 `v_bf16_max_b` (zero FP32 converts!).
//       * `pool_mode == 1` (mean): lane-local `v_convert_bf16_to_f32_all_b` + `SW_RHNE` (zero `SW_LINEAR`!),
//         4x-unrolled full `valid_t == 4` fast path + partial tail guard.
//   - exec_mode == 1: Exact Vectorized 4-Pass 16-Way Radix Threshold Search + Bitmap Emit.
//       * Passes 1..4 run 100% inside VRF (ZERO VRF->SRF transfers, ZERO scalar reads, ZERO SFU LUTs!),
//         narrowing the 16-bit monotonic BF16 order key 4 bits/pass via 15 parallel `ushort128` pivots
//         (65536 -> 4096 -> 256 -> 16 -> 1) over 128-wide `v_bf16_ld_tnsr_b` loads.
//       * Overflow-safe for arbitrary `L`: flushes `ushort128` lane counters to `int64` every 524,288 elems.
//       * Pass 5 (`64 <= top_k <= 2048`): stages compact 32-bit `gt` & `eq` bitmaps into `out_topk_idx`
//         while buffering up to 2,048 emitted `(idx, score)` pairs in 12 KiB SLM (`s_u32_find_first` LSB
//         scan skips all 0-words in 1 cycle; reads `in_scores` scalarly ONLY for the exact `K` winners!),
//         then flushes SLM outputs sequentially to `out_topk_idx` & `out_topk_scores`.
//       * Preserves NaN -> 0x0000, `-0.0bf (0x8000)` -> `+0.0bf (0x0000)` canonicalization, P1-11 `top_k`
//         output clamp, `lim <= top_k` vectorized fast path, and deterministic lowest-index tie-break!
//
// ZERO SFU LUT usage (`lookup_1c/2c == 0`) -> full 64 KiB VLM unlocked & Direct-SCAL safe.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -c dsa_kpool_topk_bf16.c
//
// Tensor 0 (in_primary):      BF16  [D, L, H] (mode 0) or BF16 [L_blk, T] (mode 1)
// Tensor 1 (limits):          INT32 [T]       (unused in mode 0; per-row valid length in mode 1)
// Tensor 2 (out_primary):     BF16  [D, ceil(L/4), H] (mode 0) or INT32 [K, T] topk_idx (mode 1)
// Tensor 3 (out_topk_scores): BF16  [K, T]    (unused in mode 0; selected BF16 scores in mode 1)
// SRF 0 (exec_mode):          int   0 = kpool=4 key compression, 1 = radix Top-K mark+emit
// SRF 1 (pool_mode):          int   0 = max-pool, 1 = mean-pool (mode 0 only)
// SRF 2 (top_k):              int   K indices to emit per query row (mode 1 only)

#define TOPK_SLM_MAX_K 2048

static inline unsigned short bf16_to_order_key_scalar(unsigned short bits) {
  if ((bits & 0x7FFFu) > 0x7F80u) {
    return (unsigned short)0x0000u;
  }
  if (bits == 0x8000u) {
    bits = 0x0000u;
  }
  return (bits & 0x8000u) ? (unsigned short)(~bits) : (unsigned short)(bits ^ 0x8000u);
}

// 128-wide branchless IEEE BF16 bits -> monotonic uint16 order key (exact match to scalar).
static inline ushort128 bf16_to_order_key_128(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 canon =
      v_u16_sel_eq_u16_b(bits, (unsigned short)0x8000u, (unsigned short)0x0000u, bits);
  const ushort128 neg_k = canon ^ (unsigned short)0xFFFFu;
  const ushort128 pos_k = canon ^ (unsigned short)0x8000u;
  const ushort128 ord =
      v_u16_sel_grt_u16_b(canon, (unsigned short)0x7FFFu, neg_k, pos_k);
  return v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0x0000u, ord);
}

// Pure-VPU 6-step butterfly INT32 sum reduction returning replicated `int64` (0 SFU LUTs!).
static inline int64 reduce_add_i32_vec_nolut(int64 x,
                                             const uchar256 m4,
                                             const uchar256 m2,
                                             const uchar256 m1) {
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_i32_shuffle_b(x, m4, 0, 0);
  x = x + v_i32_shuffle_b(x, m2, 0, 0);
  x = x + v_i32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline int64 widen_sum_u16_to_i32(const ushort128 c) {
  const uint128 w = convert_ushort128_to_uint128(c, 0);
  return (int64)(w.v1 + w.v2);
}

// Pure-VPU OR-reduce across each 16-lane dual-group of a `uint64`:
// returns `r` where dg0=OR(0..15), dg1=OR(16..31), dg2=OR(32..47), dg3=OR(48..63) (only 4 steps!).
static inline uint64 reduce_or_dg16_u32(uint64 bits,
                                        const uchar256 m4,
                                        const uchar256 m2,
                                        const uchar256 m1) {
  bits = bits | v_u32_mov_group_b(bits, 0xFFFFFFFFu,
                                  SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                  0);
  bits = bits | v_u32_shuffle_b(bits, m4, 0, 0);
  bits = bits | v_u32_shuffle_b(bits, m2, 0, 0);
  bits = bits | v_u32_shuffle_b(bits, m1, 0, 0);
  return bits;
}

typedef struct {
  unsigned int val;
  int timed_out;
} TopkTagRead;

typedef struct {
  unsigned int tau_key;
  int ties_allowed;
} TopkTauResult;

// Wait until a vector `st_tnsr` carrying upper-16-bit `tag` (0xA5A50000, 0x5A5A0000, or 0xC3C30000)
// commits to HBM/L2 and becomes observable to scalar `s_i32_ld_g` (zero ASO/SOB dependency!).
// internal Track B N-1: returns `timed_out = 1` on hitting the 4,096-retry ceiling so callers NEVER
// consume stale words or silently drop winners as `-1` (triggers safe fallback path instead).
// Returned by value (pure SPU registers, avoiding TPC-C address_space(1) SLM stack indirection).
static inline TopkTagRead s_ld_tagged_u32(__global void* addr, unsigned int tag) {
  unsigned int v = (unsigned int)s_i32_ld_g(addr);
  #pragma clang loop unroll(disable)
  for (int sp = 0; sp < 4096 && (v & 0xFFFF0000u) != tag; ++sp) {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    v = (unsigned int)s_i32_ld_g(addr);
  }
  TopkTagRead res;
  res.val = v & 0xFFFFu;
  res.timed_out = ((v & 0xFFFF0000u) != tag) ? 1 : 0;
  return res;
}

static inline TopkTagRead s_ld_hibits_u32(__global void* addr,
                                          unsigned int mask,
                                          unsigned int tag) {
  unsigned int v = (unsigned int)s_i32_ld_g(addr);
  #pragma clang loop unroll(disable)
  for (int sp = 0; sp < 4096 && (v & mask) != tag; ++sp) {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    v = (unsigned int)s_i32_ld_g(addr);
  }
  TopkTagRead res;
  res.val = v & ~mask;
  res.timed_out = ((v & mask) != tag) ? 1 : 0;
  return res;
}

// Pure-scalar 16-step binary search for `(tau_key, ties_allowed)` with ZERO `st_tnsr -> s_ld_g`
// dependency; invoked only if the fallback's own tagged VRF->SRF wait hits the retry ceiling.
static inline TopkTauResult scalar_find_tau_and_ties(tensor in_scores,
                                                     int row,
                                                     int lim,
                                                     int top_k) {
  unsigned int lo = 0u;
  unsigned int hi = 65535u;
  #pragma clang loop unroll(disable)
  for (int step = 0; step < 16 && lo < hi; ++step) {
    const unsigned int mid = (lo + hi + 1u) >> 1u;
    int cnt = 0;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < lim; ++i) {
      const short raw_i16 = s_i16_ld_g(gen_addr((int5){i, row, 0, 0, 0}, in_scores));
      if ((unsigned int)bf16_to_order_key_scalar((unsigned short)raw_i16) >= mid) {
        cnt += 1;
      }
    }
    if (cnt >= top_k) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  int strictly_gt = 0;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < lim; ++i) {
    const short raw_i16 = s_i16_ld_g(gen_addr((int5){i, row, 0, 0, 0}, in_scores));
    if ((unsigned int)bf16_to_order_key_scalar((unsigned short)raw_i16) > lo) {
      strictly_gt += 1;
    }
  }
  TopkTauResult res;
  res.tau_key = lo;
  res.ties_allowed = top_k - strictly_gt;
  return res;
}

static inline void run_kpool4(tensor in_keys, tensor out_pooled, int pool_mode) {
  const int dim_d  = get_dim_size(in_keys, 0);
  const int seq_l  = get_dim_size(in_keys, 1);
  const int heads  = get_dim_size(in_keys, 2);
  const int n_blks = (seq_l + 3) >> 2;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const int h_end   = s_i32_min(end[2], heads);
  const int blk_end = s_i32_min(end[1], n_blks);
  const int d_end   = end[0];

  if (pool_mode == 0) {
    // Pure 128-wide BF16 max-pool (ZERO FP32 conversions, ZERO SW_LINEAR!).
    for (int h = begin[2]; h < h_end; ++h) {
      for (int blk = begin[1]; blk < blk_end; ++blk) {
        const int t0 = blk << 2;
        const int valid_t = s_i32_min(4, seq_l - t0);
        if (valid_t <= 0) continue;

        if (valid_t == 4) {
          for (int d_tile = begin[0]; d_tile < d_end; ++d_tile) {
            const int d0 = d_tile * 128;
            const int valid_d = s_i32_min(128, dim_d - d0);
            if (valid_d <= 0) continue;
            if (valid_d == 128) {
              const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d0, t0 + 0, h, 0, 0}, in_keys);
              const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d0, t0 + 1, h, 0, 0}, in_keys);
              const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){d0, t0 + 2, h, 0, 0}, in_keys);
              const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){d0, t0 + 3, h, 0, 0}, in_keys);
              v_bf16_st_tnsr((int5){d0, blk, h, 0, 0}, out_pooled,
                             v_bf16_max_b(v_bf16_max_b(b0, b1), v_bf16_max_b(b2, b3)));
            } else {
              const char dc = (char)(valid_d - 1);
              const bfloat128 b0 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 0, h, 0, 0}, in_keys, dc, 0);
              const bfloat128 b1 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 1, h, 0, 0}, in_keys, dc, 0);
              const bfloat128 b2 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 2, h, 0, 0}, in_keys, dc, 0);
              const bfloat128 b3 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 3, h, 0, 0}, in_keys, dc, 0);
              v_bf16_st_tnsr_partial((int5){d0, blk, h, 0, 0}, out_pooled,
                                     v_bf16_max_b(v_bf16_max_b(b0, b1), v_bf16_max_b(b2, b3)), dc, 0);
            }
          }
        } else {
          for (int d_tile = begin[0]; d_tile < d_end; ++d_tile) {
            const int d0 = d_tile * 128;
            const int valid_d = s_i32_min(128, dim_d - d0);
            if (valid_d <= 0) continue;
            const char dc = (char)(valid_d - 1);
            bfloat128 acc = (valid_d == 128)
                                ? v_bf16_ld_tnsr_b((int5){d0, t0, h, 0, 0}, in_keys)
                                : v_bf16_ld_tnsr_partial_b((int5){d0, t0, h, 0, 0}, in_keys, dc, 0);
            for (int k = 1; k < valid_t; ++k) {
              const bfloat128 bk =
                  (valid_d == 128)
                      ? v_bf16_ld_tnsr_b((int5){d0, t0 + k, h, 0, 0}, in_keys)
                      : v_bf16_ld_tnsr_partial_b((int5){d0, t0 + k, h, 0, 0}, in_keys, dc, 0);
              acc = v_bf16_max_b(acc, bk);
            }
            if (valid_d == 128) {
              v_bf16_st_tnsr((int5){d0, blk, h, 0, 0}, out_pooled, acc);
            } else {
              v_bf16_st_tnsr_partial((int5){d0, blk, h, 0, 0}, out_pooled, acc, dc, 0);
            }
          }
        }
      }
    }
    return;
  }

  // Mean-pool in FP32 with lane-local `v_convert_bf16_to_f32_all_b` (ZERO SW_LINEAR!).
  for (int h = begin[2]; h < h_end; ++h) {
    for (int blk = begin[1]; blk < blk_end; ++blk) {
      const int t0 = blk << 2;
      const int valid_t = s_i32_min(4, seq_l - t0);
      if (valid_t <= 0) continue;

      if (valid_t == 4) {
        for (int d_tile = begin[0]; d_tile < d_end; ++d_tile) {
          const int d0 = d_tile * 128;
          const int valid_d = s_i32_min(128, dim_d - d0);
          if (valid_d <= 0) continue;
          const char dc = (char)(valid_d - 1);
          bfloat128 b0, b1, b2, b3;
          if (valid_d == 128) {
            b0 = v_bf16_ld_tnsr_b((int5){d0, t0 + 0, h, 0, 0}, in_keys);
            b1 = v_bf16_ld_tnsr_b((int5){d0, t0 + 1, h, 0, 0}, in_keys);
            b2 = v_bf16_ld_tnsr_b((int5){d0, t0 + 2, h, 0, 0}, in_keys);
            b3 = v_bf16_ld_tnsr_b((int5){d0, t0 + 3, h, 0, 0}, in_keys);
          } else {
            b0 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 0, h, 0, 0}, in_keys, dc, 0);
            b1 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 1, h, 0, 0}, in_keys, dc, 0);
            b2 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 2, h, 0, 0}, in_keys, dc, 0);
            b3 = v_bf16_ld_tnsr_partial_b((int5){d0, t0 + 3, h, 0, 0}, in_keys, dc, 0);
          }
          const float128 f0 = v_convert_bf16_to_f32_all_b(b0);
          const float128 f1 = v_convert_bf16_to_f32_all_b(b1);
          const float128 f2 = v_convert_bf16_to_f32_all_b(b2);
          const float128 f3 = v_convert_bf16_to_f32_all_b(b3);
          const float128 acc = {
              ((f0.v1 + f1.v1) + (f2.v1 + f3.v1)) * 0.25f,
              ((f0.v2 + f1.v2) + (f2.v2 + f3.v2)) * 0.25f,
          };
          const bfloat128 out_bf = convert_float128_to_bfloat128(acc, SW_RHNE);
          if (valid_d == 128) {
            v_bf16_st_tnsr((int5){d0, blk, h, 0, 0}, out_pooled, out_bf);
          } else {
            v_bf16_st_tnsr_partial((int5){d0, blk, h, 0, 0}, out_pooled, out_bf, dc, 0);
          }
        }
      } else {
        float inv_cnt = 1.0f;
        if (valid_t == 2) inv_cnt = 0.5f;
        else if (valid_t == 3) inv_cnt = 1.0f / 3.0f;
        for (int d_tile = begin[0]; d_tile < d_end; ++d_tile) {
          const int d0 = d_tile * 128;
          const int valid_d = s_i32_min(128, dim_d - d0);
          if (valid_d <= 0) continue;
          const char dc = (char)(valid_d - 1);
          const bfloat128 b0 =
              (valid_d == 128)
                  ? v_bf16_ld_tnsr_b((int5){d0, t0, h, 0, 0}, in_keys)
                  : v_bf16_ld_tnsr_partial_b((int5){d0, t0, h, 0, 0}, in_keys, dc, 0);
          float128 acc = v_convert_bf16_to_f32_all_b(b0);
          for (int k = 1; k < valid_t; ++k) {
            const bfloat128 bk =
                (valid_d == 128)
                    ? v_bf16_ld_tnsr_b((int5){d0, t0 + k, h, 0, 0}, in_keys)
                    : v_bf16_ld_tnsr_partial_b((int5){d0, t0 + k, h, 0, 0}, in_keys, dc, 0);
            const float128 fk = v_convert_bf16_to_f32_all_b(bk);
            acc.v1 += fk.v1;
            acc.v2 += fk.v2;
          }
          acc.v1 *= inv_cnt;
          acc.v2 *= inv_cnt;
          const bfloat128 out_bf = convert_float128_to_bfloat128(acc, SW_RHNE);
          if (valid_d == 128) {
            v_bf16_st_tnsr((int5){d0, blk, h, 0, 0}, out_pooled, out_bf);
          } else {
            v_bf16_st_tnsr_partial((int5){d0, blk, h, 0, 0}, out_pooled, out_bf, dc, 0);
          }
        }
      }
    }
  }
}

#define TOPK_INC_PIVOT(KEY, TV, ACC) \
  ((ACC) = v_u16_sel_geq_u16_b((KEY), (TV), (ACC) + (unsigned short)1u, (ACC)))

static inline void run_radix_topk(tensor in_scores,
                                  tensor limits,
                                  tensor out_topk_idx,
                                  tensor out_topk_scores,
                                  int top_k) {
  const int max_len  = get_dim_size(in_scores, 0);
  const int num_rows = s_i32_min(
      s_i32_min(get_dim_size(in_scores, 1), get_dim_size(limits, 0)),
      s_i32_min(get_dim_size(out_topk_idx, 1), get_dim_size(out_topk_scores, 1)));
  // P1-11: Clamp top_k against output tensor dim0 so stores cannot write OOB.
  const int out_cap = s_i32_min(get_dim_size(out_topk_idx, 0), get_dim_size(out_topk_scores, 0));
  top_k = s_i32_min(s_i32_max(top_k, 0), out_cap);
  if (top_k <= 0 || num_rows <= 0) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int r_end  = s_i32_min(end[0], num_rows);

  const bf16 neg_inf_bf = (bf16)(-1.0f / 0.0f);
  const bfloat128 neg_inf_v = (bfloat128)neg_inf_bf;
  const uint64 lanes_u = read_lane_id_4b_b();
  const int64 lanes32 = (int64)lanes_u;
  const ushort128 lanes16 = (ushort128)read_lane_id_2b_b();
  const uint64 g = lanes_u & 7u;
  const uint64 grp_bit = (lanes_u & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g ^ 1u)) * 0x01010101u);
  const uint64 bit_weight = (uint64)1u << (lanes_u & 15u);

  // 8 KiB SLM index staging buffer (inside 16 KiB Gaudi 2 SLM), freeing `out_topk_idx`
  // as zero-extra-tensor scratch space for compact 32-bit `gt` & `eq` bitmaps during Pass 5!
  // (`out_topk_scores` is written directly as winners are emitted.)
  int slm_idx[TOPK_SLM_MAX_K];

  for (int row = begin[0]; row < r_end; ++row) {
    int lim = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, limits));
    lim = s_i32_min(s_i32_max(lim, 0), max_len);

    // Vectorized fast path: fewer valid entries than K -> copy [0..lim-1] and pad [-1 / -inf].
    if (lim <= top_k) {
      int i = 0;
      for (; i + 128 <= lim; i += 128) {
        const bfloat128 sc = v_bf16_ld_tnsr_b((int5){i, row, 0, 0, 0}, in_scores);
        v_bf16_st_tnsr((int5){i, row, 0, 0, 0}, out_topk_scores, sc);
        v_i32_st_tnsr((int5){i,      row, 0, 0, 0}, out_topk_idx, lanes32 + i);
        v_i32_st_tnsr((int5){i + 64, row, 0, 0, 0}, out_topk_idx, lanes32 + (i + 64));
      }
      for (; i < lim; ++i) {
        const bf16 sc = s_bf16_ld_g(gen_addr((int5){i, row, 0, 0, 0}, in_scores));
        s_i32_st_g(gen_addr((int5){i, row, 0, 0, 0}, out_topk_idx), i);
        s_bf16_st_g(gen_addr((int5){i, row, 0, 0, 0}, out_topk_scores), sc);
      }
      int p = lim;
      for (; p + 128 <= top_k; p += 128) {
        v_bf16_st_tnsr((int5){p, row, 0, 0, 0}, out_topk_scores, neg_inf_v);
        v_i32_st_tnsr((int5){p,      row, 0, 0, 0}, out_topk_idx, (int64)-1);
        v_i32_st_tnsr((int5){p + 64, row, 0, 0, 0}, out_topk_idx, (int64)-1);
      }
      for (; p < top_k; ++p) {
        s_i32_st_g(gen_addr((int5){p, row, 0, 0, 0}, out_topk_idx), -1);
        s_bf16_st_g(gen_addr((int5){p, row, 0, 0, 0}, out_topk_scores), neg_inf_bf);
      }
      cache_flush(0);
      continue;
    }

    const int full_end = lim & ~127;
    const int tail = lim - full_end;

    // Pre-zero staging slice via vector `st_tnsr` BEFORE Passes 1..4 so:
    //   1) ZERO dirty scalar D-cache lines exist that could race `st_tnsr` during Pass 5,
    //   2) caller memory can never collide with tags `0xA5A5`/`0x5A5A`/`0x80000000`, and
    //   3) all pre-zero writes drain completely overlapped with Passes 1..4!
    if (top_k >= 64 && top_k <= TOPK_SLM_MAX_K) {
      int cw = 0;
      #pragma clang loop unroll(disable)
      for (; cw + 64 <= top_k; cw += 64) {
        v_i32_st_tnsr((int5){cw, row, 0, 0, 0}, out_topk_idx, (int64)0);
      }
      if (cw < top_k) {
        v_i32_st_tnsr_partial((int5){cw, row, 0, 0, 0}, out_topk_idx, (int64)0,
                              (char)(top_k - cw - 1), 0);
      }
    } else {
      v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, out_topk_idx, (int64)0,
                            (char)((top_k >= 2) ? 1 : 0), 0);
    }

    // -------------------------------------------------------------------------
    // Passes 1..4: 100% Pure-VPU 4-Pass 16-Way Exact Radix Threshold Search
    // (ZERO VRF->SRF transfers, ZERO scalar reads, ZERO SFU LUTs!).
    // Invariant: count(key >= lo_v) >= top_k, above_hi_v == count(key >= lo_v + 16*step) < top_k.
    // -------------------------------------------------------------------------
    ushort128 lo_v = (unsigned short)0u;
    int64 above_hi_v = 0;

    #pragma clang loop unroll(disable)
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 12 - (pass << 2);
      const unsigned short step = (unsigned short)(1u << (unsigned int)shift);
      const ushort128 t1  = lo_v + (unsigned short)(step * 1u);
      const ushort128 t2  = lo_v + (unsigned short)(step * 2u);
      const ushort128 t3  = lo_v + (unsigned short)(step * 3u);
      const ushort128 t4  = lo_v + (unsigned short)(step * 4u);
      const ushort128 t5  = lo_v + (unsigned short)(step * 5u);
      const ushort128 t6  = lo_v + (unsigned short)(step * 6u);
      const ushort128 t7  = lo_v + (unsigned short)(step * 7u);
      const ushort128 t8  = lo_v + (unsigned short)(step * 8u);
      const ushort128 t9  = lo_v + (unsigned short)(step * 9u);
      const ushort128 t10 = lo_v + (unsigned short)(step * 10u);
      const ushort128 t11 = lo_v + (unsigned short)(step * 11u);
      const ushort128 t12 = lo_v + (unsigned short)(step * 12u);
      const ushort128 t13 = lo_v + (unsigned short)(step * 13u);
      const ushort128 t14 = lo_v + (unsigned short)(step * 14u);
      const ushort128 t15 = lo_v + (unsigned short)(step * 15u);

      int64 tot1  = 0, tot2  = 0, tot3  = 0, tot4  = 0, tot5  = 0;
      int64 tot6  = 0, tot7  = 0, tot8  = 0, tot9  = 0, tot10 = 0;
      int64 tot11 = 0, tot12 = 0, tot13 = 0, tot14 = 0, tot15 = 0;

      // Chunk by 524,288 elements (4,096 vectors) so `ushort128` lane counters never overflow!
      // P6-25: iterate chunk index by constant +1 (524288 exceeds HW LOOP immediate -> avoid reg stride).
      const int n_chunks_512k =
          (full_end > 0) ? (int)(((unsigned int)full_end + 524287u) >> 19u) : 0;
      #pragma clang loop unroll(disable)
      for (int ch = 0; ch < n_chunks_512k; ++ch) {
        const int blk_base = ch << 19;
        const int blk_end = ((unsigned int)(full_end - blk_base) < 524288u)
                                ? full_end
                                : (blk_base + 524288);
        ushort128 c1  = 0, c2  = 0, c3  = 0, c4  = 0, c5  = 0;
        ushort128 c6  = 0, c7  = 0, c8  = 0, c9  = 0, c10 = 0;
        ushort128 c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;

        int5 coord = {blk_base, row, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int i = blk_base; i < blk_end; i += 128) {
          const ushort128 raw = (ushort128)v_bf16_ld_tnsr_b(coord, in_scores);
          coord[0] += 128;
          const ushort128 key = bf16_to_order_key_128(raw);
          TOPK_INC_PIVOT(key, t1,  c1);
          TOPK_INC_PIVOT(key, t2,  c2);
          TOPK_INC_PIVOT(key, t3,  c3);
          TOPK_INC_PIVOT(key, t4,  c4);
          TOPK_INC_PIVOT(key, t5,  c5);
          TOPK_INC_PIVOT(key, t6,  c6);
          TOPK_INC_PIVOT(key, t7,  c7);
          TOPK_INC_PIVOT(key, t8,  c8);
          TOPK_INC_PIVOT(key, t9,  c9);
          TOPK_INC_PIVOT(key, t10, c10);
          TOPK_INC_PIVOT(key, t11, c11);
          TOPK_INC_PIVOT(key, t12, c12);
          TOPK_INC_PIVOT(key, t13, c13);
          TOPK_INC_PIVOT(key, t14, c14);
          TOPK_INC_PIVOT(key, t15, c15);
        }
        tot1  += widen_sum_u16_to_i32(c1);
        tot2  += widen_sum_u16_to_i32(c2);
        tot3  += widen_sum_u16_to_i32(c3);
        tot4  += widen_sum_u16_to_i32(c4);
        tot5  += widen_sum_u16_to_i32(c5);
        tot6  += widen_sum_u16_to_i32(c6);
        tot7  += widen_sum_u16_to_i32(c7);
        tot8  += widen_sum_u16_to_i32(c8);
        tot9  += widen_sum_u16_to_i32(c9);
        tot10 += widen_sum_u16_to_i32(c10);
        tot11 += widen_sum_u16_to_i32(c11);
        tot12 += widen_sum_u16_to_i32(c12);
        tot13 += widen_sum_u16_to_i32(c13);
        tot14 += widen_sum_u16_to_i32(c14);
        tot15 += widen_sum_u16_to_i32(c15);
      }

      if (tail > 0) {
        const ushort128 raw = (ushort128)v_bf16_ld_tnsr_partial_b(
            (int5){full_end, row, 0, 0, 0}, in_scores, (char)(tail - 1), 0);
        // OOB lanes set to 0 (< every t_j since lo_v >= 0 and step >= 1 => t_j >= 1).
        const ushort128 key = v_u16_sel_less_u16_b(
            lanes16, (unsigned short)tail, bf16_to_order_key_128(raw), (unsigned short)0u);
        tot1  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t1,  (unsigned short)1u, (unsigned short)0u));
        tot2  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t2,  (unsigned short)1u, (unsigned short)0u));
        tot3  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t3,  (unsigned short)1u, (unsigned short)0u));
        tot4  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t4,  (unsigned short)1u, (unsigned short)0u));
        tot5  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t5,  (unsigned short)1u, (unsigned short)0u));
        tot6  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t6,  (unsigned short)1u, (unsigned short)0u));
        tot7  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t7,  (unsigned short)1u, (unsigned short)0u));
        tot8  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t8,  (unsigned short)1u, (unsigned short)0u));
        tot9  += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t9,  (unsigned short)1u, (unsigned short)0u));
        tot10 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t10, (unsigned short)1u, (unsigned short)0u));
        tot11 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t11, (unsigned short)1u, (unsigned short)0u));
        tot12 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t12, (unsigned short)1u, (unsigned short)0u));
        tot13 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t13, (unsigned short)1u, (unsigned short)0u));
        tot14 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t14, (unsigned short)1u, (unsigned short)0u));
        tot15 += widen_sum_u16_to_i32(v_u16_sel_geq_u16_b(key, t15, (unsigned short)1u, (unsigned short)0u));
      }

      tot1  = reduce_add_i32_vec_nolut(tot1,  m4, m2, m1);
      tot2  = reduce_add_i32_vec_nolut(tot2,  m4, m2, m1);
      tot3  = reduce_add_i32_vec_nolut(tot3,  m4, m2, m1);
      tot4  = reduce_add_i32_vec_nolut(tot4,  m4, m2, m1);
      tot5  = reduce_add_i32_vec_nolut(tot5,  m4, m2, m1);
      tot6  = reduce_add_i32_vec_nolut(tot6,  m4, m2, m1);
      tot7  = reduce_add_i32_vec_nolut(tot7,  m4, m2, m1);
      tot8  = reduce_add_i32_vec_nolut(tot8,  m4, m2, m1);
      tot9  = reduce_add_i32_vec_nolut(tot9,  m4, m2, m1);
      tot10 = reduce_add_i32_vec_nolut(tot10, m4, m2, m1);
      tot11 = reduce_add_i32_vec_nolut(tot11, m4, m2, m1);
      tot12 = reduce_add_i32_vec_nolut(tot12, m4, m2, m1);
      tot13 = reduce_add_i32_vec_nolut(tot13, m4, m2, m1);
      tot14 = reduce_add_i32_vec_nolut(tot14, m4, m2, m1);
      tot15 = reduce_add_i32_vec_nolut(tot15, m4, m2, m1);

      // Select largest j in [0..15] with tot_j >= top_k, and track above_hi_v = tot_{j+1}.
      int64 chosen_v = 0;
      int64 next_above = tot1;
      #define TOPK_SEL_BIN(J, TJ, TNEXT)                                      \
        do {                                                                  \
          chosen_v   = v_i32_sel_geq_i32_b((TJ), top_k, (J), chosen_v);       \
          next_above = v_i32_sel_geq_i32_b((TJ), top_k, (TNEXT), next_above); \
        } while (0)
      TOPK_SEL_BIN(1,  tot1,  tot2);
      TOPK_SEL_BIN(2,  tot2,  tot3);
      TOPK_SEL_BIN(3,  tot3,  tot4);
      TOPK_SEL_BIN(4,  tot4,  tot5);
      TOPK_SEL_BIN(5,  tot5,  tot6);
      TOPK_SEL_BIN(6,  tot6,  tot7);
      TOPK_SEL_BIN(7,  tot7,  tot8);
      TOPK_SEL_BIN(8,  tot8,  tot9);
      TOPK_SEL_BIN(9,  tot9,  tot10);
      TOPK_SEL_BIN(10, tot10, tot11);
      TOPK_SEL_BIN(11, tot11, tot12);
      TOPK_SEL_BIN(12, tot12, tot13);
      TOPK_SEL_BIN(13, tot13, tot14);
      TOPK_SEL_BIN(14, tot14, tot15);
      TOPK_SEL_BIN(15, tot15, above_hi_v);
      #undef TOPK_SEL_BIN

      above_hi_v = next_above;
      const ushort128 ch16 =
          (ushort128)convert_int128_to_short128((int128){chosen_v, chosen_v}, 0);
      lo_v = lo_v + (ch16 << (unsigned short)shift);
    }

    const ushort128 tau_key_v = lo_v;
    const int64 ties_v = (int64)top_k - above_hi_v;

    // -------------------------------------------------------------------------
    // Pass 5: Vectorized Coherent Tagged-Bitmap Emit (`64 <= top_k <= 2048`)
    // Uses `out_topk_idx[0..2*win_words-1, row]` as temporary HBM staging for
    // 16-element-per-word `gt` & `eq` bitmaps tagged in bits [31:16] with an
    // alternating magic (`0xA5A50000` / `0x5A5A0000`). On Gaudi 2, `st_tnsr`
    // and `s_ld_g` are not implicitly ordered; per-word tag checking guarantees
    // 100% coherence across all 24 TPCs & HBM channels with ZERO ASO/SOB dependency!
    // -------------------------------------------------------------------------
    if (top_k >= 64 && top_k <= TOPK_SLM_MAX_K) {
      // `win_words` pairs of tagged `uint32` (gt + eq, 16 elems/word) fit in `top_k` int32 words.
      int win_words = top_k >> 1;
      if (win_words >= 64) {
        win_words = (win_words & ~63);
      } else {
        win_words = (win_words & ~7); // >= 32 words (512 elements/window)
      }
      const int win_elems = win_words << 4; // 16 elems per word (e.g. 16,384 for K=2048!)

      // Transfer `ties_allowed` (<= top_k <= 2048, fits in 16 bits!) via tagged slot 0 (`0x5A5A`).
      // Same vector `st_tnsr` pipe as the pre-zero above (strictly ordered; zero D-cache race!).
      const int64 tagged_ties = (int64)(((uint64)ties_v & 0xFFFFu) | 0x5A5A0000u);
      v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, out_topk_idx, tagged_ties, 0, 0);
      cache_invalidate(SW_D | SW_RST_D_PREF);
      const TopkTagRead ties_rd =
          s_ld_tagged_u32(gen_addr((int5){0, row, 0, 0, 0}, out_topk_idx), 0x5A5A0000u);
      int timed_out = ties_rd.timed_out;
      int ties_allowed = (int)ties_rd.val;

      int out_pos = 0;
      int w_iter = 0;
      int last_n_words = 0;
      unsigned int last_tag = 0xA5A50000u;

      #pragma clang loop unroll(disable)
      for (int w_base = 0; w_base < lim && out_pos < top_k && !timed_out; w_base += win_elems, ++w_iter) {
        const unsigned int tag = (w_iter & 1) ? 0x5A5A0000u : 0xA5A50000u;
        const uint64 tag_v = (uint64)tag;
        const int w_end = s_i32_min(lim, w_base + win_elems);
        const int n_elems = w_end - w_base;
        const int n_words = (n_elems + 15) >> 4;
        last_n_words = n_words;
        last_tag = tag;

        // Vector pass: build tagged `gt` at [0..n_words-1] and `eq` at [win_words..win_words+n_words-1].
        uint64 gt_pack = tag_v;
        uint64 eq_pack = tag_v;
        int pack_base_w = 0;

        #pragma clang loop unroll(disable)
        for (int off = 0; off < n_elems; off += 128) {
          const int valid = s_i32_min(128, n_elems - off);
          const int5 sco = {w_base + off, row, 0, 0, 0};
          const ushort128 raw = (valid == 128)
                                    ? (ushort128)v_bf16_ld_tnsr_b(sco, in_scores)
                                    : (ushort128)v_bf16_ld_tnsr_partial_b(sco, in_scores, (char)(valid - 1), 0);
          const ushort128 key = bf16_to_order_key_128(raw);
          ushort128 gt16 = v_u16_sel_grt_u16_b(key, tau_key_v, (unsigned short)1u, (unsigned short)0u);
          ushort128 eq16 = v_u16_sel_eq_u16_b(key, tau_key_v, (unsigned short)1u, (unsigned short)0u);
          if (valid < 128) {
            gt16 = v_u16_sel_less_u16_b(lanes16, (unsigned short)valid, gt16, (unsigned short)0u);
            eq16 = v_u16_sel_less_u16_b(lanes16, (unsigned short)valid, eq16, (unsigned short)0u);
          }

          const uint128 gt32 = convert_ushort128_to_uint128(gt16, SW_LINEAR);
          const uint128 eq32 = convert_ushort128_to_uint128(eq16, SW_LINEAR);

          const uint64 g_lo = reduce_or_dg16_u32(
              v_u32_sel_eq_u32_b(gt32.v1, 0u, 0u, bit_weight), m4, m2, m1) | tag_v;
          const uint64 g_hi = reduce_or_dg16_u32(
              v_u32_sel_eq_u32_b(gt32.v2, 0u, 0u, bit_weight), m4, m2, m1) | tag_v;
          const uint64 e_lo = reduce_or_dg16_u32(
              v_u32_sel_eq_u32_b(eq32.v1, 0u, 0u, bit_weight), m4, m2, m1) | tag_v;
          const uint64 e_hi = reduce_or_dg16_u32(
              v_u32_sel_eq_u32_b(eq32.v2, 0u, 0u, bit_weight), m4, m2, m1) | tag_v;

          // Pack 8 dual-group 16-bit masks (`g_lo.dg0..3`, `g_hi.dg0..3`) into `gt_pack`/`eq_pack`.
          const int w_slot = (off >> 4) & 63;
          #define INSERT_4DG(PACK, SRC, BASE)                                                       \
            do {                                                                                    \
              const uint64 _d0 = v_u32_mov_dual_group_all_b((SRC), 0xFFFFFFFFu, 0,0,0,0, MkWrA(3,3,3,3), 0); \
              const uint64 _d1 = v_u32_mov_dual_group_all_b((SRC), 0xFFFFFFFFu, 1,1,1,1, MkWrA(3,3,3,3), 0); \
              const uint64 _d2 = v_u32_mov_dual_group_all_b((SRC), 0xFFFFFFFFu, 2,2,2,2, MkWrA(3,3,3,3), 0); \
              const uint64 _d3 = v_u32_mov_dual_group_all_b((SRC), 0xFFFFFFFFu, 3,3,3,3, MkWrA(3,3,3,3), 0); \
              (PACK) = v_u32_sel_eq_i32_b(lanes32, (BASE) + 0, _d0, (PACK));                        \
              (PACK) = v_u32_sel_eq_i32_b(lanes32, (BASE) + 1, _d1, (PACK));                        \
              (PACK) = v_u32_sel_eq_i32_b(lanes32, (BASE) + 2, _d2, (PACK));                        \
              (PACK) = v_u32_sel_eq_i32_b(lanes32, (BASE) + 3, _d3, (PACK));                        \
            } while (0)
          INSERT_4DG(gt_pack, g_lo, w_slot);
          INSERT_4DG(gt_pack, g_hi, w_slot + 4);
          INSERT_4DG(eq_pack, e_lo, w_slot);
          INSERT_4DG(eq_pack, e_hi, w_slot + 4);
          #undef INSERT_4DG

          if (w_slot == 56 || off + 128 >= n_elems) {
            const int store_w = s_i32_min(64, n_words - pack_base_w);
            if (store_w == 64) {
              v_i32_st_tnsr((int5){pack_base_w,             row, 0, 0, 0}, out_topk_idx, (int64)gt_pack);
              v_i32_st_tnsr((int5){win_words + pack_base_w, row, 0, 0, 0}, out_topk_idx, (int64)eq_pack);
            } else if (store_w > 0) {
              const char sc = (char)(store_w - 1);
              v_i32_st_tnsr_partial((int5){pack_base_w,             row, 0, 0, 0}, out_topk_idx, (int64)gt_pack, sc, 0);
              v_i32_st_tnsr_partial((int5){win_words + pack_base_w, row, 0, 0, 0}, out_topk_idx, (int64)eq_pack, sc, 0);
            }
            pack_base_w += 64;
            gt_pack = tag_v;
            eq_pack = tag_v;
          }
        }

        // Invalidate scalar D-cache once; per-word `s_ld_tagged_u32` waits if any `st_tnsr` is still in flight.
        cache_invalidate(SW_D | SW_RST_D_PREF);

        #pragma clang loop unroll(disable)
        for (int w = 0; w < n_words && out_pos < top_k; ++w) {
          const TopkTagRead ra =
              s_ld_tagged_u32(gen_addr((int5){w, row, 0, 0, 0}, out_topk_idx), tag);
          timed_out |= ra.timed_out;
          unsigned int a = ra.val;
          unsigned int b = 0u;
          if (!timed_out && ties_allowed > 0) {
            const TopkTagRead rb =
                s_ld_tagged_u32(gen_addr((int5){win_words + w, row, 0, 0, 0}, out_topk_idx), tag);
            timed_out |= rb.timed_out;
            b = rb.val;
          }
          if (timed_out) break;
          if ((a | b) == 0u) continue;
          const int elem_base = w_base + (w << 4);
          while ((a != 0u || (b != 0u && ties_allowed > 0)) && out_pos < top_k) {
            const unsigned int ba = (a != 0u) ? (unsigned int)s_u32_find_first(a, SW_FIND_ONE | SW_LSB) : 32u;
            const unsigned int bb = (b != 0u && ties_allowed > 0)
                                        ? (unsigned int)s_u32_find_first(b, SW_FIND_ONE | SW_LSB)
                                        : 32u;
            unsigned int bit;
            if (bb < ba) {
              bit = bb;
              ties_allowed -= 1;
              b &= (b - 1u);
            } else {
              bit = ba;
              a &= (a - 1u);
            }
            const int idx = elem_base + (int)bit;
            // Buffer index in SLM ONLY during the bitmap loop (NO scalar `st_g` before the final
            // `cache_invalidate` completes, so D-cache invalidations can never discard dirty stores!).
            slm_idx[out_pos] = idx;
            out_pos += 1;
          }
        }
      }

      // Ensure every 64-word `st_tnsr` chunk from the final window has landed before overwriting
      // `out_topk_idx` with final scalar `slm_idx[0..top_k-1]` (prevents WAW hazard on early break!).
      #pragma clang loop unroll(disable)
      for (int cw = 0; cw < last_n_words && !timed_out; cw += 64) {
        const int probe = s_i32_min(cw + 63, last_n_words - 1);
        timed_out |=
            s_ld_tagged_u32(gen_addr((int5){probe, row, 0, 0, 0}, out_topk_idx), last_tag).timed_out;
        if (!timed_out) {
          timed_out |= s_ld_tagged_u32(
                           gen_addr((int5){win_words + probe, row, 0, 0, 0}, out_topk_idx), last_tag)
                           .timed_out;
        }
      }

      // internal Track B N-1: Only commit Pass 5 SLM output if EVERY tagged read succeeded and produced
      // all `top_k` winners; otherwise fall through immediately to the exact scalar fallback below!
      if (!timed_out && out_pos == top_k) {
        // Emit final `(idx, score)` pairs AFTER all `cache_invalidate` calls are finished!
        #pragma clang loop unroll(disable)
        for (int k = 0; k < out_pos; ++k) {
          const int idx = slm_idx[k];
          const short sc_i16 = s_i16_ld_g(gen_addr((int5){idx, row, 0, 0, 0}, in_scores));
          s_i32_st_g(gen_addr((int5){k, row, 0, 0, 0}, out_topk_idx), idx);
          s_i16_st_g(gen_addr((int5){k, row, 0, 0, 0}, out_topk_scores), sc_i16);
        }
        // Flush dirty scalar outputs before looping to the next row (in case next row calls invalidate!).
        cache_flush(0);
        continue;
      }
    }

    // Fallback emit for `top_k < 64`, `top_k > 2048`, OR any Pass 5 tag timeout (N-1).
    // Uses tags `0xC3C30000u` (slot 0) and `0xC0000000u` with mask `0xF0000000u` (slot 1,
    // bits[31:28]=0xC, supporting 268,435,455 ties >> L <= 524,288), strictly disjoint from
    // pre-zero (`0x00000000`), Pass 5 bitmap tags (`0x5A5Axxxx` / `0xA5A5xxxx`), AND `-1`
    // padding (`0xFFFFFFFF`) so falling through from Pass 5 or reading `-1` can NEVER false-match!
    const int64 tau32 = (int64)((convert_ushort128_to_uint128(tau_key_v, 0).v1 & 0xFFFFu) | 0xC3C30000u);
    v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, out_topk_idx, tau32, 0, 0);
    if (top_k >= 2) {
      const int64 ties_tag = (int64)(((uint64)ties_v & 0x0FFFFFFFu) | 0xC0000000u);
      v_i32_st_tnsr_partial((int5){1, row, 0, 0, 0}, out_topk_idx, ties_tag, 0, 0);
    }
    cache_invalidate(SW_D | SW_RST_D_PREF);
    const TopkTagRead tau_rd =
        s_ld_tagged_u32(gen_addr((int5){0, row, 0, 0, 0}, out_topk_idx), 0xC3C30000u);
    int fb_timed_out = tau_rd.timed_out;
    unsigned short tau_key = (unsigned short)tau_rd.val;
    int ties_allowed = 1;
    if (!fb_timed_out && top_k >= 2) {
      const TopkTagRead tr = s_ld_hibits_u32(
          gen_addr((int5){1, row, 0, 0, 0}, out_topk_idx), 0xF0000000u, 0xC0000000u);
      fb_timed_out |= tr.timed_out;
      ties_allowed = (int)tr.val;
    }
    if (fb_timed_out) {
      // Zero-tag-dependency exact scalar binary search fallback so winners are NEVER dropped.
      const TopkTauResult exact = scalar_find_tau_and_ties(in_scores, row, lim, top_k);
      tau_key = (unsigned short)exact.tau_key;
      ties_allowed = exact.ties_allowed;
    }

    int out_pos = 0;
    for (int i = 0; i < lim && out_pos < top_k; ++i) {
      const short raw_i16 = s_i16_ld_g(gen_addr((int5){i, row, 0, 0, 0}, in_scores));
      const unsigned short key = bf16_to_order_key_scalar((unsigned short)raw_i16);
      if (key > tau_key) {
        s_i32_st_g(gen_addr((int5){out_pos, row, 0, 0, 0}, out_topk_idx), i);
        s_i16_st_g(gen_addr((int5){out_pos, row, 0, 0, 0}, out_topk_scores), raw_i16);
        out_pos += 1;
      } else if (key == tau_key && ties_allowed > 0) {
        s_i32_st_g(gen_addr((int5){out_pos, row, 0, 0, 0}, out_topk_idx), i);
        s_i16_st_g(gen_addr((int5){out_pos, row, 0, 0, 0}, out_topk_scores), raw_i16);
        out_pos += 1;
        ties_allowed -= 1;
      }
    }
    cache_flush(0);
  }
}

void main(tensor in_primary,
          tensor limits,
          tensor out_primary,
          tensor out_topk_scores,
          int exec_mode,
          int pool_mode,
          int top_k) {
  if (exec_mode == 0) {
    run_kpool4(in_primary, out_primary, pool_mode);
  } else {
    run_radix_topk(in_primary, limits, out_primary, out_topk_scores, top_k);
  }
}
