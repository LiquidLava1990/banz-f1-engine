// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: High-Throughput Fused Paged MLA / DSA / GQA Decode Attention Kernel (BF16)
// with Unified `AttentionMaskMode` Support (Causal, Sliding, Block-Diffusion, Tree Bitmask, DSA Sparse).
//
// Speed Pass 2 (S3) optimizations (100% ABI & W4 P0/P1 parity preserved, .text << 64 KiB):
//   - ZERO SFU LUT usage (`lookup_1c/2c == 0` -> Direct-SCAL safe, full 64 KiB VLM unlocked!).
//   - Full 128-wide `v_bf16_ld_tnsr_b` loads + lane-local `v_convert_bf16_to_f32_all_b` (ZERO `SW_LINEAR`
//     on full 128-elem chunks! Cuts MLA K/V loads from 17 half-width partial loads to 9!).
//   - Unified single-instance token batcher (`q_pb[4], q_sl[4]`) feeding ONE copy each of 4H-4T,
//     4H-1T, 1H-4T, and 1H-1T so `.text` stays strictly well under the 64 KiB I-cache limit!
//   - Paged-block `block_tables` hoisting: loads `phys_blk` ONCE per 128-token block (zero `/` in hot loop!).
//     Power-of-2 shift (`s_u32_find_first`) + last-block cache for DSA sparse (`mask_mode == 3`);
//     32-bit word caching for tree suffix (`mask_mode == 2`).
//   - 4-token block-wise online softmax with `pack4_reduce` (4x fewer serial reductions, 4x fewer `exp`s,
//     and 4x fewer `o_vlm` rescales / VLM round-trips!).
//   - 4-head GQA / absorbed-MLA KV reuse (`head + 3 < h_end && kv_h(h) == kv_h(h+3)`):
//     reads K and V ONCE from HBM per 4 query heads (4x HBM KV bandwidth amplification!).
//     Uses 18 KiB VLM (`q4[40]` + `o4[32]`), safely inside unlocked 64 KiB VLM.
//   - Exact pure-VPU even/odd FP32 zip epilogue when `emit_unnormalized != 0` (Audit P0-6).
//   - Preserves P1-11 bounds guards, P1-19 unsupported head-dim NaN sentinel, NaN-safe partial masking,
//     and fully-masked row output (`0.0`, `LSE = -1e30f`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c mla_dsa_attn_decode_bf16.c

#include "../common/tpc_math_safe.h"

#define BANZ_ATTN_MAX_DV_CHUNKS 8   // 8 * 64 = 512 FP32 lanes
#define BANZ_ATTN_MAX_DQ_CHUNKS 10  // 10 * 64 = 640 FP32 lanes (covers 576 MLA)
#define MLA_FLAG_SOFTCAP        (1 << 17)

static inline float mla_srcp_pos(float x) {
  union { float f; int i; unsigned int u; } u;
  u.f = x;
  const int big = (u.u > 0x7DFFFFFFu) ? 1 : 0;
  const float s = big ? (x * 0.0625f) : x;
  u.f = s;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = y + y * (1.0f - s * y);
  }
  return big ? (y * 0.0625f) : y;
}

// Compact pure-VPU tanh(x) with rolled 3-step NR reciprocal on d = 1 + e in [1, 2]
// (0 SFU LUTs, matches tpc_tanh_f32_safe Remez polynomial and tail behavior identically).
static inline float64 mla_tanh_f32_compact(float64 x) {
  const uint64 xbits = (uint64)x;
  const uint64 sign = xbits & 0x80000000u;
  const uint64 xabs = xbits & 0x7FFFFFFFu;
  const float64 ax = (float64)xabs;
  const float64 u = ax * ax;
  float64 p = 2.298947191e-03f;
  p = v_f32_mac_b(p, u, -8.350013755e-03f, 0);
  p = v_f32_mac_b(p, u, 2.177099697e-02f, 0);
  p = v_f32_mac_b(p, u, -5.395955220e-02f, 0);
  p = v_f32_mac_b(p, u, 1.333330572e-01f, 0);
  p = v_f32_mac_b(p, u, -3.333333433e-01f, 0);
  const float64 t_small = v_f32_mac_b(ax * u, p, ax, 0);
  const float64 e = tpc_exp_f32_safe(-2.0f * ax);
  const float64 d = 1.0f + e;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  }
  const float64 t_large = 1.0f - (2.0f * e) * y;
  const float64 mag = v_f32_sel_less_f32_b(ax, 0.625f, t_small, t_large);
  const float64 res = (float64)(sign | (uint64)mag);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}

#define MLA_BCAST_DG(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#define MLA_ROT_DG(V) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

static inline float64 mla_reduce_add_1(float64 x,
                                       const uchar256 m4,
                                       const uchar256 m2,
                                       const uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 mla_reduce_add_4(float64 s0,
                                       float64 s1,
                                       float64 s2,
                                       float64 s3,
                                       const uchar256 m4,
                                       const uchar256 m2,
                                       const uchar256 m1) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);

  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);

  float64 p = s0;
  p = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p);
  p = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
  p = v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);

  p = p + v_f32_mov_group_b(p, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  p = p + v_f32_shuffle_b(p, m4, 0, 0);
  p = p + v_f32_shuffle_b(p, m2, 0, 0);
  p = p + v_f32_shuffle_b(p, m1, 0, 0);
  return p;
}

static inline float64 mla_max_4dg(float64 p) {
  p = v_f32_max_b(p, v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  p = v_f32_max_b(p, v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  return p;
}

static inline float64 mla_sum_4dg(float64 p) {
  p = p + v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  p = p + v_f32_mov_dual_group_all_b(p, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  return p;
}

static inline float64 tpc_log_pos_f32_safe(float64 x) {
  const float64 safe = v_f32_max_b(x, 1.17549435e-38f);
  const uint64 bits = (uint64)safe;
  int64 exp_i = (int64)(bits >> 23u) - 127;
  uint64 mant_bits = (bits & 0x007FFFFFu) | 0x3F800000u;
  const uint64 big = v_u32_sel_grt_u32_b(mant_bits, 0x3FB504F3u, 1u, 0u);
  mant_bits = mant_bits - (big << 23u);
  exp_i = exp_i + (int64)big;
  const float64 mant = (float64)mant_bits;
  const float64 ln_m = tpc_log1p_unit_f32_safe(mant - 1.0f);
  const float64 exp_f = v_convert_i32_to_f32_b(exp_i, SW_RHNE);
  return v_f32_mac_b(exp_f, 0.6931471805599453f, ln_m, 0);
}

static inline uint64 mla_rep_byte4(uint64 b) {
  b = b | (b << 8u);
  return b | (b << 16u);
}

static inline float128 mla_zip_even_odd_f32(float64 ev, float64 od, const uint64 lanes_u) {
  const uint64 g_bit = (lanes_u & 8u) << 2u; // 0x00 for group 0, 0x20 for group 1 (intra-group!)
  const uint64 base_a = 0x80u | g_bit | ((lanes_u & 7u) >> 1u);
  const uchar256 idx_a = (uchar256)mla_rep_byte4(base_a);
  const uchar256 idx_b = (uchar256)mla_rep_byte4(base_a | 4u);
  const uint64 odd_lane = lanes_u & 1u;

  const float64 z_a = v_f32_sel_eq_u32_b(
      odd_lane, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      odd_lane, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));

  const float64 za_g1_to_g0 = v_f32_mov_group_b(
      z_a, 0xFFFFFFFFu,
      SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      z_a);
  const float64 zb_g0_to_g1 = v_f32_mov_group_b(
      z_b, 0xFFFFFFFFu,
      SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      z_b);

  float64 lo = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo);
  lo         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo);
  lo         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo);

  float64 hi = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi);
  hi         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi);
  hi         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi);

  const float128 res = {lo, hi};
  return res;
}

#define Q4(H, C) (q4[(H) * BANZ_ATTN_MAX_DQ_CHUNKS + (C)])
#define O4(H, C) (o4[(H) * BANZ_ATTN_MAX_DV_CHUNKS + (C)])

void main(tensor q,
          tensor k_cache,
          tensor v_cache,
          tensor block_tables,
          tensor seq_meta,
          tensor mask_or_indices,
          tensor out,
          tensor out_lse,
          float scale,
          int mask_mode,
          int sliding_window,
          int diff_block_size,
          int num_kv_heads,
          int emit_unnormalized,
          int flags,
          float softcap) {
  const float raw_cap = (flags & MLA_FLAG_SOFTCAP) ? softcap : 0.0f;
  union { float f; unsigned int u; } cap_u;
  cap_u.f = raw_cap;
  const int use_softcap =
      ((cap_u.u & 0x80000000u) == 0u && cap_u.u >= 0x00800000u && cap_u.u < 0x7F800000u) ? 1 : 0;
  const float inv_softcap = use_softcap ? mla_srcp_pos(raw_cap) : 1.0f;
  const int d_qk = get_dim_size(q, 0);
  const int h_q = get_dim_size(q, 1);
  const int num_q = get_dim_size(q, 2);
  const int d_v = get_dim_size(v_cache, 0);
  const int block_tokens = get_dim_size(k_cache, 1);
  const int num_cache_blocks = get_dim_size(k_cache, 3);
  const int max_blocks_per_seq = get_dim_size(block_tables, 0);
  const int bt_rows = get_dim_size(block_tables, 1);
  const int meta_rows = get_dim_size(seq_meta, 1);
  const int mask_dim0 = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(mask_or_indices, 0) : 0;
  const int mask_rows = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(mask_or_indices, 1) : num_q;
  const int h_kv = (num_kv_heads > 0) ? num_kv_heads : 1;
  const int gqa_group = (h_q >= h_kv) ? (h_q / h_kv) : 1;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  // P1-19: Fail loudly with NaN error sentinel instead of silently truncating unsupported head dims.
  if (d_qk <= 0 || d_qk > BANZ_ATTN_MAX_DQ_CHUNKS * 64 ||
      d_v <= 0 || d_v > BANZ_ATTN_MAX_DV_CHUNKS * 64 ||
      block_tokens <= 0 || num_cache_blocks <= 0 || max_blocks_per_seq <= 0) {
    if (begin[0] == 0 && begin[1] == 0 && h_q > 0 && num_q > 0 &&
        get_dim_size(out_lse, 0) > 0 && get_dim_size(out_lse, 1) > 0) {
      const float64 nan_v = (float64)(uint64)0x7FC00000u;
      v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, out_lse, nan_v, 0, 0);
    }
    return;
  }

  const int dq_full128 = d_qk >> 7;
  const int dq_tail    = d_qk & 127;
  const int dv_full128 = d_v >> 7;
  const int dv_tail    = d_v & 127;
  const int dv_chunks  = (d_v + 63) >> 6;
  const int eff_num_q  = s_i32_min(num_q, s_i32_min(bt_rows, s_i32_min(meta_rows, mask_rows)));
  const int h_end      = s_i32_min(end[0], h_q);
  const int q_end      = s_i32_min(end[1], eff_num_q);

  const int is_pow2_blk = ((block_tokens & (block_tokens - 1)) == 0) ? 1 : 0;
  const int blk_shift =
      is_pow2_blk ? (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB) : 0;
  const int blk_mask = block_tokens - 1;

  const uint64 lanes_u = read_lane_id_4b_b();
  const int64 lanes    = (int64)lanes_u;
  const uint64 g       = lanes_u & 7u;
  const uchar256 m4    = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  // Flat 1D private VLM arrays (18 KiB total, safely inside unlocked 64 KiB VLM).
  float64 q4[4 * BANZ_ATTN_MAX_DQ_CHUNKS];
  float64 o4[4 * BANZ_ATTN_MAX_DV_CHUNKS];

  for (int q_row = begin[1]; q_row < q_end; ++q_row) {
    const int kv_len     = s_i32_max(s_i32_ld_g(gen_addr((int5){0, q_row, 0, 0, 0}, seq_meta)), 0);
    const int q_pos      = s_i32_ld_g(gen_addr((int5){1, q_row, 0, 0, 0}, seq_meta));
    const int prefix_len = s_i32_ld_g(gen_addr((int5){2, q_row, 0, 0, 0}, seq_meta));
    const int raw_sparse = s_i32_ld_g(gen_addr((int5){3, q_row, 0, 0, 0}, seq_meta));
    const int sparse_count = s_i32_min(s_i32_max(raw_sparse, 0), mask_dim0);

    const int vis_start = (sliding_window > 0) ? s_i32_max(0, q_pos - sliding_window + 1) : 0;
    int vis_end = kv_len;
    if (mask_mode == 0) {
      vis_end = s_i32_min(kv_len, s_i32_max(q_pos + 1, 0));
    } else if (mask_mode == 1) {
      const int bs = (diff_block_size > 1) ? diff_block_size : 1;
      const int blk_end_pos = (q_pos >= 0) ? (((q_pos / bs) + 1) * bs) : 0;
      vis_end = s_i32_min(kv_len, s_i32_max(blk_end_pos, 0));
    }
    const int dense_end = (mask_mode == 2) ? s_i32_min(vis_end, s_i32_max(prefix_len, 0)) : vis_end;
    const int win_min   = (sliding_window > 0) ? (q_pos - sliding_window) : -1;

    int head = begin[0];
    #pragma clang loop unroll(disable)
    while (head < h_end) {
      const int kv_h0 = (h_kv == 1) ? 0 : (head / gqa_group);
      const int n_grp =
          ((head + 3 < h_end) && (kv_h0 == ((h_kv == 1) ? 0 : ((head + 3) / gqa_group)))) ? 4 : 1;

      // Single shared query loader & accumulator zeroer.
      #pragma clang loop unroll(disable)
      for (int hh = 0; hh < n_grp; ++hh) {
        const int hi = head + hh;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < dq_full128; ++c) {
          const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c << 7, hi, q_row, 0, 0}, q);
          const float128 qf = v_convert_bf16_to_f32_all_b(raw);
          Q4(hh, (c << 1) + 0) = qf.v1 * scale;
          Q4(hh, (c << 1) + 1) = qf.v2 * scale;
        }
        if (dq_tail > 0) {
          const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
              (int5){dq_full128 << 7, hi, q_row, 0, 0}, q, (char)(dq_tail - 1), 0);
          const float128 qf = convert_bfloat128_to_float128(raw, SW_LINEAR);
          Q4(hh, (dq_full128 << 1) + 0) =
              v_f32_sel_less_i32_b(lanes, dq_tail, qf.v1 * scale, 0.0f);
          if (dq_tail > 64) {
            Q4(hh, (dq_full128 << 1) + 1) =
                v_f32_sel_less_i32_b(lanes + 64, dq_tail, qf.v2 * scale, 0.0f);
          }
        }
        for (int c = 0; c < dv_chunks; ++c) {
          O4(hh, c) = 0.0f;
        }
      }

      float64 m_st = -1.0e30f;
      float64 l_st = 0.0f;

      // Unified token-batch state across ALL 4 mask modes: produces up to 4 valid (pb, sl) pairs
      // per iteration while hoisting `phys_blk` lookups per 128-token block (ZERO duplicate steps!).
      int cur_pos    = (mask_mode == 3) ? 0 : vis_start;
      int cached_lb  = -1;
      int cached_pb  = -1;
      int cached_wi  = -1;
      unsigned int cached_w = 0u;
      int blk_rem    = 0;
      int blk_sl     = 0;

      #pragma clang loop unroll(disable)
      for (;;) {
        int q_pb0 = 0, q_sl0 = 0, q_pb1 = 0, q_sl1 = 0;
        int q_pb2 = 0, q_sl2 = 0, q_pb3 = 0, q_sl3 = 0;
        int q_cnt = 0;

        // Ultra-fast contiguous block refill (modes 0, 1, and prefix of mode 2).
        if (mask_mode != 3 && cur_pos < dense_end) {
          if (blk_rem >= 4) {
            q_pb0 = cached_pb; q_sl0 = blk_sl + 0;
            q_pb1 = cached_pb; q_sl1 = blk_sl + 1;
            q_pb2 = cached_pb; q_sl2 = blk_sl + 2;
            q_pb3 = cached_pb; q_sl3 = blk_sl + 3;
            q_cnt = 4;
            blk_sl += 4;
            blk_rem -= 4;
            cur_pos += 4;
          } else {
            while (q_cnt < 4 && cur_pos < dense_end) {
              if (blk_rem == 0) {
                const int lb = is_pow2_blk ? (cur_pos >> blk_shift) : (cur_pos / block_tokens);
                if (lb < 0 || lb >= max_blocks_per_seq) {
                  cur_pos = dense_end;
                  break;
                }
                const int sl = is_pow2_blk ? (cur_pos & blk_mask) : (cur_pos - lb * block_tokens);
                const int take = s_i32_min(dense_end - cur_pos, block_tokens - sl);
                cached_lb = lb;
                cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, block_tables));
                if (cached_pb < 0 || cached_pb >= num_cache_blocks) {
                  cur_pos += take;
                  continue;
                }
                blk_sl = sl;
                blk_rem = take;
                if (q_cnt == 0 && blk_rem >= 4) {
                  q_pb0 = cached_pb; q_sl0 = blk_sl + 0;
                  q_pb1 = cached_pb; q_sl1 = blk_sl + 1;
                  q_pb2 = cached_pb; q_sl2 = blk_sl + 2;
                  q_pb3 = cached_pb; q_sl3 = blk_sl + 3;
                  q_cnt = 4;
                  blk_sl += 4;
                  blk_rem -= 4;
                  cur_pos += 4;
                  break;
                }
              }
              if (q_cnt == 0) { q_pb0 = cached_pb; q_sl0 = blk_sl; }
              else if (q_cnt == 1) { q_pb1 = cached_pb; q_sl1 = blk_sl; }
              else if (q_cnt == 2) { q_pb2 = cached_pb; q_sl2 = blk_sl; }
              else { q_pb3 = cached_pb; q_sl3 = blk_sl; }
              q_cnt += 1;
              blk_sl += 1;
              blk_rem -= 1;
              cur_pos += 1;
            }
          }
        } else if (mask_mode == 2) {
          // Tree-bitmask suffix [max(vis_start, dense_end), vis_end).
          while (q_cnt < 4 && cur_pos < vis_end) {
            const int pos = cur_pos++;
            const int rel = pos - prefix_len;
            const int wi = rel >> 5;
            if (wi < 0 || wi >= mask_dim0) {
              cur_pos = vis_end;
              break;
            }
            if (wi != cached_wi) {
              cached_wi = wi;
              cached_w = (unsigned int)s_i32_ld_g(
                  gen_addr((int5){wi, q_row, 0, 0, 0}, mask_or_indices));
            }
            if (((cached_w >> (rel & 31)) & 1u) == 0u) continue;
            const int lb = is_pow2_blk ? (pos >> blk_shift) : (pos / block_tokens);
            if (lb < 0 || lb >= max_blocks_per_seq) continue;
            if (lb != cached_lb) {
              cached_lb = lb;
              cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, block_tables));
            }
            if (cached_pb < 0 || cached_pb >= num_cache_blocks) continue;
            const int sl = is_pow2_blk ? (pos & blk_mask) : (pos - lb * block_tokens);
            if (q_cnt == 0) { q_pb0 = cached_pb; q_sl0 = sl; }
            else if (q_cnt == 1) { q_pb1 = cached_pb; q_sl1 = sl; }
            else if (q_cnt == 2) { q_pb2 = cached_pb; q_sl2 = sl; }
            else { q_pb3 = cached_pb; q_sl3 = sl; }
            q_cnt += 1;
          }
        } else if (mask_mode == 3) {
          // DSA sparse indices [0, sparse_count) with cached `last_lb -> last_pb`.
          while (q_cnt < 4 && cur_pos < sparse_count) {
            const int step = cur_pos++;
            const int kv_pos = s_i32_ld_g(gen_addr((int5){step, q_row, 0, 0, 0}, mask_or_indices));
            if (kv_pos < 0 || kv_pos >= kv_len) continue;
            if (sliding_window > 0 && kv_pos <= win_min) continue;
            const int lb = is_pow2_blk ? (kv_pos >> blk_shift) : (kv_pos / block_tokens);
            if (lb < 0 || lb >= max_blocks_per_seq) continue;
            if (lb != cached_lb) {
              cached_lb = lb;
              cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, block_tables));
            }
            if (cached_pb < 0 || cached_pb >= num_cache_blocks) continue;
            const int sl = is_pow2_blk ? (kv_pos & blk_mask) : (kv_pos - lb * block_tokens);
            if (q_cnt == 0) { q_pb0 = cached_pb; q_sl0 = sl; }
            else if (q_cnt == 1) { q_pb1 = cached_pb; q_sl1 = sl; }
            else if (q_cnt == 2) { q_pb2 = cached_pb; q_sl2 = sl; }
            else { q_pb3 = cached_pb; q_sl3 = sl; }
            q_cnt += 1;
          }
        }

        if (q_cnt == 0) {
          break;
        }

        if (q_cnt < 4 || use_softcap != 0 || dv_tail > 0 || (n_grp == 1 && dq_tail > 0)) {
          // Unified single-token path for tails, logit softcap, and cold non-128-aligned D_v
          // (or leftover single-head D_qk tail), keeping 4H-4T hot paths (incl. D=576/512) untouched.
          #pragma clang loop unroll(disable)
          for (int tk = 0; tk < q_cnt; ++tk) {
            const int pb = (tk == 0) ? q_pb0 : ((tk == 1) ? q_pb1 : ((tk == 2) ? q_pb2 : q_pb3));
            const int sl = (tk == 0) ? q_sl0 : ((tk == 1) ? q_sl1 : ((tk == 2) ? q_sl2 : q_sl3));
            float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int c = 0; c < dq_full128; ++c) {
              const float128 kf = v_convert_bf16_to_f32_all_b(
                  v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, k_cache));
              const int c0 = c << 1, c1 = c0 + 1;
              d0 = v_f32_mac_b(Q4(0, c0), kf.v1, v_f32_mac_b(Q4(0, c1), kf.v2, d0, 0), 0);
              if (n_grp == 4) {
                d1 = v_f32_mac_b(Q4(1, c0), kf.v1, v_f32_mac_b(Q4(1, c1), kf.v2, d1, 0), 0);
                d2 = v_f32_mac_b(Q4(2, c0), kf.v1, v_f32_mac_b(Q4(2, c1), kf.v2, d2, 0), 0);
                d3 = v_f32_mac_b(Q4(3, c0), kf.v1, v_f32_mac_b(Q4(3, c1), kf.v2, d3, 0), 0);
              }
            }
            if (dq_tail > 0) {
              const float128 kf = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_partial_b((int5){dq_full128 << 7, sl, kv_h0, pb, 0}, k_cache,
                                           (char)(dq_tail - 1), 0), SW_LINEAR);
              const float64 k0 = v_f32_sel_less_i32_b(lanes, dq_tail, kf.v1, 0.0f);
              const int c0 = dq_full128 << 1;
              d0 = v_f32_mac_b(Q4(0, c0), k0, d0, 0);
              if (n_grp == 4) {
                d1 = v_f32_mac_b(Q4(1, c0), k0, d1, 0);
                d2 = v_f32_mac_b(Q4(2, c0), k0, d2, 0);
                d3 = v_f32_mac_b(Q4(3, c0), k0, d3, 0);
              }
              if (dq_tail > 64) {
                const float64 k1 = v_f32_sel_less_i32_b(lanes + 64, dq_tail, kf.v2, 0.0f);
                d0 = v_f32_mac_b(Q4(0, c0 + 1), k1, d0, 0);
                if (n_grp == 4) {
                  d1 = v_f32_mac_b(Q4(1, c0 + 1), k1, d1, 0);
                  d2 = v_f32_mac_b(Q4(2, c0 + 1), k1, d2, 0);
                  d3 = v_f32_mac_b(Q4(3, c0 + 1), k1, d3, 0);
                }
              }
            }
            float64 sp = (n_grp == 4)
                             ? mla_reduce_add_4(d0, d1, d2, d3, m4, m2, m1)
                             : mla_reduce_add_1(d0, m4, m2, m1);
            if (use_softcap != 0) {
              sp = (float64)raw_cap * mla_tanh_f32_compact(sp * (float64)inv_softcap);
            }
            const float64 mn = v_f32_max_b(sp, m_st);
            float64 e0 = 0.0f, e1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int ei = 0; ei < 2; ++ei) {
              const float64 ev = tpc_exp_f32_safe((ei == 0) ? (m_st - mn) : (sp - mn));
              if (ei == 0) e0 = ev;
              else e1 = ev;
            }
            const float64 ap = v_f32_sel_grt_f32_b(l_st, 0.0f, e0, 0.0f);
            const float64 bp = e1;
            l_st = v_f32_mac_b(l_st, ap, bp, 0);
            m_st = mn;
            #pragma clang loop unroll(disable)
            for (int c = 0; c < dv_full128; ++c) {
              const float128 vf = v_convert_bf16_to_f32_all_b(
                  v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, v_cache));
              const int c0 = c << 1, c1 = c0 + 1;
              float64 ar = ap, br = bp;
              #pragma clang loop unroll(disable)
              for (int hh = 0; hh < n_grp; ++hh) {
                const float64 a = (n_grp == 4) ? MLA_BCAST_DG(ar, 0) : ap;
                const float64 b = (n_grp == 4) ? MLA_BCAST_DG(br, 0) : bp;
                O4(hh, c0) = v_f32_mac_b(b, vf.v1, O4(hh, c0) * a, 0);
                O4(hh, c1) = v_f32_mac_b(b, vf.v2, O4(hh, c1) * a, 0);
                ar = MLA_ROT_DG(ar); br = MLA_ROT_DG(br);
              }
            }
            if (dv_tail > 0) {
              const float128 vf = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_partial_b((int5){dv_full128 << 7, sl, kv_h0, pb, 0}, v_cache,
                                           (char)(dv_tail - 1), 0), SW_LINEAR);
              const float64 v0 = v_f32_sel_less_i32_b(lanes, dv_tail, vf.v1, 0.0f);
              const int c0 = dv_full128 << 1;
              float64 ar = ap, br = bp;
              #pragma clang loop unroll(disable)
              for (int hh = 0; hh < n_grp; ++hh) {
                const float64 a = (n_grp == 4) ? MLA_BCAST_DG(ar, 0) : ap;
                const float64 b = (n_grp == 4) ? MLA_BCAST_DG(br, 0) : bp;
                O4(hh, c0) = v_f32_mac_b(b, v0, O4(hh, c0) * a, 0);
                if (dv_tail > 64) {
                  const float64 v1 = v_f32_sel_less_i32_b(lanes + 64, dv_tail, vf.v2, 0.0f);
                  O4(hh, c0 + 1) = v_f32_mac_b(b, v1, O4(hh, c0 + 1) * a, 0);
                }
                ar = MLA_ROT_DG(ar); br = MLA_ROT_DG(br);
              }
            }
          }
          continue;
        }

        if (n_grp == 4) {
          // HOT 4-head x 4-token update (4x KV reuse + 5 exps / 16 pairs!).
          float64 t0h0 = 0.0f, t0h1 = 0.0f, t0h2 = 0.0f, t0h3 = 0.0f;
          float64 t1h0 = 0.0f, t1h1 = 0.0f, t1h2 = 0.0f, t1h3 = 0.0f;
          float64 t2h0 = 0.0f, t2h1 = 0.0f, t2h2 = 0.0f, t2h3 = 0.0f;
          float64 t3h0 = 0.0f, t3h1 = 0.0f, t3h2 = 0.0f, t3h3 = 0.0f;

          #pragma clang loop unroll(disable)
          for (int c = 0; c < dq_full128; ++c) {
            const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
            const bfloat128 r0 = v_bf16_ld_tnsr_b((int5){col, q_sl0, kv_h0, q_pb0, 0}, k_cache);
            const bfloat128 r1 = v_bf16_ld_tnsr_b((int5){col, q_sl1, kv_h0, q_pb1, 0}, k_cache);
            const bfloat128 r2 = v_bf16_ld_tnsr_b((int5){col, q_sl2, kv_h0, q_pb2, 0}, k_cache);
            const bfloat128 r3 = v_bf16_ld_tnsr_b((int5){col, q_sl3, kv_h0, q_pb3, 0}, k_cache);
            const float128 k0 = v_convert_bf16_to_f32_all_b(r0);
            const float128 k1 = v_convert_bf16_to_f32_all_b(r1);
            const float128 k2 = v_convert_bf16_to_f32_all_b(r2);
            const float128 k3 = v_convert_bf16_to_f32_all_b(r3);
            float64 qa = Q4(0, c0), qb = Q4(0, c1);
            t0h0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, t0h0, 0), 0);
            t1h0 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, t1h0, 0), 0);
            t2h0 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, t2h0, 0), 0);
            t3h0 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, t3h0, 0), 0);
            qa = Q4(1, c0); qb = Q4(1, c1);
            t0h1 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, t0h1, 0), 0);
            t1h1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, t1h1, 0), 0);
            t2h1 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, t2h1, 0), 0);
            t3h1 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, t3h1, 0), 0);
            qa = Q4(2, c0); qb = Q4(2, c1);
            t0h2 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, t0h2, 0), 0);
            t1h2 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, t1h2, 0), 0);
            t2h2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, t2h2, 0), 0);
            t3h2 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, t3h2, 0), 0);
            qa = Q4(3, c0); qb = Q4(3, c1);
            t0h3 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, t0h3, 0), 0);
            t1h3 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, t1h3, 0), 0);
            t2h3 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, t2h3, 0), 0);
            t3h3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, t3h3, 0), 0);
          }
          if (dq_tail > 0) {
            const int col = dq_full128 << 7, c0 = dq_full128 << 1;
            const char pc = (char)(dq_tail - 1);
            const int64 lhi = lanes + 64;
            #pragma clang loop unroll(disable)
            for (int tk = 0; tk < 4; ++tk) {
              const int pb = (tk == 0) ? q_pb0 : ((tk == 1) ? q_pb1 : ((tk == 2) ? q_pb2 : q_pb3));
              const int sl = (tk == 0) ? q_sl0 : ((tk == 1) ? q_sl1 : ((tk == 2) ? q_sl2 : q_sl3));
              const float128 kt = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_partial_b((int5){col, sl, kv_h0, pb, 0}, k_cache, pc, 0), SW_LINEAR);
              const float64 ka = v_f32_sel_less_i32_b(lanes, dq_tail, kt.v1, 0.0f);
              const float64 kb = (dq_tail > 64) ? v_f32_sel_less_i32_b(lhi, dq_tail, kt.v2, 0.0f) : (float64)0.0f;
              const float64 p0 = v_f32_mac_b(Q4(0, c0), ka, (dq_tail > 64) ? (Q4(0, c0 + 1) * kb) : (float64)0.0f, 0);
              const float64 p1 = v_f32_mac_b(Q4(1, c0), ka, (dq_tail > 64) ? (Q4(1, c0 + 1) * kb) : (float64)0.0f, 0);
              const float64 p2 = v_f32_mac_b(Q4(2, c0), ka, (dq_tail > 64) ? (Q4(2, c0 + 1) * kb) : (float64)0.0f, 0);
              const float64 p3 = v_f32_mac_b(Q4(3, c0), ka, (dq_tail > 64) ? (Q4(3, c0 + 1) * kb) : (float64)0.0f, 0);
              if (tk == 0) { t0h0 += p0; t0h1 += p1; t0h2 += p2; t0h3 += p3; }
              else if (tk == 1) { t1h0 += p0; t1h1 += p1; t1h2 += p2; t1h3 += p3; }
              else if (tk == 2) { t2h0 += p0; t2h1 += p1; t2h2 += p2; t2h3 += p3; }
              else { t3h0 += p0; t3h1 += p1; t3h2 += p2; t3h3 += p3; }
            }
          }

          float64 dt_arr[4];
          #pragma clang loop unroll(disable)
          for (int tk = 0; tk < 4; ++tk) {
            const float64 a0 = (tk == 0) ? t0h0 : ((tk == 1) ? t1h0 : ((tk == 2) ? t2h0 : t3h0));
            const float64 a1 = (tk == 0) ? t0h1 : ((tk == 1) ? t1h1 : ((tk == 2) ? t2h1 : t3h1));
            const float64 a2 = (tk == 0) ? t0h2 : ((tk == 1) ? t1h2 : ((tk == 2) ? t2h2 : t3h2));
            const float64 a3 = (tk == 0) ? t0h3 : ((tk == 1) ? t1h3 : ((tk == 2) ? t2h3 : t3h3));
            dt_arr[tk] = mla_reduce_add_4(a0, a1, a2, a3, m4, m2, m1);
          }
          const float64 st0 = dt_arr[0], st1 = dt_arr[1], st2 = dt_arr[2], st3 = dt_arr[3];
          const float64 m_blk = v_f32_max_b(v_f32_max_b(st0, st1), v_f32_max_b(st2, st3));
          const float64 m_new = v_f32_max_b(m_st, m_blk);
          float64 ex_in[5] = {m_st - m_new, st0 - m_new, st1 - m_new, st2 - m_new, st3 - m_new};
          float64 ex_out[5];
          #pragma clang loop unroll(disable)
          for (int ei = 0; ei < 5; ++ei) {
            ex_out[ei] = tpc_exp_f32_safe(ex_in[ei]);
          }
          const float64 ap  = v_f32_sel_grt_f32_b(l_st, 0.0f, ex_out[0], 0.0f);
          const float64 wt0 = ex_out[1];
          const float64 wt1 = ex_out[2];
          const float64 wt2 = ex_out[3];
          const float64 wt3 = ex_out[4];
          l_st = v_f32_mac_b(l_st, ap, (wt0 + wt1) + (wt2 + wt3), 0);
          m_st = m_new;

          #pragma clang loop unroll(disable)
          for (int c = 0; c < dv_full128; ++c) {
            const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
            const float128 v0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl0, kv_h0, q_pb0, 0}, v_cache));
            const float128 v1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl1, kv_h0, q_pb1, 0}, v_cache));
            const float128 v2 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl2, kv_h0, q_pb2, 0}, v_cache));
            const float128 v3 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl3, kv_h0, q_pb3, 0}, v_cache));
            float64 ar = ap, r0 = wt0, r1 = wt1, r2 = wt2, r3 = wt3;
            #pragma clang loop unroll(disable)
            for (int hh = 0; hh < 4; ++hh) {
              const float64 a  = MLA_BCAST_DG(ar, 0);
              const float64 w0 = MLA_BCAST_DG(r0, 0);
              const float64 w1 = MLA_BCAST_DG(r1, 0);
              const float64 w2 = MLA_BCAST_DG(r2, 0);
              const float64 w3 = MLA_BCAST_DG(r3, 0);
              float64 oa = O4(hh, c0) * a, ob = O4(hh, c1) * a;
              oa = v_f32_mac_b(w0, v0.v1, oa, 0); ob = v_f32_mac_b(w0, v0.v2, ob, 0);
              oa = v_f32_mac_b(w1, v1.v1, oa, 0); ob = v_f32_mac_b(w1, v1.v2, ob, 0);
              oa = v_f32_mac_b(w2, v2.v1, oa, 0); ob = v_f32_mac_b(w2, v2.v2, ob, 0);
              oa = v_f32_mac_b(w3, v3.v1, oa, 0); ob = v_f32_mac_b(w3, v3.v2, ob, 0);
              O4(hh, c0) = oa; O4(hh, c1) = ob;
              ar = MLA_ROT_DG(ar); r0 = MLA_ROT_DG(r0); r1 = MLA_ROT_DG(r1);
              r2 = MLA_ROT_DG(r2); r3 = MLA_ROT_DG(r3);
            }
          }
        } else {
          // HOT 1-head x 4-token update (1 packed reduce + 2 exps / 4 toks!).
          float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int c = 0; c < dq_full128; ++c) {
            const int col = c << 7;
            const float64 qa = Q4(0, (c << 1) + 0), qb = Q4(0, (c << 1) + 1);
            const float128 k0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl0, kv_h0, q_pb0, 0}, k_cache));
            const float128 k1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl1, kv_h0, q_pb1, 0}, k_cache));
            const float128 k2 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl2, kv_h0, q_pb2, 0}, k_cache));
            const float128 k3 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl3, kv_h0, q_pb3, 0}, k_cache));
            d0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, d0, 0), 0);
            d1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, d1, 0), 0);
            d2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, d2, 0), 0);
            d3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, d3, 0), 0);
          }
          const float64 sp = mla_reduce_add_4(d0, d1, d2, d3, m4, m2, m1);
          const float64 mn = v_f32_max_b(m_st, mla_max_4dg(sp));
          float64 e0 = 0.0f, e1 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int ei = 0; ei < 2; ++ei) {
            const float64 ev = tpc_exp_f32_safe((ei == 0) ? (m_st - mn) : (sp - mn));
            if (ei == 0) e0 = ev;
            else e1 = ev;
          }
          const float64 al = v_f32_sel_grt_f32_b(l_st, 0.0f, e0, 0.0f);
          const float64 wp = e1;
          l_st = v_f32_mac_b(l_st, al, mla_sum_4dg(wp), 0);
          m_st = mn;
          const float64 w0 = MLA_BCAST_DG(wp, 0), w1 = MLA_BCAST_DG(wp, 1);
          const float64 w2 = MLA_BCAST_DG(wp, 2), w3 = MLA_BCAST_DG(wp, 3);

          #pragma clang loop unroll(disable)
          for (int c = 0; c < dv_full128; ++c) {
            const int col = c << 7;
            const float128 v0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl0, kv_h0, q_pb0, 0}, v_cache));
            const float128 v1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl1, kv_h0, q_pb1, 0}, v_cache));
            const float128 v2 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl2, kv_h0, q_pb2, 0}, v_cache));
            const float128 v3 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col, q_sl3, kv_h0, q_pb3, 0}, v_cache));
            float64 oa = O4(0, (c << 1) + 0) * al;
            float64 ob = O4(0, (c << 1) + 1) * al;
            oa = v_f32_mac_b(w0, v0.v1, oa, 0); ob = v_f32_mac_b(w0, v0.v2, ob, 0);
            oa = v_f32_mac_b(w1, v1.v1, oa, 0); ob = v_f32_mac_b(w1, v1.v2, ob, 0);
            oa = v_f32_mac_b(w2, v2.v1, oa, 0); ob = v_f32_mac_b(w2, v2.v2, ob, 0);
            oa = v_f32_mac_b(w3, v3.v1, oa, 0); ob = v_f32_mac_b(w3, v3.v2, ob, 0);
            O4(0, (c << 1) + 0) = oa;
            O4(0, (c << 1) + 1) = ob;
          }
        }
      }

      // Single shared epilogue (rotates `m_st`/`l_st` dual-groups when `n_grp == 4`!).
      float64 mr = m_st, lr = l_st;
      #pragma clang loop unroll(disable)
      for (int hh = 0; hh < n_grp; ++hh) {
        const int hi = head + hh;
        const float64 mv = (n_grp == 4) ? MLA_BCAST_DG(mr, 0) : m_st;
        const float64 lv = (n_grp == 4) ? MLA_BCAST_DG(lr, 0) : l_st;
        if (emit_unnormalized != 0) {
          #pragma clang loop unroll(disable)
          for (int c = 0; c < dv_full128; ++c) {
            const int col = c << 7;
            const float128 lin =
                mla_zip_even_odd_f32(O4(hh, (c << 1) + 0), O4(hh, (c << 1) + 1), lanes_u);
            v_f32_st_tnsr((int5){col,      hi, q_row, 0, 0}, out, lin.v1);
            v_f32_st_tnsr((int5){col + 64, hi, q_row, 0, 0}, out, lin.v2);
          }
          if (dv_tail > 0) {
            const int col = dv_full128 << 7;
            const int n0 = s_i32_min(64, dv_tail);
            if (n0 == 64) {
              v_f32_st_tnsr((int5){col, hi, q_row, 0, 0}, out, O4(hh, (dv_full128 << 1) + 0));
            } else {
              v_f32_st_tnsr_partial((int5){col, hi, q_row, 0, 0}, out,
                                    O4(hh, (dv_full128 << 1) + 0), (char)(n0 - 1), 0);
            }
            if (dv_tail > 64) {
              v_f32_st_tnsr_partial((int5){col + 64, hi, q_row, 0, 0}, out,
                                    O4(hh, (dv_full128 << 1) + 1), (char)(dv_tail - 65), 0);
            }
          }
          v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, out_lse, lv, 0, 0);
        } else {
          const float64 inv_l = tpc_rcp_nonneg_f32(lv);
          #pragma clang loop unroll(disable)
          for (int c = 0; c < dv_full128; ++c) {
            const float128 pair = {
                O4(hh, (c << 1) + 0) * inv_l,
                O4(hh, (c << 1) + 1) * inv_l,
            };
            v_bf16_st_tnsr((int5){c << 7, hi, q_row, 0, 0}, out,
                           convert_float128_to_bfloat128(pair, SW_RHNE));
          }
          if (dv_tail > 0) {
            const float64 sec =
                (dv_tail > 64) ? (O4(hh, (dv_full128 << 1) + 1) * inv_l) : (float64)0.0f;
            const float128 pair = {O4(hh, (dv_full128 << 1) + 0) * inv_l, sec};
            v_bf16_st_tnsr_partial((int5){dv_full128 << 7, hi, q_row, 0, 0}, out,
                                   convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE),
                                   (char)(dv_tail - 1), 0);
          }
          const float64 lse = v_f32_sel_grt_f32_b(lv, 0.0f, mv + tpc_log_pos_f32_safe(lv), mv);
          v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, out_lse, lse, 0, 0);
        }
        mr = MLA_ROT_DG(mr);
        lr = MLA_ROT_DG(lr);
      }

      head += n_grp;
    }
  }
}
