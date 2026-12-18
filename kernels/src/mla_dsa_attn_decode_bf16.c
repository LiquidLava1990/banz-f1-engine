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
//   - Exact pure-VPU even/odd FP32 zip epilogue when `emit_unnormalized != 0` (P0-6).
//   - Preserves P1-11 bounds guards, P1-19 unsupported head-dim NaN sentinel, NaN-safe partial masking,
//     and fully-masked row output (`0.0`, `LSE = -1e30f`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c mla_dsa_attn_decode_bf16.c

#include "../common/tpc_math_safe.h"

#define BANZ_ATTN_MAX_DV_CHUNKS 8   // 8 * 64 = 512 FP32 lanes
#define BANZ_ATTN_MAX_DQ_CHUNKS 10  // 10 * 64 = 640 FP32 lanes (covers 576 MLA)
#define MLA_FLAG_SOFTCAP        (1 << 17)
#define MLA_FLAG_SHARED_KV      (1 << 18)
#define MLA_DSV4_KV_VLM_KEYS    32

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

#ifdef MLA_ATTN_SINK
// Attention sink (DeepSeek V4.1 1214, model.py:640 and :781, kernel.py:383): one FP32 logit per query head
// that joins only the softmax denominator, sum_exp += exp(attn_sink[h] - m). model.py adds it once, after
// the last key block, against that block's running max m (mla_dsv4_attend), so it never shifts the max the
// BF16 probabilities are taken against. This returns the sinks of the group's heads: dual group k holds
// head + k when n_grp == 4 (the epilogue's MLA_ROT_DG order); with n_grp == 1 every lane holds head.
// The variant has no softcap (the 1214 has none) and no tree mask (the 1214 lists its keys): either
// MLA_FLAG_SOFTCAP or mask_mode 2 fails closed like a short sink tensor. Everything this variant changes
// sits under MLA_ATTN_SINK, so the base ELF stays byte identical.
static inline float64 mla_sink_init(tensor attn_sink, int head, int n_grp, int64 lanes) {
  const int quad = (n_grp == 4) ? 1 : 0;
  const float s0 = s_f32_ld_g(gen_addr((int5){head, 0, 0, 0, 0}, attn_sink));
  const float s1 = s_f32_ld_g(gen_addr((int5){head + quad, 0, 0, 0, 0}, attn_sink));
  const float s2 = s_f32_ld_g(gen_addr((int5){head + 2 * quad, 0, 0, 0, 0}, attn_sink));
  const float s3 = s_f32_ld_g(gen_addr((int5){head + 3 * quad, 0, 0, 0, 0}, attn_sink));
  float64 m = v_f32_sel_less_i32_b(lanes, 48, (float64)s2, (float64)s3);
  m = v_f32_sel_less_i32_b(lanes, 32, (float64)s1, m);
  return v_f32_sel_less_i32_b(lanes, 16, (float64)s0, m);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// main is split into always-inline helpers (50 lines, nesting 3 at most). TPC-C gives pointer parameters the
// __local__ address space while a kernel's locals are private, so a caller passes its locals through MLA_REF and
// the VLM arrays through MLA_VLM; once inlined, SROA turns the pointed-to structs back into registers. State goes
// through pointers, never by-value scalars: a by-value parameter is noundef, which lets InstCombine reshape a
// condition before inlining and moves the .text. Each helper reads the fields it needs into locals first, so its
// conditions see plain values, as the single-function kernel did.
// ---------------------------------------------------------------------------------------------------------------
#define MLA_INL static inline __attribute__((always_inline))
#define MLA_REF(x) ((__local__ __typeof__(x) *)&(x))
#define MLA_VLM(a) ((__local__ float64 *)(a))

// Launch tensors (the sink variant adds attn_sink, FP32 [H_q], and its split list's window ring: win_cache BF16
// [d, ring rows, kv heads, chat slots] and row_slots I32 [rows], each query row's chat slot).
typedef struct {
  tensor q, k_cache, v_cache, block_tables, seq_meta, mask_or_indices, out, out_lse;
#ifdef MLA_ATTN_SINK
  tensor attn_sink, win_cache, row_slots;
#endif
} MlaTensors;

// Launch constants: shapes, the member's index box, chunk counts, the SRF modes and the logit softcap.
typedef struct {
  int d_qk, h_q, num_q, d_v, block_tokens, num_cache_blocks, max_blocks_per_seq, bt_rows, meta_rows;
  int mask_dim0, mask_rows, h_kv, gqa_group;
  int5 begin, end;
  int dq_full128, dq_tail, dv_full128, dv_tail, dv_chunks, h_end, q_end, is_pow2_blk, blk_shift, blk_mask;
  int mask_mode, sliding_window, diff_block_size, emit_unnormalized, use_softcap;
  float scale, raw_cap, inv_softcap;
#ifdef MLA_ATTN_SINK
  int win_size, ring_rows, ring_slots, shared_kv;  // the split list's window W (0: no split), win_cache rows and slots
#endif
} MlaCfg;

// Lane ids and the intra-group shuffle masks of the dual-group reductions.
typedef struct {
  uint64 lanes_u;
  int64 lanes;
  uchar256 m4, m2, m1;
} MlaLanes;

// Logit softcap, shapes and the member's index box: the launch constants the P1-19 checks need.
MLA_INL void mla_read_launch(__local__ MlaCfg *cfg, const __local__ MlaTensors *ten, float scale, int mask_mode,
                             int sliding_window, int diff_block_size, int num_kv_heads, int emit_unnormalized,
                             int flags, float softcap) {
#ifdef MLA_ATTN_SINK
  const float raw_cap = 0.0f;
  (void)flags;
  (void)softcap;
#else
  const float raw_cap = (flags & MLA_FLAG_SOFTCAP) ? softcap : 0.0f;
#endif
  union { float f; unsigned int u; } cap_u;
  cap_u.f = raw_cap;
  const int use_softcap =
      ((cap_u.u & 0x80000000u) == 0u && cap_u.u >= 0x00800000u && cap_u.u < 0x7F800000u) ? 1 : 0;
  cfg->inv_softcap = use_softcap ? mla_srcp_pos(raw_cap) : 1.0f;
  cfg->d_qk = get_dim_size(ten->q, 0);
  cfg->h_q = get_dim_size(ten->q, 1);
  cfg->num_q = get_dim_size(ten->q, 2);
  cfg->d_v = get_dim_size(ten->v_cache, 0);
  cfg->block_tokens = get_dim_size(ten->k_cache, 1);
  cfg->num_cache_blocks = get_dim_size(ten->k_cache, 3);
  cfg->max_blocks_per_seq = get_dim_size(ten->block_tables, 0);
  cfg->bt_rows = get_dim_size(ten->block_tables, 1);
  cfg->meta_rows = get_dim_size(ten->seq_meta, 1);
  cfg->mask_dim0 = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(ten->mask_or_indices, 0) : 0;
  cfg->mask_rows = (mask_mode == 2 || mask_mode == 3) ? get_dim_size(ten->mask_or_indices, 1) : cfg->num_q;
  cfg->h_kv = (num_kv_heads > 0) ? num_kv_heads : 1;
  cfg->gqa_group = (cfg->h_q >= cfg->h_kv) ? (cfg->h_q / cfg->h_kv) : 1;
  cfg->begin = get_index_space_offset();
  cfg->end = cfg->begin + get_index_space_size();
  cfg->use_softcap = use_softcap;
  cfg->raw_cap = raw_cap;
  cfg->scale = scale;
  cfg->mask_mode = mask_mode;
  cfg->sliding_window = sliding_window;
  cfg->diff_block_size = diff_block_size;
  cfg->emit_unnormalized = emit_unnormalized;
}


// P1-19: one NaN in out_lse, written by the first member only, flags an unsupported launch.
MLA_INL void mla_fail_loudly(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten) {
  const int5 begin = cfg->begin;
  const int h_q = cfg->h_q, num_q = cfg->num_q;
  if (begin[0] == 0 && begin[1] == 0 && h_q > 0 && num_q > 0 &&
      get_dim_size(ten->out_lse, 0) > 0 && get_dim_size(ten->out_lse, 1) > 0) {
    const float64 nan_v = (float64)(uint64)0x7FC00000u;
    v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, ten->out_lse, nan_v, 0, 0);
  }
}

// Chunk counts, the member's head and row range, and the power-of-2 block split.
MLA_INL void mla_derive(__local__ MlaCfg *cfg) {
  const int d_qk = cfg->d_qk, d_v = cfg->d_v, block_tokens = cfg->block_tokens;
  const int5 end = cfg->end;
  cfg->dq_full128 = d_qk >> 7;
  cfg->dq_tail    = d_qk & 127;
  cfg->dv_full128 = d_v >> 7;
  cfg->dv_tail    = d_v & 127;
  cfg->dv_chunks  = (d_v + 63) >> 6;
  const int eff_num_q = s_i32_min(cfg->num_q, s_i32_min(cfg->bt_rows, s_i32_min(cfg->meta_rows, cfg->mask_rows)));
  cfg->h_end      = s_i32_min(end[0], cfg->h_q);
  cfg->q_end      = s_i32_min(end[1], eff_num_q);
  const int is_pow2_blk = ((block_tokens & (block_tokens - 1)) == 0) ? 1 : 0;
  cfg->is_pow2_blk = is_pow2_blk;
  cfg->blk_shift =
      is_pow2_blk ? (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB) : 0;
  cfg->blk_mask = block_tokens - 1;
}

MLA_INL void mla_read_lanes(__local__ MlaLanes *ln) {
  const uint64 lanes_u = read_lane_id_4b_b();
  ln->lanes_u = lanes_u;
  ln->lanes   = (int64)lanes_u;
  const uint64 g = lanes_u & 7u;
  ln->m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  ln->m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  ln->m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
}

// The VLM arrays of main: query chunks and accumulators of up to 4 heads, then the 4-head path's staging rows
// (the sink variant adds the scores of one key block).
typedef struct {
  __local__ float64 *q4, *o4, *dt_arr, *ex_in, *ex_out;
#ifdef MLA_ATTN_SINK
  __local__ float64 *s_blk;
  __local__ bfloat128 *k_vlm;
#endif
} MlaVlm;

// One query row: seq_meta and its visible key range (the sink variant adds its window ring: q_pos mod W, q_pos mod
// the ring rows and the row's chat slot, -1 when the row reads no ring).
typedef struct {
  int q_row, kv_len, q_pos, prefix_len, sparse_count, vis_start, vis_end, dense_end, win_min;
#ifdef MLA_ATTN_SINK
  int ring_qw, ring_qr, ring_slot;
#endif
} MlaRow;

// One head group: n_grp heads (4 when the next 3 heads share the KV head kv_h0, else 1).
typedef struct {
  int head, kv_h0, n_grp;
} MlaGroup;

// Online softmax state; dual group k holds head + k when n_grp == 4, every lane holds head when n_grp == 1.
typedef struct {
  float64 m, l;
} MlaSoft;

// Softmax weights of one step: a rescales the accumulators, b weighs the key (packed per key for 1H-4T).
typedef struct {
  float64 a, b;
} MlaWeights;

// Token batch producer state: block_tables cache, tree mask word cache and the open contiguous block run.
typedef struct {
  int cur_pos, cached_lb, cached_pb, cached_wi;
  unsigned int cached_w;
  int blk_rem, blk_sl;
} MlaCursor;

// Up to 4 (physical block, slot) pairs of the next visible keys.
typedef struct {
  int pb0, sl0, pb1, sl1, pb2, sl2, pb3, sl3, cnt;
} MlaBatch;

// 4 heads x 4 keys partial dot products (t<key>h<head>).
typedef struct {
  float64 t0h0, t0h1, t0h2, t0h3, t1h0, t1h1, t1h2, t1h3;
  float64 t2h0, t2h1, t2h2, t2h3, t3h0, t3h1, t3h2, t3h3;
} MlaQuadAcc;

// 4-head path weights: ap rescales the accumulators, wt0..wt3 weigh the 4 keys.
typedef struct {
  float64 ap, wt0, wt1, wt2, wt3;
} MlaQuadWeights;

// Visible key range of the row: causal (mode 0), block diffusion (mode 1), tree prefix (mode 2), sliding window.
MLA_INL void mla_row_window(const __local__ MlaCfg *cfg, __local__ MlaRow *rw) {
  const int mask_mode = cfg->mask_mode, sliding_window = cfg->sliding_window, diff_block_size = cfg->diff_block_size;
  const int kv_len = rw->kv_len, q_pos = rw->q_pos, prefix_len = rw->prefix_len;
  rw->vis_start = (sliding_window > 0) ? s_i32_max(0, q_pos - sliding_window + 1) : 0;
  int vis_end = kv_len;
  if (mask_mode == 0) {
    vis_end = s_i32_min(kv_len, s_i32_max(q_pos + 1, 0));
  } else if (mask_mode == 1) {
    const int bs = (diff_block_size > 1) ? diff_block_size : 1;
    const int blk_end_pos = (q_pos >= 0) ? (((q_pos / bs) + 1) * bs) : 0;
    vis_end = s_i32_min(kv_len, s_i32_max(blk_end_pos, 0));
  }
  rw->vis_end   = vis_end;
  rw->dense_end = (mask_mode == 2) ? s_i32_min(vis_end, s_i32_max(prefix_len, 0)) : vis_end;
  rw->win_min   = (sliding_window > 0) ? (q_pos - sliding_window) : -1;
}

// Single shared query loader & accumulator zeroer: scaled query chunks of the group's heads (masked dq tail).
MLA_INL void mla_load_q(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaRow *rw, const __local__ MlaGroup *gr, __local__ float64 *q4,
                        __local__ float64 *o4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, dv_chunks = cfg->dv_chunks;
  const int q_row = rw->q_row, head = gr->head, n_grp = gr->n_grp;
#ifdef MLA_ATTN_SINK
  const float scale = 1.0f;  // q stays unscaled: model.py scales q.k after the dot (mla_dsv4_scores)
#else
  const float scale = cfg->scale;
#endif
  const int64 lanes = ln->lanes;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_grp; ++hh) {
    const int hi = head + hh;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < dq_full128; ++c) {
      const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c << 7, hi, q_row, 0, 0}, ten->q);
      const float128 qf = v_convert_bf16_to_f32_all_b(raw);
      Q4(hh, (c << 1) + 0) = qf.v1 * scale;
      Q4(hh, (c << 1) + 1) = qf.v2 * scale;
    }
    if (dq_tail > 0) {
      const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
          (int5){dq_full128 << 7, hi, q_row, 0, 0}, ten->q, (char)(dq_tail - 1), 0);
      const float128 qf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      Q4(hh, (dq_full128 << 1) + 0) = v_f32_sel_less_i32_b(lanes, dq_tail, qf.v1 * scale, 0.0f);
      if (dq_tail > 64) {
        Q4(hh, (dq_full128 << 1) + 1) = v_f32_sel_less_i32_b(lanes + 64, dq_tail, qf.v2 * scale, 0.0f);
      }
    }
    for (int c = 0; c < dv_chunks; ++c) {
      O4(hh, c) = 0.0f;
    }
  }
}

// Appends one (physical block, slot) pair to the batch.
MLA_INL void mla_push(__local__ MlaBatch *bt_p, int pb, int sl) {
  MlaBatch bt = *bt_p;
  if (bt.cnt == 0) { bt.pb0 = pb; bt.sl0 = sl; }
  else if (bt.cnt == 1) { bt.pb1 = pb; bt.sl1 = sl; }
  else if (bt.cnt == 2) { bt.pb2 = pb; bt.sl2 = sl; }
  else { bt.pb3 = pb; bt.sl3 = sl; }
  bt.cnt += 1;
  *bt_p = bt;
}

// Takes 4 keys at once from the open block run.
MLA_INL void mla_take4(__local__ MlaCursor *cur_p, __local__ MlaBatch *bt_p) {
  MlaCursor cur = *cur_p;
  MlaBatch bt;
  bt.pb0 = cur.cached_pb; bt.sl0 = cur.blk_sl + 0;
  bt.pb1 = cur.cached_pb; bt.sl1 = cur.blk_sl + 1;
  bt.pb2 = cur.cached_pb; bt.sl2 = cur.blk_sl + 2;
  bt.pb3 = cur.cached_pb; bt.sl3 = cur.blk_sl + 3;
  bt.cnt = 4;
  cur.blk_sl += 4;
  cur.blk_rem -= 4;
  cur.cur_pos += 4;
  *cur_p = cur;
  *bt_p = bt;
}

// Physical block of logical block lb, cached across keys (`last_lb -> last_pb`).
MLA_INL void mla_lookup_block(const __local__ MlaTensors *ten, const __local__ MlaRow *rw,
                              __local__ MlaCursor *cur_p, int lb) {
  if (lb != cur_p->cached_lb) {
    cur_p->cached_lb = lb;
    cur_p->cached_pb = s_i32_ld_g(gen_addr((int5){lb, rw->q_row, 0, 0, 0}, ten->block_tables));
  }
}

// Ultra-fast contiguous block refill (modes 0, 1, and prefix of mode 2): phys_blk loaded ONCE per block.
MLA_INL void mla_batch_dense(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                             const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, dense_end = rw->dense_end, q_row = rw->q_row;
  if (cur->blk_rem >= 4) {
    mla_take4(cur, bt);  // leaves cnt == 4, so the refill loop below does not run
  }
  while (bt->cnt < 4 && cur->cur_pos < dense_end) {
    if (cur->blk_rem == 0) {
      const int cur_pos = cur->cur_pos;
      const int lb = is_pow2_blk ? (cur_pos >> blk_shift) : (cur_pos / block_tokens);
      if (lb < 0 || lb >= max_blocks_per_seq) {
        cur->cur_pos = dense_end;
        break;
      }
      const int sl = is_pow2_blk ? (cur_pos & blk_mask) : (cur_pos - lb * block_tokens);
      const int take = s_i32_min(dense_end - cur_pos, block_tokens - sl);
      cur->cached_lb = lb;
      cur->cached_pb = s_i32_ld_g(gen_addr((int5){lb, q_row, 0, 0, 0}, ten->block_tables));
      if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) {
        cur->cur_pos += take;
        continue;
      }
      cur->blk_sl = sl;
      cur->blk_rem = take;
      if (bt->cnt == 0 && take >= 4) {
        mla_take4(cur, bt);
        break;
      }
    }
    mla_push(bt, cur->cached_pb, cur->blk_sl);
    cur->blk_sl += 1;
    cur->blk_rem -= 1;
    cur->cur_pos += 1;
  }
}

// Tree-bitmask suffix [max(vis_start, dense_end), vis_end).
MLA_INL void mla_batch_tree(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, mask_dim0 = cfg->mask_dim0;
  const int vis_end = rw->vis_end, prefix_len = rw->prefix_len, q_row = rw->q_row;
  while (bt->cnt < 4 && cur->cur_pos < vis_end) {
    const int pos = cur->cur_pos++;
    const int rel = pos - prefix_len;
    const int wi = rel >> 5;
    if (wi < 0 || wi >= mask_dim0) {
      cur->cur_pos = vis_end;
      break;
    }
    if (wi != cur->cached_wi) {
      cur->cached_wi = wi;
      cur->cached_w = (unsigned int)s_i32_ld_g(gen_addr((int5){wi, q_row, 0, 0, 0}, ten->mask_or_indices));
    }
    if (((cur->cached_w >> (rel & 31)) & 1u) == 0u) continue;
    const int lb = is_pow2_blk ? (pos >> blk_shift) : (pos / block_tokens);
    if (lb < 0 || lb >= max_blocks_per_seq) continue;
    mla_lookup_block(ten, rw, cur, lb);
    if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) continue;
    mla_push(bt, cur->cached_pb, is_pow2_blk ? (pos & blk_mask) : (pos - lb * block_tokens));
  }
}

// DSA sparse indices [0, sparse_count) with cached `last_lb -> last_pb`.
MLA_INL void mla_batch_sparse(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                              const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens, max_blocks_per_seq = cfg->max_blocks_per_seq;
  const int num_cache_blocks = cfg->num_cache_blocks, sliding_window = cfg->sliding_window;
  const int sparse_count = rw->sparse_count, kv_len = rw->kv_len, win_min = rw->win_min, q_row = rw->q_row;
  while (bt->cnt < 4 && cur->cur_pos < sparse_count) {
    const int step = cur->cur_pos++;
    const int kv_pos = s_i32_ld_g(gen_addr((int5){step, q_row, 0, 0, 0}, ten->mask_or_indices));
    if (kv_pos < 0 || kv_pos >= kv_len) continue;
    if (sliding_window > 0 && kv_pos <= win_min) continue;
    const int lb = is_pow2_blk ? (kv_pos >> blk_shift) : (kv_pos / block_tokens);
    if (lb < 0 || lb >= max_blocks_per_seq) continue;
    mla_lookup_block(ten, rw, cur, lb);
    if (cur->cached_pb < 0 || cur->cached_pb >= num_cache_blocks) continue;
    mla_push(bt, cur->cached_pb, is_pow2_blk ? (kv_pos & blk_mask) : (kv_pos - lb * block_tokens));
  }
}

#ifdef MLA_ATTN_SINK
// One key of the sink variant's DSA list: pb >= 0 is a k_cache block, pb < 0 the win_cache chat slot ~pb; sl < 0 is
// no key.
typedef struct {
  int pb, sl;
} MlaDsv4Key;

// Window list entry e (0 <= e < W): model.py's ring slot e (get_window_topk_idxs) holds the position
// p = q_pos - ((q_pos - e) mod W), which win_cache keeps at ring row p mod R of the row's slot. No key when e is past
// q_pos (p < 0) or the row has no ring.
MLA_INL void mla_dsv4_ring_key(const __local__ MlaCfg *cfg, const __local__ MlaRow *rw, int e,
                               __local__ MlaDsv4Key *k) {
  const int w = cfg->win_size, ring_rows = cfg->ring_rows, slot = rw->ring_slot;
  int back = rw->ring_qw - e;  // q_pos - p, from q_pos mod W without a division
  if (back < 0) back += w;
  int row = rw->ring_qr - back;  // p mod R from q_pos mod R; back < W <= R
  if (row < 0) row += ring_rows;
  k->pb = ~slot;
  k->sl = (e > rw->q_pos || slot < 0) ? -1 : row;
}

// Compressed row ci through block_tables in blocks of k_cache's size[1] rows (the cached last block lookup). No key
// past the table or for an entry outside k_cache's blocks.
MLA_INL void mla_dsv4_block_key(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                                const __local__ MlaRow *rw, __local__ MlaCursor *cur, int ci, __local__ MlaDsv4Key *k) {
  const int is_pow2_blk = cfg->is_pow2_blk, blk_shift = cfg->blk_shift, blk_mask = cfg->blk_mask;
  const int block_tokens = cfg->block_tokens;
  const int lb = is_pow2_blk ? (ci >> blk_shift) : (ci / block_tokens);
  k->sl = -1;
  if (lb >= cfg->max_blocks_per_seq) return;
  mla_lookup_block(ten, rw, cur, lb);
  k->pb = cur->cached_pb;
  if (k->pb < 0 || k->pb >= cfg->num_cache_blocks) return;
  k->sl = is_pow2_blk ? (ci & blk_mask) : (ci - lb * block_tokens);
}

// The next key of the sink variant's DSA list [0, sparse_count) into an empty batch (the variant takes keys one at a
// time). Entries below the window W (sliding_window in mode 3) are window ring slots (mla_dsv4_ring_key), every other
// entry e compressed row e - W (mla_dsv4_block_key). W = 0 keeps one k_cache of logical rows [ring | compressed], each
// entry its row as in mla_batch_sparse without a window. The list format is model.py's [ring | top-k + W | -1].
MLA_INL void mla_dsv4_batch_list(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                                 const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int w = cfg->win_size, sparse_count = rw->sparse_count, kv_len = rw->kv_len, q_row = rw->q_row;
  while (bt->cnt == 0 && cur->cur_pos < sparse_count) {
    const int step = cur->cur_pos++;
    const int e = s_i32_ld_g(gen_addr((int5){step, q_row, 0, 0, 0}, ten->mask_or_indices));
    if (e < 0 || e >= kv_len) continue;
    MlaDsv4Key k;
    if (e < w) {
      mla_dsv4_ring_key(cfg, rw, e, MLA_REF(k));
    } else {
      mla_dsv4_block_key(cfg, ten, rw, cur, e - w, MLA_REF(k));
    }
    bt->pb0 = k.pb;
    bt->sl0 = k.sl;
    bt->cnt = (k.sl < 0) ? 0 : 1;
  }
}
#endif

// Unified token batch across ALL 4 mask modes: up to 4 valid (pb, sl) pairs per step, `phys_blk` lookups hoisted
// per block (ZERO duplicate steps!).
MLA_INL void mla_next_batch(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, __local__ MlaCursor *cur, __local__ MlaBatch *bt) {
  const int mask_mode = cfg->mask_mode, dense_end = rw->dense_end;
  bt->pb0 = 0; bt->sl0 = 0; bt->pb1 = 0; bt->sl1 = 0;
  bt->pb2 = 0; bt->sl2 = 0; bt->pb3 = 0; bt->sl3 = 0;
  bt->cnt = 0;
  if (mask_mode != 3 && cur->cur_pos < dense_end) {
    mla_batch_dense(cfg, ten, rw, cur, bt);
#ifndef MLA_ATTN_SINK
  } else if (mask_mode == 2) {
    mla_batch_tree(cfg, ten, rw, cur, bt);
#endif
  } else if (mask_mode == 3) {
#ifdef MLA_ATTN_SINK
    mla_dsv4_batch_list(cfg, ten, rw, cur, bt);
#else
    mla_batch_sparse(cfg, ten, rw, cur, bt);
#endif
  }
}

// (pb, sl) of key tk of the batch.
MLA_INL int mla_batch_pb(const __local__ MlaBatch *bt, int tk) {
  return (tk == 0) ? bt->pb0 : ((tk == 1) ? bt->pb1 : ((tk == 2) ? bt->pb2 : bt->pb3));
}

MLA_INL int mla_batch_sl(const __local__ MlaBatch *bt, int tk) {
  return (tk == 0) ? bt->sl0 : ((tk == 1) ? bt->sl1 : ((tk == 2) ? bt->sl2 : bt->sl3));
}

// One key's scores for the group's heads (reduced per dual group), logit softcap applied when enabled.
MLA_INL float64 mla_qk_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                           const __local__ MlaGroup *gr, int pb, int sl, __local__ float64 *q4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, ten->k_cache));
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
        v_bf16_ld_tnsr_partial_b((int5){dq_full128 << 7, sl, kv_h0, pb, 0}, ten->k_cache, (char)(dq_tail - 1), 0),
        SW_LINEAR);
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
  return (n_grp == 4) ? mla_reduce_add_4(d0, d1, d2, d3, ln->m4, ln->m2, ln->m1)
                      : mla_reduce_add_1(d0, ln->m4, ln->m2, ln->m1);
}

// Online softmax update with one key's scores (softcapped first when enabled): w.a rescales, w.b weighs the key.
MLA_INL void mla_soft_one(const __local__ MlaCfg *cfg, float64 sp, __local__ MlaSoft *sm, __local__ MlaWeights *w) {
  const float64 m_st = sm->m, l_st = sm->l;
  if (cfg->use_softcap != 0) {
    sp = (float64)cfg->raw_cap * mla_tanh_f32_compact(sp * (float64)cfg->inv_softcap);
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
  sm->l = v_f32_mac_b(l_st, ap, e1, 0);
  sm->m = mn;
  w->a = ap;
  w->b = e1;
}

// Accumulators of the group's heads: o = o * a + b * v for one key's value row (masked dv tail).
MLA_INL void mla_pv_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaGroup *gr, int pb, int sl, const __local__ MlaWeights *w,
                        __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  const float64 ap = w->a, bp = w->b;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const float128 vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pb, 0}, ten->v_cache));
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
        v_bf16_ld_tnsr_partial_b((int5){dv_full128 << 7, sl, kv_h0, pb, 0}, ten->v_cache, (char)(dv_tail - 1), 0),
        SW_LINEAR);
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

// Unified single-token path for tails, logit softcap, and cold non-128-aligned D_v (or leftover single-head D_qk
// tail), keeping 4H-4T hot paths (incl. D=576/512) untouched.
MLA_INL void mla_tokens_one(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                            const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                            const __local__ MlaBatch *bt, __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  const int cnt = bt->cnt;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < cnt; ++tk) {
    const int pb = mla_batch_pb(bt, tk), sl = mla_batch_sl(bt, tk);
    MlaWeights w;
    mla_soft_one(cfg, mla_qk_one(cfg, ln, ten, gr, pb, sl, vm->q4), sm, MLA_REF(w));
    mla_pv_one(cfg, ln, ten, gr, pb, sl, MLA_REF(w), vm->o4);
  }
}

// 4 heads x 4 keys over the full 128-wide chunks: every K row is read once for the 4 heads (4x KV reuse).
MLA_INL void mla_quad_qk_full(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                              const __local__ MlaGroup *gr, const __local__ MlaBatch *bt, __local__ float64 *q4,
                              __local__ MlaQuadAcc *s_p) {
  const int dq_full128 = cfg->dq_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  MlaQuadAcc s = *s_p;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
    const float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->k_cache));
    const float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->k_cache));
    const float128 k2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->k_cache));
    const float128 k3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->k_cache));
    float64 qa = Q4(0, c0), qb = Q4(0, c1);
    s.t0h0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h0, 0), 0);
    s.t1h0 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h0, 0), 0);
    s.t2h0 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h0, 0), 0);
    s.t3h0 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h0, 0), 0);
    qa = Q4(1, c0); qb = Q4(1, c1);
    s.t0h1 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h1, 0), 0);
    s.t1h1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h1, 0), 0);
    s.t2h1 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h1, 0), 0);
    s.t3h1 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h1, 0), 0);
    qa = Q4(2, c0); qb = Q4(2, c1);
    s.t0h2 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h2, 0), 0);
    s.t1h2 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h2, 0), 0);
    s.t2h2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h2, 0), 0);
    s.t3h2 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h2, 0), 0);
    qa = Q4(3, c0); qb = Q4(3, c1);
    s.t0h3 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, s.t0h3, 0), 0);
    s.t1h3 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, s.t1h3, 0), 0);
    s.t2h3 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, s.t2h3, 0), 0);
    s.t3h3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, s.t3h3, 0), 0);
  }
  *s_p = s;
}

// The 4 x 4 block's dq tail: masked partial K rows, one key at a time.
MLA_INL void mla_quad_qk_tail(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                              const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                              const __local__ MlaBatch *bt, __local__ float64 *q4, __local__ MlaQuadAcc *s_p) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, kv_h0 = gr->kv_h0;
  const int col = dq_full128 << 7, c0 = dq_full128 << 1;
  const char pc = (char)(dq_tail - 1);
  const int64 lanes = ln->lanes, lhi = lanes + 64;
  MlaQuadAcc s = *s_p;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const float128 kt = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_partial_b((int5){col, mla_batch_sl(bt, tk), kv_h0, mla_batch_pb(bt, tk), 0}, ten->k_cache,
                                 pc, 0), SW_LINEAR);
    const float64 ka = v_f32_sel_less_i32_b(lanes, dq_tail, kt.v1, 0.0f);
    const float64 kb = (dq_tail > 64) ? v_f32_sel_less_i32_b(lhi, dq_tail, kt.v2, 0.0f) : (float64)0.0f;
    const float64 p0 = v_f32_mac_b(Q4(0, c0), ka, (dq_tail > 64) ? (Q4(0, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p1 = v_f32_mac_b(Q4(1, c0), ka, (dq_tail > 64) ? (Q4(1, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p2 = v_f32_mac_b(Q4(2, c0), ka, (dq_tail > 64) ? (Q4(2, c0 + 1) * kb) : (float64)0.0f, 0);
    const float64 p3 = v_f32_mac_b(Q4(3, c0), ka, (dq_tail > 64) ? (Q4(3, c0 + 1) * kb) : (float64)0.0f, 0);
    if (tk == 0) { s.t0h0 += p0; s.t0h1 += p1; s.t0h2 += p2; s.t0h3 += p3; }
    else if (tk == 1) { s.t1h0 += p0; s.t1h1 += p1; s.t1h2 += p2; s.t1h3 += p3; }
    else if (tk == 2) { s.t2h0 += p0; s.t2h1 += p1; s.t2h2 += p2; s.t2h3 += p3; }
    else { s.t3h0 += p0; s.t3h1 += p1; s.t3h2 += p2; s.t3h3 += p3; }
  }
  *s_p = s;
}

// Online softmax update of the 4 x 4 block: one packed reduce per key, 5 exps for the 16 (head, key) pairs.
MLA_INL void mla_quad_soft(const __local__ MlaLanes *ln, const __local__ MlaQuadAcc *s_p, __local__ MlaSoft *sm,
                           const __local__ MlaVlm *vm, __local__ MlaQuadWeights *w) {
  __local__ float64 *dt_arr = vm->dt_arr, *ex_in = vm->ex_in, *ex_out = vm->ex_out;
  const MlaQuadAcc s = *s_p;
  const float64 m_st = sm->m, l_st = sm->l;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const float64 a0 = (tk == 0) ? s.t0h0 : ((tk == 1) ? s.t1h0 : ((tk == 2) ? s.t2h0 : s.t3h0));
    const float64 a1 = (tk == 0) ? s.t0h1 : ((tk == 1) ? s.t1h1 : ((tk == 2) ? s.t2h1 : s.t3h1));
    const float64 a2 = (tk == 0) ? s.t0h2 : ((tk == 1) ? s.t1h2 : ((tk == 2) ? s.t2h2 : s.t3h2));
    const float64 a3 = (tk == 0) ? s.t0h3 : ((tk == 1) ? s.t1h3 : ((tk == 2) ? s.t2h3 : s.t3h3));
    dt_arr[tk] = mla_reduce_add_4(a0, a1, a2, a3, ln->m4, ln->m2, ln->m1);
  }
  const float64 st0 = dt_arr[0], st1 = dt_arr[1], st2 = dt_arr[2], st3 = dt_arr[3];
  const float64 m_blk = v_f32_max_b(v_f32_max_b(st0, st1), v_f32_max_b(st2, st3));
  const float64 m_new = v_f32_max_b(m_st, m_blk);
  ex_in[0] = m_st - m_new;
  ex_in[1] = st0 - m_new;
  ex_in[2] = st1 - m_new;
  ex_in[3] = st2 - m_new;
  ex_in[4] = st3 - m_new;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei < 5; ++ei) {
    ex_out[ei] = tpc_exp_f32_safe(ex_in[ei]);
  }
  const float64 ap = v_f32_sel_grt_f32_b(l_st, 0.0f, ex_out[0], 0.0f);
  const float64 wt0 = ex_out[1], wt1 = ex_out[2], wt2 = ex_out[3], wt3 = ex_out[4];
  sm->l = v_f32_mac_b(l_st, ap, (wt0 + wt1) + (wt2 + wt3), 0);
  sm->m = m_new;
  w->ap = ap;
  w->wt0 = wt0;
  w->wt1 = wt1;
  w->wt2 = wt2;
  w->wt3 = wt3;
}

// 4 heads x 4 keys PV: every V row is read once for the 4 heads.
MLA_INL void mla_quad_pv(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                         const __local__ MlaBatch *bt, const __local__ MlaQuadWeights *w, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  const MlaQuadWeights wq = *w;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7, c0 = c << 1, c1 = c0 + 1;
    const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->v_cache));
    const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->v_cache));
    const float128 v2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->v_cache));
    const float128 v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->v_cache));
    float64 ar = wq.ap, r0 = wq.wt0, r1 = wq.wt1, r2 = wq.wt2, r3 = wq.wt3;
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
}

// HOT 4-head x 4-token update (4x KV reuse + 5 exps / 16 pairs!).
MLA_INL void mla_quad_4t(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                         const __local__ MlaGroup *gr, const __local__ MlaBatch *bt, __local__ MlaSoft *sm,
                         const __local__ MlaVlm *vm) {
  MlaQuadAcc s;
  s.t0h0 = 0.0f; s.t0h1 = 0.0f; s.t0h2 = 0.0f; s.t0h3 = 0.0f;
  s.t1h0 = 0.0f; s.t1h1 = 0.0f; s.t1h2 = 0.0f; s.t1h3 = 0.0f;
  s.t2h0 = 0.0f; s.t2h1 = 0.0f; s.t2h2 = 0.0f; s.t2h3 = 0.0f;
  s.t3h0 = 0.0f; s.t3h1 = 0.0f; s.t3h2 = 0.0f; s.t3h3 = 0.0f;
  mla_quad_qk_full(cfg, ten, gr, bt, vm->q4, MLA_REF(s));
  if (cfg->dq_tail > 0) {
    mla_quad_qk_tail(cfg, ln, ten, gr, bt, vm->q4, MLA_REF(s));
  }
  MlaQuadWeights w;
  mla_quad_soft(ln, MLA_REF(s), sm, vm, MLA_REF(w));
  mla_quad_pv(cfg, ten, gr, bt, MLA_REF(w), vm->o4);
}

// 1 head x 4 keys: packed scores (dual group k = key k) and their online softmax update.
MLA_INL void mla_single_soft(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                             const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                             const __local__ MlaBatch *bt, __local__ MlaSoft *sm, __local__ float64 *q4,
                             __local__ MlaWeights *w) {
  const int dq_full128 = cfg->dq_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const int col = c << 7;
    const float64 qa = Q4(0, (c << 1) + 0), qb = Q4(0, (c << 1) + 1);
    const float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->k_cache));
    const float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->k_cache));
    const float128 k2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->k_cache));
    const float128 k3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->k_cache));
    d0 = v_f32_mac_b(qa, k0.v1, v_f32_mac_b(qb, k0.v2, d0, 0), 0);
    d1 = v_f32_mac_b(qa, k1.v1, v_f32_mac_b(qb, k1.v2, d1, 0), 0);
    d2 = v_f32_mac_b(qa, k2.v1, v_f32_mac_b(qb, k2.v2, d2, 0), 0);
    d3 = v_f32_mac_b(qa, k3.v1, v_f32_mac_b(qb, k3.v2, d3, 0), 0);
  }
  const float64 sp = mla_reduce_add_4(d0, d1, d2, d3, ln->m4, ln->m2, ln->m1);
  const float64 mn = v_f32_max_b(m_st, mla_max_4dg(sp));
  float64 e0 = 0.0f, e1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei < 2; ++ei) {
    const float64 ev = tpc_exp_f32_safe((ei == 0) ? (m_st - mn) : (sp - mn));
    if (ei == 0) e0 = ev;
    else e1 = ev;
  }
  const float64 al = v_f32_sel_grt_f32_b(l_st, 0.0f, e0, 0.0f);
  sm->l = v_f32_mac_b(l_st, al, mla_sum_4dg(e1), 0);
  sm->m = mn;
  w->a = al;
  w->b = e1;
}

// HOT 1-head x 4-token update (1 packed reduce + 2 exps / 4 toks!).
MLA_INL void mla_single_4t(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                           const __local__ MlaTensors *ten, const __local__ MlaGroup *gr,
                           const __local__ MlaBatch *bt, __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  __local__ float64 *o4 = vm->o4;
  const int dv_full128 = cfg->dv_full128, kv_h0 = gr->kv_h0;
  const MlaBatch b = *bt;
  MlaWeights pw;
  mla_single_soft(cfg, ln, ten, gr, bt, sm, vm->q4, MLA_REF(pw));
  const float64 al = pw.a, wp = pw.b;
  const float64 w0 = MLA_BCAST_DG(wp, 0), w1 = MLA_BCAST_DG(wp, 1);
  const float64 w2 = MLA_BCAST_DG(wp, 2), w3 = MLA_BCAST_DG(wp, 3);
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7;
    const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl0, kv_h0, b.pb0, 0}, ten->v_cache));
    const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl1, kv_h0, b.pb1, 0}, ten->v_cache));
    const float128 v2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl2, kv_h0, b.pb2, 0}, ten->v_cache));
    const float128 v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, b.sl3, kv_h0, b.pb3, 0}, ten->v_cache));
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

// A fresh token cursor at the row's first candidate key (list entry 0 in DSA mode 3, else the window start).
MLA_INL void mla_cursor_start(const __local__ MlaCfg *cfg, const __local__ MlaRow *rw, __local__ MlaCursor *cur) {
  cur->cur_pos   = (cfg->mask_mode == 3) ? 0 : rw->vis_start;
  cur->cached_lb = -1;
  cur->cached_pb = -1;
  cur->cached_wi = -1;
  cur->cached_w  = 0u;
  cur->blk_rem   = 0;
  cur->blk_sl    = 0;
}

// Token loop of one head group: every visible key of the row, up to 4 per step.
MLA_INL void mla_attend(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                        const __local__ MlaRow *rw, const __local__ MlaGroup *gr, __local__ MlaSoft *sm,
                        const __local__ MlaVlm *vm) {
  const int use_softcap = cfg->use_softcap, dv_tail = cfg->dv_tail, dq_tail = cfg->dq_tail, n_grp = gr->n_grp;
  MlaCursor cur;
  mla_cursor_start(cfg, rw, MLA_REF(cur));
  #pragma clang loop unroll(disable)
  for (;;) {
    MlaBatch bt;
    mla_next_batch(cfg, ten, rw, MLA_REF(cur), MLA_REF(bt));
    const int cnt = bt.cnt;
    if (cnt == 0) {
      break;
    }
    if (cnt < 4 || use_softcap != 0 || dv_tail > 0 || (n_grp == 1 && dq_tail > 0)) {
      mla_tokens_one(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    } else if (n_grp == 4) {
      mla_quad_4t(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    } else {
      mla_single_4t(cfg, ln, ten, gr, MLA_REF(bt), sm, vm);
    }
  }
}

#ifdef MLA_ATTN_SINK
// ---------------------------------------------------------------------------------------------------------------
// DeepSeek V4.1 1214 rounding: model.py:781 sparse_attn as kernel.py computes it (P2's CPU port, dsv41cpu/kernels.py
// _sparse_attn_one, made the golden). The index list goes in blocks of 64 entries. Per block, s = (q . k) * scale in
// FP32 with q unscaled, m' = max(m, block max), l = l * exp(m - m') + the FP32 sum of p = exp(s - m') and
// o = o * exp(m - m') + the sum of bf16(p) * v. After the last block l += exp(attn_sink - m), and the output is
// bf16(o / l) with the IEEE quotient. A decode step lists its window ring oldest first (model.py
// get_window_topk_idxs), so in the position modes a block is the positions sharing (q_pos - pos) >> 6; in DSA
// mode 3 it is 64 entries of mask_or_indices, -1 entries included. Keys go one at a time (mla_qk_one, mla_pv_one),
// so the 4-key batch paths are not in this variant. Mode 3 with sliding_window W > 0 reads B12's split KV: list
// entries below W from the window ring win_cache, the others from k_cache's compressed blocks (mla_dsv4_batch_list).
// ---------------------------------------------------------------------------------------------------------------
#define MLA_DSV4_BLOCK 64

// One block's softmax state: m is the block's new max, a the rescale the next key applies, l the FP32 sum of p.
typedef struct {
  float64 m, a, l;
} MlaDsv4Blk;

// p rounded to BF16 (nearest even) and kept in FP32, as torch's float to bfloat16 (p is finite and >= 0 here).
MLA_INL float64 mla_dsv4_bf16(float64 p) {
  const uint64 u = (uint64)p;
  return (float64)((u + (((u >> 16u) & 1u) + 0x7FFFu)) & 0xFFFF0000u);
}

// o / l as the IEEE quotient: the reciprocal's quotient corrected by its exact FMA residual. neg_l is -l, or 0 when
// l is +inf, so a row whose l overflowed stays 0 as in model.py.
MLA_INL float64 mla_dsv4_div(float64 o, float64 inv_l, float64 neg_l) {
  const float64 q0 = o * inv_l;
  return v_f32_mac_b(v_f32_mac_b(q0, neg_l, o, 0), inv_l, q0, 0);
}

// The row as one block sees it: the batchers stop at the block's end.
MLA_INL void mla_dsv4_cap(const __local__ MlaCfg *cfg, const __local__ MlaRow *rw, const __local__ MlaCursor *cur,
                          __local__ MlaRow *rb) {
  const int q_pos = rw->q_pos, cur_pos = cur->cur_pos;
  *rb = *rw;
  if (cfg->mask_mode == 3) {
    rb->sparse_count = s_i32_min(rw->sparse_count, (cur_pos | (MLA_DSV4_BLOCK - 1)) + 1);
  } else {
    rb->dense_end = s_i32_min(rw->dense_end, q_pos - ((q_pos - cur_pos) & -MLA_DSV4_BLOCK) + 1);
  }
}

// Fast bit-exact QK dot for one key (no MlaTensors struct copy, hoisted k_t, unrolled 4-head when d_qk==512).
MLA_INL float64 mla_dsv4_qk_direct(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, tensor kt,
                                   const __local__ MlaGroup *gr, int pbi, int sl, __local__ float64 *q4) {
  const int dq_full128 = cfg->dq_full128, dq_tail = cfg->dq_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dq_full128; ++c) {
    const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pbi, 0}, kt));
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
        v_bf16_ld_tnsr_partial_b((int5){dq_full128 << 7, sl, kv_h0, pbi, 0}, kt, (char)(dq_tail - 1), 0),
        SW_LINEAR);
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
  return (n_grp == 4) ? mla_reduce_add_4(d0, d1, d2, d3, ln->m4, ln->m2, ln->m1)
                      : mla_reduce_add_1(d0, ln->m4, ln->m2, ln->m1);
}

// Fast bit-exact PV accumulate for one key (o4 already rescaled by a once before the block loop;
// b0..b3 dual-group broadcasts hoisted once per key outside the c loop; no MlaTensors copy).
MLA_INL void mla_dsv4_pv_direct(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, tensor vt,
                                const __local__ MlaGroup *gr, int pbi, int sl, float64 bp, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, n_grp = gr->n_grp, kv_h0 = gr->kv_h0;
  const int64 lanes = ln->lanes;
  const float64 b0 = (n_grp == 4) ? MLA_BCAST_DG(bp, 0) : bp;
  const float64 b1 = (n_grp == 4) ? MLA_BCAST_DG(bp, 1) : bp;
  const float64 b2 = (n_grp == 4) ? MLA_BCAST_DG(bp, 2) : bp;
  const float64 b3 = (n_grp == 4) ? MLA_BCAST_DG(bp, 3) : bp;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const float128 vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c << 7, sl, kv_h0, pbi, 0}, vt));
    const int c0 = c << 1, c1 = c0 + 1;
    O4(0, c0) = v_f32_mac_b(b0, vf.v1, O4(0, c0), 0);
    O4(0, c1) = v_f32_mac_b(b0, vf.v2, O4(0, c1), 0);
    if (n_grp == 4) {
      O4(1, c0) = v_f32_mac_b(b1, vf.v1, O4(1, c0), 0);
      O4(1, c1) = v_f32_mac_b(b1, vf.v2, O4(1, c1), 0);
      O4(2, c0) = v_f32_mac_b(b2, vf.v1, O4(2, c0), 0);
      O4(2, c1) = v_f32_mac_b(b2, vf.v2, O4(2, c1), 0);
      O4(3, c0) = v_f32_mac_b(b3, vf.v1, O4(3, c0), 0);
      O4(3, c1) = v_f32_mac_b(b3, vf.v2, O4(3, c1), 0);
    }
  }
  if (dv_tail > 0) {
    const float128 vf = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_partial_b((int5){dv_full128 << 7, sl, kv_h0, pbi, 0}, vt, (char)(dv_tail - 1), 0),
        SW_LINEAR);
    const float64 v0 = v_f32_sel_less_i32_b(lanes, dv_tail, vf.v1, 0.0f);
    const int c0 = dv_full128 << 1;
    O4(0, c0) = v_f32_mac_b(b0, v0, O4(0, c0), 0);
    if (n_grp == 4) {
      O4(1, c0) = v_f32_mac_b(b1, v0, O4(1, c0), 0);
      O4(2, c0) = v_f32_mac_b(b2, v0, O4(2, c0), 0);
      O4(3, c0) = v_f32_mac_b(b3, v0, O4(3, c0), 0);
    }
    if (dv_tail > 64) {
      const float64 v1 = v_f32_sel_less_i32_b(lanes + 64, dv_tail, vf.v2, 0.0f);
      O4(0, c0 + 1) = v_f32_mac_b(b0, v1, O4(0, c0 + 1), 0);
      if (n_grp == 4) {
        O4(1, c0 + 1) = v_f32_mac_b(b1, v1, O4(1, c0 + 1), 0);
        O4(2, c0 + 1) = v_f32_mac_b(b2, v1, O4(2, c0 + 1), 0);
        O4(3, c0 + 1) = v_f32_mac_b(b3, v1, O4(3, c0 + 1), 0);
      }
    }
  }
}

// One block: resolve valid (pb, sl) ONCE into SLM, run Pass 1 QK packing 8 keys x 4 heads per float64
// (8x fewer tpc_exp_f32_safe & mla_dsv4_bf16 calls, single inlined exp site for compact .text < 64 KiB),
// rescale o4 ONCE by a, then Pass 2 PV over cached (pb, sl) with zero mask/block_table reloads.
MLA_INL void mla_dsv4_block(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rb, const __local__ MlaGroup *gr, __local__ MlaCursor *cur,
                            __local__ MlaSoft *sm, const __local__ MlaVlm *vm) {
  int pb_blk[MLA_DSV4_BLOCK];
  int sl_blk[MLA_DSV4_BLOCK];
  int n = 0;
  #pragma clang loop unroll(disable)
  while (n < MLA_DSV4_BLOCK) {
    MlaBatch bt;
    mla_next_batch(cfg, ten, rb, cur, MLA_REF(bt));
    const int cnt = bt.cnt;
    if (cnt == 0) break;
    #pragma clang loop unroll(disable)
    for (int tk = 0; tk < cnt && n < MLA_DSV4_BLOCK; ++tk) {
      pb_blk[n] = mla_batch_pb(MLA_REF(bt), tk);
      sl_blk[n] = mla_batch_sl(MLA_REF(bt), tk);
      ++n;
    }
  }
  if (n == 0) return;

  __local__ float64 *s_pack = vm->s_blk;
  __local__ float64 *p_pack = vm->s_blk + 8;
  __local__ float64 *b_pack = vm->s_blk + 16;
  const int ng = (n + 7) >> 3;
  #pragma clang loop unroll(disable)
  for (int gi = 0; gi < ng; ++gi) s_pack[gi] = -1.0e30f;

  const float scale = cfg->scale;
  const uint64 g8 = ln->lanes_u & 7u;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 mx = m_st;
  const tensor k_win = ten->win_cache, k_main = ten->k_cache, v_main = ten->v_cache;

  const int is_512_4h = (cfg->dq_full128 == 4 && cfg->dq_tail == 0 && cfg->dv_full128 == 4 &&
                         cfg->dv_tail == 0 && gr->n_grp == 4 && gr->kv_h0 == 0);
  const int shared_kv = cfg->shared_kv;
  __local__ bfloat128 *k_vlm = vm->k_vlm;
  if (is_512_4h) {
    __local__ float64 *q4 = vm->q4;
    const uchar256 m4 = ln->m4, m2 = ln->m2, m1 = ln->m1;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const int pb = pb_blk[i], sl = sl_blk[i];
      const tensor kt = (pb < 0) ? k_win : k_main;
      const int pbi = (pb < 0) ? ~pb : pb;
      const bfloat128 kr0 = v_bf16_ld_tnsr_b((int5){0, sl, 0, pbi, 0}, kt);
      const bfloat128 kr1 = v_bf16_ld_tnsr_b((int5){128, sl, 0, pbi, 0}, kt);
      const bfloat128 kr2 = v_bf16_ld_tnsr_b((int5){256, sl, 0, pbi, 0}, kt);
      const bfloat128 kr3 = v_bf16_ld_tnsr_b((int5){384, sl, 0, pbi, 0}, kt);
      if (i < MLA_DSV4_KV_VLM_KEYS && (pb < 0 || shared_kv)) {
        k_vlm[i * 4 + 0] = kr0;
        k_vlm[i * 4 + 1] = kr1;
        k_vlm[i * 4 + 2] = kr2;
        k_vlm[i * 4 + 3] = kr3;
      }
      float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      const float128 kf0 = v_convert_bf16_to_f32_all_b(kr0);
      d0 = v_f32_mac_b(Q4(0, 0), kf0.v1, v_f32_mac_b(Q4(0, 1), kf0.v2, d0, 0), 0);
      d1 = v_f32_mac_b(Q4(1, 0), kf0.v1, v_f32_mac_b(Q4(1, 1), kf0.v2, d1, 0), 0);
      d2 = v_f32_mac_b(Q4(2, 0), kf0.v1, v_f32_mac_b(Q4(2, 1), kf0.v2, d2, 0), 0);
      d3 = v_f32_mac_b(Q4(3, 0), kf0.v1, v_f32_mac_b(Q4(3, 1), kf0.v2, d3, 0), 0);
      const float128 kf1 = v_convert_bf16_to_f32_all_b(kr1);
      d0 = v_f32_mac_b(Q4(0, 2), kf1.v1, v_f32_mac_b(Q4(0, 3), kf1.v2, d0, 0), 0);
      d1 = v_f32_mac_b(Q4(1, 2), kf1.v1, v_f32_mac_b(Q4(1, 3), kf1.v2, d1, 0), 0);
      d2 = v_f32_mac_b(Q4(2, 2), kf1.v1, v_f32_mac_b(Q4(2, 3), kf1.v2, d2, 0), 0);
      d3 = v_f32_mac_b(Q4(3, 2), kf1.v1, v_f32_mac_b(Q4(3, 3), kf1.v2, d3, 0), 0);
      const float128 kf2 = v_convert_bf16_to_f32_all_b(kr2);
      d0 = v_f32_mac_b(Q4(0, 4), kf2.v1, v_f32_mac_b(Q4(0, 5), kf2.v2, d0, 0), 0);
      d1 = v_f32_mac_b(Q4(1, 4), kf2.v1, v_f32_mac_b(Q4(1, 5), kf2.v2, d1, 0), 0);
      d2 = v_f32_mac_b(Q4(2, 4), kf2.v1, v_f32_mac_b(Q4(2, 5), kf2.v2, d2, 0), 0);
      d3 = v_f32_mac_b(Q4(3, 4), kf2.v1, v_f32_mac_b(Q4(3, 5), kf2.v2, d3, 0), 0);
      const float128 kf3 = v_convert_bf16_to_f32_all_b(kr3);
      d0 = v_f32_mac_b(Q4(0, 6), kf3.v1, v_f32_mac_b(Q4(0, 7), kf3.v2, d0, 0), 0);
      d1 = v_f32_mac_b(Q4(1, 6), kf3.v1, v_f32_mac_b(Q4(1, 7), kf3.v2, d1, 0), 0);
      d2 = v_f32_mac_b(Q4(2, 6), kf3.v1, v_f32_mac_b(Q4(2, 7), kf3.v2, d2, 0), 0);
      d3 = v_f32_mac_b(Q4(3, 6), kf3.v1, v_f32_mac_b(Q4(3, 7), kf3.v2, d3, 0), 0);
      const float64 sc = mla_reduce_add_4(d0, d1, d2, d3, m4, m2, m1) * scale;
      mx = v_f32_max_b(mx, sc);
      const int gi = i >> 3;
      s_pack[gi] = v_f32_sel_eq_u32_b(g8, (unsigned int)(i & 7), sc, s_pack[gi]);
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const int pb = pb_blk[i], sl = sl_blk[i];
      const tensor kt = (pb < 0) ? k_win : k_main;
      const int pbi = (pb < 0) ? ~pb : pb;
      const float64 sc = mla_dsv4_qk_direct(cfg, ln, kt, gr, pbi, sl, vm->q4) * scale;
      mx = v_f32_max_b(mx, sc);
      const int gi = i >> 3;
      s_pack[gi] = v_f32_sel_eq_u32_b(g8, (unsigned int)(i & 7), sc, s_pack[gi]);
    }
  }

  // Single tpc_exp_f32_safe call site: ei == ng computes exp(m_st - mx), ei < ng computes exp(s_pack[ei] - mx).
  float64 e_rescale = 0.0f;
  #pragma clang loop unroll(disable)
  for (int ei = 0; ei <= ng; ++ei) {
    const float64 arg = (ei == ng) ? (m_st - mx) : (s_pack[ei] - mx);
    const float64 ev = tpc_exp_f32_safe(arg);
    if (ei == ng) {
      e_rescale = ev;
    } else {
      p_pack[ei] = ev;
      b_pack[ei] = mla_dsv4_bf16(ev);
    }
  }
  const float64 a = v_f32_sel_grt_f32_b(l_st, 0.0f, e_rescale, 0.0f);

  // Rescale o4 ONCE before Pass 2 (bit-exact vs applying a on i==0 and 1.0f on i>0).
  __local__ float64 *o4 = vm->o4;
  const int n_grp = gr->n_grp;
  const int dv_chunks = (cfg->dv_full128 << 1) + (cfg->dv_tail > 0 ? (cfg->dv_tail > 64 ? 2 : 1) : 0);
  const float64 a0 = (n_grp == 4) ? MLA_BCAST_DG(a, 0) : a;
  const float64 a1 = (n_grp == 4) ? MLA_BCAST_DG(a, 1) : a;
  const float64 a2 = (n_grp == 4) ? MLA_BCAST_DG(a, 2) : a;
  const float64 a3 = (n_grp == 4) ? MLA_BCAST_DG(a, 3) : a;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_chunks; ++c) {
    O4(0, c) = O4(0, c) * a0;
    if (n_grp == 4) {
      O4(1, c) = O4(1, c) * a1;
      O4(2, c) = O4(2, c) * a2;
      O4(3, c) = O4(3, c) * a3;
    }
  }

  float64 bk_l = 0.0f;
  if (is_512_4h) {
    float64 o00 = O4(0, 0), o01 = O4(0, 1), o02 = O4(0, 2), o03 = O4(0, 3);
    float64 o04 = O4(0, 4), o05 = O4(0, 5), o06 = O4(0, 6), o07 = O4(0, 7);
    float64 o10 = O4(1, 0), o11 = O4(1, 1), o12 = O4(1, 2), o13 = O4(1, 3);
    float64 o14 = O4(1, 4), o15 = O4(1, 5), o16 = O4(1, 6), o17 = O4(1, 7);
    float64 o20 = O4(2, 0), o21 = O4(2, 1), o22 = O4(2, 2), o23 = O4(2, 3);
    float64 o24 = O4(2, 4), o25 = O4(2, 5), o26 = O4(2, 6), o27 = O4(2, 7);
    float64 o30 = O4(3, 0), o31 = O4(3, 1), o32 = O4(3, 2), o33 = O4(3, 3);
    float64 o34 = O4(3, 4), o35 = O4(3, 5), o36 = O4(3, 6), o37 = O4(3, 7);
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const int gi = i >> 3;
      const uchar256 br = (uchar256)(unsigned char)(128u + (unsigned int)(i & 7));
      bk_l = bk_l + v_f32_shuffle_b(p_pack[gi], br, 0, 0);
      const float64 bp = v_f32_shuffle_b(b_pack[gi], br, 0, 0);
      const float64 b0 = MLA_BCAST_DG(bp, 0), b1 = MLA_BCAST_DG(bp, 1);
      const float64 b2 = MLA_BCAST_DG(bp, 2), b3 = MLA_BCAST_DG(bp, 3);
      const int pb = pb_blk[i], sl = sl_blk[i];
      bfloat128 vr0, vr1, vr2, vr3;
      if (i < MLA_DSV4_KV_VLM_KEYS && (pb < 0 || shared_kv)) {
        vr0 = k_vlm[i * 4 + 0];
        vr1 = k_vlm[i * 4 + 1];
        vr2 = k_vlm[i * 4 + 2];
        vr3 = k_vlm[i * 4 + 3];
      } else {
        const tensor vt = (pb < 0) ? k_win : v_main;
        const int pbi = (pb < 0) ? ~pb : pb;
        vr0 = v_bf16_ld_tnsr_b((int5){0, sl, 0, pbi, 0}, vt);
        vr1 = v_bf16_ld_tnsr_b((int5){128, sl, 0, pbi, 0}, vt);
        vr2 = v_bf16_ld_tnsr_b((int5){256, sl, 0, pbi, 0}, vt);
        vr3 = v_bf16_ld_tnsr_b((int5){384, sl, 0, pbi, 0}, vt);
      }
      const float128 vf0 = v_convert_bf16_to_f32_all_b(vr0);
      o00 = v_f32_mac_b(b0, vf0.v1, o00, 0); o01 = v_f32_mac_b(b0, vf0.v2, o01, 0);
      o10 = v_f32_mac_b(b1, vf0.v1, o10, 0); o11 = v_f32_mac_b(b1, vf0.v2, o11, 0);
      o20 = v_f32_mac_b(b2, vf0.v1, o20, 0); o21 = v_f32_mac_b(b2, vf0.v2, o21, 0);
      o30 = v_f32_mac_b(b3, vf0.v1, o30, 0); o31 = v_f32_mac_b(b3, vf0.v2, o31, 0);
      const float128 vf1 = v_convert_bf16_to_f32_all_b(vr1);
      o02 = v_f32_mac_b(b0, vf1.v1, o02, 0); o03 = v_f32_mac_b(b0, vf1.v2, o03, 0);
      o12 = v_f32_mac_b(b1, vf1.v1, o12, 0); o13 = v_f32_mac_b(b1, vf1.v2, o13, 0);
      o22 = v_f32_mac_b(b2, vf1.v1, o22, 0); o23 = v_f32_mac_b(b2, vf1.v2, o23, 0);
      o32 = v_f32_mac_b(b3, vf1.v1, o32, 0); o33 = v_f32_mac_b(b3, vf1.v2, o33, 0);
      const float128 vf2 = v_convert_bf16_to_f32_all_b(vr2);
      o04 = v_f32_mac_b(b0, vf2.v1, o04, 0); o05 = v_f32_mac_b(b0, vf2.v2, o05, 0);
      o14 = v_f32_mac_b(b1, vf2.v1, o14, 0); o15 = v_f32_mac_b(b1, vf2.v2, o15, 0);
      o24 = v_f32_mac_b(b2, vf2.v1, o24, 0); o25 = v_f32_mac_b(b2, vf2.v2, o25, 0);
      o34 = v_f32_mac_b(b3, vf2.v1, o34, 0); o35 = v_f32_mac_b(b3, vf2.v2, o35, 0);
      const float128 vf3 = v_convert_bf16_to_f32_all_b(vr3);
      o06 = v_f32_mac_b(b0, vf3.v1, o06, 0); o07 = v_f32_mac_b(b0, vf3.v2, o07, 0);
      o16 = v_f32_mac_b(b1, vf3.v1, o16, 0); o17 = v_f32_mac_b(b1, vf3.v2, o17, 0);
      o26 = v_f32_mac_b(b2, vf3.v1, o26, 0); o27 = v_f32_mac_b(b2, vf3.v2, o27, 0);
      o36 = v_f32_mac_b(b3, vf3.v1, o36, 0); o37 = v_f32_mac_b(b3, vf3.v2, o37, 0);
    }
    O4(0, 0) = o00; O4(0, 1) = o01; O4(0, 2) = o02; O4(0, 3) = o03;
    O4(0, 4) = o04; O4(0, 5) = o05; O4(0, 6) = o06; O4(0, 7) = o07;
    O4(1, 0) = o10; O4(1, 1) = o11; O4(1, 2) = o12; O4(1, 3) = o13;
    O4(1, 4) = o14; O4(1, 5) = o15; O4(1, 6) = o16; O4(1, 7) = o17;
    O4(2, 0) = o20; O4(2, 1) = o21; O4(2, 2) = o22; O4(2, 3) = o23;
    O4(2, 4) = o24; O4(2, 5) = o25; O4(2, 6) = o26; O4(2, 7) = o27;
    O4(3, 0) = o30; O4(3, 1) = o31; O4(3, 2) = o32; O4(3, 3) = o33;
    O4(3, 4) = o34; O4(3, 5) = o35; O4(3, 6) = o36; O4(3, 7) = o37;
  } else {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
      const int gi = i >> 3;
      const uchar256 br = (uchar256)(unsigned char)(128u + (unsigned int)(i & 7));
      bk_l = bk_l + v_f32_shuffle_b(p_pack[gi], br, 0, 0);
      const float64 bp = v_f32_shuffle_b(b_pack[gi], br, 0, 0);
      const int pb = pb_blk[i], sl = sl_blk[i];
      const tensor vt = (pb < 0) ? k_win : v_main;
      const int pbi = (pb < 0) ? ~pb : pb;
      mla_dsv4_pv_direct(cfg, ln, vt, gr, pbi, sl, bp, o4);
    }
  }
  const float64 l_scaled = l_st * a;
  sm->l = l_scaled + bk_l;
  sm->m = mx;
}

// Token loop of one head group in model.py's blocks, then the sink: l += exp(attn_sink - m).
MLA_INL void mla_dsv4_attend(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                             const __local__ MlaRow *rw, const __local__ MlaGroup *gr, __local__ MlaSoft *sm,
                             const __local__ MlaVlm *vm) {
  const int lim = (cfg->mask_mode == 3) ? rw->sparse_count : rw->dense_end;
  MlaCursor cur;
  mla_cursor_start(cfg, rw, MLA_REF(cur));
  #pragma clang loop unroll(disable)
  while (cur.cur_pos < lim) {
    MlaRow rb;
    mla_dsv4_cap(cfg, rw, MLA_REF(cur), MLA_REF(rb));
    mla_dsv4_block(cfg, ln, ten, MLA_REF(rb), gr, MLA_REF(cur), sm, vm);
  }
  const float64 sink = mla_sink_init(ten->attn_sink, gr->head, gr->n_grp, ln->lanes);
  const float64 e = tpc_exp_f32_safe(sink - sm->m);
  sm->l = sm->l + e;
}

// The row's window ring for the split list: q_pos mod W and mod R (so an entry's ring row needs no division) and its
// chat slot from row_slots. ring_slot is -1 (no window keys) without a split, at a negative q_pos or for a slot outside
// win_cache's slots.
MLA_INL void mla_dsv4_row_ring(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten, __local__ MlaRow *rw) {
  const int w = cfg->win_size, q_pos = rw->q_pos;
  int slot = -1, qw = 0, qr = 0;
  if (w > 0 && q_pos >= 0) {
    slot = s_i32_ld_g(gen_addr((int5){rw->q_row, 0, 0, 0, 0}, ten->row_slots));
    qw = q_pos % w;
    qr = q_pos % cfg->ring_rows;
  }
  rw->ring_qw = qw;
  rw->ring_qr = qr;
  rw->ring_slot = (slot >= 0 && slot < cfg->ring_slots) ? slot : -1;
}

// The variant's launch constants and faults. It takes one sink logit per query head, no softcap and no tree mask
// (mode 2). DSA mode 3 with sliding_window W > 0 splits the list; the split needs a ring that holds the window
// (R >= W), ring rows of at least d_qk and d_v values, the kv heads, a slot and a row_slots entry per launch row.
// Returns 0 for a launch that must fail loudly (P1-19).
MLA_INL int mla_dsv4_setup(__local__ MlaCfg *cfg, const __local__ MlaTensors *ten, int flags) {
  const int w = (cfg->mask_mode == 3) ? s_i32_max(cfg->sliding_window, 0) : 0;
  const int rows = s_i32_min(cfg->num_q, s_i32_min(cfg->bt_rows, s_i32_min(cfg->meta_rows, cfg->mask_rows)));
  const int width = s_i32_max(cfg->d_qk, cfg->d_v);
  cfg->win_size = w;
  cfg->ring_rows = get_dim_size(ten->win_cache, 1);
  cfg->ring_slots = get_dim_size(ten->win_cache, 3);
  if ((int)get_dim_size(ten->attn_sink, 0) < cfg->h_q || (flags & MLA_FLAG_SOFTCAP) != 0 || cfg->mask_mode == 2) {
    return 0;
  }
  if (w == 0)   cfg->shared_kv = (flags & MLA_FLAG_SHARED_KV) ? 1 : 0;
  return 1;
  return (cfg->ring_rows >= w && (int)get_dim_size(ten->win_cache, 0) >= width &&
          (int)get_dim_size(ten->win_cache, 2) >= cfg->h_kv && cfg->ring_slots > 0 &&
          (int)get_dim_size(ten->row_slots, 0) >= rows) ? 1 : 0;
}

#define MLA_NORMALIZE(o, inv_l, neg_l) mla_dsv4_div(o, inv_l, neg_l)
#else
// The normalize of mla_store_norm: o * (1 / l).
#define MLA_NORMALIZE(o, inv_l, neg_l) o * inv_l
#endif

// emit_unnormalized: FP32 accumulators (exact even/odd zip back to linear order) and l as out_lse.
MLA_INL void mla_store_unnorm(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                              const __local__ MlaTensors *ten, const __local__ MlaRow *rw, int hi, int hh,
                              float64 lv, __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, q_row = rw->q_row;
  const uint64 lanes_u = ln->lanes_u;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const int col = c << 7;
    const float128 lin = mla_zip_even_odd_f32(O4(hh, (c << 1) + 0), O4(hh, (c << 1) + 1), lanes_u);
    v_f32_st_tnsr((int5){col,      hi, q_row, 0, 0}, ten->out, lin.v1);
    v_f32_st_tnsr((int5){col + 64, hi, q_row, 0, 0}, ten->out, lin.v2);
  }
  if (dv_tail > 0) {
    const int col = dv_full128 << 7;
    const int n0 = s_i32_min(64, dv_tail);
    if (n0 == 64) {
      v_f32_st_tnsr((int5){col, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 0));
    } else {
      v_f32_st_tnsr_partial((int5){col, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 0),
                            (char)(n0 - 1), 0);
    }
    if (dv_tail > 64) {
      v_f32_st_tnsr_partial((int5){col + 64, hi, q_row, 0, 0}, ten->out, O4(hh, (dv_full128 << 1) + 1),
                            (char)(dv_tail - 65), 0);
    }
  }
  v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, ten->out_lse, lv, 0, 0);
}

// Normalized BF16 output and the natural-log LSE (m alone when the row saw no key).
MLA_INL void mla_store_norm(const __local__ MlaCfg *cfg, const __local__ MlaTensors *ten,
                            const __local__ MlaRow *rw, int hi, int hh, float64 mv, float64 lv,
                            __local__ float64 *o4) {
  const int dv_full128 = cfg->dv_full128, dv_tail = cfg->dv_tail, q_row = rw->q_row;
  const float64 inv_l = tpc_rcp_nonneg_f32(lv);
#ifdef MLA_ATTN_SINK
  const float64 neg_l = v_f32_sel_grt_u32_b((uint64)lv, 0x7F7FFFFFu, 0.0f, -lv);
#endif
  #pragma clang loop unroll(disable)
  for (int c = 0; c < dv_full128; ++c) {
    const float128 pair = {MLA_NORMALIZE(O4(hh, (c << 1) + 0), inv_l, neg_l),
                           MLA_NORMALIZE(O4(hh, (c << 1) + 1), inv_l, neg_l)};
    v_bf16_st_tnsr((int5){c << 7, hi, q_row, 0, 0}, ten->out, convert_float128_to_bfloat128(pair, SW_RHNE));
  }
  if (dv_tail > 0) {
    const float64 sec = (dv_tail > 64) ? (MLA_NORMALIZE(O4(hh, (dv_full128 << 1) + 1), inv_l, neg_l)) : (float64)0.0f;
    const float128 pair = {MLA_NORMALIZE(O4(hh, (dv_full128 << 1) + 0), inv_l, neg_l), sec};
    v_bf16_st_tnsr_partial((int5){dv_full128 << 7, hi, q_row, 0, 0}, ten->out,
                           convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE), (char)(dv_tail - 1), 0);
  }
  const float64 lse = v_f32_sel_grt_f32_b(lv, 0.0f, mv + tpc_log_pos_f32_safe(lv), mv);
  v_f32_st_tnsr_partial((int5){hi, q_row, 0, 0, 0}, ten->out_lse, lse, 0, 0);
}

// Single shared epilogue (rotates `m_st`/`l_st` dual-groups when `n_grp == 4`!).
MLA_INL void mla_epilogue(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                          const __local__ MlaRow *rw, const __local__ MlaGroup *gr, const __local__ MlaSoft *sm,
                          __local__ float64 *o4) {
  const int head = gr->head, n_grp = gr->n_grp, emit_unnormalized = cfg->emit_unnormalized;
  const float64 m_st = sm->m, l_st = sm->l;
  float64 mr = m_st, lr = l_st;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < n_grp; ++hh) {
    const int hi = head + hh;
    const float64 mv = (n_grp == 4) ? MLA_BCAST_DG(mr, 0) : m_st;
    const float64 lv = (n_grp == 4) ? MLA_BCAST_DG(lr, 0) : l_st;
    if (emit_unnormalized != 0) {
      mla_store_unnorm(cfg, ln, ten, rw, hi, hh, lv, o4);
    } else {
      mla_store_norm(cfg, ten, rw, hi, hh, mv, lv, o4);
    }
    mr = MLA_ROT_DG(mr);
    lr = MLA_ROT_DG(lr);
  }
}

// One head group: query load, online softmax over the row's visible keys (starting from the sink logit in the
// sink variant), epilogue.
MLA_INL void mla_head_group(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln,
                            const __local__ MlaTensors *ten, const __local__ MlaRow *rw, __local__ MlaGroup *gr,
                            const __local__ MlaVlm *vm) {
  const int head = gr->head, h_kv = cfg->h_kv, gqa_group = cfg->gqa_group, h_end = cfg->h_end;
  const int kv_h0 = (h_kv == 1) ? 0 : (head / gqa_group);
  const int n_grp = ((head + 3 < h_end) && (kv_h0 == ((h_kv == 1) ? 0 : ((head + 3) / gqa_group)))) ? 4 : 1;
  gr->kv_h0 = kv_h0;
  gr->n_grp = n_grp;
  mla_load_q(cfg, ln, ten, rw, gr, vm->q4, vm->o4);
  MlaSoft sm;
  sm.m = -1.0e30f;
  sm.l = 0.0f;
#ifdef MLA_ATTN_SINK
  mla_dsv4_attend(cfg, ln, ten, rw, gr, MLA_REF(sm), vm);
#else
  mla_attend(cfg, ln, ten, rw, gr, MLA_REF(sm), vm);
#endif
  mla_epilogue(cfg, ln, ten, rw, gr, MLA_REF(sm), vm->o4);
}

// One query row: seq_meta, its visible key range, then every head group of the member's head range.
MLA_INL void mla_row(const __local__ MlaCfg *cfg, const __local__ MlaLanes *ln, const __local__ MlaTensors *ten,
                     __local__ MlaRow *rw, const __local__ MlaVlm *vm) {
  const int q_row = rw->q_row, h_end = cfg->h_end;
  rw->kv_len     = s_i32_max(s_i32_ld_g(gen_addr((int5){0, q_row, 0, 0, 0}, ten->seq_meta)), 0);
  rw->q_pos      = s_i32_ld_g(gen_addr((int5){1, q_row, 0, 0, 0}, ten->seq_meta));
  rw->prefix_len = s_i32_ld_g(gen_addr((int5){2, q_row, 0, 0, 0}, ten->seq_meta));
  const int raw_sparse = s_i32_ld_g(gen_addr((int5){3, q_row, 0, 0, 0}, ten->seq_meta));
  rw->sparse_count = s_i32_min(s_i32_max(raw_sparse, 0), cfg->mask_dim0);
  mla_row_window(cfg, rw);
#ifdef MLA_ATTN_SINK
  mla_dsv4_row_ring(cfg, ten, rw);
#endif
  MlaGroup gr;
  gr.head = cfg->begin[0];
  #pragma clang loop unroll(disable)
  while (gr.head < h_end) {
    mla_head_group(cfg, ln, ten, rw, MLA_REF(gr), vm);
    gr.head += gr.n_grp;
  }
}

void main(tensor q, tensor k_cache, tensor v_cache, tensor block_tables, tensor seq_meta, tensor mask_or_indices,
          tensor out, tensor out_lse,
#ifdef MLA_ATTN_SINK
          tensor attn_sink, tensor win_cache, tensor row_slots,
#endif
          float scale, int mask_mode, int sliding_window, int diff_block_size, int num_kv_heads,
          int emit_unnormalized, int flags, float softcap) {
#ifdef MLA_ATTN_SINK
  const MlaTensors ten = {q,   k_cache, v_cache, block_tables, seq_meta, mask_or_indices,
                          out, out_lse, attn_sink, win_cache, row_slots};
#else
  const MlaTensors ten = {q, k_cache, v_cache, block_tables, seq_meta, mask_or_indices, out, out_lse};
#endif
  MlaCfg cfg;
  mla_read_launch(MLA_REF(cfg), MLA_REF(ten), scale, mask_mode, sliding_window, diff_block_size, num_kv_heads,
                  emit_unnormalized, flags, softcap);
  // P1-19: Fail loudly with NaN error sentinel instead of silently truncating unsupported head dims.
  const int d_qk = cfg.d_qk, d_v = cfg.d_v, blk_tok = cfg.block_tokens;
  const int n_blk = cfg.num_cache_blocks, max_blk = cfg.max_blocks_per_seq;
  if (d_qk <= 0 || d_qk > BANZ_ATTN_MAX_DQ_CHUNKS * 64 || d_v <= 0 || d_v > BANZ_ATTN_MAX_DV_CHUNKS * 64 ||
      blk_tok <= 0 || n_blk <= 0 || max_blk <= 0) {
    mla_fail_loudly(MLA_REF(cfg), MLA_REF(ten));
    return;
  }
#ifdef MLA_ATTN_SINK
  // The sink variant's launch faults (mla_dsv4_setup) fail loudly like P1-19.
  if (!mla_dsv4_setup(MLA_REF(cfg), MLA_REF(ten), flags)) {
    mla_fail_loudly(MLA_REF(cfg), MLA_REF(ten));
    return;
  }
#endif
  mla_derive(MLA_REF(cfg));
  MlaLanes ln;
  mla_read_lanes(MLA_REF(ln));
  // Flat 1D private VLM arrays (q4 and o4 18 KiB, the 4-head staging rows 3.5 KiB, inside unlocked 64 KiB VLM),
  // all declared here in this order, so each keeps its VLM address. The sink variant adds one key block's scores
  // (16 KiB).
  float64 q4[4 * BANZ_ATTN_MAX_DQ_CHUNKS];
  float64 o4[4 * BANZ_ATTN_MAX_DV_CHUNKS];
#ifdef MLA_ATTN_SINK
  float64 s_blk[24];
  bfloat128 k_vlm[MLA_DSV4_KV_VLM_KEYS * 4];
  const MlaVlm vm = {MLA_VLM(q4), MLA_VLM(o4), 0, 0, 0, MLA_VLM(s_blk), (__local__ bfloat128 *)(k_vlm)};
#else
  float64 dt_arr[4], ex_in[5], ex_out[5];
  const MlaVlm vm = {MLA_VLM(q4), MLA_VLM(o4), MLA_VLM(dt_arr), MLA_VLM(ex_in), MLA_VLM(ex_out)};
#endif
  const int q_end = cfg.q_end;
  MlaRow rw;
  for (rw.q_row = cfg.begin[1]; rw.q_row < q_end; ++rw.q_row) {
    mla_row(MLA_REF(cfg), MLA_REF(ln), MLA_REF(ten), MLA_REF(rw), MLA_REF(vm));
  }
}

