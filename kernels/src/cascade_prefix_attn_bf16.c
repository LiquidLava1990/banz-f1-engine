// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Cascade Shared-Prefix Attention Kernel
// (Agent Swarm 4x-16x HBM KV Bandwidth Reuse across B in [1..16] concurrent queries).
//
// Reads each shared prefix KV token (BF16 or symmetric signed INT4) ONCE from HBM into
// VPU registers and updates exact FP32 online softmax `(m_b, l_b, O_b)` across ALL B
// concurrent sequences sharing that prefix (e.g. 80K-200K repository prompt).
//
// UNGATED INT4 & Suffix-Merge Contracts:
//   - `small_vlm = 0` REQUIRED on the Direct-SCAL descriptor (32 KiB static VLM exceeds the
//     16 KiB small-VLM cap; legal because ZERO SFU/LUT instructions are emitted).
//   - `kv_is_int4` modes (strict 4D bounds validated on k_cache, v_cache, and kv_scales):
//       * 0: BF16 paged KV cache `[D, block_size, H_kv, num_blocks]` (arbitrary D in [1..256]).
//       * 1: Symmetric signed INT4 LINEAR interleaved nibbles
//            `byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)`
//            for ALL even D in [2..256] (including {64, 128, 192, 256}), with combined
//            FP32 `kv_scales[2, block_size, H_kv, num_blocks]` ([0]=K scale, [1]=V scale).
//       * 2: Symmetric signed INT4 PRE-SWIZZLED split-halves fast path (`D == 256` required)
//            `byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)`
//            matching `banz_int4_kv_quant_bf16(-T)` via hardware `SW_UNPACK | SW_UNPCK_4_TO_8`
//            + `v_convert_i8_to_bf16_all_b(si, 0)`, with combined FP32
//            `kv_scales[2, block_size, H_kv, num_blocks]` ([0]=K scale, [1]=V scale).
//            (Rejects D != 256 safely with early return.)
//   - `normalize_o` modes (exact `out_ml[2, H_q, B]` suffix merge):
//       * 0: Emit unnormalized FP32 `out_o[D_v, H_q, B]`, `out_lse[H_q, B]`, `out_ml[2, H_q, B]`
//            (`{m_b, l_b}`). Pair with `banz_mme_attn_tile_bf16` Mode 3 `MAT_FLAG_MERGE_TWO`
//            or `normalize_o in {2, 3}` below.
//       * 1: Emit normalized FP32 `out_o = O_shared / l_b`, `out_lse`, `out_ml`.
//       * 2: In-place exact online-softmax MERGE of `(m_pre, l_pre, O_pre)` with pre-existing
//            unnormalized suffix `(out_ml[0..1, h, b], out_o[:, h, b])`, storing UNNORMALIZED
//            merged `out_o`, updated `out_ml`, and true merged `out_lse`.
//       * 3: Same in-place exact online-softmax MERGE with pre-existing unnormalized suffix,
//            storing NORMALIZED merged `out_o / l_merged`, updated `out_ml`, and `out_lse`.
//       * 4: Standalone exact LSE merge of precomputed BF16 `(O_prefix, lse_prefix)` +
//            BF16 `(O_suffix, lse_suffix)` into BF16 `out_o` (FP32 accumulators, arbitrary D,
//            arbitrary N, optional FP32 `attn_sink[H_q]` via T4 when `prefix_len == 1`).
//            Bindings: T0=O_prefix[D,H_q,N] BF16, T1=O_suffix[D,H_q,N] BF16,
//            T2=lse_prefix[H_q,N] FP32, T3=lse_suffix[H_q,N] FP32, T4=attn_sink[H_q] FP32 (opt),
//            T5=out_o[D,H_q,N] BF16, T6=out_lse[H_q,N] FP32 (opt), T7=unused;
//            SRF0=N, SRF1=use_sink (0/1), SRF2=lse_scale (<=0 or 1.0=ln, ln(2)=log2), SRF4=4.
//            Index space: dim 0 = flat row*H_q + h in [0, H_q * N).
//       * 5: Same standalone exact LSE merge with FP32 `(O_prefix, O_suffix)` inputs written
//            as BF16 `out_o` (FP32 accumulators).
//     (Modes 2..5 handle empty prefix or empty suffix cleanly with zero `(-inf) - (-inf)` NaN.)
//   - Host precondition asserts in `tools/banz_mme_attn_dispatch.hpp` validate nibble layout
//     (`kv_is_int4=1` linear vs `kv_is_int4=2` split-halves), 4D `kv_scales`, and `small_vlm=0`.
//   - For ultra-fast >1 TB/s shared-prefix attention on long prefixes (32K-256K), use the
//     MME tiled cascade path in `tools/banz_mme_attn_dispatch.hpp` (`Q[B*q_per_kv, D] @ K^T`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c cascade_prefix_attn_bf16.c -o cascade_prefix_attn_bf16.o
//
// Tensor 0 (q):           BF16  [D_qk, H_q, B]
// Tensor 1 (k_cache):     BF16  [D_qk, block_size, H_kv, num_blocks] (or U8 [D_qk/2, ...] if kv_is_int4)
// Tensor 2 (v_cache):     BF16  [D_v,  block_size, H_kv, num_blocks] (or U8 [D_v/2,  ...] if kv_is_int4)
// Tensor 3 (kv_scales):   FP32  [2, block_size, H_kv, num_blocks] ([0]=K scale, [1]=V scale; unread if !kv_is_int4)
// Tensor 4 (block_table): INT32 [max_blocks] (shared prefix physical block IDs; < 0 skipped)
// Tensor 5 (out_o):       FP32  [D_v, H_q, B]
// Tensor 6 (out_lse):     FP32  [H_q, B]
// Tensor 7 (out_ml):      FP32  [2, H_q, B]  (index 0 = m_b, index 1 = l_b)
// SRF 0 (num_seqs):       int    B in [1..16] (if <= 0, inferred from get_dim_size(q, 2))
// SRF 1 (prefix_len):     int    number of shared prefix tokens L_shared >= 0
// SRF 2 (scale):          float  softmax scale (e.g. 1.0f / sqrt(D_qk))
// SRF 3 (kv_is_int4):     int    0=BF16, 1=INT4 linear interleaved, 2=INT4 split-halves (D==256)
// SRF 4 (normalize_o):    int    0=unnorm, 1=norm, 2=merge suffix unnorm, 3=merge suffix norm,
//                                4=standalone BF16+BF16 LSE merge -> BF16,
//                                5=standalone FP32+FP32 LSE merge -> BF16
//
// Index space:
//   Modes 0..3: dim 0 = query head h in [0, H_q), distributed across TPCs.
//   Modes 4..5: dim 0 = flat (b * H_q + h) in [0, H_q * N), distributed across TPCs.

#include "../common/tpc_math_safe.h"

#define CASCADE_MAX_B        16
#define CASCADE_MAX_D        256
#define CASCADE_MAX_D_CHUNKS 4  // 4 x 64 FP32 = 256 elems (2 pairs of even/odd 128-elem chunks)
#define CASCADE_NEG_INF      (-1.0e30f)
#define CASCADE_SW_SWAP_GRP                                                                   \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                      \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define CASCADE_SW_G0_TO_G1                                                                   \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                 \
   SW_DUAL_GROUP3_EN)
#define CASCADE_SW_G1_TO_G0                                                                   \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                 \
   SW_DUAL_GROUP3_EN)

// 16 KiB + 16 KiB = 32 KiB static VLM (well under 80 KiB unlocked Large-VLM).
static __local__ float64 g_q_vlm[CASCADE_MAX_B][CASCADE_MAX_D_CHUNKS];
static __local__ float64 g_o_vlm[CASCADE_MAX_B][CASCADE_MAX_D_CHUNKS];

// Pure-VPU 4-way simultaneous 64-lane FP32 sum reduction (ZERO SFU LUTs).
// Output: DG0 = sum(s0), DG1 = sum(s1), DG2 = sum(s2), DG3 = sum(s3).
static inline float64 cascade_reduce4_f32(float64 s0,
                                          float64 s1,
                                          float64 s2,
                                          float64 s3,
                                          uchar256 m_xor4,
                                          uchar256 m_xor2,
                                          uchar256 m_xor1) {
  const float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  const float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  const float64 p01 = a01 + b01;

  const float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  const float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  const float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);

  float64 q = u + w;
  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, CASCADE_SW_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m_xor4, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor2, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor1, 0, 0);
  return q;
}

// Replicate [DG0, DG1, DG2, DG3] across every 4-lane quad [lane%4 == 0,1,2,3].
static inline float64 cascade_pack4_mod4(float64 o4, uint64 mod4) {
  const float64 b0 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 b1 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 b2 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 b3 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 ev = v_f32_sel_eq_u32_b(mod4, 0u, b0, b2);
  const float64 od = v_f32_sel_eq_u32_b(mod4, 1u, b1, b3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, ev, od);
}

// Pure-VPU natural log(x) for positive normal FP32 x (ZERO SFU LUTs, <= ~1 ULP).
static inline float64 cascade_log_pos_f32(float64 x) {
  const float64 safe = v_f32_max_b(x, 1.17549435e-38f);
  const uint64 bits  = (uint64)safe;
  int64 exp_i        = (int64)(bits >> 23u) - 127;
  uint64 mant_bits   = (bits & 0x007FFFFFu) | 0x3F800000u;
  // Normalize mantissa into [sqrt(0.5), sqrt(2)) so |u / (2 + u)| <= 0.1716.
  const uint64 big   = v_u32_sel_grt_u32_b(mant_bits, 0x3FB504F3u, 1u, 0u);
  mant_bits          = mant_bits - (big << 23u);
  exp_i              = exp_i + (int64)big;
  const float64 mant = (float64)mant_bits;
  const float64 ln_m = tpc_log1p_unit_f32_safe(mant - 1.0f);
  const float64 expf = v_convert_i32_to_f32_b(exp_i, SW_RHNE);
  return v_f32_mac_b(expf, 0.6931471805599453f, ln_m, 0);
}

// Broadcast lane `lane_b` (0..15) of a DG0-replicated `float64` vector across all 64 lanes
// using strictly intra-group `v_f32_shuffle_b` (safe for all B in [1..16]).
static inline float64 cascade_bcast_dg_lane(float64 dg_rep, int lane_b, uint64 grp_bit) {
  const float64 aligned = ((lane_b & 8) != 0)
                              ? v_f32_mov_group_b(dg_rep, 0xFFFFFFFFu, CASCADE_SW_G1_TO_G0, dg_rep)
                              : v_f32_mov_group_b(dg_rep, 0xFFFFFFFFu, CASCADE_SW_G0_TO_G1, dg_rep);
  const uchar256 idx =
      (uchar256)((0x80u | grp_bit | ((unsigned int)lane_b & 7u)) * 0x01010101u);
  return v_f32_shuffle_b(aligned, idx, 0, aligned);
}

// Inverse of `v_convert_bf16_to_f32_all_b`: interleave even=[x0,x2,...,x126] and
// odd=[x1,x3,...,x127] into linear lo=[x0..x63] and hi=[x64..x127] (strictly intra-group).
static inline float128 cascade_zip_even_odd(float64 ev,
                                            float64 od,
                                            uchar256 idx_a,
                                            uchar256 idx_b,
                                            uint64 is_odd) {
  const float64 z_a = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));
  const float64 za_g0 = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, CASCADE_SW_G1_TO_G0, z_a);
  const float64 zb_g1 = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, CASCADE_SW_G0_TO_G1, z_b);

  float64 lo_m = v_f32_mov_dual_group_all_b(z_a,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo_m         = v_f32_mov_dual_group_all_b(za_g0, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo_m);
  lo_m         = v_f32_mov_dual_group_all_b(zb_g1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo_m);
  lo_m         = v_f32_mov_dual_group_all_b(z_b,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo_m);

  float64 hi_m = v_f32_mov_dual_group_all_b(z_a,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi_m         = v_f32_mov_dual_group_all_b(za_g0, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi_m);
  hi_m         = v_f32_mov_dual_group_all_b(zb_g1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi_m);
  hi_m         = v_f32_mov_dual_group_all_b(z_b,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi_m);

  return (float128){lo_m, hi_m};
}

// Load `valid` in [1..128] BF16 elements starting at `pos` into even/odd FP32 pair
// (.v1=even, .v2=odd), explicitly zero-masking lanes >= `valid` (NaN-safe on partial tails).
static inline float128 cascade_load_bf16_eo(tensor t,
                                            int5 pos,
                                            int valid,
                                            int64 lid_i,
                                            float64 zero_f) {
  const bfloat128 raw =
      v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0, SW_L0CS);
  float128 eo = v_convert_bf16_to_f32_all_b(raw);
  const int64 idx_ev = lid_i << 1;
  eo.v1 = v_f32_sel_less_i32_b(idx_ev, valid, eo.v1, zero_f);
  eo.v2 = v_f32_sel_less_i32_b(idx_ev + 1, valid, eo.v2, zero_f);
  return eo;
}

// Load `valid_elems` in [2..128] (even) symmetric signed INT4 elements (`n_bytes = valid_elems / 2`
// in [1..64], packed linear interleaved byte[j] = lo(q[2j]) | (hi(q[2j+1]) << 4)) straight into
// even/odd FP32 pair scaled by `tok_scale` with zero nibble shuffle overhead.
static inline float128 cascade_load_int4_eo(tensor t,
                                            int5 pos,
                                            int valid_elems,
                                            float tok_scale,
                                            int64 lid_i,
                                            float64 zero_f) {
  const int n_bytes = valid_elems >> 1;  // in [1..64]
  const uchar256 raw =
      v_u8_ld_tnsr_partial_b(pos, t, (char)(n_bytes - 1), 0, 0);
  const ushort128 b16 = convert_uchar256_to_ushort256(raw, SW_LINEAR).v1;
  // Sign-extend low nibble (even indices 0,2,...,126) and high nibble (odd indices 1,3,...,127).
  const short128 lo_s = ((short128)(b16 << (unsigned short)12u)) >> (short)12;
  const short128 hi_s = ((short128)(b16 << (unsigned short)8u)) >> (short)12;
  const float64 vs = (float64)tok_scale;
  float64 ev = v_f32_sel_less_i32_b(
      lid_i, n_bytes, convert_short128_to_float128(lo_s, SW_LINEAR).v1 * vs, zero_f);
  float64 od = v_f32_sel_less_i32_b(
      lid_i, n_bytes, convert_short128_to_float128(hi_s, SW_LINEAR).v1 * vs, zero_f);
  return (float128){ev, od};
}

// Load full 256-elem pre-swizzled split-halves INT4 row (`byte[j] = q[j] | (q[j+128]<<4)`)
// via hardware `SW_UNPACK | SW_UNPCK_4_TO_8` + `v_convert_i8_to_bf16_all_b(si, 0)`.
// Keeps L0 caching enabled (host l0cd=0) so adjacent 128 B reads coalesce into 256 B HBM lines.
static inline bfloat256 cascade_load_int4_swz256_bf(tensor t, int5 pos) {
  const uchar256 u = v_u8_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_4_TO_8);
  const char256 si = ((char256)(u << (unsigned char)4u)) >> (char)4;
  return v_convert_i8_to_bf16_all_b(si, 0);
}

static inline void cascade_merge_store_chunk(tensor out_o,
                                             int col,
                                             int h,
                                             int b,
                                             int n_valid,
                                             float64 pre_v,
                                             float64 vap,
                                             float64 vas,
                                             float64 inv_l,
                                             int do_merge) {
  float64 v;
  if (do_merge != 0) {
    const float64 suf_v = (n_valid == 64)
                              ? v_f32_ld_tnsr_b((int5){col, h, b, 0, 0}, out_o)
                              : v_f32_ld_tnsr_partial_b((int5){col, h, b, 0, 0}, out_o,
                                                        (char)(n_valid - 1), 0, 0);
    v = v_f32_mac_b(vas, suf_v, pre_v * vap, 0) * inv_l;
  } else {
    v = pre_v * inv_l;
  }
  v_f32_st_tnsr_partial((int5){col, h, b, 0, 0}, out_o, v, (char)(n_valid - 1), 0, 0);
}

// Standalone exact LSE merge of precomputed (O_prefix, lse_prefix) + (O_suffix, lse_suffix):
//   O = w_p * O_p + w_s * O_s  (computed in FP32 accumulators, written as BF16).
// Zero static VLM, zero SFU LUTs, zero .rodata, supports arbitrary D and N (e.g. D=512).
static __attribute__((noinline)) void cascade_lse_merge_bf16(tensor o_pre,
                                                             tensor o_suf,
                                                             tensor lse_pre,
                                                             tensor lse_suf,
                                                             tensor attn_sink,
                                                             tensor out_o,
                                                             tensor out_lse,
                                                             int num_seqs,
                                                             int use_sink,
                                                             float lse_scale_in,
                                                             int inputs_are_f32) {
  const int d_v    = (int)get_dim_size(out_o, 0);
  const int num_hq = (int)get_dim_size(o_pre, 1);
  const int q_b    = (int)get_dim_size(o_pre, 2);
  const int N      = (num_seqs > 0) ? num_seqs : q_b;

  if (d_v < 1 || num_hq < 1 || N < 1 || N > q_b) {
    return;
  }
  if ((int)get_dim_size(o_pre, 0) < d_v ||
      (int)get_dim_size(o_suf, 0) < d_v ||
      (int)get_dim_size(o_suf, 1) < num_hq ||
      (int)get_dim_size(o_suf, 2) < N ||
      (int)get_dim_size(lse_pre, 0) < num_hq ||
      (int)get_dim_size(lse_pre, 1) < N ||
      (int)get_dim_size(lse_suf, 0) < num_hq ||
      (int)get_dim_size(lse_suf, 1) < N ||
      (int)get_dim_size(out_o, 1) < num_hq ||
      (int)get_dim_size(out_o, 2) < N) {
    return;
  }
  if (use_sink != 0 && (int)get_dim_size(attn_sink, 0) < num_hq) {
    return;
  }

  const int has_out_lse = ((int)get_dim_size(out_lse, 0) >= num_hq &&
                           (int)get_dim_size(out_lse, 1) >= N)
                              ? 1
                              : 0;
  const int5 begin      = get_index_space_offset();
  const int5 end        = begin + get_index_space_size();
  const int total_rows  = num_hq * N;
  const int r_begin     = s_i32_max(begin[0], 0);
  const int r_end       = s_i32_min(end[0], total_rows);
  if (r_begin >= r_end) {
    return;
  }

  const float64 zero_f      = (float64)0.0f;
  const float64 one_f       = (float64)1.0f;
  const float64 neg_inf_f   = (float64)CASCADE_NEG_INF;
  const float64 valid_thr   = (float64)(-1.0e20f);
  const float lse_scale     = (lse_scale_in > 0.0f) ? lse_scale_in : 1.0f;
  const float64 lse_scale_v = (float64)lse_scale;
  const float64 inv_scale_v = (lse_scale_in > 0.0f && lse_scale_in != 1.0f)
                                  ? tpc_rcp_nonneg_f32(lse_scale_v)
                                  : one_f;

  int b = (int)((unsigned int)r_begin / (unsigned int)num_hq);
  int h = r_begin - b * num_hq;

  #pragma clang loop unroll(disable)
  for (int idx = r_begin; idx < r_end; ++idx) {
    const float lp_s   = s_f32_ld_g(gen_addr((int5){h, b, 0, 0, 0}, lse_pre));
    const float ls_s   = s_f32_ld_g(gen_addr((int5){h, b, 0, 0, 0}, lse_suf));
    const float64 lp_v = (float64)lp_s;
    const float64 ls_v = (float64)ls_s;
    const uint64 vp    = v_u32_sel_grt_f32_b(lp_v, valid_thr, 1u, 0u);
    const uint64 vs    = v_u32_sel_grt_f32_b(ls_v, valid_thr, 1u, 0u);
    const uint64 any_v = vp | vs;

    const float64 lp_e = lp_v * lse_scale_v;
    const float64 ls_e = ls_v * lse_scale_v;
    float64 mx         = v_f32_sel_eq_u32_b(vp, 1u, lp_e, neg_inf_f);
    mx                 = v_f32_sel_eq_u32_b(vs, 1u, v_f32_max_b(mx, ls_e), mx);

    float64 sk_v = neg_inf_f;
    if (use_sink != 0) {
      const float sk_s = s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, attn_sink));
      sk_v             = (float64)sk_s;
      mx               = v_f32_sel_eq_u32_b(any_v, 1u, v_f32_max_b(mx, sk_v), mx);
    }

    const float64 dp = v_f32_sel_eq_u32_b(vp, 1u, lp_e - mx, zero_f);
    const float64 ds = v_f32_sel_eq_u32_b(vs, 1u, ls_e - mx, zero_f);
    const float64 dk = (use_sink != 0) ? v_f32_sel_eq_u32_b(any_v, 1u, sk_v - mx, zero_f) : zero_f;

    float64 exp_in = v_f32_mov_dual_group_all_b(ds, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), dp);
    exp_in         = v_f32_mov_dual_group_all_b(dk, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), exp_in);
    const float64 exp_out = tpc_exp_f32_safe(exp_in);

    const float64 ep_raw =
        v_f32_mov_dual_group_all_b(exp_out, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);
    const float64 es_raw =
        v_f32_mov_dual_group_all_b(exp_out, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), zero_f);
    const float64 ek_raw =
        v_f32_mov_dual_group_all_b(exp_out, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), zero_f);

    const float64 ep    = v_f32_sel_eq_u32_b(vp, 1u, ep_raw, zero_f);
    const float64 es    = v_f32_sel_eq_u32_b(vs, 1u, es_raw, zero_f);
    const float64 ek    = (use_sink != 0) ? v_f32_sel_eq_u32_b(any_v, 1u, ek_raw, zero_f) : zero_f;
    const float64 denom = ep + es + ek;
    const float64 inv_d = v_f32_sel_grt_f32_b(denom, zero_f, tpc_rcp_nonneg_f32(denom), zero_f);
    const float64 wp_v  = ep * inv_d;
    const float64 ws_v  = es * inv_d;

    #pragma clang loop unroll(disable)
    for (int col = 0; col < d_v; col += 128) {
      const int rem = s_i32_min(128, d_v - col);
      bfloat128 out_bf;
      if (inputs_are_f32 == 0) {
        const bfloat128 op_bf =
            (rem == 128)
                ? v_bf16_ld_tnsr_b((int5){col, h, b, 0, 0}, o_pre)
                : v_bf16_ld_tnsr_partial_b((int5){col, h, b, 0, 0}, o_pre, (char)(rem - 1), 0, 0);
        const bfloat128 os_bf =
            (rem == 128)
                ? v_bf16_ld_tnsr_b((int5){col, h, b, 0, 0}, o_suf)
                : v_bf16_ld_tnsr_partial_b((int5){col, h, b, 0, 0}, o_suf, (char)(rem - 1), 0, 0);
        const float128 op    = v_convert_bf16_to_f32_all_b(op_bf);
        const float128 os    = v_convert_bf16_to_f32_all_b(os_bf);
        const float64 res_ev = v_f32_mac_b(ws_v, os.v1, op.v1 * wp_v, 0);
        const float64 res_od = v_f32_mac_b(ws_v, os.v2, op.v2 * wp_v, 0);
        out_bf               = convert_float128_to_bfloat128((float128){res_ev, res_od}, SW_RHNE);
      } else {
        const int n0 = s_i32_min(64, rem);
        const int n1 = rem - n0;
        const float64 op_lo =
            (n0 == 64)
                ? v_f32_ld_tnsr_b((int5){col, h, b, 0, 0}, o_pre)
                : v_f32_ld_tnsr_partial_b((int5){col, h, b, 0, 0}, o_pre, (char)(n0 - 1), 0, 0);
        const float64 os_lo =
            (n0 == 64)
                ? v_f32_ld_tnsr_b((int5){col, h, b, 0, 0}, o_suf)
                : v_f32_ld_tnsr_partial_b((int5){col, h, b, 0, 0}, o_suf, (char)(n0 - 1), 0, 0);
        const float64 res_lo = v_f32_mac_b(ws_v, os_lo, op_lo * wp_v, 0);
        float64 res_hi       = zero_f;
        if (n1 > 0) {
          const float64 op_hi =
              (n1 == 64)
                  ? v_f32_ld_tnsr_b((int5){col + 64, h, b, 0, 0}, o_pre)
                  : v_f32_ld_tnsr_partial_b((int5){col + 64, h, b, 0, 0}, o_pre, (char)(n1 - 1), 0, 0);
          const float64 os_hi =
              (n1 == 64)
                  ? v_f32_ld_tnsr_b((int5){col + 64, h, b, 0, 0}, o_suf)
                  : v_f32_ld_tnsr_partial_b((int5){col + 64, h, b, 0, 0}, o_suf, (char)(n1 - 1), 0, 0);
          res_hi = v_f32_mac_b(ws_v, os_hi, op_hi * wp_v, 0);
        }
        out_bf = convert_float128_to_bfloat128((float128){res_lo, res_hi}, SW_LINEAR | SW_RHNE);
      }
      if (rem == 128) {
        v_bf16_st_tnsr((int5){col, h, b, 0, 0}, out_o, out_bf);
      } else {
        v_bf16_st_tnsr_partial((int5){col, h, b, 0, 0}, out_o, out_bf, (char)(rem - 1), 0, 0);
      }
    }

    if (has_out_lse != 0) {
      const float64 lse_e   = v_f32_sel_grt_f32_b(denom, zero_f, mx + cascade_log_pos_f32(denom), neg_inf_f);
      const float64 lse_out = v_f32_sel_grt_f32_b(denom, zero_f, lse_e * inv_scale_v, neg_inf_f);
      v_f32_st_tnsr_partial((int5){h, b, 0, 0, 0}, out_lse, lse_out, (char)0, 0, 0);
    }

    if (++h == num_hq) {
      h = 0;
      ++b;
    }
  }
}

void main(tensor q,
          tensor k_cache,
          tensor v_cache,
          tensor kv_scales,
          tensor block_table,
          tensor out_o,
          tensor out_lse,
          tensor out_ml,
          int num_seqs,
          int prefix_len,
          float scale,
          int kv_is_int4,
          int normalize_o) {
  if (normalize_o == 4 || normalize_o == 5) {
    cascade_lse_merge_bf16(q, k_cache, v_cache, kv_scales, block_table, out_o, out_lse,
                           num_seqs, prefix_len, scale, (normalize_o == 5) ? 1 : 0);
    return;
  }
  const int d_qk     = (int)get_dim_size(q, 0);
  const int num_hq   = (int)get_dim_size(q, 1);
  const int q_b      = (int)get_dim_size(q, 2);
  const int blk_size = (int)get_dim_size(k_cache, 1);
  const int num_hkv  = (int)get_dim_size(k_cache, 2);
  const int num_blks = (int)get_dim_size(k_cache, 3);
  const int d_v      = (int)get_dim_size(out_o, 0);

  const int B = (num_seqs > 0) ? num_seqs : q_b;
  if (B < 1 || B > CASCADE_MAX_B || B > q_b) {
    return;
  }
  if (d_qk < 1 || d_qk > CASCADE_MAX_D || d_v < 1 || d_v > CASCADE_MAX_D) {
    return;
  }
  if (kv_is_int4 < 0 || kv_is_int4 > 2 || normalize_o < 0 || normalize_o > 3) {
    return;
  }
  if (num_hq <= 0 || num_hkv <= 0 || (num_hq % num_hkv) != 0 || blk_size <= 0 || num_blks <= 0) {
    return;
  }
  if ((int)get_dim_size(v_cache, 1) < blk_size ||
      (int)get_dim_size(v_cache, 2) < num_hkv ||
      (int)get_dim_size(v_cache, 3) < num_blks) {
    return;
  }
  if (kv_is_int4 == 2 && (d_qk != 256 || d_v != 256)) {
    return;
  }
  if (kv_is_int4 != 0) {
    if ((d_qk & 1) != 0 || (d_v & 1) != 0 ||
        (int)get_dim_size(k_cache, 0) < (d_qk >> 1) ||
        (int)get_dim_size(v_cache, 0) < (d_v >> 1) ||
        (int)get_dim_size(kv_scales, 0) < 2 ||
        (int)get_dim_size(kv_scales, 1) < blk_size ||
        (int)get_dim_size(kv_scales, 2) < num_hkv ||
        (int)get_dim_size(kv_scales, 3) < num_blks) {
      return;
    }
  } else {
    if ((int)get_dim_size(k_cache, 0) < d_qk || (int)get_dim_size(v_cache, 0) < d_v) {
      return;
    }
  }
  if ((int)get_dim_size(out_o, 1) < num_hq || (int)get_dim_size(out_o, 2) < B ||
      (int)get_dim_size(out_lse, 0) < num_hq || (int)get_dim_size(out_lse, 1) < B) {
    return;
  }

  const int has_ml = ((int)get_dim_size(out_ml, 0) >= 2 &&
                      (int)get_dim_size(out_ml, 1) >= num_hq &&
                      (int)get_dim_size(out_ml, 2) >= B)
                         ? 1
                         : 0;
  const int do_merge = (normalize_o >= 2) ? 1 : 0;
  const int do_norm  = (normalize_o == 1 || normalize_o == 3) ? 1 : 0;
  if (do_merge != 0 && has_ml == 0) {
    return;
  }

  const int5 begin  = get_index_space_offset();
  const int5 end    = begin + get_index_space_size();
  const int h_begin = s_i32_max(begin[0], 0);
  const int h_end   = s_i32_min(end[0], num_hq);
  if (h_begin >= h_end) {
    return;
  }

  const uint64 lid      = read_lane_id_4b_b();
  const int64 lid_i     = (int64)lid;
  const uint64 mod4     = lid & 3u;
  const uint64 div4     = lid >> 2u;
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const float64 zero_f    = (float64)0.0f;
  const float64 neg_inf_f = (float64)CASCADE_NEG_INF;

  #pragma clang loop unroll(disable)
  for (int h = h_begin; h < h_end; ++h) {
    const int dq_h = (int)get_dim_size(q, 0);
    const int dv_h = (int)get_dim_size(out_o, 0);

    // Preload ALL B pre-scaled queries (Q * scale) into VLM once and zero-initialize O_shared.
    #pragma clang loop unroll(disable)
    for (int b = 0; b < B; ++b) {
      const float128 qlo = cascade_load_bf16_eo(q, (int5){0, h, b, 0, 0}, s_i32_min(128, dq_h), lid_i, zero_f);
      g_q_vlm[b][0] = qlo.v1 * scale;
      g_q_vlm[b][1] = qlo.v2 * scale;
      if (dq_h > 128) {
        const float128 qhi =
            cascade_load_bf16_eo(q, (int5){128, h, b, 0, 0}, dq_h - 128, lid_i, zero_f);
        g_q_vlm[b][2] = qhi.v1 * scale;
        g_q_vlm[b][3] = qhi.v2 * scale;
      }
      g_o_vlm[b][0] = zero_f;
      g_o_vlm[b][1] = zero_f;
      if (dv_h > 128) {
        g_o_vlm[b][2] = zero_f;
        g_o_vlm[b][3] = zero_f;
      }
    }

    // Online softmax state for ALL B <= 16 sequences packed in DG0 (lanes 0..15).
    float64 m_vec = neg_inf_f;
    float64 l_vec = zero_f;

    const unsigned int gqa_u = get_dim_size(q, 1) / get_dim_size(k_cache, 2);
    const int h_kv           = (int)((unsigned int)h / gqa_u);
    const int bs_h           = (int)get_dim_size(k_cache, 1);

    // Single shared pass over paged prefix blocks: each KV token is loaded ONCE from HBM.
    #pragma clang loop unroll(disable)
    for (int blk_i = 0, tok_base = 0;
         tok_base < prefix_len && blk_i < (int)get_dim_size(block_table, 0);
         ++blk_i, tok_base += bs_h) {
      const int phys_blk = s_i32_ld_g(gen_addr((int5){blk_i, 0, 0, 0, 0}, block_table));
      if (phys_blk < 0 || phys_blk >= (int)get_dim_size(k_cache, 3)) {
        continue;
      }
      const int tok_cnt = s_i32_min(bs_h, prefix_len - tok_base);

      #pragma clang loop unroll(disable)
      for (int slot = 0; slot < tok_cnt; ++slot) {
        float128 klo, khi, vlo, vhi;
        if (kv_is_int4 == 2) {
          const float ks = s_f32_ld_g(gen_addr((int5){0, slot, h_kv, phys_blk, 0}, kv_scales));
          const float vs = s_f32_ld_g(gen_addr((int5){1, slot, h_kv, phys_blk, 0}, kv_scales));
          const float64 vks = (float64)ks;
          const float64 vvs = (float64)vs;
          const bfloat256 kbf = cascade_load_int4_swz256_bf(k_cache, (int5){0, slot, h_kv, phys_blk, 0});
          const bfloat256 vbf = cascade_load_int4_swz256_bf(v_cache, (int5){0, slot, h_kv, phys_blk, 0});
          const float128 ke0 = v_convert_bf16_to_f32_all_b(kbf.v1);
          const float128 ke1 = v_convert_bf16_to_f32_all_b(kbf.v2);
          const float128 ve0 = v_convert_bf16_to_f32_all_b(vbf.v1);
          const float128 ve1 = v_convert_bf16_to_f32_all_b(vbf.v2);
          klo = (float128){ke0.v1 * vks, ke0.v2 * vks};
          khi = (float128){ke1.v1 * vks, ke1.v2 * vks};
          vlo = (float128){ve0.v1 * vvs, ve0.v2 * vvs};
          vhi = (float128){ve1.v1 * vvs, ve1.v2 * vvs};
        } else if (kv_is_int4 == 1) {
          const float ks = s_f32_ld_g(gen_addr((int5){0, slot, h_kv, phys_blk, 0}, kv_scales));
          const float vs = s_f32_ld_g(gen_addr((int5){1, slot, h_kv, phys_blk, 0}, kv_scales));
          klo = cascade_load_int4_eo(k_cache, (int5){0, slot, h_kv, phys_blk, 0}, s_i32_min(128, dq_h), ks, lid_i, zero_f);
          khi = (dq_h > 128)
                    ? cascade_load_int4_eo(k_cache, (int5){64, slot, h_kv, phys_blk, 0}, dq_h - 128, ks, lid_i, zero_f)
                    : (float128){zero_f, zero_f};
          vlo = cascade_load_int4_eo(v_cache, (int5){0, slot, h_kv, phys_blk, 0}, s_i32_min(128, dv_h), vs, lid_i, zero_f);
          vhi = (dv_h > 128)
                    ? cascade_load_int4_eo(v_cache, (int5){64, slot, h_kv, phys_blk, 0}, dv_h - 128, vs, lid_i, zero_f)
                    : (float128){zero_f, zero_f};
        } else {
          klo = cascade_load_bf16_eo(k_cache, (int5){0, slot, h_kv, phys_blk, 0}, s_i32_min(128, dq_h), lid_i, zero_f);
          khi = (dq_h > 128)
                    ? cascade_load_bf16_eo(k_cache, (int5){128, slot, h_kv, phys_blk, 0}, dq_h - 128, lid_i, zero_f)
                    : (float128){zero_f, zero_f};
          vlo = cascade_load_bf16_eo(v_cache, (int5){0, slot, h_kv, phys_blk, 0}, s_i32_min(128, dv_h), lid_i, zero_f);
          vhi = (dv_h > 128)
                    ? cascade_load_bf16_eo(v_cache, (int5){128, slot, h_kv, phys_blk, 0}, dv_h - 128, lid_i, zero_f)
                    : (float128){zero_f, zero_f};
        }

        // Compute Q[b] . K_t for ALL B sequences in 4-query packed butterfly reductions.
        float64 s_vec = neg_inf_f;
        const int n_quads = (B + 3) >> 2;
        #pragma clang loop unroll(disable)
        for (int qb = 0; qb < n_quads; ++qb) {
          const int b0 = qb << 2;
          const int qv = s_i32_min(4, B - b0);
          float64 d0 = zero_f;
          float64 d1 = zero_f;
          float64 d2 = zero_f;
          float64 d3 = zero_f;

          #pragma clang loop unroll(disable)
          for (int m = 0; m < qv; ++m) {
            const int bm = b0 + m;
            float64 acc = v_f32_mac_b(g_q_vlm[bm][1], klo.v2, g_q_vlm[bm][0] * klo.v1, 0);
            if (dq_h > 128) {
              acc = v_f32_mac_b(g_q_vlm[bm][2], khi.v1, acc, 0);
              acc = v_f32_mac_b(g_q_vlm[bm][3], khi.v2, acc, 0);
            }
            if (m == 0) {
              d0 = acc;
            } else if (m == 1) {
              d1 = acc;
            } else if (m == 2) {
              d2 = acc;
            } else {
              d3 = acc;
            }
          }

          const float64 o4     = cascade_reduce4_f32(d0, d1, d2, d3, m_xor4, m_xor2, m_xor1);
          const float64 o4_lin = cascade_pack4_mod4(o4, mod4);
          s_vec = v_f32_sel_eq_u32_b(div4, (unsigned int)qb, o4_lin, s_vec);
        }

        // Simultaneous online softmax update for ALL B <= 16 queries with ONE exp() call.
        const float64 m_new  = v_f32_sel_grt_f32_b(l_vec, zero_f, v_f32_max_b(m_vec, s_vec), s_vec);
        const float64 dm     = m_vec - m_new;
        const float64 ds     = s_vec - m_new;
        const float64 exp_in = v_f32_mov_dual_group_all_b(
            ds, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), dm);
        const float64 exp_out = tpc_exp_f32_safe(exp_in);

        const float64 alpha_dg0 = v_f32_sel_grt_f32_b(l_vec, zero_f, exp_out, zero_f);
        const float64 p_dg0     = v_f32_mov_dual_group_all_b(
            exp_out, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), zero_f);
        const float64 alpha_rep = v_f32_mov_dual_group_all_b(
            alpha_dg0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);

        l_vec = v_f32_mac_b(alpha_dg0, l_vec, p_dg0, 0);
        m_vec = m_new;

        // Rescale & accumulate V_t across all B sequences (reusing vlo/vhi in VRF).
        #pragma clang loop unroll(disable)
        for (int b = 0; b < B; ++b) {
          const float64 ab = cascade_bcast_dg_lane(alpha_rep, b, grp_bit);
          const float64 pb = cascade_bcast_dg_lane(p_dg0, b, grp_bit);
          g_o_vlm[b][0] = v_f32_mac_b(pb, vlo.v1, g_o_vlm[b][0] * ab, 0);
          g_o_vlm[b][1] = v_f32_mac_b(pb, vlo.v2, g_o_vlm[b][1] * ab, 0);
          if (dv_h > 128) {
            g_o_vlm[b][2] = v_f32_mac_b(pb, vhi.v1, g_o_vlm[b][2] * ab, 0);
            g_o_vlm[b][3] = v_f32_mac_b(pb, vhi.v2, g_o_vlm[b][3] * ab, 0);
          }
        }
      }
    }

    const float64 m_fin_v = v_f32_sel_grt_f32_b(l_vec, zero_f, m_vec, neg_inf_f);
    const float64 m_rep   = v_f32_mov_dual_group_all_b(m_fin_v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);
    const float64 l_rep   = v_f32_mov_dual_group_all_b(l_vec,   0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);
    const uint64 zip_base = 0x80u | grp_bit | ((lid & 7u) >> 1u);
    const uchar256 zip_a  = (uchar256)(zip_base * 0x01010101u);
    const uchar256 zip_b  = (uchar256)((zip_base | 4u) * 0x01010101u);
    const uint64 is_odd   = lid & 1u;

    // Epilogue: zip even/odd -> linear FP32, optionally merge in-place with suffix `(out_o, out_ml)`.
    #pragma clang loop unroll(disable)
    for (int b = 0; b < B; ++b) {
      const int dv = (int)get_dim_size(out_o, 0);

      float64 mb  = cascade_bcast_dg_lane(m_rep, b, grp_bit);
      float64 lb  = cascade_bcast_dg_lane(l_rep, b, grp_bit);
      float64 vap = (float64)1.0f;
      float64 vas = zero_f;

      if (do_merge != 0) {
        const float ms_s = s_f32_ld_g(gen_addr((int5){0, h, b, 0, 0}, out_ml));
        const float ls_s = s_f32_ld_g(gen_addr((int5){1, h, b, 0, 0}, out_ml));
        const float64 ms = (float64)ms_s;
        const float64 ls = (float64)ls_s;
        const uint64 hp   = v_u32_sel_grt_f32_b(lb, zero_f, 1u, 0u);
        const uint64 hs   = v_u32_sel_grt_f32_b(ls, zero_f, 1u, 0u);
        const uint64 both = hp & hs;
        const float64 mx  = v_f32_max_b(mb, ms);
        const float64 d_in = v_f32_mov_dual_group_all_b(
            v_f32_sel_eq_u32_b(both, 1u, ms - mx, zero_f), 0xFFFFFFFFu,
            0, 0, 0, 0, MkWrA(0, 3, 0, 0),
            v_f32_sel_eq_u32_b(both, 1u, mb - mx, zero_f));
        const float64 e_both = tpc_exp_f32_safe(d_in);
        const float64 ep = v_f32_mov_dual_group_all_b(e_both, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), zero_f);
        const float64 es = v_f32_mov_dual_group_all_b(e_both, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), zero_f);
        vap = v_f32_sel_eq_u32_b(both, 1u, ep, v_f32_sel_eq_u32_b(hp, 1u, (float64)1.0f, zero_f));
        vas = v_f32_sel_eq_u32_b(both, 1u, es, v_f32_sel_eq_u32_b(hs, 1u, (float64)1.0f, zero_f));
        mb  = v_f32_sel_eq_u32_b(both, 1u, mx,
                                 v_f32_sel_eq_u32_b(hp, 1u, mb,
                                                    v_f32_sel_eq_u32_b(hs, 1u, ms, neg_inf_f)));
        lb  = v_f32_mac_b(vas, ls, lb * vap, 0);
      }

      const float64 rb = (do_norm != 0) ? tpc_rcp_nonneg_f32(lb) : (float64)1.0f;
      const int n_pairs = (dv > 128) ? 2 : 1;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < n_pairs; ++p) {
        const int base_c = p << 7;
        const int p_len  = s_i32_min(128, dv - base_c);
        const float128 lin = cascade_zip_even_odd(
            g_o_vlm[b][p << 1], g_o_vlm[b][(p << 1) + 1], zip_a, zip_b, is_odd);
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 2; ++s) {
          const int off = s << 6;
          if (p_len > off) {
            cascade_merge_store_chunk(out_o, base_c + off, h, b, s_i32_min(64, p_len - off),
                                      (s == 0) ? lin.v1 : lin.v2, vap, vas, rb, do_merge);
          }
        }
      }

      const float64 lse_b = v_f32_sel_grt_f32_b(lb, zero_f, mb + cascade_log_pos_f32(lb), neg_inf_f);
      v_f32_st_tnsr_partial((int5){h, b, 0, 0, 0}, out_lse, lse_b, (char)0, 0, 0);

      if (has_ml != 0) {
        const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, mb, lb);
        v_f32_st_tnsr_partial((int5){0, h, b, 0, 0}, out_ml, ml, (char)1, 0, 0);
      }
    }
  }
}
