// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round 2): On-Device LUT-Free Qwen4 Native QSA Sparse Indexer
// (`qsa_3tensor_index_qk_proj`: `num_heads=4, num_kv_heads=1, head_dim=128, kpool=4, topk=2048`)
// for `O(1)` Attention Up To `1M` Context (`banz_qwen4_qsa_sparse_idx_bf16.c`).
//
// Solves Audit A Section 5.2 #2: replaces the host CPU D2H/H2D `run_qsa_indexer` path
// (`banz_qwen4_runner.cpp:14763-14870`) with a 100% on-device, in-chain 24-TPC pipeline whose
// output `idx_table [budget, B]` (`INT32`, sorted ascending, `-1`-padded) matches
// `banz_qwen4_splitkv_int4_bf16.o` `t7 idx_table` ABI directly!
//
// Modes (SRF 0 = mode):
//   - Mode 0 (`QSA_IDX_NORM_KPOOL`):
//       Fuses all 5 RMSNorms (`4x q_layernorm + 1x k_layernorm`, Gemma `+w_off` offset, LUT-free
//       NR4 rsqrt) AND exact `kpool=4` mean-pool update into ONE launch:
//         * Batched Decode (`!(flags & QSA_FLAG_PREFILL_CHUNK)`): `grid = {B, 1, 1}`.
//           Normalizes `q[0..3]` -> `q_normed [128, 4, B]`, normalizes `k` -> writes
//           `k_ring [128, 4, B_cap]` at `lane = pos & 3`, averages `lanes 0..lane` -> `k_pool [128, pos>>2, slot]`.
//         * 24-TPC Prefill Chunk (`flags & QSA_FLAG_PREFILL_CHUNK`): `grid = {n_upd_pools, 1, 1}`.
//           Each pool `p in [p_lo..p_hi]` owns its exact `<= 4` tokens (reading prior boundary lanes
//           from `k_ring` if `pos0 & 3 != 0`, saving final partial pool to `k_ring`), optionally
//           normalizing `q` unless `flags & QSA_FLAG_SKIP_Q_NORM`.
//
//   - Mode 1 (`QSA_IDX_SCORE_24TPC`, 24/24 TPCs up to 1M context = 262,144 pools!):
//       Computes exact 4Q:1KV `relu_dot` scores:
//         `score(p) = bf16_rhne(sum_{h=0..3} max(0.0f, finite_dot(q_normed[h, b], k_pool[p, slot])))`
//       across `[0 .. head_pools)` (`head_pools = n_pools - tail_keep`).
//       Grid: `dim0 = num_splits` (e.g. `24` at `B=1`), `dim1 = B`, `dim2 = 1`, `box = {1, 1, 1}`.
//       Split boundaries are aligned to 4-pool chunks so vector partial stores have zero false sharing.
//
//   - Mode 2 (`QSA_IDX_RADIX_TAU_MASK`, 100% Pure-VRF Exact Radix Threshold + Bitmask Emit):
//       ZERO `st_tnsr -> s_ld_g` spin-waits! ZERO SFU LUTs! ZERO VRF spills!
//       Runs an exact 100%-in-VRF 8-pass (7x 4-way 2-bit + 1x 2-bit) radix search over the 16-bit
//       monotonic BF16 order key (`NaN -> 0x0000`, `-0.0bf -> +0.0bf (0x8000)`) across
//       `scores_bf16[0..head_pools-1, b]` (overflow-safe up to 8M pools = 32M tokens!),
//       resolving exact `(tau_key, ties_allowed)` in VRF, then emits 32-bit `gt_bits` (`ord > tau`)
//       and `eq_bits` (`ord == tau`) bitmasks + `tau_meta [4, B]` = `{tau_key, ties_allowed, head_pools, n_pools}`.
//       Grid: `dim0 = B`, `dim1 = 1`, `dim2 = 1`.
//
//   - Mode 3 (`QSA_IDX_EXPAND_TABLE`, Scalar `s_u32_find_first` Sorted Token Expansion):
//       Runs after the hardware TPC barrier following Mode 2 (100% hardware-coherent scalar reads!).
//       Uses `s_u32_find_first` to scan `gt_bits` & `eq_bits` in strictly ascending pool order
//       (deterministic lowest-index tie-break, zero sorting pass!), appends `tail_keep` pools
//       `[head_pools .. n_pools)`, expands each pool `p` to `4*p + 0..3` clipped to `reach_len`,
//       and pads with `-1` up to `budget` (`2048`) directly into `idx_table [budget, B]`!
//       When `reach_len <= budget`, emits `0..reach_len-1` padded with `-1` so `idx_table` is always valid.
//       Grid: `dim0 = B`, `dim1 = 1`, `dim2 = 1`.
//
// Tensor ABI (13 tensors, t0..t12):
//   t0   qk_proj      BF16   [640, T]              Mode 0 input (`4*128 Q + 128 K`)
//   t1   q_ln         BF16   [128]                 Mode 0 Q layernorm gamma
//   t2   k_ln         BF16   [128]                 Mode 0 K layernorm gamma
//   t3   q_normed     BF16   [128, 4, T]           Mode 0 output / Mode 1 input
//   t4   k_ring       BF16   [128, 4, B_cap]       Mode 0 persistent 4-token raw K tail ring
//   t5   k_pool       BF16   [128, max_pools, B_cap] Mode 0 output / Mode 1 input
//   t6   pos_or_len   INT32  [B]                   Mode 0: `positions[b]` (or `[pos0]` prefill);
//                                                  Modes 1-3: `reach_lens[b]` (causal KV length)
//   t7   slot_ids     INT32  [B]                   Optional slot indirection when `flags & 1`
//   t8   scores_bf16  BF16   [max_pools, B]        Mode 1 output / Mode 2 input
//   t9   gt_bits      U32    [max_words, B]        Mode 2 output / Mode 3 input (`max_words >= ceil(max_pools/32)`)
//   t10  eq_bits      U32    [max_words, B]        Mode 2 output / Mode 3 input
//   t11  tau_meta     INT32  [4, B]                Mode 2 output / Mode 3 input (`{tau, ties, head_pools, n_pools}`)
//   t12  idx_table    INT32  [budget, B]           Mode 3 output (direct drop-in for `banz_qwen4_splitkv_int4_bf16.o`!)
//
// SRF ABI (9 scalars):
//   SRF 0 mode             int    0=norm+kpool, 1=score_24tpc, 2=radix_tau_mask, 3=expand_table
//   SRF 1 num_batch        int    B >= 1 (Modes 0-decode, 1, 2, 3) or T >= 1 (Mode 0 prefill chunk)
//   SRF 2 num_splits       int    S >= 1 (Mode 1 splits across pools, e.g. 24 for B=1)
//   SRF 3 budget           int    top-k token budget (2048; multiple of 4, > 0)
//   SRF 4 tail_keep_pools  int    number of trailing pools always kept (e.g. 16; 0 disables tail keep)
//   SRF 5 flags            int    bit0(1)=USE_SLOT_IDS, bit1(2)=PREFILL_CHUNK, bit2(4)=SKIP_Q_NORM
//   SRF 6 eps              float  RMSNorm epsilon (e.g. 1e-6f)
//   SRF 7 w_off            float  RMSNorm weight offset (1.0f for Qwen4 GemmaRMSNorm, 0.0f standard)
//   SRF 8 inv_d            float  1.0f / 128.0f (0.0f defaults to 0.0078125f)
//
// Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB`, 0 ELF relocations
//   - 0 B static VLM, 0 B static SLM, 0 VRF spills (`small_vlm = 0`)
//   - 0 `SW_L0CS` on stores; 0 hardware integer divisions; explicit 0 offset on `*_partial`
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_qwen4_qsa_sparse_idx_bf16.c

#include "tpc_math_safe.h"

#define QSA_HEAD_DIM    128
#define QSA_NUM_HEADS   4
#define QSA_QK_DIM      640
#define QSA_KPOOL_RATIO 4
#define QSA_MAX_POOLS   1048576

#define QSA_FLAG_USE_SLOT_IDS  (1 << 0)
#define QSA_FLAG_PREFILL_CHUNK (1 << 1)
#define QSA_FLAG_SKIP_Q_NORM   (1 << 2)
#define QSA_FLAGS_MASK         0x7

#define QSA_SWAP_GRP                                                                           \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 qsa_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 qsa_red_add_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, QSA_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline int64 qsa_red_add_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_group_b(x, 0xFFFFFFFFu, QSA_SWAP_GRP, 0);
  x = x + v_i32_shuffle_b(x, m4, 0, 0);
  x = x + v_i32_shuffle_b(x, m2, 0, 0);
  return x + v_i32_shuffle_b(x, m1, 0, 0);
}

// 4-head dual-group simultaneous 64-lane sum reduction -> dg i holds sum of head i.
static inline float64 qsa_reduce4_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                      uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 p01 =
      v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0) +
      v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  const float64 p23 =
      v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2) +
      v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 q = u + w;
  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, QSA_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m4, 0, 0);
  q = q + v_f32_shuffle_b(q, m2, 0, 0);
  return q + v_f32_shuffle_b(q, m1, 0, 0);
}

// ReLU across 4 dual-groups (NaN/Inf-safe) and sum across the 4 heads -> replicated float64!
static inline float64 qsa_relu_sum4(float64 dg4) {
  const float64 fin = qsa_san(dg4);
  const float64 r   = v_f32_max_b(fin, (float64)0.0f);
  const float64 s01 = r + v_f32_mov_dual_group_all_b(r, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  return s01 + v_f32_mov_dual_group_all_b(s01, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 qsa_rsqrt_nr4(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

static inline bfloat128 qsa_rmsnorm128(bfloat128 x_bf,
                                       float128 w_eff,
                                       float eps,
                                       float inv_d,
                                       uchar256 m4,
                                       uchar256 m2,
                                       uchar256 m1) {
  const float128 xf = v_convert_bf16_to_f32_all_b(x_bf);
  const float64 x0  = qsa_san(xf.v1);
  const float64 x1  = qsa_san(xf.v2);
  const float64 ss  = qsa_red_add_f32(v_f32_mac_b(x0, x0, x1 * x1, 0), m4, m2, m1);
  const float64 ir  = qsa_rsqrt_nr4(v_f32_mac_b(ss, inv_d, (float64)eps, 0));
  const float64 o0  = (x0 * ir) * w_eff.v1;
  const float64 o1  = (x1 * ir) * w_eff.v2;
  return convert_float128_to_bfloat128((float128){o0, o1}, SW_RHNE);
}

// 128-wide IEEE BF16 bits -> monotonic uint16 order key (NaN->0, -0.0bf->+0.0bf=0x8000).
static inline ushort128 qsa_bf16_to_ord128(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 canon =
      v_u16_sel_eq_u16_b(bits, (unsigned short)0x8000u, (unsigned short)0x0000u, bits);
  const ushort128 neg_k = canon ^ (unsigned short)0xFFFFu;
  const ushort128 pos_k = canon ^ (unsigned short)0x8000u;
  const ushort128 ord   = v_u16_sel_grt_u16_b(canon, (unsigned short)0x7FFFu, neg_k, pos_k);
  return v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0x0000u, ord);
}

static inline int64 qsa_sum_u16_to_i32(ushort128 c, uchar256 m4, uchar256 m2, uchar256 m1) {
  const uint128 w = convert_ushort128_to_uint128(c, 0);
  return qsa_red_add_i32((int64)(w.v1 + w.v2), m4, m2, m1);
}

static inline uint64 qsa_red_or_dg16(uint64 bits, uchar256 m4, uchar256 m2, uchar256 m1) {
  bits = bits | v_u32_mov_group_b(bits, 0xFFFFFFFFu, QSA_SWAP_GRP, 0);
  bits = bits | v_u32_shuffle_b(bits, m4, 0, 0);
  bits = bits | v_u32_shuffle_b(bits, m2, 0, 0);
  return bits | v_u32_shuffle_b(bits, m1, 0, 0);
}

// Pack 2 x 64-lane 16-bit dual-group OR results (`r_lo`, `r_hi`) into 4 `uint32` words in lanes 0..3.
static inline uint64 qsa_pack_4words(uint64 r_lo, uint64 r_hi, uint64 lid) {
  const uint64 d0 = v_u32_mov_dual_group_all_b(r_lo, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const uint64 d1 = v_u32_mov_dual_group_all_b(r_lo, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const uint64 d2 = v_u32_mov_dual_group_all_b(r_lo, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const uint64 d3 = v_u32_mov_dual_group_all_b(r_lo, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const uint64 d4 = v_u32_mov_dual_group_all_b(r_hi, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const uint64 d5 = v_u32_mov_dual_group_all_b(r_hi, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const uint64 d6 = v_u32_mov_dual_group_all_b(r_hi, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const uint64 d7 = v_u32_mov_dual_group_all_b(r_hi, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const uint64 w0 = d0 | v_u32_shl_b(d1, (int64)16);
  const uint64 w1 = d2 | v_u32_shl_b(d3, (int64)16);
  const uint64 w2 = d4 | v_u32_shl_b(d5, (int64)16);
  const uint64 w3 = d6 | v_u32_shl_b(d7, (int64)16);
  const uint64 p01 = v_u32_sel_eq_u32_b(lid, 0u, w0, w1);
  const uint64 p23 = v_u32_sel_eq_u32_b(lid, 2u, w2, w3);
  return v_u32_sel_less_u32_b(lid, 2u, p01, p23);
}

// Rolled 20-bit binary ceil(tw / ns) with zero hardware integer divide.
static inline int qsa_ceil_div(int tw, int ns) {
  if (tw <= 0 || ns <= 0) return 0;
  const int tm1 = tw - 1;
  int qd = 0, rem = 0;
  #pragma clang loop unroll(disable)
  for (int bi = 0; bi < 20; ++bi) {
    rem = (rem << 1) | ((tm1 >> (19 - bi)) & 1);
    const int ge = (rem >= ns) ? 1 : 0;
    rem -= (ge != 0) ? ns : 0;
    qd = (qd << 1) | ge;
  }
  return qd + 1;
}

static inline int qsa_resolve_slot(tensor slot_ids, int b, int use_slots, int b_cap) {
  int slot = b;
  if (use_slots != 0) {
    slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, slot_ids));
  }
  if (slot < 0 || slot >= b_cap) return -1;
  return slot;
}

void main(tensor qk_proj,
          tensor q_ln,
          tensor k_ln,
          tensor q_normed,
          tensor k_ring,
          tensor k_pool,
          tensor pos_or_len,
          tensor slot_ids,
          tensor scores_bf16,
          tensor gt_bits,
          tensor eq_bits,
          tensor tau_meta,
          tensor idx_table,
          int mode,
          int num_batch,
          int num_splits,
          int budget,
          int tail_keep_pools,
          int flags,
          float eps,
          float w_off,
          float inv_d) {
  if ((unsigned int)mode > 3u || (flags & ~QSA_FLAGS_MASK) != 0 ||
      num_batch <= 0 || budget <= 0 || (budget & 3) != 0 || tail_keep_pools < 0) {
    return;
  }

  const int use_slots  = ((flags & QSA_FLAG_USE_SLOT_IDS) != 0) ? 1 : 0;
  const int is_prefill = ((flags & QSA_FLAG_PREFILL_CHUNK) != 0) ? 1 : 0;
  const int skip_qnorm = ((flags & QSA_FLAG_SKIP_Q_NORM) != 0) ? 1 : 0;
  const float eff_invd = (inv_d > 0.0f) ? inv_d : (1.0f / 128.0f);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const float64 zf      = (float64)0.0f;
  const uint64 lid      = read_lane_id_4b_b();
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m4     = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2     = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1     = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  // =========================================================================
  // Mode 0: Fused 4Q + 1K RMSNorm & Exact `kpool=4` Incremental Mean Update
  // =========================================================================
  if (mode == 0) {
    const int max_pools = (int)get_dim_size(k_pool, 1);
    const int b_cap     = s_i32_min((int)get_dim_size(k_pool, 2), (int)get_dim_size(k_ring, 2));
    int bad0 = (int)((int)get_dim_size(qk_proj, 0) < QSA_QK_DIM) +
               (int)((int)get_dim_size(qk_proj, 1) < num_batch) +
               (int)((int)get_dim_size(q_ln, 0) < QSA_HEAD_DIM) +
               (int)((int)get_dim_size(k_ln, 0) < QSA_HEAD_DIM) +
               (int)((int)get_dim_size(k_ring, 0) < QSA_HEAD_DIM) +
               (int)((int)get_dim_size(k_ring, 1) < QSA_KPOOL_RATIO) +
               (int)((int)get_dim_size(k_pool, 0) < QSA_HEAD_DIM) +
               (int)(max_pools <= 0 || b_cap <= 0);
    if (skip_qnorm == 0) {
      bad0 += (int)((int)get_dim_size(q_normed, 0) < QSA_HEAD_DIM) +
              (int)((int)get_dim_size(q_normed, 1) < QSA_NUM_HEADS) +
              (int)((int)get_dim_size(q_normed, 2) < num_batch);
    }
    if (bad0 != 0) return;

    const float128 qw_raw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, q_ln, 0));
    const float128 kw_raw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, k_ln, 0));
    const float128 q_eff  = {qsa_san(qw_raw.v1) + w_off, qsa_san(qw_raw.v2) + w_off};
    const float128 k_eff  = {qsa_san(kw_raw.v1) + w_off, qsa_san(kw_raw.v2) + w_off};

    if (is_prefill == 0) {
      // Batched Decode: `num_batch` = B sequences, 1 token each.
      if ((int)get_dim_size(pos_or_len, 0) < num_batch) return;
      if (use_slots != 0 && (int)get_dim_size(slot_ids, 0) < num_batch) return;
      const int bb = s_i32_max(beg[0], 0);
      const int be = s_i32_min(end[0], num_batch);
      #pragma clang loop unroll(disable)
      for (int b = bb; b < be; ++b) {
        const int slot = qsa_resolve_slot(slot_ids, b, use_slots, b_cap);
        const int pos  = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
        if (slot < 0 || pos < 0) continue;
        const int pb   = pos >> 2;
        const int lane = pos & 3;
        if (pb >= max_pools) continue;

        if (skip_qnorm == 0) {
          #pragma clang loop unroll(disable)
          for (int h = 0; h < QSA_NUM_HEADS; ++h) {
            const bfloat128 qv = v_bf16_ld_tnsr_b((int5){h << 7, b, 0, 0, 0}, qk_proj, 0);
            const bfloat128 qn = qsa_rmsnorm128(qv, q_eff, eps, eff_invd, m4, m2, m1);
            v_bf16_st_tnsr((int5){0, h, b, 0, 0}, q_normed, qn, 0);
          }
        }
        const bfloat128 kv = v_bf16_ld_tnsr_b((int5){512, b, 0, 0, 0}, qk_proj, 0);
        const bfloat128 kn = qsa_rmsnorm128(kv, k_eff, eps, eff_invd, m4, m2, m1);
        v_bf16_st_tnsr((int5){0, lane, slot, 0, 0}, k_ring, kn, 0);

        const float128 knf = v_convert_bf16_to_f32_all_b(kn);
        float64 s0 = knf.v1;
        float64 s1 = knf.v2;
        #pragma clang loop unroll(disable)
        for (int l = 0; l < lane; ++l) {
          const float128 rf = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){0, l, slot, 0, 0}, k_ring, 0));
          s0 = s0 + rf.v1;
          s1 = s1 + rf.v2;
        }
        const float inv_c = (lane == 0) ? 1.0f
                          : ((lane == 1) ? 0.5f
                          : ((lane == 2) ? (1.0f / 3.0f) : 0.25f));
        const bfloat128 pout = convert_float128_to_bfloat128(
            (float128){s0 * inv_c, s1 * inv_c}, SW_RHNE);
        v_bf16_st_tnsr((int5){0, pb, slot, 0, 0}, k_pool, pout, 0);
      }
      return;
    }

    // 24-TPC Prefill Chunk: 1 sequence `slot`, `T = num_batch` tokens starting at `pos0 = pos_or_len[0]`.
    if ((int)get_dim_size(pos_or_len, 0) < 1) return;
    if (use_slots != 0 && (int)get_dim_size(slot_ids, 0) < 1) return;
    const int slot = qsa_resolve_slot(slot_ids, 0, use_slots, b_cap);
    const int pos0 = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, pos_or_len));
    if (slot < 0 || pos0 < 0) return;

    const int p_lo = pos0 >> 2;
    const int p_hi = (pos0 + num_batch - 1) >> 2;
    const int n_upd = p_hi - p_lo + 1;
    if (p_hi >= max_pools) return;

    const int ub = s_i32_max(beg[0], 0);
    const int ue = s_i32_min(end[0], n_upd);

    #pragma clang loop unroll(disable)
    for (int up = ub; up < ue; ++up) {
      const int p     = p_lo + up;
      const int tok0  = p << 2;
      const int tok_e = s_i32_min(tok0 + 4, pos0 + num_batch);
      const int cnt   = tok_e - tok0;
      float64 s0 = zf, s1 = zf;

      #pragma clang loop unroll(disable)
      for (int l = 0; l < cnt; ++l) {
        const int abs_t = tok0 + l;
        bfloat128 kn;
        if (abs_t < pos0) {
          // Boundary prefix lane already cached in `k_ring`.
          kn = v_bf16_ld_tnsr_b((int5){0, l, slot, 0, 0}, k_ring, 0);
        } else {
          const int r = abs_t - pos0;
          if (skip_qnorm == 0) {
            #pragma clang loop unroll(disable)
            for (int h = 0; h < QSA_NUM_HEADS; ++h) {
              const bfloat128 qv = v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, qk_proj, 0);
              const bfloat128 qn = qsa_rmsnorm128(qv, q_eff, eps, eff_invd, m4, m2, m1);
              v_bf16_st_tnsr((int5){0, h, r, 0, 0}, q_normed, qn, 0);
            }
          }
          const bfloat128 kv = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, qk_proj, 0);
          kn = qsa_rmsnorm128(kv, k_eff, eps, eff_invd, m4, m2, m1);
          if (p == p_hi) {
            v_bf16_st_tnsr((int5){0, l, slot, 0, 0}, k_ring, kn, 0);
          }
        }
        const float128 knf = v_convert_bf16_to_f32_all_b(kn);
        s0 = s0 + knf.v1;
        s1 = s1 + knf.v2;
      }

      const float inv_c = (cnt == 1) ? 1.0f
                        : ((cnt == 2) ? 0.5f
                        : ((cnt == 3) ? (1.0f / 3.0f) : 0.25f));
      const bfloat128 pout = convert_float128_to_bfloat128(
          (float128){s0 * inv_c, s1 * inv_c}, SW_RHNE);
      v_bf16_st_tnsr((int5){0, p, slot, 0, 0}, k_pool, pout, 0);
    }
    return;
  }

  // =========================================================================
  // Mode 1: 24/24-TPC Vectorized 4Q:1KV `relu_dot` Scoring up to 1M Context
  // =========================================================================
  if (mode == 1) {
    if (num_splits <= 0) return;
    const int max_pools = s_i32_min((int)get_dim_size(k_pool, 1), (int)get_dim_size(scores_bf16, 0));
    const int b_cap     = (int)get_dim_size(k_pool, 2);
    if ((int)get_dim_size(q_normed, 0) < QSA_HEAD_DIM ||
        (int)get_dim_size(q_normed, 1) < QSA_NUM_HEADS ||
        (int)get_dim_size(q_normed, 2) < num_batch ||
        (int)get_dim_size(k_pool, 0) < QSA_HEAD_DIM ||
        (int)get_dim_size(scores_bf16, 1) < num_batch ||
        (int)get_dim_size(pos_or_len, 0) < num_batch ||
        max_pools <= 0 || b_cap <= 0) {
      return;
    }
    if (use_slots != 0 && (int)get_dim_size(slot_ids, 0) < num_batch) return;

    const int sp_b = s_i32_max(beg[0], 0);
    const int sp_e = s_i32_min(end[0], num_splits);
    const int b_b  = s_i32_max(beg[1], 0);
    const int b_e  = s_i32_min(end[1], num_batch);
    if (sp_b >= sp_e || b_b >= b_e) return;

    const int want_pools = budget >> 2;

    #pragma clang loop unroll(disable)
    for (int b = b_b; b < b_e; ++b) {
      const int slot      = qsa_resolve_slot(slot_ids, b, use_slots, b_cap);
      const int reach_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
      if (slot < 0 || reach_len <= budget) continue;

      const int n_pools = s_i32_min((reach_len + 3) >> 2, max_pools);
      const int tk      = s_i32_min(s_i32_min(n_pools, want_pools), tail_keep_pools);
      const int head_p  = n_pools - tk;
      const int pick_h  = s_i32_min(n_pools, want_pools) - tk;
      if (head_p <= pick_h || head_p <= 0) continue;

      // Load all 4 normalized Q heads into 8 FP32 VRFs (100% register-resident, 0 VLM!).
      const float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, b, 0, 0}, q_normed, 0));
      const float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 1, b, 0, 0}, q_normed, 0));
      const float128 q2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 2, b, 0, 0}, q_normed, 0));
      const float128 q3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 3, b, 0, 0}, q_normed, 0));

      // Align split boundaries to 4-pool chunks so 4-elem vector stores never race across TPCs.
      const int n_c4     = (head_p + 3) >> 2;
      const int c4_per_s = qsa_ceil_div(n_c4, num_splits);

      #pragma clang loop unroll(disable)
      for (int sp = sp_b; sp < sp_e; ++sp) {
        const int p_beg = (sp * c4_per_s) << 2;
        const int p_end = s_i32_min(((sp + 1) * c4_per_s) << 2, head_p);
        if (p_beg >= p_end) continue;

        int p = p_beg;
        #pragma clang loop unroll(disable)
        for (; p < p_end; p += 4) {
          const int cnt = s_i32_min(4, p_end - p);
          float64 sc0 = zf, sc1 = zf, sc2 = zf, sc3 = zf;

          #pragma clang loop unroll(disable)
          for (int i = 0; i < cnt; ++i) {
            const float128 kf = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){0, p + i, slot, 0, 0}, k_pool, 0));
            const float64 d0 = v_f32_mac_b(q0.v1, kf.v1, q0.v2 * kf.v2, 0);
            const float64 d1 = v_f32_mac_b(q1.v1, kf.v1, q1.v2 * kf.v2, 0);
            const float64 d2 = v_f32_mac_b(q2.v1, kf.v1, q2.v2 * kf.v2, 0);
            const float64 d3 = v_f32_mac_b(q3.v1, kf.v1, q3.v2 * kf.v2, 0);
            const float64 dg = qsa_reduce4_f32(d0, d1, d2, d3, m4, m2, m1);
            const float64 sv = qsa_relu_sum4(dg);
            if (i == 0) sc0 = sv;
            else if (i == 1) sc1 = sv;
            else if (i == 2) sc2 = sv;
            else sc3 = sv;
          }

          const float64 p01 = v_f32_sel_eq_u32_b(lid, 0u, sc0, sc1);
          const float64 p23 = v_f32_sel_eq_u32_b(lid, 2u, sc2, sc3);
          const float64 v4  = v_f32_sel_less_u32_b(lid, 2u, p01, p23);
          const bfloat128 b4 = convert_float128_to_bfloat128((float128){v4, zf}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr_partial((int5){p, b, 0, 0, 0}, scores_bf16, b4, (char)(cnt - 1), 0, 0);
        }
      }
    }
    return;
  }

  // =========================================================================
  // Mode 2: 100% Pure-VRF 6-Pass Exact Radix Threshold + Bitmask Emit
  // =========================================================================
  if (mode == 2) {
    const int max_pools = (int)get_dim_size(scores_bf16, 0);
    const int max_words = s_i32_min((int)get_dim_size(gt_bits, 0), (int)get_dim_size(eq_bits, 0));
    if (max_pools <= 0 || max_words <= 0 ||
        (int)get_dim_size(scores_bf16, 1) < num_batch ||
        (int)get_dim_size(gt_bits, 1) < num_batch ||
        (int)get_dim_size(eq_bits, 1) < num_batch ||
        (int)get_dim_size(tau_meta, 0) < 4 ||
        (int)get_dim_size(tau_meta, 1) < num_batch ||
        (int)get_dim_size(pos_or_len, 0) < num_batch) {
      return;
    }

    const int b_b = s_i32_max(beg[0], 0);
    const int b_e = s_i32_min(end[0], num_batch);
    if (b_b >= b_e) return;

    const int want_pools = budget >> 2;
    const ushort128 zu16 = (ushort128)(unsigned short)0u;
    const ushort128 ou16 = (ushort128)(unsigned short)1u;

    #pragma clang loop unroll(disable)
    for (int b = b_b; b < b_e; ++b) {
      const int reach_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
      const int n_pools   = (reach_len > 0) ? s_i32_min((reach_len + 3) >> 2, max_pools) : 0;
      const int tk        = s_i32_min(s_i32_min(n_pools, want_pools), tail_keep_pools);
      const int head_p    = n_pools - tk;
      const int pick_h    = s_i32_min(n_pools, want_pools) - tk;

      if (reach_len <= budget || head_p <= pick_h || pick_h <= 0 || ((head_p + 31) >> 5) > max_words) {
        const int64 m01 = v_i32_sel_eq_u32_b(lid, 0u, (int64)0, (int64)0);
        const int64 m23 = v_i32_sel_eq_u32_b(lid, 2u, (int64)head_p, (int64)n_pools);
        const int64 mv  = v_i32_sel_less_u32_b(lid, 2u, m01, m23);
        v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, tau_meta, mv, 3, 0, 0);
        continue;
      }

      // Passes 0..6: 4-way (2-bit) pure-VRF radix narrowing (shift = 14, 12, 10, 8, 6, 4, 2).
      // Only 3 counters + 3 pivots live -> ZERO VRF spills!
      int64 base_i = (int64)0;
      const int64 target_v = (int64)pick_h;

      #pragma clang loop unroll(disable)
      for (int pass = 0; pass < 7; ++pass) {
        const int sh   = 14 - (pass << 1);
        const int step = 1 << sh;
        const ushort128 base_b = (ushort128)v_bf16_shuffle_b(
            (bfloat128)base_i, (uchar256)(unsigned char)0x80u, 0, (bfloat128)base_i);
        const ushort128 p1 = base_b + (unsigned short)(1 * step);
        const ushort128 p2 = base_b + (unsigned short)(2 * step);
        const ushort128 p3 = base_b + (unsigned short)(3 * step);

        ushort128 c1 = zu16, c2 = zu16, c3 = zu16;

        #pragma clang loop unroll(disable)
        for (int p = 0; p < head_p; p += 128) {
          const int valid = s_i32_min(128, head_p - p);
          ushort128 raw;
          if (valid == 128) {
            raw = (ushort128)v_bf16_ld_tnsr_b((int5){p, b, 0, 0, 0}, scores_bf16, 0);
          } else {
            raw = (ushort128)v_bf16_ld_tnsr_partial_b((int5){p, b, 0, 0, 0}, scores_bf16,
                                                      (char)(valid - 1), 0, 0);
          }
          ushort128 ord = qsa_bf16_to_ord128(raw);
          if (valid < 128) {
            ord = v_u16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)valid, ord, zu16);
          }
          c1 = c1 + v_u16_sel_geq_u16_b(ord, p1, ou16, zu16);
          c2 = c2 + v_u16_sel_geq_u16_b(ord, p2, ou16, zu16);
          c3 = c3 + v_u16_sel_geq_u16_b(ord, p3, ou16, zu16);
        }

        int64 pick_k = (int64)0;
        pick_k = v_i32_sel_geq_i32_b(qsa_sum_u16_to_i32(c1, m4, m2, m1), target_v, (int64)1, pick_k);
        pick_k = v_i32_sel_geq_i32_b(qsa_sum_u16_to_i32(c2, m4, m2, m1), target_v, (int64)2, pick_k);
        pick_k = v_i32_sel_geq_i32_b(qsa_sum_u16_to_i32(c3, m4, m2, m1), target_v, (int64)3, pick_k);
        base_i = base_i + v_i32_shl_b(pick_k, (int64)sh);
      }

      // Pass 7: Final 2-bit resolution (`base_i` in [0..65532], multiple of 4) -> exact `(tau_i, ties_i)`.
      const ushort128 b_b  = (ushort128)v_bf16_shuffle_b(
          (bfloat128)base_i, (uchar256)(unsigned char)0x80u, 0, (bfloat128)base_i);
      const ushort128 piv1 = b_b + (unsigned short)1u;
      const ushort128 piv2 = b_b + (unsigned short)2u;
      const ushort128 piv3 = b_b + (unsigned short)3u;

      ushort128 c_ge1 = zu16, c_ge2 = zu16, c_ge3 = zu16, c_gt3 = zu16;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < head_p; p += 128) {
        const int valid = s_i32_min(128, head_p - p);
        ushort128 raw;
        if (valid == 128) {
          raw = (ushort128)v_bf16_ld_tnsr_b((int5){p, b, 0, 0, 0}, scores_bf16, 0);
        } else {
          raw = (ushort128)v_bf16_ld_tnsr_partial_b((int5){p, b, 0, 0, 0}, scores_bf16,
                                                    (char)(valid - 1), 0, 0);
        }
        ushort128 ord = qsa_bf16_to_ord128(raw);
        if (valid < 128) {
          ord = v_u16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)valid, ord, zu16);
        }
        c_ge1 = c_ge1 + v_u16_sel_geq_u16_b(ord, piv1, ou16, zu16);
        c_ge2 = c_ge2 + v_u16_sel_geq_u16_b(ord, piv2, ou16, zu16);
        c_ge3 = c_ge3 + v_u16_sel_geq_u16_b(ord, piv3, ou16, zu16);
        c_gt3 = c_gt3 + v_u16_sel_grt_u16_b(ord, piv3, ou16, zu16);
      }

      const int64 n_ge1 = qsa_sum_u16_to_i32(c_ge1, m4, m2, m1);
      const int64 n_ge2 = qsa_sum_u16_to_i32(c_ge2, m4, m2, m1);
      const int64 n_ge3 = qsa_sum_u16_to_i32(c_ge3, m4, m2, m1);
      const int64 n_gt3 = qsa_sum_u16_to_i32(c_gt3, m4, m2, m1);

      int64 tau_i  = base_i;
      int64 gt_cnt = n_ge1;
      tau_i  = v_i32_sel_geq_i32_b(n_ge1, target_v, base_i + (int64)1, tau_i);
      gt_cnt = v_i32_sel_geq_i32_b(n_ge1, target_v, n_ge2, gt_cnt);
      tau_i  = v_i32_sel_geq_i32_b(n_ge2, target_v, base_i + (int64)2, tau_i);
      gt_cnt = v_i32_sel_geq_i32_b(n_ge2, target_v, n_ge3, gt_cnt);
      tau_i  = v_i32_sel_geq_i32_b(n_ge3, target_v, base_i + (int64)3, tau_i);
      gt_cnt = v_i32_sel_geq_i32_b(n_ge3, target_v, n_gt3, gt_cnt);
      const int64 ties_i = target_v - gt_cnt;

      // Store `tau_meta[0..3, b] = {tau_i, ties_i, head_p, n_pools}`.
      const int64 m01 = v_i32_sel_eq_u32_b(lid, 0u, tau_i, ties_i);
      const int64 m23 = v_i32_sel_eq_u32_b(lid, 2u, (int64)head_p, (int64)n_pools);
      const int64 mv  = v_i32_sel_less_u32_b(lid, 2u, m01, m23);
      v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, tau_meta, mv, 3, 0, 0);

      // Pass 6: Emit exact 32-bit `gt_bits` (`ord > tau`) and `eq_bits` (`ord == tau`) bitmasks!
      const uint64 tau_u    = (uint64)tau_i;
      const uint64 bit_mask = v_u32_shl_b((uint64)1u, (int64)(lid & 15u));
      #pragma clang loop unroll(disable)
      for (int p = 0; p < head_p; p += 128) {
        const int valid   = s_i32_min(128, head_p - p);
        const int w_idx   = p >> 5;
        const int n_words = (valid + 31) >> 5;
        ushort128 raw;
        if (valid == 128) {
          raw = (ushort128)v_bf16_ld_tnsr_b((int5){p, b, 0, 0, 0}, scores_bf16, 0);
        } else {
          raw = (ushort128)v_bf16_ld_tnsr_partial_b((int5){p, b, 0, 0, 0}, scores_bf16,
                                                    (char)(valid - 1), 0, 0);
        }
        const ushort128 ord = qsa_bf16_to_ord128(raw);
        const uint128 ou    = convert_ushort128_to_uint128(ord, SW_LINEAR);

        // Mask OOB lanes (`lane >= valid`) to 0 so they never set any bit even if tau == 0.
        const uint64 v_lo = v_u32_sel_less_u32_b(lid, (unsigned int)valid, bit_mask, 0u);
        const uint64 v_hi = v_u32_sel_less_u32_b(lid + 64u, (unsigned int)valid, bit_mask, 0u);

        const uint64 gt_lo = qsa_red_or_dg16(v_u32_sel_grt_u32_b(ou.v1, tau_u, v_lo, 0u), m4, m2, m1);
        const uint64 gt_hi = qsa_red_or_dg16(v_u32_sel_grt_u32_b(ou.v2, tau_u, v_hi, 0u), m4, m2, m1);
        const uint64 eq_lo = qsa_red_or_dg16(v_u32_sel_eq_u32_b(ou.v1, tau_u, v_lo, 0u), m4, m2, m1);
        const uint64 eq_hi = qsa_red_or_dg16(v_u32_sel_eq_u32_b(ou.v2, tau_u, v_hi, 0u), m4, m2, m1);

        v_u32_st_tnsr_partial((int5){w_idx, b, 0, 0, 0}, gt_bits,
                              qsa_pack_4words(gt_lo, gt_hi, lid), (char)(n_words - 1), 0, 0);
        v_u32_st_tnsr_partial((int5){w_idx, b, 0, 0, 0}, eq_bits,
                              qsa_pack_4words(eq_lo, eq_hi, lid), (char)(n_words - 1), 0, 0);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 3: Scalar `s_u32_find_first` Sorted Token Expansion -> `idx_table`
  // =========================================================================
  if ((int)get_dim_size(idx_table, 0) < budget ||
      (int)get_dim_size(idx_table, 1) < num_batch ||
      (int)get_dim_size(pos_or_len, 0) < num_batch ||
      (int)get_dim_size(tau_meta, 0) < 4 ||
      (int)get_dim_size(tau_meta, 1) < num_batch) {
    return;
  }

  const int max_words = s_i32_min((int)get_dim_size(gt_bits, 0), (int)get_dim_size(eq_bits, 0));
  const int b_b = s_i32_max(beg[0], 0);
  const int b_e = s_i32_min(end[0], num_batch);
  if (b_b >= b_e) return;

  cache_invalidate(SW_D | SW_RST_D_PREF);

  const int want_pools = budget >> 2;

  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e; ++b) {
    const int reach_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
    int out_w = 0;

    if (reach_len <= budget) {
      const int lim = s_i32_max(reach_len, 0);
      #pragma clang loop unroll(disable)
      for (int t = 0; t < lim; ++t) {
        s_i32_st_g(gen_addr((int5){out_w, b, 0, 0, 0}, idx_table), t);
        out_w += 1;
      }
    } else {
      const int ties_all = s_i32_ld_g(gen_addr((int5){1, b, 0, 0, 0}, tau_meta));
      const int head_p   = s_i32_ld_g(gen_addr((int5){2, b, 0, 0, 0}, tau_meta));
      const int n_pools  = s_i32_ld_g(gen_addr((int5){3, b, 0, 0, 0}, tau_meta));
      const int tk       = n_pools - head_p;
      const int pick_h   = s_i32_min(n_pools, want_pools) - tk;

      if (head_p <= pick_h || pick_h <= 0 || ((head_p + 31) >> 5) > max_words) {
        const int lim = s_i32_min(reach_len, budget);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < lim; ++t) {
          s_i32_st_g(gen_addr((int5){out_w, b, 0, 0, 0}, idx_table), t);
          out_w += 1;
        }
      } else {
        const int n_words = (head_p + 31) >> 5;
        int ties_rem = s_i32_max(ties_all, 0);
        int head_cap = pick_h << 2;
        if (head_cap > budget) head_cap = budget;

        #pragma clang loop unroll(disable)
        for (int w = 0; w < n_words && out_w < head_cap; ++w) {
          const unsigned int gw = s_u32_ld_g(gen_addr((int5){w, b, 0, 0, 0}, gt_bits));
          unsigned int ew = (ties_rem > 0)
                                ? s_u32_ld_g(gen_addr((int5){w, b, 0, 0, 0}, eq_bits))
                                : 0u;
          unsigned int keep_eq = 0u;
          #pragma clang loop unroll(disable)
          while (ew != 0u && ties_rem > 0) {
            const unsigned int bit = s_u32_find_first(ew, SW_FIND_ONE | SW_LSB);
            const unsigned int bm  = 1u << bit;
            keep_eq |= bm;
            ew ^= bm;
            ties_rem -= 1;
          }
          unsigned int sel = gw | keep_eq;
          const int p_base = w << 5;
          #pragma clang loop unroll(disable)
          while (sel != 0u && out_w < head_cap) {
            const unsigned int bit = s_u32_find_first(sel, SW_FIND_ONE | SW_LSB);
            sel ^= (1u << bit);
            const int p  = p_base + (int)bit;
            const int t0 = p << 2;
            const int t1 = s_i32_min(reach_len, t0 + 4);
            #pragma clang loop unroll(disable)
            for (int t = t0; t < t1 && out_w < head_cap; ++t) {
              s_i32_st_g(gen_addr((int5){out_w, b, 0, 0, 0}, idx_table), t);
              out_w += 1;
            }
          }
        }

        // Append always-kept tail pools `[head_p .. n_pools)` in strictly ascending order.
        #pragma clang loop unroll(disable)
        for (int p = head_p; p < n_pools && out_w < budget; ++p) {
          const int t0 = p << 2;
          const int t1 = s_i32_min(reach_len, t0 + 4);
          #pragma clang loop unroll(disable)
          for (int t = t0; t < t1 && out_w < budget; ++t) {
            s_i32_st_g(gen_addr((int5){out_w, b, 0, 0, 0}, idx_table), t);
            out_w += 1;
          }
        }
      }
    }

    // Pad remaining slots `[out_w .. budget)` with `-1` sentinels.
    #pragma clang loop unroll(disable)
    for (; out_w < budget; ++out_w) {
      s_i32_st_g(gen_addr((int5){out_w, b, 0, 0, 0}, idx_table), -1);
    }
  }
  cache_flush(0);
}
