// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Batched B*(1+K) Sampler with Fused Repetition,
// Presence & Frequency Penalties + Temperature + Pure-VPU min_p / top_k / top_p Filtering +
// Philox-4x32-10 Gumbel-Max Sampling.
//
// Pure-VPU implementation (0 SFU LUTs, .tpc_metadata[4] == 0x00 -> full 64 KiB VLM unlocked):
//   - Applies CTRL repetition penalty, OpenAI presence penalty, and frequency penalty on the fly
//     using per-sequence `token_counts[v, seq]` indexed by `row_to_seq[row]`.
//   - When `inv_temp <= 0.0f`, executes exact deterministic greedy argmax with lowest-index tie-break
//     (never reads SRFs 7..9 so legacy 7-SRF greedy callers remain 100% ABI-compatible).
//   - When `inv_temp > 0.0f`, optionally applies exact pure-VPU threshold filters in VRF (ZERO
//     VRF->SRF transfers, ZERO scalar reads, ZERO SFU LUTs):
//       * `min_p > 0.0f`: masks scaled logits `< z_max + log(min(min_p, 1.0f))` (0 extra passes).
//       * `0 < top_k < vocab_size`: exact 0-ULP FP32 threshold via 16-step 2-bit radix search
//         over monotonic IEEE-754 order keys (symmetric on exact ties at `tau_k`).
//       * `0.0f < top_p < 1.0f`: exact nucleus cutoff via 16-step 2-bit radix search over
//         normalized `exp(z - z_max) / sum_exp` after `min_p` and `top_k`.
//   - Backward-compatible defaults: `top_k <= 0`, `top_p <= 0.0f || top_p >= 1.0f`, `min_p <= 0.0f`
//     (and NaN values) disable each filter and run a fast 2-pass Gumbel-Max + softmax path.
//   - Draws 64-lane vectorized Philox-4x32-10 uniform samples `u in (0, 1)` and selects
//     `argmax_{v in kept} (z_v - log(-log(u_v)))`, emitting `out_tokens[row]` (INT32, `-1` on
//     all `-Inf`/NaN rows) and `out_probs[row]` (FP32 exact softmax probability over kept tokens).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Icommon -c batched_sampler_penalty_bf16.c
//
// Tensor 0 (logits):       BF16  [V, R]  batched logits (R = B * (1 + K))
// Tensor 1 (token_counts): INT32 [V, B]  per-sequence token occurrence counts
// Tensor 2 (row_to_seq):   INT32 [R]     maps logit row r -> sequence index b in [0, B)
// Tensor 3 (out_tokens):   INT32 [R]     sampled token ID per row (`-1` on empty/NaN/-Inf row)
// Tensor 4 (out_probs):    FP32  [R]     selected token softmax probability in [0, 1]
// SRF 0 (num_rows):        int           R = B * (1 + K)
// SRF 1 (inv_temp):        float         <= 0.0f -> greedy; > 0.0f -> 1.0f / temperature
// SRF 2 (rep_penalty):     float         1.0f disables; CTRL penalty (> 1.0f discourages repeats)
// SRF 3 (pres_penalty):    float         0.0f disables; subtracted if count > 0
// SRF 4 (freq_penalty):    float         0.0f disables; freq_penalty * count subtracted
// SRF 5 (seed_lo):         unsigned int  low 32 bits of 64-bit Philox step seed
// SRF 6 (seed_hi):         unsigned int  high 32 bits of 64-bit Philox step seed
// SRF 7 (top_k):           int           <= 0 or >= V disables; otherwise top-k cutoff
// SRF 8 (top_p):           float         0 < top_p < 1 enables nucleus cutoff; else disabled
// SRF 9 (min_p):           float         > 0 enables min-p cutoff (clamped to <= 1.0f); else disabled

#include "../common/tpc_math_safe.h"

#define BANZ_KEY_NEG_INF    0x007FFFFFu
#define BANZ_KEY_MIN_FINITE 0x00800000u
#define BANZ_KEY_POS_INF    0xFF800000u

#define BANZ_GRP_ALL (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | \
                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Pure-VPU 6-step butterfly reductions (ZERO SFU LUT `lookup_1c/2c 0x11f` -> Direct-SCAL safe).
static inline float64 banz_reduce_add_f32_m(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, BANZ_GRP_ALL, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 banz_reduce_max_f32_m(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, BANZ_GRP_ALL, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 banz_reduce_add_i32_m(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_group_b(x, 0xFFFFFFFFu, BANZ_GRP_ALL, 0);
  x = x + v_i32_shuffle_b(x, m4, 0, 0);
  x = x + v_i32_shuffle_b(x, m2, 0, 0);
  x = x + v_i32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline int64 banz_reduce_min_i32_m(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, BANZ_GRP_ALL, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

// Branchless 64-lane IEEE-754 FP32 -> monotonic uint32 order key (0 SFU LUTs):
//   NaN -> 0x00000000, -Inf -> 0x007FFFFF, finite -> [0x00800000, 0xFF7FFFFF],
//   -0.0f / +0.0f -> 0x80000000, +Inf -> 0xFF800000.
static inline uint64 f32_to_order_key_64(float64 x) {
  const uint64 bits = (uint64)x;
  const uint64 abs_b = bits & 0x7FFFFFFFu;
  const uint64 canon = v_u32_sel_eq_u32_b(bits, 0x80000000u, 0u, bits);
  const uint64 neg_k = canon ^ 0xFFFFFFFFu;
  const uint64 pos_k = canon ^ 0x80000000u;
  const uint64 ord = v_u32_sel_grt_u32_b(canon, 0x7FFFFFFFu, neg_k, pos_k);
  return v_u32_sel_grt_u32_b(abs_b, 0x7F800000u, 0u, ord);
}

// Pure-VPU natural log(x) for normal positive FP32 x in (0, +Inf), 0 SFU LUTs.
static inline float64 tpc_log_pos_f32_safe(float64 x) {
  const float64 safe = v_f32_max_b(x, 1.17549435e-38f);
  const uint64 bits = (uint64)safe;
  int64 exp_i = (int64)(bits >> 23u) - 127;
  uint64 mant_bits = (bits & 0x007FFFFFu) | 0x3F800000u;
  const uint64 big = v_u32_sel_grt_u32_b(mant_bits, 0x3FB504F3u, 1u, 0u);  // m > sqrt(2)
  mant_bits = mant_bits - (big << 23u);
  exp_i = exp_i + (int64)big;
  const float64 mant = (float64)mant_bits;
  const float64 ln_m = tpc_log1p_unit_f32_safe(mant - 1.0f);
  const float64 exp_f = v_convert_i32_to_f32_b(exp_i, SW_RHNE);
  return v_f32_mac_b(exp_f, 0.6931471805599453f, ln_m, 0);
}

// Pure-VPU exact unsigned 32x32 -> (lo32, hi32) multiply via 16-bit split (no target mulhi quirk).
static inline uint128 philox_mulhilo_u32(uint64 a, unsigned int b_const) {
  const uint64 a_lo = a & 0xFFFFu;
  const uint64 a_hi = a >> 16u;
  const unsigned int b_lo = b_const & 0xFFFFu;
  const unsigned int b_hi = b_const >> 16u;

  const uint64 p0 = a_lo * b_lo;
  const uint64 p1 = a_lo * b_hi;
  const uint64 p2 = a_hi * b_lo;
  const uint64 p3 = a_hi * b_hi;

  const uint64 mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  const uint128 res = {
      (p0 & 0xFFFFu) | (mid << 16u),
      p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u),
  };
  return res;
}

// Clean-room Philox-4x32-10 (Salmon et al., SC'11) 64-lane vectorized PRNG.
static inline uint128 philox4x32_10_u32(uint64 c0,
                                        unsigned int c1_s,
                                        unsigned int c2_s,
                                        unsigned int c3_s,
                                        unsigned int k0_s,
                                        unsigned int k1_s) {
  uint64 x0 = c0;
  uint64 x1 = (uint64)c1_s;
  uint64 x2 = (uint64)c2_s;
  uint64 x3 = (uint64)c3_s;
  unsigned int k0 = k0_s;
  unsigned int k1 = k1_s;

  #pragma clang loop unroll(disable)
  for (int round = 0; round < 10; ++round) {
    const uint128 mh0 = philox_mulhilo_u32(x0, 0xD2511F53u);
    const uint128 mh1 = philox_mulhilo_u32(x2, 0xCD9E8D57u);

    x0 = mh1.v2 ^ x1 ^ (uint64)k0;
    x1 = mh1.v1;
    x2 = mh0.v2 ^ x3 ^ (uint64)k1;
    x3 = mh0.v1;

    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }

  const uint128 res = {x0, x2};
  return res;
}

// Full 32-bit uniform uint32 -> standard Gumbel(0, 1) noise: -log(-log(u)), symmetric upper half.
static inline float64 u32_to_gumbel_f32(uint64 r) {
  const uint64 is_hi = r & 0x80000000u;
  const uint64 r_sym = v_u32_sel_eq_u32_b(is_hi, 0u, r, (uint64)0xFFFFFFFFu - r);
  const float64 frac = (v_convert_i32_to_f32_b((int64)r_sym, SW_RHNE) + 0.5f) * 2.3283064365386963e-10f;
  const float64 neg_ln_lo = -tpc_log_pos_f32_safe(frac);
  const float64 neg_ln_hi = -tpc_log1p_unit_f32_safe(-frac);
  const float64 neg_ln_u  = v_f32_sel_eq_u32_b(is_hi, 0u, neg_ln_lo, neg_ln_hi);
  return -tpc_log_pos_f32_safe(v_f32_max_b(neg_ln_u, 1.0e-12f));
}

static inline float64 apply_penalties_v(float64 logit,
                                        int64 cnt,
                                        float rep_penalty,
                                        float64 inv_rep_penalty_v,
                                        float pres_penalty,
                                        float freq_penalty) {
  float64 out = logit;
  if (rep_penalty != 1.0f) {
    const float64 pen_pos = out * inv_rep_penalty_v;
    const float64 pen_neg = out * rep_penalty;
    const float64 rep_applied = v_f32_sel_grt_f32_b(out, 0.0f, pen_pos, pen_neg);
    out = v_f32_sel_grt_i32_b(cnt, 0, rep_applied, out);
  }
  if (pres_penalty != 0.0f) {
    out = v_f32_sel_grt_i32_b(cnt, 0, out - pres_penalty, out);
  }
  if (freq_penalty != 0.0f) {
    const float64 cf = v_convert_i32_to_f32_b(cnt, SW_RHNE);
    out = v_f32_mac_b(cf, -freq_penalty, out, 0);
  }
  return out;
}

// Unified 128-lane chunk loader sanitizing tail lanes and NaN logits to `-Inf`.
static inline float128 load_scaled_penalized_128(tensor logits,
                                                 tensor token_counts,
                                                 int row,
                                                 int seq,
                                                 int v,
                                                 int valid,
                                                 int row_use_penalties,
                                                 float eff_rep_penalty,
                                                 float64 inv_rep_penalty_v,
                                                 float pres_penalty,
                                                 float freq_penalty,
                                                 float eff_inv_temp,
                                                 int use_softcap,
                                                 float final_softcap,
                                                 float64 inv_softcap_v,
                                                 int64 lanes,
                                                 float neg_inf) {
  const bfloat128 raw =
      (valid == 128)
          ? v_bf16_ld_tnsr_b((int5){v, row, 0, 0, 0}, logits)
          : v_bf16_ld_tnsr_partial_b((int5){v, row, 0, 0, 0}, logits, (char)(valid - 1), 0);
  const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
  float64 z0 = xf.v1;
  float64 z1 = xf.v2;

  // Optional final logit softcap (G5, applied strictly before penalties and temperature).
  if (use_softcap != 0) {
    #pragma clang loop unroll(disable)
    for (int p = 0; p < 2; ++p) {
      const float64 zi = (p == 0) ? z0 : z1;
      const float64 zo = (float64)final_softcap * tpc_tanh_f32_safe(zi * inv_softcap_v);
      if (p == 0) {
        z0 = zo;
      } else {
        z1 = zo;
      }
    }
  }

  if (row_use_penalties != 0) {
    const int n0 = s_i32_min(64, valid);
    const int n1 = (valid > 64) ? (valid - 64) : 0;
    const int64 c0 =
        v_i32_ld_tnsr_partial_b((int5){v, seq, 0, 0, 0}, token_counts, (char)(n0 - 1), 0);
    const int64 c1 =
        (n1 > 0)
            ? v_i32_ld_tnsr_partial_b((int5){v + 64, seq, 0, 0, 0}, token_counts, (char)(n1 - 1), 0)
            : (int64)0;
    z0 = apply_penalties_v(z0, c0, eff_rep_penalty, inv_rep_penalty_v, pres_penalty, freq_penalty);
    z1 = apply_penalties_v(z1, c1, eff_rep_penalty, inv_rep_penalty_v, pres_penalty, freq_penalty);
  }

  z0 *= eff_inv_temp;
  z1 *= eff_inv_temp;

  const uint64 abs0 = (uint64)z0 & 0x7FFFFFFFu;
  const uint64 abs1 = (uint64)z1 & 0x7FFFFFFFu;
  z0 = v_f32_sel_grt_u32_b(abs0, 0x7F800000u, neg_inf, z0);
  z1 = v_f32_sel_grt_u32_b(abs1, 0x7F800000u, neg_inf, z1);

  if (valid < 128) {
    z0 = v_f32_sel_less_i32_b(lanes,      valid, z0, neg_inf);
    z1 = v_f32_sel_less_i32_b(lanes + 64, valid, z1, neg_inf);
  }
  const float128 out = {z0, z1};
  return out;
}

void main(tensor logits,
          tensor token_counts,
          tensor row_to_seq,
          tensor out_tokens,
          tensor out_probs,
          int num_rows,
          float inv_temp,
          float rep_penalty,
          float pres_penalty,
          float freq_penalty,
          unsigned int seed_lo,
          unsigned int seed_hi,
          int top_k,
          float top_p,
          float min_p,
          float final_softcap) {
  const int vocab_size = get_dim_size(logits, 0);
  const int max_seqs = get_dim_size(token_counts, 1);
  const uint64 lanes_u = read_lane_id_4b_b();
  const int64 lanes = (int64)lanes_u;
  const uint64 g = lanes_u & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const float neg_inf = -1.0f / 0.0f;

  // P1-9c: Guard non-positive rep_penalty (disable cleanly instead of flipping negative logit signs).
  const float eff_rep_penalty = (rep_penalty > 0.0f) ? rep_penalty : 1.0f;
  const int use_penalties =
      (eff_rep_penalty != 1.0f || pres_penalty != 0.0f || freq_penalty != 0.0f) ? 1 : 0;
  const int do_sample = (inv_temp > 0.0f) ? 1 : 0;
  const float eff_inv_temp = (do_sample != 0) ? inv_temp : 1.0f;

  // Guard sampling filters so greedy mode (inv_temp <= 0.0f) never touches SRFs 7..9,
  // preserving 100% compatibility with legacy 7-SRF callers.
  const int use_top_k = (do_sample != 0 && top_k > 0 && top_k < vocab_size) ? 1 : 0;
  const int use_top_p = (do_sample != 0 && top_p > 0.0f && top_p < 1.0f) ? 1 : 0;
  const int use_min_p = (do_sample != 0 && min_p > 0.0f) ? 1 : 0;

  // Optional final logit softcap (SRF 10; 0.0f / non-positive / subnormal / Inf / NaN = off).
  union {
    float f;
    unsigned int u;
  } fsc_u;
  fsc_u.f = final_softcap;
  const int use_softcap =
      ((fsc_u.u & 0x80000000u) == 0u && fsc_u.u >= 0x00800000u && fsc_u.u < 0x7F800000u) ? 1 : 0;
  const float64 inv_softcap_v =
      (use_softcap != 0) ? tpc_rcp_nonneg_f32((float64)final_softcap) : (float64)1.0f;

  // Precompute vector 1 / rep_penalty via pure-VPU Newton-Raphson (0 SFU LUTs).
  const float64 inv_rep_penalty_v =
      (eff_rep_penalty != 1.0f)
          ? tpc_rcp_nonneg_f32((float64)eff_rep_penalty)
          : (float64)1.0f;
  const float eff_min_p = (use_min_p != 0) ? ((min_p < 1.0f) ? min_p : 1.0f) : 1.0f;
  const float64 log_min_p_v =
      (use_min_p != 0) ? tpc_log_pos_f32_safe((float64)eff_min_p) : (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= num_rows) {
      continue;
    }

#ifdef BANZ_GREEDY_TOKEN_ONLY
    // Separate token-only ELF. The runner selects it only for plain greedy
    // decode. Reject incompatible dispatches with the invalid-token sentinel.
    if (!do_sample && !use_penalties && !use_softcap) {
      float64 hi0 = neg_inf, hi1 = neg_inf;
      int64 ix0 = 2147483647, ix1 = 2147483647;
      #pragma clang loop unroll(disable)
      for (int v = 0; v < vocab_size; v += 128) {
        const int valid = s_i32_min(128, vocab_size - v);
        const float128 z = load_scaled_penalized_128(
            logits, token_counts, row, 0, v, valid, 0, 1.0f,
            (float64)1.0f, 0.0f, 0.0f, 1.0f, 0, 0.0f, (float64)1.0f, lanes, neg_inf);
        ix0 = v_i32_sel_grt_f32_b(z.v1, hi0, lanes + v, ix0);
        ix1 = v_i32_sel_grt_f32_b(z.v2, hi1, lanes + (v + 64), ix1);
        hi0 = v_f32_sel_grt_f32_b(z.v1, hi0, z.v1, hi0);
        hi1 = v_f32_sel_grt_f32_b(z.v2, hi1, z.v2, hi1);
      }
      const float64 peak = banz_reduce_max_f32_m(v_f32_max_b(hi0, hi1), m4, m2, m1);
      const int64 i0 = v_i32_sel_eq_f32_b(hi0, peak, ix0, 2147483647);
      const int64 i1 = v_i32_sel_eq_f32_b(hi1, peak, ix1, 2147483647);
      const int64 tok = banz_reduce_min_i32_m(v_i32_min_b(i0, i1), m4, m2, m1);
      v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_tokens,
                            v_i32_sel_eq_i32_b(tok, 2147483647, -1, tok), 0, 0);
      continue;
    }
    v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_tokens, (int64)-1, 0, 0);
    continue;
#endif
    const int seq = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, row_to_seq));
    const int row_use_penalties = (use_penalties != 0 && seq >= 0 && seq < max_seqs) ? 1 : 0;

    // Pass 1: Global z_max (for shifted softmax & min_p) + count of non-(-Inf)/non-NaN logits.
    float64 max_z0 = neg_inf;
    float64 max_z1 = neg_inf;
    int64   vcnt0  = (int64)0;
    int64   vcnt1  = (int64)0;

    #pragma clang loop unroll(disable)
    for (int v = 0; v < vocab_size; v += 128) {
      const int valid = s_i32_min(128, vocab_size - v);
      const float128 zp = load_scaled_penalized_128(
          logits, token_counts, row, seq, v, valid, row_use_penalties, eff_rep_penalty,
          inv_rep_penalty_v, pres_penalty, freq_penalty, eff_inv_temp,
          use_softcap, final_softcap, inv_softcap_v, lanes, neg_inf);
      max_z0 = v_f32_max_b(max_z0, zp.v1);
      max_z1 = v_f32_max_b(max_z1, zp.v2);
      if (use_top_k != 0) {
        vcnt0 = v_i32_sel_grt_f32_b(zp.v1, neg_inf, vcnt0 + 1, vcnt0);
        vcnt1 = v_i32_sel_grt_f32_b(zp.v2, neg_inf, vcnt1 + 1, vcnt1);
      }
    }

    const float64 z_max_v = banz_reduce_max_f32_m(v_f32_max_b(max_z0, max_z1), m4, m2, m1);
    const uint64 z_max_key_v = f32_to_order_key_64(z_max_v);
    uint64 active_min_key = (uint64)BANZ_KEY_MIN_FINITE;

    // Filter 1 (min_p): z >= z_max + log(min(min_p, 1.0f)) in zero extra vocab passes.
    if (use_min_p != 0) {
      const uint64 mp_key = v_u32_min_b(f32_to_order_key_64(z_max_v + log_min_p_v), z_max_key_v);
      active_min_key = v_u32_max_b(active_min_key, mp_key);
    }

    // Shared 16-step 2-bit radix search over monotonic 32-bit IEEE-754 FP32 order keys (0 ULP):
    //   phase == 0: exact top_k count threshold (`#{z >= tau_k} >= min(top_k, valid_cnt)`)
    //   phase == 1: exact top_p nucleus mass threshold (`sum_{z >= tau_p} exp(z - z_max) >= top_p * Z`)
    // Step -1 of phase 1 accumulates the post-(min_p, top_k) shifted softmax denominator `Z`.
    const int64 eff_k_v =
        (use_top_k != 0)
            ? v_i32_min_b((int64)top_k, banz_reduce_add_i32_m(vcnt0 + vcnt1, m4, m2, m1))
            : (int64)0;

    #pragma clang loop unroll(disable)
    for (int phase = 0; phase < 2; ++phase) {
      if ((phase == 0 && use_top_k == 0) || (phase == 1 && use_top_p == 0)) {
        continue;
      }
      uint64 prefix_v = (uint64)0u;
      float64 target_v = (float64)0.0f;
      const int start_step = (phase == 1) ? -1 : 0;

      #pragma clang loop unroll(disable)
      for (int step = start_step; step < 16; ++step) {
        const unsigned int sh = (step >= 0) ? (unsigned int)(30 - (step << 1)) : 0u;
        const uint64 t1 = prefix_v | (uint64)(1u << sh);
        const uint64 t2 = prefix_v | (uint64)(2u << sh);
        const uint64 t3 = prefix_v | (uint64)(3u << sh);
        int64 c1 = (int64)0, c2 = (int64)0, c3 = (int64)0;
        float64 m1_v = 0.0f, m2_v = 0.0f, m3_v = 0.0f;

        #pragma clang loop unroll(disable)
        for (int v = 0; v < vocab_size; v += 128) {
          const int valid = s_i32_min(128, vocab_size - v);
          const float128 zp = load_scaled_penalized_128(
              logits, token_counts, row, seq, v, valid, row_use_penalties, eff_rep_penalty,
              inv_rep_penalty_v, pres_penalty, freq_penalty, eff_inv_temp,
          use_softcap, final_softcap, inv_softcap_v, lanes, neg_inf);
          const uint64 k0 = f32_to_order_key_64(zp.v1);
          const uint64 k1 = f32_to_order_key_64(zp.v2);

          if (phase == 0) {
            const uint64 ok0 = v_u32_sel_geq_u32_b(k0, BANZ_KEY_MIN_FINITE, k0, 0u);
            const uint64 ok1 = v_u32_sel_geq_u32_b(k1, BANZ_KEY_MIN_FINITE, k1, 0u);
            c1 = v_i32_sel_geq_u32_b(ok0, t1, c1 + 1, c1);
            c2 = v_i32_sel_geq_u32_b(ok0, t2, c2 + 1, c2);
            c3 = v_i32_sel_geq_u32_b(ok0, t3, c3 + 1, c3);
            c1 = v_i32_sel_geq_u32_b(ok1, t1, c1 + 1, c1);
            c2 = v_i32_sel_geq_u32_b(ok1, t2, c2 + 1, c2);
            c3 = v_i32_sel_geq_u32_b(ok1, t3, c3 + 1, c3);
          } else {
            float64 e0, e1;
            TPC_EXP_NEG_F32_PAIR(zp.v1 - z_max_v, zp.v2 - z_max_v, e0, e1);
            e0 = v_f32_sel_geq_u32_b(k0, active_min_key, e0, 0.0f);
            e1 = v_f32_sel_geq_u32_b(k1, active_min_key, e1, 0.0f);
            if (step < 0) {
              m1_v += e0 + e1;
            } else {
              m1_v += v_f32_sel_geq_u32_b(k0, t1, e0, 0.0f) + v_f32_sel_geq_u32_b(k1, t1, e1, 0.0f);
              m2_v += v_f32_sel_geq_u32_b(k0, t2, e0, 0.0f) + v_f32_sel_geq_u32_b(k1, t2, e1, 0.0f);
              m3_v += v_f32_sel_geq_u32_b(k0, t3, e0, 0.0f) + v_f32_sel_geq_u32_b(k1, t3, e1, 0.0f);
            }
          }
        }

        if (phase == 0) {
          c1 = banz_reduce_add_i32_m(c1, m4, m2, m1);
          c2 = banz_reduce_add_i32_m(c2, m4, m2, m1);
          c3 = banz_reduce_add_i32_m(c3, m4, m2, m1);
          uint64 dig = v_u32_sel_geq_i32_b(c1, eff_k_v, 1u, 0u);
          dig = v_u32_sel_geq_i32_b(c2, eff_k_v, 2u, dig);
          dig = v_u32_sel_geq_i32_b(c3, eff_k_v, 3u, dig);
          prefix_v = prefix_v | (dig << sh);
        } else if (step < 0) {
          target_v = banz_reduce_add_f32_m(m1_v, m4, m2, m1) * top_p;
        } else {
          m1_v = banz_reduce_add_f32_m(m1_v, m4, m2, m1);
          m2_v = banz_reduce_add_f32_m(m2_v, m4, m2, m1);
          m3_v = banz_reduce_add_f32_m(m3_v, m4, m2, m1);
          uint64 dig = v_u32_sel_geq_f32_b(m1_v, target_v, 1u, 0u);
          dig = v_u32_sel_geq_f32_b(m2_v, target_v, 2u, dig);
          dig = v_u32_sel_geq_f32_b(m3_v, target_v, 3u, dig);
          prefix_v = prefix_v | (dig << sh);
        }
      }

      const uint64 tau_key = v_u32_min_b(prefix_v, z_max_key_v);
      active_min_key = v_u32_max_b(active_min_key, tau_key);
    }

    // If z_max overflowed to +Inf (e.g. extreme inv_temp), restrict candidate set to +Inf lanes.
    active_min_key =
        v_u32_sel_eq_u32_b(z_max_key_v, BANZ_KEY_POS_INF, BANZ_KEY_POS_INF, active_min_key);

    // Final fused pass (only 2 total passes when filters disabled!):
    //   - Greedy argmax or Philox-4x32-10 Gumbel-Max over `k >= active_min_key`
    //   - Exact shifted softmax denominator over the exact same surviving set.
    float64 best_score0 = neg_inf;
    float64 best_score1 = neg_inf;
    int64   best_idx0   = 2147483647;
    int64   best_idx1   = 2147483647;
    float64 best_z0     = neg_inf;
    float64 best_z1     = neg_inf;
    float64 sum0        = 0.0f;
    float64 sum1        = 0.0f;

    #pragma clang loop unroll(disable)
    for (int v = 0; v < vocab_size; v += 128) {
      const int valid = s_i32_min(128, vocab_size - v);
      const float128 zp = load_scaled_penalized_128(
          logits, token_counts, row, seq, v, valid, row_use_penalties, eff_rep_penalty,
          inv_rep_penalty_v, pres_penalty, freq_penalty, eff_inv_temp,
          use_softcap, final_softcap, inv_softcap_v, lanes, neg_inf);
      const float64 z0 = zp.v1;
      const float64 z1 = zp.v2;
      const uint64 k0 = f32_to_order_key_64(z0);
      const uint64 k1 = f32_to_order_key_64(z1);

      float64 s0 = z0;
      float64 s1 = z1;
      if (do_sample != 0) {
        const uint128 rng = philox4x32_10_u32((uint64)(lanes + v),
                                              (unsigned int)row,
                                              seed_lo,
                                              0u,
                                              seed_hi,
                                              0x9E3779B9u ^ (unsigned int)row);
        s0 += u32_to_gumbel_f32(rng.v1);
        s1 += u32_to_gumbel_f32(rng.v2);
      }
      s0 = v_f32_sel_geq_u32_b(k0, active_min_key, s0, neg_inf);
      s1 = v_f32_sel_geq_u32_b(k1, active_min_key, s1, neg_inf);

      const int64 id0 = lanes + v;
      const int64 id1 = lanes + (v + 64);

      best_idx0   = v_i32_sel_grt_f32_b(s0, best_score0, id0, best_idx0);
      best_z0     = v_f32_sel_grt_f32_b(s0, best_score0, z0,  best_z0);
      best_score0 = v_f32_sel_grt_f32_b(s0, best_score0, s0,  best_score0);

      best_idx1   = v_i32_sel_grt_f32_b(s1, best_score1, id1, best_idx1);
      best_z1     = v_f32_sel_grt_f32_b(s1, best_score1, z1,  best_z1);
      best_score1 = v_f32_sel_grt_f32_b(s1, best_score1, s1,  best_score1);

      float64 e0, e1;
      TPC_EXP_NEG_F32_PAIR(z0 - z_max_v, z1 - z_max_v, e0, e1);
      const float64 pi0 = v_f32_sel_eq_u32_b(k0, BANZ_KEY_POS_INF, 1.0f, 0.0f);
      const float64 pi1 = v_f32_sel_eq_u32_b(k1, BANZ_KEY_POS_INF, 1.0f, 0.0f);
      e0 = v_f32_sel_eq_u32_b(z_max_key_v, BANZ_KEY_POS_INF, pi0, e0);
      e1 = v_f32_sel_eq_u32_b(z_max_key_v, BANZ_KEY_POS_INF, pi1, e1);
      sum0 += v_f32_sel_geq_u32_b(k0, active_min_key, e0, 0.0f);
      sum1 += v_f32_sel_geq_u32_b(k1, active_min_key, e1, 0.0f);
    }

    // Merge the two 64-lane halves and reduce horizontally with deterministic lowest-index tie-break.
    const int64   tie_idx = v_i32_min_b(best_idx0, best_idx1);
    const float64 tie_z   = v_f32_sel_less_i32_b(best_idx1, best_idx0, best_z1, best_z0);
    const int64   m_idx   = v_i32_sel_grt_f32_b(
        best_score1, best_score0, best_idx1,
        v_i32_sel_eq_f32_b(best_score1, best_score0, tie_idx, best_idx0));
    const float64 m_z     = v_f32_sel_grt_f32_b(
        best_score1, best_score0, best_z1,
        v_f32_sel_eq_f32_b(best_score1, best_score0, tie_z, best_z0));
    const float64 m_score = v_f32_sel_grt_f32_b(best_score1, best_score0, best_score1, best_score0);

    const float64 win_score = banz_reduce_max_f32_m(m_score, m4, m2, m1);
    const int64   win_tok_v = banz_reduce_min_i32_m(
        v_i32_sel_eq_f32_b(m_score, win_score, m_idx, 2147483647), m4, m2, m1);
    const float64 win_z_v = banz_reduce_max_f32_m(
        v_f32_sel_eq_i32_b(m_idx, win_tok_v, m_z, neg_inf), m4, m2, m1);

    const float64 total_sum_v = banz_reduce_add_f32_m(sum0 + sum1, m4, m2, m1);
    const float64 win_num_v = v_f32_sel_eq_u32_b(
        z_max_key_v, BANZ_KEY_POS_INF, 1.0f, tpc_exp_f32_safe(win_z_v - z_max_v));
    const float64 raw_prob_v = win_num_v * tpc_rcp_nonneg_f32(total_sum_v);

    // P1-7: Map invalid winner on all -Inf or all-NaN rows to sentinel -1 with probability 0.0f.
    const int64 safe_tok_v = v_i32_sel_eq_i32_b(win_tok_v, 2147483647, -1, win_tok_v);
    const float64 safe_prob_v = v_f32_sel_eq_i32_b(win_tok_v, 2147483647, 0.0f, raw_prob_v);

    const int5 out_coord = {row, 0, 0, 0, 0};
    v_i32_st_tnsr_partial(out_coord, out_tokens, safe_tok_v, 0, 0);
    v_f32_st_tnsr_partial(out_coord, out_probs,  safe_prob_v, 0, 0);
  }
}
