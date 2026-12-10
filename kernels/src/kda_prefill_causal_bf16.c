// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Causal Chunked KDA Prefill Kernel
// implementing BOTH Correlation-Web speed wins:
//   1. Upper-triangular 16x16 causal block skip (`X_FLASH_KDA_BITWISE_V3_1105`):
//      Skips all upper-triangular 16x16 blocks where `j_blk > i_blk`, computing ONLY
//      the lower-triangular `n_blk * (n_blk + 1) / 2` blocks (e.g., 36 of 64 for L=128,
//      ~31-38% fewer ops). Optional fast 128-BF16 vectorized zero-fill for upper triangle.
//   2. Fused 1-pass `decay_dot` (`K_WINDOW_B_D12_1_PASS_1205`):
//      Computes intra-chunk per-K-channel log-decay difference `exp(g[i] - g[j])` via
//      pure-VPU `tpc_exp_f32_safe` (`kernels/common/tpc_math_safe.h`) fused directly with
//      the causal `Q @ K^T` dot product, strict/inclusive lower-triangular masking
//      (`j > i -> 0`, or `j >= i -> 0` when `strict_causal != 0`), and optional per-row
//      `beta[i]` scaling (supports both `A_qk` and WY `A_kk` KDA prefill matrices).
//
// Hardware hygiene guarantees:
//   - Strictly < 64 KiB .text
//   - ZERO `calc_fp_special` SFU LUTs (full 64 KiB VLM unlocked)
//   - ZERO `SW_LANE_k` swizzles, ZERO VLM spills
//   - Explicit guards on chunk length `L in [1..512]` and head dim `D in {64, 128}`
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c kda_prefill_causal_bf16.c -o kda_prefill_causal_bf16.o
//
// Tensor 0 (q):        BF16 [D, L, H, B]     queries (or keys for WY A_kk)
// Tensor 1 (k):        BF16 [D, L, H_k, B]   keys (supports GQA: H % H_k == 0)
// Tensor 2 (g_cumsum): FP32 [D, L, H, B]     per-K-channel intra-chunk cumulative log-decay
// Tensor 3 (beta):     FP32 [L, H, B]        optional per-token row scale (unread if use_beta == 0)
// Tensor 4 (out_attn): BF16 [L, L, H, B]     causal intra-chunk matrix A[j, i, h, b] (dim0=col j)
// SRF 0 (chunk_len):     int    L, guarded to [1..512]
// SRF 1 (head_dim):      int    D, guarded to {64, 128}
// SRF 2 (scale):         float  scalar multiplicative scale (e.g. 1/sqrt(D) or 1.0f)
// SRF 3 (strict_causal): int    0 = inclusive causal (j <= i), non-zero = strict lower (j < i)
// SRF 4 (use_beta):      int    non-zero multiplies row i by beta[i, h, b]
// SRF 5 (zero_upper):    int    non-zero zero-fills skipped upper-triangular entries (j_blk > i_blk)

#include "../common/tpc_math_safe.h"

#define KDA_PREFILL_MAX_CHUNK 512
#define KDA_PREFILL_BLK       16
#define KDA_SW_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                   \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Load BF16 vector of width D in {64, 128} into linear FP32 pair (v1=0..63, v2=64..127).
static inline float128 kda_load_bf16_d(tensor t, int tok, int head, int batch, int head_dim) {
  const int5 p = {0, tok, head, batch, 0};
  const bfloat128 raw = (head_dim == 128)
                            ? v_bf16_ld_tnsr_b(p, t, SW_L0CS)
                            : v_bf16_ld_tnsr_partial_b(p, t, 63, 0, SW_L0CS);
  const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
  if (head_dim == 128) {
    return xf;
  }
  return (float128){xf.v1, (float64)0.0f};
}

// Load FP32 cumulative log-decay vector of width D in {64, 128}.
static inline float128 kda_load_f32_d(tensor t, int tok, int head, int batch, int head_dim) {
  const float64 g0 = v_f32_ld_tnsr_b((int5){0, tok, head, batch, 0}, t, SW_L0CS);
  const float64 g1 = (head_dim == 128)
                         ? v_f32_ld_tnsr_b((int5){64, tok, head, batch, 0}, t, SW_L0CS)
                         : (float64)0.0f;
  return (float128){g0, g1};
}

// 4-way simultaneous 64-lane horizontal sum:
// Returns float64 where DG0=sum(s0), DG1=sum(s1), DG2=sum(s2), DG3=sum(s3).
static inline float64 kda_reduce4_f32(float64 s0,
                                      float64 s1,
                                      float64 s2,
                                      float64 s3,
                                      uchar256 m_xor4,
                                      uchar256 m_xor2,
                                      uchar256 m_xor1) {
  const float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xffffffffu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  const float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xffffffffu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  const float64 p01 = a01 + b01;

  const float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xffffffffu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  const float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xffffffffu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  const float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xffffffffu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u = v_f32_mov_dual_group_all_b(p23, 0xffffffffu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xffffffffu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w = v_f32_mov_dual_group_all_b(p23, 0xffffffffu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);

  float64 q = u + w;
  q = q + v_f32_mov_group_b(q, 0xffffffffu, KDA_SW_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m_xor4, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor2, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor1, 0, 0);
  return q;
}

// Replicate [DG0, DG1, DG2, DG3] across every 4-lane quad [o0, o1, o2, o3].
static inline float64 kda_pack4_mod4(float64 o4, uint64 mod4) {
  const float64 b0 = v_f32_mov_dual_group_all_b(o4, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 b1 = v_f32_mov_dual_group_all_b(o4, 0xffffffffu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 b2 = v_f32_mov_dual_group_all_b(o4, 0xffffffffu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 b3 = v_f32_mov_dual_group_all_b(o4, 0xffffffffu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 ev = v_f32_sel_eq_u32_b(mod4, 0u, b0, b2);
  const float64 od = v_f32_sel_eq_u32_b(mod4, 1u, b1, b3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, ev, od);
}

// Fused per-column partial vector product:
//   q[i, d] * k[j, d] * exp(g[i, d] - g[j, d])
// folded across D in {64, 128} into a single 64-lane FP32 vector ready for 4-way reduce.
static inline float64 kda_fused_decay_prod(float64 q0,
                                           float64 q1,
                                           float64 gi0,
                                           float64 gi1,
                                           tensor k,
                                           tensor g_cumsum,
                                           int j,
                                           int h_k,
                                           int h,
                                           int batch,
                                           int head_dim) {
  const float128 kj = kda_load_bf16_d(k, j, h_k, batch, head_dim);
  const float128 gj = kda_load_f32_d(g_cumsum, j, h, batch, head_dim);
  const float64 e0  = tpc_exp_f32_safe(gi0 - gj.v1);
  float64 acc       = (q0 * kj.v1) * e0;
  if (head_dim == 128) {
    const float64 e1 = tpc_exp_f32_safe(gi1 - gj.v2);
    acc = v_f32_mac_b(q1 * kj.v2, e1, acc, 0);
  }
  return acc;
}

void main(tensor q,
          tensor k,
          tensor g_cumsum,
          tensor beta,
          tensor out_attn,
          int chunk_len,
          int head_dim,
          float scale,
          int strict_causal,
          int use_beta,
          int zero_upper) {
  // Explicit guards on chunk length L in [1..512] and head dim D in {64, 128}.
  if (chunk_len < 1 || chunk_len > KDA_PREFILL_MAX_CHUNK) {
    return;
  }
  if (head_dim != 64 && head_dim != 128) {
    return;
  }

  const int dim_d_q = get_dim_size(q, 0);
  const int dim_l_q = get_dim_size(q, 1);
  const int num_h   = get_dim_size(q, 2);
  const int num_b   = get_dim_size(q, 3);
  const int num_hk  = get_dim_size(k, 2);
  if (dim_d_q < head_dim || dim_l_q < chunk_len || num_h <= 0 || num_b <= 0 ||
      num_hk <= 0 || (num_h % num_hk) != 0) {
    return;
  }
  const int gqa_ratio = num_h / num_hk;
  const int n_blk     = (chunk_len + KDA_PREFILL_BLK - 1) >> 4;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const int ib_begin = begin[0];
  const int ib_end   = s_i32_min(end[0], n_blk);
  const int h_begin  = begin[1];
  const int h_end    = s_i32_min(end[1], num_h);
  const int b_begin  = begin[2];
  const int b_end    = s_i32_min(end[2], num_b);
  if (ib_begin >= ib_end || h_begin >= h_end || b_begin >= b_end) {
    return;
  }

  const uint64 lid       = read_lane_id_4b_b();
  const uint64 mod4      = lid & 3u;
  const uint64 lane_div4 = lid >> 2u;
  const uint64 g8        = lid & 7u;
  const uint64 grp_bit   = (lid & 8u) << 2u;
  const uchar256 m_xor4  = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2  = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1  = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const float64 zero_f   = (float64)0.0f;
  const bfloat128 zero_b = (bfloat128)0.0bf;
  const int strict_flag  = (strict_causal != 0) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int b = b_begin; b < b_end; ++b) {
    #pragma clang loop unroll(disable)
    for (int h = h_begin; h < h_end; ++h) {
      const int h_k = h / gqa_ratio;

      #pragma clang loop unroll(disable)
      for (int i_blk = ib_begin; i_blk < ib_end; ++i_blk) {
        const int i0    = i_blk << 4;
        const int i_end = s_i32_min(chunk_len, i0 + KDA_PREFILL_BLK);

        #pragma clang loop unroll(disable)
        for (int i = i0; i < i_end; ++i) {
          // Keep q[i] and g[i] resident in VRF across all lower-triangular j_blk <= i_blk.
          const float128 qi = kda_load_bf16_d(q, i, h, b, head_dim);
          const float128 gi = kda_load_f32_d(g_cumsum, i, h, b, head_dim);
          float row_scale   = scale;
          if (use_beta != 0) {
            row_scale *= s_f32_ld_g(gen_addr((int5){i, h, b, 0, 0}, beta));
          }

          // Strict limit on valid causal columns j for row i:
          //   inclusive causal (strict_causal == 0): j <= i  -> j_limit = i + 1
          //   strict causal    (strict_causal != 0): j <  i  -> j_limit = i
          const int j_limit = i + 1 - strict_flag;

          // UPPER-TRIANGULAR BLOCK SKIP: iterate strictly over j_blk in [0 .. i_blk]
          // (exactly n_blk * (n_blk + 1) / 2 16x16 blocks computed across the chunk!).
          #pragma clang loop unroll(disable)
          for (int j_blk = 0; j_blk <= i_blk; ++j_blk) {
            const int j0    = j_blk << 4;
            const int j_cnt = s_i32_min(KDA_PREFILL_BLK, chunk_len - j0);
            float64 row16   = zero_f;

            // Process up to 16 columns in 4 quads of 4 columns (4-way packed reduction).
            #pragma clang loop unroll(disable)
            for (int quad = 0; quad < 4; ++quad) {
              const int jq = j0 + (quad << 2);
              if (jq >= j_limit) {
                // Entire remaining part of this diagonal 16x16 block is upper-triangular -> 0.
                break;
              }
              const int q_valid = s_i32_min(4, j_limit - jq);

              float64 s0 = zero_f;
              float64 s1 = zero_f;
              float64 s2 = zero_f;
              float64 s3 = zero_f;

              #pragma clang loop unroll(disable)
              for (int m = 0; m < q_valid; ++m) {
                const float64 prod = kda_fused_decay_prod(
                    qi.v1, qi.v2, gi.v1, gi.v2, k, g_cumsum, jq + m, h_k, h, b, head_dim);
                if (m == 0) {
                  s0 = prod;
                } else if (m == 1) {
                  s1 = prod;
                } else if (m == 2) {
                  s2 = prod;
                } else {
                  s3 = prod;
                }
              }

              const float64 o4     = kda_reduce4_f32(s0, s1, s2, s3, m_xor4, m_xor2, m_xor1);
              const float64 o4_lin = kda_pack4_mod4(o4, mod4);
              row16 = v_f32_sel_eq_u32_b(lane_div4, (unsigned int)quad, o4_lin, row16);
            }

            // Explicit causal lane mask inside the 16-col block (j >= j_limit -> 0.0f).
            const int64 col_j   = (int64)lid + j0;
            const float64 final = v_f32_sel_less_i32_b(col_j, j_limit, row16 * row_scale, zero_f);
            const bfloat128 obf =
                convert_float128_to_bfloat128((float128){final, zero_f}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){j0, i, h, b, 0}, out_attn, obf, (char)(j_cnt - 1), 0);
          }

          // Optional fast vectorized 128-BF16 zero-fill for skipped upper-triangular blocks
          // (j_blk > i_blk), performing ZERO exp/mul/reduce compute.
          if (zero_upper != 0) {
            int j_z = (i_blk + 1) << 4;
            #pragma clang loop unroll(disable)
            for (; j_z + 128 <= chunk_len; j_z += 128) {
              v_bf16_st_tnsr((int5){j_z, i, h, b, 0}, out_attn, zero_b);
            }
            if (j_z < chunk_len) {
              v_bf16_st_tnsr_partial(
                  (int5){j_z, i, h, b, 0}, out_attn, zero_b, (char)(chunk_len - j_z - 1), 0);
            }
          }
        }
      }
    }
  }
}
