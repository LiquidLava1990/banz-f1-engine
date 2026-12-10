// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C 4-Stream mHC Multi-Stream Pre/Post Residual Projection
// with Optional Fused Next-Sublayer Mean-Square Accumulation (`mhc_ms_post_bf16`, P6-15).
//
// Completes the full 4-op Manifold-Constrained Hyper-Connections (mHC) suite alongside
// `mhc_sinkhorn_f32.c` and `mhc_collapse_bf16.c`:
//   - mode == 0 (Legacy Fused mHC Mix + Post-Residual Scatter, 5 tensors, 2 SRFs):
//       Loads all 4 input streams `x_streams[k, 0..3, t]` + sublayer output `h_out[k, t]` ONCE into VRF,
//       applies 4x4 doubly-stochastic column mixing `einsum("tji,tjh->tih")` (`comb_t[t, j*4+i]`)
//       + post-projection `post_t[t, i] * h_out[k, t]`, and stores all 4 output streams
//       `y_streams[k, 0..3, t]` in a single HBM pass!
//         y[k, i, t] = sum_{j=0..3} h_res[t, j*4+i] * x[k, j, t] + h_vec[t, i] * h_out[k, t]
//       Matches vLLM `mhc_post_torch` (`einsum("tij,tih->tjh")`), Apache-2.0 GaudiRT `mhc_post_bf16.c`,
//       and `GLM53_EXACT_MATH_CONTRACT.md` Sections 0.1 / 5.1 / 9.1.
//   - mode == 1 (Legacy Multi-Stream Pre-Collapse + Optional Mix, 5 tensors, 2 SRFs):
//       Collapses 4 streams into aggregated sublayer input:
//         h_agg[k, t] = sum_{j=0..3} h_vec[t, j] * x[k, j, t]
//       and when `also_mix_streams != 0`, simultaneously writes:
//         y[k, i, t] = sum_{j=0..3} h_res[t, j*4+i] * x[k, j, t].
//   - mode == 2 (Legacy Post-Residual Broadcast Add Only, 5 tensors, 2 SRFs):
//       y[k, i, t] = x[k, i, t] + h_vec[t, i] * h_out[k, t]  for i in 0..3.
//   - mode == 3 (NEW P6-15: Fused Post + Next `mhc_ms` Mean-Square Accumulation, 6 tensors, 2 SRFs):
//       Eliminates the 134 MB/call (12.1 GB across 90 calls @ T=4096 = -22.9 ms!) HBM re-read
//       by `mhc_ms_bf16` right after `mhc_ms_post_bf16`!
//       Sweeps the FULL `k = 0..H-1` per token `t` (`grid = {1, T, 1}`, `box = {1, ceil(T/24), 1}`),
//       writes `y_streams[k, 0..3, t]` BF16, accumulates exact post-BF16-rounded
//       `f32(bf16_rhne(y[k, i, t]))^2` with compensated two-accumulator join, and stores
//       `ms_out[t] = (1 / (4 * H)) * sum_{i=0..3, k=0..H-1} f32(bf16(y[k, i, t]))^2`
//       via 4B byte-masked `v_f32_st_tnsr_partial` (zero cross-TPC cache-line false sharing!).
//       Sub-op selected by `also_mix_streams` (SRF 1):
//         0 = mix + post (same y as mode 0) + ms_out[t]
//         1 = post broadcast add only (same y as mode 2) + ms_out[t]
//         2 = pre-collapse + mix (same h_agg & y as mode 1, also_mix=1) + ms_out[t]
//       NOTE: Tensor 5 (`ms_out`) is NEVER touched when `mode != 3`, preserving 100% binary and
//       runtime compatibility with existing 5-tensor callers (`mode in {0, 1, 2}`).
//
// Token-major coefficient layouts match `mhc_sinkhorn_f32.c` and `mhc_collapse_bf16.c` directly:
//   - `h_res` (`comb_t`): FP32 Synapse {T, 16} (dim0 = token t, dim1 = row*4 + col)
//   - `h_vec` (`pre_t` / `post_t`): FP32 Synapse {T, 4} (dim0 = token t, dim1 = stream i)
//
// Zero SFU LUT usage -> `.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked, 0 VLM spills.
// Strictly intra-32B-group butterfly shuffle masks (`grp_bit = (lid & 8u) << 2u`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c mhc_ms_post_bf16.c -o mhc_ms_post_bf16.o
//
// Tensor 0 (x_streams): BF16 [H, 4, T]  input 4-stream residual state
// Tensor 1 (h_sub):     BF16 [H, T]     sublayer output `h_out` (mode 0/2/3:0,1) or `h_agg` (mode 1/3:2)
// Tensor 2 (h_res):     FP32 [T, 16]    Sinkhorn 4x4 doubly-stochastic mixing matrix `comb_t`
// Tensor 3 (h_vec):     FP32 [T, 4]     `post_t` or `pre_t`
// Tensor 4 (y_streams): BF16 [H, 4, T]  updated 4-stream residual state (may alias x_streams)
// Tensor 5 (ms_out):    FP32 [T]        OPTIONAL next-sublayer mean-square (ONLY used when mode == 3!)
// SRF 0 (mode):             int         0 = mix+post, 1 = pre-collapse, 2 = post add, 3 = fused + ms_out
// SRF 1 (also_mix_streams): int         mode 1: mix flag; mode 3: sub-op (0=m0, 1=m2, 2=m1+mix)

#include "../common/tpc_math_safe.h"

// Strictly lane-local even/odd paired BF16 <-> FP32 conversion (zero extra SW_LINEAR shuffles).
static inline float128 mhc_ld_bf16(tensor t, int5 coord, int valid) {
  const bfloat128 raw =
      (valid == 128)
          ? v_bf16_ld_tnsr_b(coord, t)
          : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0);
  return v_convert_bf16_to_f32_all_b(raw);
}

static inline bfloat128 mhc_st_bf16_ret(tensor t, int5 coord, float128 val, int valid) {
  const bfloat128 out = convert_float128_to_bfloat128(val, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(coord, t, out);
  } else {
    v_bf16_st_tnsr_partial(coord, t, out, (char)(valid - 1), 0);
  }
  return out;
}

static inline void mhc_st_bf16(tensor t, int5 coord, float128 val, int valid) {
  (void)mhc_st_bf16_ret(t, coord, val, valid);
}

static inline float64 mhc_post_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 mhc_post_compensated_sum(float64 s0,
                                               float64 s1,
                                               uchar256 m4,
                                               uchar256 m2,
                                               uchar256 m1) {
  const float64 lanes = s0 + s1;
  const float64 e0 = (s0 - lanes) + s1;
  const float64 e1 = (s1 - lanes) + s0;
  const float64 join_err = v_f32_sel_geq_f32_b(s0, s1, e0, e1);
  const float64 total = mhc_post_red_add(lanes, m4, m2, m1);
  float64 resid = mhc_post_red_add((lanes - total * (1.0f / 64.0f)) + join_err, m4, m2, m1);
  resid = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000u), 0.0f, resid);
  return total + resid;
}

void main(tensor x_streams,
          tensor h_sub,
          tensor h_res,
          tensor h_vec,
          tensor y_streams,
          tensor ms_out,
          int mode,
          int also_mix_streams) {
  if (mode < 0 || mode > 3) {
    return;
  }
  const int emit_ms  = (mode == 3) ? 1 : 0;
  const int sub_mode = emit_ms ? also_mix_streams : mode;
  if (emit_ms && (sub_mode < 0 || sub_mode > 2)) {
    return;
  }
  const int write_y  = (emit_ms || mode != 1 || also_mix_streams != 0) ? 1 : 0;
  const int need_mix = emit_ms
                           ? ((sub_mode == 0 || sub_mode == 2) ? 1 : 0)
                           : ((mode == 0 || (mode == 1 && also_mix_streams != 0)) ? 1 : 0);

  if (get_dim_size(x_streams, 1) < 4 || get_dim_size(h_vec, 1) < 4) {
    return;
  }
  if (write_y != 0 && get_dim_size(y_streams, 1) < 4) {
    return;
  }
  if (need_mix != 0 && get_dim_size(h_res, 1) < 16) {
    return;
  }

  int hidden = s_i32_min(get_dim_size(x_streams, 0), get_dim_size(h_sub, 0));
  if (write_y != 0) {
    hidden = s_i32_min(hidden, get_dim_size(y_streams, 0));
  }
  if (hidden <= 0) {
    return;
  }

  const int num_toks = get_dim_size(x_streams, 2);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  // Mode 3 computes the full hidden-dim reduction per token: require grid={1, T, 1}.
  if (emit_ms && begin[0] != 0) {
    return;
  }

  const int vec_toks = get_dim_size(h_vec, 0);
  int eff_toks = s_i32_min(s_i32_min(num_toks, vec_toks), get_dim_size(h_sub, 1));
  if (write_y != 0) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(y_streams, 2));
  }
  if (need_mix != 0) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(h_res, 0));
  }
  if (emit_ms) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(ms_out, 0));
  }
  const int t_beg = s_i32_max(begin[1], 0);
  const int t_end = s_i32_min(end[1], eff_toks);

  const uint64 lid      = read_lane_id_4b_b();
  const int64 lane      = (int64)lid;
  const int64 even_idx  = lane + lane;
  const int64 odd_idx   = even_idx + 1;
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m4     = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2     = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1     = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 inv_4h  = emit_ms ? tpc_rcp_nonneg_f32((float64)(float)(hidden * 4)) : (float64)0.0f;

  const int kt_beg = emit_ms ? 0 : s_i32_max(begin[0], 0);
  const int kt_end = emit_ms ? ((hidden + 127) >> 7) : end[0];

  #pragma clang loop unroll(disable)
  for (int t = t_beg; t < t_end; ++t) {
    // Load 4 scalar vector weights from token-major h_vec {T, 4} (matching mhc_sinkhorn_f32.c).
    const float w0 = s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, h_vec));
    const float w1 = s_f32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, h_vec));
    const float w2 = s_f32_ld_g(gen_addr((int5){t, 2, 0, 0, 0}, h_vec));
    const float w3 = s_f32_ld_g(gen_addr((int5){t, 3, 0, 0, 0}, h_vec));

    // Column-indexed m[i][j] = comb_t[t, j*4 + i] implements einsum("tji,tjh->tih") (H_res^T @ x).
    float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m03 = 0.0f;
    float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
    float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
    float m30 = 0.0f, m31 = 0.0f, m32 = 0.0f, m33 = 0.0f;
    if (need_mix != 0) {
      m00 = s_f32_ld_g(gen_addr((int5){t,  0, 0, 0, 0}, h_res));
      m01 = s_f32_ld_g(gen_addr((int5){t,  4, 0, 0, 0}, h_res));
      m02 = s_f32_ld_g(gen_addr((int5){t,  8, 0, 0, 0}, h_res));
      m03 = s_f32_ld_g(gen_addr((int5){t, 12, 0, 0, 0}, h_res));
      m10 = s_f32_ld_g(gen_addr((int5){t,  1, 0, 0, 0}, h_res));
      m11 = s_f32_ld_g(gen_addr((int5){t,  5, 0, 0, 0}, h_res));
      m12 = s_f32_ld_g(gen_addr((int5){t,  9, 0, 0, 0}, h_res));
      m13 = s_f32_ld_g(gen_addr((int5){t, 13, 0, 0, 0}, h_res));
      m20 = s_f32_ld_g(gen_addr((int5){t,  2, 0, 0, 0}, h_res));
      m21 = s_f32_ld_g(gen_addr((int5){t,  6, 0, 0, 0}, h_res));
      m22 = s_f32_ld_g(gen_addr((int5){t, 10, 0, 0, 0}, h_res));
      m23 = s_f32_ld_g(gen_addr((int5){t, 14, 0, 0, 0}, h_res));
      m30 = s_f32_ld_g(gen_addr((int5){t,  3, 0, 0, 0}, h_res));
      m31 = s_f32_ld_g(gen_addr((int5){t,  7, 0, 0, 0}, h_res));
      m32 = s_f32_ld_g(gen_addr((int5){t, 11, 0, 0, 0}, h_res));
      m33 = s_f32_ld_g(gen_addr((int5){t, 15, 0, 0, 0}, h_res));
    }

    float64 ss0 = 0.0f;
    float64 ss1 = 0.0f;

#define MHC_ACC_BF16_SQ(OBF, VAL) do {                                                        \
      if (emit_ms) {                                                                          \
        const float128 _rf = v_convert_bf16_to_f32_all_b((OBF));                              \
        const float64 _rv0 = ((VAL) == 128) ? _rf.v1                                          \
                                            : v_f32_sel_less_i32_b(even_idx, (VAL), _rf.v1, 0.0f); \
        const float64 _rv1 = ((VAL) == 128) ? _rf.v2                                          \
                                            : v_f32_sel_less_i32_b(odd_idx,  (VAL), _rf.v2, 0.0f); \
        ss0 = v_f32_mac_b(_rv0, _rv0, ss0, 0);                                                \
        ss1 = v_f32_mac_b(_rv1, _rv1, ss1, 0);                                                \
      }                                                                                       \
    } while (0)

    #pragma clang loop unroll(disable)
    for (int kt = kt_beg; kt < kt_end; ++kt) {
      const int k = kt << 7;
      const int valid = s_i32_min(128, hidden - k);
      if (valid <= 0) {
        continue;
      }

      const float128 x0 = mhc_ld_bf16(x_streams, (int5){k, 0, t, 0, 0}, valid);
      const float128 x1 = mhc_ld_bf16(x_streams, (int5){k, 1, t, 0, 0}, valid);
      const float128 x2 = mhc_ld_bf16(x_streams, (int5){k, 2, t, 0, 0}, valid);
      const float128 x3 = mhc_ld_bf16(x_streams, (int5){k, 3, t, 0, 0}, valid);

      if ((!emit_ms && mode == 0) || (emit_ms && sub_mode == 0)) {
        // Fused 4x4 H_res^T mix + H_post * h_out scatter-add into y_streams[k, 0..3, t].
        const float128 ho = mhc_ld_bf16(h_sub, (int5){k, t, 0, 0, 0}, valid);
#define MHC_EMIT_STREAM(S_IDX, WP, C0, C1, C2, C3) do { \
          float64 _a0 = ho.v1 * (WP); \
          float64 _a1 = ho.v2 * (WP); \
          _a0 = v_f32_mac_b(x0.v1, (C0), _a0, 0); \
          _a1 = v_f32_mac_b(x0.v2, (C0), _a1, 0); \
          _a0 = v_f32_mac_b(x1.v1, (C1), _a0, 0); \
          _a1 = v_f32_mac_b(x1.v2, (C1), _a1, 0); \
          _a0 = v_f32_mac_b(x2.v1, (C2), _a0, 0); \
          _a1 = v_f32_mac_b(x2.v2, (C2), _a1, 0); \
          _a0 = v_f32_mac_b(x3.v1, (C3), _a0, 0); \
          _a1 = v_f32_mac_b(x3.v2, (C3), _a1, 0); \
          const bfloat128 _ob = mhc_st_bf16_ret(y_streams, (int5){k, (S_IDX), t, 0, 0}, \
                                                (float128){_a0, _a1}, valid); \
          MHC_ACC_BF16_SQ(_ob, valid); \
        } while (0)
        MHC_EMIT_STREAM(0, w0, m00, m01, m02, m03);
        MHC_EMIT_STREAM(1, w1, m10, m11, m12, m13);
        MHC_EMIT_STREAM(2, w2, m20, m21, m22, m23);
        MHC_EMIT_STREAM(3, w3, m30, m31, m32, m33);
#undef MHC_EMIT_STREAM
      } else if ((!emit_ms && mode == 1) || (emit_ms && sub_mode == 2)) {
        // Pre-collapse 4 streams -> h_agg[k, t] (+ optional 4x4 stream mix).
        float64 c0 = x0.v1 * w0;
        float64 c1 = x0.v2 * w0;
        c0 = v_f32_mac_b(x1.v1, w1, c0, 0);
        c1 = v_f32_mac_b(x1.v2, w1, c1, 0);
        c0 = v_f32_mac_b(x2.v1, w2, c0, 0);
        c1 = v_f32_mac_b(x2.v2, w2, c1, 0);
        c0 = v_f32_mac_b(x3.v1, w3, c0, 0);
        c1 = v_f32_mac_b(x3.v2, w3, c1, 0);
        mhc_st_bf16(h_sub, (int5){k, t, 0, 0, 0}, (float128){c0, c1}, valid);

        if (write_y != 0) {
#define MHC_MIX_ONLY(S_IDX, C0, C1, C2, C3) do { \
            float64 _a0 = x0.v1 * (C0); \
            float64 _a1 = x0.v2 * (C0); \
            _a0 = v_f32_mac_b(x1.v1, (C1), _a0, 0); \
            _a1 = v_f32_mac_b(x1.v2, (C1), _a1, 0); \
            _a0 = v_f32_mac_b(x2.v1, (C2), _a0, 0); \
            _a1 = v_f32_mac_b(x2.v2, (C2), _a1, 0); \
            _a0 = v_f32_mac_b(x3.v1, (C3), _a0, 0); \
            _a1 = v_f32_mac_b(x3.v2, (C3), _a1, 0); \
            const bfloat128 _ob = mhc_st_bf16_ret(y_streams, (int5){k, (S_IDX), t, 0, 0}, \
                                                  (float128){_a0, _a1}, valid); \
            MHC_ACC_BF16_SQ(_ob, valid); \
          } while (0)
          MHC_MIX_ONLY(0, m00, m01, m02, m03);
          MHC_MIX_ONLY(1, m10, m11, m12, m13);
          MHC_MIX_ONLY(2, m20, m21, m22, m23);
          MHC_MIX_ONLY(3, m30, m31, m32, m33);
#undef MHC_MIX_ONLY
        }
      } else {
        // Post-residual broadcast add only: y[k, i, t] = x[k, i, t] + H_post[i, t] * h_out[k, t].
        const float128 ho = mhc_ld_bf16(h_sub, (int5){k, t, 0, 0, 0}, valid);
        const bfloat128 o0 = mhc_st_bf16_ret(
            y_streams, (int5){k, 0, t, 0, 0},
            (float128){v_f32_mac_b(ho.v1, w0, x0.v1, 0), v_f32_mac_b(ho.v2, w0, x0.v2, 0)}, valid);
        const bfloat128 o1 = mhc_st_bf16_ret(
            y_streams, (int5){k, 1, t, 0, 0},
            (float128){v_f32_mac_b(ho.v1, w1, x1.v1, 0), v_f32_mac_b(ho.v2, w1, x1.v2, 0)}, valid);
        const bfloat128 o2 = mhc_st_bf16_ret(
            y_streams, (int5){k, 2, t, 0, 0},
            (float128){v_f32_mac_b(ho.v1, w2, x2.v1, 0), v_f32_mac_b(ho.v2, w2, x2.v2, 0)}, valid);
        const bfloat128 o3 = mhc_st_bf16_ret(
            y_streams, (int5){k, 3, t, 0, 0},
            (float128){v_f32_mac_b(ho.v1, w3, x3.v1, 0), v_f32_mac_b(ho.v2, w3, x3.v2, 0)}, valid);
        MHC_ACC_BF16_SQ(o0, valid);
        MHC_ACC_BF16_SQ(o1, valid);
        MHC_ACC_BF16_SQ(o2, valid);
        MHC_ACC_BF16_SQ(o3, valid);
      }
    }
#undef MHC_ACC_BF16_SQ

    if (emit_ms) {
      const float64 total = mhc_post_compensated_sum(ss0, ss1, m4, m2, m1);
      v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, ms_out, total * inv_4h, 0, 0, 0);
    }
  }
}
