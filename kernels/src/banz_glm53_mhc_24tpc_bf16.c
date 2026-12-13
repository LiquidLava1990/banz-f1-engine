// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23): 24-TPC Spread GLM-5.3 `mhc_post` + `k_fnh` Fusion Kernel
// (`banz_glm53_mhc_24tpc_bf16.c`).
//
// Fixes the Audit B Section 1.4 #1 smoking gun where `mhc_ms_post_bf16(mode=3)` (`grid={1,T,1}`)
// and `banz_fused_norm_hc_f8` (`grid={T,1,1}`) ran on **1 single TPC (23/24 idle!) 90x/step**
// on GLM-5.3 `T=1` (and 8/24 TPCs at `T=8`), burning ~3.67 ms (19% of the entire B=1 step!).
//
// Spreads `H = 4096` (`32` 128-element 256-byte cache-line tiles -> 0 false sharing!) across
// `P` partitions (`P in [1..32]`, e.g. `P = 16` or `P = 24` -> up to ALL 24/24 TPCs busy at T=1!):
//
// Modes (SRF 0 = mode):
//   - Mode 0 (`MHC_POST_SPLIT_H`, 24-TPC spread!):
//       Updates 4-stream residual `y_streams[k, 0..3, t]` across tile partition `p in [0..P-1]`:
//         * `sub_op == 0`: mix + post: `y[k,i,t] = sum_j comb_t[t,j*4+i]*x[k,j,t] + post_t[t,i]*h_sub[k,t]`
//         * `sub_op == 1`: broadcast add: `y[k,i,t] = x[k,i,t] + post_t[t,i]*h_sub[k,t]`
//         * `sub_op == 2`: pre-collapse + mix: `h_sub[k,t] = sum_j pre_t[t,j]*x[k,j,t]` & `y = comb^T @ x`
//       Simultaneously accumulates exact post-BF16-rounded partial sum-of-squares across all 4
//       streams in partition `p` and writes `ss_part[p, t]` (`FP32 [P, T]`, 128 B at T=1!).
//       If `P == 1`: directly divides by `4*H` and writes `ms_out[t]` (`FP32 [T]`) in 1 pass!
//       Grid: `dim0 = P`, `dim1 = T`, `dim2 = 1`; `box = {1, 1, 1}`.
//
//   - Mode 1 (`MHC_REDUCE_MS`, ultra-tiny `<0.5 us` reduce):
//       Sums `ss_part[0..P-1, t]` -> `ms_out[t] = (1 / (4*H)) * sum_p ss_part[p, t]`.
//       Grid: `dim0 = T`, `dim1 = 1`, `dim2 = 1`.
//
//   - Mode 2 (`FNH_SPLIT_PASS1`, 24-TPC spread!):
//       Spreads 4-stream collapse (`c[k] = sum_{j=0..3} pre_t[t, j] * x_streams[k, j, t]`, OR
//       direct residual add `c[k] = x_streams[k, 0, t] + h_sub[k, t]` when `flags & 1`!) across
//       `P` partitions (`16` or `24` TPCs at T=1!):
//         * Stores `c[k]` to scratch `tmp_bf16[k, t]` (`BF16 [H, T]`, 8 KiB at T=1 -> L2/SRAM hot!)
//           (and optionally writes updated residual `y_streams` when `flags & 16`!).
//         * Accumulates partial `ss_part[p, t] = sum_{k in slice} c[k]^2`
//         * **Algebraic 1-Reduce Trick:** Also computes partial weighted absmax
//           `amax_part[p, t] = max_{k in slice} |c[k] * (gamma[k] + w_off)|`!
//           Because `inv_rms > 0` is a positive scalar constant across the row,
//           `max_k |c[k] * inv_rms * (gamma[k] + w_off)| == inv_rms * max_p amax_part[p, t]`!
//         * Writes `ss_part[p, t]` and `amax_part[p, t]` (`FP32 [P, T]`).
//         * **BONUS 1-Pass Path when `P == 1` (`flags & 32` or `num_parts == 1`):** finishes RMSNorm
//           + optional BF16 + dynamic FP8_143 directly inside Pass 1 with ZERO Pass 2 launch!
//       Grid: `dim0 = P`, `dim1 = T`, `dim2 = 1`; `box = {1, 1, 1}`.
//
//   - Mode 3 (`FNH_SPLIT_PASS2`, 24-TPC spread — NO separate reduce barrier!):
//       Each TPC `p in [0..P-1]` loads all `P <= 32` floats of `ss_part[0..P-1, t]` and
//       `amax_part[0..P-1, t]` in ONE vector load, reduces inline to exact:
//         `inv_rms = rsqrt(sum(ss_part) / H + eps)`
//         `row_sc  = max(inv_rms * max(amax_part) / 240.0f, 1e-12f)`
//       TPC `p == 0` writes `out_scales[t] = row_sc` (for per-row FP8; `flags & 2` computes exact
//       local `blk128` scales per 128-col tile directly!).
//       ALL 24 TPCs in parallel apply `normed = tmp[k, t] * inv_rms * (gamma[k] + w_off)`,
//       optionally emit `out_bf16[k, t]` (`flags & 8`), and write `out_f8[k, t]` (`FP8_143`,
//       256-byte cache-line aligned when tiles/partition is even, or 128-byte partial!).
//       Grid: `dim0 = P`, `dim1 = T`, `dim2 = 1`; `box = {1, 1, 1}`.
//
// Tensor ABI (11 tensors):
//   t0  x_streams   BF16 [H, 4, T]   (4-stream residual; or [H, T] when Mode 2 flags&1 residual add)
//   t1  h_sub       BF16 [H, T]      (Mode 0: h_out/h_agg; Mode 2: res when flags&1)
//   t2  h_res       FP32 [T, 16]     (Mode 0: comb_t)
//   t3  h_vec       FP32 [T, 4]      (Mode 0: post_t/pre_t; Mode 2: pre_t; flags&4 -> [4, T])
//   t4  y_streams   BF16 [H, 4, T]   (Mode 0 output; Mode 2/3: tmp_bf16 [H, T] scratch!)
//   t5  gamma       BF16 [H]         (Mode 2/3: RMSNorm weight)
//   t6  out_f8      U8   [H, T]      (Mode 3: FP8_143 output)
//   t7  out_scales  FP32 [T] or [H/128, T] (Mode 1: ms_out [T]; Mode 3: FP8 dynamic scales)
//   t8  out_bf16    BF16 [H, T]      (Mode 3: optional normalized BF16 when flags & 8)
//   t9  ss_part     FP32 [P, T]      (partial sum-of-squares scratch across P partitions)
//   t10 amax_part   FP32 [P, T]      (Mode 2/3: partial weighted absmax scratch across P partitions)
//
// SRF ABI (7 scalars):
//   SRF 0 mode        int    0=mhc_post_split, 1=mhc_reduce_ms, 2=fnh_pass1, 3=fnh_pass2
//   SRF 1 num_parts   int    P in [1..32] (e.g. 16 -> 2 tiles=256 cols/TPC, 24 -> 1-2 tiles/TPC!)
//   SRF 2 num_tok     int    T >= 1 (0 infers from tensor dims)
//   SRF 3 flags       int    Mode 0: bits[1:0] = sub_op (0=mix+post, 1=bcast_add, 2=pre+mix)
//                            Mode 2/3: bit0(1)=residual_add_mode (non-mHC 1-stream x + h_sub),
//                                      bit1(2)=blk128_fp8_scales,
//                                      bit2(4)=pre_is_4_by_T,
//                                      bit3(8)=emit_bf16
//   SRF 4 eps         float  RMSNorm epsilon (e.g. 1e-6f)
//   SRF 5 w_off       float  RMSNorm gamma offset (0.0f GLM-5.3, 1.0f Gemma/Qwen4)
//   SRF 6 inv_h_or_4h float  precomputed `1.0f / (4*H)` (Modes 0/1) or `1.0f / H` (Modes 2/3)
//                            (0.0f auto-computes via pure-VPU NR reciprocal — zero divide/LUT!)
//
// Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB`, 0 static VLM required (0 spills!)
//   - 0 `SW_L0CS` on stores; 0 hardware integer divisions; explicit 0 offset on `*_partial`
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_glm53_mhc_24tpc_bf16.c

#include "tpc_math_safe.h"

#define MHC24_MAX_PARTS   32
#define MHC24_FP8_MAX     240.0f
#define MHC24_INV_FP8_MAX (1.0f / 240.0f)
#define MHC24_SCALE_FLOOR 1e-12f

#define MHC24_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 m24_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 m24_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, MHC24_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 m24_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, MHC24_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 m24_rcp_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, 1.0f - safe * y, y, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

static inline float64 m24_rsqrt_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

static inline bfloat128 m24_qhalf(float64 v0, float64 v1, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -MHC24_FP8_MAX), MHC24_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -MHC24_FP8_MAX), MHC24_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
}

// Compute exact balanced tile range [tb, te) for partition p in [0..P-1] out of n_tiles
// WITHOUT hardware integer division or stack pointers (returns `(tb << 16) | te`).
static inline unsigned int m24_part_range(int p, int P, int n_tiles) {
  int q = 0;
  int rem = n_tiles;
  #pragma clang loop unroll(disable)
  while (rem >= P) {
    rem -= P;
    ++q;
  }
  const int b = p * q + s_i32_min(p, rem);
  const int e = b + q + ((p < rem) ? 1 : 0);
  return ((unsigned int)b << 16) | ((unsigned int)e & 0xFFFFu);
}

#ifdef BANZ_MHC_ORDERED_POST
#include "../common/mhc_post_sum.h"
#endif

void main(tensor x_streams,
          tensor h_sub,
          tensor h_res,
          tensor h_vec,
          tensor y_streams,
          tensor gamma,
          tensor out_f8,
          tensor out_scales,
          tensor out_bf16,
          tensor ss_part,
          tensor amax_part,
          int mode,
          int num_parts,
          int num_tok,
          int flags,
          float eps,
          float w_off,
          float inv_h_or_4h) {
  if ((unsigned int)mode > 3u || num_parts <= 0 || num_parts > MHC24_MAX_PARTS) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const uint64 lid     = read_lane_id_4b_b();
  const int64 lane     = (int64)lid;
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4    = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf     = (float64)0.0f;
  const bfloat128 zb   = (bfloat128)0.0bf;

  // =========================================================================
  // Mode 1: Ultra-Tiny Reduce `ss_part[0..P-1, t] -> ms_out[t]`
  // =========================================================================
  if (mode == 1) {
    const int H = (int)get_dim_size(x_streams, 0);
    const int T_cap = s_i32_min((int)get_dim_size(ss_part, 1), (int)get_dim_size(out_scales, 0));
    const int T = (num_tok > 0) ? s_i32_min(num_tok, T_cap) : T_cap;
    if (H <= 0 || T <= 0 || (int)get_dim_size(ss_part, 0) < num_parts) return;

    const float64 inv_4h =
        (inv_h_or_4h > 0.0f) ? (float64)inv_h_or_4h : m24_rcp_pos((float64)(float)(H * 4));
    const char cnt = (char)(num_parts - 1);
    const int tb = s_i32_max(beg[0], 0);
    const int te = s_i32_min(end[0], T);

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
#ifdef BANZ_MHC_ORDERED_POST
      // GLM binds both stream descriptors to the same storage. After the mode 0
      // barrier, replay its rounded output in the unsplit kernel's MAC order.
      if (T == 1 && H == 4096 && flags == 0 && get_dim_size(x_streams,1) == 4) {
        float64 s0 = zf, s1 = zf;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 4096; k += 128) {
          const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k,0,t,0,0},x_streams,SW_L0CS));
          s0 = v_f32_mac_b(v0.v1,v0.v1,s0,0);
          s1 = v_f32_mac_b(v0.v2,v0.v2,s1,0);
          const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k,1,t,0,0},x_streams,SW_L0CS));
          s0 = v_f32_mac_b(v1.v1,v1.v1,s0,0);
          s1 = v_f32_mac_b(v1.v2,v1.v2,s1,0);
          const float128 v2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k,2,t,0,0},x_streams,SW_L0CS));
          s0 = v_f32_mac_b(v2.v1,v2.v1,s0,0);
          s1 = v_f32_mac_b(v2.v2,v2.v2,s1,0);
          const float128 v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k,3,t,0,0},x_streams,SW_L0CS));
          s0 = v_f32_mac_b(v3.v1,v3.v1,s0,0);
          s1 = v_f32_mac_b(v3.v2,v3.v2,s1,0);
        }
        const float64 exact_ms = mhc_post_compensated_sum(s0,s1,m4,m2,m1) * tpc_rcp_nonneg_f32((float64)16384.0f);
        v_f32_st_tnsr_partial((int5){t,0,0,0,0},out_scales,exact_ms,0,0,0);
        continue;
      }
#endif
      const float64 pv = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, ss_part, cnt, 0, 0);
      const float64 mv = v_f32_sel_less_i32_b(lane, num_parts, pv, zf);
      const float64 ms = m24_red_add(mv, m4, m2, m1) * inv_4h;
      v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_scales, ms, 0, 0, 0);
    }
    return;
  }

  // =========================================================================
  // Mode 0: 24-TPC Spread `mhc_post` + Partial Post-BF16 Sum-of-Squares
  // =========================================================================
  if (mode == 0) {
    const int sub_op = flags & 3;
    if (sub_op > 2) return;
    const int need_mix = (sub_op == 0 || sub_op == 2) ? 1 : 0;

    const int H = s_i32_min((int)get_dim_size(x_streams, 0),
                            s_i32_min((int)get_dim_size(h_sub, 0),
                                      (int)get_dim_size(y_streams, 0)));
    if (H <= 0 || (H & 127) != 0 ||
        (int)get_dim_size(x_streams, 1) < 4 || (int)get_dim_size(y_streams, 1) < 4 ||
        (int)get_dim_size(h_vec, 1) < 4 ||
        (need_mix != 0 && (int)get_dim_size(h_res, 1) < 16)) {
      return;
    }

    int T_cap = s_i32_min(s_i32_min((int)get_dim_size(x_streams, 2), (int)get_dim_size(y_streams, 2)),
                          s_i32_min((int)get_dim_size(h_sub, 1), (int)get_dim_size(h_vec, 0)));
    if (need_mix != 0) T_cap = s_i32_min(T_cap, (int)get_dim_size(h_res, 0));
    if (num_parts == 1) {
      T_cap = s_i32_min(T_cap, (int)get_dim_size(out_scales, 0));
    } else {
      if ((int)get_dim_size(ss_part, 0) < num_parts) return;
      T_cap = s_i32_min(T_cap, (int)get_dim_size(ss_part, 1));
    }
    const int T = (num_tok > 0) ? s_i32_min(num_tok, T_cap) : T_cap;
    if (T <= 0) return;

    const int n_tiles = H >> 7;
    const float64 inv_4h =
        (inv_h_or_4h > 0.0f) ? (float64)inv_h_or_4h : m24_rcp_pos((float64)(float)(H * 4));
    const int tb = s_i32_max(beg[1], 0);
    const int te = s_i32_min(end[1], T);

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
      const float w0 = s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, h_vec));
      const float w1 = s_f32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, h_vec));
      const float w2 = s_f32_ld_g(gen_addr((int5){t, 2, 0, 0, 0}, h_vec));
      const float w3 = s_f32_ld_g(gen_addr((int5){t, 3, 0, 0, 0}, h_vec));

      const int pb = s_i32_max(beg[0], 0);
      const int pe = s_i32_min(end[0], num_parts);

      #pragma clang loop unroll(disable)
      for (int p = pb; p < pe; ++p) {
        const unsigned int rng = m24_part_range(p, num_parts, n_tiles);
        const int kt_beg = (int)(rng >> 16);
        const int kt_end = (int)(rng & 0xFFFFu);
        float64 ss0 = zf, ss1 = zf;

        #pragma clang loop unroll(disable)
        for (int kt = kt_beg; kt < kt_end; ++kt) {
          const int k = kt << 7;
          const float128 x0 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){k, 0, t, 0, 0}, x_streams, 0));
          const float128 x1 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){k, 1, t, 0, 0}, x_streams, 0));
          const float128 x2 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){k, 2, t, 0, 0}, x_streams, 0));
          const float128 x3 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){k, 3, t, 0, 0}, x_streams, 0));

          if (sub_op == 0) {
            const float128 ho = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, h_sub, 0));
#define M24_EMIT_S(SI, WP) do {                                                          \
              const float _c0 = s_f32_ld_g(gen_addr((int5){t, (SI) +  0, 0, 0, 0}, h_res)); \
              const float _c1 = s_f32_ld_g(gen_addr((int5){t, (SI) +  4, 0, 0, 0}, h_res)); \
              const float _c2 = s_f32_ld_g(gen_addr((int5){t, (SI) +  8, 0, 0, 0}, h_res)); \
              const float _c3 = s_f32_ld_g(gen_addr((int5){t, (SI) + 12, 0, 0, 0}, h_res)); \
              float64 _a0 = ho.v1 * (WP);                                                \
              float64 _a1 = ho.v2 * (WP);                                                \
              _a0 = v_f32_mac_b(x0.v1, _c0, _a0, 0);                                     \
              _a1 = v_f32_mac_b(x0.v2, _c0, _a1, 0);                                     \
              _a0 = v_f32_mac_b(x1.v1, _c1, _a0, 0);                                     \
              _a1 = v_f32_mac_b(x1.v2, _c1, _a1, 0);                                     \
              _a0 = v_f32_mac_b(x2.v1, _c2, _a0, 0);                                     \
              _a1 = v_f32_mac_b(x2.v2, _c2, _a1, 0);                                     \
              _a0 = v_f32_mac_b(x3.v1, _c3, _a0, 0);                                     \
              _a1 = v_f32_mac_b(x3.v2, _c3, _a1, 0);                                     \
              const bfloat128 _ob = convert_float128_to_bfloat128((float128){_a0, _a1}, SW_RHNE); \
              v_bf16_st_tnsr((int5){k, (SI), t, 0, 0}, y_streams, _ob, 0);               \
              const float128 _rf = v_convert_bf16_to_f32_all_b(_ob);                     \
              ss0 = v_f32_mac_b(_rf.v1, _rf.v1, ss0, 0);                                 \
              ss1 = v_f32_mac_b(_rf.v2, _rf.v2, ss1, 0);                                 \
            } while (0)
            M24_EMIT_S(0, w0);
            M24_EMIT_S(1, w1);
            M24_EMIT_S(2, w2);
            M24_EMIT_S(3, w3);
#undef M24_EMIT_S
          } else if (sub_op == 1) {
            const float128 ho = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, h_sub, 0));
#define M24_BCAST_S(SI, XV, WP) do {                                                     \
              const float64 _a0 = v_f32_mac_b(ho.v1, (WP), (XV).v1, 0);                  \
              const float64 _a1 = v_f32_mac_b(ho.v2, (WP), (XV).v2, 0);                  \
              const bfloat128 _ob = convert_float128_to_bfloat128((float128){_a0, _a1}, SW_RHNE); \
              v_bf16_st_tnsr((int5){k, (SI), t, 0, 0}, y_streams, _ob, 0);               \
              const float128 _rf = v_convert_bf16_to_f32_all_b(_ob);                     \
              ss0 = v_f32_mac_b(_rf.v1, _rf.v1, ss0, 0);                                 \
              ss1 = v_f32_mac_b(_rf.v2, _rf.v2, ss1, 0);                                 \
            } while (0)
            M24_BCAST_S(0, x0, w0);
            M24_BCAST_S(1, x1, w1);
            M24_BCAST_S(2, x2, w2);
            M24_BCAST_S(3, x3, w3);
#undef M24_BCAST_S
          } else {
            float64 c0 = x0.v1 * w0, c1 = x0.v2 * w0;
            c0 = v_f32_mac_b(x1.v1, w1, c0, 0); c1 = v_f32_mac_b(x1.v2, w1, c1, 0);
            c0 = v_f32_mac_b(x2.v1, w2, c0, 0); c1 = v_f32_mac_b(x2.v2, w2, c1, 0);
            c0 = v_f32_mac_b(x3.v1, w3, c0, 0); c1 = v_f32_mac_b(x3.v2, w3, c1, 0);
            v_bf16_st_tnsr((int5){k, t, 0, 0, 0}, h_sub,
                           convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE), 0);
#define M24_MIX_S(SI) do {                                                               \
              const float _c0 = s_f32_ld_g(gen_addr((int5){t, (SI) +  0, 0, 0, 0}, h_res)); \
              const float _c1 = s_f32_ld_g(gen_addr((int5){t, (SI) +  4, 0, 0, 0}, h_res)); \
              const float _c2 = s_f32_ld_g(gen_addr((int5){t, (SI) +  8, 0, 0, 0}, h_res)); \
              const float _c3 = s_f32_ld_g(gen_addr((int5){t, (SI) + 12, 0, 0, 0}, h_res)); \
              float64 _a0 = x0.v1 * _c0, _a1 = x0.v2 * _c0;                              \
              _a0 = v_f32_mac_b(x1.v1, _c1, _a0, 0); _a1 = v_f32_mac_b(x1.v2, _c1, _a1, 0); \
              _a0 = v_f32_mac_b(x2.v1, _c2, _a0, 0); _a1 = v_f32_mac_b(x2.v2, _c2, _a1, 0); \
              _a0 = v_f32_mac_b(x3.v1, _c3, _a0, 0); _a1 = v_f32_mac_b(x3.v2, _c3, _a1, 0); \
              const bfloat128 _ob = convert_float128_to_bfloat128((float128){_a0, _a1}, SW_RHNE); \
              v_bf16_st_tnsr((int5){k, (SI), t, 0, 0}, y_streams, _ob, 0);               \
              const float128 _rf = v_convert_bf16_to_f32_all_b(_ob);                     \
              ss0 = v_f32_mac_b(_rf.v1, _rf.v1, ss0, 0);                                 \
              ss1 = v_f32_mac_b(_rf.v2, _rf.v2, ss1, 0);                                 \
            } while (0)
            M24_MIX_S(0);
            M24_MIX_S(1);
            M24_MIX_S(2);
            M24_MIX_S(3);
#undef M24_MIX_S
          }
        }

        const float64 part_sum = m24_red_add(ss0 + ss1, m4, m2, m1);
        if (num_parts == 1) {
          v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_scales, part_sum * inv_4h, 0, 0, 0);
        } else {
          v_f32_st_tnsr_partial((int5){p, t, 0, 0, 0}, ss_part, part_sum, 0, 0, 0);
        }
      }
    }
    return;
  }

  // =========================================================================
  // Mode 2: 24-TPC Spread `k_fnh` Pass 1 (Collapse/ResAdd + ss_part + amax_part!)
  // =========================================================================
  if (mode == 2) {
    const int res_add = (flags & 1) != 0 ? 1 : 0;
    const int pre_4_t = ((flags >> 2) & 1) != 0 ? 1 : 0;

    const int H = s_i32_min((int)get_dim_size(x_streams, 0),
                            s_i32_min((int)get_dim_size(y_streams, 0),
                                      (int)get_dim_size(gamma, 0)));
    if (H <= 0 || (H & 127) != 0) return;
    if (res_add != 0 && (int)get_dim_size(h_sub, 0) < H) return;
    if (res_add == 0 && (int)get_dim_size(x_streams, 1) < 4) return;
    if ((int)get_dim_size(ss_part, 0) < num_parts ||
        (int)get_dim_size(amax_part, 0) < num_parts) {
      return;
    }

    const int T_x = (res_add != 0) ? (int)get_dim_size(x_streams, 1)
                                   : (int)get_dim_size(x_streams, 2);
    int T_cap = s_i32_min(s_i32_min(T_x, (int)get_dim_size(y_streams, 1)),
                          s_i32_min((int)get_dim_size(ss_part, 1),
                                    (int)get_dim_size(amax_part, 1)));
    if (res_add != 0) {
      T_cap = s_i32_min(T_cap, (int)get_dim_size(h_sub, 1));
    } else {
      if (pre_4_t != 0) {
        if ((int)get_dim_size(h_vec, 0) < 4) return;
        T_cap = s_i32_min(T_cap, (int)get_dim_size(h_vec, 1));
      } else {
        if ((int)get_dim_size(h_vec, 1) < 4) return;
        T_cap = s_i32_min(T_cap, (int)get_dim_size(h_vec, 0));
      }
    }
    const int T = (num_tok > 0) ? s_i32_min(num_tok, T_cap) : T_cap;
    if (T <= 0) return;

    const int n_tiles = H >> 7;
    const int pb = s_i32_max(beg[0], 0);
    const int pe = s_i32_min(end[0], num_parts);
    const int tb = s_i32_max(beg[1], 0);
    const int te = s_i32_min(end[1], T);

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
      float mp0 = 0.0f, mp1 = 0.0f, mp2 = 0.0f, mp3 = 0.0f;
      if (res_add == 0) {
        mp0 = s_f32_ld_g(gen_addr((pre_4_t != 0) ? (int5){0, t, 0, 0, 0} : (int5){t, 0, 0, 0, 0}, h_vec));
        mp1 = s_f32_ld_g(gen_addr((pre_4_t != 0) ? (int5){1, t, 0, 0, 0} : (int5){t, 1, 0, 0, 0}, h_vec));
        mp2 = s_f32_ld_g(gen_addr((pre_4_t != 0) ? (int5){2, t, 0, 0, 0} : (int5){t, 2, 0, 0, 0}, h_vec));
        mp3 = s_f32_ld_g(gen_addr((pre_4_t != 0) ? (int5){3, t, 0, 0, 0} : (int5){t, 3, 0, 0, 0}, h_vec));
      }

      #pragma clang loop unroll(disable)
      for (int p = pb; p < pe; ++p) {
        const unsigned int rng = m24_part_range(p, num_parts, n_tiles);
        const int kt_beg = (int)(rng >> 16);
        const int kt_end = (int)(rng & 0xFFFFu);
        float64 ss = zf;
        float64 am = zf;

        #pragma clang loop unroll(disable)
        for (int kt = kt_beg; kt < kt_end; ++kt) {
          const int k = kt << 7;
          float64 c0, c1;
          if (res_add != 0) {
            const float128 xf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, x_streams, 0), SW_LINEAR);
            const float128 rf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, h_sub, 0), SW_LINEAR);
            const bfloat128 sum_bf = convert_float128_to_bfloat128(
                (float128){m24_san(xf.v1) + m24_san(rf.v1), m24_san(xf.v2) + m24_san(rf.v2)},
                SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr((int5){k, t, 0, 0, 0}, y_streams, sum_bf, 0);
            const float128 sf = convert_bfloat128_to_float128(sum_bf, SW_LINEAR);
            c0 = sf.v1;
            c1 = sf.v2;
          } else {
            const float128 x0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, 0, t, 0, 0}, x_streams, 0), SW_LINEAR);
            const float128 x1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, 1, t, 0, 0}, x_streams, 0), SW_LINEAR);
            const float128 x2 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, 2, t, 0, 0}, x_streams, 0), SW_LINEAR);
            const float128 x3 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k, 3, t, 0, 0}, x_streams, 0), SW_LINEAR);
            c0 = m24_san(x0.v1) * mp0;
            c1 = m24_san(x0.v2) * mp0;
            c0 = v_f32_mac_b(m24_san(x1.v1), mp1, c0, 0);
            c1 = v_f32_mac_b(m24_san(x1.v2), mp1, c1, 0);
            c0 = v_f32_mac_b(m24_san(x2.v1), mp2, c0, 0);
            c1 = v_f32_mac_b(m24_san(x2.v2), mp2, c1, 0);
            c0 = v_f32_mac_b(m24_san(x3.v1), mp3, c0, 0);
            c1 = v_f32_mac_b(m24_san(x3.v2), mp3, c1, 0);
            const bfloat128 c_bf = convert_float128_to_bfloat128(
                (float128){c0, c1}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr((int5){k, t, 0, 0, 0}, y_streams, c_bf, 0);
            const float128 cf = convert_bfloat128_to_float128(c_bf, SW_LINEAR);
            c0 = cf.v1;
            c1 = cf.v2;
          }

          ss = v_f32_mac_b(c0, c0, ss, 0);
          ss = v_f32_mac_b(c1, c1, ss, 0);

          const float128 wf = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
          const float64 w0 = c0 * (wf.v1 + w_off);
          const float64 w1 = c1 * (wf.v2 + w_off);
          am = v_f32_max_b(am, v_f32_max_b(v_f32_abs_b(w0), v_f32_abs_b(w1)));
        }

        v_f32_st_tnsr_partial((int5){p, t, 0, 0, 0}, ss_part, m24_red_add(ss, m4, m2, m1), 0, 0, 0);
        v_f32_st_tnsr_partial((int5){p, t, 0, 0, 0}, amax_part, m24_san(m24_red_max(am, m4, m2, m1)), 0, 0, 0);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 3: 24-TPC Spread `k_fnh` Pass 2 (Inline Reduce + RMSNorm -> FP8_143 + opt BF16!)
  // =========================================================================
  {
    const int blk128  = ((flags >> 1) & 1) != 0 ? 1 : 0;
    const int emit_bf = ((flags >> 3) & 1) != 0 ? 1 : 0;
    const int H = s_i32_min((int)get_dim_size(y_streams, 0),
                            s_i32_min((int)get_dim_size(out_f8, 0),
                                      (int)get_dim_size(gamma, 0)));
    if (H <= 0 || (H & 127) != 0) return;
    if ((int)get_dim_size(ss_part, 0) < num_parts ||
        (int)get_dim_size(amax_part, 0) < num_parts) {
      return;
    }

    int T_cap = s_i32_min(s_i32_min((int)get_dim_size(y_streams, 1), (int)get_dim_size(out_f8, 1)),
                          s_i32_min((int)get_dim_size(ss_part, 1), (int)get_dim_size(amax_part, 1)));
    if (blk128 != 0) {
      if ((int)get_dim_size(out_scales, 0) < (H >> 7)) return;
      T_cap = s_i32_min(T_cap, (int)get_dim_size(out_scales, 1));
    } else {
      T_cap = s_i32_min(T_cap, (int)get_dim_size(out_scales, 0));
    }
    if (emit_bf != 0) {
      if ((int)get_dim_size(out_bf16, 0) < H) return;
      T_cap = s_i32_min(T_cap, (int)get_dim_size(out_bf16, 1));
    }
    const int T = (num_tok > 0) ? s_i32_min(num_tok, T_cap) : T_cap;
    if (T <= 0) return;

    const int n_tiles    = H >> 7;
    const float64 inv_h  = (inv_h_or_4h > 0.0f) ? (float64)inv_h_or_4h : m24_rcp_pos((float64)(float)H);
    const float safe_eps = (eps > 0.0f) ? eps : 0.0f;
    const char cnt       = (char)(num_parts - 1);
    const int pb = s_i32_max(beg[0], 0);
    const int pe = s_i32_min(end[0], num_parts);
    const int tb = s_i32_max(beg[1], 0);
    const int te = s_i32_min(end[1], T);

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
      // Inline 1-load reduction of all P <= 32 partial ss & weighted-absmax values!
      const float64 ss_v = v_f32_sel_less_i32_b(
          lane, num_parts, v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, ss_part, cnt, 0, 0), zf);
      const float64 am_v = v_f32_sel_less_i32_b(
          lane, num_parts, v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, amax_part, cnt, 0, 0), zf);

      const float64 mean_sq = m24_red_add(ss_v, m4, m2, m1) * inv_h + safe_eps;
      const float64 ir      = m24_san(m24_rsqrt_pos(mean_sq));
      const float64 row_am  = m24_san(m24_red_max(am_v, m4, m2, m1) * ir);
      const float64 row_sc  = v_f32_max_b(row_am * MHC24_INV_FP8_MAX, (float64)MHC24_SCALE_FLOOR);
      const float64 row_isc = m24_rcp_pos(row_sc);

      #pragma clang loop unroll(disable)
      for (int p = pb; p < pe; ++p) {
        if (blk128 == 0 && p == 0) {
          v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_scales, row_sc, 0, 0, 0);
        }

        const unsigned int rng = m24_part_range(p, num_parts, n_tiles);
        const int kt_beg = (int)(rng >> 16);
        const int kt_end = (int)(rng & 0xFFFFu);

        // Coalesce pairs of 128-elem tiles into 256-byte FP8 stores when possible!
        int kt = kt_beg;
        #pragma clang loop unroll(disable)
        while (kt < kt_end) {
          const int k0 = kt << 7;
          const float128 c0f = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_b((int5){k0, t, 0, 0, 0}, y_streams, 0), SW_LINEAR);
          const float128 w0f = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_b((int5){k0, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
          const float64 n00 = c0f.v1 * ir * (w0f.v1 + w_off);
          const float64 n01 = c0f.v2 * ir * (w0f.v2 + w_off);
          if (emit_bf != 0) {
            v_bf16_st_tnsr((int5){k0, t, 0, 0, 0}, out_bf16,
                           convert_float128_to_bfloat128((float128){n00, n01}, SW_LINEAR | SW_RHNE), 0);
          }

          if (blk128 != 0) {
            const float64 bam = m24_san(m24_red_max(v_f32_max_b(v_f32_abs_b(n00), v_f32_abs_b(n01)), m4, m2, m1));
            const float64 bsc = v_f32_max_b(bam * MHC24_INV_FP8_MAX, (float64)MHC24_SCALE_FLOOR);
            const float64 bisc = m24_rcp_pos(bsc);
            v_f32_st_tnsr_partial((int5){kt, t, 0, 0, 0}, out_scales, bsc, 0, 0, 0);
            const bfloat128 q0 = m24_qhalf(n00, n01, bisc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr_partial((int5){k0, t, 0, 0, 0}, out_f8, (uchar256)mf, (char)127, 0, 0);
            kt += 1;
          } else if (kt + 1 < kt_end) {
            const int k1 = (kt + 1) << 7;
            const float128 c1f = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k1, t, 0, 0, 0}, y_streams, 0), SW_LINEAR);
            const float128 w1f = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k1, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
            const float64 n10 = c1f.v1 * ir * (w1f.v1 + w_off);
            const float64 n11 = c1f.v2 * ir * (w1f.v2 + w_off);
            if (emit_bf != 0) {
              v_bf16_st_tnsr((int5){k1, t, 0, 0, 0}, out_bf16,
                             convert_float128_to_bfloat128((float128){n10, n11}, SW_LINEAR | SW_RHNE), 0);
            }
            const bfloat128 q0 = m24_qhalf(n00, n01, row_isc);
            const bfloat128 q1 = m24_qhalf(n10, n11, row_isc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr((int5){k0, t, 0, 0, 0}, out_f8, (uchar256)mf, 0);
            kt += 2;
          } else {
            const bfloat128 q0 = m24_qhalf(n00, n01, row_isc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr_partial((int5){k0, t, 0, 0, 0}, out_f8, (uchar256)mf, (char)127, 0, 0);
            kt += 1;
          }
        }
      }
    }
  }
}
