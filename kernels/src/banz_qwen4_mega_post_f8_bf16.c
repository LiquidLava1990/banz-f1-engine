// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 24 Lane M2 — MEGA-01 + R57-05):
// 24/24-TPC 2-Mode Qwen4 Super-Kernel: Fused `[sh_add] + hc_post + 4-Stream Grouped GemmaRMSNorm
// + BF16 h_norm + Dynamic Gaudi 2 IEEE FP8_143 Quantization`.
//
// Replaces 4-5 separate TPC ops (`sh_add` on 1 TPC + `hc_post` + `hc_post_norm` on 4 TPCs +
// `next_hc_pre_norm` + `f8_quant`) across all 40 Qwen4 layers with ONE 2-mode 24/24-TPC kernel:
//
//   - Mode 0 (`grid = {P, T, 1}`, default `P = 24` -> `6 TPCs/stream`, `P` mult of 4 in `[4..32]`):
//       1) Optional inlined `sh_add` (`sh_mode = flags & 3`):
//            * `0`: Attention path (`y[d, t] = routed_out[d, t]`)
//            * `1`: Qwen4 gated shared expert (`y[d, t] = bf16_rhne(routed_out[d, t] +
//                   sigmoid(dot(mixed[:, t], sh_gate_w[:, 0])) * sh_out[d, t])`)
//                   (`H = 2048` dot is 16 BF16 MACs, L0-cached across all 24 TPCs -> zero extra barrier!)
//            * `2`: Ungated shared add (`y[d, t] = bf16_rhne(routed_out[d, t] + sh_out[d, t])`)
//       2) Stream-partitioned 4-stream `hc_post` update (`s = p & 3`, `sp = p >> 2`, `P_s = P >> 2`):
//            `w_s = 2.0f * sigmoid(raw_inj[s, t] * inj_scale)` (pure-SPU scalar exp+NR3 -> 0 VRF!)
//            `h_new[s*H + d, t] = bf16_rhne(h[s*H + d, t] + w_s * y[d, t])` -> writes `h_out` (in-place safe!)
//       3) Unless `flags & 32` (`skip_norm_stats`, e.g. Layer 0 before PLE):
//            Computes exact post-BF16-rounded partial sum-of-squares `ss_part[p, t]` (`FP32 [P, T]`)
//            AND exact partial weighted absmax `amax_part[p, t] = max |h_new * (gamma + w_off)|`
//            (`FP32 [P, T]`) for zero-extra-barrier 1-reduce per-row FP8 scaling!
//
//   - Mode 1 (`grid = {P, T, 1}`, default `P = 24`):
//       1) Loads all `P <= 32` floats of `ss_part[0..P-1, t]` and `amax_part[0..P-1, t]` in ONE vector load.
//       2) Reduces all 4 streams (`s = 0..3`) inline in registers:
//            `inv_rms[s] = rsqrt_nr3_fma(ss[s] / H + eps)` (pure-VPU 3-iter FMA NR `rsqrt`!)
//            `row_amax   = max_{s=0..3} (inv_rms[s] * max_{p: (p&3)==s} amax_part[p, t])`
//            `row_scale  = max(row_amax / 240.0f, 1e-12f)`
//          Partition `p == 0` writes `out_scales[t] = row_scale` when per-row FP8 is enabled.
//       3) All `P` TPCs in parallel apply grouped RMSNorm on their disjoint `[tb, te)` tiles of stream `s`:
//            `normed = h_out[s*H + d, t] * inv_rms[s] * (gamma[s*H + d] + w_off)`
//          and simultaneously emit:
//            * BF16 `h_norm_out[s*H + d, t]` (when `flags & 4`)
//            * Dynamic Gaudi 2 IEEE FP8_143 `out_f8[s*H + d, t]` (`[-240.0, +240.0]`, `max=0x77`,
//              ZERO `exp==15` NaN!) + per-row (`out_scales[t]`) or per-blk128 (`out_scales[col>>7, t]`
//              when `flags & 16`) scales (when `flags & 8`)!
//
// Tensor ABI (13 tensors, t0..t12):
//   t0  h           BF16 [4*H, T]      input 4-stream residual
//   t1  routed_out  BF16 [H, T]        routed MoE / attention sublayer output
//   t2  sh_out      BF16 [H, T]        shared expert output (dummy when sh_mode == 0)
//   t3  mixed       BF16 [H, T]        MoE input for shared gate dot (dummy when sh_mode != 1)
//   t4  sh_gate_w   BF16 [H, 1]        shared expert gate weight (dummy when sh_mode != 1)
//   t5  raw_inj     BF16 [4, T]        HC post-inject logits
//   t6  gamma       BF16 [4*H]         next layer's grouped RMSNorm weight
//   t7  h_out       BF16 [4*H, T]      updated 4-stream residual (may alias `h`)
//   t8  h_norm_out  BF16 [4*H, T]      normalized BF16 output (Mode 1 if flags&4; must not alias h/h_out)
//   t9  out_f8      U8   [4*H, T]      Gaudi 2 IEEE FP8_143 output (Mode 1 if flags&8)
//   t10 out_scales  FP32 [T] or [4*H/128, T]  dynamic FP8 scales (Mode 1 if flags&8)
//   t11 ss_part     FP32 [P, T]        partial sum-of-squares across P partitions
//   t12 amax_part   FP32 [P, T]        partial weighted absmax across P partitions
//
// SRF ABI (7 scalars):
//   SRF 0 mode      int    0 = Mode 0 (sh_add + hc_post + stats), 1 = Mode 1 (reduce + norm + BF16/FP8)
//   SRF 1 H         int    per-stream hidden dim (e.g. 2048; > 0, multiple of 128)
//   SRF 2 num_parts int    P in {4, 8, 12, 16, 20, 24, 28, 32} (default 24 -> 6 TPCs/stream)
//   SRF 3 flags     int    bits[1:0]=sh_mode (0=none, 1=gated, 2=ungated),
//                          bit2(4)=emit_bf16, bit3(8)=emit_f8, bit4(16)=blk128_scales,
//                          bit5(32)=skip_norm_stats (Mode 0 pure hc_post only)
//   SRF 4 inj_scale float  HC post-inject logit scale (0.25f for Qwen4)
//   SRF 5 eps       float  RMSNorm epsilon (1e-6f)
//   SRF 6 w_off     float  RMSNorm gamma offset (1.0f for Qwen4 GemmaRMSNorm, 0.0f standard)
//
// Guaranteed Gaudi 2 Direct-SCAL Hardware Hygiene:
//   * `.tpc_metadata[4] == 0x00`, `.rodata == 0 B`, `0` relocs, `.text < 64 KiB`
//   * `0` SFU LUTs (`lookup_*`, `calc_fp_special`), `0` VRF spills (`st_l_v == 0, ld_l_v == 0`)
//   * `0` `SW_L0CS` on stores, explicit `0` offset on all `*_partial`, `0` hardware divisions
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_qwen4_mega_post_f8_bf16.c

#include "tpc_math_safe.h"

#define Q4MP_MAX_PARTS   32
#define Q4MP_STREAMS     4
#define Q4MP_FP8_MAX     240.0f
#define Q4MP_INV_FP8_MAX (1.0f / 240.0f)
#define Q4MP_SCALE_FLOOR 1e-12f

#define Q4MP_FLAG_SH_MASK    0x3
#define Q4MP_FLAG_EMIT_BF16  (1 << 2)
#define Q4MP_FLAG_EMIT_F8    (1 << 3)
#define Q4MP_FLAG_BLK128     (1 << 4)
#define Q4MP_FLAG_SKIP_STATS (1 << 5)
#define Q4MP_FLAGS_VALID     0x3F

#define Q4MP_SWAP_GRP                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 q4mp_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

// Pure-VPU 6-step butterfly sum reduction (computes shuffle masks locally to keep VRF lean).
static inline float64 q4mp_red_add(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, Q4MP_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

// Pure-VPU 6-step butterfly max reduction (0 SFU LUTs).
static inline float64 q4mp_red_max(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, Q4MP_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

// Pure-VPU 3-iter FMA Newton-Raphson rsqrt (< 1 ULP across normal positive FP32, 0 LUTs).
static inline float64 q4mp_rsqrt_nr3(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

// Pure-VPU 3-iter FMA Newton-Raphson reciprocal (< 1 ULP for normal positive FP32, 0 LUTs).
static inline float64 q4mp_rcp_nr3(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

// Pure-SPU scalar sigmoid(z) (0 VRF registers, 0 SFU LUTs).
static inline float q4mp_scalar_sigmoid(float z) {
  const float az  = (z < 0.0f) ? -z : z;
  const float e   = tpc_scalar_exp_f32_safe(-az);
  const float den = 1.0f + e;
  union {
    float f;
    int i;
  } uu;
  uu.f = den;
  uu.i = 0x7EF127EA - uu.i;
  float y = uu.f;
  y = y * (2.0f - den * y);
  y = y * (2.0f - den * y);
  y = y * (2.0f - den * y);
  return (z >= 0.0f) ? y : (e * y);
}

// Pure-SPU scalar 1.0f / f (positive finite f > 0, 0 SFU LUTs).
static inline float q4mp_scalar_rcp_pos(float f) {
  union {
    float f;
    int i;
  } uu;
  uu.f = f;
  uu.i = 0x7EF127EA - uu.i;
  float y = uu.f;
  y = y * (2.0f - f * y);
  y = y * (2.0f - f * y);
  y = y * (2.0f - f * y);
  return y;
}

// Balanced tile slice [tb, te) for sub-partition `sp` in [0..P_s-1] out of `n_tiles` (0 hardware div).
static inline unsigned int q4mp_slice_range(int sp, int P_s, int n_tiles) {
  int q = 0;
  int rem = n_tiles;
  #pragma clang loop unroll(disable)
  while (rem >= P_s) {
    rem -= P_s;
    ++q;
  }
  const int b = sp * q + s_i32_min(sp, rem);
  const int e = b + q + ((sp < rem) ? 1 : 0);
  return ((unsigned int)b << 16) | ((unsigned int)e & 0xFFFFu);
}

// Clamp sanitized FP32 values to [-240.0f, +240.0f] -> BF16 RHNE ready for FP8_143 conversion
// (guarantees max magnitude 240.0 / 0x77, ZERO exp==15 NaN/Inf bytes).
static inline bfloat128 q4mp_qhalf(float64 v0, float64 v1, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(q4mp_san(v0) * isc, -Q4MP_FP8_MAX), Q4MP_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(q4mp_san(v1) * isc, -Q4MP_FP8_MAX), Q4MP_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
}

void main(tensor h,
          tensor routed_out,
          tensor sh_out,
          tensor mixed,
          tensor sh_gate_w,
          tensor raw_inj,
          tensor gamma,
          tensor h_out,
          tensor h_norm_out,
          tensor out_f8,
          tensor out_scales,
          tensor ss_part,
          tensor amax_part,
          int mode,
          int H,
          int num_parts,
          int flags,
          float inj_scale,
          float eps,
          float w_off) {
  // Fail-closed scalar validation.
  if ((unsigned int)mode > 1u || H <= 0 || (H & 127) != 0 ||
      num_parts < Q4MP_STREAMS || num_parts > Q4MP_MAX_PARTS || (num_parts & 3) != 0 ||
      (flags & ~Q4MP_FLAGS_VALID) != 0) {
    return;
  }
  const int sh_mode    = flags & Q4MP_FLAG_SH_MASK;
  const int emit_bf16  = (flags & Q4MP_FLAG_EMIT_BF16) != 0 ? 1 : 0;
  const int emit_f8    = (flags & Q4MP_FLAG_EMIT_F8) != 0 ? 1 : 0;
  const int blk128     = (flags & Q4MP_FLAG_BLK128) != 0 ? 1 : 0;
  const int skip_stats = (flags & Q4MP_FLAG_SKIP_STATS) != 0 ? 1 : 0;
  // sh_mode: 0=none, 1=gated sh_add, 2=ungated sh_add, 3=fused moe_sum(t1=[H,K,T], t8=topk_w[K,T]) + gated sh_add
  const int use_moe_sum = (sh_mode == 3) ? 1 : 0;
  const int use_sh_gate = (sh_mode == 1 || sh_mode == 3) ? 1 : 0;

  const int H4 = H << 2;
  const int n_tiles = H >> 7;
  const int P_s = num_parts >> 2;  // TPCs per stream (e.g. 24 >> 2 = 6 TPCs/stream)

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int pb = s_i32_max(beg[0], 0);
  const int pe = s_i32_min(end[0], num_parts);
  if (pb >= pe) return;

  const float64 zf   = (float64)0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;

  // =========================================================================
  // Mode 0: 24/24-TPC `[sh_add] + hc_post + ss_part + amax_part`
  // =========================================================================
  if (mode == 0) {
    if ((int)get_dim_size(h, 0) < H4 || (int)get_dim_size(h_out, 0) < H4 ||
        (int)get_dim_size(routed_out, 0) < H || (int)get_dim_size(raw_inj, 0) < Q4MP_STREAMS) {
      return;
    }
    int T = s_i32_min(s_i32_min((int)get_dim_size(h, 1), (int)get_dim_size(h_out, 1)),
                      (int)get_dim_size(raw_inj, 1));
    int K_moe = 0;
    if (use_moe_sum != 0) {
      K_moe = (int)get_dim_size(routed_out, 1);
      if (K_moe <= 0 || K_moe > 16 || (int)get_dim_size(h_norm_out, 0) < K_moe) return;
      T = s_i32_min(T, s_i32_min((int)get_dim_size(routed_out, 2), (int)get_dim_size(h_norm_out, 1)));
    } else {
      T = s_i32_min(T, (int)get_dim_size(routed_out, 1));
    }
    if (sh_mode != 0) {
      if ((int)get_dim_size(sh_out, 0) < H) return;
      T = s_i32_min(T, (int)get_dim_size(sh_out, 1));
    }
    if (use_sh_gate != 0) {
      if ((int)get_dim_size(mixed, 0) < H || (int)get_dim_size(sh_gate_w, 0) < H ||
          (int)get_dim_size(sh_gate_w, 1) < 1) {
        return;
      }
      T = s_i32_min(T, (int)get_dim_size(mixed, 1));
    }
    if (skip_stats == 0) {
      if ((int)get_dim_size(gamma, 0) < H4 ||
          (int)get_dim_size(ss_part, 0) < num_parts ||
          (int)get_dim_size(amax_part, 0) < num_parts) {
        return;
      }
      T = s_i32_min(T, s_i32_min((int)get_dim_size(ss_part, 1), (int)get_dim_size(amax_part, 1)));
    }
    if (T <= 0) return;

    const int tb = s_i32_max(beg[1], 0);
    const int te = s_i32_min(end[1], T);

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
      // Optional inlined Qwen4 shared gate: g = sigmoid(dot(mixed[:, t], sh_gate_w[:, 0])).
      // 16 fused BF16 MACs on L0-cached 4 KiB tensors -> zero extra launch / barrier!
      float64 sh_g_v = (float64)1.0f;
      if (use_sh_gate != 0) {
        float128 dacc = {zf, zf};
        #pragma clang loop unroll(disable)
        for (int d = 0; d < H; d += 128) {
          const bfloat128 xb = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, mixed, 0);
          const bfloat128 wb = v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, sh_gate_w, 0);
          dacc = v_bf16_mac_acc32_b(xb, wb, dacc);
        }
        sh_g_v = tpc_sigmoid_f32_safe(q4mp_red_add(dacc.v1 + dacc.v2));
      }

      // Hoist per-token top-k routing weights once per token when `sh_mode == 3` (`moe_sum`).
      float moe_w[16];
      if (use_moe_sum != 0) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < K_moe; ++k) {
          moe_w[k] = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, h_norm_out));
        }
      }

      #pragma clang loop unroll(disable)
      for (int p = pb; p < pe; ++p) {
        const int s  = p & 3;
        const int sp = p >> 2;
        const unsigned int rng = q4mp_slice_range(sp, P_s, n_tiles);
        const int kt_beg = (int)(rng >> 16);
        const int kt_end = (int)(rng & 0xFFFFu);

        // Pure-SPU scalar w_s = 2*sigmoid(raw_inj[s, t] * inj_scale) -> 0 VRF held!
        const float ri_s = (float)s_bf16_ld_g(gen_addr((int5){s, t, 0, 0, 0}, raw_inj));
        const float w_s  = 2.0f * q4mp_scalar_sigmoid(ri_s * inj_scale);
        const int base_s = s * H;

        float64 ss_acc = zf;
        float64 am_acc = zf;

        #pragma clang loop unroll(disable)
        for (int kt = kt_beg; kt < kt_end; ++kt) {
          const int d   = kt << 7;
          const int col = base_s + d;

          // 1) Load routed_out[d, t] (or fused weighted sum over K routed experts for sh_mode == 3)
          //    and optionally inline sh_add (BF16-rounded to match standalone).
          float128 yf = {zf, zf};
          if (use_moe_sum != 0) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < K_moe; ++k) {
              const float128 ef = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){d, k, t, 0, 0}, routed_out, 0), SW_LINEAR);
              const float64 wk = (float64)moe_w[k];
              yf.v1 = v_f32_mac_b(ef.v1, wk, yf.v1, 0);
              yf.v2 = v_f32_mac_b(ef.v2, wk, yf.v2, 0);
            }
          } else {
            yf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, routed_out, 0), SW_LINEAR);
          }
          if (sh_mode != 0) {
            const float128 sf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, sh_out, 0), SW_LINEAR);
            const float64 y0 = (use_sh_gate != 0) ? v_f32_mac_b(sh_g_v, sf.v1, yf.v1, 0) : (yf.v1 + sf.v1);
            const float64 y1 = (use_sh_gate != 0) ? v_f32_mac_b(sh_g_v, sf.v2, yf.v2, 0) : (yf.v2 + sf.v2);
            const bfloat128 y_bf = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
            yf = convert_bfloat128_to_float128(y_bf, SW_LINEAR);
          }

          // 2) hc_post update: h_new = bf16_rhne(h + w_s * y) -> store h_out (in-place safe!).
          const float128 hf = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, h, 0), SW_LINEAR);
          const float128 h_raw = {
              v_f32_mac_b(yf.v1, w_s, hf.v1, 0),
              v_f32_mac_b(yf.v2, w_s, hf.v2, 0),
          };
          const bfloat128 h_bf = convert_float128_to_bfloat128(h_raw, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, h_out, h_bf, 0);

          // 3) Post-BF16 sum-of-squares + weighted absmax for zero-extra-barrier Mode 1!
          if (skip_stats == 0) {
            const float128 x_f = convert_bfloat128_to_float128(h_bf, SW_LINEAR);
            const float64 x0 = q4mp_san(x_f.v1);
            const float64 x1 = q4mp_san(x_f.v2);
            ss_acc = v_f32_mac_b(x0, x0, ss_acc, 0);
            ss_acc = v_f32_mac_b(x1, x1, ss_acc, 0);

            const float128 wf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
            const float64 w0 = x0 * (wf.v1 + w_off);
            const float64 w1 = x1 * (wf.v2 + w_off);
            am_acc = v_f32_max_b(am_acc, v_f32_max_b(v_f32_abs_b(w0), v_f32_abs_b(w1)));
          }
        }

        if (skip_stats == 0) {
          v_f32_st_tnsr_partial((int5){p, t, 0, 0, 0}, ss_part, q4mp_red_add(ss_acc), 0, 0, 0);
          v_f32_st_tnsr_partial((int5){p, t, 0, 0, 0}, amax_part, q4mp_san(q4mp_red_max(am_acc)), 0, 0, 0);
        }
      }
    }
    return;
  }

  // =========================================================================
  // Mode 1: 24/24-TPC Inline Reduce + Grouped RMSNorm + BF16 h_norm + FP8_143
  // =========================================================================
  if ((emit_bf16 | emit_f8) == 0) return;
  if ((int)get_dim_size(h_out, 0) < H4 || (int)get_dim_size(gamma, 0) < H4 ||
      (int)get_dim_size(ss_part, 0) < num_parts || (int)get_dim_size(amax_part, 0) < num_parts) {
    return;
  }
  int T = s_i32_min((int)get_dim_size(h_out, 1),
                    s_i32_min((int)get_dim_size(ss_part, 1), (int)get_dim_size(amax_part, 1)));
  if (emit_bf16 != 0) {
    if ((int)get_dim_size(h_norm_out, 0) < H4) return;
    T = s_i32_min(T, (int)get_dim_size(h_norm_out, 1));
  }
  if (emit_f8 != 0) {
    if ((int)get_dim_size(out_f8, 0) < H4) return;
    T = s_i32_min(T, (int)get_dim_size(out_f8, 1));
    if (blk128 != 0) {
      if ((int)get_dim_size(out_scales, 0) < (H4 >> 7)) return;
      T = s_i32_min(T, (int)get_dim_size(out_scales, 1));
    } else {
      T = s_i32_min(T, (int)get_dim_size(out_scales, 0));
    }
  }
  if (T <= 0) return;

  const uint64 lid     = read_lane_id_4b_b();
  const int64 lane     = (int64)lid;
  const uint64 lane_s  = lid & 3u;
  const float inv_h    = q4mp_scalar_rcp_pos((float)H);
  const float safe_eps = (eps > 0.0f) ? eps : 0.0f;
  const char p_cnt     = (char)(num_parts - 1);
  const int tb         = s_i32_max(beg[1], 0);
  const int te         = s_i32_min(end[1], T);

  #pragma clang loop unroll(disable)
  for (int t = tb; t < te; ++t) {
    // Load all P <= 32 partial ss & weighted-absmax values in ONE vector load each.
    const float64 ss_all = v_f32_sel_less_i32_b(
        lane, num_parts,
        v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, ss_part, p_cnt, 0, 0), zf);
    const float64 am_all = v_f32_sel_less_i32_b(
        lane, num_parts,
        v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, amax_part, p_cnt, 0, 0), zf);

    // Inline reduce all 4 independent streams -> inv_rms_s[0..3] AND exact global row_amax!
    float64 ir0 = zf, ir1 = zf, ir2 = zf, ir3 = zf;
    float64 row_am = zf;
    #pragma clang loop unroll(disable)
    for (int si = 0; si < Q4MP_STREAMS; ++si) {
      const float64 s_ss = q4mp_red_add(v_f32_sel_eq_u32_b(lane_s, (unsigned int)si, ss_all, zf));
      const float64 s_ir = q4mp_san(q4mp_rsqrt_nr3(s_ss * inv_h + safe_eps));
      const float64 s_am = q4mp_red_max(v_f32_sel_eq_u32_b(lane_s, (unsigned int)si, am_all, zf));
      row_am = v_f32_max_b(row_am, q4mp_san(s_am * s_ir));
      if (si == 0)      ir0 = s_ir;
      else if (si == 1) ir1 = s_ir;
      else if (si == 2) ir2 = s_ir;
      else              ir3 = s_ir;
    }

    const float64 row_sc  = v_f32_max_b(row_am * Q4MP_INV_FP8_MAX, (float64)Q4MP_SCALE_FLOOR);
    const float64 row_isc = q4mp_rcp_nr3(row_sc);

    #pragma clang loop unroll(disable)
    for (int p = pb; p < pe; ++p) {
      if (emit_f8 != 0 && blk128 == 0 && p == 0) {
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_scales, row_sc, 0, 0, 0);
      }

      const int s  = p & 3;
      const int sp = p >> 2;
      const float64 ir = (s == 0) ? ir0 : ((s == 1) ? ir1 : ((s == 2) ? ir2 : ir3));
      const int base_s = s * H;

      const unsigned int rng = q4mp_slice_range(sp, P_s, n_tiles);
      const int kt_beg = (int)(rng >> 16);
      const int kt_end = (int)(rng & 0xFFFFu);

      int kt = kt_beg;
      #pragma clang loop unroll(disable)
      while (kt < kt_end) {
        const int col0 = base_s + (kt << 7);
        const float128 x0f = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col0, t, 0, 0, 0}, h_out, 0), SW_LINEAR);
        const float128 w0f = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col0, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
        const float64 n00 = q4mp_san(x0f.v1) * ir * (w0f.v1 + w_off);
        const float64 n01 = q4mp_san(x0f.v2) * ir * (w0f.v2 + w_off);

        if (emit_bf16 != 0) {
          v_bf16_st_tnsr((int5){col0, t, 0, 0, 0}, h_norm_out,
                         convert_float128_to_bfloat128((float128){n00, n01}, SW_LINEAR | SW_RHNE), 0);
        }

        if (emit_f8 != 0) {
          if (blk128 != 0) {
            const float64 bam = q4mp_san(q4mp_red_max(v_f32_max_b(v_f32_abs_b(n00), v_f32_abs_b(n01))));
            const float64 bsc = v_f32_max_b(bam * Q4MP_INV_FP8_MAX, (float64)Q4MP_SCALE_FLOOR);
            const float64 bisc = q4mp_rcp_nr3(bsc);
            v_f32_st_tnsr_partial((int5){col0 >> 7, t, 0, 0, 0}, out_scales, bsc, 0, 0, 0);
            const bfloat128 q0 = q4mp_qhalf(n00, n01, bisc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr_partial((int5){col0, t, 0, 0, 0}, out_f8, (uchar256)mf, (char)127, 0, 0);
            kt += 1;
          } else if (kt + 1 < kt_end) {
            // Coalesce adjacent 128-elem tiles into ONE 256-byte FP8_143 store!
            const int col1 = base_s + ((kt + 1) << 7);
            const float128 x1f = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){col1, t, 0, 0, 0}, h_out, 0), SW_LINEAR);
            const float128 w1f = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){col1, 0, 0, 0, 0}, gamma, 0), SW_LINEAR);
            const float64 n10 = q4mp_san(x1f.v1) * ir * (w1f.v1 + w_off);
            const float64 n11 = q4mp_san(x1f.v2) * ir * (w1f.v2 + w_off);
            if (emit_bf16 != 0) {
              v_bf16_st_tnsr((int5){col1, t, 0, 0, 0}, h_norm_out,
                             convert_float128_to_bfloat128((float128){n10, n11}, SW_LINEAR | SW_RHNE), 0);
            }
            const bfloat128 q0 = q4mp_qhalf(n00, n01, row_isc);
            const bfloat128 q1 = q4mp_qhalf(n10, n11, row_isc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr((int5){col0, t, 0, 0, 0}, out_f8, (uchar256)mf, 0);
            kt += 2;
          } else {
            const bfloat128 q0 = q4mp_qhalf(n00, n01, row_isc);
            const minifloat256 mf = convert_bfloat256_to_minifloat256(
                (bfloat256){q0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            v_u8_st_tnsr_partial((int5){col0, t, 0, 0, 0}, out_f8, (uchar256)mf, (char)127, 0, 0);
            kt += 1;
          }
        } else {
          kt += 1;
        }
      }
    }
  }
}
