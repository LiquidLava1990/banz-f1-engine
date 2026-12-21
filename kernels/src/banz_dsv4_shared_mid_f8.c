// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Shared-Expert Mid-Stage TPC Kernel (`banz_dsv4_shared_mid_f8.c`).
//
// Fuses all three intermediate shared-expert TPC stages between `dsv4_shared_up` FP8 MME and
// `dsv4_shared_down` FP8 MME into a single 1-pass 24-TPC kernel with zero intermediate HBM
// round-trips (-80 TPC launches & -80 barriers/step across 40 backbone layers, -6 on MTP):
//   Stage A (Post-MME Rescale, bit-exact with `banz_dsv4_bf16_to_f8_row` Mode 1):
//     `gate_bf[c, t] = bf16_rhne((fp32(raw[c, t]) * c_scale[c]) * in_row_scale[t])`
//     `up_bf[c, t]   = bf16_rhne((fp32(raw[I + c, t]) * c_scale[I + c]) * in_row_scale[t])`
//   Stage B (SwiGLU + Q32 UE8M0 E4M3FN Fake-Quant, bit-exact with `banz_dsv4_swiglu_q32_bf16`):
//     `g = min(gate, limit)`, `u = clamp(up, -limit, limit)` (when `limit > 0`)
//     `h = bf16_rhne(silu(g) * u)`
//     `q = act_quant(h, 32, "ue8m0")` dequantized to BF16 (bypassed if `(flags & 1) != 0`)
//   Stage C (Dynamic Per-Row FP8_143 Quant, bit-exact with `banz_dsv4_bf16_to_f8_row` Mode 0):
//     `amax             = max_{c in [0..I)} |sanitize(q[c, t])|`
//     `out_row_scale[t] = max(amax, 1e-30f) / 240.0f`
//     `out_f8[c, t]     = fp8_143_rhne(clamp(q[c, t] / out_row_scale[t], -240.0f, 240.0f))`
//
// Caches up to `I <= 6144` BF16 activations in 12 KiB per-TPC VLM (`g_act_row[48]`, fits
// inside `small_vlm = 1` 16 KiB budget with 0 VLM spills) for a SINGLE HBM read of `t_gate_up`
// and ZERO intermediate HBM writes/reads across all DeepSeek-V4.1 shared widths (`I = 2304`).
//
// Gaudi 2 TPC Hardware Hygiene:
//   - Strictly < 24 KiB `.text`, 0 B `.rodata`, 0 SFU LUTs (`.tpc_metadata[4] == 0x00`)
//   - 12 KiB static VLM (`small_vlm = 1` safe, zero VLM spills)
//   - NEVER uses `SW_L0CS` on stores or on sub-256B partial loads
//   - All `*_partial` counts strictly in [0..127] with explicit 0 offset
//
// Tensor Bindings (dim 0 fastest):
//   Tensor 0 (t_gate_up):       BF16    [2*I, T]  raw unscaled `dsv4_shared_up` FP8 MME output
//   Tensor 1 (t_in_row_scale):  FP32    [T]       `row_scale_up[t]` from `dsv4_shared_up` quant
//   Tensor 2 (t_col_scale):     FP32    [2*I]     per-channel PoT `c_scale_up[0..2*I-1]`
//   Tensor 3 (t_out_f8):        FP8_143 [I, T]    quantized `dsv4_shared_down` MME input
//   Tensor 4 (t_out_row_scale): FP32    [T]       `row_scale_dn[t]` for `dsv4_shared_down` rescale
//
// SRF Arguments:
//   SRF 0 (limit):    float  SwiGLU clip limit (`10.0f` for 1214; `<= 0` disables clamp)
//   SRF 1 (num_rows): int    <= 0: use `dim1(t_out_f8)` | > 0: clamped to `dim1`
//   SRF 2 (inter):    int    <= 0: use `dim0(t_out_f8)` | > 0: clamped to `dim0`
//   SRF 3 (flags):    int    bit 0: 0 = apply Q32 fake-quant (default), 1 = skip Q32 fake-quant
//
// Grid Geometry:
//   1D over token rows: `grid_size = {T, 1, 1}`, `box_size = {ceil(T / 24), 1, 1}`.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_shared_mid_f8.c -o banz_dsv4_shared_mid_f8.o

#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv4_lanes.h"

#define SMF_FP8_MAX     240.0f
#define SMF_INV_FP8_MAX (1.0f / 240.0f)
#define SMF_AMAX_FLOOR  1.0e-30f
#define SMF_VLM_MAX_I   6144
#define SMF_VLM_VECS    (SMF_VLM_MAX_I / 128)  // 48 x 256 B = 12 KiB (< 16 KiB small_vlm)
#define SMF_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// 12 KiB per-TPC VLM cache holding Stage B BF16 activations for 1-pass HBM execution.
static __local__ bfloat128 g_act_row[SMF_VLM_VECS];

// Flush NaN and +-Inf BF16 lanes to exact +0.0 (bit-exact with `banz_dsv4_bf16_to_f8_row`).
static inline bfloat128 smf_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

// Flush NaN and +-Inf FP32 lanes to 0.0f.
static inline float64 smf_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Single-register 32-bit lane base mask for 16-lane dual-group butterfly shuffle.
static inline uint64 smf_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

// Pure-VPU 6-step butterfly max reduction across all 64 FP32 lanes (0 SFU LUTs, shares `smf_base_xor_mask`).
static inline float64 smf_reduce_max_f32(float64 x) {
  const uint64 bm = smf_base_xor_mask();
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, SMF_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, x));
  return x;
}

// Stage A: load & post-MME rescale `valid in [1..128]` elements in exact linear order matching Mode 1.
// NEVER uses SW_L0CS on sub-256B partial loads; keeps L0 caching enabled on `t_col_scale`.
static inline bfloat128 smf_rescale_any(tensor t_gate_up,
                                        tensor t_col_scale,
                                        const int col,
                                        const int row,
                                        const int valid,
                                        const float rs_up) {
  bfloat128 raw;
  float64 cs0;
  float64 cs1;
  if (valid == 128) {
    raw = v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, t_gate_up, SW_L0CS);
    cs0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_col_scale, 0);
    cs1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, t_col_scale, 0);
  } else {
    const int v0 = s_i32_min(64, valid);
    raw = v_bf16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, t_gate_up, (char)(valid - 1), 0, 0);
    cs0 = (v0 == 64)
              ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_col_scale, 0)
              : v_f32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, t_col_scale, (char)(v0 - 1), 0, 0);
    cs1 = (valid > 64)
              ? v_f32_ld_tnsr_partial_b((int5){col + 64, 0, 0, 0, 0}, t_col_scale,
                                        (char)(valid - 65), 0, 0)
              : (float64)0.0f;
  }
  const float128 mf = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const float64 y0  = (mf.v1 * cs0) * rs_up;
  const float64 y1  = (mf.v2 * cs1) * rs_up;
  bfloat128 res     = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
  if (valid < 128) {
    res = v_bf16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)valid, res, (bfloat128)(bf16)0.0f);
  }
  return res;
}

// Round-to-odd FP32 -> BF16 (matching `banz_dsv4_bf16_to_f8_row`) for single-rounded FP8_143.
static inline bfloat128 smf_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -SMF_FP8_MAX), SMF_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -SMF_FP8_MAX), SMF_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Quantize & store full 256 elements (two `bfloat128` chunks) as native `fp8_143` (NEVER SW_L0CS).
static inline void smf_store_f8_256(tensor t_out_f8,
                                    const int col,
                                    const int row,
                                    const bfloat128 x0,
                                    const bfloat128 x1,
                                    const float64 isc) {
  const bfloat128 q0    = smf_scale_clamp_rto_bf16(x0, isc);
  const bfloat128 q1    = smf_scale_clamp_rto_bf16(x1, isc);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, t_out_f8, mf, 0);
}

// Quantize & store a single chunk `valid in [1..128]` elements as native `fp8_143` (partial count in [0..127]).
static inline void smf_store_f8_128(tensor t_out_f8,
                                    const int col,
                                    const int row,
                                    const int valid,
                                    const bfloat128 x0,
                                    const float64 isc) {
  const bfloat128 q0    = smf_scale_clamp_rto_bf16(x0, isc);
  const minifloat256 m0 = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, t_out_f8, m0, (char)(valid - 1), 0, 0);
}

// Finalize `out_row_scale[row] = max(amax, 1e-30f) / 240.0f`, store to HBM, return `1 / out_row_scale`.
static inline float64 smf_finalize_row_scale(tensor t_out_row_scale,
                                             const int row,
                                             const bfloat128 vmax_bf) {
  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = smf_sanitize_f32(smf_reduce_max_f32(v_f32_max_b(vf.v1, vf.v2)));
  const float64 sc   = v_f32_max_b(amax, SMF_AMAX_FLOOR) * SMF_INV_FP8_MAX;
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t_out_row_scale, sc, 0, 0, 0);
  return isc;
}

// Unified 2-way interleaved Stage A + Stage B (SwiGLU + exact Q32 UE8M0 E4M3FN fake-quant)
// matching `banz_dsv4_bf16_to_f8_row` Mode 1 -> `banz_dsv4_swiglu_q32_bf16` bit-for-bit.
// Single copy in the binary -> < 20 KiB .text, 0 VLM spills, 0 SFU LUTs!
static inline bfloat128 smf_eval_chunk(tensor t_gate_up,
                                       tensor t_col_scale,
                                       const int col,
                                       const int row,
                                       const int inter,
                                       const int valid,
                                       const float rs_up,
                                       const float limit,
                                       const float neg_limit,
                                       const int has_lim,
                                       const int skip_q32) {
  // Stage A (gate): exact linear post-MME rescale -> BF16 RHNE.
  const bfloat128 gb = smf_rescale_any(t_gate_up, t_col_scale, col, row, valid, rs_up);

  // Stage B (gate SiLU): 2-way interleaved Cody-Waite + Chebyshev + 1 FMA NR (0 BF16 diffs vs fp64).
  float128 g = convert_bfloat128_to_float128(gb, 0);
  if (has_lim) {
    g.v1 = v_f32_min_b(g.v1, limit);
    g.v2 = v_f32_min_b(g.v2, limit);
  }

  const float64 x0  = v_f32_min_b(v_f32_abs_b(g.v1), 88.0f);
  const float64 x1  = v_f32_min_b(v_f32_abs_b(g.v2), 88.0f);
  int64 n0          = v_convert_f32_to_i32_b(x0 * -TPC_LOG2E_F32, SW_RHNE);
  int64 n1          = v_convert_f32_to_i32_b(x1 * -TPC_LOG2E_F32, SW_RHNE);
  const float64 nf0 = v_convert_i32_to_f32_b(n0, SW_RHNE);
  const float64 nf1 = v_convert_i32_to_f32_b(n1, SW_RHNE);
  float64 r0        = v_f32_mac_b(nf0, TPC_LN2_HI_F32, x0, 0);
  float64 r1        = v_f32_mac_b(nf1, TPC_LN2_HI_F32, x1, 0);
  r0                = v_f32_mac_b(nf0, TPC_LN2_LO_F32, r0, 0);
  r1                = v_f32_mac_b(nf1, TPC_LN2_LO_F32, r1, 0);
  n0                = v_i32_shl_b(n0, 23);
  n1                = v_i32_shl_b(n1, 23);

  float64 p0 = v_f32_mac_b(r0, 1.3875052100e-03f, -8.3728292957e-03f, 0);
  float64 p1 = v_f32_mac_b(r1, 1.3875052100e-03f, -8.3728292957e-03f, 0);
  p0 = v_f32_mac_b(r0, p0, 4.1667692363e-02f, 0);  p1 = v_f32_mac_b(r1, p1, 4.1667692363e-02f, 0);
  p0 = v_f32_mac_b(r0, p0, -1.6666479409e-01f, 0); p1 = v_f32_mac_b(r1, p1, -1.6666479409e-01f, 0);
  p0 = v_f32_mac_b(r0, p0, 4.9999994040e-01f, 0);  p1 = v_f32_mac_b(r1, p1, 4.9999994040e-01f, 0);
  p0 = v_f32_mac_b(r0, p0, -1.0f, 0);              p1 = v_f32_mac_b(r1, p1, -1.0f, 0);
  p0 = v_f32_mac_b(r0, p0, 1.0f, 0);               p1 = v_f32_mac_b(r1, p1, 1.0f, 0);

  const int64 er0  = v_i32_add_b((int64)p0, n0);
  const int64 er1  = v_i32_add_b((int64)p1, n1);
  const float64 e0 = v_f32_sel_less_i32_b(er0, 0x00800000, 0.0f, (float64)er0);
  const float64 e1 = v_f32_sel_less_i32_b(er1, 0x00800000, 0.0f, (float64)er1);

  float64 y0 = v_f32_mac_b(e0, -1.044844651e-01f, 4.179378603e-01f, 0);
  float64 y1 = v_f32_mac_b(e1, -1.044844651e-01f, 4.179378603e-01f, 0);
  y0 = v_f32_mac_b(e0, y0, -7.705729300e-01f, 0); y1 = v_f32_mac_b(e1, y1, -7.705729300e-01f, 0);
  y0 = v_f32_mac_b(e0, y0, 9.534207438e-01f, 0);  y1 = v_f32_mac_b(e1, y1, 9.534207438e-01f, 0);
  y0 = v_f32_mac_b(e0, y0, -9.962757002e-01f, 0); y1 = v_f32_mac_b(e1, y1, -9.962757002e-01f, 0);
  y0 = v_f32_mac_b(e0, y0, 9.999489822e-01f, 0);  y1 = v_f32_mac_b(e1, y1, 9.999489822e-01f, 0);

  const float64 d0 = 1.0f + e0;
  const float64 d1 = 1.0f + e1;
  y0               = v_f32_mac_b(y0, v_f32_mac_b(-d0, y0, 1.0f, 0), y0, 0);
  y1               = v_f32_mac_b(y1, v_f32_mac_b(-d1, y1, 1.0f, 0), y1, 0);

  const float64 z0     = v_f32_sel_geq_f32_b(g.v1, 0.0f, y0, e0 * y0);
  const float64 z1     = v_f32_sel_geq_f32_b(g.v2, 0.0f, y1, e1 * y1);
  const float64 silu0  = g.v1 * z0;
  const float64 silu1  = g.v2 * z1;

  // Stage A (up): exact linear post-MME rescale -> BF16 RHNE.
  const bfloat128 ub = smf_rescale_any(t_gate_up, t_col_scale, inter + col, row, valid, rs_up);
  float128 u         = convert_bfloat128_to_float128(ub, 0);
  if (has_lim) {
    u.v1 = v_f32_min_b(v_f32_max_b(u.v1, neg_limit), limit);
    u.v2 = v_f32_min_b(v_f32_max_b(u.v2, neg_limit), limit);
  }

  const float128 h = {silu0 * u.v1, silu1 * u.v2};
  bfloat128 out_bf = convert_float128_to_bfloat128(h, SW_RHNE);

  // Exact 32-value dual-group UE8M0 E4M3FN fake-quant (`dsv4_q32_exp` + `dsv4_q32_half`).
  if (!skip_q32) {
    const float128 hb = convert_bfloat128_to_float128(out_bf, 0);
    const uint64 bm   = smf_base_xor_mask();
    float64 am        = v_f32_max_b(v_f32_abs_b(hb.v1), v_f32_abs_b(hb.v2));
    float64 t         = v_f32_mov_group_b(am, 0xFFFFFFFFu, SMF_SWAP_GRP, 0);
    am                = v_f32_max_b(am, t);
    t                 = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x04040404u), 0, t);
    am                = v_f32_max_b(am, t);
    t                 = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x02020202u), 0, t);
    am                = v_f32_max_b(am, t);
    t                 = v_f32_shuffle_b(am, (uchar256)(bm ^ 0x01010101u), 0, t);
    am                = v_f32_max_b(am, t);
    const uint64 e    = dsv4_q32_exp(am);
    const float128 q  = {dsv4_q32_half(hb.v1, e), dsv4_q32_half(hb.v2, e)};
    out_bf            = convert_float128_to_bfloat128(q, SW_RHNE);
  }

  // Lanes >= valid are already exact +0.0 from `smf_rescale_any` (silu(0)*0 = 0, Q32(0) = 0).
  return smf_sanitize_bf16(out_bf);
}

static inline void smf_process_row(tensor t_gate_up,
                                   tensor t_in_row_scale,
                                   tensor t_col_scale,
                                   tensor t_out_f8,
                                   tensor t_out_row_scale,
                                   const int inter,
                                   const int row,
                                   const float limit,
                                   const float neg_limit,
                                   const int has_lim,
                                   const int skip_q32) {
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;
  const float rs_up   = s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, t_in_row_scale));
  bfloat128 vmax_bf   = zbf;

  const int use_vlm  = (inter <= SMF_VLM_MAX_I) ? 1 : 0;
  const int n_passes = use_vlm ? 1 : 2;
  float64 isc        = (float64)0.0f;

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int pass = 0; pass < n_passes; ++pass) {
    int c = 0;
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int col = 0; col < inter; col += 128, ++c) {
      const int valid   = s_i32_min(128, inter - col);
      const bfloat128 q = smf_eval_chunk(t_gate_up, t_col_scale, col, row, inter, valid,
                                         rs_up, limit, neg_limit, has_lim, skip_q32);
      if (pass == 0) {
        if (use_vlm) {
          g_act_row[c] = q;
        }
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
      } else {
        smf_store_f8_128(t_out_f8, col, row, valid, q, isc);
      }
    }
    if (pass == 0) {
      isc = smf_finalize_row_scale(t_out_row_scale, row, vmax_bf);
    }
  }

  if (use_vlm) {
    int col = 0;
    int vi  = 0;
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (; col + 256 <= inter; col += 256, vi += 2) {
      smf_store_f8_256(t_out_f8, col, row, g_act_row[vi], g_act_row[vi + 1], isc);
    }
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (; col < inter; col += 128, ++vi) {
      smf_store_f8_128(t_out_f8, col, row, s_i32_min(128, inter - col), g_act_row[vi], isc);
    }
  }
}

void main(tensor t_gate_up,
          tensor t_in_row_scale,
          tensor t_col_scale,
          tensor t_out_f8,
          tensor t_out_row_scale,
          float limit,
          int num_rows,
          int inter,
          int flags) {
  const int out_d0 = (int)get_dim_size(t_out_f8, 0);
  const int out_d1 = (int)get_dim_size(t_out_f8, 1);
  const int in_d0  = (int)get_dim_size(t_gate_up, 0);
  const int in_d1  = (int)get_dim_size(t_gate_up, 1);

  int I = (inter > 0) ? s_i32_min(inter, out_d0) : out_d0;
  I     = s_i32_min(I, in_d0 >> 1);
  int T = (num_rows > 0) ? s_i32_min(num_rows, out_d1) : out_d1;
  T     = s_i32_min(T, in_d1);
  if (I <= 0 || T <= 0) {
    return;
  }

  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int r_begin = s_i32_max(beg[0], 0);
  const int r_end   = s_i32_min(end[0], T);
  if (r_begin >= r_end) {
    return;
  }

  const int has_lim     = (limit > 0.0f) ? 1 : 0;
  const float neg_limit = -limit;
  const int skip_q32    = (flags & 1) ? 1 : 0;

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int row = r_begin; row < r_end; ++row) {
    smf_process_row(t_gate_up, t_in_row_scale, t_col_scale, t_out_f8, t_out_row_scale,
                    I, row, limit, neg_limit, has_lim, skip_q32);
  }
}
