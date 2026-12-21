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
//   - mode == 3 (P6-15: Fused Post + Next `mhc_ms` Mean-Square Accumulation, 6 tensors, 2 SRFs):
//       Eliminates the 134 MB/call HBM re-read by `mhc_ms_bf16` right after `mhc_ms_post_bf16`.
//       Sweeps the FULL `k = 0..H-1` per token `t` (`grid = {1, T, 1}`, `box = {1, ceil(T/24), 1}`
//       or `box[0] == grid[0]`), writes `y_streams[k, 0..3, t]` BF16, accumulates exact
//       post-BF16-rounded `f32(bf16_rhne(y[k, i, t]))^2` via single-instruction `mac.bf16 acc_fp32`
//       with compensated two-accumulator join, and stores
//       `ms_out[t] = (1 / (4 * H)) * sum_{i=0..3, k=0..H-1} f32(bf16(y[k, i, t]))^2`
//       via 4B byte-masked write-through `v_f32_st_tnsr_partial` (identical to `mhc_ms_bf16.c`,
//       zero cross-TPC 256B cacheline false sharing across all 24 TPCs for any `T >= 1`).
//       For non-`ms_out` modes (`base_mode != 3`, including `0x30` Direct-RX), arbitrary
//       `box[0] < grid[0]` splitting along `dim0` (`kt_beg..kt_end`) writes strictly disjoint
//       256B cachelines per TPC, enabling 24/24-TPC 1-wave execution on small decode (`b=6, 8`).
//       Sub-op selected by `also_mix_streams` (SRF 1):
//         0 = mix + post (same y as mode 0) + ms_out[t]
//         1 = post broadcast add only (same y as mode 2) + ms_out[t]
//         2 = pre-collapse + mix (same h_agg & y as mode 1, also_mix=1) + ms_out[t]
//       NOTE: Tensor 5 (`ms_out`) is NEVER touched when `mode != 3`, preserving 100% binary and
//       runtime compatibility with existing 5-tensor callers (`mode in {0, 1, 2}`).
//
// Gaudi 2 TPC Hardware Optimizations (0-ULP / bit-exact to baseline):
//   - Dual-pipe `v_f32_mul_x2_svv_b` + `v_f32_mac_x2_svv_b` (128 FP32 FMAs/cycle) across all 4
//     output streams simultaneously (4-way interleaved accumulators saturate the 4-cycle FMA pipe
//     with zero NOP bubbles, cutting full-tile compute from 52.0 to 31.5 cycles/tile -> HBM-bound).
//   - Persistent `int5` coordinate increments (`+128` on dim0) eliminate inner-loop `set_indx` and
//     IRF copy overhead, packing all 5 `ld_tnsr l0cs` + 4 `st_tnsr` into existing VPU bundles.
//   - 32-token private SLM coefficient strip cache (`w_slm[4][32]`, `m_slm[16][32]`) for multi-token
//     boxes (`T >= 24`): batch-loads contiguous `h_vec[t0..t0+chunk-1, c]` and `h_res[t0..t0+chunk-1, c]`
//     once per 32 tokens before `y_streams` writes evict L0D (eliminating ~96% of scalar HBM misses).
//   - Hoisted mode-3 butterfly shuffle masks + `tpc_rcp_nonneg_f32` and 1-cycle `v_f32_mac_x2_b`.
//   - Zero SFU LUT usage -> `.tpc_metadata[4] == 0x00`, 0 B `.rodata`, 0 VLM spills.
//
// Token-major coefficient layouts match `mhc_sinkhorn_f32.c` and `mhc_collapse_bf16.c` directly:
//   - `h_res` (`comb_t`): FP32 Synapse {T, 16} (dim0 = token t, dim1 = row*4 + col)
//   - `h_vec` (`pre_t` / `post_t`): FP32 Synapse {T, 4} (dim0 = token t, dim1 = stream i)
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c mhc_ms_post_bf16.c -o mhc_ms_post_bf16.o
//
//   - mode == 4 (Wave-23D Super-Kernel: Post-Residual + Optional MS + Next-Sublayer Pre-Collapse
//       RMSNorm + Q32 / Direct FP8, 13 or 14 tensors, 3 SRFs; supports Direct-RX `mode = 0x34`!):
//       Eliminates the full 4-stream `y_streams` HBM re-read (`4 * H * T * 2 B` = 80 MiB/stage at
//       `T=2048`) by collapsing `y_streams` with `next_pre` IN REGISTERS during the post-scatter
//       store pass, caching the collapsed 1-stream row in 12 KiB VLM (`H <= 6144`, `H % 128 == 0`),
//       and emitting next-sublayer `norm_out` (BF16), `norm_out_q` (BF16 Q32 or FP8_143+row_scale),
//       and optional dual `norm_out_f8` (FP8_143+row_scale alongside BF16 Q32) with 0-ULP math
//       parity to `mhc_ms_post_bf16` (mode 3) + `banz_dsv4_hc_norm_q32_bf16`.
//       `also_mix_streams` (SRF 1) carries `norm_flags`:
//         bit 0 (1):  emit `ms_out[t]` to T5
//         bit 1 (2):  write BF16 `norm_out` to T11
//         bit 2 (4):  write BF16 Q32 `norm_out_q` to T12
//         bit 3 (8):  write FP8_143 + FP32 row_scale to T12 (`[H, T, 2]`, mutually exclusive w/ bit 2)
//         bit 5 (32): write FP8_143 + FP32 row_scale to T13 (`[H, T, 2]`, usable alongside bit 2)
//       NOTE: Tensors 9..13 and SRF 2 (`norm_eps`) are NEVER accessed when `base_mode != 4`,
//       preserving 100% binary & runtime compatibility with all existing 5/6/9-tensor callers.
//
// Tensor 0 (x_streams):   BF16 [H, 4, T]  input 4-stream residual state
// Tensor 1 (h_sub):       BF16 [H, T]     sublayer output `h_out` (mode 0/2/3:0,1/4) or `h_agg` (mode 1/3:2)
// Tensor 2 (h_res):       FP32 [T, 16]    Sinkhorn 4x4 doubly-stochastic mixing matrix `comb_t`
// Tensor 3 (h_vec):       FP32 [T, 4]     `post_t` or `pre_t`
// Tensor 4 (y_streams):   BF16 [H, 4, T]  updated 4-stream residual state (may alias x_streams)
// Tensor 5 (ms_out):      FP32 [T]        OPTIONAL next-sublayer mean-square (base_mode == 3 or (4 && bit 0))
// Tensor 6 (rx0):         BF16 [H, T]     OPTIONAL peer 0 RX buffer (ONLY used when n_peers >= 1!)
// Tensor 7 (rx1):         BF16 [H, T]     OPTIONAL peer 1 RX buffer (ONLY used when n_peers >= 2!)
// Tensor 8 (rx2):         BF16 [H, T]     OPTIONAL peer 2 RX buffer (ONLY used when n_peers >= 3!)
// Tensor 9 (next_pre):    FP32 [T, 4]     OPTIONAL next-sublayer pre_t (ONLY used when base_mode == 4!)
// Tensor 10 (norm_weight):BF16 [H]        OPTIONAL next-sublayer RMSNorm weight (ONLY base_mode == 4!)
// Tensor 11 (norm_out):   BF16 [H, T]     OPTIONAL next-sublayer BF16 normed output (base_mode == 4 && bit 1)
// Tensor 12 (norm_out_q): BF16 [H, T] or FP8_143 [H, T, 2] OPTIONAL next-sublayer Q32/FP8 (base_mode == 4 && bits 2|3)
// Tensor 13 (norm_out_f8):FP8_143 [H, T, 2] OPTIONAL dual FP8_143 + row_scale (base_mode == 4 && bit 5)
// SRF 0 (mode):             int         bits [3:0] base_mode (0..4); bits [5:4] n_peers in [0..3]
// SRF 1 (also_mix_streams): int         base_mode 1: mix flag; base_mode 3: sub-op; base_mode 4: norm_flags
// SRF 2 (norm_eps):         float       OPTIONAL RMSNorm epsilon (ONLY used when base_mode == 4!)

#include "../common/tpc_math_safe.h"

#define MHC_SUPER_VLM_CHUNKS 48
#define MHC_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

#ifdef __TPC__
static __local__ bfloat128 g_mhc_super_y[MHC_SUPER_VLM_CHUNKS];
static __local__ bfloat128 g_mhc_super_w[MHC_SUPER_VLM_CHUNKS];
#else
static bfloat128 g_mhc_super_y[MHC_SUPER_VLM_CHUNKS];
static bfloat128 g_mhc_super_w[MHC_SUPER_VLM_CHUNKS];
#endif

// Strictly lane-local even/odd paired BF16 <-> FP32 conversion (zero extra SW_LINEAR shuffles).
// Full 256B loads use SW_L0CS; sub-256B partial loads and all stores NEVER use SW_L0CS.
static inline bfloat128 mhc_ld_bf16_full_raw(tensor t, int5 coord) {
  return v_bf16_ld_tnsr_b(coord, t, SW_L0CS);
}

static inline float128 mhc_ld_bf16(tensor t, int5 coord, int valid) {
  const bfloat128 raw =
      (valid == 128)
          ? v_bf16_ld_tnsr_b(coord, t, SW_L0CS)
          : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0, 0);
  return v_convert_bf16_to_f32_all_b(raw);
}

// Strict left-to-right canonical FP32 -> BF16 RNE reduction matching `banz_roce_reduce_bf16`
// bit-for-bit (`(((h_sub + rx0) + rx1) + rx2)` without compiler reassociation).
static inline float128 mhc_reduce4_bf16_raw(bfloat128 raw0, bfloat128 raw1,
                                            bfloat128 raw2, bfloat128 raw3) {
  const float128 f0 = v_convert_bf16_to_f32_all_b(raw0);
  const float128 f1 = v_convert_bf16_to_f32_all_b(raw1);
  float128 acc;
  acc.v1 = v_f32_add_b(f0.v1, f1.v1);
  acc.v2 = v_f32_add_b(f0.v2, f1.v2);
  const float128 f2 = v_convert_bf16_to_f32_all_b(raw2);
  acc.v1 = v_f32_add_b(acc.v1, f2.v1);
  acc.v2 = v_f32_add_b(acc.v2, f2.v2);
  const float128 f3 = v_convert_bf16_to_f32_all_b(raw3);
  acc.v1 = v_f32_add_b(acc.v1, f3.v1);
  acc.v2 = v_f32_add_b(acc.v2, f3.v2);
  const bfloat128 reduced_bf = convert_float128_to_bfloat128(acc, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(reduced_bf);
}

static inline float128 mhc_ld_hsub(tensor h_sub, tensor rx0, tensor rx1, tensor rx2,
                                   int n_peers, int5 coord, int valid) {
  float128 acc = mhc_ld_bf16(h_sub, coord, valid);
  if (n_peers == 0) {
    return acc;
  }
  const float128 p0 = mhc_ld_bf16(rx0, coord, valid);
  acc.v1 = v_f32_add_b(acc.v1, p0.v1);
  acc.v2 = v_f32_add_b(acc.v2, p0.v2);
  if (n_peers >= 2) {
    const float128 p1 = mhc_ld_bf16(rx1, coord, valid);
    acc.v1 = v_f32_add_b(acc.v1, p1.v1);
    acc.v2 = v_f32_add_b(acc.v2, p1.v2);
  }
  if (n_peers >= 3) {
    const float128 p2 = mhc_ld_bf16(rx2, coord, valid);
    acc.v1 = v_f32_add_b(acc.v1, p2.v1);
    acc.v2 = v_f32_add_b(acc.v2, p2.v2);
  }
  const bfloat128 reduced_bf = convert_float128_to_bfloat128(acc, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(reduced_bf);
}

static inline float128 mhc_ld_hsub_full(tensor h_sub, tensor rx0, tensor rx1, tensor rx2,
                                        int n_peers, int5 coord) {
  float128 acc = v_convert_bf16_to_f32_all_b(mhc_ld_bf16_full_raw(h_sub, coord));
  if (n_peers == 0) {
    return acc;
  }
  const float128 p0 = v_convert_bf16_to_f32_all_b(mhc_ld_bf16_full_raw(rx0, coord));
  acc.v1 = v_f32_add_b(acc.v1, p0.v1);
  acc.v2 = v_f32_add_b(acc.v2, p0.v2);
  if (n_peers >= 2) {
    const float128 p1 = v_convert_bf16_to_f32_all_b(mhc_ld_bf16_full_raw(rx1, coord));
    acc.v1 = v_f32_add_b(acc.v1, p1.v1);
    acc.v2 = v_f32_add_b(acc.v2, p1.v2);
  }
  if (n_peers >= 3) {
    const float128 p2 = v_convert_bf16_to_f32_all_b(mhc_ld_bf16_full_raw(rx2, coord));
    acc.v1 = v_f32_add_b(acc.v1, p2.v1);
    acc.v2 = v_f32_add_b(acc.v2, p2.v2);
  }
  const bfloat128 reduced_bf = convert_float128_to_bfloat128(acc, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(reduced_bf);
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

#include "../common/mhc_post_sum.h"

// ---- Super-Kernel (`base_mode == 4`) 0-ULP RMSNorm + Q32 + Direct FP8 Helpers ----

static inline float64 mhc_super_up(float64 x) { return (float64)((uint64)x + 1u); }
static inline float64 mhc_super_dn(float64 x) { return (float64)((uint64)x - 1u); }

static inline float64 mhc_super_div_rn(float64 a, float64 d, float64 r) {
  const float64 q0 = a * r;
  const float64 q = v_f32_mac_b(v_f32_mac_b(-q0, d, a, 0), r, q0, 0);
  const float64 up = mhc_super_up(q);
  const float64 dn = mhc_super_dn(q);
  const float64 e = v_f32_mac_b(-q, d, a, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, d * ((up - q) * 0.5f), up, q);
  const float64 rn = v_f32_sel_less_f32_b(e, -(d * ((q - dn) * 0.5f)), dn, pick);
  return v_f32_sel_eq_u32_b((uint64)a, 0x7F800000u, a, rn);
}

static inline float64 mhc_super_sqrt_rn(float64 v, float64 y) {
  const float64 h = 0.5f * y;
  const float64 s0 = v * y;
  const float64 s = v_f32_mac_b(v_f32_mac_b(-s0, s0, v, 0), h, s0, 0);
  const float64 up = mhc_super_up(s);
  const float64 dn = mhc_super_dn(s);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-s, up, v, 0), 0.0f, up, s);
  return v_f32_sel_leq_f32_b(v_f32_mac_b(-s, dn, v, 0), 0.0f, dn, pick);
}

static inline float64 mhc_super_rcp_rn(float64 s, float64 r0) {
  const float64 r = v_f32_mac_b(v_f32_mac_b(-s, r0, 1.0f, 0), r0, r0, 0);
  const float64 up = mhc_super_up(r);
  const float64 dn = mhc_super_dn(r);
  const float64 e = v_f32_mac_b(-s, r, 1.0f, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, s * ((up - r) * 0.5f), up, r);
  return v_f32_sel_less_f32_b(e, -(s * ((r - dn) * 0.5f)), dn, pick);
}

static inline float64 mhc_super_rsqrt_seed(float64 v) {
  const uint64 vb = (uint64)v;
  const float64 safe = v_f32_sel_grt_f32_b(v, 0.0f, v_f32_sel_eq_u32_b(vb, 0x7F800000u, 1.0f, v), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return y;
}

static inline float64 mhc_super_rstd(float64 sumsq, float64 d, float64 inv_d_seed, float eps) {
  const float64 ms = mhc_super_div_rn(sumsq, d, inv_d_seed);
#ifdef __TPC__
  const float64 v = v_f32_add_b(ms, eps);
#else
  const float64 v = ms + eps;
#endif
  const float64 y = mhc_super_rsqrt_seed(v);
  const float64 s = mhc_super_sqrt_rn(v, y);
  const float64 r = mhc_super_rcp_rn(s, y);
  const float64 r_fin = v_f32_sel_eq_f32_b(v, 0.0f, (float64)(uint64)0x7F800000u, r);
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, r_fin);
}

static inline float64 mhc_super_dg_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, MHC_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 mhc_super_all_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  return mhc_super_dg_max(x, m4, m2, m1);
}

static inline bfloat128 mhc_super_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 mhc_super_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 mhc_super_round_e4m3(float64 v) {
  const uint64 vb = (uint64)v;
  const uint64 ab = vb & 0x7FFFFFFFu;
  const uint64 exp_m = v_u32_max_b(ab & 0x7F800000u, 0x3C800000u);
  const float64 magic = (float64)(exp_m + 0x0A400000u);
  const float64 up = (float64)ab + magic;
  const float64 r = up - magic;
  return (float64)((uint64)r | (vb & 0x80000000u));
}

static inline bfloat128 mhc_super_q32_one(bfloat128 nb, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float128 f = convert_bfloat128_to_float128(nb, 0);
  const float64 amax = mhc_super_dg_max(v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)), m4, m2, m1);
  const uint64 tb = (uint64)(v_f32_max_b(amax, 1e-4f) * (1.0f / 448.0f));
  const uint64 sc_u = (tb + 0x007FFFFFu) & 0x7F800000u;
  const float64 s = (float64)sc_u;
  const float64 inv = (float64)(0x7F000000u - sc_u);
  float128 q;
  q.v1 = mhc_super_round_e4m3(v_f32_min_b(v_f32_max_b(f.v1 * inv, -448.0f), 448.0f)) * s;
  q.v2 = mhc_super_round_e4m3(v_f32_min_b(v_f32_max_b(f.v2 * inv, -448.0f), 448.0f)) * s;
  return convert_float128_to_bfloat128(q, SW_RHNE);
}

static inline bfloat128 mhc_super_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -240.0f), 240.0f);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -240.0f), 240.0f);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

static inline bfloat128 mhc_super_collapse_128(bfloat128 ob0, bfloat128 ob1,
                                               bfloat128 ob2, bfloat128 ob3,
                                               float p0, float p1, float p2, float p3) {
  const float128 f0 = convert_bfloat128_to_float128(ob0, 0);
  const float128 f1 = convert_bfloat128_to_float128(ob1, 0);
  const float128 f2 = convert_bfloat128_to_float128(ob2, 0);
  const float128 f3 = convert_bfloat128_to_float128(ob3, 0);
  float128 y;
  y.v1 = (((0.0f + (p0 * f0.v1)) + (p1 * f1.v1)) + (p2 * f2.v1)) + (p3 * f3.v1);
  y.v2 = (((0.0f + (p0 * f0.v2)) + (p1 * f1.v2)) + (p2 * f2.v2)) + (p3 * f3.v2);
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

#ifdef __TPC__
static inline void mhc_super_emit_f8(tensor norm_out_q,
                                     tensor norm_out_f8,
                                     int do_dual_f8,
                                     int row,
                                     int hidden,
                                     int rs_col,
                                     int rs_row,
                                     float64 sc,
                                     float64 isc) {
  if (do_dual_f8) {
    v_f8_st_tnsr_partial((int5){rs_col, rs_row, 1, 0, 0}, norm_out_f8, (minifloat256)sc, 3, 0, 0);
  } else {
    v_f8_st_tnsr_partial((int5){rs_col, rs_row, 1, 0, 0}, norm_out_q, (minifloat256)sc, 3, 0, 0);
  }
  int col = 0;
  int vi  = 0;
  #pragma clang loop unroll(disable)
  for (; col + 256 <= hidden; col += 256, vi += 2) {
    const bfloat128 q0    = mhc_super_scale_clamp_rto_bf16(g_mhc_super_y[vi], isc);
    const bfloat128 q1    = mhc_super_scale_clamp_rto_bf16(g_mhc_super_y[vi + 1], isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (do_dual_f8) {
      v_f8_st_tnsr((int5){col, row, 0, 0, 0}, norm_out_f8, mf, 0);
    } else {
      v_f8_st_tnsr((int5){col, row, 0, 0, 0}, norm_out_q, mf, 0);
    }
  }
  if (col < hidden) {
    const bfloat128 q0    = mhc_super_scale_clamp_rto_bf16(g_mhc_super_y[vi], isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (do_dual_f8) {
      v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, norm_out_f8, mf, 127, 0, 0);
    } else {
      v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, norm_out_q, mf, 127, 0, 0);
    }
  }
}
#endif

static inline void mhc_super_write_norm(tensor norm_weight,
                                        tensor norm_out,
                                        tensor norm_out_q,
                                        tensor norm_out_f8,
                                        int row,
                                        int hidden,
                                        int norm_flags,
                                        float64 rstd,
                                        int use_w_cache,
                                        int rs_col,
                                        int rs_row,
                                        uchar256 m4,
                                        uchar256 m2,
                                        uchar256 m1) {
  const int do_out     = (norm_flags & 2) ? 1 : 0;
  const int do_q_bf16  = (norm_flags & 4) ? 1 : 0;
  const int do_q_f8    = (norm_flags & 8) ? 1 : 0;
  const int do_dual_f8 = (norm_flags & 32) ? 1 : 0;
  const int do_any_q   = (do_q_bf16 || do_q_f8 || do_dual_f8) ? 1 : 0;
  const int do_any_f8  = (do_q_f8 || do_dual_f8) ? 1 : 0;

  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int col = 0; col < hidden; col += 128) {
    const int ci = col >> 7;
    const bfloat128 yb = g_mhc_super_y[ci];
    const bfloat128 wb = use_w_cache ? g_mhc_super_w[ci]
                                     : v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, norm_weight);
    const float128 y = convert_bfloat128_to_float128(yb, 0);
    const float128 w = convert_bfloat128_to_float128(wb, 0);
    float128 n;
    n.v1 = w.v1 * (y.v1 * rstd);
    n.v2 = w.v2 * (y.v2 * rstd);
    const bfloat128 nb = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (do_out) {
      v_bf16_st_tnsr(at, norm_out, nb);
    }
    if (do_any_q) {
      const bfloat128 qb = mhc_super_q32_one(nb, m4, m2, m1);
      if (do_q_bf16) {
        v_bf16_st_tnsr(at, norm_out_q, qb);
      }
      if (do_any_f8) {
        const bfloat128 qbs = mhc_super_sanitize_bf16(qb);
        g_mhc_super_y[ci] = qbs;
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(qbs));
      }
    }
  }

  if (do_any_f8) {
#ifdef __TPC__
    const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
    const float64 amax = mhc_super_sanitize_f32(mhc_super_all_max(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
    const float64 sc   = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
    const float64 isc  = tpc_rcp_nonneg_f32(sc);
    mhc_super_emit_f8(norm_out_q, norm_out_f8, do_dual_f8, row, hidden, rs_col, rs_row, sc, isc);
#else
    (void)norm_out_f8;
    (void)rs_col;
    (void)rs_row;
#endif
  }
}

#define MHC_COEF_STRIP 32

// 4-way unrolled contiguous strip loader from HBM `[T, C]` into private SLM `DST[0..CHUNK-1]`.
#define MHC_LOAD_STRIP_ROW(TNSR, T0, COL, CHUNK, DST) do {                     \
    int _dt = 0;                                                               \
    int5 _c0 = {(T0), (COL), 0, 0, 0};                                         \
    int5 _c1 = {(T0) + 1, (COL), 0, 0, 0};                                     \
    int5 _c2 = {(T0) + 2, (COL), 0, 0, 0};                                     \
    int5 _c3 = {(T0) + 3, (COL), 0, 0, 0};                                     \
    _Pragma("clang loop unroll(disable)")                                      \
    for (; _dt + 3 < (CHUNK); _dt += 4) {                                      \
      const float _v0 = s_f32_ld_g(gen_addr(_c0, (TNSR)));                     \
      const float _v1 = s_f32_ld_g(gen_addr(_c1, (TNSR)));                     \
      const float _v2 = s_f32_ld_g(gen_addr(_c2, (TNSR)));                     \
      const float _v3 = s_f32_ld_g(gen_addr(_c3, (TNSR)));                     \
      _c0[0] += 4;                                                             \
      _c1[0] += 4;                                                             \
      _c2[0] += 4;                                                             \
      _c3[0] += 4;                                                             \
      (DST)[_dt]     = _v0;                                                    \
      (DST)[_dt + 1] = _v1;                                                    \
      (DST)[_dt + 2] = _v2;                                                    \
      (DST)[_dt + 3] = _v3;                                                    \
    }                                                                          \
    _Pragma("clang loop unroll(disable)")                                      \
    for (; _dt < (CHUNK); ++_dt) {                                             \
      (DST)[_dt] = s_f32_ld_g(gen_addr(_c0, (TNSR)));                          \
      _c0[0] += 1;                                                             \
    }                                                                          \
  } while (0)

void main(tensor x_streams,
          tensor h_sub,
          tensor h_res,
          tensor h_vec,
          tensor y_streams,
          tensor ms_out,
          tensor rx0,
          tensor rx1,
          tensor rx2,
          tensor next_pre,
          tensor norm_weight,
          tensor norm_out,
          tensor norm_out_q,
          tensor norm_out_f8,
          int mode,
          int also_mix_streams,
          float norm_eps) {
  if (mode < 0 || (mode & ~0x3F) != 0) {
    return;
  }
  const int base_mode = mode & 0x0F;
  const int n_peers   = (mode >> 4) & 0x03;
  if (base_mode > 4) {
    return;
  }
  const int is_super = (base_mode == 4) ? 1 : 0;
  const int norm_flags = is_super ? also_mix_streams : 0;
  if (is_super) {
    if ((norm_flags & ~0x2F) != 0) {
      return;
    }
    if (((norm_flags & 4) != 0 && (norm_flags & 8) != 0) ||
        ((norm_flags & 8) != 0 && (norm_flags & 32) != 0)) {
      return;
    }
  }
  const int emit_ms  = (base_mode == 3 || (is_super && (norm_flags & 1) != 0)) ? 1 : 0;
  const int sub_mode = (base_mode == 3) ? also_mix_streams : (is_super ? 0 : base_mode);
  if (base_mode == 3 && (sub_mode < 0 || sub_mode > 2)) {
    return;
  }
  // Fused Direct-RX peer reduction only applies when `h_sub` is read-only (post-residual modes).
  if (n_peers != 0 && ((base_mode == 1) || (base_mode == 3 && sub_mode == 2))) {
    return;
  }
  const int write_y  = (is_super || emit_ms || base_mode != 1 || also_mix_streams != 0) ? 1 : 0;
  const int need_mix = is_super
                           ? 1
                           : (emit_ms
                                  ? ((sub_mode == 0 || sub_mode == 2) ? 1 : 0)
                                  : ((base_mode == 0 || (base_mode == 1 && also_mix_streams != 0)) ? 1 : 0));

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
  if (n_peers >= 1) {
    hidden = s_i32_min(hidden, get_dim_size(rx0, 0));
  }
  if (n_peers >= 2) {
    hidden = s_i32_min(hidden, get_dim_size(rx1, 0));
  }
  if (n_peers >= 3) {
    hidden = s_i32_min(hidden, get_dim_size(rx2, 0));
  }
  if (is_super) {
    if (get_dim_size(next_pre, 1) < 4) {
      return;
    }
    hidden = s_i32_min(hidden, get_dim_size(norm_weight, 0));
    if ((norm_flags & 2) != 0) {
      hidden = s_i32_min(hidden, get_dim_size(norm_out, 0));
    }
    if ((norm_flags & 12) != 0) {
      hidden = s_i32_min(hidden, get_dim_size(norm_out_q, 0));
    }
    if ((norm_flags & 32) != 0) {
      hidden = s_i32_min(hidden, get_dim_size(norm_out_f8, 0));
    }
    if (hidden <= 0 || (hidden & 127) != 0 || (hidden >> 7) > MHC_SUPER_VLM_CHUNKS) {
      return;
    }
  }
  if (hidden <= 0) {
    return;
  }

  const int num_toks = get_dim_size(x_streams, 2);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  // Modes 3 & 4 compute full hidden-dim reductions per token: require grid={1, T, 1}.
  if ((emit_ms || is_super) && begin[0] != 0) {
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
  if (n_peers >= 1) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(rx0, 1));
  }
  if (n_peers >= 2) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(rx1, 1));
  }
  if (n_peers >= 3) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(rx2, 1));
  }
  if (is_super) {
    eff_toks = s_i32_min(eff_toks, get_dim_size(next_pre, 0));
    if ((norm_flags & 2) != 0) {
      eff_toks = s_i32_min(eff_toks, get_dim_size(norm_out, 1));
    }
    if ((norm_flags & 12) != 0) {
      eff_toks = s_i32_min(eff_toks, get_dim_size(norm_out_q, 1));
    }
    if ((norm_flags & 32) != 0) {
      eff_toks = s_i32_min(eff_toks, get_dim_size(norm_out_f8, 1));
    }
  }
  const int t_beg = s_i32_max(begin[1], 0);
  const int t_end = s_i32_min(end[1], eff_toks);

  const int max_kt = (hidden + 127) >> 7;
  const int kt_beg = (emit_ms || is_super) ? 0 : s_i32_max(begin[0], 0);
  const int kt_end = (emit_ms || is_super) ? max_kt : s_i32_min(end[0], max_kt);
  if (t_beg >= t_end || kt_beg >= kt_end) {
    return;
  }

  const int full_tiles = ((hidden & 127) == 0) ? 1 : 0;
  const int use_strip  = ((t_end - t_beg) > 1) ? 1 : 0;

  // Hoist butterfly shuffle masks and reciprocals outside the token loop.
  uchar256 m4 = (uchar256)0;
  uchar256 m2 = (uchar256)0;
  uchar256 m1 = (uchar256)0;
  float64 inv_4h = 0.0f;
  float64 h_vec_f = 0.0f;
  float64 inv_h_seed = 0.0f;
  if (emit_ms || is_super) {
    const uint64 lid     = read_lane_id_4b_b();
    const uint64 g8      = lid & 7u;
    const uint64 grp_bit = (lid & 8u) << 2u;
    m4     = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
    m2     = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
    m1     = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
    if (emit_ms) {
      inv_4h = tpc_rcp_nonneg_f32((float64)(float)(hidden * 4));
    }
    if (is_super) {
      h_vec_f    = (float64)(float)hidden;
      inv_h_seed = tpc_rcp_nonneg_f32(h_vec_f);
    }
  }

  const int use_w_cache = (is_super && use_strip) ? 1 : 0;
  if (use_w_cache) {
    #pragma clang loop unroll(disable)
    for (int col = 0; col < hidden; col += 128) {
      g_mhc_super_w[col >> 7] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, norm_weight);
    }
  }
  int rs_row = 0;
  int rs_col = 0;
  if (is_super && ((norm_flags & 40) != 0)) {
    rs_col = t_beg << 2;
    #pragma clang loop unroll(disable)
    while (rs_col >= hidden) {
      rs_col -= hidden;
      rs_row += 1;
    }
  }

  // Private SLM coefficient strip buffers (3,072 B out of 16 KiB SLM, 0 B VLM).
  float w_slm[4][MHC_COEF_STRIP];
  float m_slm[16][MHC_COEF_STRIP];
  float p_slm[4][MHC_COEF_STRIP];

  #pragma clang loop unroll(disable)
  for (int t0 = t_beg; t0 < t_end; t0 += MHC_COEF_STRIP) {
    const int chunk = s_i32_min(MHC_COEF_STRIP, t_end - t0);
    if (use_strip) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 4; ++c) {
        MHC_LOAD_STRIP_ROW(h_vec, t0, c, chunk, w_slm[c]);
      }
      if (need_mix != 0) {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 16; ++c) {
          MHC_LOAD_STRIP_ROW(h_res, t0, c, chunk, m_slm[c]);
        }
      }
      if (is_super) {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 4; ++c) {
          MHC_LOAD_STRIP_ROW(next_pre, t0, c, chunk, p_slm[c]);
        }
      }
    }

    #pragma clang loop unroll(disable)
    for (int dt = 0; dt < chunk; ++dt) {
      const int t = t0 + dt;
      float w0, w1, w2, w3;
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      // Column-indexed m[i][j] = comb_t[t, j*4 + i] implements einsum("tji,tjh->tih") (H_res^T @ x).
      float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m03 = 0.0f;
      float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
      float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
      float m30 = 0.0f, m31 = 0.0f, m32 = 0.0f, m33 = 0.0f;
      if (use_strip) {
        w0 = w_slm[0][dt];
        w1 = w_slm[1][dt];
        w2 = w_slm[2][dt];
        w3 = w_slm[3][dt];
        if (need_mix != 0) {
          m00 = m_slm[ 0][dt]; m01 = m_slm[ 4][dt]; m02 = m_slm[ 8][dt]; m03 = m_slm[12][dt];
          m10 = m_slm[ 1][dt]; m11 = m_slm[ 5][dt]; m12 = m_slm[ 9][dt]; m13 = m_slm[13][dt];
          m20 = m_slm[ 2][dt]; m21 = m_slm[ 6][dt]; m22 = m_slm[10][dt]; m23 = m_slm[14][dt];
          m30 = m_slm[ 3][dt]; m31 = m_slm[ 7][dt]; m32 = m_slm[11][dt]; m33 = m_slm[15][dt];
        }
        if (is_super) {
          p0 = p_slm[0][dt];
          p1 = p_slm[1][dt];
          p2 = p_slm[2][dt];
          p3 = p_slm[3][dt];
        }
      } else {
        int5 hc = {t, 0, 0, 0, 0};
        w0 = s_f32_ld_g(gen_addr(hc, h_vec)); hc[1] = 1;
        w1 = s_f32_ld_g(gen_addr(hc, h_vec)); hc[1] = 2;
        w2 = s_f32_ld_g(gen_addr(hc, h_vec)); hc[1] = 3;
        w3 = s_f32_ld_g(gen_addr(hc, h_vec));
        if (need_mix != 0) {
          int5 rc = {t, 0, 0, 0, 0};
          m00 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  4;
          m01 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  8;
          m02 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 12;
          m03 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  1;
          m10 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  5;
          m11 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  9;
          m12 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 13;
          m13 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  2;
          m20 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  6;
          m21 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 10;
          m22 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 14;
          m23 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  3;
          m30 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] =  7;
          m31 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 11;
          m32 = s_f32_ld_g(gen_addr(rc, h_res)); rc[1] = 15;
          m33 = s_f32_ld_g(gen_addr(rc, h_res));
        }
        if (is_super) {
          int5 pc = {t, 0, 0, 0, 0};
          p0 = s_f32_ld_g(gen_addr(pc, next_pre)); pc[1] = 1;
          p1 = s_f32_ld_g(gen_addr(pc, next_pre)); pc[1] = 2;
          p2 = s_f32_ld_g(gen_addr(pc, next_pre)); pc[1] = 3;
          p3 = s_f32_ld_g(gen_addr(pc, next_pre));
        }
      }

      float128 ss = {0.0f, 0.0f};
      float128 ss_n0 = {0.0f, 0.0f};
      float128 ss_n1 = {0.0f, 0.0f};

#define MHC_LOAD_RAW_5_C(CX0, CX1, CX2, CX3, CHO, RX0, RX1, RX2, RX3, RHO) do { \
        (RX0) = mhc_ld_bf16_full_raw(x_streams, (CX0));                         \
        (RX1) = mhc_ld_bf16_full_raw(x_streams, (CX1));                         \
        (RX2) = mhc_ld_bf16_full_raw(x_streams, (CX2));                         \
        (RX3) = mhc_ld_bf16_full_raw(x_streams, (CX3));                         \
        (RHO) = mhc_ld_bf16_full_raw(h_sub,     (CHO));                         \
      } while (0)

#define MHC_ADV_5_C(CX0, CX1, CX2, CX3, CHO) do {                               \
        (CX0)[0] += 128; (CX1)[0] += 128; (CX2)[0] += 128; (CX3)[0] += 128;     \
        (CHO)[0] += 128;                                                        \
      } while (0)

#ifdef __TPC__
#define MHC_ACC_BF16_SQ_FULL(OBF) do {                                          \
        ss = v_bf16_mac_acc32_b((OBF), (OBF), ss);                              \
      } while (0)
#else
#define MHC_ACC_BF16_SQ_FULL(OBF) do {                                          \
        const float128 _rf = v_convert_bf16_to_f32_all_b((OBF));                \
        ss = v_f32_mac_x2_b(_rf, _rf.v1, _rf.v2, ss);                           \
      } while (0)
#endif

      // 4-stream interleaved dual-pipe x2 FMA (128 FP32 FMAs/cycle, 0 NOP bubbles, 0-ULP exact).
#define MHC_COMPUTE_TILE_X2(SY0, SY1, SY2, SY3, RX0, RX1, RX2, RX3, RHO, DO_MS) do { \
        const float128 _ho = v_convert_bf16_to_f32_all_b((RHO));                \
        const float128 _x0 = v_convert_bf16_to_f32_all_b((RX0));                \
        const float128 _x1 = v_convert_bf16_to_f32_all_b((RX1));                \
        const float128 _x2 = v_convert_bf16_to_f32_all_b((RX2));                \
        const float128 _x3 = v_convert_bf16_to_f32_all_b((RX3));                \
        float128 _a0 = v_f32_mul_x2_svv_b(w0, _ho.v1, _ho.v2);                  \
        float128 _a1 = v_f32_mul_x2_svv_b(w1, _ho.v1, _ho.v2);                  \
        float128 _a2 = v_f32_mul_x2_svv_b(w2, _ho.v1, _ho.v2);                  \
        float128 _a3 = v_f32_mul_x2_svv_b(w3, _ho.v1, _ho.v2);                  \
        _a0 = v_f32_mac_x2_svv_b(m00, _x0.v1, _x0.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m10, _x0.v1, _x0.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m20, _x0.v1, _x0.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m30, _x0.v1, _x0.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m01, _x1.v1, _x1.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m11, _x1.v1, _x1.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m21, _x1.v1, _x1.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m31, _x1.v1, _x1.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m02, _x2.v1, _x2.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m12, _x2.v1, _x2.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m22, _x2.v1, _x2.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m32, _x2.v1, _x2.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m03, _x3.v1, _x3.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m13, _x3.v1, _x3.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m23, _x3.v1, _x3.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m33, _x3.v1, _x3.v2, _a3);                     \
        const bfloat128 _ob0 = convert_float128_to_bfloat128(_a0, SW_RHNE);     \
        const bfloat128 _ob1 = convert_float128_to_bfloat128(_a1, SW_RHNE);     \
        const bfloat128 _ob2 = convert_float128_to_bfloat128(_a2, SW_RHNE);     \
        const bfloat128 _ob3 = convert_float128_to_bfloat128(_a3, SW_RHNE);     \
        v_bf16_st_tnsr((SY0), y_streams, _ob0);                                 \
        v_bf16_st_tnsr((SY1), y_streams, _ob1);                                 \
        v_bf16_st_tnsr((SY2), y_streams, _ob2);                                 \
        v_bf16_st_tnsr((SY3), y_streams, _ob3);                                 \
        if (DO_MS) {                                                            \
          MHC_ACC_BF16_SQ_FULL(_ob0);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob1);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob2);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob3);                                           \
        }                                                                       \
      } while (0)

      // Software-pipelined full-tile loop (128 BF16 elems/iter, double-buffered loads) with
      // persistent `int5` coordinate increments (0 VLM spills, compact .text).
#define MHC_RUN_PIPELINED_X2() do {                                             \
        const int k0 = kt_beg << 7;                                             \
        int5 lx0 = {k0, 0, t, 0, 0}, lx1 = {k0, 1, t, 0, 0};                    \
        int5 lx2 = {k0, 2, t, 0, 0}, lx3 = {k0, 3, t, 0, 0};                    \
        int5 lho = {k0, t, 0, 0, 0};                                            \
        int5 sy0 = {k0, 0, t, 0, 0}, sy1 = {k0, 1, t, 0, 0};                    \
        int5 sy2 = {k0, 2, t, 0, 0}, sy3 = {k0, 3, t, 0, 0};                    \
        bfloat128 p0_x0, p0_x1, p0_x2, p0_x3, p0_ho;                            \
        MHC_LOAD_RAW_5_C(lx0, lx1, lx2, lx3, lho, p0_x0, p0_x1, p0_x2, p0_x3, p0_ho); \
        MHC_ADV_5_C(lx0, lx1, lx2, lx3, lho);                                   \
        _Pragma("clang loop unroll(disable)")                                   \
        for (int kt = kt_beg; kt < kt_end; ++kt) {                              \
          bfloat128 p1_x0 = (bfloat128)0, p1_x1 = (bfloat128)0;                 \
          bfloat128 p1_x2 = (bfloat128)0, p1_x3 = (bfloat128)0, p1_ho = (bfloat128)0; \
          if (kt + 1 < kt_end) {                                                \
            MHC_LOAD_RAW_5_C(lx0, lx1, lx2, lx3, lho, p1_x0, p1_x1, p1_x2, p1_x3, p1_ho); \
            MHC_ADV_5_C(lx0, lx1, lx2, lx3, lho);                               \
          }                                                                     \
          MHC_COMPUTE_TILE_X2(sy0, sy1, sy2, sy3, p0_x0, p0_x1, p0_x2, p0_x3, p0_ho, emit_ms); \
          sy0[0] += 128; sy1[0] += 128; sy2[0] += 128; sy3[0] += 128;           \
          p0_x0 = p1_x0; p0_x1 = p1_x1; p0_x2 = p1_x2; p0_x3 = p1_x3; p0_ho = p1_ho; \
        }                                                                       \
      } while (0)

      // Software-pipelined full-tile Direct-RX TP4 (n_peers == 3) loop: loads all 4 input streams
      // plus 4 rank partials (`h_sub, rx0, rx1, rx2`) via a single shared `[k, t]` coordinate,
      // reduces `(((h_sub + rx0) + rx1) + rx2)` in FP32 -> BF16 RNE, and feeds dual-pipe x2 FMA.
#define MHC_LOAD_RAW_8_C(CX0, CX1, CX2, CX3, CHO, RX0, RX1, RX2, RX3, RHO, RP0, RP1, RP2) do { \
        (RX0) = mhc_ld_bf16_full_raw(x_streams, (CX0));                         \
        (RX1) = mhc_ld_bf16_full_raw(x_streams, (CX1));                         \
        (RX2) = mhc_ld_bf16_full_raw(x_streams, (CX2));                         \
        (RX3) = mhc_ld_bf16_full_raw(x_streams, (CX3));                         \
        (RHO) = mhc_ld_bf16_full_raw(h_sub,     (CHO));                         \
        (RP0) = mhc_ld_bf16_full_raw(rx0,       (CHO));                         \
        (RP1) = mhc_ld_bf16_full_raw(rx1,       (CHO));                         \
        (RP2) = mhc_ld_bf16_full_raw(rx2,       (CHO));                         \
      } while (0)

#define MHC_COMPUTE_TILE_X2_PEER3(SY0, SY1, SY2, SY3, RX0, RX1, RX2, RX3, RHO, RP0, RP1, RP2, DO_MS) do { \
        const float128 _ho = mhc_reduce4_bf16_raw((RHO), (RP0), (RP1), (RP2));  \
        const float128 _x0 = v_convert_bf16_to_f32_all_b((RX0));                \
        const float128 _x1 = v_convert_bf16_to_f32_all_b((RX1));                \
        const float128 _x2 = v_convert_bf16_to_f32_all_b((RX2));                \
        const float128 _x3 = v_convert_bf16_to_f32_all_b((RX3));                \
        float128 _a0 = v_f32_mul_x2_svv_b(w0, _ho.v1, _ho.v2);                  \
        float128 _a1 = v_f32_mul_x2_svv_b(w1, _ho.v1, _ho.v2);                  \
        float128 _a2 = v_f32_mul_x2_svv_b(w2, _ho.v1, _ho.v2);                  \
        float128 _a3 = v_f32_mul_x2_svv_b(w3, _ho.v1, _ho.v2);                  \
        _a0 = v_f32_mac_x2_svv_b(m00, _x0.v1, _x0.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m10, _x0.v1, _x0.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m20, _x0.v1, _x0.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m30, _x0.v1, _x0.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m01, _x1.v1, _x1.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m11, _x1.v1, _x1.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m21, _x1.v1, _x1.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m31, _x1.v1, _x1.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m02, _x2.v1, _x2.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m12, _x2.v1, _x2.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m22, _x2.v1, _x2.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m32, _x2.v1, _x2.v2, _a3);                     \
        _a0 = v_f32_mac_x2_svv_b(m03, _x3.v1, _x3.v2, _a0);                     \
        _a1 = v_f32_mac_x2_svv_b(m13, _x3.v1, _x3.v2, _a1);                     \
        _a2 = v_f32_mac_x2_svv_b(m23, _x3.v1, _x3.v2, _a2);                     \
        _a3 = v_f32_mac_x2_svv_b(m33, _x3.v1, _x3.v2, _a3);                     \
        const bfloat128 _ob0 = convert_float128_to_bfloat128(_a0, SW_RHNE);     \
        const bfloat128 _ob1 = convert_float128_to_bfloat128(_a1, SW_RHNE);     \
        const bfloat128 _ob2 = convert_float128_to_bfloat128(_a2, SW_RHNE);     \
        const bfloat128 _ob3 = convert_float128_to_bfloat128(_a3, SW_RHNE);     \
        v_bf16_st_tnsr((SY0), y_streams, _ob0);                                 \
        v_bf16_st_tnsr((SY1), y_streams, _ob1);                                 \
        v_bf16_st_tnsr((SY2), y_streams, _ob2);                                 \
        v_bf16_st_tnsr((SY3), y_streams, _ob3);                                 \
        if (DO_MS) {                                                            \
          MHC_ACC_BF16_SQ_FULL(_ob0);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob1);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob2);                                           \
          MHC_ACC_BF16_SQ_FULL(_ob3);                                           \
        }                                                                       \
      } while (0)

#define MHC_RUN_PIPELINED_X2_PEER3() do {                                       \
        const int k0 = kt_beg << 7;                                             \
        int5 lx0 = {k0, 0, t, 0, 0}, lx1 = {k0, 1, t, 0, 0};                    \
        int5 lx2 = {k0, 2, t, 0, 0}, lx3 = {k0, 3, t, 0, 0};                    \
        int5 lho = {k0, t, 0, 0, 0};                                            \
        int5 sy0 = {k0, 0, t, 0, 0}, sy1 = {k0, 1, t, 0, 0};                    \
        int5 sy2 = {k0, 2, t, 0, 0}, sy3 = {k0, 3, t, 0, 0};                    \
        bfloat128 p0_x0, p0_x1, p0_x2, p0_x3, p0_ho, p0_r0, p0_r1, p0_r2;       \
        MHC_LOAD_RAW_8_C(lx0, lx1, lx2, lx3, lho, p0_x0, p0_x1, p0_x2, p0_x3,   \
                         p0_ho, p0_r0, p0_r1, p0_r2);                           \
        MHC_ADV_5_C(lx0, lx1, lx2, lx3, lho);                                   \
        _Pragma("clang loop unroll(disable)")                                   \
        for (int kt = kt_beg; kt < kt_end; ++kt) {                              \
          bfloat128 p1_x0 = (bfloat128)0, p1_x1 = (bfloat128)0;                 \
          bfloat128 p1_x2 = (bfloat128)0, p1_x3 = (bfloat128)0;                 \
          bfloat128 p1_ho = (bfloat128)0, p1_r0 = (bfloat128)0;                 \
          bfloat128 p1_r1 = (bfloat128)0, p1_r2 = (bfloat128)0;                 \
          if (kt + 1 < kt_end) {                                                \
            MHC_LOAD_RAW_8_C(lx0, lx1, lx2, lx3, lho, p1_x0, p1_x1, p1_x2, p1_x3, \
                             p1_ho, p1_r0, p1_r1, p1_r2);                       \
            MHC_ADV_5_C(lx0, lx1, lx2, lx3, lho);                               \
          }                                                                     \
          MHC_COMPUTE_TILE_X2_PEER3(sy0, sy1, sy2, sy3, p0_x0, p0_x1, p0_x2,    \
                                    p0_x3, p0_ho, p0_r0, p0_r1, p0_r2, emit_ms);\
          sy0[0] += 128; sy1[0] += 128; sy2[0] += 128; sy3[0] += 128;           \
          p0_x0 = p1_x0; p0_x1 = p1_x1; p0_x2 = p1_x2; p0_x3 = p1_x3;           \
          p0_ho = p1_ho; p0_r0 = p1_r0; p0_r1 = p1_r1; p0_r2 = p1_r2;           \
        }                                                                       \
      } while (0)

#define MHC_ACC_BF16_SQ(OBF, VAL) do {                                                        \
        if (emit_ms) {                                                                        \
          const float128 _rf = v_convert_bf16_to_f32_all_b((OBF));                            \
          const float64 _rv0 = ((VAL) == 128) ? _rf.v1                                        \
                                              : v_f32_sel_less_i32_b(even_idx, (VAL), _rf.v1, 0.0f); \
          const float64 _rv1 = ((VAL) == 128) ? _rf.v2                                        \
                                              : v_f32_sel_less_i32_b(odd_idx,  (VAL), _rf.v2, 0.0f); \
          const float128 _rv = {_rv0, _rv1};                                                  \
          ss = v_f32_mac_x2_b(_rv, _rv0, _rv1, ss);                                           \
        }                                                                                     \
      } while (0)

      if (is_super) {
        // Super-Kernel (`base_mode == 4` / `0x34` Direct-RX): single HBM read of `x_streams` + `h_sub`
        // (+ `rx0..2`), writes `y_streams`, optional `ms_out[t]`, collapses next-sublayer 1-stream `y`
        // into 12 KiB VLM with 0-ULP `ss_n0`/`ss_n1` order, then emits RMSNorm + Q32 / FP8 from VLM.
        int5 lx0 = {0, 0, t, 0, 0}, lx1 = {0, 1, t, 0, 0};
        int5 lx2 = {0, 2, t, 0, 0}, lx3 = {0, 3, t, 0, 0};
        int5 lho = {0, t, 0, 0, 0};
        int5 sy0 = {0, 0, t, 0, 0}, sy1 = {0, 1, t, 0, 0};
        int5 sy2 = {0, 2, t, 0, 0}, sy3 = {0, 3, t, 0, 0};
        #pragma clang loop unroll(disable)
        for (int kt = 0; kt < kt_end; ++kt) {
          const bfloat128 rx0_b = mhc_ld_bf16_full_raw(x_streams, lx0);
          const bfloat128 rx1_b = mhc_ld_bf16_full_raw(x_streams, lx1);
          const bfloat128 rx2_b = mhc_ld_bf16_full_raw(x_streams, lx2);
          const bfloat128 rx3_b = mhc_ld_bf16_full_raw(x_streams, lx3);
          const float128 ho = mhc_ld_hsub_full(h_sub, rx0, rx1, rx2, n_peers, lho);
          MHC_ADV_5_C(lx0, lx1, lx2, lx3, lho);

          const float128 fx0 = v_convert_bf16_to_f32_all_b(rx0_b);
          const float128 fx1 = v_convert_bf16_to_f32_all_b(rx1_b);
          const float128 fx2 = v_convert_bf16_to_f32_all_b(rx2_b);
          const float128 fx3 = v_convert_bf16_to_f32_all_b(rx3_b);
          float128 a0 = v_f32_mul_x2_svv_b(w0, ho.v1, ho.v2);
          float128 a1 = v_f32_mul_x2_svv_b(w1, ho.v1, ho.v2);
          float128 a2 = v_f32_mul_x2_svv_b(w2, ho.v1, ho.v2);
          float128 a3 = v_f32_mul_x2_svv_b(w3, ho.v1, ho.v2);
          a0 = v_f32_mac_x2_svv_b(m00, fx0.v1, fx0.v2, a0);
          a1 = v_f32_mac_x2_svv_b(m10, fx0.v1, fx0.v2, a1);
          a2 = v_f32_mac_x2_svv_b(m20, fx0.v1, fx0.v2, a2);
          a3 = v_f32_mac_x2_svv_b(m30, fx0.v1, fx0.v2, a3);
          a0 = v_f32_mac_x2_svv_b(m01, fx1.v1, fx1.v2, a0);
          a1 = v_f32_mac_x2_svv_b(m11, fx1.v1, fx1.v2, a1);
          a2 = v_f32_mac_x2_svv_b(m21, fx1.v1, fx1.v2, a2);
          a3 = v_f32_mac_x2_svv_b(m31, fx1.v1, fx1.v2, a3);
          a0 = v_f32_mac_x2_svv_b(m02, fx2.v1, fx2.v2, a0);
          a1 = v_f32_mac_x2_svv_b(m12, fx2.v1, fx2.v2, a1);
          a2 = v_f32_mac_x2_svv_b(m22, fx2.v1, fx2.v2, a2);
          a3 = v_f32_mac_x2_svv_b(m32, fx2.v1, fx2.v2, a3);
          a0 = v_f32_mac_x2_svv_b(m03, fx3.v1, fx3.v2, a0);
          a1 = v_f32_mac_x2_svv_b(m13, fx3.v1, fx3.v2, a1);
          a2 = v_f32_mac_x2_svv_b(m23, fx3.v1, fx3.v2, a2);
          a3 = v_f32_mac_x2_svv_b(m33, fx3.v1, fx3.v2, a3);
          const bfloat128 ob0 = convert_float128_to_bfloat128(a0, SW_RHNE);
          const bfloat128 ob1 = convert_float128_to_bfloat128(a1, SW_RHNE);
          const bfloat128 ob2 = convert_float128_to_bfloat128(a2, SW_RHNE);
          const bfloat128 ob3 = convert_float128_to_bfloat128(a3, SW_RHNE);
          v_bf16_st_tnsr(sy0, y_streams, ob0);
          v_bf16_st_tnsr(sy1, y_streams, ob1);
          v_bf16_st_tnsr(sy2, y_streams, ob2);
          v_bf16_st_tnsr(sy3, y_streams, ob3);
          sy0[0] += 128; sy1[0] += 128; sy2[0] += 128; sy3[0] += 128;
          if (emit_ms) {
            MHC_ACC_BF16_SQ_FULL(ob0);
            MHC_ACC_BF16_SQ_FULL(ob1);
            MHC_ACC_BF16_SQ_FULL(ob2);
            MHC_ACC_BF16_SQ_FULL(ob3);
          }
          const bfloat128 yb = mhc_super_collapse_128(ob0, ob1, ob2, ob3, p0, p1, p2, p3);
          g_mhc_super_y[kt] = yb;
          if ((kt & 1) == 0) {
#ifdef __TPC__
            ss_n0 = v_bf16_mac_acc32_b(yb, yb, ss_n0);
#else
            const float128 _yf = v_convert_bf16_to_f32_all_b(yb);
            ss_n0 = v_f32_mac_x2_b(_yf, _yf.v1, _yf.v2, ss_n0);
#endif
          } else {
#ifdef __TPC__
            ss_n1 = v_bf16_mac_acc32_b(yb, yb, ss_n1);
#else
            const float128 _yf = v_convert_bf16_to_f32_all_b(yb);
            ss_n1 = v_f32_mac_x2_b(_yf, _yf.v1, _yf.v2, ss_n1);
#endif
          }
        }
      } else if (full_tiles && n_peers == 0 && ((!emit_ms && base_mode == 0) || (emit_ms && sub_mode == 0))) {
        MHC_RUN_PIPELINED_X2();
      } else if (full_tiles && n_peers == 3 && ((!emit_ms && base_mode == 0) || (emit_ms && sub_mode == 0))) {
        MHC_RUN_PIPELINED_X2_PEER3();
      } else {
        const int64 lane     = (int64)read_lane_id_4b_b();
        const int64 even_idx = lane + lane;
        const int64 odd_idx  = even_idx + 1;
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

          if ((!emit_ms && base_mode == 0) || (emit_ms && sub_mode == 0)) {
            // Fused 4x4 H_res^T mix + H_post * h_out scatter-add into y_streams[k, 0..3, t].
            const float128 ho = mhc_ld_hsub(h_sub, rx0, rx1, rx2, n_peers, (int5){k, t, 0, 0, 0}, valid);
            float128 a0 = v_f32_mul_x2_svv_b(w0, ho.v1, ho.v2);
            float128 a1 = v_f32_mul_x2_svv_b(w1, ho.v1, ho.v2);
            float128 a2 = v_f32_mul_x2_svv_b(w2, ho.v1, ho.v2);
            float128 a3 = v_f32_mul_x2_svv_b(w3, ho.v1, ho.v2);
            a0 = v_f32_mac_x2_svv_b(m00, x0.v1, x0.v2, a0);
            a1 = v_f32_mac_x2_svv_b(m10, x0.v1, x0.v2, a1);
            a2 = v_f32_mac_x2_svv_b(m20, x0.v1, x0.v2, a2);
            a3 = v_f32_mac_x2_svv_b(m30, x0.v1, x0.v2, a3);
            a0 = v_f32_mac_x2_svv_b(m01, x1.v1, x1.v2, a0);
            a1 = v_f32_mac_x2_svv_b(m11, x1.v1, x1.v2, a1);
            a2 = v_f32_mac_x2_svv_b(m21, x1.v1, x1.v2, a2);
            a3 = v_f32_mac_x2_svv_b(m31, x1.v1, x1.v2, a3);
            a0 = v_f32_mac_x2_svv_b(m02, x2.v1, x2.v2, a0);
            a1 = v_f32_mac_x2_svv_b(m12, x2.v1, x2.v2, a1);
            a2 = v_f32_mac_x2_svv_b(m22, x2.v1, x2.v2, a2);
            a3 = v_f32_mac_x2_svv_b(m32, x2.v1, x2.v2, a3);
            a0 = v_f32_mac_x2_svv_b(m03, x3.v1, x3.v2, a0);
            a1 = v_f32_mac_x2_svv_b(m13, x3.v1, x3.v2, a1);
            a2 = v_f32_mac_x2_svv_b(m23, x3.v1, x3.v2, a2);
            a3 = v_f32_mac_x2_svv_b(m33, x3.v1, x3.v2, a3);
            const bfloat128 ob0 = mhc_st_bf16_ret(y_streams, (int5){k, 0, t, 0, 0}, a0, valid);
            const bfloat128 ob1 = mhc_st_bf16_ret(y_streams, (int5){k, 1, t, 0, 0}, a1, valid);
            const bfloat128 ob2 = mhc_st_bf16_ret(y_streams, (int5){k, 2, t, 0, 0}, a2, valid);
            const bfloat128 ob3 = mhc_st_bf16_ret(y_streams, (int5){k, 3, t, 0, 0}, a3, valid);
            MHC_ACC_BF16_SQ(ob0, valid);
            MHC_ACC_BF16_SQ(ob1, valid);
            MHC_ACC_BF16_SQ(ob2, valid);
            MHC_ACC_BF16_SQ(ob3, valid);
          } else if ((!emit_ms && base_mode == 1) || (emit_ms && sub_mode == 2)) {
            // Pre-collapse 4 streams -> h_agg[k, t] (+ optional 4x4 stream mix).
            float128 c = v_f32_mul_x2_svv_b(w0, x0.v1, x0.v2);
            c = v_f32_mac_x2_svv_b(w1, x1.v1, x1.v2, c);
            c = v_f32_mac_x2_svv_b(w2, x2.v1, x2.v2, c);
            c = v_f32_mac_x2_svv_b(w3, x3.v1, x3.v2, c);
            mhc_st_bf16(h_sub, (int5){k, t, 0, 0, 0}, c, valid);

            if (write_y != 0) {
              float128 a0 = v_f32_mul_x2_svv_b(m00, x0.v1, x0.v2);
              float128 a1 = v_f32_mul_x2_svv_b(m10, x0.v1, x0.v2);
              float128 a2 = v_f32_mul_x2_svv_b(m20, x0.v1, x0.v2);
              float128 a3 = v_f32_mul_x2_svv_b(m30, x0.v1, x0.v2);
              a0 = v_f32_mac_x2_svv_b(m01, x1.v1, x1.v2, a0);
              a1 = v_f32_mac_x2_svv_b(m11, x1.v1, x1.v2, a1);
              a2 = v_f32_mac_x2_svv_b(m21, x1.v1, x1.v2, a2);
              a3 = v_f32_mac_x2_svv_b(m31, x1.v1, x1.v2, a3);
              a0 = v_f32_mac_x2_svv_b(m02, x2.v1, x2.v2, a0);
              a1 = v_f32_mac_x2_svv_b(m12, x2.v1, x2.v2, a1);
              a2 = v_f32_mac_x2_svv_b(m22, x2.v1, x2.v2, a2);
              a3 = v_f32_mac_x2_svv_b(m32, x2.v1, x2.v2, a3);
              a0 = v_f32_mac_x2_svv_b(m03, x3.v1, x3.v2, a0);
              a1 = v_f32_mac_x2_svv_b(m13, x3.v1, x3.v2, a1);
              a2 = v_f32_mac_x2_svv_b(m23, x3.v1, x3.v2, a2);
              a3 = v_f32_mac_x2_svv_b(m33, x3.v1, x3.v2, a3);
              const bfloat128 ob0 = mhc_st_bf16_ret(y_streams, (int5){k, 0, t, 0, 0}, a0, valid);
              const bfloat128 ob1 = mhc_st_bf16_ret(y_streams, (int5){k, 1, t, 0, 0}, a1, valid);
              const bfloat128 ob2 = mhc_st_bf16_ret(y_streams, (int5){k, 2, t, 0, 0}, a2, valid);
              const bfloat128 ob3 = mhc_st_bf16_ret(y_streams, (int5){k, 3, t, 0, 0}, a3, valid);
              MHC_ACC_BF16_SQ(ob0, valid);
              MHC_ACC_BF16_SQ(ob1, valid);
              MHC_ACC_BF16_SQ(ob2, valid);
              MHC_ACC_BF16_SQ(ob3, valid);
            }
          } else {
            // Post-residual broadcast add only: y[k, i, t] = x[k, i, t] + H_post[i, t] * h_out[k, t].
            const float128 ho = mhc_ld_hsub(h_sub, rx0, rx1, rx2, n_peers, (int5){k, t, 0, 0, 0}, valid);
            const bfloat128 o0 = mhc_st_bf16_ret(
                y_streams, (int5){k, 0, t, 0, 0}, v_f32_mac_x2_svv_b(w0, ho.v1, ho.v2, x0), valid);
            const bfloat128 o1 = mhc_st_bf16_ret(
                y_streams, (int5){k, 1, t, 0, 0}, v_f32_mac_x2_svv_b(w1, ho.v1, ho.v2, x1), valid);
            const bfloat128 o2 = mhc_st_bf16_ret(
                y_streams, (int5){k, 2, t, 0, 0}, v_f32_mac_x2_svv_b(w2, ho.v1, ho.v2, x2), valid);
            const bfloat128 o3 = mhc_st_bf16_ret(
                y_streams, (int5){k, 3, t, 0, 0}, v_f32_mac_x2_svv_b(w3, ho.v1, ho.v2, x3), valid);
            MHC_ACC_BF16_SQ(o0, valid);
            MHC_ACC_BF16_SQ(o1, valid);
            MHC_ACC_BF16_SQ(o2, valid);
            MHC_ACC_BF16_SQ(o3, valid);
          }
        }
      }
#undef MHC_RUN_PIPELINED_X2_PEER3
#undef MHC_COMPUTE_TILE_X2_PEER3
#undef MHC_LOAD_RAW_8_C
#undef MHC_RUN_PIPELINED_X2
#undef MHC_COMPUTE_TILE_X2
#undef MHC_ACC_BF16_SQ_FULL
#undef MHC_ADV_5_C
#undef MHC_LOAD_RAW_5_C
#undef MHC_ACC_BF16_SQ

      if (emit_ms) {
        const float64 total = mhc_post_compensated_sum(ss.v1, ss.v2, m4, m2, m1);
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, ms_out, total * inv_4h, 0, 0, 0);
      }
      if (is_super) {
        const float64 sumsq_norm =
            mhc_post_red_add((ss_n0.v1 + ss_n0.v2) + (ss_n1.v1 + ss_n1.v2), m4, m2, m1);
        const float64 rstd = mhc_super_rstd(sumsq_norm, h_vec_f, inv_h_seed, norm_eps);
        mhc_super_write_norm(norm_weight, norm_out, norm_out_q, norm_out_f8,
                             t, hidden, norm_flags, rstd, use_w_cache,
                             rs_col, rs_row, m4, m2, m1);
        if ((norm_flags & 40) != 0) {
          rs_col += 4;
          if (rs_col >= hidden) {
            rs_col -= hidden;
            rs_row += 1;
          }
        }
      }
    }
  }
}
#undef MHC_SWAP_GRP
#undef MHC_SUPER_VLM_CHUNKS
#undef MHC_LOAD_STRIP_ROW
#undef MHC_COEF_STRIP
