// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Fused Native FP8xFP8 Per-Route MoE Gate+Up GEMV +
// SwiGLU + Dynamic Per-Route FP8_143 Quantization Kernel
// (`kernels/src/banz_prmoe_f8mac_gu_swiglu_fp8.c` - Fable Wave 5).
//
// Folds routed SwiGLU -> dynamic FP8_143 directly into the `prmoe_gu` epilogue,
// removing 40 barriers + 40 launches + 100% of `s_exp_gu` HBM traffic on Qwen4-35B-A3B
// (`K=2048, N_inter=512, limit=0.0f`) AND 42 barriers + 42 launches + 100% of `s_exp_gu`
// HBM traffic on GLM-5.3-Flash TP4 (`K=4096, N_inter=512, limit=10.0f`, zero weight
// repacking via optional `F8GU_FLAG_SPLIT_DIM3 = 0x40` 4D strided descriptor!).
//
// Microarchitectural highlights:
//   - Paired `(gate, up)` K=128 reduction (`G=1` and `G=2`): shares ONE `x_in[:, tok]`
//     256 B vector load and ONE `v_u8_shuffle_b` broadcast across BOTH `gate` and `up`
//     256-col tiles (2x fewer `x_in` loads, 2x fewer broadcasts, 33% fewer VPU ops per
//     weight vector, 4 independent `float256` accumulators = 0 RAW NOP stalls!).
//   - Optional adjacent expert-grouped weight reuse (`F8GU_FLAG_EXPERT_GROUP = 0x20`):
//     run-leader gating detects consecutive routes sharing `expert_id` and reuses each
//     256 B weight vector across `G=2` (paired gate+up) or `G=3..4` tokens, with exact-once
//     race-free execution across arbitrary `dim0` box splits.
//   - Full FP32 `gate` & `up` straight into pure-VPU `tpc_sigmoid_f32_safe` (zero intermediate
//     BF16 rounding, zero SFU LUTs). Elementwise SwiGLU executes BEFORE `f8gu_fixed_zip`,
//     cutting epilogue zips in half (1 zip per 256-col tile instead of 2; 0 for `SWZ256_4WAY`).
//   - Exact `banz_swiglu_f8quant_bf16.c` Mode-0 quantization contract:
//       * Non-finite lanes (`NaN` / `+-Inf`) sanitized to `0.0f` before reductions & quant
//       * Optional clamp (`swiglu_limit > 0.0f`): `g = min(g, lim)`, `u = clamp(u, -lim, lim)`
//       * `out_scale = max(absmax / 240.0f, 1e-12f)`, `inv_scale = tpc_rcp_nonneg_f32(out_scale)`
//       * `clamp(y * inv_scale, -240, 240) -> BF16 (SW_RHNE) -> FP8_143 (SW_LINEAR|SW_RHNE|SW_CLIP_FP)`
//       * Invalid / skipped routes (`expert < 0`, `expert >= E`, `tok < 0`, `tok >= R_x`)
//         emit exact `0x00` FP8 bytes and `out_scale = 1e-12f` (zero stale garbage!).
//
// Host Precondition Asserts (caller MUST enforce before dispatch):
//   1. Set `small_vlm = 0` on Direct-SCAL descriptor (static VLM = 27 KiB, 0 SFU LUTs).
//   2. `N_inter > 0 && (N_inter % 256) == 0 && N_inter <= 4096`, `K > 0 && (K % 128) == 0`, `E > 0`.
//   3. Default (`flags & 0x40 == 0`, Qwen4): `w_fp8` is 3D `[2*N_inter, K, E]` (gate `[0..N_inter-1]`,
//      up `[N_inter..2*N_inter-1]`), `w_scales` is 3D `[2*N_inter/128, K/128, E]`.
//   4. Split-dim3 (`flags & 0x40 != 0`, GLM-5.3 zero-repack): `w_fp8` is 4D strided
//      `[N_inter, K, E, 2]` (dim3=0 gate, dim3=1 up), `w_scales` is 4D `[N_inter/128, K/128, E, 2]`.
//   5. Set `l0cd = 0` on `x_in`, `w_scales`, `route_expert`, `route_tok`, and `x_scales`.
//
// Tensor Signatures (8 tensors):
//   0: x_in         U8/FP8 [K, R_x]                            native Gaudi 2 fp8_143
//   1: w_fp8        U8/FP8 [2*N_inter, K, E] or [N_inter, K, E, 2]
//   2: w_scales     FP32   [2*N_inter/128, K/128, E] or [N_inter/128, K/128, E, 2]
//   3: route_expert INT32  [R]                                 expert id in [0, E-1] (<0 -> zero)
//   4: route_tok    INT32  [R]                                 token id in [0, R_x-1]
//   5: x_scales     FP32   [R_x]                               dynamic per-token scale
//   6: out_fp8      U8/FP8 [N_inter, R]                        native Gaudi 2 fp8_143
//   7: out_scales   FP32   [R]                                 per-route FP32 dequant scale
//
// SRF Signatures (5 SRFs):
//   0: int   num_routes      (> 0; clamped to min(route_expert.dim0, route_tok.dim0))
//   1: int   flags           bit 4 (0x10): swz4_layout (SWZ256_4WAY)
//                            bit 5 (0x20): expert_group (G <= 4 adjacent expert reuse)
//                            bit 6 (0x40): split_dim3 (4D [N_inter, K, E, 2] gate/up)
//                            (fails closed on any unknown bits `flags & ~0x70`)
//   2: float x_scale         static global act scale (when use_dyn_xscale == 0)
//   3: int   use_dyn_xscale  0: use SRF 2 x_scale; != 0: use x_scales[tok]
//   4: float swiglu_limit    0.0f: unclamped (Qwen4); >0.0f: clamp (10.0f GLM-5.3)
//                            (fails closed on negative, NaN, or +Inf)
//
// Index Space:
//   dim 0: routes `r` in `[0, num_routes)` (grid={num_routes,1,1,1,1}, box={ceil(num_routes/24),1,1,1,1})
//
// Direct-SCAL hardware gates:
//   - Compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -I../common -c banz_prmoe_f8mac_gu_swiglu_fp8.c -o banz_prmoe_f8mac_gu_swiglu_fp8.o
//   - .text < 40,000 B, .rodata == 0 B, .tpc_metadata[4] == 0x00, small_vlm = 0 (27 KiB VLM),
//     0 SFU LUTs, 0 SW_L0CS on stores, 0 var-stride LOOPs, 0 inner-loop VRF spills.

#include "../common/tpc_math_safe.h"

#define F8GU_FLAG_SWZ4         0x10
#define F8GU_FLAG_EXPERT_GROUP 0x20
#define F8GU_FLAG_SPLIT_DIM3   0x40
#define F8GU_FLAGS_KNOWN       (F8GU_FLAG_SWZ4 | F8GU_FLAG_EXPERT_GROUP | F8GU_FLAG_SPLIT_DIM3)

#define F8GU_MAX_GRP           4
#define F8GU_MAX_N_INTER       4096
#define F8GU_Y_VECS            (F8GU_MAX_N_INTER / 64)  // 64 float64 = 16 KiB

#define F8GU_FP8_MAX           240.0f
#define F8GU_INV_FP8_MAX       (1.0f / 240.0f)
#define F8GU_SCALE_FLOOR       1.0e-12f

#define F8GU_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                      \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 27 KiB static per-TPC VLM (legal with small_vlm = 0 and 0 SFU LUTs -> 64 KiB Big VLM).
static __local__ float64  g_y_buf[F8GU_Y_VECS];          // 16 KiB: SwiGLU FP32 cache
static __local__ float64  g_acc[2 * F8GU_MAX_GRP * 4];   //  8 KiB: [0..15]=gate, [16..31]=up
static __local__ float64  g_vmax[F8GU_MAX_GRP];          //  1 KiB: per-route absmax
static __local__ uchar256 g_grp_x[F8GU_MAX_GRP];         //  1 KiB: 256-B x_in chunks
static __local__ uchar256 g_grp_sg[F8GU_MAX_GRP];        //  1 KiB: 32-B replicated x_in groups

struct f8gu_cfg {
  int valid;
  int n_inter;
  int n_tiles;
  int n_vecs;
  int k_dim;
  int k_blocks;
  int num_exp;
  int eff_routes;
  int swz4;
  int exp_group;
  int split_dim3;
  int max_grp;
  int use_dyn_xsc;
  int x_r_max;
  int x_sc_max;
  int do_clamp;
  float stat_xsc;
  float limit;
  float neg_limit;
};

struct f8gu_grp {
  int r[F8GU_MAX_GRP];
  int t[F8GU_MAX_GRP];
};

static inline int f8gu_is_valid_nonneg_finite(float v) {
  union {
    float f;
    unsigned int u;
  } cv;
  cv.f = v;
  // Accepts +0.0f, -0.0f, and finite positive values; rejects negative, +Inf, -Inf, and NaN.
  if ((cv.u & 0x7FFFFFFFu) == 0u) return 1;
  return (cv.u < 0x7F800000u) ? 1 : 0;
}

static inline struct f8gu_cfg f8gu_validate(tensor x_in,
                                            tensor w_fp8,
                                            tensor w_scales,
                                            tensor route_expert,
                                            tensor route_tok,
                                            tensor x_scales,
                                            tensor out_fp8,
                                            tensor out_scales,
                                            int num_routes,
                                            int flags,
                                            float x_scale,
                                            int use_dyn_xscale,
                                            float swiglu_limit) {
  struct f8gu_cfg c;
  c.valid = 0;
  c.n_inter = (int)get_dim_size(out_fp8, 0);
  c.n_tiles = c.n_inter >> 8;
  c.n_vecs = c.n_inter >> 6;
  c.k_dim = (int)get_dim_size(w_fp8, 1);
  c.k_blocks = c.k_dim >> 7;
  c.num_exp = (int)get_dim_size(w_fp8, 2);
  c.swz4 = (flags & F8GU_FLAG_SWZ4) ? 1 : 0;
  c.exp_group = (flags & F8GU_FLAG_EXPERT_GROUP) ? 1 : 0;
  c.split_dim3 = (flags & F8GU_FLAG_SPLIT_DIM3) ? 1 : 0;
  c.use_dyn_xsc = (use_dyn_xscale != 0) ? 1 : 0;
  c.x_r_max = (int)get_dim_size(x_in, 1);
  c.x_sc_max = c.use_dyn_xsc ? (int)get_dim_size(x_scales, 0) : 0;
  c.stat_xsc = x_scale;
  c.limit = (swiglu_limit > 0.0f) ? swiglu_limit : 0.0f;
  c.neg_limit = -c.limit;
  c.do_clamp = (c.limit > 0.0f) ? 1 : 0;
  c.eff_routes = 0;
  c.max_grp = 1;

  int bad = ((flags & ~F8GU_FLAGS_KNOWN) != 0);
  bad |= (c.n_inter <= 0);
  bad |= ((c.n_inter & 255) != 0);
  bad |= (c.n_inter > F8GU_MAX_N_INTER);
  bad |= (c.k_dim <= 0);
  bad |= ((c.k_dim & 127) != 0);
  bad |= (c.num_exp <= 0);
  bad |= (num_routes <= 0);
  bad |= (c.x_r_max <= 0);
  bad |= ((int)get_dim_size(x_in, 0) < c.k_dim);
  bad |= (!f8gu_is_valid_nonneg_finite(swiglu_limit));
  if (bad) return c;

  const int req_w_n = c.split_dim3 ? c.n_inter : (c.n_inter << 1);
  const int req_s_n = req_w_n >> 7;
  bad = ((int)get_dim_size(w_fp8, 0) < req_w_n);
  bad |= ((int)get_dim_size(w_scales, 0) < req_s_n);
  bad |= ((int)get_dim_size(w_scales, 1) < c.k_blocks);
  bad |= ((int)get_dim_size(w_scales, 2) < c.num_exp);
  if (c.split_dim3) {
    bad |= ((int)get_dim_size(w_fp8, 3) < 2);
    bad |= ((int)get_dim_size(w_scales, 3) < 2);
  }
  if (c.use_dyn_xsc) {
    bad |= (c.x_sc_max <= 0);
  }
  int r_lim = s_i32_min(num_routes, (int)get_dim_size(route_expert, 0));
  r_lim = s_i32_min(r_lim, (int)get_dim_size(route_tok, 0));
  bad |= (r_lim <= 0);
  bad |= ((int)get_dim_size(out_fp8, 1) < r_lim);
  bad |= ((int)get_dim_size(out_scales, 0) < r_lim);
  if (bad) return c;

  c.eff_routes = r_lim;
  // Cap group size so `max_grp * n_vecs <= F8GU_Y_VECS (64)` (4 for N_inter<=1024, 2 for 2048).
  if (c.n_inter <= 1024) c.max_grp = 4;
  else if (c.n_inter <= 2048) c.max_grp = 2;
  else c.max_grp = 1;
  c.valid = 1;
  return c;
}

static inline float64 f8gu_san_f32(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

// Replicate dual-group `dg` (0..3, 64 B) and 32 B group `grp` (0..1) across all 256 lanes.
static inline uchar256 f8gu_bcast_u8_grp(uchar256 x, int dg, int grp) {
  uchar256 g;
  if (dg == 0) {
    g = v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  } else if (dg == 1) {
    g = v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  } else if (dg == 2) {
    g = v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  } else {
    g = v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  }
  if (grp == 0) {
    return v_u8_mov_group_b(g, 0xFFFFFFFFu,
                            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            g);
  }
  return v_u8_mov_group_b(g, 0xFFFFFFFFu,
                          SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                              SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                          g);
}

static inline uchar256 f8gu_load_x_chunk(tensor x_in, int kb, int tok, int full_256) {
  const int5 cx = {kb << 7, tok, 0, 0, 0};
  if (full_256) {
    return v_u8_ld_tnsr_b(cx, x_in, 0);
  }
  return v_u8_ld_tnsr_partial_b(cx, x_in, 127, 0, 0);
}

// Exact 8-lane group-local zip mapping `v_f8_mac_acc32_b` raw layout
// `(vec = col % 4, lane = col / 4)` to `(lo_ev, lo_od, hi_ev, hi_od)`.
static inline float64 f8gu_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  return v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
}

static inline float64 f8gu_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  return v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
}

static inline float64 f8gu_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline float256 f8gu_fixed_zip(float256 f) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      f8gu_zip_pair(f8gu_spread_lo(f.v1), f8gu_spread_lo(f.v3), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_lo(f.v2), f8gu_spread_lo(f.v4), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_hi(f.v1), f8gu_spread_hi(f.v3), idx_half, odd_mask),
      f8gu_zip_pair(f8gu_spread_hi(f.v2), f8gu_spread_hi(f.v4), idx_half, odd_mask),
  };
}

static inline float64 f8gu_reduce_max_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, F8GU_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline void f8gu_accum_vlm(int is_up,
                                  int slot,
                                  float256 blk,
                                  float s_lo,
                                  float s_hi,
                                  int swz4) {
  const int b = (is_up << 4) + (slot << 2);
  if (swz4) {
    g_acc[b + 0] = v_f32_mac_b(blk.v1, s_lo, g_acc[b + 0], 0);
    g_acc[b + 1] = v_f32_mac_b(blk.v2, s_lo, g_acc[b + 1], 0);
    g_acc[b + 2] = v_f32_mac_b(blk.v3, s_hi, g_acc[b + 2], 0);
    g_acc[b + 3] = v_f32_mac_b(blk.v4, s_hi, g_acc[b + 3], 0);
  } else {
    const float64 sv = v_f32_sel_less_u32_b(read_lane_id_4b_b(), 32u, (float64)s_lo, (float64)s_hi);
    g_acc[b + 0] = v_f32_mac_b(blk.v1, sv, g_acc[b + 0], 0);
    g_acc[b + 1] = v_f32_mac_b(blk.v2, sv, g_acc[b + 1], 0);
    g_acc[b + 2] = v_f32_mac_b(blk.v3, sv, g_acc[b + 2], 0);
    g_acc[b + 3] = v_f32_mac_b(blk.v4, sv, g_acc[b + 3], 0);
  }
}

static inline void f8gu_emit_zero_row(tensor out_fp8, tensor out_scales, int n_inter, int r) {
  const uchar256 z8 = (uchar256)(unsigned char)0u;
  int5 co = {0, r, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int col = 0; col < n_inter; col += 256) {
    co[0] = col;
    v_u8_st_tnsr(co, out_fp8, z8, 0);
  }
  v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scales, (float64)F8GU_SCALE_FLOOR, 0, 0, 0);
}

#define F8GU_LD2_P(CW, WT, W0, W1, PRED) do {                                            \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS, (uchar256)(W0), (PRED), 0);   \
  (CW)[1] += 1;                                                                          \
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS, (uchar256)(W1), (PRED), 0);   \
  (CW)[1] += 1;                                                                          \
} while (0)

#define F8GU_LD2(CW, WT, W0, W1) do {                                     \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1; \
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1; \
} while (0)

static inline void f8gu_prep_sg(int cnt, int dg, int grp) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < cnt; ++j) {
    g_grp_sg[j] = f8gu_bcast_u8_grp(g_grp_x[j], dg, grp);
  }
}

// G=1 paired (gate, up) K=128 block: 1 shuffle feeds 2 MACs (gate + up),
// 4 independent float256 accs (tg0, tu0, tg1, tu1 = 16 VRFs, 0 RAW stalls),
// 4+4 weight ping-pong pipeline (27/40 VRFs, 0 inner-loop spills!).
static inline void f8gu_k128_g1_pair(int khalf,
                                     tensor w_fp8,
                                     int expert,
                                     int n0_g,
                                     int n0_u,
                                     int d3_u,
                                     int k0,
                                     float sg_lo,
                                     float sg_hi,
                                     float su_lo,
                                     float su_hi,
                                     int swz4) {
  const float64 zf = (float64)0.0f;
  float256 tg0 = {zf, zf, zf, zf}, tg1 = {zf, zf, zf, zf};
  float256 tu0 = {zf, zf, zf, zf}, tu1 = {zf, zf, zf, zf};
  int5 cg = {n0_g, k0, expert, 0, 0};
  int5 cu = {n0_u, k0, expert, d3_u, 0};

  minifloat256 ag0, ag1, au0, au1, bg0, bg1, bu0, bu1;
  F8GU_LD2(cg, w_fp8, ag0, ag1);
  F8GU_LD2(cu, w_fp8, au0, au1);

  #define F8GU_PAIR1(WG, WU, SG, IDX, TG, TU) do {                               \
    const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, (SG)); \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                                \
    (TG) = v_f8_mac_acc32_b((WG), _xs, (TG), 0);                                 \
    (TU) = v_f8_mac_acc32_b((WU), _xs, (TU), 0);                                 \
  } while (0)

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8gu_bcast_u8_grp(g_grp_x[0], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 8; ++s) {
      F8GU_LD2(cg, w_fp8, bg0, bg1);
      F8GU_LD2(cu, w_fp8, bu0, bu1);
      F8GU_PAIR1(ag0, au0, sg, idx, tg0, tu0);
      F8GU_PAIR1(ag1, au1, sg, idx, tg1, tu1);
      const bool more = ((s < 7) | (g < 3)) != 0;
      F8GU_LD2_P(cg, w_fp8, ag0, ag1, more);
      F8GU_LD2_P(cu, w_fp8, au0, au1, more);
      F8GU_PAIR1(bg0, bu0, sg, idx, tg0, tu0);
      F8GU_PAIR1(bg1, bu1, sg, idx, tg1, tu1);
    }
  }
  #undef F8GU_PAIR1

  f8gu_accum_vlm(0, 0,
                 (float256){tg0.v1 + tg1.v1, tg0.v2 + tg1.v2, tg0.v3 + tg1.v3, tg0.v4 + tg1.v4},
                 sg_lo, sg_hi, swz4);
  f8gu_accum_vlm(1, 0,
                 (float256){tu0.v1 + tu1.v1, tu0.v2 + tu1.v2, tu0.v3 + tu1.v3, tu0.v4 + tu1.v4},
                 su_lo, su_hi, swz4);
}

// G=2 paired (gate, up) K=128 block: 2x weight reuse AND 2x x_in broadcast reuse!
// 4 independent accs (tg0, tg1, tu0, tu1 = 16 VRFs), 4+4 weight ping-pong (27/40 VRFs).
static inline void f8gu_k128_g2_pair(int khalf,
                                     tensor w_fp8,
                                     int expert,
                                     int n0_g,
                                     int n0_u,
                                     int d3_u,
                                     int k0,
                                     float sg_lo,
                                     float sg_hi,
                                     float su_lo,
                                     float su_hi,
                                     int swz4) {
  const float64 zf = (float64)0.0f;
  float256 tg0 = {zf, zf, zf, zf}, tg1 = {zf, zf, zf, zf};
  float256 tu0 = {zf, zf, zf, zf}, tu1 = {zf, zf, zf, zf};
  int5 cg = {n0_g, k0, expert, 0, 0};
  int5 cu = {n0_u, k0, expert, d3_u, 0};

  minifloat256 ag0, ag1, au0, au1, bg0, bg1, bu0, bu1;
  F8GU_LD2(cg, w_fp8, ag0, ag1);
  F8GU_LD2(cu, w_fp8, au0, au1);

  #define F8GU_G2_STEP(WG, WU, S0, S1, IDX) do {                               \
    minifloat256 _x;                                                           \
    _x = (minifloat256)v_u8_shuffle_b((S0), (IDX), 0, (S0));                   \
    tg0 = v_f8_mac_acc32_b((WG), _x, tg0, 0);                                  \
    tu0 = v_f8_mac_acc32_b((WU), _x, tu0, 0);                                  \
    _x = (minifloat256)v_u8_shuffle_b((S1), (IDX), 0, (S1));                   \
    tg1 = v_f8_mac_acc32_b((WG), _x, tg1, 0);                                  \
    tu1 = v_f8_mac_acc32_b((WU), _x, tu1, 0);                                  \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                              \
  } while (0)

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    f8gu_prep_sg(2, (khalf << 1) + (g >> 1), g & 1);
    const uchar256 sg0 = g_grp_sg[0];
    const uchar256 sg1 = g_grp_sg[1];
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 8; ++s) {
      F8GU_LD2(cg, w_fp8, bg0, bg1);
      F8GU_LD2(cu, w_fp8, bu0, bu1);
      F8GU_G2_STEP(ag0, au0, sg0, sg1, idx);
      F8GU_G2_STEP(ag1, au1, sg0, sg1, idx);
      const bool more = ((s < 7) | (g < 3)) != 0;
      F8GU_LD2_P(cg, w_fp8, ag0, ag1, more);
      F8GU_LD2_P(cu, w_fp8, au0, au1, more);
      F8GU_G2_STEP(bg0, bu0, sg0, sg1, idx);
      F8GU_G2_STEP(bg1, bu1, sg0, sg1, idx);
    }
  }
  #undef F8GU_G2_STEP

  f8gu_accum_vlm(0, 0, tg0, sg_lo, sg_hi, swz4);
  f8gu_accum_vlm(0, 1, tg1, sg_lo, sg_hi, swz4);
  f8gu_accum_vlm(1, 0, tu0, su_lo, su_hi, swz4);
  f8gu_accum_vlm(1, 1, tu1, su_lo, su_hi, swz4);
}

// G=3..4 single-side K=128 block (called in rolled loop for side=0 gate, side=1 up):
// 3x..4x HBM weight reuse, 16 acc VRFs + 2 ping-pong weight VRFs (24/40 VRFs, 0 spills!).
static inline void f8gu_k128_g4_side(int is_up,
                                     int khalf,
                                     tensor w_fp8,
                                     int expert,
                                     int n0,
                                     int d3,
                                     int k0,
                                     float s_lo,
                                     float s_hi,
                                     int swz4,
                                     int g_cnt) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf}, t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf}, t3 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, d3, 0};

  minifloat256 w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS);
  cw[1] += 1;

  #define F8GU_G4_STEP(W, S0, S1, S2, S3, IDX) do {                            \
    minifloat256 _x;                                                           \
    _x = (minifloat256)v_u8_shuffle_b((S0), (IDX), 0, (S0));                   \
    t0 = v_f8_mac_acc32_b((W), _x, t0, 0);                                     \
    _x = (minifloat256)v_u8_shuffle_b((S1), (IDX), 0, (S1));                   \
    t1 = v_f8_mac_acc32_b((W), _x, t1, 0);                                     \
    _x = (minifloat256)v_u8_shuffle_b((S2), (IDX), 0, (S2));                   \
    t2 = v_f8_mac_acc32_b((W), _x, t2, 0);                                     \
    _x = (minifloat256)v_u8_shuffle_b((S3), (IDX), 0, (S3));                   \
    t3 = v_f8_mac_acc32_b((W), _x, t3, 0);                                     \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                              \
  } while (0)

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    f8gu_prep_sg(4, (khalf << 1) + (g >> 1), g & 1);
    const uchar256 sg0 = g_grp_sg[0];
    const uchar256 sg1 = g_grp_sg[1];
    const uchar256 sg2 = g_grp_sg[2];
    const uchar256 sg3 = g_grp_sg[3];
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 16; ++s) {
      const minifloat256 p0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS);
      cw[1] += 1;
      F8GU_G4_STEP(w0, sg0, sg1, sg2, sg3, idx);
      const bool more = ((s < 15) | (g < 3)) != 0;
      w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS, (uchar256)w0, more, 0);
      cw[1] += 1;
      F8GU_G4_STEP(p0, sg0, sg1, sg2, sg3, idx);
    }
  }
  #undef F8GU_G4_STEP

  f8gu_accum_vlm(is_up, 0, t0, s_lo, s_hi, swz4);
  f8gu_accum_vlm(is_up, 1, t1, s_lo, s_hi, swz4);
  f8gu_accum_vlm(is_up, 2, t2, s_lo, s_hi, swz4);
  if (g_cnt > 3) {
    f8gu_accum_vlm(is_up, 3, t3, s_lo, s_hi, swz4);
  }
}

#undef F8GU_LD2_P
#undef F8GU_LD2

// Execute 1..4 valid routes sharing `expert`: all N_inter/256 tiles -> VLM SwiGLU ->
// exact per-route absmax -> dynamic FP8_143 store + FP32 scale store.
static inline void f8gu_run_group(struct f8gu_cfg cfg,
                                  tensor x_in,
                                  tensor w_fp8,
                                  tensor w_scales,
                                  tensor x_scales,
                                  tensor out_fp8,
                                  tensor out_scales,
                                  int expert,
                                  int g_cnt,
                                  struct f8gu_grp grp) {
  const float64 zf = (float64)0.0f;
  float xsc[F8GU_MAX_GRP];
  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    xsc[j] = cfg.use_dyn_xsc
                 ? s_f32_ld_g(gen_addr((int5){grp.t[j], 0, 0, 0, 0}, x_scales))
                 : cfg.stat_xsc;
    g_vmax[j] = zf;
  }

  const int n_inter_nb = cfg.n_inter >> 7;
  const int d3_u = cfg.split_dim3;

  #pragma clang loop unroll(disable)
  for (int nt = 0; nt < cfg.n_tiles; ++nt) {
    const int n0_g = nt << 8;
    const int n0_u = cfg.split_dim3 ? n0_g : (n0_g + cfg.n_inter);
    const int nb_g = nt << 1;
    const int nb_u = cfg.split_dim3 ? nb_g : (nb_g + n_inter_nb);

    #pragma clang loop unroll(disable)
    for (int j = 0; j < g_cnt; ++j) {
      const int b = j << 2;
      g_acc[b + 0] = zf; g_acc[b + 1] = zf; g_acc[b + 2] = zf; g_acc[b + 3] = zf;
      g_acc[16 + b + 0] = zf; g_acc[16 + b + 1] = zf;
      g_acc[16 + b + 2] = zf; g_acc[16 + b + 3] = zf;
    }

    #pragma clang loop unroll(disable)
    for (int kb = 0; kb < cfg.k_blocks; kb += 2) {
      const int n_halves = (kb + 1 < cfg.k_blocks) ? 2 : 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < g_cnt; ++j) {
        g_grp_x[j] = f8gu_load_x_chunk(x_in, kb, grp.t[j], n_halves == 2);
      }
      if (g_cnt == 3) {
        g_grp_x[3] = g_grp_x[2];
      }
      #pragma clang loop unroll(disable)
      for (int kh = 0; kh < n_halves; ++kh) {
        const int kbi = kb + kh;
        const int k0 = kbi << 7;
        const float sg_lo = s_f32_ld_g(gen_addr((int5){nb_g, kbi, expert, 0, 0}, w_scales));
        const float sg_hi = s_f32_ld_g(gen_addr((int5){nb_g + 1, kbi, expert, 0, 0}, w_scales));
        const float su_lo = s_f32_ld_g(gen_addr((int5){nb_u, kbi, expert, d3_u, 0}, w_scales));
        const float su_hi = s_f32_ld_g(gen_addr((int5){nb_u + 1, kbi, expert, d3_u, 0}, w_scales));
        if (g_cnt == 1) {
          f8gu_k128_g1_pair(kh, w_fp8, expert, n0_g, n0_u, d3_u, k0,
                            sg_lo, sg_hi, su_lo, su_hi, cfg.swz4);
        } else if (g_cnt == 2) {
          f8gu_k128_g2_pair(kh, w_fp8, expert, n0_g, n0_u, d3_u, k0,
                            sg_lo, sg_hi, su_lo, su_hi, cfg.swz4);
        } else {
          #pragma clang loop unroll(disable)
          for (int side = 0; side < 2; ++side) {
            f8gu_k128_g4_side(side, kh, w_fp8, expert,
                              side ? n0_u : n0_g, side ? d3_u : 0, k0,
                              side ? su_lo : sg_lo, side ? su_hi : sg_hi,
                              cfg.swz4, g_cnt);
          }
        }
      }
    }

    // Fused elementwise SwiGLU (single tpc_sigmoid_f32_safe call site!) BEFORE f8gu_fixed_zip.
    #pragma clang loop unroll(disable)
    for (int j = 0; j < g_cnt; ++j) {
      const float xs = xsc[j];
      const int ab = j << 2;
      const int yb = j * cfg.n_vecs + (nt << 2);
      float64 vm = g_vmax[j];
      #pragma clang loop unroll(disable)
      for (int v = 0; v < 4; ++v) {
        float64 gv = f8gu_san_f32(g_acc[ab + v] * xs);
        float64 uv = f8gu_san_f32(g_acc[16 + ab + v] * xs);
        if (cfg.do_clamp) {
          gv = v_f32_min_b(gv, cfg.limit);
          uv = v_f32_min_b(v_f32_max_b(uv, cfg.neg_limit), cfg.limit);
        }
        const float64 yv = f8gu_san_f32((gv * tpc_sigmoid_f32_safe(gv)) * uv);
        g_y_buf[yb + v] = yv;
        vm = v_f32_max_b(vm, v_f32_abs_b(yv));
      }
      g_vmax[j] = vm;
    }
  }

  // Exact per-route dynamic FP8_143 scale + quantize + linear store.
  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    const int r = grp.r[j];
    const float64 rmax = f8gu_san_f32(f8gu_reduce_max_f32(g_vmax[j]));
    const float64 sc_v = v_f32_max_b(rmax * F8GU_INV_FP8_MAX, F8GU_SCALE_FLOOR);
    const float64 isc = tpc_rcp_nonneg_f32(sc_v);
    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scales, sc_v, 0, 0, 0);

    const int y_row = j * cfg.n_vecs;
    int5 co = {0, r, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int nt = 0; nt < cfg.n_tiles; ++nt) {
      const int yb = y_row + (nt << 2);
      float256 y = {g_y_buf[yb + 0], g_y_buf[yb + 1], g_y_buf[yb + 2], g_y_buf[yb + 3]};
      if (!cfg.swz4) {
        y = f8gu_fixed_zip(y);
      }
      const float64 c0 = v_f32_min_b(v_f32_max_b(y.v1 * isc, -F8GU_FP8_MAX), F8GU_FP8_MAX);
      const float64 c1 = v_f32_min_b(v_f32_max_b(y.v2 * isc, -F8GU_FP8_MAX), F8GU_FP8_MAX);
      const float64 c2 = v_f32_min_b(v_f32_max_b(y.v3 * isc, -F8GU_FP8_MAX), F8GU_FP8_MAX);
      const float64 c3 = v_f32_min_b(v_f32_max_b(y.v4 * isc, -F8GU_FP8_MAX), F8GU_FP8_MAX);
      const bfloat128 q0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
      const bfloat128 q1 = convert_float128_to_bfloat128((float128){c2, c3}, SW_RHNE);
      const minifloat256 mf = convert_bfloat256_to_minifloat256(
          (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      co[0] = nt << 8;
      v_u8_st_tnsr(co, out_fp8, (uchar256)mf, 0);
    }
  }
}

void main(tensor x_in,
          tensor w_fp8,
          tensor w_scales,
          tensor route_expert,
          tensor route_tok,
          tensor x_scales,
          tensor out_fp8,
          tensor out_scales,
          int num_routes,
          int flags,
          float x_scale,
          int use_dyn_xscale,
          float swiglu_limit) {
  const struct f8gu_cfg cfg = f8gu_validate(
      x_in, w_fp8, w_scales, route_expert, route_tok, x_scales, out_fp8, out_scales,
      num_routes, flags, x_scale, use_dyn_xscale, swiglu_limit);
  if (!cfg.valid) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_b = s_i32_max(beg[0], 0);
  const int r_e = s_i32_min(end[0], cfg.eff_routes);
  if (r_b >= r_e) return;

  const int tok_lim = cfg.use_dyn_xsc ? s_i32_min(cfg.x_r_max, cfg.x_sc_max) : cfg.x_r_max;

  int r = r_b;
  #pragma clang loop unroll(disable)
  while (r < r_e) {
    const int e = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_expert));
    if (e < 0 || e >= cfg.num_exp) {
      f8gu_emit_zero_row(out_fp8, out_scales, cfg.n_inter, r);
      ++r;
      continue;
    }

    int run_end = r + 1;
    if (cfg.exp_group && cfg.max_grp > 1) {
      // Run-leader check guarantees exact-once execution across any dim0 box split.
      if (r > 0) {
        const int prev_e = s_i32_ld_g(gen_addr((int5){r - 1, 0, 0, 0, 0}, route_expert));
        if (prev_e == e) {
          ++r;
          continue;
        }
      }
      #pragma clang loop unroll(disable)
      while (run_end < cfg.eff_routes) {
        const int ne = s_i32_ld_g(gen_addr((int5){run_end, 0, 0, 0, 0}, route_expert));
        if (ne != e) break;
        ++run_end;
      }
    }

    int rc = r;
    #pragma clang loop unroll(disable)
    while (rc < run_end) {
      struct f8gu_grp grp;
      int g_cnt = 0;
      #pragma clang loop unroll(disable)
      while (rc < run_end && g_cnt < cfg.max_grp) {
        const int tok = s_i32_ld_g(gen_addr((int5){rc, 0, 0, 0, 0}, route_tok));
        if (tok >= 0 && tok < tok_lim) {
          grp.r[g_cnt] = rc;
          grp.t[g_cnt] = tok;
          ++g_cnt;
        } else {
          f8gu_emit_zero_row(out_fp8, out_scales, cfg.n_inter, rc);
        }
        ++rc;
      }
      if (g_cnt > 0) {
        f8gu_run_group(cfg, x_in, w_fp8, w_scales, x_scales, out_fp8, out_scales,
                       e, g_cnt, grp);
      }
    }
    r = run_end;
  }
}
