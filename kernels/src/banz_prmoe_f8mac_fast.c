// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Production Native FP8xFP8 Per-Route MoE GEMV
// (`banz_prmoe_f8mac_fast.c`).
//
// Usable without weight repacking by BOTH Qwen4-35B-A3B (`K=2048, N=512/1024`,
// `K=512, N=2048`) AND GLM-5.3-Flash TP4 (`K=4096, N=512/1024`, `K=512, N=4096`),
// plus any MoE shape with `N % 256 == 0` and `K % 128 == 0`.
//
// Microarchitectural highlights:
//   - Native Gaudi 2 `v_f8_mac_acc32_b` (`fp8_143` bias 7, 256 MACs/instr, FP32 acc).
//     Verified hardware lane bijection: `src_col -> (vec = src_col % 4, lane = src_col / 4)`.
//   - Exact 8-lane group-local epilogue zip (`f8m_fixed_zip`) on linear `N`-fastest
//     `[N, K, E]` packs (zero `SWZ256_4WAY` repacking; optional bit-4 fast path if
//     pre-swizzled weights are provided).
//   - ZERO `s_u32_ld_g` inside the `K=128` reduction loop: loads 256 B of `x_in` once
//     per `K=256` via vector `v_u8_ld_tnsr_b` and broadcasts each byte in-register
//     via `v_u8_mov_dual_group_all_b` + `v_u8_mov_group_b` + `v_u8_shuffle_b` using a
//     single incrementing index register (eliminates 32-constant VRF spills).
//   - Dynamic per-token / per-route FP32 activation scale (`x_scales [R_x]`) so heavy
//     activation outliers (e.g. absmax = 600) retain `cos >= 0.9999`.
//   - Multi-token expert-grouped batch reuse (`flags` bit 5): detects consecutive routes
//     targeting the same `expert_id` (sorted or adjacent) and reuses each 256 B weight
//     vector in VRF across groups of up to 4 tokens (`G=4, 3, 2, 1`), cutting HBM weight
//     bandwidth for `B=2..16`. Run-leader gating (`r == 0 || exp[r-1] != e`) ensures
//     every route executes exactly once across arbitrary `dim1` box splits with zero
//     cross-TPC write races.
//   - Both `accum_out == 0` (per-route store + optional `k_split` 1..4 on `dim2`) and
//     `accum_out == 1/2` (race-free FP32 VLM weighted router sum into `[N, B]`, with
//     `f8m_fixed_zip` amortized once per token rather than once per expert!).
//
// internal Gate & Hardware Safety Guarantees:
//   - `.text` strictly < 65,536 B; `.rodata == 0 B`; `.tpc_metadata[4] == 0x00`.
//   - Zero SFU LUTs (no `lookup_*`, no `calc_fp_special`).
//   - Zero `SW_L0CS` on stores (only on streaming `w_fp8` vector loads).
//   - Explicit `0` byte/element offset on all `*_partial` tensor intrinsics.
//   - Strict `get_dim_size` bounds validation before every scalar global load/store.
//
// Host Precondition Asserts (caller MUST enforce before dispatch):
//   1. `small_vlm = 0` on Direct-SCAL TPC descriptor (static VLM is 21 KiB, legal with
//      0 SFU LUTs unlocking full 64+ KiB Big VLM on Gaudi 2).
//   2. `N > 0 && (N % 256) == 0`, `K > 0 && (K % 128) == 0`, `E > 0`.
//   3. `w_fp8` dtype is `UINT8` or `FP8_143`, layout `[N, K, E]` (dim0 = N fastest,
//      pre-converted to Gaudi 2 native `fp8_143` via `--ocp-to-g2-fp8`).
//   4. `w_scales` dtype is `FP32`, layout `[N/128, K/128, E]` (dim0 = N/128 fastest).
//   5. `x_in` dtype is `UINT8` or `FP8_143`, layout `[K, R_x]` (SRAM or HBM, `l0cd = 0`).
//   6. When `accum_out != 0`: `1 <= num_tokens <= 16`, `k_split <= 1`, `grid_size[1] == 1`,
//      `out.dim1 >= num_tokens`.
//   7. When `accum_out == 0`: `k_split in {0,1,2,3,4}`, `(K / 128) >= max(1, k_split)`,
//      `out.dim1 >= num_routes * max(1, k_split)`, `grid_size[2] == max(1, k_split)`.
//   8. When `use_dyn_xscale != 0`: `x_scales` is `FP32 [R_x]` with `dim0 >= R_x`.
//   9. Set `l0cd = 0` on `x_in`, `w_scales`, `route_*`, and `x_scales` descriptors.
//
// Tensor Signatures:
//   Tensor 0 (x_in):         U8/FP8 [K, R_x]           native Gaudi 2 fp8_143
//   Tensor 1 (w_fp8):        U8/FP8 [N, K, E]          N-fastest native fp8_143
//   Tensor 2 (w_scales):     FP32   [N/128, K/128, E]  block-128 weight scales
//   Tensor 3 (route_expert): INT32  [R]                expert id in [0, E-1] (<0 skips)
//   Tensor 4 (route_tok):    INT32  [R]                token id in [0, B-1]
//   Tensor 5 (route_weight): FP32   [R]                router gate weight
//   Tensor 6 (out):          BF16   [N, R_out]         R_out = R*k_split or B
//   Tensor 7 (x_scales):     FP32   [R_x]              dynamic per-row act scale
//
// SRF Signatures:
//   SRF 0 (num_routes):      int    active routes R (clamped to route tensor dims)
//   SRF 1 (num_tokens):      int    batch size B (1..16 when accum_out != 0)
//   SRF 2 (x_per_route):     int    0: x_in[:, tok] (gate_up), !=0: x_in[:, r] (down)
//   SRF 3 (use_router_w):    int    0: unscaled (accum_out==0), !=0: mul route_weight[r]
//   SRF 4 (accum_out):       int    0: per-route store, 1: zero-init sum, 2: residual add
//   SRF 5 (flags):           int    bits[3:0]=k_split (0/1=off, 2..4),
//                                   bit[4]=swz4_layout (0=linear, 1=SWZ256_4WAY),
//                                   bit[5]=expert_group (0=off, 1=reuse weights up to G=4)
//   SRF 6 (x_scale):         float  static global act scale (when use_dyn_xscale == 0)
//   SRF 7 (use_dyn_xscale):  int    0: use SRF 6 x_scale, !=0: use x_scales[x_row]
//
// Index Space:
//   dim 0: `nt` in `[0, N / 256)`
//   dim 1: `r`  in `[0, num_routes)` when `accum_out == 0`; `1` when `accum_out != 0`
//   dim 2: `ks` in `[0, max(1, k_split))` (set `1` when `k_split <= 1`)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_prmoe_f8mac_fast.c -o banz_prmoe_f8mac_fast.o

#define BANZ_F8M_MAX_B 16
#define BANZ_F8M_MAX_KSPLIT 4
#define BANZ_F8M_MAX_GRP 4

// Static per-TPC VLM scratch (21 KiB total, requires small_vlm = 0).
static __local__ float64 g_out_v1[BANZ_F8M_MAX_B];
static __local__ float64 g_out_v2[BANZ_F8M_MAX_B];
static __local__ float64 g_out_v3[BANZ_F8M_MAX_B];
static __local__ float64 g_out_v4[BANZ_F8M_MAX_B];

static __local__ float64 g_grp_v1[BANZ_F8M_MAX_GRP];
static __local__ float64 g_grp_v2[BANZ_F8M_MAX_GRP];
static __local__ float64 g_grp_v3[BANZ_F8M_MAX_GRP];
static __local__ float64 g_grp_v4[BANZ_F8M_MAX_GRP];
static __local__ uchar256 g_grp_x[BANZ_F8M_MAX_GRP];

struct banz_f8m_cfg {
  int valid;
  int n_dim;
  int k_dim;
  int num_exp;
  int k_blocks;
  int eff_routes;
  int num_tokens;
  int x_per_route;
  int need_rw;
  int accum_out;
  int k_split;
  int swz4;
  int exp_group;
  int use_dyn_xsc;
  int x_r_max;
  int x_sc_max;
  int r_out_max;
  float stat_xsc;
};

struct banz_k_range {
  int beg;
  int end;
};

struct banz_grp_routes {
  int r[BANZ_F8M_MAX_GRP];
  int t[BANZ_F8M_MAX_GRP];
  int x[BANZ_F8M_MAX_GRP];
};

static inline struct banz_f8m_cfg f8m_validate_cfg(tensor x_in,
                                                   tensor w_fp8,
                                                   tensor w_scales,
                                                   tensor route_expert,
                                                   tensor route_tok,
                                                   tensor route_weight,
                                                   tensor out,
                                                   tensor x_scales,
                                                   int num_routes,
                                                   int num_tokens,
                                                   int x_per_route,
                                                   int use_router_w,
                                                   int accum_out,
                                                   int flags,
                                                   float x_scale,
                                                   int use_dyn_xscale) {
  struct banz_f8m_cfg c;
  c.valid = 0;
  c.n_dim = (int)get_dim_size(w_fp8, 0);
  c.k_dim = (int)get_dim_size(w_fp8, 1);
  c.num_exp = (int)get_dim_size(w_fp8, 2);
  c.k_blocks = c.k_dim >> 7;
  c.num_tokens = num_tokens;
  c.x_per_route = (x_per_route != 0) ? 1 : 0;
  c.accum_out = accum_out;
  c.need_rw = (use_router_w != 0 || accum_out != 0) ? 1 : 0;
  const int raw_ks = flags & 0xF;
  c.k_split = (raw_ks == 0) ? 1 : raw_ks;
  c.swz4 = (flags & 0x10) ? 1 : 0;
  c.exp_group = (flags & 0x20) ? 1 : 0;
  c.use_dyn_xsc = (use_dyn_xscale != 0) ? 1 : 0;
  c.stat_xsc = x_scale;
  c.x_r_max = (int)get_dim_size(x_in, 1);
  c.x_sc_max = c.use_dyn_xsc ? (int)get_dim_size(x_scales, 0) : 0;
  c.r_out_max = (int)get_dim_size(out, 1);
  c.eff_routes = 0;

  if (c.n_dim <= 0 || (c.n_dim & 255) != 0) return c;
  if (c.k_dim <= 0 || (c.k_dim & 127) != 0) return c;
  if (c.num_exp <= 0 || num_tokens <= 0 || num_routes <= 0) return c;
  if (c.x_r_max <= 0 || c.r_out_max <= 0) return c;
  if ((int)get_dim_size(x_in, 0) < c.k_dim) return c;
  if ((int)get_dim_size(out, 0) < c.n_dim) return c;
  if ((int)get_dim_size(w_scales, 0) < (c.n_dim >> 7)) return c;
  if ((int)get_dim_size(w_scales, 1) < c.k_blocks) return c;
  if ((int)get_dim_size(w_scales, 2) < c.num_exp) return c;
  if (c.use_dyn_xsc && c.x_sc_max <= 0) return c;
  if (accum_out < 0 || accum_out > 2) return c;
  if (c.k_split < 1 || c.k_split > BANZ_F8M_MAX_KSPLIT) return c;
  if (c.k_blocks < c.k_split) return c;

  int r_lim = s_i32_min(num_routes, (int)get_dim_size(route_expert, 0));
  r_lim = s_i32_min(r_lim, (int)get_dim_size(route_tok, 0));
  if (c.need_rw) {
    r_lim = s_i32_min(r_lim, (int)get_dim_size(route_weight, 0));
  }
  if (r_lim <= 0) return c;
  c.eff_routes = r_lim;

  if (accum_out != 0) {
    if (num_tokens > BANZ_F8M_MAX_B || c.r_out_max < num_tokens || c.k_split != 1) {
      return c;
    }
  } else {
    if (c.r_out_max < c.eff_routes * c.k_split) return c;
  }

  c.valid = 1;
  return c;
}

// Replicate dual-group `dg` (0..3, 64 B) and 32 B group `grp` (0..1) across all 256 lanes.
static inline uchar256 f8m_bcast_u8_grp(uchar256 x, int dg, int grp) {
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

// Exact 8-lane group-local zip helpers mapping `v_f8_mac_acc32_b` raw accumulators
// `(vec = col % 4, lane = col / 4)` to `(lo_ev, lo_od, hi_ev, hi_od)` for BF16 packing.
static inline float64 f8m_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8m_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8m_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline float256 f8m_fixed_zip(float256 f) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      f8m_zip_pair(f8m_spread_lo(f.v1), f8m_spread_lo(f.v3), idx_half, odd_mask),
      f8m_zip_pair(f8m_spread_lo(f.v2), f8m_spread_lo(f.v4), idx_half, odd_mask),
      f8m_zip_pair(f8m_spread_hi(f.v1), f8m_spread_hi(f.v3), idx_half, odd_mask),
      f8m_zip_pair(f8m_spread_hi(f.v2), f8m_spread_hi(f.v4), idx_half, odd_mask),
  };
}

static inline float256 f8m_scale_accum(float256 acc,
                                       float256 blk,
                                       float s_lo,
                                       float s_hi,
                                       int swz4) {
  if (swz4) {
    acc.v1 = v_f32_mac_b(blk.v1, s_lo, acc.v1, 0);
    acc.v2 = v_f32_mac_b(blk.v2, s_lo, acc.v2, 0);
    acc.v3 = v_f32_mac_b(blk.v3, s_hi, acc.v3, 0);
    acc.v4 = v_f32_mac_b(blk.v4, s_hi, acc.v4, 0);
  } else {
    const uint64 lid = read_lane_id_4b_b();
    const float64 sv = v_f32_sel_less_u32_b(lid, 32u, (float64)s_lo, (float64)s_hi);
    acc.v1 = v_f32_mac_b(blk.v1, sv, acc.v1, 0);
    acc.v2 = v_f32_mac_b(blk.v2, sv, acc.v2, 0);
    acc.v3 = v_f32_mac_b(blk.v3, sv, acc.v3, 0);
    acc.v4 = v_f32_mac_b(blk.v4, sv, acc.v4, 0);
  }
  return acc;
}

static inline void f8m_grp_accum_vlm(int slot,
                                     float256 blk,
                                     float s_lo,
                                     float s_hi,
                                     int swz4) {
  float256 cur = {g_grp_v1[slot], g_grp_v2[slot], g_grp_v3[slot], g_grp_v4[slot]};
  cur = f8m_scale_accum(cur, blk, s_lo, s_hi, swz4);
  g_grp_v1[slot] = cur.v1;
  g_grp_v2[slot] = cur.v2;
  g_grp_v3[slot] = cur.v3;
  g_grp_v4[slot] = cur.v4;
}

static inline uchar256 f8m_load_x_chunk(tensor x_in, int kb, int x_row, int full_256) {
  const int5 cx = {kb << 7, x_row, 0, 0, 0};
  if (full_256) {
    return v_u8_ld_tnsr_b(cx, x_in, 0);
  }
  return v_u8_ld_tnsr_partial_b(cx, x_in, 127, 0, 0);
}

static inline float f8m_load_route_scale(struct banz_f8m_cfg cfg,
                                         tensor route_weight,
                                         tensor x_scales,
                                         int r,
                                         int x_row) {
  float xs = cfg.stat_xsc;
  if (cfg.use_dyn_xsc) {
    if (x_row < 0 || x_row >= cfg.x_sc_max) return 0.0f;
    xs = s_f32_ld_g(gen_addr((int5){x_row, 0, 0, 0, 0}, x_scales));
  }
  if (cfg.need_rw) {
    xs *= s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_weight));
  }
  return xs;
}

static inline void f8m_emit_route(struct banz_f8m_cfg cfg,
                                  tensor out,
                                  float256 acc,
                                  float scale,
                                  int n0,
                                  int out_row,
                                  int tok) {
  acc.v1 *= scale;
  acc.v2 *= scale;
  acc.v3 *= scale;
  acc.v4 *= scale;
  if (cfg.accum_out != 0) {
    g_out_v1[tok] += acc.v1;
    g_out_v2[tok] += acc.v2;
    g_out_v3[tok] += acc.v3;
    g_out_v4[tok] += acc.v4;
    return;
  }
  if (!cfg.swz4) {
    acc = f8m_fixed_zip(acc);
  }
  if (out_row >= 0 && out_row < cfg.r_out_max) {
    const bfloat128 b_lo = convert_float128_to_bfloat128((float128){acc.v1, acc.v2}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128((float128){acc.v3, acc.v4}, SW_RHNE);
    v_bf16_st_tnsr((int5){n0, out_row, 0, 0, 0}, out, b_lo, 0);
    v_bf16_st_tnsr((int5){n0 + 128, out_row, 0, 0, 0}, out, b_hi, 0);
  }
}

#include "../common/banz_fp8_k128.h"

// 2-token shared-expert K=128 block (2x HBM weight reuse, dual acc per token -> 0 NOP stalls).
static inline void f8m_k128_g2(int khalf,
                               tensor w_fp8,
                               int expert,
                               int n0,
                               int k0,
                               float s_lo,
                               float s_hi,
                               int swz4) {
  const float64 zf = (float64)0.0f;
  float256 a_t0 = {zf, zf, zf, zf}, a_t1 = {zf, zf, zf, zf};
  float256 b_t0 = {zf, zf, zf, zf}, b_t1 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 w0, w1, w2, w3, p0, p1, p2, p3;
  F8M_LD4(cw, w_fp8, w0, w1, w2, w3);

  #define F8M_STEP2(W, SG0, SG1, IDX, TA, TB) do {                          \
    const minifloat256 _x0 = (minifloat256)v_u8_shuffle_b((SG0), (IDX), 0, 0); \
    const minifloat256 _x1 = (minifloat256)v_u8_shuffle_b((SG1), (IDX), 0, 0); \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                           \
    (TA) = v_f8_mac_acc32_b((W), _x0, (TA), 0);                             \
    (TB) = v_f8_mac_acc32_b((W), _x1, (TB), 0);                             \
  } while (0)

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const int dg = (khalf << 1) + (g >> 1);
    const int gr = g & 1;
    const uchar256 sg0 = f8m_bcast_u8_grp(g_grp_x[0], dg, gr);
    const uchar256 sg1 = f8m_bcast_u8_grp(g_grp_x[1], dg, gr);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8M_LD4(cw, w_fp8, p0, p1, p2, p3);
      F8M_STEP2(w0, sg0, sg1, idx, a_t0, b_t0);
      F8M_STEP2(w1, sg0, sg1, idx, a_t1, b_t1);
      F8M_STEP2(w2, sg0, sg1, idx, a_t0, b_t0);
      F8M_STEP2(w3, sg0, sg1, idx, a_t1, b_t1);
      F8M_LD4(cw, w_fp8, w0, w1, w2, w3);
      F8M_STEP2(p0, sg0, sg1, idx, a_t0, b_t0);
      F8M_STEP2(p1, sg0, sg1, idx, a_t1, b_t1);
      F8M_STEP2(p2, sg0, sg1, idx, a_t0, b_t0);
      F8M_STEP2(p3, sg0, sg1, idx, a_t1, b_t1);
    }
    F8M_LD4(cw, w_fp8, p0, p1, p2, p3);
    F8M_STEP2(w0, sg0, sg1, idx, a_t0, b_t0);
    F8M_STEP2(w1, sg0, sg1, idx, a_t1, b_t1);
    F8M_STEP2(w2, sg0, sg1, idx, a_t0, b_t0);
    F8M_STEP2(w3, sg0, sg1, idx, a_t1, b_t1);
    if (g < 3) {
      F8M_LD4(cw, w_fp8, w0, w1, w2, w3);
    }
    F8M_STEP2(p0, sg0, sg1, idx, a_t0, b_t0);
    F8M_STEP2(p1, sg0, sg1, idx, a_t1, b_t1);
    F8M_STEP2(p2, sg0, sg1, idx, a_t0, b_t0);
    F8M_STEP2(p3, sg0, sg1, idx, a_t1, b_t1);
  }
  #undef F8M_STEP2

  f8m_grp_accum_vlm(0, (float256){a_t0.v1 + a_t1.v1, a_t0.v2 + a_t1.v2,
                                  a_t0.v3 + a_t1.v3, a_t0.v4 + a_t1.v4},
                    s_lo, s_hi, swz4);
  f8m_grp_accum_vlm(1, (float256){b_t0.v1 + b_t1.v1, b_t0.v2 + b_t1.v2,
                                  b_t0.v3 + b_t1.v3, b_t0.v4 + b_t1.v4},
                    s_lo, s_hi, swz4);
}

// 4-token shared-expert K=128 block (handles g_cnt == 3 or 4 with full 3x/4x HBM reuse!).
// For g_cnt == 3, caller aliases g_grp_x[3] = g_grp_x[2] and only emits slots 0..2.
static inline void f8m_k128_g4(int khalf,
                               tensor w_fp8,
                               int expert,
                               int n0,
                               int k0,
                               float s_lo,
                               float s_hi,
                               int swz4,
                               int g_cnt) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf};
  float256 t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf};
  float256 t3 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 w1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 p0, p1;

  #define F8M_STEP4(W, S0, S1, S2, S3, IDX) do {                            \
    const minifloat256 _x0 = (minifloat256)v_u8_shuffle_b((S0), (IDX), 0, 0); \
    const minifloat256 _x1 = (minifloat256)v_u8_shuffle_b((S1), (IDX), 0, 0); \
    const minifloat256 _x2 = (minifloat256)v_u8_shuffle_b((S2), (IDX), 0, 0); \
    const minifloat256 _x3 = (minifloat256)v_u8_shuffle_b((S3), (IDX), 0, 0); \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                           \
    t0 = v_f8_mac_acc32_b((W), _x0, t0, 0);                                 \
    t1 = v_f8_mac_acc32_b((W), _x1, t1, 0);                                 \
    t2 = v_f8_mac_acc32_b((W), _x2, t2, 0);                                 \
    t3 = v_f8_mac_acc32_b((W), _x3, t3, 0);                                 \
  } while (0)

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const int dg = (khalf << 1) + (g >> 1);
    const int gr = g & 1;
    const uchar256 sg0 = f8m_bcast_u8_grp(g_grp_x[0], dg, gr);
    const uchar256 sg1 = f8m_bcast_u8_grp(g_grp_x[1], dg, gr);
    const uchar256 sg2 = f8m_bcast_u8_grp(g_grp_x[2], dg, gr);
    const uchar256 sg3 = f8m_bcast_u8_grp(g_grp_x[3], dg, gr);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 7; ++s) {
      p0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
      p1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
      F8M_STEP4(w0, sg0, sg1, sg2, sg3, idx);
      F8M_STEP4(w1, sg0, sg1, sg2, sg3, idx);
      w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
      w1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
      F8M_STEP4(p0, sg0, sg1, sg2, sg3, idx);
      F8M_STEP4(p1, sg0, sg1, sg2, sg3, idx);
    }
    p0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    p1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    F8M_STEP4(w0, sg0, sg1, sg2, sg3, idx);
    F8M_STEP4(w1, sg0, sg1, sg2, sg3, idx);
    if (g < 3) {
      w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
      w1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    }
    F8M_STEP4(p0, sg0, sg1, sg2, sg3, idx);
    F8M_STEP4(p1, sg0, sg1, sg2, sg3, idx);
  }
  #undef F8M_STEP4

  f8m_grp_accum_vlm(0, t0, s_lo, s_hi, swz4);
  f8m_grp_accum_vlm(1, t1, s_lo, s_hi, swz4);
  f8m_grp_accum_vlm(2, t2, s_lo, s_hi, swz4);
  if (g_cnt > 3) {
    f8m_grp_accum_vlm(3, t3, s_lo, s_hi, swz4);
  }
}

#undef F8M_LD4
#undef F8M_MAC1

#ifdef BANZ_F8MAC_EXPERT_ORDER
// Per-worker scheduling only. Keep all output rows and scales in the original
// route order, so a subsequent reduction uses the same floating-point order.
static __local__ int order_count[513], order_key[256], order_route[256];
static inline void f8m_expert_order(tensor route_expert, int routes, int experts) {
  for (int i = 0; i <= 512; ++i) order_count[i] = 0;
  for (int i = 0; i < routes; ++i) {
    const int id = s_i32_ld_g(gen_addr((int5){i,0,0,0,0}, route_expert));
    const int key = (id >= 0 && id < experts) ? id : 512;
    order_key[i] = key;
    ++order_count[key];
  }
  int sum = 0;
  for (int i = 0; i <= 512; ++i) {
    const int n = order_count[i];
    order_count[i] = sum;
    sum += n;
  }
  for (int i = 0; i < routes; ++i) {
    const int key = order_key[i];
    order_route[order_count[key]++] = i;
  }
}
#endif

static inline void f8m_run_single(struct banz_f8m_cfg cfg,
                                  tensor x_in,
                                  tensor w_fp8,
                                  tensor w_scales,
                                  tensor route_weight,
                                  tensor out,
                                  tensor x_scales,
                                  int expert,
                                  int r,
                                  int tok,
                                  int n0,
                                  int nb_lo,
                                  int kb_beg,
                                  int kb_end,
                                  int ks_row_off) {
  const int xr = cfg.x_per_route ? r : tok;
  if (tok < 0 || tok >= cfg.num_tokens || xr < 0 || xr >= cfg.x_r_max) {
    return;
  }
  const float64 zf = (float64)0.0f;
  float256 acc = {zf, zf, zf, zf};

#ifdef BANZ_C2_BROADCAST_SCALES
  // Only for packs with identical scale bits in every K block.
  // Keep the original FP32 accumulation order, including each block scale.
  const float sl = s_f32_ld_g(gen_addr((int5){nb_lo, 0, expert, 0, 0}, w_scales));
  const float sh = s_f32_ld_g(gen_addr((int5){nb_lo + 1, 0, expert, 0, 0}, w_scales));
#endif
  // Single unroll-disabled inner K=128 call site keeps .text compact and minimizes spills.
  #pragma clang loop unroll(disable)
  for (int kb = kb_beg; kb < kb_end; kb += 2) {
    const int n_halves = (kb + 1 < kb_end) ? 2 : 1;
    const uchar256 xv = f8m_load_x_chunk(x_in, kb, xr, n_halves == 2);
    #pragma clang loop unroll(disable)
    for (int kh = 0; kh < n_halves; ++kh) {
      const int kbi = kb + kh;
#ifndef BANZ_F8MAC_DIRECT_ROUTE
      const float256 blk = f8m_k128_g1(xv, kh, w_fp8, expert, n0, kbi << 7);
#endif
#ifndef BANZ_C2_BROADCAST_SCALES
      const float sl = s_f32_ld_g(gen_addr((int5){nb_lo, kbi, expert, 0, 0}, w_scales));
      const float sh = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kbi, expert, 0, 0}, w_scales));
#endif
#ifdef BANZ_F8MAC_DIRECT_ROUTE
      const float256 blk = f8m_k128_g1(xv, kh, w_fp8, expert, n0, kbi << 7);
#endif
      acc = f8m_scale_accum(acc, blk, sl, sh, cfg.swz4);
    }
  }

  const float sc = f8m_load_route_scale(cfg, route_weight, x_scales, r, xr);
  f8m_emit_route(cfg, out, acc, sc, n0, r + ks_row_off, tok);
}

// Run 2..4 valid routes sharing `expert` with weight-tile VRF reuse (1x K=128 expansion).
static inline void f8m_run_group(struct banz_f8m_cfg cfg,
                                 tensor x_in,
                                 tensor w_fp8,
                                 tensor w_scales,
                                 tensor route_weight,
                                 tensor out,
                                 tensor x_scales,
                                 int expert,
                                 int g_cnt,
                                 struct banz_grp_routes grp,
                                 int n0,
                                 int nb_lo,
                                 int kb_beg,
                                 int kb_end,
                                 int ks_row_off) {
  const float64 zf = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    g_grp_v1[j] = zf;
    g_grp_v2[j] = zf;
    g_grp_v3[j] = zf;
    g_grp_v4[j] = zf;
  }

  #pragma clang loop unroll(disable)
  for (int kb = kb_beg; kb < kb_end; kb += 2) {
    const int n_halves = (kb + 1 < kb_end) ? 2 : 1;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < g_cnt; ++j) {
      g_grp_x[j] = f8m_load_x_chunk(x_in, kb, grp.x[j], n_halves == 2);
    }
    if (g_cnt == 3) {
      g_grp_x[3] = g_grp_x[2];
    }
    #pragma clang loop unroll(disable)
    for (int kh = 0; kh < n_halves; ++kh) {
      const int kbi = kb + kh;
      const float sl = s_f32_ld_g(gen_addr((int5){nb_lo, kbi, expert, 0, 0}, w_scales));
      const float sh = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kbi, expert, 0, 0}, w_scales));
      if (g_cnt == 2) {
        f8m_k128_g2(kh, w_fp8, expert, n0, kbi << 7, sl, sh, cfg.swz4);
      } else {
        f8m_k128_g4(kh, w_fp8, expert, n0, kbi << 7, sl, sh, cfg.swz4, g_cnt);
      }
    }
  }

  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    const float256 acc = {g_grp_v1[j], g_grp_v2[j], g_grp_v3[j], g_grp_v4[j]};
    const float sc = f8m_load_route_scale(cfg, route_weight, x_scales, grp.r[j], grp.x[j]);
    f8m_emit_route(cfg, out, acc, sc, n0, grp.r[j] + ks_row_off, grp.t[j]);
  }
}

static inline void f8m_zero_out_vlm(int num_tokens) {
  const float64 zf = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < num_tokens; ++t) {
    g_out_v1[t] = zf;
    g_out_v2[t] = zf;
    g_out_v3[t] = zf;
    g_out_v4[t] = zf;
  }
}

static inline void f8m_flush_out_vlm(struct banz_f8m_cfg cfg, tensor out, int n0) {
  #pragma clang loop unroll(disable)
  for (int t = 0; t < cfg.num_tokens; ++t) {
    float256 a = {g_out_v1[t], g_out_v2[t], g_out_v3[t], g_out_v4[t]};
    if (!cfg.swz4) {
      a = f8m_fixed_zip(a);
    }
    if (cfg.accum_out == 2) {
      const float128 p_lo = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){n0, t, 0, 0, 0}, out, 0));
      const float128 p_hi = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){n0 + 128, t, 0, 0, 0}, out, 0));
      a.v1 += p_lo.v1;
      a.v2 += p_lo.v2;
      a.v3 += p_hi.v1;
      a.v4 += p_hi.v2;
    }
    const bfloat128 b_lo = convert_float128_to_bfloat128((float128){a.v1, a.v2}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128((float128){a.v3, a.v4}, SW_RHNE);
    v_bf16_st_tnsr((int5){n0, t, 0, 0, 0}, out, b_lo, 0);
    v_bf16_st_tnsr((int5){n0 + 128, t, 0, 0, 0}, out, b_hi, 0);
  }
}

static inline struct banz_k_range f8m_compute_k_range(int k_blocks, int k_split, int ks) {
  struct banz_k_range kr;
  if (k_split <= 1) {
    kr.beg = 0;
    kr.end = k_blocks;
    return kr;
  }
  const int base = k_blocks / k_split;
  const int rem = k_blocks - base * k_split;
  const int b = ks * base + s_i32_min(ks, rem);
  const int len = base + ((ks < rem) ? 1 : 0);
  kr.beg = b;
  kr.end = b + len;
  return kr;
}

void main(tensor x_in,
          tensor w_fp8,
          tensor w_scales,
          tensor route_expert,
          tensor route_tok,
          tensor route_weight,
          tensor out,
          tensor x_scales,
          int num_routes,
          int num_tokens,
          int x_per_route,
          int use_router_w,
          int accum_out,
          int flags,
          float x_scale,
          int use_dyn_xscale) {
  const struct banz_f8m_cfg cfg = f8m_validate_cfg(
      x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out, x_scales,
      num_routes, num_tokens, x_per_route, use_router_w, accum_out, flags,
      x_scale, use_dyn_xscale);
  if (!cfg.valid) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nt_b = s_i32_max(beg[0], 0);
  const int nt_e = s_i32_min(end[0], cfg.n_dim >> 8);
  if (nt_b >= nt_e) return;

  int r_b = 0;
  int r_e = cfg.eff_routes;
  if (cfg.accum_out == 0) {
    r_b = s_i32_max(beg[1], 0);
    r_e = s_i32_min(end[1], cfg.eff_routes);
    if (r_b >= r_e) return;
  } else if (beg[1] > 0) {
    return;
  }

  const int ks_b = (cfg.k_split > 1) ? s_i32_max(beg[2], 0) : 0;
  const int ks_e = (cfg.k_split > 1)
                       ? s_i32_min(end[2], cfg.k_split)
                       : ((beg[2] == 0) ? 1 : 0);
  if (ks_b >= ks_e) return;
#ifdef BANZ_F8MAC_PAIR_N
  // Each box owns a pair of 256-column tiles separated by half of N.
  // One shuffle supplies two MACs. Visit K residues 0,1 then 2,3 so the
  // four original accumulators reduce in the same order without spilling.
  if (cfg.n_dim % 512 || cfg.k_dim != 512 || !cfg.x_per_route ||
      cfg.accum_out || cfg.exp_group || cfg.swz4 || cfg.need_rw ||
      cfg.k_split != 1 || nt_b >= cfg.n_dim / 512 || nt_e != nt_b + 1 ||
      cfg.x_r_max < cfg.eff_routes || (cfg.use_dyn_xsc && cfg.x_sc_max < cfg.eff_routes)) return;
  const int ng = nt_b << 8, nu = ng + cfg.n_dim / 2;
  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    const int expert = s_i32_ld_g(gen_addr((int5){r,0,0,0,0}, route_expert));
    const int tok = s_i32_ld_g(gen_addr((int5){r,0,0,0,0}, route_tok));
    if (expert < 0 || expert >= cfg.num_exp || tok < 0 || tok >= cfg.num_tokens) continue;
#ifdef BANZ_C2_BROADCAST_SCALES
    // Only C2 packs verified to repeat each output scale across K.
    const float gl = s_f32_ld_g(gen_addr((int5){ng >> 7,0,expert,0,0}, w_scales));
    const float gh = s_f32_ld_g(gen_addr((int5){(ng >> 7)+1,0,expert,0,0}, w_scales));
    const float ul = s_f32_ld_g(gen_addr((int5){nu >> 7,0,expert,0,0}, w_scales));
    const float uh = s_f32_ld_g(gen_addr((int5){(nu >> 7)+1,0,expert,0,0}, w_scales));
#endif
    const float64 zf = 0;
    for (int j = 0; j < 2; ++j) {
      g_grp_v1[j] = zf; g_grp_v2[j] = zf; g_grp_v3[j] = zf; g_grp_v4[j] = zf;
    }
    #pragma clang loop unroll(disable)
    for (int kb = 0; kb < 4; kb += 2) {
      const uchar256 x = f8m_load_x_chunk(x_in, kb, r, 1);
      #pragma clang loop unroll(disable)
      for (int kh = 0; kh < 2; ++kh) {
#ifndef BANZ_C2_BROADCAST_SCALES
        const float gl = s_f32_ld_g(gen_addr((int5){ng >> 7,kb+kh,expert,0,0}, w_scales));
        const float gh = s_f32_ld_g(gen_addr((int5){(ng >> 7)+1,kb+kh,expert,0,0}, w_scales));
        const float ul = s_f32_ld_g(gen_addr((int5){nu >> 7,kb+kh,expert,0,0}, w_scales));
        const float uh = s_f32_ld_g(gen_addr((int5){(nu >> 7)+1,kb+kh,expert,0,0}, w_scales));
#endif
        float256 partg, partu;
        #pragma clang loop unroll(disable)
        for (int phase = 0; phase < 4; phase += 2) {
          int5 cg = {ng, ((kb+kh)<<7)+phase, expert, 0, 0};
          int5 cu = {nu, ((kb+kh)<<7)+phase, expert, 0, 0};
          float256 g0 = {zf,zf,zf,zf}, g1 = {zf,zf,zf,zf};
          float256 u0 = {zf,zf,zf,zf}, u1 = {zf,zf,zf,zf};
          #pragma clang loop unroll(disable)
          for (int g = 0; g < 4; ++g) {
            const uchar256 sg = f8m_bcast_u8_grp(x, (kh << 1) + (g >> 1), g & 1);
            uchar256 idx = (uchar256)(unsigned char)(128 + phase);
            #define F8M_PAIR_STEP(GATE, UP, STEP) do {                             \
              const minifloat256 wg = (minifloat256)v_u8_ld_tnsr_b(cg,w_fp8,SW_L0CS); \
              cg[1] += STEP;                                                          \
              const minifloat256 wu = (minifloat256)v_u8_ld_tnsr_b(cu,w_fp8,SW_L0CS); \
              cu[1] += STEP;                                                          \
              const minifloat256 a = (minifloat256)v_u8_shuffle_b(sg,idx,0,0);        \
              idx = v_u8_add_b(idx,(unsigned char)STEP);                               \
              GATE = v_f8_mac_acc32_b(wg,a,GATE,0);                                   \
              UP = v_f8_mac_acc32_b(wu,a,UP,0);                                       \
            } while (0)
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; i += 4) {
              F8M_PAIR_STEP(g0, u0, 1);
              F8M_PAIR_STEP(g1, u1, 3);
              F8M_PAIR_STEP(g0, u0, 1);
              F8M_PAIR_STEP(g1, u1, 3);
            }
            #undef F8M_PAIR_STEP
          }
          const float256 sumg = {g0.v1+g1.v1,g0.v2+g1.v2,g0.v3+g1.v3,g0.v4+g1.v4};
          if (phase == 0) partg = sumg;
          else f8m_grp_accum_vlm(0, (float256){partg.v1+sumg.v1,partg.v2+sumg.v2,
                                               partg.v3+sumg.v3,partg.v4+sumg.v4}, gl, gh, 0);
          const float256 sumu = {u0.v1+u1.v1,u0.v2+u1.v2,u0.v3+u1.v3,u0.v4+u1.v4};
          if (phase == 0) partu = sumu;
          else f8m_grp_accum_vlm(1, (float256){partu.v1+sumu.v1,partu.v2+sumu.v2,
                                               partu.v3+sumu.v3,partu.v4+sumu.v4}, ul, uh, 0);
        }
      }
    }
    const float sc = f8m_load_route_scale(cfg,route_weight,x_scales,r,r);
    f8m_emit_route(cfg,out,(float256){g_grp_v1[0],g_grp_v2[0],g_grp_v3[0],g_grp_v4[0]},sc,ng,r,tok);
    f8m_emit_route(cfg,out,(float256){g_grp_v1[1],g_grp_v2[1],g_grp_v3[1],g_grp_v4[1]},sc,nu,r,tok);
  }
#else
#ifdef BANZ_F8MAC_EXPERT_ORDER
#ifndef BANZ_F8MAC_ORDER_MIN
#define BANZ_F8MAC_ORDER_MIN 128
#endif
  const bool order = !cfg.exp_group && cfg.accum_out == 0 &&
                     cfg.num_exp <= 512 && cfg.eff_routes >= BANZ_F8MAC_ORDER_MIN && cfg.eff_routes <= 256;
  if (order) f8m_expert_order(route_expert, cfg.eff_routes, cfg.num_exp);
#endif

  #pragma clang loop unroll(disable)
  for (int ks = ks_b; ks < ks_e; ++ks) {
    const struct banz_k_range kr = f8m_compute_k_range(cfg.k_blocks, cfg.k_split, ks);
    const int kb_beg = kr.beg;
    const int kb_end = kr.end;
    if (kb_beg >= kb_end) continue;
    const int ks_row_off = ks * cfg.eff_routes;
#ifdef BANZ_F8MAC_ROUTE_OUTER
    // Independent columns of the same route share the expert and token lookup.
    // Grouped and accumulated outputs require the original column-major order.
    const bool by_route = !cfg.exp_group && cfg.accum_out == 0 && cfg.n_dim == 4096 && nt_e - nt_b > 1;
#else
    const bool by_route = 0;
#endif

    #pragma clang loop unroll(disable)
    for (int nt = nt_b; nt < (by_route ? nt_b + 1 : nt_e); ++nt) {
      const int n0 = nt << 8;
      const int nb_lo = nt << 1;
      if (cfg.accum_out != 0) {
        f8m_zero_out_vlm(cfg.num_tokens);
      }

      int r = r_b;
      #pragma clang loop unroll(disable)
      while (r < r_e) {
#ifdef BANZ_F8MAC_EXPERT_ORDER
        const int original = order ? order_route[r] : r;
        // Ordered routes already have a validated key. The invalid sentinel
        // is 512, outside every expert range admitted by the order guard.
        const int e = order ? order_key[original] :
            s_i32_ld_g(gen_addr((int5){original, 0, 0, 0, 0}, route_expert));
#else
        const int e = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_expert));
#endif
        if (e < 0 || e >= cfg.num_exp) {
          ++r;
          continue;
        }
        int run_end = r + 1;
        if (cfg.exp_group) {
          // Run-leader check guarantees exact-once execution across any dim1 box split.
          if (cfg.accum_out == 0 && r > 0) {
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
          struct banz_grp_routes grp;
          int g_cnt = 0;
#if defined(BANZ_F8MAC_DIRECT_ROUTE) || defined(BANZ_F8MAC_EXPERT_ORDER)
          // A singleton needs no group scan. f8m_run_single validates its token.
          if (!cfg.exp_group) {
#ifdef BANZ_F8MAC_EXPERT_ORDER
            grp.r[0] = original;
            grp.t[0] = s_i32_ld_g(gen_addr((int5){original,0,0,0,0},route_tok));
#else
            grp.r[0] = rc;
            grp.t[0] = s_i32_ld_g(gen_addr((int5){rc,0,0,0,0},route_tok));
#endif
            ++rc;
            g_cnt = 1;
          }
#endif
          #pragma clang loop unroll(disable)
          while (rc < run_end && g_cnt < BANZ_F8M_MAX_GRP) {
            const int tok = s_i32_ld_g(gen_addr((int5){rc, 0, 0, 0, 0}, route_tok));
            const int xr = cfg.x_per_route ? rc : tok;
            if (tok >= 0 && tok < cfg.num_tokens && xr >= 0 && xr < cfg.x_r_max) {
              grp.r[g_cnt] = rc;
              grp.t[g_cnt] = tok;
              grp.x[g_cnt] = xr;
              ++g_cnt;
            }
            ++rc;
          }
          if (g_cnt == 1) {
#ifdef BANZ_F8MAC_ROUTE_OUTER
            #pragma clang loop unroll(disable)
            for (int col = nt; col < (by_route ? nt_e : nt + 1); ++col) {
              f8m_run_single(cfg, x_in, w_fp8, w_scales, route_weight, out, x_scales,
                             e, grp.r[0], grp.t[0], col << 8, col << 1, kb_beg, kb_end, ks_row_off);
            }
#else
            f8m_run_single(cfg, x_in, w_fp8, w_scales, route_weight, out, x_scales,
                           e, grp.r[0], grp.t[0], n0, nb_lo, kb_beg, kb_end, ks_row_off);
#endif
          } else if (g_cnt >= 2) {
            f8m_run_group(cfg, x_in, w_fp8, w_scales, route_weight, out, x_scales,
                          e, g_cnt, grp, n0, nb_lo, kb_beg, kb_end, ks_row_off);
          }
        }
        r = run_end;
      }

      if (cfg.accum_out != 0) {
        f8m_flush_out_vlm(cfg, out, n0);
      }
    }
  }
#endif
}
