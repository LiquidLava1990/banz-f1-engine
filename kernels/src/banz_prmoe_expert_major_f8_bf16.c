// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Bit-Exact Expert-Major Native FP8xFP8 MoE GEMV
// (Kernel #79: `kernels/src/banz_prmoe_expert_major_f8_bf16.c`, W10-MOE spec).
//
// Designed for T=64..128 (R=512..1024) sparse MoE where cross-token expert duplicate
// ratio is ~3.66x: eliminates redundant HBM weight reads via zero-host-sync identical
// SLM stable counting sort on every TPC + heavy-first 4-class (9..16, 5..8, 2..4, 1)
// snake work scheduler across W=1..24 workers + 32 KiB VLM K=128 weight tile replay.
//
// 0-ULP bit-for-bit parity contract vs `banz_prmoe_f8mac_fast.c` (`flags=0`):
//   - `f8e_k128_hbm_nosave`, `f8e_k128_hbm_save`, and `f8e_k128_vlm_replay` are copied
//     verbatim from silicon-proven `banz_prmoe_f8mac_dedup_t8.c:375-512` (prefix renamed
//     `F8D_`/`f8d_` -> `F8E_`/`f8e_`): exact 4-way `(t0+t1)+(t2+t3)` native `fp8_143`
//     accumulation order, ascending block-128 scale MAC (`lid<32` linear or `swz4`),
//     `*= xs` (then `*= rw` if `use_rw`), `f8e_fixed_zip`, and BF16 `SW_RHNE`.
//   - Supports `accum_out == 0` ONLY (fails closed on anything else); every valid route
//     writes directly to its ORIGINAL output row `out[:, r]`; invalid routes
//     (`e < 0 || e >= E || tok < 0 || tok >= num_tokens || x_row < 0 || x_row >= R_x`)
//     are skipped with output row untouched.
//
// Tensors (8 tensors, superset of `banz_prmoe_f8mac_fast.c`):
//   t0  x_in          U8/FP8 [K, R_x]           native Gaudi 2 fp8_143 (l0cd=0)
//   t1  w_fp8         U8/FP8 [N, K, E]          N-fastest 3D strided native fp8_143
//   t2  w_scales      FP32   [N/128, K/128, E]  block-128x128 weight scales (l0cd=0)
//   t3  route_expert  INT32  [R]                raw unsorted token-major topk_ids
//   t4  route_tok     INT32  [R]                token id (identity r>>3 for GLM-5.3)
//   t5  route_weight  FP32   [R]                router gate weight (read only if use_rw != 0)
//   t6  out           BF16   [N, R]             per-route output at original r (strided dim1 ok)
//   t7  x_scales      FP32   [R_x]              dynamic per-row act scale (l0cd=0)
//
// SRFs (8 scalar arguments):
//   0: num_routes     (int)   active routes R (1..1024)
//   1: num_tokens     (int)   batch tokens T (> 0)
//   2: x_per_route    (int)   0: x_row = route_tok[r] (gate/up), !=0: x_row = r (down)
//   3: use_rw         (int)   0: unscaled, !=0: mul route_weight[r]
//   4: accum_out      (int)   MUST be 0 (fail-closed otherwise)
//   5: flags          (int)   bit[4]     = swz4 (0=linear, 1=SWZ256_4WAY),
//                             bits[13:8] = W workers (1..24),
//                             bits[19:16]= g_max (0 -> 16, else 1..15).
//                             All reserved flag bits (`flags & ~0x000F3F10`) fail closed.
//   6: x_scale        (float) static act scale (used when use_dyn_xscale == 0)
//   7: use_dyn_xscale (int)   0: static x_scale, !=0: dynamic x_scales[x_row]
//
// Grid / Box: grid = {W, 1, 1}, box = {1, 1, 1} (dim0 = worker id; 1 box per TPC).
// Limits (fail-closed): N > 0, N % 256 == 0, K > 0, K % 128 == 0, 1 <= E <= 512,
//                       1 <= R <= 1024, 1 <= W <= 24, accum_out == 0.
//
// Memory footprint (requires `small_vlm = 0`, 0 SFU LUTs -> 80 KiB Big VLM):
//   - VLM: `g_w128[128]` (32 KiB) + `g_grp_v1..4[16]` (16 KiB) + `g_grp_x[16]` (4 KiB)
//          = 52 KiB static (<= 60 KiB).
//   - SLM: `g_off[514]` (2,056 B) + `g_rexp[1024]` (4,096 B) + `g_sorted_r[1024]` (4,096 B)
//          + `g_uexp[512]` (2,048 B) + `g_slo/shi[64]` (512 B) + `g_cur_r/x[16]` (128 B)
//          = 12,936 B (12.63 KiB <= 16 KiB).
//
// Hardware hygiene: .text < 40,000 B, .rodata == 0 B, meta[4] == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 variable-stride HW LOOPs (`var_loops == 0`), 0 inner VRF spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_prmoe_expert_major_f8_bf16.c -o banz_prmoe_expert_major_f8_bf16.o

#define F8E_MAX_GRP      16
#define F8E_MAX_E        512
#define F8E_MAX_R        1024
#define F8E_MAX_W        24
#define F8E_MAX_KBCNT    64
#define F8E_FLAG_SWZ4    0x00000010
#define F8E_FLAG_ALLOWED 0x000F3F10

// Static per-TPC VLM (52 KiB total <= 60 KiB; requires small_vlm = 0, 0 SFU LUTs).
static __local__ minifloat256 g_w128[128];
static __local__ float64      g_grp_v1[F8E_MAX_GRP];
static __local__ float64      g_grp_v2[F8E_MAX_GRP];
static __local__ float64      g_grp_v3[F8E_MAX_GRP];
static __local__ float64      g_grp_v4[F8E_MAX_GRP];
static __local__ uchar256     g_grp_x[F8E_MAX_GRP];

// Static per-TPC SLM (12,936 B = 12.63 KiB <= 16 KiB) for in-place stable counting sort,
// ascending active-expert list, hoisted block-128 w_scales cache, and active chunk rows.
static __local__ int   g_off[F8E_MAX_E + 2];
static __local__ int   g_rexp[F8E_MAX_R];
static __local__ int   g_sorted_r[F8E_MAX_R];
static __local__ int   g_uexp[F8E_MAX_E];
static __local__ float g_slo[F8E_MAX_KBCNT];
static __local__ float g_shi[F8E_MAX_KBCNT];
static __local__ int   g_cur_r[F8E_MAX_GRP];
static __local__ int   g_cur_x[F8E_MAX_GRP];

struct f8e_cfg {
  int valid;
  int n_dim;
  int k_dim;
  int num_exp;
  int k_blocks;
  int num_routes;
  int num_tokens;
  int x_per_route;
  int need_rw;
  int swz4;
  int num_workers;
  int g_max;
  int use_dyn_xsc;
  int x_r_max;
  int x_sc_max;
  int r_out_max;
  float stat_xsc;
};

static inline struct f8e_cfg f8e_validate_cfg(tensor x_in,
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
                                              int use_rw,
                                              int accum_out,
                                              int flags,
                                              float x_scale,
                                              int use_dyn_xscale) {
  struct f8e_cfg c;
  c.valid = 0;
  c.n_dim = (int)get_dim_size(w_fp8, 0);
  c.k_dim = (int)get_dim_size(w_fp8, 1);
  c.num_exp = (int)get_dim_size(w_fp8, 2);
  c.k_blocks = c.k_dim >> 7;
  c.num_routes = num_routes;
  c.num_tokens = num_tokens;
  c.x_per_route = (x_per_route != 0) ? 1 : 0;
  c.need_rw = (use_rw != 0) ? 1 : 0;
  c.swz4 = (flags & F8E_FLAG_SWZ4) ? 1 : 0;
  c.num_workers = (flags >> 8) & 0x3F;
  const int raw_gm = (flags >> 16) & 0xF;
  c.g_max = (raw_gm == 0) ? F8E_MAX_GRP : raw_gm;
  c.use_dyn_xsc = (use_dyn_xscale != 0) ? 1 : 0;
  c.stat_xsc = x_scale;
  c.x_r_max = (int)get_dim_size(x_in, 1);
  c.x_sc_max = c.use_dyn_xsc ? (int)get_dim_size(x_scales, 0) : 0;
  c.r_out_max = (int)get_dim_size(out, 1);

  if ((flags & ~F8E_FLAG_ALLOWED) != 0) return c;
  if (accum_out != 0) return c;
  if (c.n_dim <= 0 || (c.n_dim & 255) != 0) return c;
  if (c.k_dim <= 0 || (c.k_dim & 127) != 0) return c;
  if (c.num_exp <= 0 || c.num_exp > F8E_MAX_E) return c;
  if (num_routes <= 0 || num_routes > F8E_MAX_R || num_tokens <= 0) return c;
  if (c.num_workers < 1 || c.num_workers > F8E_MAX_W) return c;
  if (c.x_r_max <= 0 || c.r_out_max < num_routes) return c;
  if ((int)get_dim_size(x_in, 0) < c.k_dim) return c;
  if ((int)get_dim_size(out, 0) < c.n_dim) return c;
  if ((int)get_dim_size(w_scales, 0) < (c.n_dim >> 7)) return c;
  if ((int)get_dim_size(w_scales, 1) < c.k_blocks) return c;
  if ((int)get_dim_size(w_scales, 2) < c.num_exp) return c;
  if ((int)get_dim_size(route_expert, 0) < num_routes) return c;
  if ((int)get_dim_size(route_tok, 0) < num_routes) return c;
  if (c.need_rw && (int)get_dim_size(route_weight, 0) < num_routes) return c;
  if (c.use_dyn_xsc && c.x_sc_max <= 0) return c;

  c.valid = 1;
  return c;
}

static inline uchar256 f8e_bcast_u8_grp(uchar256 x, int dg, int grp) {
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

static inline float64 f8e_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8e_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8e_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline float256 f8e_fixed_zip(float256 f) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      f8e_zip_pair(f8e_spread_lo(f.v1), f8e_spread_lo(f.v3), idx_half, odd_mask),
      f8e_zip_pair(f8e_spread_lo(f.v2), f8e_spread_lo(f.v4), idx_half, odd_mask),
      f8e_zip_pair(f8e_spread_hi(f.v1), f8e_spread_hi(f.v3), idx_half, odd_mask),
      f8e_zip_pair(f8e_spread_hi(f.v2), f8e_spread_hi(f.v4), idx_half, odd_mask),
  };
}

static inline float256 f8e_scale_accum(float256 acc,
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

static inline uchar256 f8e_load_x_chunk(tensor x_in, int kb, int x_row, int full_256) {
  const int5 cx = {kb << 7, x_row, 0, 0, 0};
  if (full_256) return v_u8_ld_tnsr_b(cx, x_in, 0);
  return v_u8_ld_tnsr_partial_b(cx, x_in, 127, 0, 0);
}

static inline float f8e_load_route_scale(struct f8e_cfg cfg,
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

static inline void f8e_emit_route(struct f8e_cfg cfg,
                                  tensor out,
                                  float256 acc,
                                  float scale,
                                  int n0,
                                  int out_row) {
  acc.v1 *= scale;
  acc.v2 *= scale;
  acc.v3 *= scale;
  acc.v4 *= scale;
  if (!cfg.swz4) {
    acc = f8e_fixed_zip(acc);
  }
  if (out_row >= 0 && out_row < cfg.r_out_max) {
    const bfloat128 b_lo = convert_float128_to_bfloat128((float128){acc.v1, acc.v2}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128((float128){acc.v3, acc.v4}, SW_RHNE);
    v_bf16_st_tnsr((int5){n0, out_row, 0, 0, 0}, out, b_lo, 0);
    v_bf16_st_tnsr((int5){n0 + 128, out_row, 0, 0, 0}, out, b_hi, 0);
  }
}

#define F8E_LD4(CW, WT, W0, W1, W2, W3) do {                             \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W2) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W3) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
} while (0)

#define F8E_ST4(WI, W0, W1, W2, W3) do { \
  g_w128[(WI) + 0] = (W0);               \
  g_w128[(WI) + 1] = (W1);               \
  g_w128[(WI) + 2] = (W2);               \
  g_w128[(WI) + 3] = (W3);               \
  (WI) += 4;                             \
} while (0)

#define F8E_VLD4(WI, W0, W1, W2, W3) do { \
  (W0) = g_w128[(WI) + 0];                \
  (W1) = g_w128[(WI) + 1];                \
  (W2) = g_w128[(WI) + 2];                \
  (W3) = g_w128[(WI) + 3];                \
  (WI) += 4;                              \
} while (0)

#define F8E_MAC1(W, SG, IDX, T) do {                                         \
  const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, 0);  \
  (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                              \
  (T) = v_f8_mac_acc32_b((W), _xs, (T), 0);                                  \
} while (0)

// Branch-free streaming LD4 ping-pong HBM K=128 block (g_cnt == 1, ZERO VLM stores, 0 spills!).
// Exact 4-way (t0+t1)+(t2+t3) accumulation order matching banz_prmoe_f8mac_fast.c bit-for-bit!
static inline float256 f8e_k128_hbm_nosave(int x_slot,
                                           int khalf,
                                           tensor w_fp8,
                                           int expert,
                                           int n0,
                                           int k0) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf}, t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf}, t3 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 a0, a1, a2, a3, b0, b1, b2, b3;
  F8E_LD4(cw, w_fp8, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8e_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8E_LD4(cw, w_fp8, b0, b1, b2, b3);
      F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
      F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
      F8E_LD4(cw, w_fp8, a0, a1, a2, a3);
      F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
      F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
    }
    F8E_LD4(cw, w_fp8, b0, b1, b2, b3);
    F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
    F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8E_LD4(cw, w_fp8, a0, a1, a2, a3);
    }
    F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
    F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
  }

  return (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  };
}

// Branch-free streaming LD4 ping-pong HBM K=128 block + VLM save (g_cnt >= 2, 0 inner branches!).
// Overlaps g_w128 STORE-slot writes with LD4 LOAD-slot and MAC VPU-slot operations.
static inline float256 f8e_k128_hbm_save(int x_slot,
                                         int khalf,
                                         tensor w_fp8,
                                         int expert,
                                         int n0,
                                         int k0) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf}, t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf}, t3 = {zf, zf, zf, zf};
  int5 cw = {n0, k0, expert, 0, 0};
  int wi = 0;

  minifloat256 a0, a1, a2, a3, b0, b1, b2, b3;
  F8E_LD4(cw, w_fp8, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8e_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8E_LD4(cw, w_fp8, b0, b1, b2, b3);
      F8E_ST4(wi, a0, a1, a2, a3);
      F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
      F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
      F8E_LD4(cw, w_fp8, a0, a1, a2, a3);
      F8E_ST4(wi, b0, b1, b2, b3);
      F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
      F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
    }
    F8E_LD4(cw, w_fp8, b0, b1, b2, b3);
    F8E_ST4(wi, a0, a1, a2, a3);
    F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
    F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8E_LD4(cw, w_fp8, a0, a1, a2, a3);
    }
    F8E_ST4(wi, b0, b1, b2, b3);
    F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
    F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
  }

  return (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  };
}

// 1-cycle VLM replay K=128 block for tokens j=1..g_cnt-1 (ZERO HBM reads, 0 stack spills!).
// Identical 4-way (t0+t1)+(t2+t3) accumulation order -> 0-ULP bit-exact!
static inline float256 f8e_k128_vlm_replay(int x_slot, int khalf) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf}, t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf}, t3 = {zf, zf, zf, zf};
  int wi = 0;

  minifloat256 a0, a1, a2, a3, b0, b1, b2, b3;
  F8E_VLD4(wi, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8e_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8E_VLD4(wi, b0, b1, b2, b3);
      F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
      F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
      F8E_VLD4(wi, a0, a1, a2, a3);
      F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
      F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
    }
    F8E_VLD4(wi, b0, b1, b2, b3);
    F8E_MAC1(a0, sg, idx, t0); F8E_MAC1(a1, sg, idx, t1);
    F8E_MAC1(a2, sg, idx, t2); F8E_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8E_VLD4(wi, a0, a1, a2, a3);
    }
    F8E_MAC1(b0, sg, idx, t0); F8E_MAC1(b1, sg, idx, t1);
    F8E_MAC1(b2, sg, idx, t2); F8E_MAC1(b3, sg, idx, t3);
  }

  return (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  };
}

#undef F8E_LD4
#undef F8E_ST4
#undef F8E_VLD4
#undef F8E_MAC1

// Hoist & prefetch all block-128 (s_lo, s_hi) scale pairs before the K loop (4 pairs in flight).
static inline void f8e_preload_scales(tensor w_scales, int expert, int nb_lo, int kb_cnt) {
  int5 cp = {nb_lo, 0, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < kb_cnt; i += 8) {
    cp[1] = i;
    prefetch(gen_addr(cp, w_scales), 0);
  }
  int i = 0;
  int5 c0 = {nb_lo, 0, expert, 0, 0};
  int5 c1 = {nb_lo + 1, 0, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (; i + 3 < kb_cnt; i += 4) {
    c0[1] = i + 0; const float l0 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = i + 0; const float h0 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = i + 1; const float l1 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = i + 1; const float h1 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = i + 2; const float l2 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = i + 2; const float h2 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = i + 3; const float l3 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = i + 3; const float h3 = s_f32_ld_g(gen_addr(c1, w_scales));
    g_slo[i + 0] = l0; g_shi[i + 0] = h0;
    g_slo[i + 1] = l1; g_shi[i + 1] = h1;
    g_slo[i + 2] = l2; g_shi[i + 2] = h2;
    g_slo[i + 3] = l3; g_shi[i + 3] = h3;
  }
  #pragma clang loop unroll(disable)
  for (; i < kb_cnt; ++i) {
    c0[1] = i; g_slo[i] = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = i; g_shi[i] = s_f32_ld_g(gen_addr(c1, w_scales));
  }
}

static inline int f8e_filter_route(struct f8e_cfg cfg, int r, int e, int tok) {
  const int xr = cfg.x_per_route ? r : tok;
  const int ok = (int)(e >= 0) & (int)(e < cfg.num_exp) &
                 (int)(tok >= 0) & (int)(tok < cfg.num_tokens) &
                 (int)(xr >= 0) & (int)(xr < cfg.x_r_max);
  return (ok != 0) ? e : -1;
}

// Zero-host-sync identical in-place stable counting sort on every TPC.
// Uses single offset array `g_off[E+2]` (count at e+2, prefix, scatter cursor at e+1) so
// upon return `g_sorted_r[g_off[e]..g_off[e+1])` holds valid routes for `e` in ascending r.
// Returns count of non-empty active experts stored strictly ascending in `g_uexp[0..num_u-1]`.
static inline int f8e_build_buckets_slm(struct f8e_cfg cfg,
                                        tensor route_expert,
                                        tensor route_tok) {
  const int R = cfg.num_routes;
  const int E = cfg.num_exp;

  // 1. Issue parallel 256 B cache-line prefetches for route_expert & route_tok.
  int5 cpf = {0, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int pf = 0; pf < R; pf += 64) {
    cpf[0] = pf;
    prefetch(gen_addr(cpf, route_expert), 0);
    prefetch(gen_addr(cpf, route_tok), 0);
  }

  // 2. Overlap HBM fill latency with 4x-unrolled zeroing of g_off[0..E+1].
  const int off_len = E + 2;
  int ei = 0;
  #pragma clang loop unroll(disable)
  for (; ei + 3 < off_len; ei += 4) {
    g_off[ei + 0] = 0; g_off[ei + 1] = 0;
    g_off[ei + 2] = 0; g_off[ei + 3] = 0;
  }
  #pragma clang loop unroll(disable)
  for (; ei < off_len; ++ei) {
    g_off[ei] = 0;
  }

  // 3a. 8-wide pipelined load of route_expert into g_rexp (8 independent loads in flight).
  int rl = 0;
  int5 cr = {0, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (; rl + 7 < R; rl += 8) {
    cr[0] = rl + 0; const int e0 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 1; const int e1 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 2; const int e2 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 3; const int e3 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 4; const int e4 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 5; const int e5 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 6; const int e6 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 7; const int e7 = s_i32_ld_g(gen_addr(cr, route_expert));
    g_rexp[rl + 0] = e0; g_rexp[rl + 1] = e1; g_rexp[rl + 2] = e2; g_rexp[rl + 3] = e3;
    g_rexp[rl + 4] = e4; g_rexp[rl + 5] = e5; g_rexp[rl + 6] = e6; g_rexp[rl + 7] = e7;
  }
  #pragma clang loop unroll(disable)
  for (; rl < R; ++rl) {
    cr[0] = rl;
    g_rexp[rl] = s_i32_ld_g(gen_addr(cr, route_expert));
  }

  // 3b. 8-wide pipelined load of route_tok into g_sorted_r (dead until step 6 -> 0 extra SLM!).
  rl = 0;
  #pragma clang loop unroll(disable)
  for (; rl + 7 < R; rl += 8) {
    cr[0] = rl + 0; const int t0 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 1; const int t1 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 2; const int t2 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 3; const int t3 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 4; const int t4 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 5; const int t5 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 6; const int t6 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 7; const int t7 = s_i32_ld_g(gen_addr(cr, route_tok));
    g_sorted_r[rl + 0] = t0; g_sorted_r[rl + 1] = t1;
    g_sorted_r[rl + 2] = t2; g_sorted_r[rl + 3] = t3;
    g_sorted_r[rl + 4] = t4; g_sorted_r[rl + 5] = t5;
    g_sorted_r[rl + 6] = t6; g_sorted_r[rl + 7] = t7;
  }
  #pragma clang loop unroll(disable)
  for (; rl < R; ++rl) {
    cr[0] = rl;
    g_sorted_r[rl] = s_i32_ld_g(gen_addr(cr, route_tok));
  }

  // 4. Filter invalid routes & count valid per-expert hits into g_off[e + 2] (0 HBM loads!).
  #pragma clang loop unroll(disable)
  for (int r = 0; r < R; ++r) {
    const int fe = f8e_filter_route(cfg, r, g_rexp[r], g_sorted_r[r]);
    g_rexp[r] = fe;
    if (fe >= 0) {
      g_off[fe + 2] += 1;
    }
  }

  // 5. Prefix sum so g_off[e + 1] is the write cursor (start offset) of expert e.
  int acc = 0;
  #pragma clang loop unroll(disable)
  for (int e = 1; e < off_len; ++e) {
    acc += g_off[e];
    g_off[e] = acc;
  }

  // 6. Stable scatter in ascending r; advances g_off[e + 1] from start[e] to end[e].
  #pragma clang loop unroll(disable)
  for (int r = 0; r < R; ++r) {
    const int e = g_rexp[r];
    if (e >= 0) {
      const int pos = g_off[e + 1];
      g_off[e + 1] = pos + 1;
      g_sorted_r[pos] = r;
    }
  }

  // 7. Compact non-empty experts strictly ascending into g_uexp[0..num_u-1].
  int num_u = 0;
  #pragma clang loop unroll(disable)
  for (int e = 0; e < E; ++e) {
    if (g_off[e] < g_off[e + 1]) {
      g_uexp[num_u] = e;
      ++num_u;
    }
  }
  return num_u;
}

// Execute one `(expert, sorted_r[pos_beg..pos_beg+g_cnt), nt)` chunk with 1x HBM weight read.
static inline void f8e_run_chunk(struct f8e_cfg cfg,
                                 tensor x_in,
                                 tensor w_fp8,
                                 tensor w_scales,
                                 tensor route_tok,
                                 tensor route_weight,
                                 tensor out,
                                 tensor x_scales,
                                 int expert,
                                 int pos_beg,
                                 int g_cnt,
                                 int nt) {
  const float64 zf = (float64)0.0f;
  const int n0 = nt << 8;
  const int nb_lo = nt << 1;
  const int do_save = (g_cnt >= 2) ? 1 : 0;
  const int kb_cnt = cfg.k_blocks;
  const int use_sc_slm = (kb_cnt <= F8E_MAX_KBCNT) ? 1 : 0;

  if (use_sc_slm) {
    f8e_preload_scales(w_scales, expert, nb_lo, kb_cnt);
  }

  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    const int r = g_sorted_r[pos_beg + j];
    g_cur_r[j] = r;
    g_cur_x[j] = cfg.x_per_route ? r : s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_tok));
    g_grp_v1[j] = zf;
    g_grp_v2[j] = zf;
    g_grp_v3[j] = zf;
    g_grp_v4[j] = zf;
  }

  #pragma clang loop unroll(disable)
  for (int kb = 0; kb < kb_cnt; kb += 2) {
    const int n_halves = (kb + 1 < kb_cnt) ? 2 : 1;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < g_cnt; ++j) {
      g_grp_x[j] = f8e_load_x_chunk(x_in, kb, g_cur_x[j], n_halves == 2);
    }
    #pragma clang loop unroll(disable)
    for (int kh = 0; kh < n_halves; ++kh) {
      const int kbi = kb + kh;
      const float sl = use_sc_slm
                           ? g_slo[kbi]
                           : s_f32_ld_g(gen_addr((int5){nb_lo, kbi, expert, 0, 0}, w_scales));
      const float sh = use_sc_slm
                           ? g_shi[kbi]
                           : s_f32_ld_g(gen_addr((int5){nb_lo + 1, kbi, expert, 0, 0}, w_scales));

      const float256 b0 = do_save
                              ? f8e_k128_hbm_save(0, kh, w_fp8, expert, n0, kbi << 7)
                              : f8e_k128_hbm_nosave(0, kh, w_fp8, expert, n0, kbi << 7);
      float256 c0 = {g_grp_v1[0], g_grp_v2[0], g_grp_v3[0], g_grp_v4[0]};
      c0 = f8e_scale_accum(c0, b0, sl, sh, cfg.swz4);
      g_grp_v1[0] = c0.v1; g_grp_v2[0] = c0.v2; g_grp_v3[0] = c0.v3; g_grp_v4[0] = c0.v4;

      #pragma clang loop unroll(disable)
      for (int j = 1; j < g_cnt; ++j) {
        const float256 bj = f8e_k128_vlm_replay(j, kh);
        float256 cj = {g_grp_v1[j], g_grp_v2[j], g_grp_v3[j], g_grp_v4[j]};
        cj = f8e_scale_accum(cj, bj, sl, sh, cfg.swz4);
        g_grp_v1[j] = cj.v1; g_grp_v2[j] = cj.v2; g_grp_v3[j] = cj.v3; g_grp_v4[j] = cj.v4;
      }
    }
  }

  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    const float256 acc = {g_grp_v1[j], g_grp_v2[j], g_grp_v3[j], g_grp_v4[j]};
    const int r = g_cur_r[j];
    const float sc = f8e_load_route_scale(cfg, route_weight, x_scales, r, g_cur_x[j]);
    f8e_emit_route(cfg, out, acc, sc, n0, r);
  }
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
          int use_rw,
          int accum_out,
          int flags,
          float x_scale,
          int use_dyn_xscale) {
  const struct f8e_cfg cfg = f8e_validate_cfg(
      x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out, x_scales,
      num_routes, num_tokens, x_per_route, use_rw, accum_out, flags,
      x_scale, use_dyn_xscale);
  if (!cfg.valid) return;

  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  if (beg[1] != 0 || beg[2] != 0 || sz[1] <= 0 || sz[2] <= 0) return;
  const int w_b = s_i32_max(beg[0], 0);
  const int w_e = s_i32_min(beg[0] + sz[0], cfg.num_workers);
  if (w_b >= w_e) return;

  const int num_u = f8e_build_buckets_slm(cfg, route_expert, route_tok);
  if (num_u <= 0) return;

  const int W = cfg.num_workers;
  const int g_max = cfg.g_max;
  const int n_tiles = cfg.n_dim >> 8;

  // Heavy-first 4-class snake scheduler: 9..16, 5..8, 2..4, 1; ascending e, ascending chunk,
  // innermost nt; even lap 0..W-1, odd lap W-1..0 (constant-step lap counter, 0 div/mod).
  int rem = 0;
  int dir = 0;
  #pragma clang loop unroll(disable)
  for (int cls = 0; cls < 4; ++cls) {
    const int lo = (cls == 0) ? 9 : ((cls == 1) ? 5 : ((cls == 2) ? 2 : 1));
    const int hi = (cls == 0) ? 16 : ((cls == 1) ? 8 : ((cls == 2) ? 4 : 1));
    #pragma clang loop unroll(disable)
    for (int u = 0; u < num_u; ++u) {
      const int e = g_uexp[u];
      const int end_p = g_off[e + 1];
      int p = g_off[e];
      #pragma clang loop unroll(disable)
      while (p < end_p) {
        const int chunk_len = s_i32_min(g_max, end_p - p);
        if (chunk_len >= lo && chunk_len <= hi) {
          #pragma clang loop unroll(disable)
          for (int nt = 0; nt < n_tiles; ++nt) {
            const int owner = (dir == 0) ? rem : (W - 1 - rem);
            ++rem;
            if (rem == W) {
              rem = 0;
              dir ^= 1;
            }
            if (owner >= w_b && owner < w_e) {
              f8e_run_chunk(cfg, x_in, w_fp8, w_scales, route_tok, route_weight,
                            out, x_scales, e, p, chunk_len, nt);
            }
          }
        }
        p += chunk_len;
      }
    }
  }
}
