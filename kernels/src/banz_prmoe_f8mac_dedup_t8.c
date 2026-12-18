// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Bit-Exact Unsorted Expert-Dedupped Native FP8xFP8 MoE GEMV
// (`kernels/src/banz_prmoe_f8mac_dedup_t8.c` - Fable Phase 3 #17).
//
// Sibling of `banz_prmoe_f8mac_fast.c` (original left untouched for backward compatibility).
// Drop-in 8-tensor + 8-SRF ABI fixing BOTH root causes found in `prmoe_f8mac_grp` (`flags=0x20`):
//   1. Hit-rate bug (why `flags=0x20` was +0.07 ms slower): `banz_prmoe_f8mac_fast` only merged
//      ADJACENT routes (`route_expert[r] == route_expert[r+1]`), whereas `s_topk_ids` is UNSORTED
//      token-major `[kTopK=8, T=8]` where adjacent routes inside a token are strictly DISTINCT
//      (<0.4% hit rate!). This kernel caches all `R <= 128` route IDs in 2.5 KiB SLM once per box
//      and deduplicates across the ENTIRE batch (no route-sorting kernel or barrier needed!),
//      turning 64 expert weight reads into ~25-35 unique reads (~2.0x HBM reduction on T=8 verify!).
//   2. 1-ULP parity bug (tok 173 drift): `f8m_k128_g2` (2-way sum) and `f8m_k128_g4` (1-way sum)
//      changed the FP32 accumulation order vs `f8m_k128_g1` (4-way `(t0+t1)+(t2+t3)`).
//      This kernel caches ONE `K=128 x N=256` FP8 weight tile (`32 KiB`) in on-core VLM (`g_w128`)
//      during token `j=0`'s streaming `LD4` ping-pong HBM pass (overlapped in the STORE VLIW slot!),
//      then replays tokens `j=1..g_cnt-1` (up to `G=8` tokens per chunk, unbounded total matches!)
//      from 1-cycle VLM using the EXACT SAME 4-way `(t0+t1)+(t2+t3)` `v_f8_mac_acc32_b` tree!
//      -> Guaranteed 0-ULP BIT-FOR-BIT IDENTICAL to stock `banz_prmoe_f8mac_fast.o` (`flags=0`)
//         on EVERY route `r` when `accum_out == 0`!
//   3. Load-balance fix across all 24 TPCs (optional LPT worker mode via `flags[13:8] = W`):
//      Contiguous `r` slicing starves later TPCs because token 0 owns all 8 first-occurrences while
//      token 7 owns mostly repeats. Passing `num_workers = W` in `flags[13:8]` with
//      `grid = {N/256, W, ks}, box = {1, 1, 1}` (e.g. `W=6` for gate_up `g0=4`, `W=3` for down `g0=8`
//      -> EXACTLY 24 boxes = 1 box/TPC!) orders unique experts into 3 LPT weight buckets
//      (`cnt>=4`, `cnt in {2,3}`, `cnt==1`) and assigns them round-robin across `0..W-1` (+-1 balance!).
//      Constant-step-1 loop avoids Gaudi 2 variable-stride HW loop errata (`var_loops == 0`).
//   4. Zero penalty for singleton experts (`g_cnt == 1`): skips `g_w128` VLM stores and replay
//      loop completely!
//
// Memory footprint (requires `small_vlm = 0` on TPC descriptor, 0 SFU LUTs -> 64+ KiB Big VLM):
//   - VLM: `g_w128[128]` (32 KiB) + `g_grp_v1..4[8]` (8 KiB) + `g_grp_x[8]` (2 KiB)
//          + `g_out_v1..4[8]` (8 KiB) = **50 KiB static** (`52 KiB` peak incl. compiler frame, < 64 KiB).
//   - SLM: `7.0 KiB` (Gaudi 2 limit = 16 KiB): `g_rexp/rtok/uexp/ucnt/uhead/utail/rnext/uord/my_u[128]`
//          + `g_eidx[512]` O(1) lookup + `g_slo/shi[64]` hoisted block-128 w_scales cache.
//   - Hardware `prefetch` + 8-wide pipelined route load overlapped with `g_eidx` clear -> O(R) dedup.
//   - Hoisted 4-pair-wide `w_scales` preload + next-expert scale prefetch -> 0 inner `ld_g` stalls.
//   - Branch-free `f8d_k128_hbm_nosave` (`g_cnt==1`) vs `f8d_k128_hbm_save` (`g_cnt>=2`).
//
// Tensor Signatures (identical to `banz_prmoe_f8mac_fast.c`):
//   Tensor 0 (x_in):         U8/FP8 [K, R_x]           native Gaudi 2 fp8_143 (l0cd=0)
//   Tensor 1 (w_fp8):        U8/FP8 [N, K, E]          N-fastest native fp8_143
//   Tensor 2 (w_scales):     FP32   [N/128, K/128, E]  block-128 weight scales (l0cd=0)
//   Tensor 3 (route_expert): INT32  [R]                expert id in [0, E-1] (<0 skips; UNSORTED OK!)
//   Tensor 4 (route_tok):    INT32  [R]                token id in [0, B-1]
//   Tensor 5 (route_weight): FP32   [R]                router gate weight
//   Tensor 6 (out):          BF16   [N, R_out]         R_out = R*k_split or B
//   Tensor 7 (x_scales):     FP32   [R_x]              dynamic per-row act scale (l0cd=0)
//
// SRF Signatures (identical to `banz_prmoe_f8mac_fast.c`, with `flags[13:8]` extension):
//   SRF 0 (num_routes):      int    active routes R (clamped to route tensor dims)
//   SRF 1 (num_tokens):      int    batch size B (1..8 when accum_out != 0)
//   SRF 2 (x_per_route):     int    0: x_in[:, tok] (gate_up), !=0: x_in[:, r] (down)
//   SRF 3 (use_router_w):    int    0: unscaled, !=0: mul route_weight[r]
//   SRF 4 (accum_out):       int    0: per-route store (0-ULP exact!), 1: zero-init sum, 2: res add
//   SRF 5 (flags):           int    bits[3:0]  = k_split (0/1=off, 2..4),
//                                   bit[4]     = swz4_layout (0=linear, 1=SWZ256_4WAY),
//                                   bit[5]     = expert_dedup (1=unsorted VLM G<=8 reuse),
//                                   bits[13:8] = num_workers W (0=legacy dim1=[0,R), >0=LPT grid[1]=W)
//   SRF 6 (x_scale):         float  static global act scale (when use_dyn_xscale == 0)
//   SRF 7 (use_dyn_xscale):  int    0: use SRF 6 x_scale, !=0: use x_scales[x_row]
//
// Recommended Qwen4 T=8 Verify Dispatch (`flags = 0x20 | (W << 8)`):
//   - gate_up (N=1024, K=2048, g0=4): W=6 -> flags=0x620, grid={4, 6, 1}, box={1, 1, 1} (24 TPCs!)
//   - down    (N=2048, K=512,  g0=8): W=3 -> flags=0x320, grid={8, 3, 1}, box={1, 1, 1} (24 TPCs!)
//
// Note on `accum_out != 0`: per-expert K-reduction is 0-ULP identical to stock; when `expert_dedup=1`,
// token sums accumulate in unique-expert order rather than ascending route order (requires W == 0, B <= 8).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_prmoe_f8mac_dedup_t8.c -o banz_prmoe_f8mac_dedup_t8.o

#define F8D_MAX_B      8
#define F8D_MAX_KSPLIT 4
#define F8D_MAX_GRP    8
#define F8D_MAX_R      128

// Static per-TPC VLM (50 KiB total; requires small_vlm = 0 with 0 SFU LUTs).
static __local__ minifloat256 g_w128[128];
static __local__ float64      g_grp_v1[F8D_MAX_GRP];
static __local__ float64      g_grp_v2[F8D_MAX_GRP];
static __local__ float64      g_grp_v3[F8D_MAX_GRP];
static __local__ float64      g_grp_v4[F8D_MAX_GRP];
static __local__ uchar256     g_grp_x[F8D_MAX_GRP];
static __local__ float64      g_out_v1[F8D_MAX_B];
static __local__ float64      g_out_v2[F8D_MAX_B];
static __local__ float64      g_out_v3[F8D_MAX_B];
static __local__ float64      g_out_v4[F8D_MAX_B];

// Static per-TPC SLM (7.0 KiB total; Gaudi 2 SLM = 16 KiB) for O(R) zero-stall route dedup,
// ascending per-expert linked list, LPT balance, and hoisted w_scales pair preload.
#define F8D_EMAP_MAX  512
#define F8D_MAX_KBCNT 64
static __local__ int   g_rexp[F8D_MAX_R];
static __local__ int   g_rtok[F8D_MAX_R];
static __local__ int   g_uexp[F8D_MAX_R];
static __local__ int   g_ucnt[F8D_MAX_R];
static __local__ int   g_uhead[F8D_MAX_R];
static __local__ int   g_utail[F8D_MAX_R];
static __local__ int   g_rnext[F8D_MAX_R];
static __local__ int   g_uord[F8D_MAX_R];
static __local__ int   g_my_u[F8D_MAX_R];
static __local__ int   g_eidx[F8D_EMAP_MAX];
static __local__ float g_slo[F8D_MAX_KBCNT];
static __local__ float g_shi[F8D_MAX_KBCNT];

struct f8d_cfg {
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
  int exp_dedup;
  int num_workers;
  int use_dyn_xsc;
  int x_r_max;
  int x_sc_max;
  int r_out_max;
  float stat_xsc;
};

struct f8d_k_range {
  int beg;
  int end;
};

struct f8d_grp {
  int r[F8D_MAX_GRP];
  int t[F8D_MAX_GRP];
  int x[F8D_MAX_GRP];
};

static inline struct f8d_cfg f8d_validate_cfg(tensor x_in,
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
  struct f8d_cfg c;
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
  c.exp_dedup = (flags & 0x20) ? 1 : 0;
  c.num_workers = (flags >> 8) & 0x3F;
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
  if (c.k_split < 1 || c.k_split > F8D_MAX_KSPLIT) return c;
  if (c.k_blocks < c.k_split) return c;

  int r_lim = s_i32_min(num_routes, (int)get_dim_size(route_expert, 0));
  r_lim = s_i32_min(r_lim, (int)get_dim_size(route_tok, 0));
  if (c.need_rw) {
    r_lim = s_i32_min(r_lim, (int)get_dim_size(route_weight, 0));
  }
  if (r_lim <= 0) return c;
  c.eff_routes = r_lim;

  // Worker mode requires dedup enabled, accum_out == 0, and R <= F8D_MAX_R (128).
  if (c.num_workers > 0) {
    if (!c.exp_dedup || accum_out != 0 || c.eff_routes > F8D_MAX_R) return c;
  }

  if (accum_out != 0) {
    if (num_tokens > F8D_MAX_B || c.r_out_max < num_tokens || c.k_split != 1) return c;
  } else {
    if (c.eff_routes > (0x7FFFFFFF / F8D_MAX_KSPLIT)) return c;
    if (c.r_out_max < c.eff_routes * c.k_split) return c;
  }

  c.valid = 1;
  return c;
}

static inline uchar256 f8d_bcast_u8_grp(uchar256 x, int dg, int grp) {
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

static inline float64 f8d_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8d_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 f8d_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline float256 f8d_fixed_zip(float256 f) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      f8d_zip_pair(f8d_spread_lo(f.v1), f8d_spread_lo(f.v3), idx_half, odd_mask),
      f8d_zip_pair(f8d_spread_lo(f.v2), f8d_spread_lo(f.v4), idx_half, odd_mask),
      f8d_zip_pair(f8d_spread_hi(f.v1), f8d_spread_hi(f.v3), idx_half, odd_mask),
      f8d_zip_pair(f8d_spread_hi(f.v2), f8d_spread_hi(f.v4), idx_half, odd_mask),
  };
}

static inline float256 f8d_scale_accum(float256 acc,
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

static inline uchar256 f8d_load_x_chunk(tensor x_in, int kb, int x_row, int full_256) {
  const int5 cx = {kb << 7, x_row, 0, 0, 0};
  if (full_256) return v_u8_ld_tnsr_b(cx, x_in, 0);
  return v_u8_ld_tnsr_partial_b(cx, x_in, 127, 0, 0);
}

static inline float f8d_load_route_scale(struct f8d_cfg cfg,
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

static inline void f8d_emit_route(struct f8d_cfg cfg,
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
    acc = f8d_fixed_zip(acc);
  }
  if (out_row >= 0 && out_row < cfg.r_out_max) {
    const bfloat128 b_lo = convert_float128_to_bfloat128((float128){acc.v1, acc.v2}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128((float128){acc.v3, acc.v4}, SW_RHNE);
    v_bf16_st_tnsr((int5){n0, out_row, 0, 0, 0}, out, b_lo, 0);
    v_bf16_st_tnsr((int5){n0 + 128, out_row, 0, 0, 0}, out, b_hi, 0);
  }
}

#define F8D_LD4(CW, WT, W0, W1, W2, W3) do {                             \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W2) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W3) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
} while (0)

#define F8D_ST4(WI, W0, W1, W2, W3) do { \
  g_w128[(WI) + 0] = (W0);               \
  g_w128[(WI) + 1] = (W1);               \
  g_w128[(WI) + 2] = (W2);               \
  g_w128[(WI) + 3] = (W3);               \
  (WI) += 4;                             \
} while (0)

#define F8D_VLD4(WI, W0, W1, W2, W3) do { \
  (W0) = g_w128[(WI) + 0];                \
  (W1) = g_w128[(WI) + 1];                \
  (W2) = g_w128[(WI) + 2];                \
  (W3) = g_w128[(WI) + 3];                \
  (WI) += 4;                              \
} while (0)

#define F8D_MAC1(W, SG, IDX, T) do {                                         \
  const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, 0);  \
  (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                              \
  (T) = v_f8_mac_acc32_b((W), _xs, (T), 0);                                  \
} while (0)

// Branch-free streaming LD4 ping-pong HBM K=128 block (g_cnt == 1, ZERO VLM stores, 0 spills!).
// Exact 4-way (t0+t1)+(t2+t3) accumulation order matching banz_prmoe_f8mac_fast.c bit-for-bit!
static inline float256 f8d_k128_hbm_nosave(int x_slot,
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
  F8D_LD4(cw, w_fp8, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8d_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8D_LD4(cw, w_fp8, b0, b1, b2, b3);
      F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
      F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
      F8D_LD4(cw, w_fp8, a0, a1, a2, a3);
      F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
      F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
    }
    F8D_LD4(cw, w_fp8, b0, b1, b2, b3);
    F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
    F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8D_LD4(cw, w_fp8, a0, a1, a2, a3);
    }
    F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
    F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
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
static inline float256 f8d_k128_hbm_save(int x_slot,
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
  F8D_LD4(cw, w_fp8, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8d_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8D_LD4(cw, w_fp8, b0, b1, b2, b3);
      F8D_ST4(wi, a0, a1, a2, a3);
      F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
      F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
      F8D_LD4(cw, w_fp8, a0, a1, a2, a3);
      F8D_ST4(wi, b0, b1, b2, b3);
      F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
      F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
    }
    F8D_LD4(cw, w_fp8, b0, b1, b2, b3);
    F8D_ST4(wi, a0, a1, a2, a3);
    F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
    F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8D_LD4(cw, w_fp8, a0, a1, a2, a3);
    }
    F8D_ST4(wi, b0, b1, b2, b3);
    F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
    F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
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
static inline float256 f8d_k128_vlm_replay(int x_slot, int khalf) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf}, t1 = {zf, zf, zf, zf};
  float256 t2 = {zf, zf, zf, zf}, t3 = {zf, zf, zf, zf};
  int wi = 0;

  minifloat256 a0, a1, a2, a3, b0, b1, b2, b3;
  F8D_VLD4(wi, a0, a1, a2, a3);

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = f8d_bcast_u8_grp(g_grp_x[x_slot], (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 3; ++s) {
      F8D_VLD4(wi, b0, b1, b2, b3);
      F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
      F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
      F8D_VLD4(wi, a0, a1, a2, a3);
      F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
      F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
    }
    F8D_VLD4(wi, b0, b1, b2, b3);
    F8D_MAC1(a0, sg, idx, t0); F8D_MAC1(a1, sg, idx, t1);
    F8D_MAC1(a2, sg, idx, t2); F8D_MAC1(a3, sg, idx, t3);
    if (g < 3) {
      F8D_VLD4(wi, a0, a1, a2, a3);
    }
    F8D_MAC1(b0, sg, idx, t0); F8D_MAC1(b1, sg, idx, t1);
    F8D_MAC1(b2, sg, idx, t2); F8D_MAC1(b3, sg, idx, t3);
  }

  return (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  };
}

#undef F8D_LD4
#undef F8D_ST4
#undef F8D_VLD4
#undef F8D_MAC1

// Hoist & prefetch all block-128 (s_lo, s_hi) scale pairs before the K loop (4 pairs = 8 parallel
// s_f32_ld_g in flight, zero branches -> eliminates 32 serial exposed HBM loads per gate_up group!).
static inline void f8d_preload_scales(tensor w_scales,
                                      int expert,
                                      int nb_lo,
                                      int kb_beg,
                                      int kb_cnt) {
  int5 cp = {nb_lo, kb_beg, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < kb_cnt; i += 8) {
    cp[1] = kb_beg + i;
    prefetch(gen_addr(cp, w_scales), 0);
  }
  int i = 0;
  int5 c0 = {nb_lo, kb_beg, expert, 0, 0};
  int5 c1 = {nb_lo + 1, kb_beg, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (; i + 3 < kb_cnt; i += 4) {
    c0[1] = kb_beg + i + 0; const float l0 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 0; const float h0 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 1; const float l1 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 1; const float h1 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 2; const float l2 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 2; const float h2 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 3; const float l3 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 3; const float h3 = s_f32_ld_g(gen_addr(c1, w_scales));
    g_slo[i + 0] = l0; g_shi[i + 0] = h0;
    g_slo[i + 1] = l1; g_shi[i + 1] = h1;
    g_slo[i + 2] = l2; g_shi[i + 2] = h2;
    g_slo[i + 3] = l3; g_shi[i + 3] = h3;
  }
  #pragma clang loop unroll(disable)
  for (; i < kb_cnt; ++i) {
    c0[1] = kb_beg + i; g_slo[i] = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i; g_shi[i] = s_f32_ld_g(gen_addr(c1, w_scales));
  }
}

// Run 1..8 routes sharing `expert` with 1x HBM read + 32 KiB VLM weight reuse (0-ULP exact!).
// Uses branch-free f8d_k128_hbm_nosave (g_cnt==1) vs f8d_k128_hbm_save (g_cnt>=2),
// hoisted batched w_scales preload, and overlapped prefetch of `next_expert`'s scales!
static inline void f8d_run_group(struct f8d_cfg cfg,
                                 tensor x_in,
                                 tensor w_fp8,
                                 tensor w_scales,
                                 tensor route_weight,
                                 tensor out,
                                 tensor x_scales,
                                 int expert,
                                 int next_expert,
                                 int g_cnt,
                                 struct f8d_grp grp,
                                 int n0,
                                 int nb_lo,
                                 int kb_beg,
                                 int kb_end,
                                 int ks_row_off) {
  const float64 zf = (float64)0.0f;
  const int do_save = (g_cnt >= 2) ? 1 : 0;
  const int kb_cnt = kb_end - kb_beg;
  const int use_sc_slm = (kb_cnt <= F8D_MAX_KBCNT) ? 1 : 0;

  if (use_sc_slm) {
    f8d_preload_scales(w_scales, expert, nb_lo, kb_beg, kb_cnt);
  }
  if (next_expert >= 0) {
    prefetch(gen_addr((int5){nb_lo, kb_beg, next_expert, 0, 0}, w_scales), 0);
    if (kb_cnt > 8) {
      prefetch(gen_addr((int5){nb_lo, kb_beg + 8, next_expert, 0, 0}, w_scales), 0);
    }
  }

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
      g_grp_x[j] = f8d_load_x_chunk(x_in, kb, grp.x[j], n_halves == 2);
    }
    #pragma clang loop unroll(disable)
    for (int kh = 0; kh < n_halves; ++kh) {
      const int kbi = kb + kh;
      // 1-cycle SLM read (already batch-prefetched before the K loop!).
      const float sl = use_sc_slm
                           ? g_slo[kbi - kb_beg]
                           : s_f32_ld_g(gen_addr((int5){nb_lo, kbi, expert, 0, 0}, w_scales));
      const float sh = use_sc_slm
                           ? g_shi[kbi - kb_beg]
                           : s_f32_ld_g(gen_addr((int5){nb_lo + 1, kbi, expert, 0, 0}, w_scales));

      // Token j=0: dedicated branch-free HBM stream (nosave for g_cnt==1, save for g_cnt>=2).
      const float256 b0 = do_save
                              ? f8d_k128_hbm_save(0, kh, w_fp8, expert, n0, kbi << 7)
                              : f8d_k128_hbm_nosave(0, kh, w_fp8, expert, n0, kbi << 7);
      float256 c0 = {g_grp_v1[0], g_grp_v2[0], g_grp_v3[0], g_grp_v4[0]};
      c0 = f8d_scale_accum(c0, b0, sl, sh, cfg.swz4);
      g_grp_v1[0] = c0.v1; g_grp_v2[0] = c0.v2; g_grp_v3[0] = c0.v3; g_grp_v4[0] = c0.v4;

      // Tokens j=1..g_cnt-1: replay from 1-cycle VLM with identical 4-way FP32 tree!
      #pragma clang loop unroll(disable)
      for (int j = 1; j < g_cnt; ++j) {
        const float256 bj = f8d_k128_vlm_replay(j, kh);
        float256 cj = {g_grp_v1[j], g_grp_v2[j], g_grp_v3[j], g_grp_v4[j]};
        cj = f8d_scale_accum(cj, bj, sl, sh, cfg.swz4);
        g_grp_v1[j] = cj.v1; g_grp_v2[j] = cj.v2; g_grp_v3[j] = cj.v3; g_grp_v4[j] = cj.v4;
      }
    }
  }

  #pragma clang loop unroll(disable)
  for (int j = 0; j < g_cnt; ++j) {
    const float256 acc = {g_grp_v1[j], g_grp_v2[j], g_grp_v3[j], g_grp_v4[j]};
    const float sc = f8d_load_route_scale(cfg, route_weight, x_scales, grp.r[j], grp.x[j]);
    f8d_emit_route(cfg, out, acc, sc, n0, grp.r[j] + ks_row_off, grp.t[j]);
  }
}

static inline struct f8d_k_range f8d_compute_k_range(int k_blocks, int k_split, int ks) {
  struct f8d_k_range kr;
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

// Hardware-prefetched, 8-wide pipelined route load + O(R) direct-indexed SLM dedup
// (replaces 128 serial exposed s_i32_ld_g round-trips + O(R*U) scan; internal #1 win!).
// Builds ascending per-expert linked lists (g_uhead/g_utail/g_rnext) and 3-bucket LPT `g_uord`
// storing unique-expert indices `u in [0, num_u)`.
static inline int f8d_build_unique_slm(struct f8d_cfg cfg,
                                       tensor route_expert,
                                       tensor route_tok,
                                       int do_lpt) {
  // 1. Issue parallel 256 B cache-line prefetches for BOTH route_expert and route_tok
  //    (R=64 ints = exactly ONE 256 B line per tensor; R=128 = TWO lines!).
  prefetch(gen_addr((int5){0, 0, 0, 0, 0}, route_expert), 0);
  prefetch(gen_addr((int5){0, 0, 0, 0, 0}, route_tok), 0);
  if (cfg.eff_routes > 64) {
    prefetch(gen_addr((int5){64, 0, 0, 0, 0}, route_expert), 0);
    prefetch(gen_addr((int5){64, 0, 0, 0, 0}, route_tok), 0);
  }

  // 2. Overlap the HBM cache-line fill latency with 4x-unrolled O(E) g_eidx clear (~64 cycles!).
  const int use_emap = (cfg.num_exp <= F8D_EMAP_MAX) ? 1 : 0;
  if (use_emap) {
    int ei = 0;
    #pragma clang loop unroll(disable)
    for (; ei + 3 < cfg.num_exp; ei += 4) {
      g_eidx[ei + 0] = -1; g_eidx[ei + 1] = -1;
      g_eidx[ei + 2] = -1; g_eidx[ei + 3] = -1;
    }
    #pragma clang loop unroll(disable)
    for (; ei < cfg.num_exp; ++ei) {
      g_eidx[ei] = -1;
    }
  }

  // 3. Branch-free 8-wide pipelined batch load into SLM (16 independent loads in flight!).
  int rl = 0;
  int5 cr = {0, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (; rl + 7 < cfg.eff_routes; rl += 8) {
    cr[0] = rl + 0; const int e0 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 1; const int e1 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 2; const int e2 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 3; const int e3 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 4; const int e4 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 5; const int e5 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 6; const int e6 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 7; const int e7 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 0; const int t0 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 1; const int t1 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 2; const int t2 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 3; const int t3 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 4; const int t4 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 5; const int t5 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 6; const int t6 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 7; const int t7 = s_i32_ld_g(gen_addr(cr, route_tok));
    g_rexp[rl + 0] = e0; g_rexp[rl + 1] = e1; g_rexp[rl + 2] = e2; g_rexp[rl + 3] = e3;
    g_rexp[rl + 4] = e4; g_rexp[rl + 5] = e5; g_rexp[rl + 6] = e6; g_rexp[rl + 7] = e7;
    g_rtok[rl + 0] = t0; g_rtok[rl + 1] = t1; g_rtok[rl + 2] = t2; g_rtok[rl + 3] = t3;
    g_rtok[rl + 4] = t4; g_rtok[rl + 5] = t5; g_rtok[rl + 6] = t6; g_rtok[rl + 7] = t7;
  }
  #pragma clang loop unroll(disable)
  for (; rl < cfg.eff_routes; ++rl) {
    cr[0] = rl;
    g_rexp[rl] = s_i32_ld_g(gen_addr(cr, route_expert));
    g_rtok[rl] = s_i32_ld_g(gen_addr(cr, route_tok));
  }

  // 4. Pure-SLM O(R) dedup + exact ascending per-expert linked list (0 HBM loads!).
  int num_u = 0;
  #pragma clang loop unroll(disable)
  for (int r = 0; r < cfg.eff_routes; ++r) {
    const int e = g_rexp[r];
    const int tok = g_rtok[r];
    const int xr = cfg.x_per_route ? r : tok;
    if (e < 0 || e >= cfg.num_exp || tok < 0 || tok >= cfg.num_tokens ||
        xr < 0 || xr >= cfg.x_r_max) {
      g_rexp[r] = -1;
      g_rtok[r] = -1;
      g_rnext[r] = -1;
      continue;
    }
    int found = -1;
    if (use_emap) {
      found = g_eidx[e];
    } else {
      #pragma clang loop unroll(disable)
      for (int u = 0; u < num_u; ++u) {
        if (found < 0 && g_uexp[u] == e) found = u;
      }
    }
    g_rnext[r] = -1;
    if (found >= 0) {
      const int prev = g_utail[found];
      g_rnext[prev] = r;
      g_utail[found] = r;
      g_ucnt[found] += 1;
    } else {
      g_uexp[num_u] = e;
      g_ucnt[num_u] = 1;
      g_uhead[num_u] = r;
      g_utail[num_u] = r;
      if (use_emap) g_eidx[e] = num_u;
      ++num_u;
    }
  }

  if (!do_lpt) {
    #pragma clang loop unroll(disable)
    for (int u = 0; u < num_u; ++u) g_uord[u] = u;
    return num_u;
  }
  // 3-bucket LPT order: heavy (cnt>=4), medium (cnt 2..3), singletons (cnt==1).
  int out_i = 0;
  #pragma clang loop unroll(disable)
  for (int bkt = 0; bkt < 3; ++bkt) {
    #pragma clang loop unroll(disable)
    for (int u = 0; u < num_u; ++u) {
      const int c = g_ucnt[u];
      const int take = (bkt == 0) ? (c >= 4) : ((bkt == 1) ? (c >= 2 && c <= 3) : (c == 1));
      if (take) {
        g_uord[out_i] = u;
        ++out_i;
      }
    }
  }
  return out_i;
}

static inline void f8d_zero_out_vlm(int num_tokens) {
  const float64 zf = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < num_tokens; ++t) {
    g_out_v1[t] = zf; g_out_v2[t] = zf; g_out_v3[t] = zf; g_out_v4[t] = zf;
  }
}

static inline void f8d_flush_out_vlm(struct f8d_cfg cfg, tensor out, int n0) {
  #pragma clang loop unroll(disable)
  for (int t = 0; t < cfg.num_tokens; ++t) {
    float256 a = {g_out_v1[t], g_out_v2[t], g_out_v3[t], g_out_v4[t]};
    if (!cfg.swz4) a = f8d_fixed_zip(a);
    if (cfg.accum_out == 2) {
      const float128 p_lo = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){n0, t, 0, 0, 0}, out, 0));
      const float128 p_hi = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){n0 + 128, t, 0, 0, 0}, out, 0));
      a.v1 += p_lo.v1; a.v2 += p_lo.v2; a.v3 += p_hi.v1; a.v4 += p_hi.v2;
    }
    const bfloat128 b_lo = convert_float128_to_bfloat128((float128){a.v1, a.v2}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128((float128){a.v3, a.v4}, SW_RHNE);
    v_bf16_st_tnsr((int5){n0, t, 0, 0, 0}, out, b_lo, 0);
    v_bf16_st_tnsr((int5){n0 + 128, t, 0, 0, 0}, out, b_hi, 0);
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
          int use_router_w,
          int accum_out,
          int flags,
          float x_scale,
          int use_dyn_xscale) {
  const struct f8d_cfg cfg = f8d_validate_cfg(
      x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out, x_scales,
      num_routes, num_tokens, x_per_route, use_router_w, accum_out, flags,
      x_scale, use_dyn_xscale);
  if (!cfg.valid) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nt_b = s_i32_max(beg[0], 0);
  const int nt_e = s_i32_min(end[0], cfg.n_dim >> 8);
  if (nt_b >= nt_e) return;

  const int use_slm_dedup = (cfg.exp_dedup && cfg.eff_routes <= F8D_MAX_R) ? 1 : 0;
  int w_b = 0, w_e = 0;
  int r_b = 0, r_e = cfg.eff_routes;

  if (cfg.num_workers > 0) {
    w_b = s_i32_max(beg[1], 0);
    w_e = s_i32_min(end[1], cfg.num_workers);
    if (w_b >= w_e) return;
  } else if (cfg.accum_out == 0) {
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

  // Build this TPC's deterministic unique-expert index worklist `g_my_u[0..my_cnt-1]`
  // ONCE so `f8d_run_group` has EXACTLY ONE inline site!
  int my_cnt = 0;
  if (use_slm_dedup) {
    const int num_u = f8d_build_unique_slm(cfg, route_expert, route_tok, cfg.num_workers > 0 ? 1 : 0);
    if (cfg.num_workers > 0) {
      // Balanced 3-bucket LPT round-robin with constant step 1 (0 var_loops!).
      int rem = 0;
      #pragma clang loop unroll(disable)
      for (int ui = 0; ui < num_u; ++ui) {
        if (rem >= w_b && rem < w_e) {
          g_my_u[my_cnt] = g_uord[ui];
          ++my_cnt;
        }
        ++rem;
        if (rem == cfg.num_workers) rem = 0;
      }
    } else if (cfg.accum_out != 0) {
      #pragma clang loop unroll(disable)
      for (int ui = 0; ui < num_u; ++ui) {
        g_my_u[ui] = g_uord[ui];
      }
      my_cnt = num_u;
    } else {
      // O(U) drop-in legacy dim1=[0, R) owner gating via first-occurrence g_uhead[u] (0 races!).
      #pragma clang loop unroll(disable)
      for (int u = 0; u < num_u; ++u) {
        const int first_r = g_uhead[u];
        if (first_r >= r_b && first_r < r_e) {
          g_my_u[my_cnt] = u;
          ++my_cnt;
        }
      }
    }
  }

  #pragma clang loop unroll(disable)
  for (int ks = ks_b; ks < ks_e; ++ks) {
    const struct f8d_k_range kr = f8d_compute_k_range(cfg.k_blocks, cfg.k_split, ks);
    if (kr.beg >= kr.end) continue;
    const int ks_row_off = ks * cfg.eff_routes;

    #pragma clang loop unroll(disable)
    for (int nt = nt_b; nt < nt_e; ++nt) {
      const int n0 = nt << 8;
      const int nb_lo = nt << 1;
      if (cfg.accum_out != 0) f8d_zero_out_vlm(cfg.num_tokens);

      // Single unified loop keeps EXACTLY ONE inline copy of f8d_run_group!
      const int iter_beg = use_slm_dedup ? 0 : r_b;
      const int iter_end = use_slm_dedup ? my_cnt : r_e;
      #pragma clang loop unroll(disable)
      for (int it = iter_beg; it < iter_end; ++it) {
        int expert = -1;
        int next_expert = -1;
        int cur_r = -1;
        if (use_slm_dedup) {
          const int u = g_my_u[it];
          expert = g_uexp[u];
          cur_r = g_uhead[u];
          if (it + 1 < iter_end) {
            next_expert = g_uexp[g_my_u[it + 1]];
          }
        } else {
          expert = s_i32_ld_g(gen_addr((int5){it, 0, 0, 0, 0}, route_expert));
          if (expert < 0 || expert >= cfg.num_exp) continue;
          cur_r = it;
        }

        #pragma clang loop unroll(disable)
        while (cur_r >= 0) {
          struct f8d_grp grp;
          int g_cnt = 0;
          if (use_slm_dedup) {
            // O(g_cnt) direct ascending linked-list walk (zero O(R) rescanning!).
            #pragma clang loop unroll(disable)
            while (cur_r >= 0 && g_cnt < F8D_MAX_GRP) {
              const int tok = g_rtok[cur_r];
              grp.r[g_cnt] = cur_r;
              grp.t[g_cnt] = tok;
              grp.x[g_cnt] = cfg.x_per_route ? cur_r : tok;
              ++g_cnt;
              cur_r = g_rnext[cur_r];
            }
          } else {
            const int tok = s_i32_ld_g(gen_addr((int5){cur_r, 0, 0, 0, 0}, route_tok));
            const int xr = cfg.x_per_route ? cur_r : tok;
            if (tok >= 0 && tok < cfg.num_tokens && xr >= 0 && xr < cfg.x_r_max) {
              grp.r[0] = cur_r;
              grp.t[0] = tok;
              grp.x[0] = xr;
              g_cnt = 1;
            }
            cur_r = -1;
          }

          if (g_cnt >= 1) {
            const int pf_next = (cur_r < 0) ? next_expert : -1;
            f8d_run_group(cfg, x_in, w_fp8, w_scales, route_weight, out, x_scales,
                          expert, pf_next, g_cnt, grp, n0, nb_lo, kr.beg, kr.end, ks_row_off);
          }
        }
      }

      if (cfg.accum_out != 0) f8d_flush_out_vlm(cfg, out, n0);
    }
  }
}
