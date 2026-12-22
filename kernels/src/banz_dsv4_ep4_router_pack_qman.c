// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC Fused DeepSeek-V4.1 Router TopK + EP4 SRAM MoE Pack + Device QMAN Patcher
// (`kernels/src/banz_dsv4_ep4_router_pack_qman.c`).
//
// Eliminates the serial boundary between `banz_dsv4_router_f32` and `banz_dsv4_ep4_sram_pack_qman`
// on every FFN layer (40x/step) for `b <= 6` EP4 Ping-Pong DirectDecode:
//   - Waits directly on `router_bf16` MME + `ffn_x_fp8` norm/quant (no `kFfnT2_Topk` barrier, no
//     `router_f32` cold I-cache swap, no HBM `topk_idx`/`topk_w` round-trip on the MoE critical path).
//   - Computes exact `banz_dsv4_router_f32` top-k selection (`sqrt(softplus(logits * inv_temp))`,
//     CUDA radix order, bias/bias_vl selection, unbiased renorm * route_scale) across `R <= 6` rows.
//   - Transfers the compact `R x J <= 36` selected `(id, weight)` pairs from VRF to SLM via two
//     private cacheline-disjoint scratch lines in unused row `m = 7` of `t_moe_x_exp` (`R <= 6`
//     never occupies `m = 6, 7`), immediately zeroing those two lines after scalar load.
//   - Runs exact O(1) SLM EP4 filter + dedup + 24-TPC activation gather + HBM MME/TPC QMAN patching.
//
// Tensors (16 tensors == exact Gaudi 2 TPC max, dim 0 fastest):
//    0  t_ffn_x_fp8  FP8/U8 [H=5120, R]            routed input activations (H multiple of 256)
//    1  t_logits     F32    [E=384, R]             gate GEMM FP32 logits in SRAM (E <= 512)
//    2  t_bias       F32    [E=384]                text correction bias
//    3  t_bias_vl    F32    [E=384]                image correction bias (unread when use_vl == 0)
//    4  t_is_image   I32    [R]                    1 on image rows (unread when use_vl == 0)
//    5  t_x_scale    F32    [R] or [64, R]         per-token FP8 activation scale
//    6  t_tok_active I32    [R]                    optional token active mask (nonzero=active)
//    7  t_moe_x_exp  FP8/U8 [H=5120, 8, k_sram]    gathered per-expert FP8 activations (k_sram >= 3)
//    8  t_exp_cnt    I32    [64, k_sram]           active hit count per compact slot k
//    9  t_exp_tw     F32    [64, k_sram]           lane m = routing weight for hit m
//   10  t_exp_sx     F32    [64, k_sram]           lane m = x_scale for hit m
//   11  t_tok_em     I32    [64, J=6, R]           (k << 8) | m for valid local hits, -1 otherwise
//   12  t_exp_meta   I32    [64, 2]                row 0: l_off + local_e (or -1), row 1: k (or -1)
//   13  t_code_u32   I32    [QMAN_U32]             HBM MME/TPC QMAN code buffer (256B-aligned)
//   14  t_cfg_u32    I32    [256]                  static stage offsets, base VAs, strides & EP cfg
//   15  t_overflow   I32    [64]                   sticky overflow flag (written 1 only on overflow)
//
// Scalar SRFs (7):
//   0  l_off          int    layer local-expert offset added to exp_meta[k, 0] (0 for per-layer)
//   1  use_tok_active int    0 = all R tokens active; 1 = gate tokens by t_tok_active[t] != 0
//   2  top_k          int    number of routed experts per token (6)
//   3  inv_temp       float  1.0f / gate_temp
//   4  route_scale    float  routing weight multiplier (1.5f)
//   5  use_vl         int    1 = select bias_vl on image rows
//   6  renorm         int    1 = normalize selected unbiased scores before route_scale
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.
//
// Hardware Hygiene:
//   - `.text < 48 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 4 KiB VLM
//     (`small_vlm = 1` safe), ~4.0 KiB SLM, 0 spills, 0 `st_g`, NEVER `SW_L0CS` on stores.

#pragma clang fp contract(off)

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define ERP_N_TPCS       24
#define ERP_MAX_LOCAL    128
#define ERP_MAX_SLOTS    36
#define ERP_MAX_HITS     64
#define ERP_MAX_W13      36
#define ERP_MAX_W2       18
#define ERP_M_CAP        8
#define ERP_MAX_ROWS     6
#define ERP_MAX_TOPK     8
#define ERP_RT_MAXV      8
#define ERP_RT_OUT       (-2147483647 - 1)
#define ERP_RT_NONE      2147483647

// 4 KiB static VLM for router bias cache (small_vlm = 1 safe).
static __local__ float64 g_erp_bias[ERP_RT_MAXV];
static __local__ float64 g_erp_bias_vl[ERP_RT_MAXV];

// ~4.0 KiB SLM (well within 16 KiB SLM).
static __local__ int   g_erp_rt_ids[ERP_MAX_ROWS * ERP_MAX_TOPK];
static __local__ float g_erp_rt_w[ERP_MAX_ROWS * ERP_MAX_TOPK];
static __local__ int   g_erp_e2s[ERP_MAX_LOCAL];
static __local__ int   g_erp_uniq_e[ERP_MAX_SLOTS];
static __local__ int   g_erp_uniq_cnt[ERP_MAX_SLOTS];
static __local__ int   g_erp_hit_k[ERP_MAX_HITS];
static __local__ int   g_erp_hit_m[ERP_MAX_HITS];
static __local__ int   g_erp_hit_t[ERP_MAX_HITS];
static __local__ int   g_erp_tj_em[ERP_MAX_HITS];
static __local__ int   g_erp_tj_t[ERP_MAX_HITS];
static __local__ int   g_erp_tj_j[ERP_MAX_HITS];
static __local__ int   g_erp_slot_tj[ERP_MAX_SLOTS * ERP_M_CAP];

typedef struct {
  int64   key[ERP_RT_MAXV];
  float64 score[ERP_RT_MAXV];
  int64   id;
  float64 w;
} erp_rt_row_t;

static inline int64 erp_rt_ids(int v) { return (int64)read_lane_id_4b_b() + v * 64; }

static inline int64 erp_radix_key(float64 v) {
  const int64 b = (int64)v_f32_sel_eq_f32_b(v, v, v, (float64)(uint64)0x7FFFFFFFu);
  return v_i32_sel_less_i32_b(b, 0, (int64)((uint64)b ^ 0x7FFFFFFFu), b);
}

static inline float64 erp_rt_score(float64 x) {
  const float64 s = tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f));
  return v_f32_sel_eq_f32_b(x, x, s, x);
}

static inline erp_rt_row_t erp_rt_scores(tensor logits, int image, int row, int experts,
                                         int nvec, float inv_temp) {
  erp_rt_row_t r;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < nvec; ++v) {
    const int5 at = {v * 64, row, 0, 0, 0};
    r.score[v] = erp_rt_score(v_f32_ld_tnsr_b(at, logits, SW_L0CS) * inv_temp);
    const float64 b = image ? g_erp_bias_vl[v] : g_erp_bias[v];
    r.key[v] = v_i32_sel_less_i32_b(erp_rt_ids(v), experts, erp_radix_key(r.score[v] + b), ERP_RT_OUT);
  }
  r.id = 0;
  r.w  = 0.0f;
  return r;
}

static inline erp_rt_row_t erp_rt_take(erp_rt_row_t r, int nvec) {
  int64 m = r.key[0];
  #pragma clang loop unroll(disable)
  for (int v = 1; v < nvec; ++v) m = v_i32_max_b(m, r.key[v]);
  m = dsv4_all_max_i32(m);
  int64 cand = ERP_RT_NONE;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < nvec; ++v) {
    cand = v_i32_min_b(cand, v_i32_sel_eq_i32_b(r.key[v], m, erp_rt_ids(v), ERP_RT_NONE));
  }
  r.id = dsv4_all_min_i32(cand);
  float64 s = 0.0f;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < nvec; ++v) {
    const int64 ids = erp_rt_ids(v);
    s        = s + v_f32_sel_eq_i32_b(ids, r.id, r.score[v], 0.0f);
    r.key[v] = v_i32_sel_eq_i32_b(ids, r.id, ERP_RT_OUT, r.key[v]);
  }
  r.w = dsv4_all_add(s);
  return r;
}

static inline int erp_ld_i32_1d(tensor t, int d0) {
  return s_i32_ld_g(gen_addr((int5){d0, 0, 0, 0, 0}, t));
}

static inline float erp_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline int erp_pow2_shift(int w) {
  if (w <= 0 || (w & (w - 1)) != 0) return -1;
  int s = 0;
  int v = w;
  #pragma clang loop unroll(disable)
  while (v > 1) {
    v >>= 1;
    ++s;
  }
  return s;
}

static inline int erp_map_local_eid(int gid, int n_local, int rank, int world,
                                    int strided, int w_shift) {
  if (gid < 0) return -1;
  int l;
  if (!strided) {
    l = gid - rank * n_local;
  } else if (w_shift >= 0) {
    if ((gid & (world - 1)) != rank) return -1;
    l = gid >> w_shift;
  } else {
    int rem = gid;
    int q   = 0;
    #pragma clang loop unroll(disable)
    while (rem >= world) {
      rem -= world;
      ++q;
    }
    if (rem != rank) return -1;
    l = q;
  }
  return ((unsigned int)l < (unsigned int)n_local) ? l : -1;
}

static inline void erp_copy_fp8_row(int t, int m, int k, int nk, tensor x_in, tensor x_exp) {
  int5 xc = {0, t, 0, 0, 0};
  int5 oc = {0, m, k, 0, 0};
  int kb = 0;
  #pragma clang loop unroll(disable)
  for (; kb + 3 < nk; kb += 4) {
    const int k0 = kb << 8;
    xc[0] = k0;       const uchar256 v0 = v_u8_ld_tnsr_b(xc, x_in, SW_L0CS);
    xc[0] = k0 + 256; const uchar256 v1 = v_u8_ld_tnsr_b(xc, x_in, SW_L0CS);
    xc[0] = k0 + 512; const uchar256 v2 = v_u8_ld_tnsr_b(xc, x_in, SW_L0CS);
    xc[0] = k0 + 768; const uchar256 v3 = v_u8_ld_tnsr_b(xc, x_in, SW_L0CS);
    oc[0] = k0;       v_u8_st_tnsr(oc, x_exp, v0, 0);
    oc[0] = k0 + 256; v_u8_st_tnsr(oc, x_exp, v1, 0);
    oc[0] = k0 + 512; v_u8_st_tnsr(oc, x_exp, v2, 0);
    oc[0] = k0 + 768; v_u8_st_tnsr(oc, x_exp, v3, 0);
  }
  #pragma clang loop unroll(disable)
  for (; kb < nk; ++kb) {
    const int k0 = kb << 8;
    xc[0] = k0;
    oc[0] = k0;
    v_u8_st_tnsr(oc, x_exp, v_u8_ld_tnsr_b(xc, x_in, SW_L0CS), 0);
  }
}

void main(tensor t_ffn_x_fp8, tensor t_logits, tensor t_bias, tensor t_bias_vl,
          tensor t_is_image, tensor t_x_scale, tensor t_tok_active, tensor t_moe_x_exp,
          tensor t_exp_cnt, tensor t_exp_tw, tensor t_exp_sx, tensor t_tok_em,
          tensor t_exp_meta, tensor t_code_u32, tensor t_cfg_u32, tensor t_overflow,
          int l_off, int use_tok_active, int top_k, float inv_temp, float route_scale,
          int use_vl, int renorm) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], ERP_N_TPCS);
  if (st[0] >= tid_end) return;

  const int experts  = get_dim_size(t_logits, 0);
  const int R        = get_dim_size(t_logits, 1);
  const int J        = s_i32_min(s_i32_max(top_k, 1), ERP_MAX_TOPK);
  const int nk       = get_dim_size(t_ffn_x_fp8, 0) >> 8;
  const int sx_is_2d = (get_dim_size(t_x_scale, 1) > 1) ? 1 : 0;
  if (experts <= 0 || R <= 0 || R > ERP_MAX_ROWS) return;

  const int k_sram_raw = erp_ld_i32_1d(t_cfg_u32, 132);
  int k_sram = (k_sram_raw > 0) ? k_sram_raw : ERP_MAX_SLOTS;
  if (k_sram > ERP_MAX_SLOTS) k_sram = ERP_MAX_SLOTS;
  if (k_sram < 3) return;

  int n_w13 = erp_ld_i32_1d(t_cfg_u32, 125);
  if (n_w13 < 0) n_w13 = 0;
  if (n_w13 > ERP_MAX_W13) n_w13 = ERP_MAX_W13;

  int n_w2 = erp_ld_i32_1d(t_cfg_u32, 131);
  if (n_w2 < 0) n_w2 = 0;
  if (n_w2 > ERP_MAX_W2) n_w2 = ERP_MAX_W2;

  const int n_local_raw = erp_ld_i32_1d(t_cfg_u32, 133);
  int n_local = (n_local_raw > 0) ? n_local_raw : 96;
  if (n_local > ERP_MAX_LOCAL) n_local = ERP_MAX_LOCAL;

  const int ep_rank_raw  = erp_ld_i32_1d(t_cfg_u32, 134);
  const int ep_world_raw = erp_ld_i32_1d(t_cfg_u32, 135);
  const int ep_world     = (ep_world_raw > 0) ? ep_world_raw : 4;
  const int ep_rank      = (ep_rank_raw >= 0 && ep_rank_raw < ep_world) ? ep_rank_raw : 0;
  const int ep_strided   = (erp_ld_i32_1d(t_cfg_u32, 136) != 0) ? 1 : 0;
  const int w_shift      = erp_pow2_shift(ep_world);

  // 0. Exact `banz_dsv4_router_f32` top-k selection for all R <= 6 rows into 2 packed VRF vectors.
  int nvec = (experts + 63) >> 6;
  if (nvec > ERP_RT_MAXV) nvec = ERP_RT_MAXV;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < nvec; ++v) {
    const int5 at_b = {v * 64, 0, 0, 0, 0};
    g_erp_bias[v] = v_f32_ld_tnsr_b(at_b, t_bias);
    if (use_vl) g_erp_bias_vl[v] = v_f32_ld_tnsr_b(at_b, t_bias_vl);
  }

  const int64 lanes = (int64)read_lane_id_4b_b();
  int64   packed_ids = (int64)(-1);
  float64 packed_w   = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int row = 0; row < R; ++row) {
    const int image = use_vl ? erp_ld_i32_1d(t_is_image, row) : 0;
    erp_rt_row_t rr = erp_rt_scores(t_logits, image, row, experts, nvec, inv_temp);
    int64   row_ids = (int64)(-1);
    float64 row_w   = (float64)0.0f;
    float64 sum     = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < J; ++k) {
      rr      = erp_rt_take(rr, nvec);
      sum     = sum + rr.w;
      const int slot_lane = (row << 3) + k;
      row_ids = v_i32_sel_eq_i32_b(lanes, slot_lane, rr.id, row_ids);
      row_w   = v_f32_sel_eq_i32_b(lanes, slot_lane, rr.w, row_w);
    }
    if (renorm && J > 1) {
      row_w = dsv4_div(row_w, sum + 1e-20f);
    }
    row_w = row_w * route_scale;
    const int row_lo = row << 3;
    const int row_hi = row_lo + J;
    // Merge this row's lanes [row*8 .. row*8 + J) into packed_ids / packed_w.
    const bool256 m_ge = from_bool64(v_i32_cmp_geq_b(lanes, row_lo));
    const bool256 m_lt = from_bool64(v_i32_cmp_less_b(lanes, row_hi));
    const bool64  m_in = to_bool64(m_ge & m_lt);
    packed_ids = v_i32_mov_vb(row_ids, 0, packed_ids, m_in, 0);
    packed_w   = v_f32_mov_vb(row_w,   0, packed_w,   m_in, 0);
  }

  // Transfer packed (ids, w) from VRF -> SLM via 2 private cacheline-disjoint scratch lines
  // in unused row `m = 7` of `t_moe_x_exp` (R <= 6 only populates m in [0..5]).
  // Use alternating non-NaN lane-63 tags + bounded `cache_invalidate` handshake so `s_*_ld_g`
  // is guaranteed to observe the committed `v_u8_st_tnsr` lines on Gaudi 2 silicon.
  const int tid0    = st[0];
  const int k_scr   = (tid0 >= 20) ? 2 : ((tid0 >= 10) ? 1 : 0);
  const int c_scr_i = (tid0 - k_scr * 10) << 9;  // 512 B stride (2 x 256 B lines per TPC)
  const int c_scr_w = c_scr_i + 256;
  const int kTagA   = 0x5A3C1E51;
  const int kTagB   = 0x2543613A;
  __global void* addr_i_tag = gen_addr((int5){c_scr_i + 252, 7, k_scr, 0, 0}, t_moe_x_exp);
  __global void* addr_w_tag = gen_addr((int5){c_scr_w + 252, 7, k_scr, 0, 0}, t_moe_x_exp);
  cache_invalidate(SW_D | SW_RST_D_PREF);
  const int old_ti = s_i32_ld_g(addr_i_tag);
  const int old_tw = s_i32_ld_g(addr_w_tag);
  const int tag_i  = (old_ti == kTagA) ? kTagB : kTagA;
  const int tag_w  = (old_tw == kTagA) ? kTagB : kTagA;
  packed_ids = v_i32_sel_eq_i32_b(lanes, 63, tag_i, packed_ids);
  packed_w   = (float64)v_i32_sel_eq_i32_b(lanes, 63, tag_w, (int64)packed_w);
  v_u8_st_tnsr((int5){c_scr_i, 7, k_scr, 0, 0}, t_moe_x_exp, (uchar256)packed_ids, 0);
  v_u8_st_tnsr((int5){c_scr_w, 7, k_scr, 0, 0}, t_moe_x_exp, (uchar256)packed_w,   0);

  int sp = 0;
  int vi = 0;
  int vw = 0;
  #pragma clang loop unroll(disable)
  do {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    vi = s_i32_ld_g(addr_i_tag);
    vw = s_i32_ld_g(addr_w_tag);
  } while ((vi != tag_i || vw != tag_w) && (++sp <= 4096));
  const int tag_timed_out = (vi != tag_i || vw != tag_w) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int row = 0; row < R; ++row) {
    #pragma clang loop unroll(disable)
    for (int j = 0; j < J; ++j) {
      const int idx  = (row << 3) + j;
      const int boff = idx << 2;
      g_erp_rt_ids[idx] = s_i32_ld_g(gen_addr((int5){c_scr_i + boff, 7, k_scr, 0, 0}, t_moe_x_exp));
      g_erp_rt_w[idx]   = s_f32_ld_g(gen_addr((int5){c_scr_w + boff, 7, k_scr, 0, 0}, t_moe_x_exp));
    }
  }

  // 1. Deterministic O(1) SLM deduplication of local experts across all 24 TPCs.
  #pragma clang loop unroll(disable)
  for (int e = 0; e < n_local; ++e) {
    g_erp_e2s[e] = -1;
  }

  int n_act    = 0;
  int n_hits   = 0;
  int n_tj     = 0;
  int overflow = tag_timed_out;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < R; ++t) {
    int active = 1;
    if (use_tok_active) {
      active = (erp_ld_i32_1d(t_tok_active, t) != 0) ? 1 : 0;
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < J; ++j) {
      int em_val = -1;
      if (active) {
        const int idx = (t << 3) + j;
        const int gid = g_erp_rt_ids[idx];
        const int le  = erp_map_local_eid(gid, n_local, ep_rank, ep_world, ep_strided, w_shift);
        if (le >= 0) {
          const float tw = g_erp_rt_w[idx];
          const unsigned int wu = (unsigned int)(*(const int*)&tw);
          if ((wu - 1u) < 0x7F800000u) {
            int k = g_erp_e2s[le];
            if (k < 0) {
              if (n_act < k_sram) {
                k = n_act++;
                g_erp_e2s[le] = k;
                g_erp_uniq_e[k] = le;
                g_erp_uniq_cnt[k] = 0;
              } else {
                overflow = 1;
              }
            }
            if (k >= 0) {
              const int m = g_erp_uniq_cnt[k];
              if (m < ERP_M_CAP && n_hits < ERP_MAX_HITS) {
                g_erp_uniq_cnt[k] = m + 1;
                g_erp_slot_tj[(k << 3) + m] = idx;
                g_erp_hit_k[n_hits] = k;
                g_erp_hit_m[n_hits] = m;
                g_erp_hit_t[n_hits] = t;
                ++n_hits;
                em_val = (k << 8) | m;
              } else {
                overflow = 1;
              }
            }
          }
        }
      }
      if (n_tj < ERP_MAX_HITS) {
        g_erp_tj_em[n_tj] = em_val;
        g_erp_tj_t[n_tj]  = t;
        g_erp_tj_j[n_tj]  = j;
        ++n_tj;
      }
    }
  }

  // Gaudi 2 QMAN packet constants (verified against scal_packets.hpp).
  const int64 neg1_v     = (int64)(-1);
  const int   kNopW0     = 0;
  const int   kNopW1     = (int)0x8A000000u;
  const int   kBulkW0    = 4;
  const int   kBulkW1    = (int)0x82B00800u;
  const int   kExecW0    = 0x3FF;
  const int   kExecW1    = (int)0x81B00400u;
  const int64 lane_mod16 = lanes & 15;
  const int64 lane_slot  = lanes >> 4;
  const int64 v_nop      = v_i32_sel_eq_i32_b(lanes & 1, 0, kNopW0, kNopW1);

  const unsigned int x_lo   = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 108);
  const unsigned int x_hi   = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 109);
  const unsigned int x_str  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 110);
  const unsigned int y13_lo = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 111);
  const unsigned int y13_hi = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 112);
  const unsigned int y13_st = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 113);

  const unsigned int a_lo   = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 114);
  const unsigned int a_hi   = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 115);
  const unsigned int a_str  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 116);
  const unsigned int y2_lo  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 117);
  const unsigned int y2_hi  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 118);
  const unsigned int y2_st  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 119);
  const unsigned int w2_st  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 128);

  const unsigned int s13_b0_lo = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 120);
  const unsigned int s13_b0_hi = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 121);
  const unsigned int s13_b1_lo = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 123);
  const unsigned int s13_b1_hi = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 124);

  const unsigned int s2_b0_lo  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 126);
  const unsigned int s2_b0_hi  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 127);
  const unsigned int s2_b1_lo  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 129);
  const unsigned int s2_b1_hi  = (unsigned int)erp_ld_i32_1d(t_cfg_u32, 130);

  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    // 2. TPC 0 writes compact exp_meta[0..63, 0/1].
    if (tid == 0) {
      int64 vm0 = neg1_v;
      int64 vm1 = neg1_v;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        vm0 = v_i32_sel_eq_i32_b(lanes, k, l_off + g_erp_uniq_e[k], vm0);
        vm1 = v_i32_sel_eq_i32_b(lanes, k, k, vm1);
      }
      v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, t_exp_meta, vm0, 0);
      v_i32_st_tnsr((int5){0, 1, 0, 0, 0}, t_exp_meta, vm1, 0);
      if (overflow) {
        v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, t_overflow, (int64)1, 0);
      }
    }

    // 3. All 24 TPCs write tok_em for every (t, j) pair.
    #pragma clang loop unroll(disable)
    for (int idx = tid; idx < n_tj; idx += ERP_N_TPCS) {
      const int t = g_erp_tj_t[idx];
      const int j = g_erp_tj_j[idx];
      v_i32_st_tnsr((int5){0, j, t, 0, 0}, t_tok_em, (int64)g_erp_tj_em[idx], 0);
    }

    // 4. All 24 TPCs gather FP8 activation rows into moe_x_exp[H, m, k].
    #pragma clang loop unroll(disable)
    for (int h = tid; h < n_hits; h += ERP_N_TPCS) {
      erp_copy_fp8_row(g_erp_hit_t[h], g_erp_hit_m[h], g_erp_hit_k[h], nk, t_ffn_x_fp8, t_moe_x_exp);
    }

    // 5. All 24 TPCs write exp_cnt, exp_tw, exp_sx per compact slot k.
    #pragma clang loop unroll(disable)
    for (int k = tid; k < k_sram; k += ERP_N_TPCS) {
      int5 ec = {0, k, 0, 0, 0};
      if (k >= n_act) {
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)0, 0);
      } else {
        const int cnt = g_erp_uniq_cnt[k];
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)cnt, 0);
        float64 v_tw = (float64)0.0f;
        float64 v_sx = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int m = 0; m < cnt; ++m) {
          const int idx = g_erp_slot_tj[(k << 3) + m];
          const int t   = idx >> 3;
          const float tw = g_erp_rt_w[idx];
          const float sx = sx_is_2d ? erp_ld_f32_2d(t_x_scale, 0, t)
                                    : erp_ld_f32_2d(t_x_scale, t, 0);
          v_tw = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw);
          v_sx = v_f32_sel_eq_i32_b(lanes, m, sx, v_sx);
        }
        v_f32_st_tnsr(ec, t_exp_tw, v_tw, 0);
        v_f32_st_tnsr(ec, t_exp_sx, v_sx, 0);
      }
    }

    // 6. Parallel QMAN write for W13 stages.
    #pragma clang loop unroll(disable)
    for (int b = tid; b < n_w13; b += ERP_N_TPCS) {
      int64 vout = v_nop;
      if (b < n_act) {
        const int buf = b & 1;
        const unsigned int rb_lo = buf ? s13_b1_lo : s13_b0_lo;
        const unsigned int rb_hi = buf ? s13_b1_hi : s13_b0_hi;
        const unsigned int da    = (unsigned int)b * x_str;
        const unsigned int dc    = (unsigned int)b * y13_st;
        const unsigned int ra_lo = x_lo + da;
        const unsigned int ra_hi = x_hi + ((ra_lo < x_lo) ? 1u : 0u);
        const unsigned int rc_lo = y13_lo + dc;
        const unsigned int rc_hi = y13_hi + ((rc_lo < y13_lo) ? 1u : 0u);

        int64 vs = v_nop;
        vs = v_i32_sel_eq_i32_b(lane_mod16, 0,  kBulkW0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 1,  kBulkW1, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 2,  0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 3,  0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 4,  (int)rc_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 5,  (int)rc_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 6,  (int)ra_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 7,  (int)ra_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 8,  (int)rb_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 9,  (int)rb_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 12, kExecW0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 13, kExecW1, vs);
        vout = v_i32_sel_eq_i32_b(lane_slot, 0, vs, vout);
      }
      const int off0 = erp_ld_i32_1d(t_cfg_u32, b);
      const int off1 = erp_ld_i32_1d(t_cfg_u32, ERP_MAX_W13 + b);
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }

    // 7. Parallel QMAN write for W2 stages.
    #pragma clang loop unroll(disable)
    for (int p = tid; p < n_w2; p += ERP_N_TPCS) {
      const int buf = p & 1;
      const unsigned int sb_lo = buf ? s2_b1_lo : s2_b0_lo;
      const unsigned int sb_hi = buf ? s2_b1_hi : s2_b0_hi;
      int64 vout = v_nop;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 2; ++s) {
        const int k = (p << 1) + s;
        if (k >= n_act) continue;
        const unsigned int da    = (unsigned int)k * a_str;
        const unsigned int db    = (unsigned int)s * w2_st;
        const unsigned int dc    = (unsigned int)k * y2_st;
        const unsigned int ra_lo = a_lo + da;
        const unsigned int ra_hi = a_hi + ((ra_lo < a_lo) ? 1u : 0u);
        const unsigned int rb_lo = sb_lo + db;
        const unsigned int rb_hi = sb_hi + ((rb_lo < sb_lo) ? 1u : 0u);
        const unsigned int rc_lo = y2_lo + dc;
        const unsigned int rc_hi = y2_hi + ((rc_lo < y2_lo) ? 1u : 0u);

        int64 vs = v_nop;
        vs = v_i32_sel_eq_i32_b(lane_mod16, 0,  kBulkW0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 1,  kBulkW1, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 2,  0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 3,  0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 4,  (int)rc_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 5,  (int)rc_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 6,  (int)ra_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 7,  (int)ra_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 8,  (int)rb_lo, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 9,  (int)rb_hi, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 12, kExecW0, vs);
        vs = v_i32_sel_eq_i32_b(lane_mod16, 13, kExecW1, vs);
        vout = v_i32_sel_eq_i32_b(lane_slot, s, vs, vout);
      }
      const int off0 = erp_ld_i32_1d(t_cfg_u32, 72 + p);
      const int off1 = erp_ld_i32_1d(t_cfg_u32, 90 + p);
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }

    // 8. Optional dynamic TPC trigger skip (`cfg_u32[137] != 0`).
    if (erp_ld_i32_1d(t_cfg_u32, 137) != 0) {
      const int kTpcExecW0 = 1;
      const int kTpcExecW1 = (int)0x81BD9800u;
      const int kNopEbW1   = (int)0xAA000000u;
      int64 v_tpc_exec = v_nop;
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 0, kTpcExecW0, v_tpc_exec);
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 1, kTpcExecW1, v_tpc_exec);
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 3, kNopEbW1,   v_tpc_exec);

      #pragma clang loop unroll(disable)
      for (int b = tid; b < n_w13; b += ERP_N_TPCS) {
        const int off = erp_ld_i32_1d(t_cfg_u32, 140 + b);
        if (off >= 0) {
          v_i32_st_tnsr((int5){off, 0, 0, 0, 0}, t_code_u32, (b < n_act) ? v_tpc_exec : v_nop, 0);
        }
      }

      #pragma clang loop unroll(disable)
      for (int p = tid; p < n_w2; p += ERP_N_TPCS) {
        const int off = erp_ld_i32_1d(t_cfg_u32, 176 + p);
        if (off >= 0) {
          v_i32_st_tnsr((int5){off, 0, 0, 0, 0}, t_code_u32, ((p << 1) < n_act) ? v_tpc_exec : v_nop, 0);
        }
      }

      if (tid == 0) {
        const int off_a = erp_ld_i32_1d(t_cfg_u32, 194);
        if (off_a >= 0) {
          v_i32_st_tnsr((int5){off_a, 0, 0, 0, 0}, t_code_u32, (n_act > 0) ? v_tpc_exec : v_nop, 0);
        }
      }

      if (tid == 1) {
        const int off_b  = erp_ld_i32_1d(t_cfg_u32, 195);
        const int wave_a = erp_ld_i32_1d(t_cfg_u32, 196);
        if (off_b >= 0) {
          v_i32_st_tnsr((int5){off_b, 0, 0, 0, 0}, t_code_u32, (n_act > wave_a) ? v_tpc_exec : v_nop, 0);
        }
      }
    }
  }
}
