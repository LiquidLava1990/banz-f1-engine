// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC DeepSeek V4.1 EP4 SRAM MoE Pack + Gather + Device QMAN Patcher
// (`banz_dsv4_ep4_sram_pack_qman.c`).
//
// Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill (< 24 KiB .text,
// ~3.4 KiB SLM, 0 B static VLM -> small_vlm = 1 safe):
//   - Filters global routed top-k indices `topk_idx[6, R]` (R <= 6, global ids 0..383) to this
//     rank's `n_local = 96` local experts via either:
//       * `ep_mode == 1` (strided EP4, live pack default): `gid % world == rank`, `local_e = gid / world`
//       * `ep_mode == 0` (contiguous EP4): `gid in [rank*n_local, (rank+1)*n_local)`, `local_e = gid - rank*n_local`
//     Also skips picks with `topk_w <= 0.0f` or NaN (matching `banz_dsv4_dec_route_rmw_i32.c`).
//   - O(1) SLM deduplication into compact active slots `k in [0, n_act)` with configurable cap
//     `k_sram` (even value in [8..36] passed via `cfg_u32[132]`; default 18, max 36).
//   - Fail-closed sticky overflow latch: whenever any valid local hit cannot fit (`n_act >= k_sram`
//     for a new local expert, or `m >= 8`), TPC 0 latches `t_overflow[0..63] = 1` (NEVER writes 0
//     inside a layer, so any overflowing layer across 0..39 stays latched for end-of-step check).
//   - All 24 TPCs cooperatively gather `ffn_x_fp8[5120, R]` into `moe_x_exp[5120, 8, k_sram]`,
//     write `exp_cnt`, `exp_tw`, `exp_sx`, `tok_em` (remote/inactive/overflow entries = -1),
//     and `exp_meta` (row 0 = `l_off + local_e` or -1, row 1 = `k` or -1).
//   - All 24 TPCs cooperatively patch HBM `code_u32` MME QMAN execute regions for both MME0 and MME1:
//       * W13 stages: `n_w13` stages (`k_sram`, 1 expert/bank = 22.50 MiB), 1x 256B store/engine
//         (slot 0 active/NOP, slots 1..3 always NOP)
//       * W2  stages: `n_w2`  stages (`k_sram / 2`, 2 experts/bank = 22.50 MiB), 1x 256B store/engine
//         (slots 0..1 active/NOP, slots 2..3 always NOP)
//     Active slot (`k < n_act`):
//       WREG_BULK(0xB008, 4 QW: Cout1=0, Cout0=rc, A=ra, B=rb) + NOP + WREG32(0xB004, 0x3FF) + NOP
//     Inactive slot (`k >= n_act`):
//       8 x PACKET_NOP (0 MME execution on unused stages; when `n_act == 0`, 0 MMEs execute!).
//   - All HBM stores are strictly 256B-aligned and cacheline-disjoint across all 24 TPCs.
//
// Tensor Bindings (14 tensors <= 16 TPC limit, dim 0 fastest):
//    0  t_ffn_x_fp8  FP8/U8 [H=5120, R]             routed input activations (H multiple of 256)
//    1  t_topk_idx   I32    [J=6, R]                global expert ids in [0..383] or < 0 if inactive
//    2  t_topk_w     F32    [J=6, R]                routing weights
//    3  t_x_scale    F32    [R] or [64, R]          per-token FP8 activation scale
//    4  t_tok_active I32    [R]                     optional token active mask (nonzero=active)
//    5  t_moe_x_exp  FP8/U8 [H=5120, 8, k_sram]     gathered per-expert FP8 activations
//    6  t_exp_cnt    I32    [64, k_sram]            active hit count per compact slot k
//    7  t_exp_tw     F32    [64, k_sram]            lane m = routing weight for hit m (dim0 >= 64)
//    8  t_exp_sx     F32    [64, k_sram]            lane m = x_scale for hit m (dim0 >= 64)
//    9  t_tok_em     I32    [64, J=6, R]            (k << 8) | m for valid local hits, -1 otherwise
//   10  t_exp_meta   I32    [64, 2]                 row 0: l_off + local_e (or -1), row 1: k (or -1)
//   11  t_code_u32   I32    [QMAN_U32]              HBM MME QMAN code buffer (256B-aligned stages)
//   12  t_cfg_u32    I32    [256]                   static stage u32 offsets, base VAs, strides & EP cfg
//   13  t_overflow   I32    [64]                    sticky overflow flag (256B; written 1 only on overflow)
//
// Scalar SRFs (2):
//   SRF 0 (l_off):          int  layer local-expert offset added to exp_meta[k, 0] (0 for per-layer)
//   SRF 1 (use_tok_active): int  0 = all R tokens active; 1 = gate tokens by t_tok_active[t] != 0
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.
//
// cfg_u32[256] Layout:
//   [0..35]    w13_mme0_off[s]   u32 offset in code_u32 for W13 stage s, MME engine 0 (64 u32/stage)
//   [36..71]   w13_mme1_off[s]   u32 offset in code_u32 for W13 stage s, MME engine 1
//   [72..89]   w2_mme0_off[p]    u32 offset in code_u32 for W2  stage p, MME engine 0 (64 u32/stage)
//   [90..107]  w2_mme1_off[p]    u32 offset in code_u32 for W2  stage p, MME engine 1
//   [108..110] moe_x_exp         base VA {lo, hi} and per-slot byte stride (5120 * 8 = 40,960)
//   [111..113] moe_y_w13         base VA {lo, hi} and per-slot byte stride (4608 * 8 * 2 = 73,728)
//   [114..116] moe_act_exp       base VA {lo, hi} and per-slot byte stride (2304 * 8 = 18,432)
//   [117..119] moe_y_w2          base VA {lo, hi} and per-slot byte stride (5120 * 8 * 2 = 81,920)
//   [120..121] sram_w13_bank0    base VA {lo, hi}
//   [122]      w13_exp_stride    single-expert SRAM byte stride (5120 * 4608 = 23,592,960)
//   [123..124] sram_w13_bank1    base VA {lo, hi}
//   [125]      n_w13_stages      number of 1-slot W13 stages (36 default, max 36)
//   [126..127] sram_w2_bank0     base VA {lo, hi}
//   [128]      w2_exp_stride     single-expert SRAM byte stride (2304 * 5120 = 11,796,480)
//   [129..130] sram_w2_bank1     base VA {lo, hi}
//   [131]      n_w2_stages       number of 2-slot W2 stages (18 default, max 18)
//   [132]      k_sram            compact slot cap (<= 0 defaults to 36; clamped to [1..36])
//   [133]      n_local           local experts per rank (<= 0 defaults to 96; clamped to [1..128])
//   [134]      ep_rank           this rank id in [0..ep_world-1]
//   [135]      ep_world          EP world size (<= 0 defaults to 4)
//   [136]      ep_mode           1 = strided (gid % world == rank, gid / world);
//                                0 = contiguous ([rank*n_local .. (rank+1)*n_local))
//   [137]      dyn_skip_enable   1 = patch 256B TPC trigger slots [140..195]; 0 = legacy MME-only
//   [138..139] reserved
//   [140..175] w13_tpc_off[s]    u32 offset in code_u32 for W13 stage s TPC trigger (64 u32/stage)
//   [176..193] w2_tpc_off[p]     u32 offset in code_u32 for W2  stage p TPC trigger (64 u32/stage)
//   [194]      swiglu_a_tpc_off  u32 offset in code_u32 for SwiGLU Wave A TPC trigger
//   [195]      swiglu_b_tpc_off  u32 offset in code_u32 for SwiGLU Wave B TPC trigger
//   [196]      swiglu_wave_a     Wave A expert slot count (Wave B activates iff n_act > wave_a)
//   [197..255] reserved

#include "tpc_math_safe.h"

#define EP4Q_N_TPCS       24
#define EP4Q_MAX_LOCAL    128
#define EP4Q_MAX_SLOTS    36
#define EP4Q_MAX_HITS     64
#define EP4Q_MAX_W13      36
#define EP4Q_MAX_W2       18
#define EP4Q_M_CAP        8

// ~3.5 KiB SLM (well within 16 KiB SLM; zero VLM arrays -> small_vlm = 1 safe).
static __local__ int g_ep4_e2s[EP4Q_MAX_LOCAL];
static __local__ int g_ep4_uniq_e[EP4Q_MAX_SLOTS];
static __local__ int g_ep4_uniq_cnt[EP4Q_MAX_SLOTS];
static __local__ int g_ep4_hit_k[EP4Q_MAX_HITS];
static __local__ int g_ep4_hit_m[EP4Q_MAX_HITS];
static __local__ int g_ep4_hit_t[EP4Q_MAX_HITS];
static __local__ int g_ep4_tj_em[EP4Q_MAX_HITS];
static __local__ int g_ep4_tj_t[EP4Q_MAX_HITS];
static __local__ int g_ep4_tj_j[EP4Q_MAX_HITS];
static __local__ int g_ep4_slot_tj[EP4Q_MAX_SLOTS * EP4Q_M_CAP];

static inline int ep4q_ld_i32_1d(tensor t, int d0) {
  return s_i32_ld_g(gen_addr((int5){d0, 0, 0, 0, 0}, t));
}

static inline int ep4q_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float ep4q_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline int ep4q_pow2_shift(int w) {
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

static inline int ep4q_map_local_eid(int gid, int n_local, int rank, int world,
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

static inline void ep4q_copy_fp8_row(int t, int m, int k, int nk, tensor x_in, tensor x_exp) {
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

void main(tensor t_ffn_x_fp8, tensor t_topk_idx, tensor t_topk_w, tensor t_x_scale,
          tensor t_tok_active, tensor t_moe_x_exp, tensor t_exp_cnt, tensor t_exp_tw,
          tensor t_exp_sx, tensor t_tok_em, tensor t_exp_meta, tensor t_code_u32,
          tensor t_cfg_u32, tensor t_overflow, int l_off, int use_tok_active) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], EP4Q_N_TPCS);
  if (st[0] >= tid_end) return;

  const int J  = get_dim_size(t_topk_idx, 0);
  const int R  = get_dim_size(t_topk_idx, 1);
  const int nk = get_dim_size(t_ffn_x_fp8, 0) >> 8;
  const int sx_is_2d = (get_dim_size(t_x_scale, 1) > 1) ? 1 : 0;

  const int k_sram_raw = ep4q_ld_i32_1d(t_cfg_u32, 132);
  int k_sram = (k_sram_raw > 0) ? k_sram_raw : EP4Q_MAX_SLOTS;
  if (k_sram > EP4Q_MAX_SLOTS) k_sram = EP4Q_MAX_SLOTS;

  int n_w13 = ep4q_ld_i32_1d(t_cfg_u32, 125);
  if (n_w13 < 0) n_w13 = 0;
  if (n_w13 > EP4Q_MAX_W13) n_w13 = EP4Q_MAX_W13;

  int n_w2 = ep4q_ld_i32_1d(t_cfg_u32, 131);
  if (n_w2 < 0) n_w2 = 0;
  if (n_w2 > EP4Q_MAX_W2) n_w2 = EP4Q_MAX_W2;

  const int n_local_raw = ep4q_ld_i32_1d(t_cfg_u32, 133);
  int n_local = (n_local_raw > 0) ? n_local_raw : 96;
  if (n_local > EP4Q_MAX_LOCAL) n_local = EP4Q_MAX_LOCAL;

  const int ep_rank_raw  = ep4q_ld_i32_1d(t_cfg_u32, 134);
  const int ep_world_raw = ep4q_ld_i32_1d(t_cfg_u32, 135);
  const int ep_world     = (ep_world_raw > 0) ? ep_world_raw : 4;
  const int ep_rank      = (ep_rank_raw >= 0 && ep_rank_raw < ep_world) ? ep_rank_raw : 0;
  const int ep_strided   = (ep4q_ld_i32_1d(t_cfg_u32, 136) != 0) ? 1 : 0;
  const int w_shift      = ep4q_pow2_shift(ep_world);

  // 1. Deterministic O(1) SLM deduplication of local experts across all 24 TPCs.
  #pragma clang loop unroll(disable)
  for (int e = 0; e < n_local; ++e) {
    g_ep4_e2s[e] = -1;
  }

  int n_act    = 0;
  int n_hits   = 0;
  int n_tj     = 0;
  int overflow = 0;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < R; ++t) {
    int active = 1;
    if (use_tok_active) {
      active = (ep4q_ld_i32_1d(t_tok_active, t) != 0) ? 1 : 0;
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < J; ++j) {
      int em_val = -1;
      if (active) {
        const int gid = ep4q_ld_i32_2d(t_topk_idx, j, t);
        const int le  = ep4q_map_local_eid(gid, n_local, ep_rank, ep_world, ep_strided, w_shift);
        if (le >= 0) {
          const unsigned int wu = (unsigned int)ep4q_ld_i32_2d(t_topk_w, j, t);
          if ((wu - 1u) < 0x7F800000u) {
            int k = g_ep4_e2s[le];
            if (k < 0) {
              if (n_act < k_sram) {
                k = n_act++;
                g_ep4_e2s[le] = k;
                g_ep4_uniq_e[k] = le;
                g_ep4_uniq_cnt[k] = 0;
              } else {
                overflow = 1;
              }
            }
            if (k >= 0) {
              const int m = g_ep4_uniq_cnt[k];
              if (m < EP4Q_M_CAP && n_hits < EP4Q_MAX_HITS) {
                g_ep4_uniq_cnt[k] = m + 1;
                g_ep4_slot_tj[(k << 3) + m] = (t << 3) | j;
                g_ep4_hit_k[n_hits] = k;
                g_ep4_hit_m[n_hits] = m;
                g_ep4_hit_t[n_hits] = t;
                ++n_hits;
                em_val = (k << 8) | m;
              } else {
                overflow = 1;
              }
            }
          }
        }
      }
      if (n_tj < EP4Q_MAX_HITS) {
        g_ep4_tj_em[n_tj] = em_val;
        g_ep4_tj_t[n_tj]  = t;
        g_ep4_tj_j[n_tj]  = j;
        ++n_tj;
      }
    }
  }

  // Gaudi 2 QMAN packet constants (verified against scal_packets.hpp):
  //   NOP:       {0x00000000, 0x8A000000} (opcode=0xA, msg_barrier=1)
  //   WREG_BULK: {4,          0x82B00800} (4 QWs -> 0xB008..0xB024: Cout1, Cout0, A, B)
  //   WREG32:    {0x000003FF, 0x81B00400} (MME_CTRL_LO_CMD commit all)
  const int64 lanes      = (int64)read_lane_id_4b_b();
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

  const unsigned int x_lo   = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 108);
  const unsigned int x_hi   = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 109);
  const unsigned int x_str  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 110);
  const unsigned int y13_lo = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 111);
  const unsigned int y13_hi = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 112);
  const unsigned int y13_st = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 113);

  const unsigned int a_lo   = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 114);
  const unsigned int a_hi   = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 115);
  const unsigned int a_str  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 116);
  const unsigned int y2_lo  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 117);
  const unsigned int y2_hi  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 118);
  const unsigned int y2_st  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 119);
  const unsigned int w2_st  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 128);

  const unsigned int s13_b0_lo = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 120);
  const unsigned int s13_b0_hi = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 121);
  const unsigned int s13_b1_lo = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 123);
  const unsigned int s13_b1_hi = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 124);

  const unsigned int s2_b0_lo  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 126);
  const unsigned int s2_b0_hi  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 127);
  const unsigned int s2_b1_lo  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 129);
  const unsigned int s2_b1_hi  = (unsigned int)ep4q_ld_i32_1d(t_cfg_u32, 130);

  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    // 2. TPC 0 writes compact exp_meta[0..63, 0/1] in 2 cacheline-disjoint vector stores.
    if (tid == 0) {
      int64 vm0 = neg1_v;
      int64 vm1 = neg1_v;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        vm0 = v_i32_sel_eq_i32_b(lanes, k, l_off + g_ep4_uniq_e[k], vm0);
        vm1 = v_i32_sel_eq_i32_b(lanes, k, k, vm1);
      }
      v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, t_exp_meta, vm0, 0);
      v_i32_st_tnsr((int5){0, 1, 0, 0, 0}, t_exp_meta, vm1, 0);
      if (overflow) {
        // Sticky latch: write 1 ONLY on overflow (never 0) so any overflowing layer 0..39 persists.
        v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, t_overflow, (int64)1, 0);
      }
    }

    // 3. All 24 TPCs write tok_em for every (t, j) pair (remote/inactive/overflow = -1).
    #pragma clang loop unroll(disable)
    for (int idx = tid; idx < n_tj; idx += EP4Q_N_TPCS) {
      const int t = g_ep4_tj_t[idx];
      const int j = g_ep4_tj_j[idx];
      v_i32_st_tnsr((int5){0, j, t, 0, 0}, t_tok_em, (int64)g_ep4_tj_em[idx], 0);
    }

    // 4. All 24 TPCs gather FP8 activation rows into moe_x_exp[H, m, k] (256B disjoint).
    #pragma clang loop unroll(disable)
    for (int h = tid; h < n_hits; h += EP4Q_N_TPCS) {
      ep4q_copy_fp8_row(g_ep4_hit_t[h], g_ep4_hit_m[h], g_ep4_hit_k[h], nk, t_ffn_x_fp8, t_moe_x_exp);
    }

    // 5. All 24 TPCs write exp_cnt, exp_tw, exp_sx per compact slot k (256B disjoint).
    #pragma clang loop unroll(disable)
    for (int k = tid; k < k_sram; k += EP4Q_N_TPCS) {
      int5 ec = {0, k, 0, 0, 0};
      if (k >= n_act) {
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)0, 0);
      } else {
        const int cnt = g_ep4_uniq_cnt[k];
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)cnt, 0);
        float64 v_tw = (float64)0.0f;
        float64 v_sx = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int m = 0; m < cnt; ++m) {
          const int tj = g_ep4_slot_tj[(k << 3) + m];
          const int t  = tj >> 3;
          const int j  = tj & 7;
          const float tw = ep4q_ld_f32_2d(t_topk_w, j, t);
          const float sx = sx_is_2d ? ep4q_ld_f32_2d(t_x_scale, 0, t)
                                    : ep4q_ld_f32_2d(t_x_scale, t, 0);
          v_tw = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw);
          v_sx = v_f32_sel_eq_i32_b(lanes, m, sx, v_sx);
        }
        v_f32_st_tnsr(ec, t_exp_tw, v_tw, 0);
        v_f32_st_tnsr(ec, t_exp_sx, v_sx, 0);
      }
    }

    // 6. Parallel QMAN write for W13 stages (1 expert/stage, 4-slot 256B window: slot 0 active/NOP, 1..3 NOP).
    #pragma clang loop unroll(disable)
    for (int b = tid; b < n_w13; b += EP4Q_N_TPCS) {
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
      const int off0 = ep4q_ld_i32_1d(t_cfg_u32, b);
      const int off1 = ep4q_ld_i32_1d(t_cfg_u32, EP4Q_MAX_W13 + b);
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }

    // 7. Parallel QMAN write for W2 stages (2 experts/stage, 4-slot 256B window: slots 0..1 active/NOP, 2..3 NOP).
    #pragma clang loop unroll(disable)
    for (int p = tid; p < n_w2; p += EP4Q_N_TPCS) {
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
      const int off0 = ep4q_ld_i32_1d(t_cfg_u32, 72 + p);
      const int off1 = ep4q_ld_i32_1d(t_cfg_u32, 90 + p);
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }

    // 8. Optional dynamic TPC trigger skip (`cfg_u32[137] != 0`):
    //    Patch each 256B TPC trigger slot in HBM QMAN:
    //      Active:   WREG32(0xBD98, 1, mb=1) + NOP(eb=1, mb=1) + 30x NOP(mb=1)
    //      Inactive: 32x NOP(mb=1)  (0 TPC_EXECUTE, 0 EB=1 -> empty stages bypass kernel launch!)
    if (ep4q_ld_i32_1d(t_cfg_u32, 137) != 0) {
      const int kTpcExecW0 = 1;
      const int kTpcExecW1 = (int)0x81BD9800u; // WREG32(kRegTpcExecute=0xBD98, 1, mb=1)
      const int kNopEbW1   = (int)0xAA000000u; // NOP(eb=1, mb=1)
      int64 v_tpc_exec = v_nop;
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 0, kTpcExecW0, v_tpc_exec);
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 1, kTpcExecW1, v_tpc_exec);
      v_tpc_exec = v_i32_sel_eq_i32_b(lanes, 3, kNopEbW1,   v_tpc_exec);

      #pragma clang loop unroll(disable)
      for (int b = tid; b < n_w13; b += EP4Q_N_TPCS) {
        const int off = ep4q_ld_i32_1d(t_cfg_u32, 140 + b);
        if (off >= 0) {
          v_i32_st_tnsr((int5){off, 0, 0, 0, 0}, t_code_u32, (b < n_act) ? v_tpc_exec : v_nop, 0);
        }
      }

      #pragma clang loop unroll(disable)
      for (int p = tid; p < n_w2; p += EP4Q_N_TPCS) {
        const int off = ep4q_ld_i32_1d(t_cfg_u32, 176 + p);
        if (off >= 0) {
          v_i32_st_tnsr((int5){off, 0, 0, 0, 0}, t_code_u32, ((p << 1) < n_act) ? v_tpc_exec : v_nop, 0);
        }
      }

      if (tid == 0) {
        const int off_a = ep4q_ld_i32_1d(t_cfg_u32, 194);
        if (off_a >= 0) {
          v_i32_st_tnsr((int5){off_a, 0, 0, 0, 0}, t_code_u32, (n_act > 0) ? v_tpc_exec : v_nop, 0);
        }
      }

      if (tid == 1) {
        const int off_b  = ep4q_ld_i32_1d(t_cfg_u32, 195);
        const int wave_a = ep4q_ld_i32_1d(t_cfg_u32, 196);
        if (off_b >= 0) {
          v_i32_st_tnsr((int5){off_b, 0, 0, 0, 0}, t_code_u32, (n_act > wave_a) ? v_tpc_exec : v_nop, 0);
        }
      }
    }
  }
}
