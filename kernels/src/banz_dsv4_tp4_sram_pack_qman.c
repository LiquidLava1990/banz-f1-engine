// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC DeepSeek V4.1 TP4 SRAM MoE Pack + Gather + Device QMAN Patcher
// (`banz_dsv4_tp4_sram_pack_qman.c`).
//
// Pure-VPU, zero-LUT (.tpc_metadata[4] == 0x00), zero-.rodata, zero-spill (< 32 KiB .text,
// ~4.2 KiB SLM, small_vlm = 1 safe):
//   - O(1) SLM deduplication of routed top-k indices `topk_idx[6, R]` (R <= 8) over 384 experts
//     into deterministic compact active slots `k in [0, n_act)` with fail-closed cap `k_sram`
//     (36 default for R <= 6, clamped to <= 48).
//   - All 24 TPCs cooperatively gather `ffn_x_fp8[5120, R]` into `moe_x_exp[5120, 8, k_sram]`,
//     write `exp_cnt`, `exp_tw`, `exp_sx`, `tok_em` (always setting inactive/overflow entries to -1),
//     and `exp_meta`.
//   - All 24 TPCs cooperatively patch HBM `code_u32` MME QMAN execute slots for both MME0 and MME1:
//       * W13 stages: `n_b13` stages (9 for k_sram=36, <= 12) x 4 slots/stage (1x 256B store/engine)
//       * W2  stages: `n_b2`  stages (5 for k_sram=36, <= 6)  x 8 slots/stage (2x 256B stores/engine)
//     Active slot (`k < n_act`):
//       WREG_BULK(0xB008, 4 QW: Cout1=0, Cout0=rc, A=ra, B=rb) + NOP + WREG32(0xB004, 0x3ff) + NOP
//     Inactive slot (`k >= n_act`):
//       8 x PACKET_NOP (0 us wasted on unused MME slots).
//   - All HBM stores are strictly 256B-aligned and cacheline-disjoint across all 24 TPCs.
//
// Tensor Bindings (13 tensors <= 16 TPC limit, dim 0 fastest):
//    0  t_ffn_x_fp8  FP8/U8 [H=5120, R]             routed input activations (H multiple of 256)
//    1  t_topk_idx   I32    [J=6, R]                expert ids in [0..383] or < 0 if inactive
//    2  t_topk_w     F32    [J=6, R]                routing weights
//    3  t_x_scale    F32    [R] or [64, R]          per-token FP8 activation scale
//    4  t_tok_active I32    [R]                     optional token active mask (nonzero=active)
//    5  t_moe_x_exp  FP8/U8 [H=5120, 8, k_sram]     gathered per-expert FP8 activations
//    6  t_exp_cnt    I32    [64, k_sram]            active hit count per compact slot k
//    7  t_exp_tw     F32    [64, k_sram]            lane m = routing weight for hit m (dim0 >= 64)
//    8  t_exp_sx     F32    [64, k_sram]            lane m = x_scale for hit m (dim0 >= 64)
//    9  t_tok_em     I32    [64, J=6, R]            (k << 8) | m for valid hits, -1 otherwise
//   10  t_exp_meta   I32    [64, 2]                 row 0: l_off + e_k (or -1), row 1: k (or -1)
//   11  t_code_u32   I32    [QMAN_U32]              HBM MME QMAN code buffer (256B-aligned stages)
//   12  t_cfg_u32    I32    [64]                    static stage u32 offsets & base VAs/strides
//
// Scalar SRFs (2):
//   SRF 0 (l_off):          int  layer expert offset added to exp_meta[k, 0] (0 for per-layer weights)
//   SRF 1 (use_tok_active): int  0 = all R tokens active; 1 = gate tokens by t_tok_active[t] != 0
//
// Grid Geometry:
//   grid_size = {24, 1, 1}, box_size = {1, 1, 1}.
//
// cfg_u32[64] Layout:
//   [0..11]  w13_mme0_off[b]   u32 offset in code_u32 for W13 stage b, MME engine 0 (64 u32/stage)
//   [12..23] w13_mme1_off[b]   u32 offset in code_u32 for W13 stage b, MME engine 1
//   [24..29] w2_mme0_off[p]    u32 offset in code_u32 for W2  stage p, MME engine 0 (128 u32/stage)
//   [30..35] w2_mme1_off[p]    u32 offset in code_u32 for W2  stage p, MME engine 1
//   [36..38] moe_x_exp         base VA {lo, hi} and per-slot byte stride (5120 * 8 = 40960)
//   [39..41] moe_y_w13         base VA {lo, hi} and per-slot byte stride (1152 * 8 * 2 = 18432)
//   [42..44] moe_act_exp       base VA {lo, hi} and per-slot byte stride (576 * 8 = 4608)
//   [45..47] moe_y_w2          base VA {lo, hi} and per-slot byte stride (5120 * 8 * 2 = 81920)
//   [48..49] sram_w13_bank0    base VA {lo, hi}
//   [50]     w13_expert_stride single-expert SRAM byte stride (5120 * 1152 = 5898240)
//   [51..52] sram_w13_bank1    base VA {lo, hi}
//   [53]     n_b13             number of 4-slot W13 stages (9 for k_sram=36, max 12)
//   [54..55] sram_w2_bank0     base VA {lo, hi}
//   [56]     w2_expert_stride  single-expert SRAM byte stride (576 * 5120 = 2949120)
//   [57..58] sram_w2_bank1     base VA {lo, hi}
//   [59]     n_b2              number of 8-slot W2 stages (5 for k_sram=36, max 6)
//   [60]     k_sram            compact slot cap (<= 0 defaults to 36; clamped to [1..48])
//   [61..63] reserved

#include "tpc_math_safe.h"

#define TP4Q_N_TPCS       24
#define TP4Q_NUM_EXPERTS  384
#define TP4Q_MAX_SLOTS    48
#define TP4Q_MAX_HITS     64
#define TP4Q_MAX_B13      12
#define TP4Q_MAX_B2       6
#define TP4Q_M_CAP        8

// ~4.5 KiB SLM (well within 16 KiB SLM; zero VLM arrays -> small_vlm = 1 safe).
static __local__ int g_tp4_e2s[TP4Q_NUM_EXPERTS];
static __local__ int g_tp4_uniq_e[TP4Q_MAX_SLOTS];
static __local__ int g_tp4_uniq_cnt[TP4Q_MAX_SLOTS];
static __local__ int g_tp4_hit_k[TP4Q_MAX_HITS];
static __local__ int g_tp4_hit_m[TP4Q_MAX_HITS];
static __local__ int g_tp4_hit_t[TP4Q_MAX_HITS];
static __local__ int g_tp4_tj_em[TP4Q_MAX_HITS];
static __local__ int g_tp4_tj_t[TP4Q_MAX_HITS];
static __local__ int g_tp4_tj_j[TP4Q_MAX_HITS];
static __local__ int g_tp4_slot_tj[TP4Q_MAX_SLOTS * TP4Q_M_CAP];

static inline int tp4q_ld_i32_1d(tensor t, int d0) {
  return s_i32_ld_g(gen_addr((int5){d0, 0, 0, 0, 0}, t));
}

static inline int tp4q_ld_i32_2d(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline float tp4q_ld_f32_2d(tensor t, int d0, int d1) {
  return s_f32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

static inline void tp4q_copy_fp8_row(int t, int m, int k, int nk, tensor x_in, tensor x_exp) {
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
          tensor t_cfg_u32, int l_off, int use_tok_active) {
  const int5 st = get_index_space_offset();
  const int5 en = st + get_index_space_size();
  const int tid_end = s_i32_min(en[0], TP4Q_N_TPCS);
  if (st[0] >= tid_end) return;

  const int J  = get_dim_size(t_topk_idx, 0);
  const int R  = get_dim_size(t_topk_idx, 1);
  const int nk = get_dim_size(t_ffn_x_fp8, 0) >> 8;
  const int sx_is_2d = (get_dim_size(t_x_scale, 1) > 1) ? 1 : 0;

  const int k_sram_raw = tp4q_ld_i32_1d(t_cfg_u32, 60);
  int k_sram = (k_sram_raw > 0) ? k_sram_raw : 36;
  if (k_sram > TP4Q_MAX_SLOTS) k_sram = TP4Q_MAX_SLOTS;

  int n_b13 = tp4q_ld_i32_1d(t_cfg_u32, 53);
  if (n_b13 < 0) n_b13 = 0;
  if (n_b13 > TP4Q_MAX_B13) n_b13 = TP4Q_MAX_B13;

  int n_b2 = tp4q_ld_i32_1d(t_cfg_u32, 59);
  if (n_b2 < 0) n_b2 = 0;
  if (n_b2 > TP4Q_MAX_B2) n_b2 = TP4Q_MAX_B2;

  // 1. Deterministic O(1) SLM deduplication across all 24 TPCs.
  #pragma clang loop unroll(disable)
  for (int e = 0; e < TP4Q_NUM_EXPERTS; ++e) {
    g_tp4_e2s[e] = -1;
  }

  int n_act  = 0;
  int n_hits = 0;
  int n_tj   = 0;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < R; ++t) {
    int active = 1;
    if (use_tok_active) {
      active = (tp4q_ld_i32_1d(t_tok_active, t) != 0) ? 1 : 0;
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < J; ++j) {
      int em_val = -1;
      if (active) {
        const int e = tp4q_ld_i32_2d(t_topk_idx, j, t);
        if (e >= 0 && e < TP4Q_NUM_EXPERTS) {
          int k = g_tp4_e2s[e];
          if (k < 0 && n_act < k_sram) {
            k = n_act++;
            g_tp4_e2s[e] = k;
            g_tp4_uniq_e[k] = e;
            g_tp4_uniq_cnt[k] = 0;
          }
          if (k >= 0) {
            const int m = g_tp4_uniq_cnt[k];
            if (m < TP4Q_M_CAP && n_hits < TP4Q_MAX_HITS) {
              g_tp4_uniq_cnt[k] = m + 1;
              g_tp4_slot_tj[(k << 3) + m] = (t << 3) | j;
              g_tp4_hit_k[n_hits] = k;
              g_tp4_hit_m[n_hits] = m;
              g_tp4_hit_t[n_hits] = t;
              ++n_hits;
              em_val = (k << 8) | m;
            }
          }
        }
      }
      if (n_tj < TP4Q_MAX_HITS) {
        g_tp4_tj_em[n_tj] = em_val;
        g_tp4_tj_t[n_tj]  = t;
        g_tp4_tj_j[n_tj]  = j;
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

  const unsigned int x_lo   = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 36);
  const unsigned int x_hi   = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 37);
  const unsigned int x_str  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 38);
  const unsigned int y13_lo = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 39);
  const unsigned int y13_hi = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 40);
  const unsigned int y13_st = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 41);
  const unsigned int w13_st = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 50);

  const unsigned int a_lo   = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 42);
  const unsigned int a_hi   = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 43);
  const unsigned int a_str  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 44);
  const unsigned int y2_lo  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 45);
  const unsigned int y2_hi  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 46);
  const unsigned int y2_st  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 47);
  const unsigned int w2_st  = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, 56);

  #pragma clang loop unroll(disable)
  for (int tid = st[0]; tid < tid_end; ++tid) {
    // 2. TPC 0 writes compact exp_meta[0..63, 0/1] in 2 cacheline-disjoint vector stores.
    if (tid == 0) {
      int64 vm0 = neg1_v;
      int64 vm1 = neg1_v;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        vm0 = v_i32_sel_eq_i32_b(lanes, k, l_off + g_tp4_uniq_e[k], vm0);
        vm1 = v_i32_sel_eq_i32_b(lanes, k, k, vm1);
      }
      v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, t_exp_meta, vm0, 0);
      v_i32_st_tnsr((int5){0, 1, 0, 0, 0}, t_exp_meta, vm1, 0);
    }

    // 3. All 24 TPCs write tok_em for every (t, j) pair (always clears inactive/overflow to -1).
    #pragma clang loop unroll(disable)
    for (int idx = tid; idx < n_tj; idx += TP4Q_N_TPCS) {
      const int t = g_tp4_tj_t[idx];
      const int j = g_tp4_tj_j[idx];
      v_i32_st_tnsr((int5){0, j, t, 0, 0}, t_tok_em, (int64)g_tp4_tj_em[idx], 0);
    }

    // 4. All 24 TPCs gather FP8 activation rows into moe_x_exp[H, m, k] (256B disjoint).
    #pragma clang loop unroll(disable)
    for (int h = tid; h < n_hits; h += TP4Q_N_TPCS) {
      tp4q_copy_fp8_row(g_tp4_hit_t[h], g_tp4_hit_m[h], g_tp4_hit_k[h], nk, t_ffn_x_fp8, t_moe_x_exp);
    }

    // 5. All 24 TPCs write exp_cnt, exp_tw, exp_sx per compact slot k (256B disjoint).
    #pragma clang loop unroll(disable)
    for (int k = tid; k < k_sram; k += TP4Q_N_TPCS) {
      int5 ec = {0, k, 0, 0, 0};
      if (k >= n_act) {
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)0, 0);
      } else {
        const int cnt = g_tp4_uniq_cnt[k];
        v_i32_st_tnsr(ec, t_exp_cnt, (int64)cnt, 0);
        float64 v_tw = (float64)0.0f;
        float64 v_sx = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int m = 0; m < cnt; ++m) {
          const int tj = g_tp4_slot_tj[(k << 3) + m];
          const int t  = tj >> 3;
          const int j  = tj & 7;
          const float tw = tp4q_ld_f32_2d(t_topk_w, j, t);
          const float sx = sx_is_2d ? tp4q_ld_f32_2d(t_x_scale, 0, t)
                                    : tp4q_ld_f32_2d(t_x_scale, t, 0);
          v_tw = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw);
          v_sx = v_f32_sel_eq_i32_b(lanes, m, sx, v_sx);
        }
        v_f32_st_tnsr(ec, t_exp_tw, v_tw, 0);
        v_f32_st_tnsr(ec, t_exp_sx, v_sx, 0);
      }
    }

    // 6. Parallel QMAN write for W13 stages (4 slots = 64 u32 = 256B per engine).
    #pragma clang loop unroll(disable)
    for (int b = tid; b < n_b13; b += TP4Q_N_TPCS) {
      const int buf = b & 1;
      const unsigned int sb_lo = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, buf ? 51 : 48);
      const unsigned int sb_hi = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, buf ? 52 : 49);
      int64 vout = v_nop;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const int k = (b << 2) + s;
        if (k >= n_act) continue;
        const unsigned int da    = (unsigned int)k * x_str;
        const unsigned int db    = (unsigned int)s * w13_st;
        const unsigned int dc    = (unsigned int)k * y13_st;
        const unsigned int ra_lo = x_lo + da;
        const unsigned int ra_hi = x_hi + ((ra_lo < x_lo) ? 1u : 0u);
        const unsigned int rb_lo = sb_lo + db;
        const unsigned int rb_hi = sb_hi + ((rb_lo < sb_lo) ? 1u : 0u);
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
        vout = v_i32_sel_eq_i32_b(lane_slot, s, vs, vout);
      }
      const int off0 = tp4q_ld_i32_1d(t_cfg_u32, b);
      const int off1 = tp4q_ld_i32_1d(t_cfg_u32, 12 + b);
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }

    // 7. Parallel QMAN write for W2 stages (8 slots = 2 x 64 u32 = 2 x 256B per engine).
    const int n_w2_grp = n_b2 << 1;
    #pragma clang loop unroll(disable)
    for (int g = tid; g < n_w2_grp; g += TP4Q_N_TPCS) {
      const int p   = g >> 1;
      const int hi4 = g & 1;
      const int buf = p & 1;
      const unsigned int sb_lo = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, buf ? 57 : 54);
      const unsigned int sb_hi = (unsigned int)tp4q_ld_i32_1d(t_cfg_u32, buf ? 58 : 55);
      int64 vout = v_nop;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const int s8 = (hi4 << 2) + s;
        const int k  = (p << 3) + s8;
        if (k >= n_act) continue;
        const unsigned int da    = (unsigned int)k * a_str;
        const unsigned int db    = (unsigned int)s8 * w2_st;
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
      const int off0  = tp4q_ld_i32_1d(t_cfg_u32, 24 + p);
      const int off1  = tp4q_ld_i32_1d(t_cfg_u32, 30 + p);
      const int h_off = hi4 << 6;
      if (off0 >= 0) {
        v_i32_st_tnsr((int5){off0 + h_off, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
      if (off1 >= 0 && off1 != off0) {
        v_i32_st_tnsr((int5){off1 + h_off, 0, 0, 0, 0}, t_code_u32, vout, 0);
      }
    }
  }
}
