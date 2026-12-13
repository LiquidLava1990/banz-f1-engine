// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round 2): 24/24-TPC LUT-Free FP8-MAC Fused Qwen4 HC Pre-Mix
// for Pure `K=0 T=1` Decode (`banz_qwen4_hc_pre_mix_t1_fp8.c`).
//
// Solves Audit A Section 1.4 Path B (eliminates `-80` tiny `w_inj` MME launches, `-81` `w_down`
// MMEs, `-81` `w_up` MMEs, and `-162` barriers on `B=1 K=0`, reading 2x smaller FP8 weights
// across ALL 24/24 TPCs with ZERO VLM spills!):
//   - Fixes BOTH bottlenecks that caused `hc_pre_mix_t8` to regress:
//       1. Uses ALL 24/24 TPCs in BOTH Mode 0 (`grid={S_k, 1, 1}`, e.g. `S_k=16` or `24`) and
//          Mode 1 (`grid={H/64, 1, 1}` = `{32, 1, 1}` via 4-stream interleaved `v_f8_mac_acc32_b`
//          bijection `src_col = c_local*4 + stream -> (vec = stream, lane = c_local)` — ZERO zip
//          shuffles and ALL 4 streams computed in 1 single 256-MAC instruction!).
//       2. ZERO static VLM, ZERO static SLM, ZERO register allocator spills (`small_vlm = 0`).
//   - Also supports standard non-repacked linear `w_up_f8 [4*H, hc_rank]` (`!(flags & 2)`) and
//     standalone Mode 1 from MME `hc_dn` (`!(flags & 1)`), plus both block-128 `[N/128, K/128]`
//     and `c2` per-N-block-128 `[N/128, 1]` FP32 weight scales!
//   - Reads tiny `w_inj` (`[4*H, 4]` BF16, 64 KiB, SRAM-pinned) in exact BF16/FP32 inside Mode 0
//     while streaming `h_norm` once, reducing `part_inj[4, S_k]` inline on TPC 0 in Mode 1 with
//     ZERO extra barrier!
//
// Modes (SRF 0 = mode):
//   - Mode 0 (`HC_T1_DOWN_INJ_SPLIT`, 24/24 TPCs):
//       Splits `K = 4*H` (`64` K-blocks of 128 for `H=2048`) across `num_k_splits` (`1..24`) TPCs:
//         1. Loads each 128-elem block of `h_norm [4*H, 1]` BF16 ONCE.
//         2. If `flags & HC_T1_FLAG_COMPUTE_INJ`: accumulates exact FP32 dot product against
//            `w_inj [4*H, 4]` BF16 (`dim0 = 4*H` fastest, `dim1 = 4`).
//         3. Dynamically quantizes that 128-elem `h_norm` block to native Gaudi 2 `FP8_143`
//            (`x_kb_sc = max(absmax / 240.0f, 1e-12f)`) in registers (0 VLM!).
//         4. Streams `w_down_f8 [hc_rank, 4*H]` (`hc_rank in {128, 256}`) via `v_f8_mac_acc32_b`,
//            scales each K-block by `x_kb_sc * w_down_sc[n_blk, kb]`, and writes linear FP32
//            `part_dn [hc_rank, num_k_splits]` and `part_inj [4, num_k_splits]`.
//       Grid: `dim0 = num_k_splits` (e.g. `16` or `24`), `dim1 = 1, dim2 = 1`, `box = {1, 1, 1}`.
//
//   - Mode 1 (`HC_T1_UP_GMEAN_24TPC`, 24/24 TPCs):
//       1. If `flags & HC_T1_FLAG_FROM_PARTIALS`: reduces `part_dn [hc_rank, num_k_splits]`
//          inline in VRF (and workgroup 0 reduces `part_inj [4, num_k_splits]` -> `hc_inj_out [4, 1]`
//          BF16 if `flags & HC_T1_FLAG_COMPUTE_INJ`!).
//          Else: loads `hc_dn [hc_rank, 1]` BF16 directly (drop-in after MME `w_down`).
//       2. Computes `dn_silu = (dn * silu_scale) * sigmoid(dn * silu_scale)` (pure-VPU LUT-free
//          sigmoid, 0-ULP match to `tpc_sigmoid_f32_safe`), quantizes each 128-elem K-block of
//          `dn_silu` dynamically to `FP8_143` in 1 single `uchar256` VRF register (`dn_sc0, dn_sc1`).
//       3. Streams `w_up_f8` via `v_f8_mac_acc32_b`:
//            - `flags & HC_T1_FLAG_WUP_INTERLEAVED4` (24/24 TPCs, RECOMMENDED):
//                `w_up_f8` is `U8/FP8_143 [256, hc_rank, H/64]` where byte `4*j + s` holds
//                `(stream=s, col=c_blk*64 + j, k)`. `v_f8_mac_acc32_b` lands stream `s` directly
//                in `acc.v(s+1)[0..63]` in exact linear order (ZERO zip shuffles!).
//                Grid: `dim0 = H / 64` (`32` for `H=2048` -> 24/24 TPCs!), `box = {1, 1, 1}`.
//            - `!(flags & HC_T1_FLAG_WUP_INTERLEAVED4)` (Linear fallback, 0 weight repacking):
//                `w_up_f8` is `U8/FP8_143 [4*H, hc_rank]`.
//                Grid: `dim0 = H / 256` (`8` for `H=2048`), `box = {1, 1, 1}`.
//       4. Applies `mixed_out[c, 0] = bf16_rhne(mean_scale * sum_{s=0..3} sigmoid(up[s,c]) * h_norm[s*H+c, 0])`
//          (with optional BF16 rounding of `up` when `flags & HC_T1_FLAG_ROUND_UP_BF16`), plus
//          optional `tap_out[c, 0] = mixed_out[c, 0]` when `flags & HC_T1_FLAG_WRITE_TAP`.
//
// Tensor ABI (12 tensors, t0..t11):
//   t0   h_norm       BF16   [4*H, 1]              4-stream grouped RMSNorm output
//   t1   w_down_f8    U8/F8  [hc_rank, 4*H]        Mode 0: N-fastest native Gaudi 2 FP8_143
//   t2   w_down_sc    FP32   [hc_rank/128, K_sc]   Mode 0: block-128 (`K_sc=4*H/128`) or c2 (`K_sc=1`)
//   t3   w_inj_bf16   BF16   [4*H, 4]              Mode 0: K-fastest BF16 inject weight (when COMPUTE_INJ)
//   t4   w_up_f8      U8/F8  [256, hc_rank, H/64]  Mode 1 (INTERLEAVED4) OR [4*H, hc_rank] (LINEAR)
//   t5   w_up_sc      FP32   [4*H/128, K_sc_up]    Mode 1: block-128 (`K_sc_up=hc_rank/128`) or c2 (`1`)
//   t6   part_dn      FP32   [hc_rank, num_k_splits] Mode 0 out / Mode 1 in (when FROM_PARTIALS)
//   t7   part_inj     FP32   [4, num_k_splits]     Mode 0 out / Mode 1 in (when FROM_PARTIALS & COMPUTE_INJ)
//   t8   hc_dn_bf16   BF16   [hc_rank, 1]          Mode 1 in (when !FROM_PARTIALS; else dummy)
//   t9   hc_inj_out   BF16   [4, 1]                Mode 1 out (written by wg 0 when FROM_PARTIALS & COMPUTE_INJ)
//   t10  mixed_out    BF16   [H, 1]                Mode 1 output (`s_mixed`)
//   t11  tap_out      BF16   [H, 1]                Mode 1 optional DFlash2 tap (when WRITE_TAP)
//
// SRF ABI (7 scalars):
//   SRF 0 mode          int    0 = down+inj split, 1 = reduce+silu+up+gmean
//   SRF 1 H             int    per-stream hidden dim (2048; H > 0, H % 256 == 0)
//   SRF 2 hc_rank       int    low-rank dim (128 or 256)
//   SRF 3 num_k_splits  int    S_k in [1..24] (Mode 0 splits & Mode 1 partial count)
//   SRF 4 flags         int    bit0(1)  = FROM_PARTIALS (Mode 1 reads part_dn/part_inj)
//                              bit1(2)  = WUP_INTERLEAVED4 (Mode 1 24-TPC 4-stream interleaved w_up)
//                              bit2(4)  = COMPUTE_INJ (Mode 0 computes w_inj, Mode 1 emits hc_inj_out)
//                              bit3(8)  = WRITE_TAP (Mode 1 writes tap_out)
//                              bit4(16) = ROUND_UP_BF16 (round up[s,c] through BF16 before sigmoid)
//                              bit5(32) = WDN_SWZ4 (Mode 0 w_down_f8 is pre-swizzled SWZ256_4WAY)
//   SRF 5 silu_scale    float  pre-SiLU scale (0.25f)
//   SRF 6 mean_scale    float  output mean scale (0.25f)
//
// Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB`, 0 ELF relocations
//   - 0 B static VLM, 0 B static SLM, 0 VRF spills (`small_vlm = 0`)
//   - 0 `SW_L0CS` on stores; 0 hardware integer divisions; explicit 0 offset on `*_partial`
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_qwen4_hc_pre_mix_t1_fp8.c

#include "tpc_math_safe.h"

#define HC1_FLAG_FROM_PARTIALS    (1 << 0)
#define HC1_FLAG_WUP_INTERLEAVED4 (1 << 1)
#define HC1_FLAG_COMPUTE_INJ      (1 << 2)
#define HC1_FLAG_WRITE_TAP        (1 << 3)
#define HC1_FLAG_ROUND_UP_BF16    (1 << 4)
#define HC1_FLAG_WDN_SWZ4         (1 << 5)
#define HC1_FLAGS_MASK            0x3F

#define HC1_MAX_KSPLITS   24
#define HC1_FP8_MAX       240.0f
#define HC1_INV_FP8_MAX   (1.0f / 240.0f)
#define HC1_SCALE_FLOOR   1e-12f

#define HC1_SWAP_GRP                                                                           \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define HC1_G0_TO_G1                                                                           \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

#define HC1_G1_TO_G0                                                                           \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

static inline int hc1_not_finite(float x) {
  union {
    float f;
    unsigned int u;
  } uu;
  uu.f = x;
  return (int)((uu.u & 0x7FFFFFFFu) >= 0x7F800000u);
}

static inline float64 hc1_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 hc1_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, HC1_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 hc1_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, HC1_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 hc1_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  }
  return y;
}

static inline float64 hc1_sigmoid_f32(float64 x) {
  const uint64 xabs = (uint64)x & 0x7FFFFFFFu;
  const float64 in  = -(float64)xabs;
  const float64 xc  = v_f32_max_b(in, -87.33654022f);
  int64 ni          = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf  = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r         = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r                 = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  ni                = v_i32_shl_b(ni, 23);
  const float64 s   = r * r;
  const float64 f   = s * s;
  const float64 a   = v_f32_mac_b(s, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  float64 b         = v_f32_mac_b(s, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  b                 = v_f32_mac_b(f, a, b, 0);
  const float64 e   = v_f32_sel_less_f32_b(in, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)b, ni));
  const float64 d   = 1.0f + e;
  float64 y         = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  }
  const float64 res = v_f32_sel_geq_f32_b(x, 0.0f, y, e * y);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}

// Replicate dual-group `dg` (0..3, 64 B) and 32 B group `grp` (0..1) across all 256 lanes.
static inline uchar256 hc1_bcast_u8_grp(uchar256 x, int dg, int grp) {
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
    return v_u8_mov_group_b(g, 0xFFFFFFFFu, HC1_G0_TO_G1, g);
  }
  return v_u8_mov_group_b(g, 0xFFFFFFFFu, HC1_G1_TO_G0, g);
}

// Exact `v_f8_mac_acc32_b` raw accumulator -> linear float256 unzip (matching `banz_prmoe_f8mac_fast.c`).
static inline float64 hc1_spread_lo(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 hc1_spread_hi(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
  return t;
}

static inline float64 hc1_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

// Interleave even/odd `float64` pair into linear `[0..63, 64..127]` `float128` for FP32 store.
static inline float128 hc1_eo_to_linear(float64 ev, float64 od, uint64 lid) {
  const uint64 base_a  = (0x80u | ((lid & 8u) << 2u) | ((lid & 7u) >> 1u)) * 0x01010101u;
  const uchar256 idx_a = (uchar256)base_a;
  const uchar256 idx_b = (uchar256)(base_a + 0x04040404u);
  const uint64 is_odd  = lid & 1u;
  const float64 z_a = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));
  const float64 za10 = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, HC1_G1_TO_G0, z_a);
  const float64 zb01 = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, HC1_G0_TO_G1, z_b);
  float64 lo = v_f32_mov_dual_group_all_b(z_a,  0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo         = v_f32_mov_dual_group_all_b(za10, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo);
  lo         = v_f32_mov_dual_group_all_b(zb01, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo);
  lo         = v_f32_mov_dual_group_all_b(z_b,  0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo);
  float64 hi = v_f32_mov_dual_group_all_b(z_a,  0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi         = v_f32_mov_dual_group_all_b(za10, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi);
  hi         = v_f32_mov_dual_group_all_b(zb01, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi);
  hi         = v_f32_mov_dual_group_all_b(z_b,  0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi);
  return (float128){lo, hi};
}

// Convert raw `v_f8_mac_acc32_b` output to packed `(lo_ev, lo_od, hi_ev, hi_od)`.
static inline float256 hc1_fixed_zip(float256 f, uint64 lid) {
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  return (float256){
      hc1_zip_pair(hc1_spread_lo(f.v1), hc1_spread_lo(f.v3), idx_half, odd_mask),
      hc1_zip_pair(hc1_spread_lo(f.v2), hc1_spread_lo(f.v4), idx_half, odd_mask),
      hc1_zip_pair(hc1_spread_hi(f.v1), hc1_spread_hi(f.v3), idx_half, odd_mask),
      hc1_zip_pair(hc1_spread_hi(f.v2), hc1_spread_hi(f.v4), idx_half, odd_mask),
  };
}

typedef struct {
  int b;
  int e;
} hc1_range;

// Rolled division-free partition `[beg, end)` for `total_items` split across `num_parts` (<= 24).
static inline hc1_range hc1_split_range(int total_items, int num_parts, int part_id) {
  int q = 0;
  int rem = total_items;
  #pragma clang loop unroll(disable)
  while (rem >= num_parts) {
    rem -= num_parts;
    q += 1;
  }
  const int extra_before = (part_id < rem) ? part_id : rem;
  const int has_extra    = (part_id < rem) ? 1 : 0;
  hc1_range r;
  r.b = part_id * q + extra_before;
  r.e = r.b + q + has_extra;
  return r;
}

#define HC1_MAC1_2D(CW, WT, SG, IDX, ACC) do {                                   \
  const minifloat256 _wv = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS);    \
  (CW)[1] += 1;                                                                  \
  const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, 0);      \
  (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                                  \
  (ACC) = v_f8_mac_acc32_b(_wv, _xs, (ACC), 0);                                  \
} while (0)

#define HC1_MAC1_P128(CW, WT, SG, IDX, ACC) do {                                 \
  const minifloat256 _wv = (minifloat256)v_u8_ld_tnsr_partial_b((CW), (WT), 127, 0, SW_L0CS); \
  (CW)[1] += 1;                                                                  \
  const minifloat256 _xs = (minifloat256)v_u8_shuffle_b((SG), (IDX), 0, 0);      \
  (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                                  \
  (ACC) = v_f8_mac_acc32_b(_wv, _xs, (ACC), 0);                                  \
} while (0)

// Run 128-K-step FP8 MAC over 256 (or 128) output columns with 2-way accumulator interleaving.
static inline float256 hc1_f8_k128(uchar256 x_u8,
                                   int khalf,
                                   tensor w_f8,
                                   int5 cw,
                                   int is_full256) {
  const float64 zf = (float64)0.0f;
  float256 t0 = {zf, zf, zf, zf};
  float256 t1 = {zf, zf, zf, zf};

  #pragma clang loop unroll(disable)
  for (int g = 0; g < 4; ++g) {
    const uchar256 sg = hc1_bcast_u8_grp(x_u8, (khalf << 1) + (g >> 1), g & 1);
    uchar256 idx = (uchar256)(unsigned char)0x80u;
    if (is_full256 != 0) {
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 16; ++s) {
        HC1_MAC1_2D(cw, w_f8, sg, idx, t0);
        HC1_MAC1_2D(cw, w_f8, sg, idx, t1);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 16; ++s) {
        HC1_MAC1_P128(cw, w_f8, sg, idx, t0);
        HC1_MAC1_P128(cw, w_f8, sg, idx, t1);
      }
    }
  }
  return (float256){t0.v1 + t1.v1, t0.v2 + t1.v2, t0.v3 + t1.v3, t0.v4 + t1.v4};
}

typedef struct {
  uchar256 q8;
  float64  sc;
} hc1_q128;

// Quantize 128 linear FP32 values `(v0, v1)` -> 128 linear FP8_143 bytes in lower half of `uchar256`
// + replicated FP32 scale `sc` (`max(absmax / 240.0f, 1e-12f)`).
static inline hc1_q128 hc1_quant128_f8(float64 v0,
                                       float64 v1,
                                       uchar256 m4,
                                       uchar256 m2,
                                       uchar256 m1) {
  const float64 am  = hc1_san(hc1_red_max(v_f32_max_b(v_f32_abs_b(v0), v_f32_abs_b(v1)), m4, m2, m1));
  const float64 sc  = v_f32_max_b(am * HC1_INV_FP8_MAX, (float64)HC1_SCALE_FLOOR);
  const float64 isc = hc1_rcp_pos(sc);
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -HC1_FP8_MAX), HC1_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -HC1_FP8_MAX), HC1_FP8_MAX);
  const bfloat128 b0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
  const bfloat128 zb = (bfloat128)0.0bf;
  hc1_q128 res;
  res.q8 = (uchar256)convert_bfloat256_to_minifloat256((bfloat256){b0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  res.sc = sc;
  return res;
}

void main(tensor h_norm,
          tensor w_down_f8,
          tensor w_down_sc,
          tensor w_inj_bf16,
          tensor w_up_f8,
          tensor w_up_sc,
          tensor part_dn,
          tensor part_inj,
          tensor hc_dn_bf16,
          tensor hc_inj_out,
          tensor mixed_out,
          tensor tap_out,
          int mode,
          int H,
          int hc_rank,
          int num_k_splits,
          int flags,
          float silu_scale,
          float mean_scale) {
  const int rank_bad = (int)(hc_rank != 128) * (int)(hc_rank != 256);
  if ((unsigned int)mode > 1u || (flags & ~HC1_FLAGS_MASK) != 0 || rank_bad != 0 ||
      H <= 0 || (H & 255) != 0 || H > 0x1FFFFFFF ||
      num_k_splits <= 0 || num_k_splits > HC1_MAX_KSPLITS ||
      hc1_not_finite(silu_scale) != 0 || hc1_not_finite(mean_scale) != 0) {
    return;
  }

  const int H4       = H << 2;
  const int k_blks4  = H4 >> 7;
  const int n_up_blk = H4 >> 7;
  const int r_blks   = hc_rank >> 7; // 1 for 128, 2 for 256

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const float64 zf      = (float64)0.0f;
  const int compute_inj = ((flags & HC1_FLAG_COMPUTE_INJ) != 0) ? 1 : 0;

  // =========================================================================
  // Mode 0: 24/24-TPC K-Split Fused `w_down` (FP8-MAC) + `w_inj` (BF16)
  // =========================================================================
  if (mode == 0) {
    const uint64 lid      = read_lane_id_4b_b();
    const uint64 g8       = lid & 7u;
    const uint64 grp_bit  = (lid & 8u) << 2u;
    const uchar256 m4     = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
    const uchar256 m2     = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
    const uchar256 m1     = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
    const int sc_k_dim = (int)get_dim_size(w_down_sc, 1);
    int bad0 = (int)((int)get_dim_size(h_norm, 0) < H4) +
               (int)((int)get_dim_size(h_norm, 1) < 1) +
               (int)((int)get_dim_size(w_down_f8, 0) < hc_rank) +
               (int)((int)get_dim_size(w_down_f8, 1) < H4) +
               (int)((int)get_dim_size(w_down_sc, 0) < r_blks) +
               (int)(sc_k_dim != 1 && sc_k_dim < k_blks4) +
               (int)((int)get_dim_size(part_dn, 0) < hc_rank) +
               (int)((int)get_dim_size(part_dn, 1) < num_k_splits);
    if (compute_inj != 0) {
      bad0 += (int)((int)get_dim_size(w_inj_bf16, 0) < H4) +
              (int)((int)get_dim_size(w_inj_bf16, 1) < 4) +
              (int)((int)get_dim_size(part_inj, 0) < 4) +
              (int)((int)get_dim_size(part_inj, 1) < num_k_splits);
    }
    if (bad0 != 0) return;

    const int sp_b = s_i32_max(beg[0], 0);
    const int sp_e = s_i32_min(end[0], num_k_splits);
    if (sp_b >= sp_e) return;

    const int is_swz4    = ((flags & HC1_FLAG_WDN_SWZ4) != 0) ? 1 : 0;
    const int is_full256 = (hc_rank == 256) ? 1 : 0;

    #pragma clang loop unroll(disable)
    for (int sp = sp_b; sp < sp_e; ++sp) {
      const hc1_range kr = hc1_split_range(k_blks4, num_k_splits, sp);
      const int kb_b = kr.b;
      const int kb_e = kr.e;

      float256 dn_acc = {zf, zf, zf, zf};
      float64 inj0 = zf, inj1 = zf, inj2 = zf, inj3 = zf;

      #pragma clang loop unroll(disable)
      for (int kb = kb_b; kb < kb_e; ++kb) {
        const int k0 = kb << 7;
        const bfloat128 h_bf = v_bf16_ld_tnsr_b((int5){k0, 0, 0, 0, 0}, h_norm, 0);
        const float128 h_lin = convert_bfloat128_to_float128(h_bf, SW_LINEAR);
        const float64 h0 = hc1_san(h_lin.v1);
        const float64 h1 = hc1_san(h_lin.v2);

        if (compute_inj != 0) {
          const float128 h_nat = v_convert_bf16_to_f32_all_b(h_bf);
          const float128 w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k0, 0, 0, 0, 0}, w_inj_bf16, 0));
          const float128 w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k0, 1, 0, 0, 0}, w_inj_bf16, 0));
          const float128 w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k0, 2, 0, 0, 0}, w_inj_bf16, 0));
          const float128 w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k0, 3, 0, 0, 0}, w_inj_bf16, 0));
          inj0 = v_f32_mac_b(h_nat.v1, w0.v1, v_f32_mac_b(h_nat.v2, w0.v2, inj0, 0), 0);
          inj1 = v_f32_mac_b(h_nat.v1, w1.v1, v_f32_mac_b(h_nat.v2, w1.v2, inj1, 0), 0);
          inj2 = v_f32_mac_b(h_nat.v1, w2.v1, v_f32_mac_b(h_nat.v2, w2.v2, inj2, 0), 0);
          inj3 = v_f32_mac_b(h_nat.v1, w3.v1, v_f32_mac_b(h_nat.v2, w3.v2, inj3, 0), 0);
        }

        const hc1_q128 xq   = hc1_quant128_f8(h0, h1, m4, m2, m1);
        const uchar256 x_f8 = xq.q8;
        const float64 x_sc_v = xq.sc;
        const float256 blk  = hc1_f8_k128(x_f8, 0, w_down_f8, (int5){0, k0, 0, 0, 0}, is_full256);

        const int kb_sc = (sc_k_dim == 1) ? 0 : kb;
        const float w_s0 = s_f32_ld_g(gen_addr((int5){0, kb_sc, 0, 0, 0}, w_down_sc));
        const float w_s1 = (is_full256 != 0)
                               ? s_f32_ld_g(gen_addr((int5){1, kb_sc, 0, 0, 0}, w_down_sc))
                               : w_s0;
        const float64 s_lo = x_sc_v * w_s0;
        const float64 s_hi = x_sc_v * w_s1;
        if (is_swz4 != 0) {
          dn_acc.v1 = v_f32_mac_b(blk.v1, s_lo, dn_acc.v1, 0);
          dn_acc.v2 = v_f32_mac_b(blk.v2, s_lo, dn_acc.v2, 0);
          dn_acc.v3 = v_f32_mac_b(blk.v3, s_hi, dn_acc.v3, 0);
          dn_acc.v4 = v_f32_mac_b(blk.v4, s_hi, dn_acc.v4, 0);
        } else {
          const float64 sv = v_f32_sel_less_u32_b(lid, 32u, s_lo, s_hi);
          dn_acc.v1 = v_f32_mac_b(blk.v1, sv, dn_acc.v1, 0);
          dn_acc.v2 = v_f32_mac_b(blk.v2, sv, dn_acc.v2, 0);
          dn_acc.v3 = v_f32_mac_b(blk.v3, sv, dn_acc.v3, 0);
          dn_acc.v4 = v_f32_mac_b(blk.v4, sv, dn_acc.v4, 0);
        }
      }

      // Unzip to linear FP32 and store `part_dn [0..hc_rank-1, sp]`.
      const float256 zdn = (is_swz4 != 0) ? dn_acc : hc1_fixed_zip(dn_acc, lid);
      const float128 lo128 = hc1_eo_to_linear(zdn.v1, zdn.v2, lid);
      v_f32_st_tnsr((int5){0,   sp, 0, 0, 0}, part_dn, lo128.v1, 0);
      v_f32_st_tnsr((int5){64,  sp, 0, 0, 0}, part_dn, lo128.v2, 0);
      if (is_full256 != 0) {
        const float128 hi128 = hc1_eo_to_linear(zdn.v3, zdn.v4, lid);
        v_f32_st_tnsr((int5){128, sp, 0, 0, 0}, part_dn, hi128.v1, 0);
        v_f32_st_tnsr((int5){192, sp, 0, 0, 0}, part_dn, hi128.v2, 0);
      }

      if (compute_inj != 0) {
        const float64 r0 = hc1_red_add(inj0, m4, m2, m1);
        const float64 r1 = hc1_red_add(inj1, m4, m2, m1);
        const float64 r2 = hc1_red_add(inj2, m4, m2, m1);
        const float64 r3 = hc1_red_add(inj3, m4, m2, m1);
        const float64 p01 = v_f32_sel_eq_u32_b(lid, 0u, r0, r1);
        const float64 p23 = v_f32_sel_eq_u32_b(lid, 2u, r2, r3);
        const float64 out4 = v_f32_sel_less_u32_b(lid, 2u, p01, p23);
        v_f32_st_tnsr_partial((int5){0, sp, 0, 0, 0}, part_inj, out4, 3, 0, 0);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 1: 24/24-TPC Reduce + SiLU + FP8 Quant + `w_up` FP8-MAC + `hc_gmean`
  // =========================================================================
  const int from_part   = ((flags & HC1_FLAG_FROM_PARTIALS) != 0) ? 1 : 0;
  const int is_inter4   = ((flags & HC1_FLAG_WUP_INTERLEAVED4) != 0) ? 1 : 0;
  const int write_tap   = ((flags & HC1_FLAG_WRITE_TAP) != 0) ? 1 : 0;
  const int round_up_bf = ((flags & HC1_FLAG_ROUND_UP_BF16) != 0) ? 1 : 0;
  const int sc_k_up     = (int)get_dim_size(w_up_sc, 1);

  int bad1 = (int)((int)get_dim_size(h_norm, 0) < H4) +
             (int)((int)get_dim_size(h_norm, 1) < 1) +
             (int)((int)get_dim_size(w_up_sc, 0) < n_up_blk) +
             (int)(sc_k_up != 1 && sc_k_up < r_blks) +
             (int)((int)get_dim_size(mixed_out, 0) < H) +
             (int)((int)get_dim_size(mixed_out, 1) < 1) +
             write_tap * ((int)((int)get_dim_size(tap_out, 0) < H) +
                          (int)((int)get_dim_size(tap_out, 1) < 1));
  if (is_inter4 != 0) {
    bad1 += (int)((int)get_dim_size(w_up_f8, 0) < 256) +
            (int)((int)get_dim_size(w_up_f8, 1) < hc_rank) +
            (int)((int)get_dim_size(w_up_f8, 2) < (H >> 6));
  } else {
    bad1 += (int)((int)get_dim_size(w_up_f8, 0) < H4) +
            (int)((int)get_dim_size(w_up_f8, 1) < hc_rank);
  }
  if (from_part != 0) {
    bad1 += (int)((int)get_dim_size(part_dn, 0) < hc_rank) +
            (int)((int)get_dim_size(part_dn, 1) < num_k_splits);
    if (compute_inj != 0) {
      bad1 += (int)((int)get_dim_size(part_inj, 0) < 4) +
              (int)((int)get_dim_size(part_inj, 1) < num_k_splits) +
              (int)((int)get_dim_size(hc_inj_out, 0) < 4) +
              (int)((int)get_dim_size(hc_inj_out, 1) < 1);
    }
  } else {
    bad1 += (int)((int)get_dim_size(hc_dn_bf16, 0) < hc_rank) +
            (int)((int)get_dim_size(hc_dn_bf16, 1) < 1);
  }
  if (bad1 != 0) return;

  const int wg_limit = (is_inter4 != 0) ? (H >> 6) : (H >> 8);
  const int wg_b = s_i32_max(beg[0], 0);
  const int wg_e = s_i32_min(end[0], wg_limit);
  if (wg_b >= wg_e) return;

  // Step 1A: Optional inline `part_inj` reduction on workgroup 0 (ZERO extra barrier!).
  if (from_part != 0 && compute_inj != 0 && wg_b == 0) {
    float64 isum = zf;
    #pragma clang loop unroll(disable)
    for (int sp = 0; sp < num_k_splits; ++sp) {
      isum = isum + v_f32_ld_tnsr_partial_b((int5){0, sp, 0, 0, 0}, part_inj, 3, 0, 0);
    }
    const bfloat128 ibf = convert_float128_to_bfloat128((float128){isum, zf}, SW_LINEAR | SW_RHNE);
    v_bf16_st_tnsr_partial((int5){0, 0, 0, 0, 0}, hc_inj_out, ibf, 3, 0, 0);
  }

  // Step 1B: Reduce `part_dn` (or load `hc_dn_bf16`), apply SiLU(z * silu_scale), and quantize
  // dynamically to FP8_143 per 128-element K-block into ONE single `uchar256` VRF register!
  float64 dn0 = zf, dn1 = zf, dn2 = zf, dn3 = zf;
  if (from_part != 0) {
    #pragma clang loop unroll(disable)
    for (int sp = 0; sp < num_k_splits; ++sp) {
      dn0 = dn0 + v_f32_ld_tnsr_b((int5){0,  sp, 0, 0, 0}, part_dn, 0);
      dn1 = dn1 + v_f32_ld_tnsr_b((int5){64, sp, 0, 0, 0}, part_dn, 0);
      if (hc_rank == 256) {
        dn2 = dn2 + v_f32_ld_tnsr_b((int5){128, sp, 0, 0, 0}, part_dn, 0);
        dn3 = dn3 + v_f32_ld_tnsr_b((int5){192, sp, 0, 0, 0}, part_dn, 0);
      }
    }
  } else {
    const float128 f0 = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, hc_dn_bf16, 0), SW_LINEAR);
    dn0 = f0.v1;
    dn1 = f0.v2;
    if (hc_rank == 256) {
      const float128 f1 = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, hc_dn_bf16, 0), SW_LINEAR);
      dn2 = f1.v1;
      dn3 = f1.v2;
    }
  }

  // Apply SiLU(dn * silu_scale) in FP32 and quantize each 128-elem half to FP8_143.
  const uint64 lid_q     = read_lane_id_4b_b();
  const uint64 g8_q      = lid_q & 7u;
  const uint64 grp_bit_q = (lid_q & 8u) << 2u;
  const uchar256 m4      = (uchar256)((0x80u | grp_bit_q | (g8_q ^ 4u)) * 0x01010101u);
  const uchar256 m2      = (uchar256)((0x80u | grp_bit_q | (g8_q ^ 2u)) * 0x01010101u);
  const uchar256 m1      = (uchar256)((0x80u | grp_bit_q | (g8_q ^ 1u)) * 0x01010101u);
  const float64 z0 = hc1_san(dn0) * silu_scale;
  const float64 z1 = hc1_san(dn1) * silu_scale;
  const float64 y0 = z0 * hc1_sigmoid_f32(z0);
  const float64 y1 = z1 * hc1_sigmoid_f32(z1);

  float64 dn_sc0 = zf, dn_sc1 = zf;
  const float64 am0 = hc1_san(hc1_red_max(v_f32_max_b(v_f32_abs_b(y0), v_f32_abs_b(y1)), m4, m2, m1));
  dn_sc0 = v_f32_max_b(am0 * HC1_INV_FP8_MAX, (float64)HC1_SCALE_FLOOR);
  const float64 isc0 = hc1_rcp_pos(dn_sc0);
  const bfloat128 qbf0 = convert_float128_to_bfloat128(
      (float128){v_f32_min_b(v_f32_max_b(y0 * isc0, -HC1_FP8_MAX), HC1_FP8_MAX),
                 v_f32_min_b(v_f32_max_b(y1 * isc0, -HC1_FP8_MAX), HC1_FP8_MAX)},
      SW_LINEAR | SW_RHNE);

  bfloat128 qbf1 = (bfloat128)0.0bf;
  if (hc_rank == 256) {
    const float64 z2 = hc1_san(dn2) * silu_scale;
    const float64 z3 = hc1_san(dn3) * silu_scale;
    const float64 y2 = z2 * hc1_sigmoid_f32(z2);
    const float64 y3 = z3 * hc1_sigmoid_f32(z3);
    const float64 am1 = hc1_san(hc1_red_max(v_f32_max_b(v_f32_abs_b(y2), v_f32_abs_b(y3)), m4, m2, m1));
    dn_sc1 = v_f32_max_b(am1 * HC1_INV_FP8_MAX, (float64)HC1_SCALE_FLOOR);
    const float64 isc1 = hc1_rcp_pos(dn_sc1);
    qbf1 = convert_float128_to_bfloat128(
        (float128){v_f32_min_b(v_f32_max_b(y2 * isc1, -HC1_FP8_MAX), HC1_FP8_MAX),
                   v_f32_min_b(v_f32_max_b(y3 * isc1, -HC1_FP8_MAX), HC1_FP8_MAX)},
        SW_LINEAR | SW_RHNE);
  }
  const uchar256 dn_f8 = (uchar256)convert_bfloat256_to_minifloat256(
      (bfloat256){qbf0, qbf1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);

  const int h_blks128 = H >> 7;

  // Step 2A: 24/24-TPC 4-Stream Interleaved Fast Path (`grid = {H/64, 1, 1}`, ZERO zip shuffles!).
  if (is_inter4 != 0) {
    #pragma clang loop unroll(disable)
    for (int cb = wg_b; cb < wg_e; ++cb) {
      const int col  = cb << 6; // 64 columns per workgroup
      const int n128 = cb >> 1; // 128-col N-block index inside each stream
      float256 up_acc = {zf, zf, zf, zf};

      #pragma clang loop unroll(disable)
      for (int kb = 0; kb < r_blks; ++kb) {
        const float256 blk = hc1_f8_k128(dn_f8, kb, w_up_f8, (int5){0, kb << 7, cb, 0, 0}, 1);
        const int kb_sc = (sc_k_up == 1) ? 0 : kb;
        const float64 dsc = (kb == 0) ? dn_sc0 : dn_sc1;
        const float ws0 = s_f32_ld_g(gen_addr((int5){0 * h_blks128 + n128, kb_sc, 0, 0, 0}, w_up_sc));
        const float ws1 = s_f32_ld_g(gen_addr((int5){1 * h_blks128 + n128, kb_sc, 0, 0, 0}, w_up_sc));
        const float ws2 = s_f32_ld_g(gen_addr((int5){2 * h_blks128 + n128, kb_sc, 0, 0, 0}, w_up_sc));
        const float ws3 = s_f32_ld_g(gen_addr((int5){3 * h_blks128 + n128, kb_sc, 0, 0, 0}, w_up_sc));
        up_acc.v1 = v_f32_mac_b(blk.v1, dsc * ws0, up_acc.v1, 0);
        up_acc.v2 = v_f32_mac_b(blk.v2, dsc * ws1, up_acc.v2, 0);
        up_acc.v3 = v_f32_mac_b(blk.v3, dsc * ws2, up_acc.v3, 0);
        up_acc.v4 = v_f32_mac_b(blk.v4, dsc * ws3, up_acc.v4, 0);
      }

      float64 u0 = up_acc.v1, u1 = up_acc.v2, u2 = up_acc.v3, u3 = up_acc.v4;
      if (round_up_bf != 0) {
        const float128 r01 = convert_bfloat128_to_float128(
            convert_float128_to_bfloat128((float128){u0, u1}, SW_LINEAR | SW_RHNE), SW_LINEAR);
        const float128 r23 = convert_bfloat128_to_float128(
            convert_float128_to_bfloat128((float128){u2, u3}, SW_LINEAR | SW_RHNE), SW_LINEAR);
        u0 = r01.v1; u1 = r01.v2; u2 = r23.v1; u3 = r23.v2;
      }

      // Rolled 4-stream pure-VPU sigmoid + gmean accumulation (0 VRF spills!).
      float64 acc = zf;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < 4; ++s) {
        const float64 uv = (s == 0) ? u0 : ((s == 1) ? u1 : ((s == 2) ? u2 : u3));
        const float64 gv = hc1_sigmoid_f32(uv);
        const float64 hv = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){col + s * H, 0, 0, 0, 0}, h_norm, 63, 0, 0), SW_LINEAR).v1;
        acc = v_f32_mac_b(gv, hv, acc, 0);
      }
      acc = acc * mean_scale;

      const bfloat128 obf = convert_float128_to_bfloat128((float128){acc, zf}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, mixed_out, obf, 63, 0, 0);
      if (write_tap != 0) {
        v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, tap_out, obf, 63, 0, 0);
      }
    }
    return;
  }

  // Step 2B: Non-Repacked Linear `w_up_f8 [4*H, hc_rank]` Path (`grid = {H/256, 1, 1}`).
  #pragma clang loop unroll(disable)
  for (int tb = wg_b; tb < wg_e; ++tb) {
    const int col0 = tb << 8; // 256 columns per tile
    float64 out0 = zf, out1 = zf, out2 = zf, out3 = zf;

    #pragma clang loop unroll(disable)
    for (int s = 0; s < 4; ++s) {
      const int cs = col0 + s * H;
      const int n128_lo = cs >> 7;
      float256 up_acc = {zf, zf, zf, zf};

      const uint64 lid_l = read_lane_id_4b_b();
      #pragma clang loop unroll(disable)
      for (int kb = 0; kb < r_blks; ++kb) {
        const float256 blk = hc1_f8_k128(dn_f8, kb, w_up_f8, (int5){cs, kb << 7, 0, 0, 0}, 1);
        const int kb_sc = (sc_k_up == 1) ? 0 : kb;
        const float64 dsc = (kb == 0) ? dn_sc0 : dn_sc1;
        const float ws_lo = s_f32_ld_g(gen_addr((int5){n128_lo + 0, kb_sc, 0, 0, 0}, w_up_sc));
        const float ws_hi = s_f32_ld_g(gen_addr((int5){n128_lo + 1, kb_sc, 0, 0, 0}, w_up_sc));
        const float64 sv  = v_f32_sel_less_u32_b(lid_l, 32u, dsc * ws_lo, dsc * ws_hi);
        up_acc.v1 = v_f32_mac_b(blk.v1, sv, up_acc.v1, 0);
        up_acc.v2 = v_f32_mac_b(blk.v2, sv, up_acc.v2, 0);
        up_acc.v3 = v_f32_mac_b(blk.v3, sv, up_acc.v3, 0);
        up_acc.v4 = v_f32_mac_b(blk.v4, sv, up_acc.v4, 0);
      }

      const float256 zup = hc1_fixed_zip(up_acc, lid_l);
      float64 u0 = zup.v1, u1 = zup.v2, u2 = zup.v3, u3 = zup.v4;
      if (round_up_bf != 0) {
        const float128 r0 = v_convert_bf16_to_f32_all_b(
            convert_float128_to_bfloat128((float128){u0, u1}, SW_RHNE));
        const float128 r1 = v_convert_bf16_to_f32_all_b(
            convert_float128_to_bfloat128((float128){u2, u3}, SW_RHNE));
        u0 = r0.v1; u1 = r0.v2; u2 = r1.v1; u3 = r1.v2;
      }

      const float128 hn0 = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){cs,       0, 0, 0, 0}, h_norm, 0));
      const float128 hn1 = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){cs + 128, 0, 0, 0, 0}, h_norm, 0));
      #pragma clang loop unroll(disable)
      for (int p = 0; p < 4; ++p) {
        const float64 uv = (p == 0) ? u0 : ((p == 1) ? u1 : ((p == 2) ? u2 : u3));
        const float64 hv = (p == 0) ? hn0.v1 : ((p == 1) ? hn0.v2 : ((p == 2) ? hn1.v1 : hn1.v2));
        const float64 gv = hc1_sigmoid_f32(uv);
        if (p == 0) out0 = v_f32_mac_b(gv, hv, out0, 0);
        else if (p == 1) out1 = v_f32_mac_b(gv, hv, out1, 0);
        else if (p == 2) out2 = v_f32_mac_b(gv, hv, out2, 0);
        else out3 = v_f32_mac_b(gv, hv, out3, 0);
      }
    }

    const bfloat128 b_lo = convert_float128_to_bfloat128(
        (float128){out0 * mean_scale, out1 * mean_scale}, SW_RHNE);
    const bfloat128 b_hi = convert_float128_to_bfloat128(
        (float128){out2 * mean_scale, out3 * mean_scale}, SW_RHNE);
    v_bf16_st_tnsr((int5){col0,       0, 0, 0, 0}, mixed_out, b_lo, 0);
    v_bf16_st_tnsr((int5){col0 + 128, 0, 0, 0, 0}, mixed_out, b_hi, 0);
    if (write_tap != 0) {
      v_bf16_st_tnsr((int5){col0,       0, 0, 0, 0}, tap_out, b_lo, 0);
      v_bf16_st_tnsr((int5){col0 + 128, 0, 0, 0, 0}, tap_out, b_hi, 0);
    }
  }
}
