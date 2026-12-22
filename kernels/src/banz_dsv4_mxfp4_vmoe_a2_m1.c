// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC DeepSeek-V4.1 MXFP4 VMoE "A2" Mode 1 Kernel (W2 Down GEMV -> FP32)
// (`banz_dsv4_mxfp4_vmoe_a2_m1.c`).
//
// Split Mode-1 sibling of `banz_dsv4_mxfp4_vmoe_a2_m0.c` implementing the 3-VPU-op A2 inner loop
// over boot-repacked Q4 W2 weights (`K = 2304`: Segment 0 `L=8` [64 blocks] + Segment 1 `L=1`
// [8 blocks]):
//   - Zero `prep_scales16` overhead (eliminates ~300 VPU ops / 16 rows).
//   - 3 VPU ops per 256 weights in `dot4x1` (`| 0x80`, signed E4M3 LUT `shuffle`, `v_f8_mac_acc32_b`).
//   - Exact per-block FP32 post-segment scaling `2^(bs - 127)` (1 FP32 MAC for Seg0 + 1 FP32 MAC
//     for Seg1; zero subnormal mantissa loss across all 254 binades).
//   - Explicit tail-safe `seg_len == 1` path (zero out-of-bounds reads).
//   - Balanced 24-TPC N-tile + `VMOE_A2_FLAG_M1_SPLIT_REM` token-sliced remainder tile partition.
//
// Hardware Hygiene (Intel Gaudi 2 TPC):
//   - Strictly < 32 KiB .text (< 64 KiB cap), 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 compiler VLM spills (~56 KiB < 80 KiB Big VLM), NEVER SW_L0CS on stores or sub-256B loads.
//
// Tensor Bindings (9 tensors, dim 0 fastest):
//   0  x           BF16  [K=2304, max_slots, max_ae] SwiGLU mid activations from Mode 0
//   1  w           U8    [K/2=1152, N=5120, 1, E]    A2-repacked Q4 W2 weights
//   2  scale       U8    [K/32=72,  N=5120, 1, E]    original UE8M0 block scales (unmodified)
//   3  active_e    I32   [E_local]                   compacted active local expert ids
//   4  active_cnt  I32   [E_local]                   active token count per active expert
//   5  active_tok  I32   [max_slots, E_local]        routed token index per (slot, ae)
//   6  active_w    F32   [max_slots, E_local]        routing weight per (slot, ae)
//   7  meta_out    I32   [64]                        meta_out[0] = n_act
//   8  out         FP32  [N=5120, R]                 accumulated FP32 routed MoE partial
//
// Scalar SRFs (2):
//   SRF 0 (num_tokens): int  active batch rows R
//   SRF 1 (flags):      int  VMOE_A2_FLAG_* (ACCUM_Y, MUL_W_IN_MID, BALANCED_N | (n_tpc<<8), M1_SPLIT_REM)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp4_vmoe_a2_m1.c -o banz_dsv4_mxfp4_vmoe_a2_m1.o

#include "../common/banz_dsv4_vmoe_a2_common.h"

#define A2M1_Y_VECS        128   // 32.00 KiB FP32 y accumulators (up to 4 N-tiles x 32 tokens)
#define A2M1_K_TILES       9
#define A2M1_SEG0_TILES    8
#define A2M1_SEG1_TILES    1
#define A2M1_POOL_VECS     200   // 128 y + 4*9=36 x_fp8 + 18 BF16 tmp + 8 perm scratch = 190 <= 200 (50 KiB)
#define A2M1_X_BASE        128
#define A2M1_TMP_OFF       164
#define A2M1_PERM_SCR      184

static __local__ bfloat128 g_a2m1_pool[A2M1_POOL_VECS]; // 50.00 KiB
static __local__ uchar256  g_a2m1_xm[5];                // 1.25 KiB (0..2: xor 4,2,1; 3: dup; 4: seg1 scale shuf)
static __local__ float64   g_a2m1_ov[VMOE_A2_MAX_GRP];  // 1.00 KiB
static __local__ float64   g_a2m1_cxsc[VMOE_A2_MAX_GRP];// 1.00 KiB
// Total static VLM = 213 vecs = 53.25 KiB (< 80 KiB Big VLM, 0 spills).

static __local__ int       g_a2m1_n0[5];
static __local__ int       g_a2m1_yb[5];
static __local__ int       g_a2m1_tok[VMOE_A2_MAX_GRP];
static __local__ float     g_a2m1_rw[VMOE_A2_MAX_GRP];
static __local__ int       g_a2m1_hit[VMOE_A2_MAX_GRP + 1];
static __local__ int       g_a2m1_xoff[VMOE_A2_MAX_GRP];

// Quantize one BF16 `mid` row `x[:, slot_idx, ae]` (`K = 2304`) to linear FP8_143 with exact PoT
// `row_scale`, then permute Segment 0 (`L = 8`) in VLM (`Segment 1` is `L = 1` = identity!).
static inline void a2m1_cache_mid(tensor x, const int slot_idx, const int ae,
                                  const int dst_off, const int m_slot) {
  int5 cx = {0, slot_idx, ae, 0, 0};
  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < 18; ++v) {
    const bfloat128 raw = v_bf16_ld_tnsr_b(cx, x);
    const ushort128 ab  = (ushort128)raw & (unsigned short)0x7FFFu;
    const bfloat128 xv  = v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, raw, (bfloat128)(bf16)0.0f);
    g_a2m1_pool[A2M1_TMP_OFF + v] = xv;
    vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(xv));
    cx[0] += 128;
  }
  const float128 vf   = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax  = v_f32_max_b(vmoe_a2_all_max1(v_f32_max_b(vf.v1, vf.v2), 1, g_a2m1_xm), 1.0e-30f);
  const uint64 sc_b   = (((uint64)amax) - 0x03700001u) & 0x7F800000u;
  g_a2m1_cxsc[m_slot] = (float64)sc_b;
  const float64 inv_s = (float64)(0x7F000000u - sc_b);
  const bfloat128 inv_bf = convert_float128_to_bfloat128((float128){inv_s, inv_s}, SW_RHNE);

  #pragma clang loop unroll(disable)
  for (int t = 0; t < A2M1_K_TILES; ++t) {
    const bfloat128 xa = v_bf16_mul_b(g_a2m1_pool[A2M1_TMP_OFF + (t << 1)], inv_bf);
    const bfloat128 xb = v_bf16_mul_b(g_a2m1_pool[A2M1_TMP_OFF + (t << 1) + 1], inv_bf);
    g_a2m1_pool[dst_off + t] = (bfloat128)convert_bfloat256_to_minifloat256(
        (bfloat256){xa, xb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  }
  vmoe_a2_permute_segment_vlm(g_a2m1_pool, dst_off, A2M1_SEG0_TILES, A2M1_PERM_SCR);
}

// W2 Segment 0 (`L = 8`, 64 blocks `bs[0..63]`): all 4 of v1..v4 at lane q share `bs[q]`!
static inline float64 a2m1_load_seg0_scale(tensor scale, const int5 cs) {
  const uchar256 raw = v_u8_ld_tnsr_partial_b(cs, scale, 63, 0, 0);
  return vmoe_a2_ue8m0_to_f32(convert_uchar256_to_uint256(raw, SW_LINEAR).v1);
}

// W2 Segment 1 (`L = 1`, 8 blocks `bs[64..71]`): all 4 of v1..v4 at lane q share `bs[64 + (q >> 3)]`!
static inline float64 a2m1_load_seg1_scale(tensor scale, const int5 cs, const uchar256 m_seg1) {
  const uchar256 raw   = v_u8_ld_tnsr_partial_b(cs, scale, 7, 0, 0);
  const uchar256 dup_g = v_u8_mov_group_b(raw, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, raw);
  const uchar256 s64   = v_u8_shuffle_b(dup_g, m_seg1, 0, dup_g);
  return vmoe_a2_ue8m0_to_f32(convert_uchar256_to_uint256(s64, SW_LINEAR).v1);
}

static inline vmoe_a2_f4 a2m1_eval_w2(tensor w, tensor scale,
                                      const int is_4x1, const int is_1x4,
                                      const int x_off0, const int x_off1,
                                      const int x_off2, const int x_off3,
                                      const int5 at0, const uchar256 elut,
                                      const uchar256 m_seg1) {
  // Segment 0: tiles 0..7 (64 scale blocks)
  const vmoe_a2_a4 a0 =
      is_4x1 ? vmoe_a2_seg_dot4x1(w, g_a2m1_pool, x_off0, 0, A2M1_SEG0_TILES, at0, elut)
             : (is_1x4 ? vmoe_a2_seg_dot1x4(w, g_a2m1_pool, x_off0, x_off1, x_off2, x_off3,
                                            0, A2M1_SEG0_TILES, at0, elut)
                       : vmoe_a2_seg_dot2x2(w, g_a2m1_pool, x_off0, x_off1,
                                            0, A2M1_SEG0_TILES, at0, elut));
  int5 cs0 = at0; cs0[0] = 0;
  float64 t0, t1, t2, t3;
  if (is_4x1) {
    const float64 s0 = a2m1_load_seg0_scale(scale, cs0); cs0[1] += 1;
    const float64 s1 = a2m1_load_seg0_scale(scale, cs0); cs0[1] += 1;
    const float64 s2 = a2m1_load_seg0_scale(scale, cs0); cs0[1] += 1;
    const float64 s3 = a2m1_load_seg0_scale(scale, cs0);
    t0 = ((a0.a.v1 + a0.a.v2) + (a0.a.v3 + a0.a.v4)) * s0;
    t1 = ((a0.b.v1 + a0.b.v2) + (a0.b.v3 + a0.b.v4)) * s1;
    t2 = ((a0.c.v1 + a0.c.v2) + (a0.c.v3 + a0.c.v4)) * s2;
    t3 = ((a0.d.v1 + a0.d.v2) + (a0.d.v3 + a0.d.v4)) * s3;
  } else if (is_1x4) {
    const float64 s0 = a2m1_load_seg0_scale(scale, cs0);
    t0 = ((a0.a.v1 + a0.a.v2) + (a0.a.v3 + a0.a.v4)) * s0;
    t1 = ((a0.b.v1 + a0.b.v2) + (a0.b.v3 + a0.b.v4)) * s0;
    t2 = ((a0.c.v1 + a0.c.v2) + (a0.c.v3 + a0.c.v4)) * s0;
    t3 = ((a0.d.v1 + a0.d.v2) + (a0.d.v3 + a0.d.v4)) * s0;
  } else {
    const float64 s0 = a2m1_load_seg0_scale(scale, cs0); cs0[1] += 1;
    const float64 s1 = a2m1_load_seg0_scale(scale, cs0);
    t0 = ((a0.a.v1 + a0.a.v2) + (a0.a.v3 + a0.a.v4)) * s0;
    t1 = ((a0.b.v1 + a0.b.v2) + (a0.b.v3 + a0.b.v4)) * s0;
    t2 = ((a0.c.v1 + a0.c.v2) + (a0.c.v3 + a0.c.v4)) * s1;
    t3 = ((a0.d.v1 + a0.d.v2) + (a0.d.v3 + a0.d.v4)) * s1;
  }

  // Segment 1: tile 8 (8 scale blocks, explicit tail-safe seg_len == 1)
  const vmoe_a2_a4 a1 =
      is_4x1 ? vmoe_a2_seg_dot4x1(w, g_a2m1_pool, x_off0, A2M1_SEG0_TILES, A2M1_SEG1_TILES, at0, elut)
             : (is_1x4 ? vmoe_a2_seg_dot1x4(w, g_a2m1_pool, x_off0, x_off1, x_off2, x_off3,
                                            A2M1_SEG0_TILES, A2M1_SEG1_TILES, at0, elut)
                       : vmoe_a2_seg_dot2x2(w, g_a2m1_pool, x_off0, x_off1,
                                            A2M1_SEG0_TILES, A2M1_SEG1_TILES, at0, elut));
  int5 cs1 = at0; cs1[0] = 64;
  if (is_4x1) {
    const float64 s0 = a2m1_load_seg1_scale(scale, cs1, m_seg1); cs1[1] += 1;
    const float64 s1 = a2m1_load_seg1_scale(scale, cs1, m_seg1); cs1[1] += 1;
    const float64 s2 = a2m1_load_seg1_scale(scale, cs1, m_seg1); cs1[1] += 1;
    const float64 s3 = a2m1_load_seg1_scale(scale, cs1, m_seg1);
    t0 = v_f32_mac_b((a1.a.v1 + a1.a.v2) + (a1.a.v3 + a1.a.v4), s0, t0, 0);
    t1 = v_f32_mac_b((a1.b.v1 + a1.b.v2) + (a1.b.v3 + a1.b.v4), s1, t1, 0);
    t2 = v_f32_mac_b((a1.c.v1 + a1.c.v2) + (a1.c.v3 + a1.c.v4), s2, t2, 0);
    t3 = v_f32_mac_b((a1.d.v1 + a1.d.v2) + (a1.d.v3 + a1.d.v4), s3, t3, 0);
  } else if (is_1x4) {
    const float64 s0 = a2m1_load_seg1_scale(scale, cs1, m_seg1);
    t0 = v_f32_mac_b((a1.a.v1 + a1.a.v2) + (a1.a.v3 + a1.a.v4), s0, t0, 0);
    t1 = v_f32_mac_b((a1.b.v1 + a1.b.v2) + (a1.b.v3 + a1.b.v4), s0, t1, 0);
    t2 = v_f32_mac_b((a1.c.v1 + a1.c.v2) + (a1.c.v3 + a1.c.v4), s0, t2, 0);
    t3 = v_f32_mac_b((a1.d.v1 + a1.d.v2) + (a1.d.v3 + a1.d.v4), s0, t3, 0);
  } else {
    const float64 s0 = a2m1_load_seg1_scale(scale, cs1, m_seg1); cs1[1] += 1;
    const float64 s1 = a2m1_load_seg1_scale(scale, cs1, m_seg1);
    t0 = v_f32_mac_b((a1.a.v1 + a1.a.v2) + (a1.a.v3 + a1.a.v4), s0, t0, 0);
    t1 = v_f32_mac_b((a1.b.v1 + a1.b.v2) + (a1.b.v3 + a1.b.v4), s0, t1, 0);
    t2 = v_f32_mac_b((a1.c.v1 + a1.c.v2) + (a1.c.v3 + a1.c.v4), s1, t2, 0);
    t3 = v_f32_mac_b((a1.d.v1 + a1.d.v2) + (a1.d.v3 + a1.d.v4), s1, t3, 0);
  }

  return vmoe_a2_all_add4(t0, t1, t2, t3, g_a2m1_xm);
}

void main(tensor x, tensor w, tensor scale,
          tensor active_e, tensor active_cnt, tensor active_tok, tensor active_w,
          tensor meta_out, tensor out,
          int num_tokens, int flags) {
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int kb        = (int)get_dim_size(w, 0);
  const int n_dim     = (int)get_dim_size(w, 1);
  const int parts     = (int)get_dim_size(w, 2);
  const int e_local   = (int)get_dim_size(w, 3);
  const int out_d0    = (int)get_dim_size(out, 0);
  const int out_d1    = (int)get_dim_size(out, 1);
  const int x_d1      = (int)get_dim_size(x, 1);
  const int max_slots = s_i32_min((int)get_dim_size(active_tok, 0), x_d1);
  const int t_eff     = s_i32_min(num_tokens, s_i32_min(out_d1, VMOE_A2_MAX_T));
  const int n_tiles   = s_i32_min(n_dim, out_d0) >> 6;
  if (kb != 1152 || parts < 1 || (n_dim & 63) != 0 ||
      s_i32_min(s_i32_min(e_local, t_eff), s_i32_min(n_tiles, max_slots)) <= 0) {
    return;
  }

  const int n_act_raw = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, meta_out));
  const int n_act_cap = s_i32_min(e_local, (int)get_dim_size(x, 2));
  int n_act_eff       = s_i32_min(s_i32_max(n_act_raw, 0), n_act_cap);
  const int accum_y   = (flags & VMOE_A2_FLAG_ACCUM_Y) ? 1 : 0;
  if (n_act_eff <= 0) {
    if (accum_y) return;
    n_act_eff = 0;
  }

  const int w_cnt   = (flags & VMOE_A2_FLAG_BALANCED_N)
                          ? ((flags >> VMOE_A2_WORKER_CNT_SHIFT) & 0xFF)
                          : 0;
  const int want_rw = (flags & VMOE_A2_FLAG_MUL_W_IN_MID) ? 0 : 1;

  int nt_beg     = idx_start[0];
  int nt_end     = s_i32_min(idx_end[0], n_tiles);
  int m1_has_rem = 0, m1_rem_nt = 0, rem_tb = 0, rem_te = 0;

  if (w_cnt > 0) {
    const int w_id = idx_start[0];
    if ((unsigned int)w_id >= (unsigned int)w_cnt) return;
    const int q     = vmoe_a2_udiv_small(n_tiles, w_cnt);
    const int rem   = n_tiles - q * w_cnt;
    const int t_lim = (rem * 3 <= w_cnt) ? 96 : ((rem * 2 <= w_cnt) ? 85 : 0);
    if ((flags & VMOE_A2_FLAG_M1_SPLIT_REM) && rem > 0 && t_eff >= 2 && (q == 0 || t_eff <= t_lim)) {
      nt_beg = w_id * q;
      nt_end = nt_beg + q;
      int grp = 0, grp_beg = 0, grp_end = 0, acc_g = 0;
      #pragma clang loop unroll(disable)
      for (int g_i = 0; g_i < rem; ++g_i) {
        acc_g += w_cnt;
        #pragma clang loop unroll(disable)
        while (acc_g >= rem) { acc_g -= rem; ++grp_end; }
        if (w_id < grp_end) { grp = g_i; break; }
        grp_beg = grp_end;
      }
      m1_rem_nt = q * w_cnt + grp;
      const int grp_sz = grp_end - grp_beg;
      const int sub    = w_id - grp_beg;
      #pragma clang loop unroll(disable)
      for (int sd = 0; sd < 2; ++sd) {
        const int tv = vmoe_a2_udiv_small((sub + sd) * t_eff, grp_sz);
        if (sd == 0) rem_tb = tv; else rem_te = tv;
      }
      m1_has_rem = (rem_tb < rem_te) ? 1 : 0;
    } else {
      nt_beg = w_id * q + s_i32_min(w_id, rem);
      nt_end = nt_beg + q + ((w_id < rem) ? 1 : 0);
    }
  }
  if (nt_beg >= nt_end && !m1_has_rem) return;

  const uchar256 lid8 = (uchar256)read_lane_id_1b_b();
  const uchar256 elut = vmoe_a2_build_signed_e4m3_lut(lid8);
  {
    const uint64 lid4 = read_lane_id_4b_b();
    const uint64 l_hi = 0x80u | ((lid4 & 8u) << 2u);
    const uint64 l_lo = lid4 & 7u;
    g_a2m1_xm[0] = (uchar256)((l_hi | (l_lo ^ 4u)) * 0x01010101u);
    g_a2m1_xm[1] = (uchar256)((l_hi | (l_lo ^ 2u)) * 0x01010101u);
    g_a2m1_xm[2] = (uchar256)((l_hi | (l_lo ^ 1u)) * 0x01010101u);
    g_a2m1_xm[3] = g_a2m1_xm[2];
    // Segment 1 scale replication mask inside DG0:
    //   group 0 (lanes 0..31):  0x80 | (lane >> 3)            -> bs[64 + 0..3] each 8x
    //   group 1 (lanes 32..63): 0x80 | (4 + ((lane&31) >> 3)) -> bs[64 + 4..7] each 8x
    const uchar256 in_g     = lid8 & (unsigned char)31u;
    const uchar256 half_off = v_u8_sel_eq_u8_b(
        lid8 & (unsigned char)32u, (unsigned char)0u, (unsigned char)0u, (unsigned char)4u);
    g_a2m1_xm[4] = (unsigned char)0x80u | (half_off + (in_g >> (unsigned char)3u));
  }
  const uchar256 m_seg1 = g_a2m1_xm[4];
  const int64 lid       = (int64)read_lane_id_4b_b();
  const int blk_lim     = (nt_beg < nt_end) ? nt_end : (nt_beg + 1);

  #pragma clang loop unroll(disable)
  for (int blk_beg = nt_beg; blk_beg < blk_lim;) {
    const int blk_rem  = (m1_has_rem && blk_beg == nt_beg) ? 1 : 0;
    const int blk_step = (t_eff <= (blk_rem ? 24 : 32))
                             ? 4
                             : ((t_eff <= (blk_rem ? 32 : 42))
                                    ? 3
                                    : ((t_eff <= (blk_rem ? 42 : 64)) ? 2 : 1));
    const int blk_end = (nt_beg < nt_end) ? s_i32_min(blk_beg + blk_step, nt_end) : blk_beg;
    const int blk_nt  = blk_end - blk_beg;
    const int bi_tot  = blk_nt + blk_rem;

    {
      const float64 zf = (float64)0.0f;
      int y_off = 0;
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < bi_tot; ++bi) {
        const int is_r = (blk_rem && bi == blk_nt) ? 1 : 0;
        const int n0_y = (is_r ? m1_rem_nt : (blk_beg + bi)) << 6;
        const int tb   = is_r ? rem_tb : 0;
        const int te   = is_r ? rem_te : t_eff;
        g_a2m1_n0[bi] = n0_y;
        g_a2m1_yb[bi] = y_off - tb;
        #pragma clang loop unroll(disable)
        for (int t = tb; t < te; ++t) {
          g_a2m1_pool[y_off++] = (bfloat128)(
              accum_y ? v_f32_ld_tnsr_b((int5){n0_y, t, 0, 0, 0}, out) : zf);
        }
      }
    }

    #pragma clang loop unroll(disable)
    for (int ae = 0; ae < n_act_eff; ++ae) {
      const int e       = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_e));
      const int cnt_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
      if ((unsigned int)e >= (unsigned int)e_local || cnt_raw <= 0) continue;
      const int cnt = s_i32_min(cnt_raw, max_slots);

      #pragma clang loop unroll(disable)
      for (int s = 0; s < cnt;) {
        const int rem_s = cnt - s;
        const int g     = (rem_s >= VMOE_A2_MAX_GRP) ? VMOE_A2_MAX_GRP : rem_s;
        int rem_hit_cnt = 0;

        g_a2m1_xoff[0] = A2M1_X_BASE; g_a2m1_xoff[1] = A2M1_X_BASE;
        g_a2m1_xoff[2] = A2M1_X_BASE; g_a2m1_xoff[3] = A2M1_X_BASE;
        g_a2m1_hit[0]  = 0; g_a2m1_hit[1] = 0; g_a2m1_hit[2] = 0; g_a2m1_hit[3] = 0;

        #pragma clang loop unroll(disable)
        for (int m = 0; m < g; ++m) {
          const int tok_raw = s_i32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_tok));
          const int tok     = ((unsigned int)tok_raw < (unsigned int)t_eff) ? tok_raw : -1;
          g_a2m1_tok[m] = tok;
          g_a2m1_rw[m]  = want_rw ? s_f32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_w)) : 1.0f;
          if (tok >= 0) {
            const int xoff = A2M1_X_BASE + m * A2M1_K_TILES;
            g_a2m1_xoff[m] = xoff;
            if (blk_rem && tok >= rem_tb && tok < rem_te) {
              g_a2m1_hit[rem_hit_cnt++] = m;
            }
            a2m1_cache_mid(x, s + m, ae, xoff, m);
          }
        }

        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < bi_tot; ++bi) {
          const int is_rem_it = (blk_rem && bi == blk_nt) ? 1 : 0;
          if (is_rem_it && rem_hit_cnt == 0) continue;
          const int n0    = g_a2m1_n0[bi];
          const int g_eff = is_rem_it ? rem_hit_cnt : g;
          const float64 zf = (float64)0.0f;
          g_a2m1_ov[0] = zf; g_a2m1_ov[1] = zf; g_a2m1_ov[2] = zf; g_a2m1_ov[3] = zf;

          const int is_4x1 = (g_eff == 1);
          const int is_1x4 = (g_eff >= 3);
          const int k_step = is_4x1 ? 4 : (is_1x4 ? 1 : 2);
          const int x_off0 = g_a2m1_xoff[is_rem_it ? g_a2m1_hit[0] : 0];
          const int x_off1 = g_a2m1_xoff[is_rem_it ? g_a2m1_hit[1] : 1];
          const int x_off2 = g_a2m1_xoff[is_rem_it ? g_a2m1_hit[2] : 2];
          const int x_off3 = g_a2m1_xoff[is_rem_it ? g_a2m1_hit[3] : 3];

          #pragma clang loop unroll(disable)
          for (int k = 0; k < 64; k += k_step) {
            const int5 a0 = {0, n0 + k, 0, e, 0};
            const vmoe_a2_f4 red = a2m1_eval_w2(
                w, scale, is_4x1, is_1x4, x_off0, x_off1, x_off2, x_off3, a0, elut, m_seg1);
            if (is_1x4) {
              g_a2m1_ov[0] = v_f32_sel_eq_i32_b(lid, k, red.a, g_a2m1_ov[0]);
              g_a2m1_ov[1] = v_f32_sel_eq_i32_b(lid, k, red.b, g_a2m1_ov[1]);
              g_a2m1_ov[2] = v_f32_sel_eq_i32_b(lid, k, red.c, g_a2m1_ov[2]);
              g_a2m1_ov[3] = v_f32_sel_eq_i32_b(lid, k, red.d, g_a2m1_ov[3]);
            } else if (is_4x1) {
              const float64 p01 = v_f32_sel_eq_i32_b(lid, k,     red.a, red.b);
              const float64 p23 = v_f32_sel_eq_i32_b(lid, k + 2, red.c, red.d);
              const float64 p03 = v_f32_sel_less_i32_b(lid, k + 2, p01, p23);
              g_a2m1_ov[0] = v_f32_sel_eq_i32_b(lid & (~3), k, p03, g_a2m1_ov[0]);
            } else {
              const int64 lid_q2 = lid & (~1);
              const float64 t0 = v_f32_sel_eq_i32_b(lid, k, red.a, red.c);
              const float64 t1 = v_f32_sel_eq_i32_b(lid, k, red.b, red.d);
              g_a2m1_ov[0] = v_f32_sel_eq_i32_b(lid_q2, k, t0, g_a2m1_ov[0]);
              g_a2m1_ov[1] = v_f32_sel_eq_i32_b(lid_q2, k, t1, g_a2m1_ov[1]);
            }
          }

          const int y_base = g_a2m1_yb[bi];
          #pragma clang loop unroll(disable)
          for (int m = 0; m < g_eff; ++m) {
            const int sm  = is_rem_it ? g_a2m1_hit[m] : m;
            const int tok = g_a2m1_tok[sm];
            if (tok >= 0) {
              const float64 ov = g_a2m1_ov[m] * g_a2m1_cxsc[sm];
              const int yi     = y_base + tok;
              g_a2m1_pool[yi]  = (bfloat128)v_f32_mac_b(
                  ov, g_a2m1_rw[sm], (float64)g_a2m1_pool[yi], 0);
            }
          }
        }
        s += g;
      }
    }

    int y_off = 0;
    #pragma clang loop unroll(disable)
    for (int bi = 0; bi < bi_tot; ++bi) {
      const int is_r = (blk_rem && bi == blk_nt) ? 1 : 0;
      const int n0_y = g_a2m1_n0[bi];
      const int tb   = is_r ? rem_tb : 0;
      const int te   = is_r ? rem_te : t_eff;
      #pragma clang loop unroll(disable)
      for (int t = tb; t < te; ++t) {
        v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, (float64)g_a2m1_pool[y_off++]);
      }
    }
    blk_beg = (nt_beg < nt_end) ? blk_end : blk_lim;
  }
}
