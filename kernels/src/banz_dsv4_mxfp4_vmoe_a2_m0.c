// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC DeepSeek-V4.1 MXFP4 VMoE "A2" Mode 0 Kernel (W13 + Exact SwiGLU + Q32)
// (`banz_dsv4_mxfp4_vmoe_a2_m0.c`).
//
// Split Mode-0 sibling of `banz_dsv4_mxfp4_vmoe_a2_m1.c` implementing the 3-VPU-op A2 inner loop
// over boot-repacked Q4 weights (`K = 5120`: Segment 0 `L=16` [128 blocks] + Segment 1 `L=4`
// [32 blocks]):
//   - Zero `prep_scales16` overhead (eliminates ~300 VPU ops / 16 rows).
//   - 3 VPU ops per 256 weights in `dot4x1` (`| 0x80`, signed E4M3 LUT `shuffle`, `v_f8_mac_acc32_b`).
//   - Exact per-block FP32 post-segment scaling `2^(bs - 127)` (zero subnormal mantissa loss across
//     all 254 binades; `bs == 0` -> `2^-127`, `bs == 255` -> NaN).
//   - Exact pure-VPU SwiGLU via `TPC_EXP_NEG_F32_PAIR` + 3-step NR (`<= 8.86e-8` rel error, 0 LUTs)
//     followed by bit-exact block-32 E4M3FN UE8M0 fake-quant (`dsv4_q32_exp` + `dsv4_q32_half`).
//   - Zero non-atomic hot-counter stores; 100% cacheline-disjoint 24-TPC cost-weighted partition.
//
// Hardware Hygiene (Intel Gaudi 2 TPC):
//   - Strictly < 32 KiB .text (< 64 KiB cap), 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 compiler VLM spills (~62 KiB < 80 KiB Big VLM), NEVER SW_L0CS on stores or sub-256B loads.
//
// Tensor Bindings (9 tensors, dim 0 fastest):
//   0  x           BF16  [K=5120, R]             FFN act_quant input activations
//   1  w           U8    [K/2=2560, N=2304, 2, E] A2-repacked Q4 weights (part 0=w1, part 1=w3)
//   2  scale       U8    [K/32=160, N=2304, 2, E] original UE8M0 block scales (unmodified)
//   3  active_e    I32   [E_local]               compacted active local expert ids
//   4  active_cnt  I32   [E_local]               active token count per active expert
//   5  active_tok  I32   [max_slots, E_local]    routed token index per (slot, ae)
//   6  active_w    F32   [max_slots, E_local]    routing weight per (slot, ae)
//   7  meta_out    I32   [64]                    meta_out[0] = n_act
//   8  out         BF16  [N=2304, max_slots, max_ae] SwiGLU + Q32 mid activations
//
// Scalar SRFs (3):
//   SRF 0 (num_tokens):   int    active batch rows R
//   SRF 1 (flags):        int    VMOE_A2_FLAG_* (Q32_ACT, MUL_W_IN_MID, BALANCED_N | (n_tpc << 8))
//   SRF 2 (swiglu_limit): float  SwiGLU clamp limit (10.0f; <= 0 disables)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp4_vmoe_a2_m0.c -o banz_dsv4_mxfp4_vmoe_a2_m0.o

#include "../common/banz_dsv4_vmoe_a2_common.h"

#define A2M0_K_TILES       20
#define A2M0_SEG0_TILES    16
#define A2M0_SEG1_TILES    4
#define A2M0_POOL_VECS     224   // 8 cached tokens * 20 = 160 + 40 BF16 tmp + 16 perm scratch = 216 <= 224 (56 KiB)
#define A2M0_TMP_OFF       160
#define A2M0_PERM_SCR      200

static __local__ bfloat128 g_a2m0_pool[A2M0_POOL_VECS]; // 56.00 KiB
static __local__ uchar256  g_a2m0_xm[5];                // 1.25 KiB (0..2: xor 4,2,1; 3: dup of 2; 4: seg1 scale shuf)
static __local__ float64   g_a2m0_ov[VMOE_A2_MAX_GRP];  // 1.00 KiB
static __local__ float64   g_a2m0_cxsc[VMOE_A2_CACHE_SLOTS]; // 2.00 KiB
// Total static VLM = 241 vecs = 60.25 KiB (< 80 KiB Big VLM, 0 spills).

static __local__ int       g_a2m0_tok[VMOE_A2_MAX_GRP];
static __local__ float     g_a2m0_rw[VMOE_A2_MAX_GRP];
static __local__ int       g_a2m0_xoff[VMOE_A2_MAX_GRP];
static __local__ int       g_a2m0_ctok[VMOE_A2_CACHE_SLOTS];
static __local__ int       g_a2m0_cost[384];

// Quantize one BF16 activation row `x[:, tok]` (`K = 5120`) to linear FP8_143 with exact PoT
// `row_scale`, then permute Segment 0 (`L = 16`) and Segment 1 (`L = 4`) in VLM to A2 order.
static inline void a2m0_cache_tok(tensor x, const int tok, const int dst_off, const int slot) {
  int5 cx = {0, tok, 0, 0, 0};
  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < 40; ++v) {
    const bfloat128 raw = v_bf16_ld_tnsr_b(cx, x);
    const ushort128 ab  = (ushort128)raw & (unsigned short)0x7FFFu;
    const bfloat128 xv  = v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, raw, (bfloat128)(bf16)0.0f);
    g_a2m0_pool[A2M0_TMP_OFF + v] = xv;
    vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(xv));
    cx[0] += 128;
  }
  const float128 vf   = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax  = v_f32_max_b(vmoe_a2_all_max1(v_f32_max_b(vf.v1, vf.v2), 1, g_a2m0_xm), 1.0e-30f);
  const uint64 sc_b   = (((uint64)amax) - 0x03700001u) & 0x7F800000u;
  g_a2m0_cxsc[slot]   = (float64)sc_b;
  const float64 inv_s = (float64)(0x7F000000u - sc_b);
  const bfloat128 inv_bf = convert_float128_to_bfloat128((float128){inv_s, inv_s}, SW_RHNE);

  #pragma clang loop unroll(disable)
  for (int t = 0; t < A2M0_K_TILES; ++t) {
    const bfloat128 xa = v_bf16_mul_b(g_a2m0_pool[A2M0_TMP_OFF + (t << 1)], inv_bf);
    const bfloat128 xb = v_bf16_mul_b(g_a2m0_pool[A2M0_TMP_OFF + (t << 1) + 1], inv_bf);
    g_a2m0_pool[dst_off + t] = (bfloat128)convert_bfloat256_to_minifloat256(
        (bfloat256){xa, xb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  }
  vmoe_a2_permute_segment_vlm(g_a2m0_pool, dst_off, A2M0_SEG0_TILES, A2M0_PERM_SCR);
  vmoe_a2_permute_segment_vlm(g_a2m0_pool, dst_off + A2M0_SEG0_TILES, A2M0_SEG1_TILES, A2M0_PERM_SCR);
}

// Apply W13 Segment 0 (`L=16`, 128 blocks) exact FP32 block scales to one `float256` accumulator:
//   acc.v1/v2 share `bs[2*q]`, acc.v3/v4 share `bs[2*q + 1]` -> only 2 FP32 MACs!
static inline float64 a2m0_scale_seg0_one(tensor scale, const int5 cs, const float256 acc) {
  const uchar256 raw  = v_u8_ld_tnsr_partial_b(cs, scale, 127, 0, 0);
  const ushort256 u16 = convert_uchar256_to_ushort256(raw, 0);
  const uint64 u_ev   = convert_ushort128_to_uint128(u16.v1, SW_LINEAR).v1;
  const uint64 u_od   = convert_ushort128_to_uint128(u16.v2, SW_LINEAR).v1;
  const float64 s_ev  = vmoe_a2_ue8m0_to_f32(u_ev);
  const float64 s_od  = vmoe_a2_ue8m0_to_f32(u_od);
  const float64 p_ev  = acc.v1 + acc.v2;
  const float64 p_od  = acc.v3 + acc.v4;
  return v_f32_mac_b(p_od, s_od, p_ev * s_ev, 0);
}

// Apply W13 Segment 1 (`L=4`, 32 blocks `bs[128..159]`) exact FP32 block scale to one `float256`:
//   all 4 of v1..v4 at lane q share `bs[128 + (q >> 1)]` -> only 1 FP32 MAC!
static inline float64 a2m0_scale_seg1_one(tensor scale, const int5 cs, const float256 acc,
                                          const float64 tot, const uchar256 m_seg1) {
  const uchar256 raw = v_u8_ld_tnsr_partial_b(cs, scale, 31, 0, 0);
  // Copy group 0 (bytes 0..31) into group 1 (bytes 32..63) inside DG0, then duplicate each byte 2x.
  const uchar256 dup_g = v_u8_mov_group_b(raw, 0xFFFFFFFFu,
                                          SW_GROUP1_EN | SW_DUAL_GROUP0_EN, raw);
  const uchar256 s64   = v_u8_shuffle_b(dup_g, m_seg1, 0, dup_g);
  const uint64 u32     = convert_uchar256_to_uint256(s64, SW_LINEAR).v1;
  const float64 s_blk  = vmoe_a2_ue8m0_to_f32(u32);
  const float64 p_sum  = (acc.v1 + acc.v2) + (acc.v3 + acc.v4);
  return v_f32_mac_b(p_sum, s_blk, tot, 0);
}

// Compute 4 rows (4x1), 2x2 rows/tokens (2x2), or 1 row x 4 tokens (1x4) across both W13 segments.
static inline vmoe_a2_f4 a2m0_eval_w13(tensor w, tensor scale,
                                       const int is_4x1, const int is_1x4,
                                       const int x_off0, const int x_off1,
                                       const int x_off2, const int x_off3,
                                       const int5 at0, const uchar256 elut,
                                       const uchar256 m_seg1) {
  // Segment 0: tiles 0..15 (128 scale blocks)
  const vmoe_a2_a4 a0 =
      is_4x1 ? vmoe_a2_seg_dot4x1(w, g_a2m0_pool, x_off0, 0, A2M0_SEG0_TILES, at0, elut)
             : (is_1x4 ? vmoe_a2_seg_dot1x4(w, g_a2m0_pool, x_off0, x_off1, x_off2, x_off3,
                                            0, A2M0_SEG0_TILES, at0, elut)
                       : vmoe_a2_seg_dot2x2(w, g_a2m0_pool, x_off0, x_off1,
                                            0, A2M0_SEG0_TILES, at0, elut));
  int5 cs0 = at0; cs0[0] = 0;
  float64 t0, t1, t2, t3;
  if (is_4x1) {
    t0 = a2m0_scale_seg0_one(scale, cs0, a0.a); cs0[1] += 1;
    t1 = a2m0_scale_seg0_one(scale, cs0, a0.b); cs0[1] += 1;
    t2 = a2m0_scale_seg0_one(scale, cs0, a0.c); cs0[1] += 1;
    t3 = a2m0_scale_seg0_one(scale, cs0, a0.d);
  } else if (is_1x4) {
    const uchar256 raw  = v_u8_ld_tnsr_partial_b(cs0, scale, 127, 0, 0);
    const ushort256 u16 = convert_uchar256_to_ushort256(raw, 0);
    const float64 s_ev  = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u16.v1, SW_LINEAR).v1);
    const float64 s_od  = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u16.v2, SW_LINEAR).v1);
    t0 = v_f32_mac_b(a0.a.v3 + a0.a.v4, s_od, (a0.a.v1 + a0.a.v2) * s_ev, 0);
    t1 = v_f32_mac_b(a0.b.v3 + a0.b.v4, s_od, (a0.b.v1 + a0.b.v2) * s_ev, 0);
    t2 = v_f32_mac_b(a0.c.v3 + a0.c.v4, s_od, (a0.c.v1 + a0.c.v2) * s_ev, 0);
    t3 = v_f32_mac_b(a0.d.v3 + a0.d.v4, s_od, (a0.d.v1 + a0.d.v2) * s_ev, 0);
  } else {
    const uchar256 r0   = v_u8_ld_tnsr_partial_b(cs0, scale, 127, 0, 0); cs0[1] += 1;
    const uchar256 r1   = v_u8_ld_tnsr_partial_b(cs0, scale, 127, 0, 0);
    const ushort256 u0  = convert_uchar256_to_ushort256(r0, 0);
    const ushort256 u1  = convert_uchar256_to_ushort256(r1, 0);
    const float64 s0e   = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u0.v1, SW_LINEAR).v1);
    const float64 s0o   = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u0.v2, SW_LINEAR).v1);
    const float64 s1e   = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u1.v1, SW_LINEAR).v1);
    const float64 s1o   = vmoe_a2_ue8m0_to_f32(convert_ushort128_to_uint128(u1.v2, SW_LINEAR).v1);
    t0 = v_f32_mac_b(a0.a.v3 + a0.a.v4, s0o, (a0.a.v1 + a0.a.v2) * s0e, 0);
    t1 = v_f32_mac_b(a0.b.v3 + a0.b.v4, s0o, (a0.b.v1 + a0.b.v2) * s0e, 0);
    t2 = v_f32_mac_b(a0.c.v3 + a0.c.v4, s1o, (a0.c.v1 + a0.c.v2) * s1e, 0);
    t3 = v_f32_mac_b(a0.d.v3 + a0.d.v4, s1o, (a0.d.v1 + a0.d.v2) * s1e, 0);
  }

  // Segment 1: tiles 16..19 (32 scale blocks)
  const vmoe_a2_a4 a1 =
      is_4x1 ? vmoe_a2_seg_dot4x1(w, g_a2m0_pool, x_off0, A2M0_SEG0_TILES, A2M0_SEG1_TILES, at0, elut)
             : (is_1x4 ? vmoe_a2_seg_dot1x4(w, g_a2m0_pool, x_off0, x_off1, x_off2, x_off3,
                                            A2M0_SEG0_TILES, A2M0_SEG1_TILES, at0, elut)
                       : vmoe_a2_seg_dot2x2(w, g_a2m0_pool, x_off0, x_off1,
                                            A2M0_SEG0_TILES, A2M0_SEG1_TILES, at0, elut));
  int5 cs1 = at0; cs1[0] = 128;
  if (is_4x1) {
    t0 = a2m0_scale_seg1_one(scale, cs1, a1.a, t0, m_seg1); cs1[1] += 1;
    t1 = a2m0_scale_seg1_one(scale, cs1, a1.b, t1, m_seg1); cs1[1] += 1;
    t2 = a2m0_scale_seg1_one(scale, cs1, a1.c, t2, m_seg1); cs1[1] += 1;
    t3 = a2m0_scale_seg1_one(scale, cs1, a1.d, t3, m_seg1);
  } else if (is_1x4) {
    const uchar256 raw   = v_u8_ld_tnsr_partial_b(cs1, scale, 31, 0, 0);
    const uchar256 dup_g = v_u8_mov_group_b(raw, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, raw);
    const float64 s_blk  = vmoe_a2_ue8m0_to_f32(
        convert_uchar256_to_uint256(v_u8_shuffle_b(dup_g, m_seg1, 0, dup_g), SW_LINEAR).v1);
    t0 = v_f32_mac_b((a1.a.v1 + a1.a.v2) + (a1.a.v3 + a1.a.v4), s_blk, t0, 0);
    t1 = v_f32_mac_b((a1.b.v1 + a1.b.v2) + (a1.b.v3 + a1.b.v4), s_blk, t1, 0);
    t2 = v_f32_mac_b((a1.c.v1 + a1.c.v2) + (a1.c.v3 + a1.c.v4), s_blk, t2, 0);
    t3 = v_f32_mac_b((a1.d.v1 + a1.d.v2) + (a1.d.v3 + a1.d.v4), s_blk, t3, 0);
  } else {
    const uchar256 r0 = v_u8_ld_tnsr_partial_b(cs1, scale, 31, 0, 0); cs1[1] += 1;
    const uchar256 r1 = v_u8_ld_tnsr_partial_b(cs1, scale, 31, 0, 0);
    const uchar256 d0 = v_u8_mov_group_b(r0, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, r0);
    const uchar256 d1 = v_u8_mov_group_b(r1, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, r1);
    const float64 s0  = vmoe_a2_ue8m0_to_f32(
        convert_uchar256_to_uint256(v_u8_shuffle_b(d0, m_seg1, 0, d0), SW_LINEAR).v1);
    const float64 s1  = vmoe_a2_ue8m0_to_f32(
        convert_uchar256_to_uint256(v_u8_shuffle_b(d1, m_seg1, 0, d1), SW_LINEAR).v1);
    t0 = v_f32_mac_b((a1.a.v1 + a1.a.v2) + (a1.a.v3 + a1.a.v4), s0, t0, 0);
    t1 = v_f32_mac_b((a1.b.v1 + a1.b.v2) + (a1.b.v3 + a1.b.v4), s0, t1, 0);
    t2 = v_f32_mac_b((a1.c.v1 + a1.c.v2) + (a1.c.v3 + a1.c.v4), s1, t2, 0);
    t3 = v_f32_mac_b((a1.d.v1 + a1.d.v2) + (a1.d.v3 + a1.d.v4), s1, t3, 0);
  }

  return vmoe_a2_all_add4(t0, t1, t2, t3, g_a2m0_xm);
}

// Exact Mode 0 SwiGLU epilogue using `TPC_EXP_NEG_F32_PAIR` + 3-step NR (<= 8.86e-8 rel error,
// 0 SFU LUTs) + bit-exact block-32 E4M3FN UE8M0 fake-quant -> BF16.
static inline bfloat128 a2m0_swiglu_bf16(float64 g, float64 u,
                                         const float rw, const float lim, const int flags) {
  g = v_f32_min_b(g, lim);
  const float64 u_cl = v_f32_min_b(v_f32_max_b(u, -lim), lim);
  const float64 uw   = u_cl * rw;
  const uint64 g_abs = (uint64)g & 0x7FFFFFFFu;
  float64 e, e_unused;
  TPC_EXP_NEG_F32_PAIR(-(float64)g_abs, (float64)0.0f, e, e_unused);
  const float64 d = 1.0f + e;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  y = v_f32_mac_b(y, v_f32_mac_b(-d, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-d, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-d, y, 1.0f, 0), y, 0);
  const float64 res = v_f32_sel_geq_f32_b(g, 0.0f, y, e * y);
  const float64 sig = v_f32_sel_grt_u32_b(g_abs, 0x7F800000u, g, res);
  float64 h = (g * sig) * uw;
  if (flags & VMOE_A2_FLAG_Q32_ACT) {
    h = v_f32_sel_less_i32_b((int64)read_lane_id_4b_b(), 32, h, 0.0f);
    const bfloat128 b_tmp = convert_float128_to_bfloat128((float128){h, (float64)0.0f}, SW_RHNE);
    const float64 hb      = convert_bfloat128_to_float128(b_tmp, 0).v1;
    const float64 amax    = vmoe_a2_all_max1(v_f32_abs_b(hb), 0, g_a2m0_xm);
    const uint64 tb       = (uint64)(v_f32_max_b(amax, 1.0e-4f) * (1.0f / 448.0f));
    const uint64 s_bits   = (tb + 0x007FFFFFu) & 0x7F800000u;
    const uint64 vb       = (uint64)(hb * (float64)(0x7F000000u - s_bits));
    const uint64 ab       = vb & 0x7FFFFFFFu;
    const float64 magic   = (float64)(v_u32_max_b(ab & 0x7F800000u, 121u << 23u) + 0x0A400000u);
    const float64 rq      = ((float64)ab + magic) - magic;
    h = (float64)((uint64)rq | (vb & 0x80000000u)) * (float64)s_bits;
  }
  return convert_float128_to_bfloat128((float128){h, (float64)0.0f}, SW_LINEAR | SW_RHNE);
}

void main(tensor x, tensor w, tensor scale,
          tensor active_e, tensor active_cnt, tensor active_tok, tensor active_w,
          tensor meta_out, tensor out,
          int num_tokens, int flags, float swiglu_limit) {
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int kb        = (int)get_dim_size(w, 0);
  const int n_dim     = (int)get_dim_size(w, 1);
  const int parts     = (int)get_dim_size(w, 2);
  const int e_local   = (int)get_dim_size(w, 3);
  const int out_d0    = (int)get_dim_size(out, 0);
  const int out_d1    = (int)get_dim_size(out, 1);
  const int x_d1      = (int)get_dim_size(x, 1);
  const int max_slots = s_i32_min((int)get_dim_size(active_tok, 0), out_d1);
  const int t_eff     = s_i32_min(num_tokens, s_i32_min(x_d1, VMOE_A2_MAX_T));
  const int n_tiles   = s_i32_min(n_dim, out_d0) >> 5;
  if (kb != 2560 || parts < 2 || (n_dim & 31) != 0 ||
      s_i32_min(s_i32_min(e_local, t_eff), s_i32_min(n_tiles, max_slots)) <= 0) {
    return;
  }

  const int n_act_raw = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, meta_out));
  const int n_act_cap = s_i32_min(e_local, (int)get_dim_size(out, 2));
  const int n_act_eff = s_i32_min(s_i32_max(n_act_raw, 0), n_act_cap);
  if (n_act_eff <= 0) return;

  const int w_cnt   = (flags & VMOE_A2_FLAG_BALANCED_N)
                          ? ((flags >> VMOE_A2_WORKER_CNT_SHIFT) & 0xFF)
                          : 0;
  const int want_rw = (flags & VMOE_A2_FLAG_MUL_W_IN_MID) ? 1 : 0;

  int ae_beg   = idx_start[1];
  int ae_end   = s_i32_min(idx_end[1], n_act_eff);
  int m0_cl    = 0;
  int m0_u_beg = idx_start[0];
  int m0_u_end = s_i32_min(idx_end[0], n_tiles);

  if (w_cnt > 0 && n_act_eff <= 384) {
    const int w_id = idx_start[0];
    if ((unsigned int)w_id >= (unsigned int)w_cnt) return;
    m0_cl = (n_tiles + 3) >> 2;
    int sum_w = 0;
    #pragma clang loop unroll(disable)
    for (int ae = 0; ae < n_act_eff; ++ae) {
      const int c_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
      const int c_cl  = s_i32_min(s_i32_max(c_raw, 0), max_slots);
      const int w_ae  = vmoe_a2_ae_cost(c_cl);
      g_a2m0_cost[ae] = w_ae;
      sum_w += w_ae;
    }
    const int total_cost = sum_w * m0_cl;
    m0_u_beg = 0;
    m0_u_end = n_act_eff * m0_cl;
    ae_beg   = 0;
    ae_end   = n_act_eff;
    #pragma clang loop unroll(disable)
    for (int side = 0; side < 2; ++side) {
      const int tgt_w = (w_id + side) * total_cost;
      int lhs = 0, u_base = 0;
      #pragma clang loop unroll(disable)
      for (int ae = 0; ae < n_act_eff; ++ae) {
        const int step     = g_a2m0_cost[ae] * w_cnt;
        const int lhs_next = lhs + step * m0_cl;
        if (tgt_w < lhs_next) {
          int cl = 0;
          #pragma clang loop unroll(disable)
          while (lhs + step <= tgt_w) { lhs += step; ++cl; }
          const int u_pos = u_base + cl;
          if (side == 0) { ae_beg = ae; m0_u_beg = u_pos; }
          else { m0_u_end = u_pos; ae_end = (cl == 0) ? ae : (ae + 1); }
          break;
        }
        lhs = lhs_next;
        u_base += m0_cl;
      }
    }
  }
  if (m0_u_beg >= m0_u_end || ae_beg >= ae_end) return;

  // Build VPU constants & LUTs in registers/VLM (0 B .rodata).
  const uchar256 lid8 = (uchar256)read_lane_id_1b_b();
  const uchar256 elut = vmoe_a2_build_signed_e4m3_lut(lid8);
  {
    const uint64 lid4 = read_lane_id_4b_b();
    const uint64 l_hi = 0x80u | ((lid4 & 8u) << 2u);
    const uint64 l_lo = lid4 & 7u;
    g_a2m0_xm[0] = (uchar256)((l_hi | (l_lo ^ 4u)) * 0x01010101u);
    g_a2m0_xm[1] = (uchar256)((l_hi | (l_lo ^ 2u)) * 0x01010101u);
    g_a2m0_xm[2] = (uchar256)((l_hi | (l_lo ^ 1u)) * 0x01010101u);
    g_a2m0_xm[3] = g_a2m0_xm[2];
    // Segment 1 scale duplication mask inside DG0:
    //   group 0 (lanes 0..31):  0x80 | (lane >> 1)         -> bs[128 + 0..15] each 2x
    //   group 1 (lanes 32..63): 0x80 | (16 + ((lane&31)>>1)) -> bs[128 + 16..31] each 2x
    const uchar256 in_g  = lid8 & (unsigned char)31u;
    const uchar256 half_off = v_u8_sel_eq_u8_b(
        lid8 & (unsigned char)32u, (unsigned char)0u, (unsigned char)0u, (unsigned char)16u);
    g_a2m0_xm[4] = (unsigned char)0x80u | (half_off + (in_g >> (unsigned char)1u));
    #pragma clang loop unroll(disable)
    for (int i = 0; i < VMOE_A2_CACHE_SLOTS; ++i) g_a2m0_ctok[i] = -1;
  }
  const uchar256 m_seg1 = g_a2m0_xm[4];
  const int m0_dc       = (t_eff <= VMOE_A2_CACHE_SLOTS) ? 1 : 0;
  const float lim_eff   = (swiglu_limit > 0.0f) ? swiglu_limit : 1.0e30f;
  const int64 lid       = (int64)read_lane_id_4b_b();

  #pragma clang loop unroll(disable)
  for (int ae = ae_beg; ae < ae_end; ++ae) {
    const int e       = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_e));
    const int cnt_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
    if ((unsigned int)e >= (unsigned int)e_local || cnt_raw <= 0) continue;
    const int cnt = s_i32_min(cnt_raw, max_slots);

    int it_beg = m0_u_beg;
    int it_end = m0_u_end;
    if (m0_cl > 0) {
      const int base_cl = ae * m0_cl;
      it_beg = ((ae == ae_beg) ? (m0_u_beg - base_cl) : 0) << 2;
      it_end = s_i32_min(((ae + 1 == ae_end) ? (m0_u_end - base_cl) : m0_cl) << 2, n_tiles);
    }
    if (it_beg >= it_end) continue;

    #pragma clang loop unroll(disable)
    for (int s = 0; s < cnt;) {
      const int rem_s = cnt - s;
      const int g     = (rem_s >= VMOE_A2_MAX_GRP) ? VMOE_A2_MAX_GRP : rem_s;

      g_a2m0_xoff[0] = 0; g_a2m0_xoff[1] = 0; g_a2m0_xoff[2] = 0; g_a2m0_xoff[3] = 0;
      #pragma clang loop unroll(disable)
      for (int m = 0; m < g; ++m) {
        const int tok_raw = s_i32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_tok));
        const int tok     = ((unsigned int)tok_raw < (unsigned int)t_eff) ? tok_raw : -1;
        g_a2m0_tok[m] = tok;
        g_a2m0_rw[m]  = want_rw ? s_f32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_w)) : 1.0f;
        if (tok >= 0) {
          const int slot = m0_dc ? tok : m;
          const int xoff = slot * A2M0_K_TILES;
          g_a2m0_xoff[m] = xoff;
          if (g_a2m0_ctok[slot] != tok) {
            a2m0_cache_tok(x, tok, xoff, slot);
            g_a2m0_ctok[slot] = tok;
          }
        }
      }

      const int is_4x1 = (g == 1);
      const int is_1x4 = (g >= 3);
      const int k_step = is_4x1 ? 4 : (is_1x4 ? 1 : 2);
      const int x_off0 = g_a2m0_xoff[0];
      const int x_off1 = g_a2m0_xoff[1];
      const int x_off2 = g_a2m0_xoff[2];
      const int x_off3 = g_a2m0_xoff[3];

      #pragma clang loop unroll(disable)
      for (int it = it_beg; it < it_end; ++it) {
        const int n0 = it << 5;
        const float64 zf = (float64)0.0f;
        g_a2m0_ov[0] = zf; g_a2m0_ov[1] = zf; g_a2m0_ov[2] = zf; g_a2m0_ov[3] = zf;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 64; k += k_step) {
          const int part = k >> 5;
          const int nr   = n0 + (k & 31);
          const int5 a0  = {0, nr, part, e, 0};
          const vmoe_a2_f4 red = a2m0_eval_w13(
              w, scale, is_4x1, is_1x4, x_off0, x_off1, x_off2, x_off3, a0, elut, m_seg1);
          if (is_1x4) {
            g_a2m0_ov[0] = v_f32_sel_eq_i32_b(lid, k, red.a, g_a2m0_ov[0]);
            g_a2m0_ov[1] = v_f32_sel_eq_i32_b(lid, k, red.b, g_a2m0_ov[1]);
            g_a2m0_ov[2] = v_f32_sel_eq_i32_b(lid, k, red.c, g_a2m0_ov[2]);
            g_a2m0_ov[3] = v_f32_sel_eq_i32_b(lid, k, red.d, g_a2m0_ov[3]);
          } else if (is_4x1) {
            const float64 p01 = v_f32_sel_eq_i32_b(lid, k,     red.a, red.b);
            const float64 p23 = v_f32_sel_eq_i32_b(lid, k + 2, red.c, red.d);
            const float64 p03 = v_f32_sel_less_i32_b(lid, k + 2, p01, p23);
            g_a2m0_ov[0] = v_f32_sel_eq_i32_b(lid & (~3), k, p03, g_a2m0_ov[0]);
          } else {
            const int64 lid_q2 = lid & (~1);
            const float64 t0 = v_f32_sel_eq_i32_b(lid, k, red.a, red.c);
            const float64 t1 = v_f32_sel_eq_i32_b(lid, k, red.b, red.d);
            g_a2m0_ov[0] = v_f32_sel_eq_i32_b(lid_q2, k, t0, g_a2m0_ov[0]);
            g_a2m0_ov[1] = v_f32_sel_eq_i32_b(lid_q2, k, t1, g_a2m0_ov[1]);
          }
        }

        #pragma clang loop unroll(disable)
        for (int m = 0; m < g; ++m) {
          const int tok  = g_a2m0_tok[m];
          const int slot = (m0_dc && tok >= 0) ? tok : m;
          const float64 ov = g_a2m0_ov[m] * g_a2m0_cxsc[slot];
          bfloat128 bf = (bfloat128)0;
          if (tok >= 0) {
            const float64 uv = v_f32_mov_dual_group_all_b(
                ov, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            bf = a2m0_swiglu_bf16(ov, uv, g_a2m0_rw[m], lim_eff, flags);
          }
          v_bf16_st_tnsr_partial((int5){n0, s + m, ae, 0, 0}, out, bf, 31, 0, 0);
        }
      }
      s += g;
    }
  }
}
