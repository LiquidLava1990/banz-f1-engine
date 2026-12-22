// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Qwen4 QSA Q/K GemmaRMSNorm + NeoX RoPE-64 + Symmetric g256 INT4 KV Scatter
// (`banz_qwen4_qsa_prep_kv_bf16.c`).
//
// Replaces 4 sequential/parallel QSA preamble launches per layer x 10 QSA layers = -30 ops/step:
//   1. Q norm + NeoX RoPE-64 (16 heads, head_dim = 256, rotary_dim = 64)
//   2. K norm + NeoX RoPE-64 (2 heads, head_dim = 256, rotary_dim = 64)
//   3. K symmetric g256 INT4 quant + scatter (coalesced 256B full store, 0 partial-store RMW!)
//   4. V symmetric g256 INT4 quant + scatter (coalesced 256B full store, 0 partial-store RMW!)
//
// Disjoint owner grid: `grid = {H_q + 2, R, 1}` = `{18, R, 1}`, `box = {1, ceil(18*R/24) or balanced}`:
//   - u in [0, H_q):   Q head `u` -> writes disjoint `q_out[0..255, u, r]`
//   - u == H_q:        BOTH K heads (0, 1) -> norm + RoPE (exact BF16 rounded in-reg) ->
//                      packs 256B INT4 + 2 F32 scales -> ONE 256B store to `k_int4`, `k_scales`
//   - u == H_q + 1:    BOTH V heads (0, 1) -> reads original V ->
//                      packs 256B INT4 + 2 F32 scales -> ONE 256B store to `v_int4`, `v_scales`
//
// Preserves 100% 0-ULP bit-exact parity with `qwen4_hc_pre_fused_bf16.c` Mode 2 and
// `banz_int4_kv_quant_idx_bf16.c` (both LIN and SWZ nibble layouts).
//
// Tensors (12 tensors):
//   t0  q_in      BF16  [256, H_q, R]       (strided: dim1_stride=512, dim2_stride=qkv_stride)
//   t1  k_in      BF16  [256, 2, R]         (strided: dim1_stride=256, dim2_stride=qkv_stride)
//   t2  v_in      BF16  [512, R]            (strided: dim1_stride=qkv_stride)
//   t3  q_norm_w  BF16  [256]
//   t4  k_norm_w  BF16  [256]
//   t5  positions INT32 [R]
//   t6  rope_tab  FP32  [128, max_seq]
//   t7  q_out     BF16  [256, H_q, R]
//   t8  k_int4    UINT8 [256, total_kv_rows]
//   t9  k_scales  FP32  [2, total_kv_rows]
//   t10 v_int4    UINT8 [256, total_kv_rows]
//   t11 v_scales  FP32  [2, total_kv_rows]
//
// SRFs (8 scalars):
//   0: H_q            (int)   query heads (16)
//   1: num_tokens     (int)   +R = linear INT4 nibbles, -R = pre-swizzled split-halves INT4
//   2: total_kv_rows  (int)   row cap on k_int4/v_int4/scales
//   3: slot_stride    (int)   0 = direct positions[r]; >0 = max_seq stride per sequence
//   4: rows_per_seq   (int)   <=1 decode; blk (8) verify
//   5: eps            (float) RMSNorm epsilon (1e-6f)
//   6: w_off          (float) GemmaRMSNorm offset (1.0f)
//   7: flags          (int)   reserved (must be 0)
//
// Hardware hygiene: .text < 24 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 0 static VLM (`small_vlm = 1` safe), 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

#define QPK_SWAP_GRP                                                                           \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline int qpk_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) {
    x -= d;
    ++q;
  }
  return q;
}

static inline int qpk_mul_checked(int a, int b, int cap) {
  if (a <= 0) return 0;
  unsigned int ua = (unsigned int)a;
  unsigned int ub = (unsigned int)b;
  const unsigned int ucap = (unsigned int)cap;
  unsigned int acc = 0u;
  #pragma clang loop unroll(disable)
  while (ua != 0u) {
    if ((ua & 1u) != 0u) {
      if (ub >= ucap || ucap - acc <= ub) return -1;
      acc += ub;
    }
    ua >>= 1u;
    if (ua != 0u) {
      if (ub >= ucap || ucap - ub <= ub) return -1;
      ub += ub;
    }
  }
  return (int)acc;
}

static inline float64 qpk_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, QPK_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 qpk_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, QPK_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 qpk_tile_scale_bf(const bfloat128 b0,
                                        const bfloat128 b1,
                                        const uchar256 m4,
                                        const uchar256 m2,
                                        const uchar256 m1,
                                        const float inv_7) {
  const bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
  const float128 fm = convert_bfloat128_to_float128(bmax, SW_LINEAR);
  const float64 amax_v = qpk_red_max(v_f32_max_b(fm.v1, fm.v2), m4, m2, m1);
  const float64 sx = amax_v * inv_7;
  const bfloat128 bf = convert_float128_to_bfloat128((float128){sx, sx}, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(bf).v1;
}

static inline ushort128 qpk_pack_tile(const bfloat128 b0,
                                      const bfloat128 b1,
                                      const float64 inv_scale_v,
                                      const int swz_mode) {
  const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
  const int64 q0 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q1 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q2 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q3 =
      v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int128 iq_lo = {q0, q1};
  const int128 iq_hi = {q2, q3};
  const short128 sq_lo = convert_int128_to_short128(iq_lo, SW_LINEAR);
  const short128 sq_hi = convert_int128_to_short128(iq_hi, SW_LINEAR);
  if (swz_mode != 0) {
    const ushort128 u_lo = (ushort128)sq_lo;
    const ushort128 u_hi = (ushort128)sq_hi;
    return u_lo | (u_hi << (unsigned short)4);
  }
  const short256 sq_all = {sq_lo, sq_hi};
  const ushort128 u16 = (ushort128)convert_short256_to_char256(sq_all, SW_LINEAR);
  return (u16 & (unsigned short)0x000Fu) | ((u16 >> (unsigned short)4) & (unsigned short)0x00F0u);
}

static inline void qpk_quant_store_2heads(const bfloat128 h0_0,
                                          const bfloat128 h0_1,
                                          const bfloat128 h1_0,
                                          const bfloat128 h1_1,
                                          int dst_row,
                                          int swz_mode,
                                          tensor out_packed,
                                          tensor out_scales,
                                          uchar256 m4,
                                          uchar256 m2,
                                          uchar256 m1) {
  const float inv_7 = 1.0f / 7.0f;
  const float64 sb0 = qpk_tile_scale_bf(h0_0, h0_1, m4, m2, m1, inv_7);
  const float64 sc0 = v_f32_sel_grt_f32_b(sb0, 0.0f, sb0, 1.0f);
  const float64 isc0 = v_f32_sel_grt_f32_b(sb0, 0.0f, tpc_rcp_nonneg_f32(sc0), 0.0f);
  const ushort128 p0 = qpk_pack_tile(h0_0, h0_1, isc0, swz_mode);

  const float64 sb1 = qpk_tile_scale_bf(h1_0, h1_1, m4, m2, m1, inv_7);
  const float64 sc1 = v_f32_sel_grt_f32_b(sb1, 0.0f, sb1, 1.0f);
  const float64 isc1 = v_f32_sel_grt_f32_b(sb1, 0.0f, tpc_rcp_nonneg_f32(sc1), 0.0f);
  const ushort128 p1 = qpk_pack_tile(h1_0, h1_1, isc1, swz_mode);

  const uint64 lid = read_lane_id_4b_b();
  const float64 sc01 = v_f32_sel_eq_u32_b(lid, 0u, sc0, sc1);
  v_f32_st_tnsr_partial((int5){0, dst_row, 0, 0, 0}, out_scales, sc01, 1, 0, 0);

  const ushort256 pair = {p0, p1};
  v_u8_st_tnsr((int5){0, dst_row, 0, 0, 0}, out_packed, convert_ushort256_to_uchar256(pair, SW_LINEAR));
}

void main(tensor q_in,
          tensor k_in,
          tensor v_in,
          tensor q_norm_w,
          tensor k_norm_w,
          tensor positions,
          tensor rope_tab,
          tensor q_out,
          tensor k_int4,
          tensor k_scales,
          tensor v_int4,
          tensor v_scales,
          int H_q,
          int num_tokens,
          int total_kv_rows,
          int slot_stride,
          int rows_per_seq,
          float eps,
          float w_off,
          int flags) {
  if (flags != 0 || H_q <= 0 || num_tokens == 0 || num_tokens == (int)0x80000000u ||
      total_kv_rows <= 0 || slot_stride < 0) {
    return;
  }
  const int swz_mode = (num_tokens < 0) ? 1 : 0;
  const int R = (num_tokens < 0) ? -num_tokens : num_tokens;
  const int max_pos = (int)get_dim_size(rope_tab, 1);
  const int row_cap = s_i32_min(
      total_kv_rows,
      s_i32_min(s_i32_min((int)get_dim_size(k_int4, 1), (int)get_dim_size(k_scales, 1)),
                s_i32_min((int)get_dim_size(v_int4, 1), (int)get_dim_size(v_scales, 1))));
  if (max_pos <= 0 || row_cap <= 0 ||
      (int)get_dim_size(q_in, 0) < 256 || (int)get_dim_size(q_in, 1) < H_q || (int)get_dim_size(q_in, 2) < R ||
      (int)get_dim_size(k_in, 0) < 256 || (int)get_dim_size(k_in, 1) < 2 || (int)get_dim_size(k_in, 2) < R ||
      (int)get_dim_size(v_in, 0) < 512 || (int)get_dim_size(v_in, 1) < R ||
      (int)get_dim_size(q_norm_w, 0) < 256 || (int)get_dim_size(k_norm_w, 0) < 256 ||
      (int)get_dim_size(positions, 0) < R || (int)get_dim_size(rope_tab, 0) < 128 ||
      (int)get_dim_size(q_out, 0) < 256 || (int)get_dim_size(q_out, 1) < H_q || (int)get_dim_size(q_out, 2) < R ||
      (int)get_dim_size(k_int4, 0) < 256 || (int)get_dim_size(k_scales, 0) < 2 ||
      (int)get_dim_size(v_int4, 0) < 256 || (int)get_dim_size(v_scales, 0) < 2) {
    return;
  }

  const int total_u = H_q + 2;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int u_b = s_i32_max(beg[0], 0);
  const int u_e = s_i32_min(end[0], total_u);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], R);
  if (u_b >= u_e || r_b >= r_e) return;

  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u);
  const float64 inv256 = (float64)(1.0f / 256.0f);

  const int rps = (rows_per_seq > 1) ? rows_per_seq : 1;
  const int rps_p2 = ((rps & (rps - 1)) == 0) ? 1 : 0;
  int rps_sh = 0;
  if (rps_p2 != 0) {
    int tmp = rps;
    #pragma clang loop unroll(disable)
    while (tmp > 1) {
      tmp >>= 1;
      ++rps_sh;
    }
  }

  const int need_q = (u_b < H_q) ? 1 : 0;
  const int need_k = (u_b <= H_q && u_e > H_q) ? 1 : 0;
  const int need_v = (u_e > H_q + 1) ? 1 : 0;
  const int need_rope = (need_q || need_k) ? 1 : 0;

  float64 qw0a = (float64)0.0f, qw0b = (float64)0.0f, qw1a = (float64)0.0f, qw1b = (float64)0.0f;
  float64 kw0a = (float64)0.0f, kw0b = (float64)0.0f, kw1a = (float64)0.0f, kw1b = (float64)0.0f;
  if (need_q != 0) {
    const float128 g0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, q_norm_w), SW_LINEAR);
    const float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, q_norm_w));
    qw0a = g0.v1 + w_off; qw0b = g0.v2 + w_off;
    qw1a = g1.v1 + w_off; qw1b = g1.v2 + w_off;
  }
  if (need_k != 0) {
    const float128 g0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, k_norm_w), SW_LINEAR);
    const float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, k_norm_w));
    kw0a = g0.v1 + w_off; kw0b = g0.v2 + w_off;
    kw1a = g1.v1 + w_off; kw1b = g1.v2 + w_off;
  }

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    const int pos = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions));

    // Resolve KV destination row when needed (exact match to banz_int4_kv_quant_idx_bf16.c).
    int dst_row = -1;
    if ((need_k != 0 || need_v != 0) && pos >= 0) {
      if (slot_stride > 0) {
        if (pos < slot_stride) {
          const int seq_id = (rps == 1) ? r : qpk_div(r, rps, rps_p2, rps_sh);
          const int base = qpk_mul_checked(seq_id, slot_stride, row_cap);
          if (base >= 0 && pos < row_cap - base) {
            dst_row = base + pos;
          }
        }
      } else if (pos < row_cap) {
        dst_row = pos;
      }
    }

    const int rope_ok = (pos >= 0 && pos < max_pos) ? 1 : 0;
    float64 cos_v = (float64)0.0f;
    float64 sin_v = (float64)0.0f;
    if (need_rope != 0 && rope_ok != 0) {
      cos_v = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, rope_tab);
      sin_v = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, rope_tab);
    }

    // 1. Q heads: exact Mode 2 GemmaRMSNorm + NeoX RoPE-64
    if (need_q != 0 && rope_ok != 0) {
      const int qe = s_i32_min(u_e, H_q);
      #pragma clang loop unroll(disable)
      for (int hd = u_b; hd < qe; ++hd) {
        const int5 p0 = {0, hd, r, 0, 0};
        const int5 p1 = {128, hd, r, 0, 0};
        const bfloat128 x0_bf = v_bf16_ld_tnsr_b(p0, q_in);
        const bfloat128 x1_bf = v_bf16_ld_tnsr_b(p1, q_in);
        float128 ss = v_bf16_mac_acc32_b(x0_bf, x0_bf, (float128){(float64)0.0f, (float64)0.0f});
        ss = v_bf16_mac_acc32_b(x1_bf, x1_bf, ss);
        const float64 inv = tpc_rsqrt_f32_safe(qpk_red_add(ss.v1 + ss.v2, m4, m2, m1) * inv256 + eps);

        const float128 x0_lin = convert_bfloat128_to_float128(x0_bf, SW_LINEAR);
        const bfloat128 n0_bf = convert_float128_to_bfloat128(
            (float128){(x0_lin.v1 * inv) * qw0a, (x0_lin.v2 * inv) * qw0b}, SW_LINEAR | SW_RHNE);
        const float128 n0_f = convert_bfloat128_to_float128(n0_bf, SW_LINEAR);
        const float64 x_swap = v_f32_mov_dual_group_all_b(
            n0_f.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 rot_half = v_f32_sel_less_i32_b(lane, 32, -x_swap, x_swap);
        const float64 y_rot = v_f32_mac_b(rot_half, sin_v, n0_f.v1 * cos_v, 0);
        v_bf16_st_tnsr(p0, q_out,
                       convert_float128_to_bfloat128((float128){y_rot, n0_f.v2}, SW_LINEAR | SW_RHNE));

        const float128 x1_f = v_convert_bf16_to_f32_all_b(x1_bf);
        v_bf16_st_tnsr(p1, q_out,
                       convert_float128_to_bfloat128(
                           (float128){(x1_f.v1 * inv) * qw1a, (x1_f.v2 * inv) * qw1b}, SW_RHNE));
      }
    }

    // 2. K heads (both heads 0 & 1): norm + RoPE -> exact BF16 -> coalesced 256B INT4 scatter
    if (need_k != 0 && rope_ok != 0 && dst_row >= 0) {
      bfloat128 k0_0 = (bfloat128)0.0bf, k0_1 = (bfloat128)0.0bf;
      bfloat128 k1_0 = (bfloat128)0.0bf, k1_1 = (bfloat128)0.0bf;
      #pragma clang loop unroll(disable)
      for (int kh = 0; kh < 2; ++kh) {
        const bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){0,   kh, r, 0, 0}, k_in);
        const bfloat128 x1_bf = v_bf16_ld_tnsr_b((int5){128, kh, r, 0, 0}, k_in);
        float128 ss = v_bf16_mac_acc32_b(x0_bf, x0_bf, (float128){(float64)0.0f, (float64)0.0f});
        ss = v_bf16_mac_acc32_b(x1_bf, x1_bf, ss);
        const float64 inv = tpc_rsqrt_f32_safe(qpk_red_add(ss.v1 + ss.v2, m4, m2, m1) * inv256 + eps);

        const float128 x0_lin = convert_bfloat128_to_float128(x0_bf, SW_LINEAR);
        const bfloat128 n0_bf = convert_float128_to_bfloat128(
            (float128){(x0_lin.v1 * inv) * kw0a, (x0_lin.v2 * inv) * kw0b}, SW_LINEAR | SW_RHNE);
        const float128 n0_f = convert_bfloat128_to_float128(n0_bf, SW_LINEAR);
        const float64 x_swap = v_f32_mov_dual_group_all_b(
            n0_f.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 rot_half = v_f32_sel_less_i32_b(lane, 32, -x_swap, x_swap);
        const float64 y_rot = v_f32_mac_b(rot_half, sin_v, n0_f.v1 * cos_v, 0);
        const bfloat128 o0 = convert_float128_to_bfloat128((float128){y_rot, n0_f.v2}, SW_LINEAR | SW_RHNE);

        const float128 x1_f = v_convert_bf16_to_f32_all_b(x1_bf);
        const bfloat128 o1 = convert_float128_to_bfloat128(
            (float128){(x1_f.v1 * inv) * kw1a, (x1_f.v2 * inv) * kw1b}, SW_RHNE);

        if (kh == 0) { k0_0 = o0; k0_1 = o1; }
        else         { k1_0 = o0; k1_1 = o1; }
      }
      qpk_quant_store_2heads(k0_0, k0_1, k1_0, k1_1, dst_row, swz_mode, k_int4, k_scales, m4, m2, m1);
    }

    // 3. V heads (both heads 0 & 1): read original V -> coalesced 256B INT4 scatter
    if (need_v != 0 && dst_row >= 0) {
      const bfloat128 v0_0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, v_in);
      const bfloat128 v0_1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, v_in);
      const bfloat128 v1_0 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, v_in);
      const bfloat128 v1_1 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, v_in);
      qpk_quant_store_2heads(v0_0, v0_1, v1_0, v1_1, dst_row, swz_mode, v_int4, v_scales, m4, m2, m1);
    }
  }
}
