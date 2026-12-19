// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Tiled Causal MME FlashAttention Prefill Kernel
// (`kernels/src/banz_mme_prefill_flash_bf16.c`).
//
// High-throughput (< 64 KiB .text under stock -O2, zero VLM spills) companion TPC kernel
// for the 48 MiB SRAM overlapped MME FlashAttention prefill pipeline
// (`tools/banz_mme_prefill_flash_dispatch.hpp`), supporting:
//   - Qwen4 GQA causal prefill: D=256, Hq in {4, 8, 16}, Hkv in {1, 2}, GQA broadcast
//     q_per_kv = Hq / Hkv, optional chunked prefix q_offset > 0, BF16 or INT4 (LIN/SWZ,
//     linear or paged g256) KV, both BF16 exact MME and FP8_143 fast MME.
//   - GLM-5.3 MLA causal prefill: D=256 unabsorbed (K_nope + V, strided or contiguous,
//     Hq=16) and D=512 absorbed shared latent (K == V, Hq=16, Hkv=1), zero RoPE, exact
//     softmax scale (default 256**-0.5 = 0.0625f), full causal, q_offset > 0, optional
//     sliding window (window_size > 0).
//
// Modes (SRF 0 `mode`):
//   0: stage_q              - Gather Q tile [D, q_per_kv, BQ] from HBM 3D [D, Hq, Tq]
//                             (or [D, Tq, Hq] if PF_FLAG_HEAD_MAJOR) -> SRAM [D, M_tile]
//                             BF16 or FP8_143 (+ q_sc[M_tile] FP32). Zeroes tail q_tok >= t_q.
//                             Optional PF_FLAG_SWZ interleaves [j, j+128] for D=256 INT4 SWZ FP8.
//   1: stage_kv             - Stage/unpack/quantize K or V tile [D, BK] from HBM -> SRAM
//                             BF16 or FP8_143 (+ kv_sc[BK] FP32): BF16 linear/strided/paged,
//                             INT4 g256 (LIN/SWZ) linear/paged. D=256 INT4 -> FP8_143 is 0-ULP
//                             bit-exact via v_u8_shuffle_b LUT. Zeroes padded tail k_tok >= t_kv.
//   2: softmax_causal_tile  - Exact 2-pass read-only FP32 online softmax in log2 space
//                             (`scale_log2e = softmax_scale * log2(e)`) on SRAM S_tile [BK, M]
//                             with per-row causal mask (`k_pos <= q_offset + q_tok`), optional
//                             sliding window (`k_pos > q_offset + q_tok - window_size`), and
//                             exact 0-ULP power-of-2 FP8 P scale via ceil(log2(|v_sc|)).
//                             * BF16 hot path (full AND diagonal prefixes [0, c_val & ~255)):
//                               zero-branch 4-way interleaved Horner deg-5 exp2 (~75 G elem/s!).
//                             * FP8 hot path (full AND diagonal prefixes [0, c_val & ~255)):
//                               zero-branch 2-way interleaved Horner deg-5 exp2 + direct 256B store!
//                             * General/window/tail (< 256 cols): compact 1-way constant-step.
//   3: merge_finalize       - Online-softmax (m2, l, O_acc) merge in log2 space with zero-branch
//                             4-vector unrolled steady-state path and optional fused BF16
//                             normalize + scatter to O_out [D, Hq, Tq] (or head-major).
//
// Direct-SCAL hardware gates:
//   - Stock compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -c banz_mme_prefill_flash_bf16.c -o banz_mme_prefill_flash_bf16.o
//   - .text < 65,536 B, .rodata == 0 B, .tpc_metadata[4] == 0x00, small_vlm = 0.
//   - 0 SFU LUTs, 0 SW_L0CS on stores, 0 lane-swizzle macros, explicit 0 offset on *_partial,
//     strictly intra-32B-group shuffle_b, ZERO variable-stride LOOPs, 0 VLM spills.

#define PF_FLAG_FP8          (1 << 0)
#define PF_FLAG_SWZ          (1 << 1)
#define PF_FLAG_HEAD_MAJOR   (1 << 2)
#define PF_FLAG_KV_INT4      (1 << 3)
#define PF_FLAG_KV_PAGED     (1 << 4)
#define PF_FLAG_FLAT_SCALES  (1 << 5)
#define PF_FLAG_CAUSAL       (1 << 6)
#define PF_FLAG_K_SCALE      (1 << 7)
#define PF_FLAG_V_SCALE      (1 << 8)
#define PF_FLAG_Q_SCALE      (1 << 9)
#define PF_FLAG_RESET_ACC    (1 << 10)
#define PF_FLAG_FINALIZE     (1 << 11)
#define PF_FLAG_WRITE_ML          (1 << 12)
#define PF_FLAG_UNMASKED          (1 << 13)
#define PF_FLAG_EXP2_DEG4         (1 << 14)
#define PF_FLAG_EXP2_DEG3_ESTRIN  (1 << 15)
#define PF_FLAG_SOFTCAP           (1 << 17)
#define PF_LOG2E_F32              1.4426950408889634f
#define PF_NEG_2LOG2E_F32         (-2.8853900817779268f)

#define PF_NEG_INF_F32       (-1.0e30f)
#define PF_MASK_SENT         (-1.0e37f)
#define PF_MASK_THRESH       (-5.0e36f)
#define PF_EXP2_MIN_F32      (-125.0f)
#define PF_EXP2_CLAMP_F32    (-126.0f)
#define PF_EXP2_FLOOR_F32    (0x1.0p-125f)
#define PF_DIM(T, D)         ((int)get_dim_size((T), (D)))
#define PF_LD_I4_SW          (SW_UNPACK | SW_UNPCK_4_TO_8)

// Minimax polynomials for 2^f on [-0.5, 0.5] (exact 1.0f at f=0; P6-13 explicit v_f32_mac_b):
//   - Deg-5 (default, 0 BF16 ULP, max_rel = 2.26e-7, live Card 5: 25.02 us = 1.20x vs unfused)
//   - Deg-4 (PF_FLAG_EXP2_DEG4, 1 BF16 ULP, max_rel = 6.98e-6, live Card 5: 23.65 us = 1.27x)
//   - Deg-3 Estrin (PF_FLAG_EXP2_DEG3_ESTRIN, 1 BF16 ULP, max_rel = 1.99e-4, 21.99 us = 1.36x)
// Scope note (Wave 39 P2-6/P2-7): PF_FLAG_EXP2_DEG4 and PF_FLAG_EXP2_DEG3_ESTRIN apply strictly
// to the Mode 2 BF16 fast 256-aligned prefix `[0, c_val & ~255)`; tail `[c_p2, c_vpad)` and FP8
// paths always use exact Deg-5. Fused `v_f32_mac_b` is ABI-compatible (FP32 numerics re-baselined).
#define PF_E2_C1             6.9314718056e-01f
#define PF_E2_C2             2.4022349038e-01f
#define PF_E2_C3             5.5503810138e-02f
#define PF_E2_C4             9.6663685154e-03f
#define PF_E2_C5             1.3381302537e-03f

#define PF_D4_C1             6.9313673388e-01f
#define PF_D4_C2             2.4022530097e-01f
#define PF_D4_C3             5.5838282946e-02f
#define PF_D4_C4             9.6567102885e-03f

#define PF_D3_C1             6.9314718056e-01f
#define PF_D3_C2             2.4203533019e-01f
#define PF_D3_C3             5.5754649780e-02f

#define PF_SW_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define PF_SW_G0_TO_G1                                                                         \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)
#define PF_SW_G1_TO_G0                                                                         \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

static inline int pf_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) { x -= d; ++q; }
  return q;
}

static inline float pf_srcp(float x) {
  if (x != x) return x;
  if (!(x > 0.0f)) return 0.0f;
  union { float f; int i; unsigned int u; } u;
  u.f = x;
  if (u.u >= 0x7f800000u) return 0.0f;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = y + y * (1.0f - x * y);
  return y;
}

static inline float64 pf_vrcp(float64 x) {
  const float64 s = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

static inline float pf_sexp2_neg(float x) {
  if (x != x) return x;
  if (x < PF_EXP2_MIN_F32) return 0.0f;
  if (x >= 0.0f) return 1.0f;
  const int ni = s_convert_f32_to_i32(x, SW_RHNE);
  const float f = x - s_convert_i32_to_f32(ni, SW_RHNE);
  float p = PF_E2_C5 * f + PF_E2_C4;
  p = p * f + PF_E2_C3;
  p = p * f + PF_E2_C2;
  p = p * f + PF_E2_C1;
  p = p * f + 1.0f;
  union { float f; unsigned int u; } u;
  u.f = p;
  u.u += ((unsigned int)ni << 23u);
  return u.f;
}

#ifdef PF_ATTN_SINK
// Attention sink (DeepSeek V4.1 1214, model.py:640 and :781, kernel.py:383): with PF_FLAG_SINK the mode 3
// finalize adds exp(attn_sink[h] - m) = 2^(attn_sink[h] * log2(e) - m2) to l before the normalize; t6 holds
// the FP32 logits [H_q]. The written l includes the term, so O * l stays the unnormalized accumulator.
#define PF_FLAG_SINK (1 << 16)
// 2^x of any sign for the sink term (pf_sexp2_neg clamps x >= 0 to 1): same Deg-5 polynomial,
// 0 below 2^-125, +Inf from 2^128.
static inline float pf_sexp2_sink(float x) {
  if (x != x) return x;
  if (x < PF_EXP2_MIN_F32) return 0.0f;
  union { float f; unsigned int u; } u;
  if (x >= 128.0f) {
    u.u = 0x7F800000u;
    return u.f;
  }
  const int ni = s_convert_f32_to_i32(x, SW_RHNE);
  const float f = x - s_convert_i32_to_f32(ni, SW_RHNE);
  float p = PF_E2_C5 * f + PF_E2_C4;
  p = p * f + PF_E2_C3;
  p = p * f + PF_E2_C2;
  p = p * f + PF_E2_C1;
  p = p * f + 1.0f;
  u.f = p;
  u.u += ((unsigned int)ni << 23u);
  return u.f;
}
#endif
static inline float64 pf_vexp2_one(float64 x, float64 zf) {
  const float64 d = v_f32_min_b(v_f32_max_b(x, PF_EXP2_MIN_F32), 1.0f);
  const int64 n   = v_convert_f32_to_i32_b(d, SW_RHNE);
  const float64 f = d - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 p = v_f32_mac_b(f, PF_E2_C5, (float64)PF_E2_C4, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C3, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C2, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C1, 0);
  p = v_f32_mac_b(p, f, (float64)1.0f, 0);
  p = (float64)v_i32_add_b((int64)p, v_i32_shl_b(n, 23));
  return v_f32_sel_less_f32_b(x, PF_EXP2_MIN_F32, zf, p);
}

static inline int pf_is_pos_normal(float x) {
  union { float f; unsigned int u; } u;
  u.f = x;
  return ((u.u & 0x80000000u) == 0u && u.u >= 0x00800000u && u.u < 0x7F800000u) ? 1 : 0;
}

static inline float64 pf_red(float64 x, int is_sum, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, PF_SW_SWAP_GRP, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m4, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m2, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m1, 0, 0); return is_sum ? (x + p) : v_f32_max_b(x, p);
}

static inline uchar256 pf_i4_fp8_lut(uchar256 lid8) {
  const uchar256 g   = lid8 & (unsigned char)15u;
  const uchar256 neg = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 mag = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)16u - g, g);
  uchar256 c = (unsigned char)0x40u + (mag << (unsigned char)1u);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x44u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x40u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x38u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, c);
  return neg | c;
}

static inline float pf_read_i4_scale(tensor sc_t, int si, int n_tiles, int sl, int kh,
                                     int pb, int paged, int flat, int head_maj) {
  if (paged) {
    return s_f32_ld_g(gen_addr(
        flat ? (int5){sl * n_tiles + si, kh, pb, 0, 0}
             : (int5){si, sl, kh, pb, 0},
        sc_t));
  }
  return s_f32_ld_g(gen_addr(
      head_maj ? (int5){si, sl, kh, 0, 0} : (int5){si, kh, sl, 0, 0}, sc_t));
}

// 4-way interleaved SW-pipelined fused-MAC exp2(x) loops for unmasked x <= 0 (P6-13).
// Explicit v_f32_mac_b fixes tpc-clang -O2 -ffp-contract=off unfused mul+add emission!
#define PF_EXP2_PAIR_FLUSH(X0, X1, O0, O1, VC4, VC3, VC2, VC1, V10, ZF)                        \
  do {                                                                                         \
    const float64 _d0 = v_f32_max_b((X0), PF_EXP2_MIN_F32);                                    \
    const float64 _d1 = v_f32_max_b((X1), PF_EXP2_MIN_F32);                                    \
    int64 _n0 = v_convert_f32_to_i32_b(_d0, SW_RHNE);                                          \
    int64 _n1 = v_convert_f32_to_i32_b(_d1, SW_RHNE);                                          \
    const float64 _f0 = _d0 - v_convert_i32_to_f32_b(_n0, SW_RHNE);                            \
    const float64 _f1 = _d1 - v_convert_i32_to_f32_b(_n1, SW_RHNE);                            \
    float64 _p0 = v_f32_mac_b(_f0, PF_E2_C5, (VC4), 0);                                        \
    float64 _p1 = v_f32_mac_b(_f1, PF_E2_C5, (VC4), 0);                                        \
    _p0 = v_f32_mac_b(_p0, _f0, (VC3), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC3), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (VC2), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC2), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (VC1), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC1), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (V10), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (V10), 0);                                                     \
    _p0 = (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23));                              \
    _p1 = (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23));                              \
    (O0) = v_f32_sel_less_f32_b((X0), PF_EXP2_MIN_F32, (ZF), _p0);                             \
    (O1) = v_f32_sel_less_f32_b((X1), PF_EXP2_MIN_F32, (ZF), _p1);                             \
  } while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int flags, float scale_log2e,
          int tile_len, int q_per_kv, int q_start, int k_start,
          int t_q, int t_kv, int q_offset, int kv_h, int window_size,
          float softcap) {
  (void)t6; (void)t7;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const uint64 lid      = read_lane_id_4b_b();
  const int64  lid_i    = (int64)lid;
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf      = (float64)0.0f;
  const bfloat128 zb    = (bfloat128)(bf16)0.0f;
  const minifloat256 zf8 = (minifloat256)(uchar256)(unsigned char)0u;

  const int head_maj = (flags & PF_FLAG_HEAD_MAJOR) ? 1 : 0;
  const int qpk      = (q_per_kv > 0) ? q_per_kv : 1;
  const int qpk_p2   = ((qpk & (qpk - 1)) == 0) ? 1 : 0;
  const int qpk_sh   = qpk_p2 ? (int)s_u32_find_first((unsigned int)qpk, SW_FIND_ONE | SW_LSB) : 0;
  const int r_beg    = s_i32_max(begin[0], 0);
  const int ql_init  = pf_div(r_beg, qpk, qpk_p2, qpk_sh);
  const int qrem_init = r_beg - ql_init * qpk;

#ifndef PF_ATTN_SINK
  // ---------------------------------------------------------------------------
  // Modes 0 (stage_q) & 1 (stage_kv): Unified compact SRAM stage / unpack / FP8 quant.
  // ---------------------------------------------------------------------------
  if (mode == 0 || mode == 1) {
    const int is_q     = (mode == 0) ? 1 : 0;
    const int d_head   = PF_DIM(t1, 0);
    const int n_tiles  = d_head >> 8;
    const int is_d512  = 0; if (n_tiles != 1) return;
    const int is_fp8   = 0; if (flags & PF_FLAG_FP8) return;
    const int is_int4  = (!is_q && (flags & PF_FLAG_KV_INT4)) ? 1 : 0;
    const int is_paged = (!is_q && (flags & PF_FLAG_KV_PAGED)) ? 1 : 0;
    const int is_swz   = (flags & PF_FLAG_SWZ) ? 1 : 0;
    const int do_qswz  = 0;
    const int is_flat  = (flags & PF_FLAG_FLAT_SCALES) ? 1 : 0;
    const int n_rows   = is_q ? PF_DIM(t1, 1) : tile_len;
    const int req_d0   = is_int4 ? (d_head >> 1) : d_head;
    int bad = (int)(d_head != 256 && d_head != 512) + (int)(n_rows <= 0) +
              (int)(PF_DIM(t1, 1) < n_rows) + (int)(PF_DIM(t0, 0) < req_d0) + (int)(kv_h < 0);
    if (is_fp8) bad += (int)(PF_DIM(t2, 0) < n_rows);
    const int blk_toks = is_paged ? PF_DIM(t0, 1) : 1;
    const int h_dim    = is_paged ? PF_DIM(t0, 2) : (head_maj ? PF_DIM(t0, 2) : PF_DIM(t0, 1));
    const int num_blks = is_paged ? PF_DIM(t0, 3) : 1;
    const int max_blks = is_paged ? PF_DIM(t4, 0) : 1;
    const int tok_lim  = is_q ? s_i32_min(t_q, head_maj ? PF_DIM(t0, 1) : PF_DIM(t0, 2))
                              : (is_paged ? t_kv : s_i32_min(t_kv, head_maj ? PF_DIM(t0, 1) : PF_DIM(t0, 2)));
    bad += (int)(is_q ? ((kv_h + 1) * qpk > h_dim) : (kv_h >= h_dim));
    bad += (int)(blk_toks <= 0) + (int)(num_blks <= 0) + (int)(max_blks <= 0);
    if (is_int4) {
      const int s_d0 = PF_DIM(t3, 0), s_d1 = PF_DIM(t3, 1), s_d2 = PF_DIM(t3, 2);
      if (is_paged) {
        bad += is_flat
                   ? ((int)(s_d0 < n_tiles * blk_toks) + (int)(s_d1 < h_dim) + (int)(s_d2 < num_blks))
                   : ((int)(s_d0 < n_tiles) + (int)(s_d1 < blk_toks) + (int)(s_d2 < h_dim) +
                      (int)(PF_DIM(t3, 3) < num_blks));
      } else {
        bad += (int)(s_d0 < n_tiles) + (head_maj ? ((int)(s_d1 < tok_lim) + (int)(s_d2 < h_dim))
                                                 : ((int)(s_d1 < h_dim) + (int)(s_d2 < tok_lim)));
      }
    }
    if (bad != 0) return;

    const int r_en  = s_i32_min(end[0], n_rows);

      // Zero-branch pipelined linear BF16 KV copy fast path (saturates HBM->SRAM bandwidth!).
    if (!is_q && !is_int4 && !is_paged && !is_fp8 && !head_maj && k_start >= 0) {
      const int v_en = s_i32_min(r_en, s_i32_max(0, tok_lim - k_start));
      int r = r_beg;
      const int r2 = (!is_d512) ? (r + ((v_en - r) & ~1)) : r;
      #pragma clang loop unroll(disable)
      for (; r < r2; r += 2) {
        const int g0 = k_start + r;
        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0,   kv_h, g0,     0, 0}, t0);
        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, kv_h, g0,     0, 0}, t0);
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   kv_h, g0 + 1, 0, 0}, t0);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, kv_h, g0 + 1, 0, 0}, t0);
        v_bf16_st_tnsr((int5){0,   r,     0, 0, 0}, t1, a0);
        v_bf16_st_tnsr((int5){128, r,     0, 0, 0}, t1, a1);
        v_bf16_st_tnsr((int5){0,   r + 1, 0, 0, 0}, t1, b0);
        v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, t1, b1);
      }
      #pragma clang loop unroll(disable)
      for (; r < r_en; ++r) {
        const int ok_r = (r < v_en) ? 1 : 0;
        const int g0 = k_start + r;
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const int col = ti << 8;
          const bfloat128 a0 = ok_r ? v_bf16_ld_tnsr_b((int5){col,       kv_h, g0, 0, 0}, t0) : zb;
          const bfloat128 a1 = ok_r ? v_bf16_ld_tnsr_b((int5){col + 128, kv_h, g0, 0, 0}, t0) : zb;
          v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, t1, a0);
          v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, t1, a1);
        }
      }
      return;
    }

    const int is_pow2 = ((blk_toks & (blk_toks - 1)) == 0) ? 1 : 0;
    const int blk_sh  = is_pow2 ? (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB) : 0;
    const int blk_msk = blk_toks - 1;
    const uchar256 lid8   = read_lane_id_1b_b();
    const uchar256 hi_bit = (lid8 & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 i4_lut = (is_int4 && is_fp8 && !is_d512)
                                ? pf_i4_fp8_lut(lid8)
                                : (uchar256)(unsigned char)0u;
    int last_lb = -1, last_pb = -1;

    if (!is_q && is_int4 && is_paged && is_pow2 && k_start >= 0) {
      const int v_en = s_i32_min(r_en, s_i32_max(0, tok_lim - k_start));
      int r = r_beg;
#ifdef Q413_PIPE8
      #pragma clang loop unroll(disable)
      for (; r + 7 < v_en; ) {
        const int tok0 = k_start + r;
        const int sl0 = tok0 & blk_msk;
        if (sl0 + 7 < blk_toks) {
          const int lb = tok0 >> blk_sh;
          int pb = -1;
          if (lb >= 0 && lb < max_blks) {
            if (lb != last_lb) {
              last_lb = lb;
              last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4));
            }
            pb = last_pb;
          }
          if (pb >= 0 && pb < num_blks) {
            const float s0 = pf_read_i4_scale(t3, 0, 1, sl0 + 0, kv_h, pb, 1, is_flat, head_maj);
            const float s1 = pf_read_i4_scale(t3, 0, 1, sl0 + 1, kv_h, pb, 1, is_flat, head_maj);
            const float s2 = pf_read_i4_scale(t3, 0, 1, sl0 + 2, kv_h, pb, 1, is_flat, head_maj);
            const float s3 = pf_read_i4_scale(t3, 0, 1, sl0 + 3, kv_h, pb, 1, is_flat, head_maj);
            const float s4 = pf_read_i4_scale(t3, 0, 1, sl0 + 4, kv_h, pb, 1, is_flat, head_maj);
            const float s5 = pf_read_i4_scale(t3, 0, 1, sl0 + 5, kv_h, pb, 1, is_flat, head_maj);
            const float s6 = pf_read_i4_scale(t3, 0, 1, sl0 + 6, kv_h, pb, 1, is_flat, head_maj);
            const float s7 = pf_read_i4_scale(t3, 0, 1, sl0 + 7, kv_h, pb, 1, is_flat, head_maj);
            const uchar256 u0 = v_u8_ld_tnsr_b((int5){0, sl0 + 0, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u1 = v_u8_ld_tnsr_b((int5){0, sl0 + 1, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u2 = v_u8_ld_tnsr_b((int5){0, sl0 + 2, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u3 = v_u8_ld_tnsr_b((int5){0, sl0 + 3, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u4 = v_u8_ld_tnsr_b((int5){0, sl0 + 4, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u5 = v_u8_ld_tnsr_b((int5){0, sl0 + 5, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u6 = v_u8_ld_tnsr_b((int5){0, sl0 + 6, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u7 = v_u8_ld_tnsr_b((int5){0, sl0 + 7, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            #define Q413_EMIT(k, uk, sk) do {               const char256 _c = ((char256)((uk) << (unsigned char)4u)) >> (char)4;               const bfloat256 _b = is_swz ? v_convert_i8_to_bf16_all_b(_c, 0) : convert_char256_to_bfloat256(_c, SW_LINEAR);               const bf16 _f = s_convert_f32_to_bf16((sk), SW_RHNE);               v_bf16_st_tnsr((int5){0,   r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v1, _f));               v_bf16_st_tnsr((int5){128, r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v2, _f));             } while (0)
            Q413_EMIT(0, u0, s0); Q413_EMIT(1, u1, s1); Q413_EMIT(2, u2, s2); Q413_EMIT(3, u3, s3);
            Q413_EMIT(4, u4, s4); Q413_EMIT(5, u5, s5); Q413_EMIT(6, u6, s6); Q413_EMIT(7, u7, s7);
            #undef Q413_EMIT
            r += 8;
            continue;
          }
        }
        {
          const int lb = tok0 >> blk_sh;
          int pb = -1;
          if (lb >= 0 && lb < max_blks) {
            if (lb != last_lb) { last_lb = lb; last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4)); }
            pb = last_pb;
          }
          if (pb < 0 || pb >= num_blks) {
            v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, zb);
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, zb);
          } else {
            const float s0 = pf_read_i4_scale(t3, 0, 1, sl0, kv_h, pb, 1, is_flat, head_maj);
            const uchar256 u = v_u8_ld_tnsr_b((int5){0, sl0, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const char256 si = ((char256)(u << (unsigned char)4u)) >> (char)4;
            const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0) : convert_char256_to_bfloat256(si, SW_LINEAR);
            const bf16 fs = s_convert_f32_to_bf16(s0, SW_RHNE);
            v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v1, fs));
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v2, fs));
          }
          ++r;
        }
      }
#else
      #pragma clang loop unroll(disable)
      for (; r + 3 < v_en; ) {
        const int tok0 = k_start + r;
        const int sl0 = tok0 & blk_msk;
        if (sl0 + 3 < blk_toks) {
          const int lb = tok0 >> blk_sh;
          int pb = -1;
          if (lb >= 0 && lb < max_blks) {
            if (lb != last_lb) { last_lb = lb; last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4)); }
            pb = last_pb;
          }
          if (pb >= 0 && pb < num_blks) {
            const float s0 = pf_read_i4_scale(t3, 0, 1, sl0 + 0, kv_h, pb, 1, is_flat, head_maj);
            const float s1 = pf_read_i4_scale(t3, 0, 1, sl0 + 1, kv_h, pb, 1, is_flat, head_maj);
            const float s2 = pf_read_i4_scale(t3, 0, 1, sl0 + 2, kv_h, pb, 1, is_flat, head_maj);
            const float s3 = pf_read_i4_scale(t3, 0, 1, sl0 + 3, kv_h, pb, 1, is_flat, head_maj);
            const uchar256 u0 = v_u8_ld_tnsr_b((int5){0, sl0 + 0, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u1 = v_u8_ld_tnsr_b((int5){0, sl0 + 1, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u2 = v_u8_ld_tnsr_b((int5){0, sl0 + 2, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const uchar256 u3 = v_u8_ld_tnsr_b((int5){0, sl0 + 3, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            #define Q413_EMIT(k, uk, sk) do {               const char256 _c = ((char256)((uk) << (unsigned char)4u)) >> (char)4;               const bfloat256 _b = is_swz ? v_convert_i8_to_bf16_all_b(_c, 0) : convert_char256_to_bfloat256(_c, SW_LINEAR);               const bf16 _f = s_convert_f32_to_bf16((sk), SW_RHNE);               v_bf16_st_tnsr((int5){0,   r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v1, _f));               v_bf16_st_tnsr((int5){128, r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v2, _f));             } while (0)
            Q413_EMIT(0, u0, s0); Q413_EMIT(1, u1, s1); Q413_EMIT(2, u2, s2); Q413_EMIT(3, u3, s3);
            #undef Q413_EMIT
            r += 4;
            continue;
          }
        }
        {
          const int lb = tok0 >> blk_sh;
          int pb = -1;
          if (lb >= 0 && lb < max_blks) {
            if (lb != last_lb) { last_lb = lb; last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4)); }
            pb = last_pb;
          }
          if (pb < 0 || pb >= num_blks) {
            v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, zb);
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, zb);
          } else {
            const float s0 = pf_read_i4_scale(t3, 0, 1, sl0, kv_h, pb, 1, is_flat, head_maj);
            const uchar256 u = v_u8_ld_tnsr_b((int5){0, sl0, kv_h, pb, 0}, t0, PF_LD_I4_SW);
            const char256 si = ((char256)(u << (unsigned char)4u)) >> (char)4;
            const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0) : convert_char256_to_bfloat256(si, SW_LINEAR);
            const bf16 fs = s_convert_f32_to_bf16(s0, SW_RHNE);
            v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v1, fs));
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v2, fs));
          }
          ++r;
        }
      }
#endif
      #pragma clang loop unroll(disable)
      for (; r < r_en; ++r) {
        const int tok = k_start + r;
        int valid = (tok >= 0 && tok < tok_lim) ? 1 : 0;
        int pb = -1, sl = tok & blk_msk;
        if (valid) {
          const int lb = tok >> blk_sh;
          if (lb >= 0 && lb < max_blks) {
            if (lb != last_lb) { last_lb = lb; last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4)); }
            pb = last_pb;
          }
          if (pb < 0 || pb >= num_blks) valid = 0;
        }
        if (!valid) {
          v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, zb);
          v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, zb);
        } else {
          const float s0 = pf_read_i4_scale(t3, 0, 1, sl, kv_h, pb, 1, is_flat, head_maj);
          const uchar256 u = v_u8_ld_tnsr_b((int5){0, sl, kv_h, pb, 0}, t0, PF_LD_I4_SW);
          const char256 si = ((char256)(u << (unsigned char)4u)) >> (char)4;
          const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0) : convert_char256_to_bfloat256(si, SW_LINEAR);
          const bf16 fs = s_convert_f32_to_bf16(s0, SW_RHNE);
          v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v1, fs));
          v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, v_bf16_mul_b(bf.v2, fs));
        }
      }
      return;
    }

#if defined(Q426_LIN) && (Q426_LIN > 0)
    if (!is_q && is_int4 && !is_paged && !head_maj && !is_fp8 && !is_d512 && k_start >= 0) {
      const int v_en = s_i32_min(r_en, s_i32_max(0, tok_lim - k_start));
      int r = r_beg;
#if defined(Q426_LIN_L0CS) && (Q426_LIN_L0CS == 1)
      #define Q426_SW_LD (PF_LD_I4_SW | SW_L0CS)
#else
      #define Q426_SW_LD PF_LD_I4_SW
#endif
#define Q426_EMIT_I4(k, uk, sk) do { \
        const char256 _c = ((char256)((uk) << (unsigned char)4u)) >> (char)4; \
        const bfloat256 _b = is_swz ? v_convert_i8_to_bf16_all_b(_c, 0) : convert_char256_to_bfloat256(_c, SW_LINEAR); \
        const bf16 _f = s_convert_f32_to_bf16((sk), SW_RHNE); \
        v_bf16_st_tnsr((int5){0,   r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v1, _f)); \
        v_bf16_st_tnsr((int5){128, r + (k), 0, 0, 0}, t1, v_bf16_mul_b(_b.v2, _f)); \
      } while (0)
#if Q426_LIN == 8
      #pragma clang loop unroll(disable)
      for (; r + 7 < v_en; r += 8) {
        const int tok0 = k_start + r;
        const float s0 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 0, 0, 0}, t3));
        const float s1 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 1, 0, 0}, t3));
        const float s2 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 2, 0, 0}, t3));
        const float s3 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 3, 0, 0}, t3));
        const float s4 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 4, 0, 0}, t3));
        const float s5 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 5, 0, 0}, t3));
        const float s6 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 6, 0, 0}, t3));
        const float s7 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 7, 0, 0}, t3));
        const uchar256 u0 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 0, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u1 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 1, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u2 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 2, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u3 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 3, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u4 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 4, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u5 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 5, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u6 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 6, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u7 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 7, 0, 0}, t0, Q426_SW_LD);
        Q426_EMIT_I4(0, u0, s0); Q426_EMIT_I4(1, u1, s1);
        Q426_EMIT_I4(2, u2, s2); Q426_EMIT_I4(3, u3, s3);
        Q426_EMIT_I4(4, u4, s4); Q426_EMIT_I4(5, u5, s5);
        Q426_EMIT_I4(6, u6, s6); Q426_EMIT_I4(7, u7, s7);
      }
#elif Q426_LIN == 4
      #pragma clang loop unroll(disable)
      for (; r + 3 < v_en; r += 4) {
        const int tok0 = k_start + r;
        const float s0 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 0, 0, 0}, t3));
        const float s1 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 1, 0, 0}, t3));
        const float s2 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 2, 0, 0}, t3));
        const float s3 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok0 + 3, 0, 0}, t3));
        const uchar256 u0 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 0, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u1 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 1, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u2 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 2, 0, 0}, t0, Q426_SW_LD);
        const uchar256 u3 = v_u8_ld_tnsr_b((int5){0, kv_h, tok0 + 3, 0, 0}, t0, Q426_SW_LD);
        Q426_EMIT_I4(0, u0, s0); Q426_EMIT_I4(1, u1, s1);
        Q426_EMIT_I4(2, u2, s2); Q426_EMIT_I4(3, u3, s3);
      }
#endif
      #pragma clang loop unroll(disable)
      for (; r < v_en; ++r) {
        const int tok = k_start + r;
        const float s0 = s_f32_ld_g(gen_addr((int5){0, kv_h, tok, 0, 0}, t3));
        const uchar256 u0 = v_u8_ld_tnsr_b((int5){0, kv_h, tok, 0, 0}, t0, Q426_SW_LD);
        Q426_EMIT_I4(0, u0, s0);
      }
      #pragma clang loop unroll(disable)
      for (; r < r_en; ++r) {
        v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, t1, zb);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t1, zb);
      }
#undef Q426_EMIT_I4
#undef Q426_SW_LD
      return;
    }
#endif

    int ql_cur = ql_init, qr_cur = qrem_init;
    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_en; ++r) {
      int h = kv_h;
      int tok = k_start + r;
      if (is_q) {
        tok = q_start + ql_cur;
        h   = kv_h * qpk + qr_cur;
      }
      if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
      int pb = 0, sl = tok;
      int valid = (tok >= 0 && tok < tok_lim) ? 1 : 0;
      if (valid && is_paged) {
        const int lb = pf_div(sl, blk_toks, is_pow2, blk_sh);
        sl = is_pow2 ? (sl & blk_msk) : (sl - lb * blk_toks);
        if (lb >= 0 && lb < max_blks) {
          if (lb != last_lb) {
            last_lb = lb;
            last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4));
          }
          pb = last_pb;
        } else {
          pb = -1;
        }
        if (pb < 0 || pb >= num_blks) valid = 0;
      }

      if (!valid) {
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          if (is_fp8) {
            v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1, zf8);
          } else {
            v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, zb);
            v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, zb);
          }
        }
        if (is_fp8) {
          v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, is_q ? (float64)1.0f : zf, 0, 0, 0);
        }
        continue;
      }

      const int5 base_c = is_paged
                              ? (int5){0, sl, h, pb, 0}
                              : (head_maj ? (int5){0, sl, h, 0, 0} : (int5){0, h, sl, 0, 0});

      if (!is_int4) {
        if (!is_fp8) {
          #pragma clang loop unroll(disable)
          for (int ti = 0; ti < n_tiles; ++ti) {
            int5 c = base_c; c[0] = ti << 8;
            const bfloat128 v0 = v_bf16_ld_tnsr_b(c, t0); c[0] += 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(c, t0);
            v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, v0);
            v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, v1);
          }
        } else {
          // Single-load BF16 -> FP8_143 (keeps v0..v3 in VRF; avoids 2nd HBM read!).
          int5 c = base_c;
          const bfloat128 v0 = v_bf16_ld_tnsr_b(c, t0); c[0] = 128;
          const bfloat128 v1 = v_bf16_ld_tnsr_b(c, t0);
          bfloat128 v2 = zb, v3 = zb;
          bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(v0), v_bf16_abs_b(v1));
          if (is_d512) {
            c[0] = 256; v2 = v_bf16_ld_tnsr_b(c, t0);
            c[0] = 384; v3 = v_bf16_ld_tnsr_b(c, t0);
            bmax = v_bf16_max_b(bmax, v_bf16_max_b(v_bf16_abs_b(v2), v_bf16_abs_b(v3)));
          }
          const float128 fm   = v_convert_bf16_to_f32_all_b(bmax);
          const float64 amax  = pf_red(v_f32_max_b(fm.v1, fm.v2), 0, m_xor4, m_xor2, m_xor1);
          const uint64 nz     = v_u32_sel_grt_f32_b(amax, 1.0e-34f, 1u, 0u);
          const float inv_den = 1.0f / 239.0f;
          const float64 sc    = v_f32_sel_eq_u32_b(nz, 1u, amax * inv_den, (float64)1.0f);
          const float64 inv_s = v_f32_sel_eq_u32_b(nz, 1u, pf_vrcp(sc), zf);
          v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, sc, 0, 0, 0);
          if (!do_qswz) {
            const bfloat128 inv_bf = convert_float128_to_bfloat128((float128){inv_s, inv_s},
                                                                   SW_LINEAR | SW_RHNE);
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
              const bfloat128 va = (ti == 0) ? v0 : v2;
              const bfloat128 vb = (ti == 0) ? v1 : v3;
              v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1,
                           convert_bfloat256_to_minifloat256(
                               (bfloat256){v_bf16_mul_b(va, inv_bf), v_bf16_mul_b(vb, inv_bf)},
                               SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
          } else {
            const uint64 base_a  = 0x80u | grp_bit | ((lid & 7u) >> 1u);
            const uchar256 idx_a = (uchar256)(base_a * 0x01010101u);
            const uchar256 idx_b = (uchar256)((base_a | 4u) * 0x01010101u);
            const uint64 is_odd  = lid & 1u;
            const float128 fa = convert_bfloat128_to_float128(v0, SW_LINEAR);
            const float128 fb = convert_bfloat128_to_float128(v1, SW_LINEAR);
            bfloat128 ob0 = zb, ob1 = zb;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 2; ++p) {
              const float64 a = ((p == 0) ? fa.v1 : fa.v2) * inv_s;
              const float64 b = ((p == 0) ? fb.v1 : fb.v2) * inv_s;
              const float64 z_a = v_f32_sel_eq_u32_b(
                  is_odd, 0u, v_f32_shuffle_b(a, idx_a, 0, a), v_f32_shuffle_b(b, idx_a, 0, b));
              const float64 z_b = v_f32_sel_eq_u32_b(
                  is_odd, 0u, v_f32_shuffle_b(a, idx_b, 0, a), v_f32_shuffle_b(b, idx_b, 0, b));
              const float64 zag = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, PF_SW_G1_TO_G0, z_a);
              const float64 zbg = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, PF_SW_G0_TO_G1, z_b);
              float64 o0 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
              o0 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), o0);
              o0 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), o0);
              o0 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), o0);
              float64 o1 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
              o1 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), o1);
              o1 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), o1);
              o1 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), o1);
              const bfloat128 cur = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
              if (p == 0) ob0 = cur; else ob1 = cur;
            }
            v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t1,
                         convert_bfloat256_to_minifloat256((bfloat256){ob0, ob1},
                                                           SW_LINEAR | SW_RHNE | SW_CLIP_FP));
          }
        }
      } else {
        const int ns_rd = (is_d512 && !(is_fp8 && !is_d512)) ? 2 : 1;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int si = 0; si < ns_rd; ++si) {
          const float sv_sc = pf_read_i4_scale(t3, si, n_tiles, sl, h, pb, is_paged, is_flat, head_maj);
          if (si == 0) s0 = sv_sc; else s1 = sv_sc;
        }
        if (is_fp8 && !is_d512) {
          const uchar256 u = v_u8_ld_tnsr_b(base_c, t0, PF_LD_I4_SW);
          v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t1,
                       (minifloat256)v_u8_shuffle_b(i4_lut, u | hi_bit, 0, i4_lut));
          v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, (float64)s0, 0, 0, 0);
          continue;
        }
        if (!is_d512) s1 = s0;
        float inv_ss = 1.0f;
        if (is_fp8) {
          const float ss = s_f32_max(s_f32_abs(s0), s_f32_abs(s1)) * (8.0f / 239.0f);
          inv_ss = pf_srcp(ss);
          v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, (float64)ss, 0, 0, 0);
        }
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          int5 c = base_c; c[0] = ti << 7;
          const uchar256 u  = v_u8_ld_tnsr_b(c, t0, PF_LD_I4_SW);
          const char256  si = ((char256)(u << (unsigned char)4u)) >> (char)4;
          const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0)
                                      : convert_char256_to_bfloat256(si, SW_LINEAR);
          const bf16 fs = s_convert_f32_to_bf16(((ti == 0) ? s0 : s1) * inv_ss, SW_RHNE);
          const bfloat128 b0 = v_bf16_mul_b(bf.v1, fs);
          const bfloat128 b1 = v_bf16_mul_b(bf.v2, fs);
          if (is_fp8) {
            v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1,
                         convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                           SW_LINEAR | SW_RHNE | SW_CLIP_FP));
          } else {
            v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, b0);
            v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, b1);
          }
        }
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 2: softmax_causal_tile (read-only FP32 S_tile -> BF16/FP8 P_tile + ml_tile)
  // ---------------------------------------------------------------------------
  if (mode == 2) {
    const int num_rows  = PF_DIM(t0, 1);
    const int p_fp8     = 0; if (flags & PF_FLAG_FP8) return;
    const int align_msk = p_fp8 ? 255 : 127;
    int bad2 = (int)(tile_len <= 0) + (int)((tile_len & align_msk) != 0) +
               (int)(s_i32_min(PF_DIM(t0, 0), PF_DIM(t3, 0)) < tile_len) +
               (int)(PF_DIM(t3, 1) < num_rows) + (int)(PF_DIM(t4, 0) < 4) +
               (int)(PF_DIM(t4, 1) < num_rows);
    if (bad2 != 0) return;

    const int use_ks   = 0; if (flags & PF_FLAG_K_SCALE) return;
    const int use_vs   = 0; if (flags & PF_FLAG_V_SCALE) return;
    const int use_qs   = 0; if (flags & PF_FLAG_Q_SCALE) return;
    const int is_caus  = (flags & PF_FLAG_CAUSAL) ? 1 : 0;
    const int hint_unm = (flags & PF_FLAG_UNMASKED) ? 1 : 0;
    const int has_win  = 0; if (window_size > 0) return;
    const float raw_cap = (flags & PF_FLAG_SOFTCAP) ? softcap : 0.0f;
    const int cap_ok_s  = pf_is_pos_normal(raw_cap);
    const float cap_l2  = cap_ok_s ? (raw_cap * PF_LOG2E_F32) : 0.0f;
    union { float f; unsigned int u; } cap_u;
    cap_u.f = cap_l2;
    const int use_scap  = 0; if (cap_ok_s) return;
    const float inv_cl2 = use_scap ? pf_srcp(cap_l2) : 1.0f;
    if (use_ks) bad2 += (int)(PF_DIM(t1, 0) < tile_len);
    if (use_vs) bad2 += (int)(PF_DIM(t2, 0) < tile_len);
    if (use_qs) bad2 += (int)(PF_DIM(t5, 0) < num_rows);
    if (bad2 != 0) return;

    const int r_en     = s_i32_min(end[0], num_rows);
    const int fast_bf  = (!use_ks && !use_vs && !p_fp8 && (tile_len & 255) == 0) ? 1 : 0;
    const int fast_f8  = (use_ks && use_vs && p_fp8 && (tile_len & 255) == 0) ? 1 : 0;
    const float64 sent = (float64)PF_MASK_SENT;

    int ql_cur = ql_init, qr_cur = qrem_init;
    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_en; ++r) {
      int c_lo = 0, c_val = tile_len;
      const int ql_r = ql_cur;
      if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
      if (!hint_unm) {
        const int q_tok = q_start + ql_r;
        if (q_tok < 0 || q_tok >= t_q) {
          c_val = 0;
        } else {
          const int q_pos = q_offset + q_tok;
          const int k_hi  = is_caus ? s_i32_min(t_kv, q_pos + 1) : t_kv;
          c_val = s_i32_max(0, s_i32_min(tile_len, k_hi - k_start));
          if (has_win) {
            const int k_lo = s_i32_max(0, q_pos + 1 - window_size);
            c_lo = s_i32_max(0, s_i32_min(c_val, k_lo - k_start));
          }
        }
      }

      float64 m_vec = (float64)PF_NEG_INF_F32;
      float64 p_sc  = (float64)1.0f;
      float64 lv    = zf;
      int c_vpad    = 0;
      int c_zpre    = 0;
      const int row_nonempty = (c_lo < c_val) ? 1 : 0;
      if (row_nonempty) {
      const float row_sc = use_qs ? (scale_log2e * s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t5)))
                                  : scale_log2e;
      const int use_fast = (!use_scap && c_lo == 0 && (fast_bf || fast_f8)) ? 1 : 0;
      const int c_q4     = use_fast ? (c_val & ~255) : (c_lo & ~63);

      // -----------------------------------------------------------------------
      // Pass 1: Zero-branch vectorized prefix [0, c_q4) + shared compact tail [c_q4, c_val).
      // -----------------------------------------------------------------------
      float64 mx = sent, ux = sent;
      if (use_fast && fast_bf) {
        if (c_q4 > 0) {
          float64 mx0 = sent, mx1 = sent, mx2 = sent, mx3 = sent;
          int5 c1 = {0, r, 0, 0, 0};
          #pragma clang loop unroll(disable)
          for (int c = 0; c < c_q4; c += 256) {
            const float64 a0 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
            const float64 a1 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
            const float64 a2 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
            const float64 a3 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
            mx0 = v_f32_max_b(mx0, a0);
            mx1 = v_f32_max_b(mx1, a1);
            mx2 = v_f32_max_b(mx2, a2);
            mx3 = v_f32_max_b(mx3, a3);
          }
          mx = v_f32_max_b(v_f32_max_b(v_f32_max_b(mx0, mx1), v_f32_max_b(mx2, mx3)) * row_sc,
                           (float64)PF_NEG_INF_F32);
        }
      } else if (use_fast && fast_f8 && c_q4 > 0) {
        float64 mx0 = sent, mx1 = sent, ux0 = sent, ux1 = sent;
        int5 cs1 = {0, r, 0, 0, 0}, ck1 = {0, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int c = 0; c < c_q4; c += 128) {
          const float64 ks0 = v_f32_ld_tnsr_b(ck1, t1);
          const float64 vt0 = v_f32_abs_b(v_f32_ld_tnsr_b(ck1, t2)); ck1[0] += 64;
          const float64 ks1 = v_f32_ld_tnsr_b(ck1, t1);
          const float64 vt1 = v_f32_abs_b(v_f32_ld_tnsr_b(ck1, t2)); ck1[0] += 64;
          const float64 s0 = v_f32_max_b((v_f32_ld_tnsr_b(cs1, t0) * row_sc) * ks0,
                                         (float64)PF_NEG_INF_F32); cs1[0] += 64;
          const float64 s1 = v_f32_max_b((v_f32_ld_tnsr_b(cs1, t0) * row_sc) * ks1,
                                         (float64)PF_NEG_INF_F32); cs1[0] += 64;
          mx0 = v_f32_max_b(mx0, s0);
          mx1 = v_f32_max_b(mx1, s1);
          const int64 ec0   = (int64)(((uint64)vt0 + 0x007FFFFFu) >> 23u) - 127;
          const int64 ec1   = (int64)(((uint64)vt1 + 0x007FFFFFu) >> 23u) - 127;
          ux0 = v_f32_max_b(ux0, v_f32_sel_grt_f32_b(vt0, 1.17549435e-38f,
                                                     s0 + v_convert_i32_to_f32_b(ec0, SW_RHNE), sent));
          ux1 = v_f32_max_b(ux1, v_f32_sel_grt_f32_b(vt1, 1.17549435e-38f,
                                                     s1 + v_convert_i32_to_f32_b(ec1, SW_RHNE), sent));
        }
        mx = v_f32_max_b(mx0, mx1);
        ux = v_f32_max_b(ux0, ux1);
      }

      // Shared compact 1-way general/tail loop across Pass 0 (max) and Pass 1 (exp2 + pack),
      // keeping fast BF16/FP8 prefixes untouched and instantiating pf_tanh_f32 exactly once.
      float64 neg_m = zf;
      float64 inv_p = p_fp8 ? (float64)128.0f : (float64)1.0f;
      float64 sm    = zf;
      int c_p2      = use_fast ? c_q4 : (c_lo & ~align_msk);
      #pragma clang loop unroll(disable)
      for (int pass = 0; pass < 2; ++pass) {
        const int t_beg = (pass == 0) ? c_q4 : c_p2;
        const int t_end = (pass == 0) ? c_val : c_vpad;
        float64 e_prev = zf;
        bfloat128 b_prev = zb;
        #pragma clang loop unroll(disable)
        for (int c = t_beg; c < t_end; c += 64) {
          float64 ev = zf;
          if (pass == 0 || (c < c_val && c + 64 > c_lo)) {
            float64 sv = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0) * row_sc;
            if (use_ks) sv = sv * v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t1);
            const int n_exp = use_scap + pass;
            float64 e_res = zf;
            float64 sc_cl = zf;
            #pragma clang loop unroll(disable)
            for (int ek = 0; ek < n_exp; ++ek) {
              const int do_th = (use_scap && ek == 0) ? 1 : 0;
              const float64 sx = sv * (float64)inv_cl2;
              const uint64 xbits = (uint64)sx;
              const uint64 xabs = xbits & 0x7FFFFFFFu;
              const float64 ax = (float64)xabs;
              sc_cl = v_f32_max_b(sv, (float64)PF_NEG_INF_F32);
              const float64 ex_arg = do_th ? (ax * (float64)PF_NEG_2LOG2E_F32) : (sc_cl + neg_m);
              e_res = pf_vexp2_one(ex_arg, zf);
              if (do_th) {
                const float64 u = ax * ax;
                float64 p = 2.298947191e-03f;
                p = v_f32_mac_b(p, u, -8.350013755e-03f, 0);
                p = v_f32_mac_b(p, u, 2.177099697e-02f, 0);
                p = v_f32_mac_b(p, u, -5.395955220e-02f, 0);
                p = v_f32_mac_b(p, u, 1.333330572e-01f, 0);
                p = v_f32_mac_b(p, u, -3.333333433e-01f, 0);
                const float64 t_small = v_f32_mac_b(ax * u, p, ax, 0);
                const float64 d = 1.0f + e_res;
                float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
                #pragma clang loop unroll(disable)
                for (int ni = 0; ni < 3; ++ni) y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
                const float64 mag = v_f32_sel_less_f32_b(ax, 0.625f, t_small, 1.0f - (2.0f * e_res) * y);
                const float64 tr = (float64)((xbits & 0x80000000u) | (uint64)mag);
                sv = (float64)cap_l2 * v_f32_sel_grt_u32_b(xabs, 0x7F800000u, sx, tr);
              }
            }
            const uint64 ok = v_u32_sel_geq_i32_b(lid_i + c, c_lo, 1u, 0u) &
                              v_u32_sel_less_i32_b(lid_i + c, c_val, 1u, 0u);
            if (pass == 0) {
              sc_cl = v_f32_max_b(sv, (float64)PF_NEG_INF_F32);
              const float64 svm = v_f32_sel_eq_u32_b(ok, 1u, sc_cl, sent);
              mx = v_f32_max_b(mx, svm);
              if (use_vs) {
                const float64 vt = v_f32_abs_b(v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2));
                const int64 ec   = (int64)(((uint64)vt + 0x007FFFFFu) >> 23u) - 127;
                const uint64 vok = ok & v_u32_sel_grt_f32_b(vt, 1.17549435e-38f, 1u, 0u);
                ux = v_f32_max_b(ux, v_f32_sel_eq_u32_b(vok, 1u, svm + v_convert_i32_to_f32_b(ec, SW_RHNE), sent));
              }
            } else {
              ev = v_f32_sel_eq_u32_b(ok, 1u, e_res, zf);
              sm = sm + ev;
              if (use_vs) ev = v_f32_sel_eq_u32_b(ok, 1u, (ev * v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2)) * inv_p, zf);
              else if (p_fp8) ev = ev * inv_p;
            }
          }
          if (pass != 0) {
            if ((c & 64) == 0) {
              e_prev = ev;
            } else {
              const bfloat128 bc = convert_float128_to_bfloat128((float128){e_prev, ev}, SW_LINEAR | SW_RHNE);
              if (!p_fp8) v_bf16_st_tnsr((int5){c - 64, r, 0, 0, 0}, t3, bc);
              else if ((c & 128) == 0) b_prev = bc;
              else v_f8_st_tnsr((int5){c - 192, r, 0, 0, 0}, t3,
                                convert_bfloat256_to_minifloat256((bfloat256){b_prev, bc},
                                                                  SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
          }
        }
        // Single shared horizontal max/sum reduction across pass 0 (mx, ux) and pass 1 (sm).
        float64 u_vec = sent;
        const int n_red = (pass == 0) ? (1 + use_vs) : 1;
        #pragma clang loop unroll(disable)
        for (int ri = 0; ri < n_red; ++ri) {
          const float64 rin = (pass != 0) ? sm : ((ri == 0) ? mx : ux);
          const float64 rv = pf_red(rin, pass, m_xor4, m_xor2, m_xor1);
          if (pass != 0) lv = rv;
          else if (ri == 0) m_vec = rv;
          else u_vec = rv;
        }
        if (pass != 0) break;
      neg_m = zf - m_vec;
      p_sc = p_fp8 ? (float64)(1.0f / 128.0f) : (float64)1.0f;
      if (use_vs) {
        const uint64 uok = v_u32_sel_grt_f32_b(u_vec, (float64)PF_MASK_THRESH, 1u, 0u);
        const int64 kk   = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((u_vec - m_vec) + 0.51f, SW_RHNE), -118), 118);
        p_sc  = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(kk + 120, 23), (float64)1.0f);
        inv_p = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(134 - kk, 23), zf);
      }

      // -----------------------------------------------------------------------
      // Pass 2: Zero-branch vectorized prefix [0, c_q4) (tail runs in pass == 1 above).
      // -----------------------------------------------------------------------
      if (use_fast && fast_bf && c_q4 > 0) {
        // P6-13: SW-pipelined loads + incrementing int5 + explicit v_f32_mac_b (0-ULP deg-5 default,
        // opt-in deg-4 via PF_FLAG_EXP2_DEG4 or deg-3 Estrin via PF_FLAG_EXP2_DEG3_ESTRIN).
        float64 sm0 = zf, sm1 = zf, sm2 = zf, sm3 = zf;
        int5 ci = {0, r, 0, 0, 0};
        int5 co = {0, r, 0, 0, 0};
        const int nq = c_q4 >> 8;
        const float64 v10 = (float64)1.0f;
        float64 s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
        float64 s1 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
        float64 s2 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
        float64 s3 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
        if (flags & PF_FLAG_EXP2_DEG3_ESTRIN) {
          // Dedicated zero-branch Deg-3 Estrin loop (live Card 5: 21.99 us = 1.36x!).
          const float64 vc2 = (float64)PF_D3_C2;
          #pragma clang loop unroll(disable)
          for (int q = 0; q < nq; ++q) {
            const float64 d0 = v_f32_max_b(v_f32_mac_b(s0, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
            const float64 d1 = v_f32_max_b(v_f32_mac_b(s1, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
            const float64 d2 = v_f32_max_b(v_f32_mac_b(s2, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
            const float64 d3 = v_f32_max_b(v_f32_mac_b(s3, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
            if (q + 1 < nq) {
              s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s1 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s2 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s3 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
            }
            const int64 n0 = v_convert_f32_to_i32_b(d0, SW_RHNE);
            const int64 n1 = v_convert_f32_to_i32_b(d1, SW_RHNE);
            const int64 n2 = v_convert_f32_to_i32_b(d2, SW_RHNE);
            const int64 n3 = v_convert_f32_to_i32_b(d3, SW_RHNE);
            const float64 f0 = d0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
            const float64 f1 = d1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
            const float64 f2 = d2 - v_convert_i32_to_f32_b(n2, SW_RHNE);
            const float64 f3 = d3 - v_convert_i32_to_f32_b(n3, SW_RHNE);
            const float64 a0 = v_f32_mac_b(f0, PF_D3_C1, v10, 0);
            const float64 a1 = v_f32_mac_b(f1, PF_D3_C1, v10, 0);
            const float64 a2 = v_f32_mac_b(f2, PF_D3_C1, v10, 0);
            const float64 a3 = v_f32_mac_b(f3, PF_D3_C1, v10, 0);
            const float64 b0 = v_f32_mac_b(f0, PF_D3_C3, vc2, 0);
            const float64 b1 = v_f32_mac_b(f1, PF_D3_C3, vc2, 0);
            const float64 b2 = v_f32_mac_b(f2, PF_D3_C3, vc2, 0);
            const float64 b3 = v_f32_mac_b(f3, PF_D3_C3, vc2, 0);
            const float64 p0 = v_f32_mac_b(f0 * f0, b0, a0, 0);
            const float64 p1 = v_f32_mac_b(f1 * f1, b1, a1, 0);
            const float64 p2 = v_f32_mac_b(f2 * f2, b2, a2, 0);
            const float64 p3 = v_f32_mac_b(f3 * f3, b3, a3, 0);
            const float64 r0 = (float64)v_i32_add_b((int64)p0, v_i32_shl_b(n0, 23));
            const float64 r1 = (float64)v_i32_add_b((int64)p1, v_i32_shl_b(n1, 23));
            const float64 r2 = (float64)v_i32_add_b((int64)p2, v_i32_shl_b(n2, 23));
            const float64 r3 = (float64)v_i32_add_b((int64)p3, v_i32_shl_b(n3, 23));
            // P2-5: flush x < -125.0f (`r < 2^-125`) to exact 0.0f matching tail/FP8 (0 extra VRFs!).
            const float64 e0 = v_f32_sel_less_f32_b(r0, PF_EXP2_FLOOR_F32, zf, r0);
            const float64 e1 = v_f32_sel_less_f32_b(r1, PF_EXP2_FLOOR_F32, zf, r1);
            const float64 e2 = v_f32_sel_less_f32_b(r2, PF_EXP2_FLOOR_F32, zf, r2);
            const float64 e3 = v_f32_sel_less_f32_b(r3, PF_EXP2_FLOOR_F32, zf, r3);
            sm0 = sm0 + e0; sm1 = sm1 + e1; sm2 = sm2 + e2; sm3 = sm3 + e3;
            v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
            v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e2, e3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
          }
        } else {

            const int ci_max = c_q4 - 64;
            #pragma clang loop unroll(disable)
            for (int q = 0; q < nq; ++q) {
              const float64 d0 = v_f32_max_b(v_f32_mac_b(s0, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
              const float64 d1 = v_f32_max_b(v_f32_mac_b(s1, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
              const float64 d2 = v_f32_max_b(v_f32_mac_b(s2, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
              const float64 d3 = v_f32_max_b(v_f32_mac_b(s3, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
              ci[0] = s_i32_min(ci[0], ci_max - 192);
              s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s1 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s2 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              s3 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
              const int64 n0 = v_convert_f32_to_i32_b(d0, SW_RHNE);
              const int64 n1 = v_convert_f32_to_i32_b(d1, SW_RHNE);
              const int64 n2 = v_convert_f32_to_i32_b(d2, SW_RHNE);
              const int64 n3 = v_convert_f32_to_i32_b(d3, SW_RHNE);
              const float64 f0 = d0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
              const float64 f1 = d1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
              const float64 f2 = d2 - v_convert_i32_to_f32_b(n2, SW_RHNE);
              const float64 f3 = d3 - v_convert_i32_to_f32_b(n3, SW_RHNE);
              float64 p0 = v_f32_mac_b(f0, PF_E2_C5, (float64)PF_E2_C4, 0);
              float64 p1 = v_f32_mac_b(f1, PF_E2_C5, (float64)PF_E2_C4, 0);
              float64 p2 = v_f32_mac_b(f2, PF_E2_C5, (float64)PF_E2_C4, 0);
              float64 p3 = v_f32_mac_b(f3, PF_E2_C5, (float64)PF_E2_C4, 0);
              p0 = v_f32_mac_b(p0, f0, (float64)PF_E2_C3, 0); p1 = v_f32_mac_b(p1, f1, (float64)PF_E2_C3, 0);
              p2 = v_f32_mac_b(p2, f2, (float64)PF_E2_C3, 0); p3 = v_f32_mac_b(p3, f3, (float64)PF_E2_C3, 0);
              p0 = v_f32_mac_b(p0, f0, (float64)PF_E2_C2, 0); p1 = v_f32_mac_b(p1, f1, (float64)PF_E2_C2, 0);
              p2 = v_f32_mac_b(p2, f2, (float64)PF_E2_C2, 0); p3 = v_f32_mac_b(p3, f3, (float64)PF_E2_C2, 0);
              p0 = v_f32_mac_b(p0, f0, (float64)PF_E2_C1, 0); p1 = v_f32_mac_b(p1, f1, (float64)PF_E2_C1, 0);
              p2 = v_f32_mac_b(p2, f2, (float64)PF_E2_C1, 0); p3 = v_f32_mac_b(p3, f3, (float64)PF_E2_C1, 0);
              p0 = v_f32_mac_b(p0, f0, (float64)1.0f, 0);     p1 = v_f32_mac_b(p1, f1, (float64)1.0f, 0);
              p2 = v_f32_mac_b(p2, f2, (float64)1.0f, 0);     p3 = v_f32_mac_b(p3, f3, (float64)1.0f, 0);
              const float64 r0 = (float64)v_i32_add_b((int64)p0, v_i32_shl_b(n0, 23));
              const float64 r1 = (float64)v_i32_add_b((int64)p1, v_i32_shl_b(n1, 23));
              const float64 r2 = (float64)v_i32_add_b((int64)p2, v_i32_shl_b(n2, 23));
              const float64 r3 = (float64)v_i32_add_b((int64)p3, v_i32_shl_b(n3, 23));
              const float64 e0 = v_f32_sel_less_f32_b(r0, PF_EXP2_FLOOR_F32, zf, r0);
              const float64 e1 = v_f32_sel_less_f32_b(r1, PF_EXP2_FLOOR_F32, zf, r1);
              const float64 e2 = v_f32_sel_less_f32_b(r2, PF_EXP2_FLOOR_F32, zf, r2);
              const float64 e3 = v_f32_sel_less_f32_b(r3, PF_EXP2_FLOOR_F32, zf, r3);
              sm0 = sm0 + e0; sm1 = sm1 + e1; sm2 = sm2 + e2; sm3 = sm3 + e3;
              v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
              v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e2, e3}, SW_LINEAR | SW_RHNE)); co[0] += 128;

            }
        }
        sm = (sm0 + sm1) + (sm2 + sm3);
      } else if (use_fast && fast_f8 && c_q4 > 0) {
        const float64 vc4 = (float64)PF_E2_C4, vc3 = (float64)PF_E2_C3;
        const float64 vc2 = (float64)PF_E2_C2, vc1 = (float64)PF_E2_C1, v10 = (float64)1.0f;
        float64 sm0 = zf, sm1 = zf;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < c_q4; c += 256) {
          bfloat128 b0 = zb, b1 = zb;
          #pragma clang loop unroll(disable)
          for (int h2 = 0; h2 < 2; ++h2) {
            const int cc = c + (h2 << 7);
            const float64 x0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cc,      r, 0, 0, 0}, t0) * row_sc,
                                           v_f32_ld_tnsr_b((int5){cc,      0, 0, 0, 0}, t1), neg_m, 0);
            const float64 x1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cc + 64, r, 0, 0, 0}, t0) * row_sc,
                                           v_f32_ld_tnsr_b((int5){cc + 64, 0, 0, 0, 0}, t1), neg_m, 0);
            float64 e0, e1;
            PF_EXP2_PAIR_FLUSH(x0, x1, e0, e1, vc4, vc3, vc2, vc1, v10, zf);
            sm0 = sm0 + e0; sm1 = sm1 + e1;
            e0 = (e0 * v_f32_ld_tnsr_b((int5){cc,      0, 0, 0, 0}, t2)) * inv_p;
            e1 = (e1 * v_f32_ld_tnsr_b((int5){cc + 64, 0, 0, 0, 0}, t2)) * inv_p;
            const bfloat128 bc = convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE);
            if (h2 == 0) b0 = bc; else b1 = bc;
          }
          v_f8_st_tnsr((int5){c, r, 0, 0, 0}, t3,
                       convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                         SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        sm = sm0 + sm1;
      } else {
        c_zpre = c_p2;
      }

      c_vpad = s_i32_min(tile_len, (c_val + align_msk) & ~align_msk);
      }
      }
      #pragma clang loop unroll(disable)
      for (int zs = 0; zs < 2; ++zs) {
        const int zbeg = (zs == 0) ? 0 : c_vpad;
        const int zend = (zs == 0) ? c_zpre : tile_len;
        #pragma clang loop unroll(disable)
        for (int cz = zbeg; cz < zend; cz += 128) {
          if (!p_fp8) v_bf16_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zb);
          else if ((cz & 128) == 0) v_f8_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zf8);
        }
      }
      float64 ml = v_f32_sel_eq_u32_b(lid, 0u, m_vec, lv);
      ml = v_f32_sel_eq_u32_b(lid, 2u, p_sc, ml);
      ml = v_f32_sel_eq_u32_b(lid, 3u, row_nonempty ? (float64)1.0f : zf, ml);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t4, ml, 3, 0, 0);
    }
    return;
  }

#else
  // The sink variant is the mode 3 merge_finalize kernel only (the base kernel runs modes 0 to 2); any other
  // mode writes nothing. Keeps the variant far under the 64 KiB I-cache gate.
  (void)lid_i; (void)m_xor4; (void)m_xor2; (void)m_xor1; (void)zf8; (void)ql_init; (void)qrem_init;
  (void)scale_log2e; (void)tile_len; (void)k_start; (void)t_kv; (void)q_offset; (void)window_size; (void)softcap;
#endif
  // ---------------------------------------------------------------------------
  // Mode 3: merge_finalize (zero-branch 4-vec unrolled steady-state + finalize)
  // ---------------------------------------------------------------------------
  if (mode == 3) {
    const int d_head  = PF_DIM(t0, 0);
    const int m_rows  = PF_DIM(t0, 1);
    const int rst_acc = (flags & PF_FLAG_RESET_ACC) ? 1 : 0;
    const int fin_bf  = (flags & PF_FLAG_FINALIZE) ? 1 : 0;
    const int unswz   = (fin_bf && d_head == 256 && (flags & PF_FLAG_SWZ)) ? 1 : 0;
    const int wr_ml   = (fin_bf && (flags & PF_FLAG_WRITE_ML)) ? 1 : 0;
    const int direct1 = (rst_acc && fin_bf) ? 1 : 0;
    int bad3 = (int)(d_head != 256 && d_head != 512) + (int)(m_rows <= 0) +
               (int)(PF_DIM(t1, 0) < 4) + (int)(PF_DIM(t1, 1) < m_rows);
    if (!direct1) {
      bad3 += (int)(PF_DIM(t2, 0) < d_head) + (int)(PF_DIM(t2, 1) < m_rows) +
              (int)(PF_DIM(t3, 0) < 2) + (int)(PF_DIM(t3, 1) < m_rows);
    }
    const int hq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 2) : PF_DIM(t4, 1)) : 0;
    const int tq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 1) : PF_DIM(t4, 2)) : 0;
    if (fin_bf) bad3 += (int)(PF_DIM(t4, 0) < d_head) + (int)(kv_h < 0) + (int)((kv_h + 1) * qpk > hq_dim);
    if (wr_ml) {
      const int m_d1 = PF_DIM(t5, 1), m_d2 = PF_DIM(t5, 2);
      bad3 += (int)(PF_DIM(t5, 0) < 2) + (head_maj ? ((int)(m_d1 < tq_dim) + (int)(m_d2 < hq_dim))
                                                   : ((int)(m_d1 < hq_dim) + (int)(m_d2 < tq_dim)));
    }
#ifdef PF_ATTN_SINK
    if (fin_bf && (flags & PF_FLAG_SINK)) bad3 += (int)(PF_DIM(t6, 0) < hq_dim);
#endif
    if (bad3 != 0) return;
    const int eff_tq  = fin_bf ? s_i32_min(t_q, tq_dim) : t_q;
    const int n_tiles = d_head >> 8;
    const int r_en    = s_i32_min(end[0], m_rows);

    int ql_cur = ql_init, qr_cur = qrem_init;
    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_en; ++r) {
      int q_tok = 0, h = 0;
      if (fin_bf) {
        q_tok = q_start + ql_cur;
        h     = kv_h * qpk + qr_cur;
      }
      if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
      if (fin_bf && (q_tok < 0 || q_tok >= eff_tq)) continue;

      const float mo = rst_acc ? PF_NEG_INF_F32 : s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t3));
      const float lo = rst_acc ? 0.0f           : s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t3));
      const float mt = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t1));
      const float lt = s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t1));
      const float ps = s_f32_ld_g(gen_addr((int5){2, r, 0, 0, 0}, t1));

      const int nan_row = ((int)(mo != mo) + (int)(lo != lo) + (int)(mt != mt) +
                           (int)(lt != lt) + (int)(ps != ps)) != 0 ? 1 : 0;
      if (!nan_row && lt <= 0.0f && !rst_acc && !fin_bf) continue;

      float mn = PF_NEG_INF_F32, ln = 0.0f, ao = 0.0f, an = 0.0f;
      if (nan_row) {
        mn = mo + lo + mt + lt + ps;
        ln = mn;
      } else if (lo > 0.0f && lt > 0.0f) {
        const int gt = (mt > mo) ? 1 : 0;
        mn = gt ? mt : mo;
        const float e = (mt == mo) ? 1.0f : pf_sexp2_neg(gt ? (mo - mt) : (mt - mo));
        ao = gt ? e : 1.0f;
        an = gt ? 1.0f : e;
        ln = lo * ao + lt * an;
      } else if (lo > 0.0f) {
        mn = mo; ln = lo; ao = 1.0f;
      } else if (lt > 0.0f) {
        mn = mt; ln = lt; an = 1.0f;
      }

      // Fast steady-state branch-free 4-vector unrolled SRAM accumulate (90%+ of calls!).
      if (!nan_row && !fin_bf && lo > 0.0f && lt > 0.0f) {
        const float van_s = an * ps;
        int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          v_f32_st_tnsr(cs, t2, v_f32_mac_b(b0, van_s, a0 * ao, 0)); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, v_f32_mac_b(b1, van_s, a1 * ao, 0)); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, v_f32_mac_b(b2, van_s, a2 * ao, 0)); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, v_f32_mac_b(b3, van_s, a3 * ao, 0)); cs[0] += 64;
        }
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3,
                              v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln), 1, 0, 0);
        continue;
      }
#if defined(Q426_M3_FAST) && (Q426_M3_FAST == 1)
      // Fast 4-vec reset-acc (i=0: ~28% of Mode-3 calls, zero t2 loads).
      if (!nan_row && !fin_bf && rst_acc && lt > 0.0f) {
        const float64 van_s = (float64)(an * ps);
        int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          v_f32_st_tnsr(cs, t2, b0 * van_s); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, b1 * van_s); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, b2 * van_s); cs[0] += 64;
          v_f32_st_tnsr(cs, t2, b3 * van_s); cs[0] += 64;
        }
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3,
                              v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln), 1, 0, 0);
        continue;
      }
      // Fast 4-vec direct1 (rst_acc && fin_bf, n_act==1).
      if (!nan_row && fin_bf && rst_acc && lt > 0.0f) {
        const float64 van = (float64)(an * ps * pf_srcp(ln));
        const int c1 = head_maj ? q_tok : h;
        const int c2 = head_maj ? h : q_tok;
        int5 cl = {0, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const int col = ti << 8;
          const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 v0 = b0 * van, v1 = b1 * van, v2 = b2 * van, v3 = b3 * van;
          const bfloat128 o0 = convert_float128_to_bfloat128(unswz ? (float128){v0, v2} : (float128){v0, v1}, SW_LINEAR | SW_RHNE);
          const bfloat128 o1 = convert_float128_to_bfloat128(unswz ? (float128){v1, v3} : (float128){v2, v3}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, t4, o0);
          v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, t4, o1);
        }
        if (wr_ml) {
          const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * 0.6931471805599453f), (float64)ln);
          v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, t5, ml, 1, 0, 0);
        }
        continue;
      }
      // Fast 4-vec finalize (i=n-1: ~28% of Mode-3 calls; direct unswz skips redundant bf16->f32).
      if (!nan_row && fin_bf && !rst_acc && lo > 0.0f && lt > 0.0f) {
        const float inv_ls = pf_srcp(ln);
        const float64 vao = (float64)(ao * inv_ls);
        const float64 van = (float64)(an * ps * inv_ls);
        const int c1 = head_maj ? q_tok : h;
        const int c2 = head_maj ? h : q_tok;
        int5 cl = {0, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const int col = ti << 8;
          const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
          const float64 v0 = v_f32_mac_b(van, b0, a0 * vao, 0);
          const float64 v1 = v_f32_mac_b(van, b1, a1 * vao, 0);
          const float64 v2 = v_f32_mac_b(van, b2, a2 * vao, 0);
          const float64 v3 = v_f32_mac_b(van, b3, a3 * vao, 0);
          const bfloat128 o0 = convert_float128_to_bfloat128(unswz ? (float128){v0, v2} : (float128){v0, v1}, SW_LINEAR | SW_RHNE);
          const bfloat128 o1 = convert_float128_to_bfloat128(unswz ? (float128){v1, v3} : (float128){v2, v3}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, t4, o0);
          v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, t4, o1);
        }
        if (wr_ml) {
          const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * 0.6931471805599453f), (float64)ln);
          v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, t5, ml, 1, 0, 0);
        }
        continue;
      }
#endif


#ifdef PF_ATTN_SINK
      if (fin_bf && (flags & PF_FLAG_SINK) && !nan_row && ln > 0.0f) {
        ln += pf_sexp2_sink(s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, t6)) * PF_LOG2E_F32 - mn);
      }
#endif
      const float inv_ls = fin_bf ? pf_srcp(ln) : 1.0f;
      const float64 vao  = (float64)(ao * inv_ls);
      const float64 van  = (float64)(an * ps * inv_ls);
      const int c1 = head_maj ? q_tok : h;
      const int c2 = head_maj ? h : q_tok;

      #pragma clang loop unroll(disable)
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int col = ti << 8;
        bfloat128 b0 = zb, b1 = zb;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const int cc = col + (p << 7);
          float64 v0 = zf, v1 = zf;
          #pragma clang loop unroll(disable)
          for (int q = 0; q < 2; ++q) {
            const int cq = cc + (q << 6);
            float64 vq = nan_row ? (float64)mn : zf;
            if (!nan_row && lo > 0.0f) {
              vq = v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, t2) * vao;
            }
            if (!nan_row && lt > 0.0f) {
              vq = v_f32_mac_b(van, v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, t0), vq, 0);
            }
            if (!fin_bf) {
              v_f32_st_tnsr((int5){cq, r, 0, 0, 0}, t2, vq);
            } else if (q == 0) {
              v0 = vq;
            } else {
              v1 = vq;
            }
          }
          if (fin_bf) {
            const bfloat128 bc = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
            if (p == 0) b0 = bc; else b1 = bc;
          }
        }
        if (fin_bf) {
          if (unswz) {
            const float128 e0 = v_convert_bf16_to_f32_all_b(b0);
            const float128 e1 = v_convert_bf16_to_f32_all_b(b1);
            b0 = convert_float128_to_bfloat128((float128){e0.v1, e1.v1}, SW_LINEAR | SW_RHNE);
            b1 = convert_float128_to_bfloat128((float128){e0.v2, e1.v2}, SW_LINEAR | SW_RHNE);
          }
          v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, t4, b0);
          v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, t4, b1);
        }
      }

      if (!fin_bf) {
        const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml, 1, 0, 0);
      } else if (wr_ml) {
        const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * 0.6931471805599453f), (float64)ln);
        v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, t5, ml, 1, 0, 0);
      }
    }
    return;
  }
}
