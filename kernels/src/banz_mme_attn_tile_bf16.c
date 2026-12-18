// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Tiled SRAM+MME Long-Context Attention Helper
// (`kernels/src/banz_mme_attn_tile_bf16.c`).
//
// Ultra-compact (< 64 KiB .text under stock -O2) companion TPC kernel for the 48 MiB
// on-chip SRAM ping-pong MME attention pipeline (`tools/banz_mme_attn_dispatch.hpp`).
//
// Modes (SRF 0 `mode`):
//   0: unpack_kv_bf16  - Paged INT4 (LIN or SWZ, g256 or g128, dense or sparse idx_table)
//                        -> contiguous SRAM BF16 [D, TILE] via 4-deep software-pipelined
//                        `SW_UNPACK | SW_UNPCK_4_TO_8` + vectorized 16/32-scale loads
//                        (supports `MAT_FLAG_FLAT_SCALES` 3D and `MAT_FLAG_TOK_MAJOR_H2_SC`
//                         2D `[2*spt*blk_toks, num_blks]` for `h_kv==2` token-major KV!).
//   1: unpack_kv_fp8   - Paged INT4 (LIN or SWZ, g256) -> contiguous SRAM FP8_143 [D, TILE]
//                        + per-token FP32 scale tile [TILE] (-1.0f sentinel for invalid
//                        sparse slots). Supports `MAT_FLAG_TOK_MAJOR_H2_SC` (1<<19) fast loop!
//                        D=256 g256 signed INT4 [-8..7] -> fp8_143 is 100% bit-exact (0 ULP).
//   2: softmax_tile    - Row-wise exact FP32 online softmax on SRAM S_tile [TILE, M]
//                        (optional k_scale, q_scale, v_scale, sparse mask, dynamic tail mask,
//                         and `MAT_FLAG_CAUSAL_VERIFY` (1<<18) per-row causal verify lengths!)
//                        -> P_tile [TILE, M] (BF16 or FP8_143) + ml_out [4, M].
//   3: merge_finalize  - Unified online-softmax `(m, l, O)` merge and/or BF16 finalize:
//                        * default (tile_len > 0): merge tile `(t0, t1)` -> `(t2, t3)`.
//                        * `MAT_FLAG_MERGE_TWO`: merge two full `[D, H_q, B]` unnormalized
//                          accumulators (`t0/t1` prefix + `t2/t3` suffix), closing internal P1-2
//                          for `cascade_prefix_attn_bf16.c` `out_ml`.
//                        * `tile_len == 0 && FINALIZE_BF16`: finalize `(t2, t3) -> t4`.
//   4: quant_q_fp8     - Quantize Q `[D, M]` BF16 -> Q_fp8 `[D, M]` FP8_143 + `q_scales [M]` FP32.
//                        Optional `MAT_FLAG_SWZ` interleaves `[q[j], q[j+128]]` per 256-elem tile
//                        so D=256 SWZ FP8 KV requires zero de-interleave during unpack.
//
// Direct-SCAL hardware gates:
//   - Compiled with stock:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -Isrc -Icommon -c banz_mme_attn_tile_bf16.c -o banz_mme_attn_tile_bf16.o
//   - `.text` < 65,536 B, `.rodata` == 0 B, `.tpc_metadata[4]` == 0x00, `small_vlm = 0`.
//   - Zero SFU LUTs, zero `calc_fp_special`, zero `SW_L0CS` on stores, explicit 0 offsets on
//     all `*_partial` calls, zero lane-swizzle macros, zero inner-loop spills.
//   - Host MUST set `l0cd = 0` on packed INT4 KV tensors for 256 B HBM line coalescing.

#include "../common/tpc_math_safe.h"

#define MAT_FLAG_SWZ           (1 << 0)
#define MAT_FLAG_G128          (1 << 2)
#define MAT_FLAG_FLAT_SCALES   (1 << 3)
#define MAT_FLAG_SPARSE        (1 << 4)
#define MAT_FLAG_K_SCALE       (1 << 5)
#define MAT_FLAG_V_SCALE       (1 << 6)
#define MAT_FLAG_Q_SCALE       (1 << 7)
#define MAT_FLAG_P_FP8         (1 << 8)
#define MAT_FLAG_RESET_ACC     (1 << 10)
#define MAT_FLAG_CASCADE       (1 << 11)
#define MAT_FLAG_FINALIZE_BF16 (1 << 12)
#define MAT_FLAG_MERGE_TWO     (1 << 13)
#define MAT_FLAG_ZERO_TAIL     (1 << 14)
#define MAT_FLAG_EXPLICIT_LEN  (1 << 15)
#define MAT_FLAG_SM_SPLIT_P1   (1 << 16)
#define MAT_FLAG_SM_SPLIT_P2   (1 << 17)
#define MAT_FLAG_CAUSAL_VERIFY    (1 << 18)
#define MAT_FLAG_TOK_MAJOR_H2_SC  (1 << 19)

#define MAT_NEG_INF_F32 (-1.0e30f)
#define MAT_MASK_SENT   (-1.0e37f)
#define MAT_MASK_THRESH (-5.0e36f)
#define MAT_DIM(T, D)   ((int)get_dim_size((T), (D)))
#define MAT_LD_I4_SW    (SW_UNPACK | SW_UNPCK_4_TO_8)

#define MAT_SW_SWAP_GRP                                                                      \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                     \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define MAT_SW_G0_TO_G1                                                                      \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                \
   SW_DUAL_GROUP3_EN)
#define MAT_SW_G1_TO_G0                                                                      \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                \
   SW_DUAL_GROUP3_EN)

static inline int mat_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) { x -= d; ++q; }
  return q;
}

static inline float mat_srcp(float x) {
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

static inline float64 mat_vrcp(float64 x) {
  const float64 s = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

static inline float64 mat_red(float64 x, int is_sum, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, MAT_SW_SWAP_GRP, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m4, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m2, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m1, 0, 0); return is_sum ? (x + p) : v_f32_max_b(x, p);
}

// sc_mode: 0 = 4D [spt, blk_toks, h_kv, num_blks],
//          1 = 3D flat [spt*blk_toks, h_kv, num_blks] (MAT_FLAG_FLAT_SCALES),
//          2 = 2D token-major h_kv==2 [2*spt*blk_toks, num_blks] (MAT_FLAG_TOK_MAJOR_H2_SC).
static inline float mat_sc1(tensor sc_t, int si, int spt, int sl, int kh, int pb, int sc_mode) {
  int5 c;
  if (sc_mode == 2)      c = (int5){((sl << 1) + kh) * spt + si, pb, 0, 0, 0};
  else if (sc_mode == 1) c = (int5){sl * spt + si, kh, pb, 0, 0};
  else                   c = (int5){si, sl, kh, pb, 0};
  return s_f32_ld_g(gen_addr(c, sc_t));
}

static inline uchar256 mat_i4_fp8_lut(uchar256 lid8) {
  const uchar256 g   = lid8 & (unsigned char)15u;
  const uchar256 neg = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 mag = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)16u - g, g);
  // Exact Gaudi 2 fp8_143 (bias 7): 0->0, 1->0x38, 2->0x40, 3->0x44, 4->0x48, 5->0x4A, 6->0x4C, 7->0x4E, 8->0x50.
  uchar256 c = (unsigned char)0x40u + (mag << (unsigned char)1u);  // exact for mag=4,5,6,7,8 (0x48..0x50)!
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x44u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x40u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x38u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, c);
  return neg | c;
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8, tensor t9, tensor t10,
          int mode, int flags, float scale, int tile_len,
          int seq_a, int start_a, int seq_b, int start_b, int q_per_kv, int limit_len) {
  (void)t7; (void)seq_b; (void)start_b;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  // ---------------------------------------------------------------------------
  // Mode 0 (BF16) & Mode 1 (FP8_143): Paged INT4 -> SRAM unpack.
  // ---------------------------------------------------------------------------
  if (mode == 0 || mode == 1) {
    const int is_fp8   = (mode == 1) ? 1 : 0;
    const int d_head   = MAT_DIM(t2, 0);
    const int blk_toks = MAT_DIM(t0, 1);
    const int num_hkv  = MAT_DIM(t0, 2);
    const int num_blks = MAT_DIM(t0, 3);
    const int max_blks = MAT_DIM(t8, 0);
    const int b_seq    = seq_a & 0xFFFF;
    const int kv_h     = (seq_a >> 16) & 0xFFFF;
    const int t_begin  = s_i32_max(begin[0], 0) << 4;
    const int t_end    = s_i32_min(end[0] << 4, tile_len);
    int bad0 = (t_begin >= t_end);
    bad0 |= (d_head != 256 && d_head != 512);
    bad0 |= (tile_len <= 0);
    bad0 |= (s_i32_min(s_i32_min(blk_toks, num_hkv), s_i32_min(num_blks, max_blks)) <= 0);
    bad0 |= (b_seq < 0); bad0 |= (b_seq >= MAT_DIM(t8, 1));
    bad0 |= (kv_h < 0);  bad0 |= (kv_h >= num_hkv);
    bad0 |= (MAT_DIM(t2, 1) < tile_len);
    bad0 |= (MAT_DIM(t0, 0) < (d_head >> 1));

    const int n_tiles   = d_head >> 8;  // 1 or 2
    const int is_swz    = (flags & MAT_FLAG_SWZ) ? 1 : 0;
    const int is_g128   = (!is_fp8 && (flags & MAT_FLAG_G128)) ? 1 : 0;
    const int is_tm_h2  = (flags & MAT_FLAG_TOK_MAJOR_H2_SC) ? 1 : 0;
    const int is_flat   = (!is_tm_h2 && (flags & MAT_FLAG_FLAT_SCALES)) ? 1 : 0;
    const int sc_mode   = is_tm_h2 ? 2 : is_flat;
    const int is_sparse = (flags & MAT_FLAG_SPARSE) ? 1 : 0;
    const int zero_tail = (flags & MAT_FLAG_ZERO_TAIL) ? 1 : 0;
    const int spt       = n_tiles << is_g128;

    if (is_fp8 || is_sparse) bad0 |= (MAT_DIM(t3, 0) < tile_len);
    if (is_tm_h2) {
      bad0 |= (num_hkv != 2);
      bad0 |= (MAT_DIM(t1, 0) < (2 * spt * blk_toks));
      bad0 |= (MAT_DIM(t1, 1) < num_blks);
    } else if (is_flat) {
      bad0 |= (MAT_DIM(t1, 0) < spt * blk_toks);
      bad0 |= (MAT_DIM(t1, 1) < num_hkv);
      bad0 |= (MAT_DIM(t1, 2) < num_blks);
    } else {
      bad0 |= (MAT_DIM(t1, 0) < spt);
      bad0 |= (MAT_DIM(t1, 1) < blk_toks);
      bad0 |= (MAT_DIM(t1, 2) < num_hkv);
      bad0 |= (MAT_DIM(t1, 3) < num_blks);
    }
    if (is_sparse) bad0 |= (b_seq >= MAT_DIM(t10, 1));
    if (bad0) return;

    int seq_len = limit_len;
    if ((flags & MAT_FLAG_EXPLICIT_LEN) == 0) {
      if (b_seq >= MAT_DIM(t9, 0)) return;
      seq_len = s_i32_ld_g(gen_addr((int5){b_seq, 0, 0, 0, 0}, t9));
    }
    if (seq_len < 0) seq_len = 0;

    const int is_pow2 = ((blk_toks & (blk_toks - 1)) == 0) ? 1 : 0;
    const int blk_sh  = is_pow2 ? (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB) : 0;
    const int blk_msk = blk_toks - 1;
    const bfloat128 zb = (bfloat128)(bf16)0.0f;
    const minifloat256 zf8 = (minifloat256)(uchar256)(unsigned char)0u;
    const uchar256 lid8      = read_lane_id_1b_b();
    // Strictly intra-32B-group selector (bit 5 = 0x20 selects group 0 vs 1 for BOTH u8 and bf16).
    const uchar256 hi_bit    = (lid8 & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 i4_lut    = is_fp8 ? mat_i4_fp8_lut(lid8) : (uchar256)(unsigned char)0u;

    int t_cur = t_begin;
    const int valid_tot = s_i32_max(0, s_i32_min(tile_len, seq_len - start_a));
    if (!is_sparse && valid_tot == 0 && !zero_tail) return;

#define MAT_FP8_STEP(UV, LUT, HB, T2, CO)                                                      \
  do {                                                                                         \
    v_f8_st_tnsr((CO), (T2), (minifloat256)v_u8_shuffle_b((LUT), (UV) | (HB), 0, (LUT)));      \
    (CO)[1] += 1;                                                                              \
  } while (0)

#define MAT_BF256_STEP(UV, SG, IDX, T2, CO0, CO1)                                              \
  do {                                                                                         \
    const char256 _si = ((char256)((UV) << (unsigned char)4u)) >> (char)4;                     \
    const bfloat128 _vs = v_bf16_shuffle_b((SG), (IDX), 0, (SG));                              \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                                              \
    const bfloat256 _bf = v_convert_i8_to_bf16_all_b(_si, 0);                                  \
    v_bf16_st_tnsr((CO0), (T2), v_bf16_mul_b(_bf.v1, _vs));                                    \
    v_bf16_st_tnsr((CO1), (T2), v_bf16_mul_b(_bf.v2, _vs));                                    \
    (CO0)[1] += 1;                                                                             \
    (CO1)[1] += 1;                                                                             \
  } while (0)

#define MAT_BF512_STEP(UV, SG, IDX, T2, COL, TR)                                               \
  do {                                                                                         \
    const char256 _si = ((char256)((UV) << (unsigned char)4u)) >> (char)4;                     \
    const bfloat128 _vs = v_bf16_shuffle_b((SG), (IDX), 0, (SG));                              \
    (IDX) = v_u8_add_b((IDX), (unsigned char)1u);                                              \
    const bfloat256 _bf = v_convert_i8_to_bf16_all_b(_si, 0);                                  \
    v_bf16_st_tnsr((int5){(COL),       (TR), 0, 0, 0}, (T2), v_bf16_mul_b(_bf.v1, _vs));       \
    v_bf16_st_tnsr((int5){(COL) + 128, (TR), 0, 0, 0}, (T2), v_bf16_mul_b(_bf.v2, _vs));       \
  } while (0)

    // Roofline-maxed zero-branch 4-deep software-pipelined 16-token fast loops
    // (supports BOTH 3D flat scales AND 2D token-major h_kv==2 g256 D=256 scales via 1x 32-float load!).
    if (!is_sparse && (is_flat || (is_tm_h2 && n_tiles == 1)) && is_pow2 &&
        (blk_toks & 15) == 0 && (start_a & 15) == 0 &&
        !is_g128 && (is_swz || is_fp8) && !(is_fp8 && n_tiles == 2)) {
      const int fast_end = s_i32_min(t_end, valid_tot) & ~15;
      const int d_sh     = n_tiles - 1;
      const char sc_cnt  = (char)((16 << d_sh) - 1);
      const uint64 lid4_s = read_lane_id_4b_b();
      const uint64 g8_s   = lid4_s & 7u;
      const uchar256 tm_idx = (uchar256)(
          (0x80u | ((lid4_s & 8u) << 2u) | ((lid4_s & 3u) << 1u) | (uint64)kv_h) * 0x01010101u);
      int flb = -1, fpb = -1;
      #pragma clang loop unroll(disable)
      for (; t_cur < fast_end; t_cur += 16) {
        const int gp  = start_a + t_cur;
        const int lb  = gp >> blk_sh;
        const int sl0 = gp & blk_msk;
        if (lb != flb) {
          flb = lb;
          fpb = (lb >= 0 && lb < max_blks)
                    ? s_i32_ld_g(gen_addr((int5){lb, b_seq, 0, 0, 0}, t8)) : -1;
        }
        if (fpb < 0 || fpb >= num_blks) break;
        float64 sv;
        if (is_tm_h2) {
          // One 32-float vector load for 16 tokens x 2 interleaved KV heads `[s(t,0), s(t,1)]`,
          // packed strictly intra-32B-group -> `sv[0..15] = s(sl0+0..15, kv_h)` (0-ULP bit-exact!).
          const float64 raw32 = v_f32_ld_tnsr_partial_b((int5){sl0 << 1, fpb, 0, 0, 0}, t1, 31, 0, 0);
          const float64 pk    = v_f32_shuffle_b(raw32, tm_idx, 0, raw32);
          const float64 pk_sw = v_f32_mov_group_b(pk, 0xFFFFFFFFu, MAT_SW_SWAP_GRP, 0);
          const float64 g_pk  = v_f32_sel_less_u32_b(g8_s, 4u, pk, pk_sw);
          const float64 hi_dg = v_f32_mov_dual_group_all_b(
              g_pk, 0xFFFFFFFFu, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), g_pk);
          sv = v_f32_mov_group_b(hi_dg, 0xFFFFFFFFu, MAT_SW_G0_TO_G1, g_pk);
        } else {
          sv = v_f32_ld_tnsr_partial_b((int5){sl0 << d_sh, kv_h, fpb, 0, 0}, t1, sc_cnt, 0, 0);
        }
        if (is_fp8) {
          // D=256 FP8_143: zero-branch 4-deep software pipeline (0 shl, 0 ash, 0 convert, 0 mul!).
          v_f32_st_tnsr_partial((int5){t_cur, 0, 0, 0, 0}, t3, sv, 15, 0, 0);
          int5 cp = {0, sl0, kv_h, fpb, 0};
          int5 co = {0, t_cur, 0, 0, 0};
          uchar256 u0 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
          uchar256 u1 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
          uchar256 u2 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
          uchar256 u3 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
          #pragma clang loop unroll(disable)
          for (int w = 0; w < 6; ++w) {
            const uchar256 n0 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            MAT_FP8_STEP(u0, i4_lut, hi_bit, t2, co);
            const uchar256 n1 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            MAT_FP8_STEP(u1, i4_lut, hi_bit, t2, co);
            u0 = u2; u1 = u3; u2 = n0; u3 = n1;
          }
          #pragma clang loop unroll(disable)
          for (int d = 0; d < 2; ++d) {
            MAT_FP8_STEP(u0, i4_lut, hi_bit, t2, co);
            MAT_FP8_STEP(u1, i4_lut, hi_bit, t2, co);
            u0 = u2; u1 = u3;
          }
        } else {
          const bfloat128 raw_b = convert_float128_to_bfloat128((float128){sv, sv}, SW_LINEAR | SW_RHNE);
          const bfloat128 sb = v_bf16_mov_dual_group_all_b(raw_b, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
          if (n_tiles == 1) {
            // D=256 BF16 SWZ: zero-branch 4-deep software pipeline.
            const bfloat128 sg = v_bf16_mov_group_b(sb, 0xFFFFFFFFu, MAT_SW_G0_TO_G1, sb);
            uchar256 idx = hi_bit;
            int5 cp  = {0,   sl0,   kv_h, fpb, 0};
            int5 co0 = {0,   t_cur, 0, 0, 0};
            int5 co1 = {128, t_cur, 0, 0, 0};
            uchar256 u0 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            uchar256 u1 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            uchar256 u2 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            uchar256 u3 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
            #pragma clang loop unroll(disable)
            for (int w = 0; w < 6; ++w) {
              const uchar256 n0 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
              MAT_BF256_STEP(u0, sg, idx, t2, co0, co1);
              const uchar256 n1 = v_u8_ld_tnsr_b(cp, t0, MAT_LD_I4_SW); cp[1] += 1;
              MAT_BF256_STEP(u1, sg, idx, t2, co0, co1);
              u0 = u2; u1 = u3; u2 = n0; u3 = n1;
            }
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 2; ++d) {
              MAT_BF256_STEP(u0, sg, idx, t2, co0, co1);
              MAT_BF256_STEP(u1, sg, idx, t2, co0, co1);
              u0 = u2; u1 = u3;
            }
          } else {
            // D=512 BF16 SWZ (GLM-5.3 shared latent): 4-deep pipelined 1-tok (2-tile) wave.
            #pragma clang loop unroll(disable)
            for (int hf = 0; hf < 2; ++hf) {
              const bfloat128 sg = (hf == 0) ? v_bf16_mov_group_b(sb, 0xFFFFFFFFu, MAT_SW_G0_TO_G1, sb)
                                             : v_bf16_mov_group_b(sb, 0xFFFFFFFFu, MAT_SW_G1_TO_G0, sb);
              const int hb = hf << 3;
              int5 cp0 = {0,   sl0 + hb, kv_h, fpb, 0};
              int5 cp1 = {128, sl0 + hb, kv_h, fpb, 0};
              int dr = t_cur + hb;
              uchar256 idx = hi_bit;
              uchar256 u0 = v_u8_ld_tnsr_b(cp0, t0, MAT_LD_I4_SW); cp0[1] += 1;
              uchar256 u1 = v_u8_ld_tnsr_b(cp1, t0, MAT_LD_I4_SW); cp1[1] += 1;
              uchar256 u2 = v_u8_ld_tnsr_b(cp0, t0, MAT_LD_I4_SW); cp0[1] += 1;
              uchar256 u3 = v_u8_ld_tnsr_b(cp1, t0, MAT_LD_I4_SW); cp1[1] += 1;
              #pragma clang loop unroll(disable)
              for (int w = 0; w < 6; ++w) {
                const uchar256 n0 = v_u8_ld_tnsr_b(cp0, t0, MAT_LD_I4_SW); cp0[1] += 1;
                MAT_BF512_STEP(u0, sg, idx, t2, 0,   dr);
                const uchar256 n1 = v_u8_ld_tnsr_b(cp1, t0, MAT_LD_I4_SW); cp1[1] += 1;
                MAT_BF512_STEP(u1, sg, idx, t2, 256, dr);
                u0 = u2; u1 = u3; u2 = n0; u3 = n1;
                dr += 1;
              }
              #pragma clang loop unroll(disable)
              for (int d = 0; d < 2; ++d) {
                MAT_BF512_STEP(u0, sg, idx, t2, 0,   dr);
                MAT_BF512_STEP(u1, sg, idx, t2, 256, dr);
                u0 = u2; u1 = u3; dr += 1;
              }
            }
          }
        }
      }
      if (t_cur >= t_end) return;
    }
#undef MAT_FP8_STEP
#undef MAT_BF256_STEP
#undef MAT_BF512_STEP

    // Unified general / tail / sparse / LIN / g128 / 4D-scales / D=512-FP8 loop.
    const int idx_d0 = is_sparse ? MAT_DIM(t10, 0) : 0;
    const int eff_ks = is_sparse ? ((limit_len > 0) ? s_i32_min(limit_len, idx_d0) : idx_d0) : valid_tot;
    int last_lb = -1, last_pb = -1;
    #pragma clang loop unroll(disable)
    for (int t = t_cur; t < t_end; ++t) {
      int tok_id = -1;
      if (is_sparse) {
        const int wi = start_a + t;
        if (wi >= 0 && wi < eff_ks) tok_id = s_i32_ld_g(gen_addr((int5){wi, b_seq, 0, 0, 0}, t10));
      } else if (t < eff_ks) {
        tok_id = start_a + t;
      } else if (!zero_tail) {
        continue;
      }
      int pb = -1, sl = 0;
      if (tok_id >= 0 && tok_id < seq_len) {
        const int lb = mat_div(tok_id, blk_toks, is_pow2, blk_sh);
        sl = is_pow2 ? (tok_id & blk_msk) : (tok_id - lb * blk_toks);
        if (lb >= 0 && lb < max_blks) {
          if (lb != last_lb) { last_lb = lb; last_pb = s_i32_ld_g(gen_addr((int5){lb, b_seq, 0, 0, 0}, t8)); }
          pb = last_pb;
        }
      }
      if (pb < 0 || pb >= num_blks) {
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          if (is_fp8) v_f8_st_tnsr((int5){ti << 8, t, 0, 0, 0}, t2, zf8);
          else {
            v_bf16_st_tnsr((int5){ti << 8, t, 0, 0, 0}, t2, zb);
            v_bf16_st_tnsr((int5){(ti << 8) + 128, t, 0, 0, 0}, t2, zb);
          }
        }
        if (is_fp8 || is_sparse) {
          v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, t3,
                                (float64)((is_sparse || t < eff_ks) ? -1.0f : 0.0f), 0, 0, 0);
        }
        continue;
      }
      float inv_ss = 1.0f;
      if (is_fp8) {
        const float s0 = mat_sc1(t1, 0, n_tiles, sl, kv_h, pb, sc_mode);
        const float ss = (n_tiles == 1)
            ? s0
            : s_f32_max(s_f32_abs(s0), s_f32_abs(mat_sc1(t1, 1, 2, sl, kv_h, pb, sc_mode))) * (8.0f / 240.0f);
        if (n_tiles == 2) inv_ss = mat_srcp(ss);
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, t3, (float64)ss, 0, 0, 0);
      } else if (is_sparse) {
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, t3, (float64)1.0f, 0, 0, 0);
      }
      #pragma clang loop unroll(disable)
      for (int ti = 0; ti < n_tiles; ++ti) {
        const uchar256 u = v_u8_ld_tnsr_b((int5){ti << 7, sl, kv_h, pb, 0}, t0, MAT_LD_I4_SW);
        if (is_fp8 && n_tiles == 1) {
          v_f8_st_tnsr((int5){0, t, 0, 0, 0}, t2, (minifloat256)v_u8_shuffle_b(i4_lut, u | hi_bit, 0, i4_lut));
          continue;
        }
        const char256 si = ((char256)(u << (unsigned char)4u)) >> (char)4;
        const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0)
                                    : convert_char256_to_bfloat256(si, SW_LINEAR);
        const int si0 = ti << is_g128;
        const float f0 = mat_sc1(t1, si0, spt, sl, kv_h, pb, sc_mode) * inv_ss;
        const float f1 = is_g128 ? mat_sc1(t1, si0 + 1, spt, sl, kv_h, pb, sc_mode) : f0;
        const bfloat128 v0 = v_bf16_mul_b(bf.v1, s_convert_f32_to_bf16(f0, SW_RHNE));
        const bfloat128 v1 = v_bf16_mul_b(bf.v2, s_convert_f32_to_bf16(f1, SW_RHNE));
        if (is_fp8) {
          v_f8_st_tnsr((int5){ti << 8, t, 0, 0, 0}, t2,
                       convert_bfloat256_to_minifloat256((bfloat256){v0, v1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        } else {
          v_bf16_st_tnsr((int5){ti << 8, t, 0, 0, 0}, t2, v0);
          v_bf16_st_tnsr((int5){(ti << 8) + 128, t, 0, 0, 0}, t2, v1);
        }
      }
    }
    return;
  }

  const uint64 lid      = read_lane_id_4b_b();
  const int64 lid_i     = (int64)lid;
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf      = (float64)0.0f;

  // ---------------------------------------------------------------------------
  // Mode 2: Exact 2-pass FP32 tile softmax (S_tile -> BF16 or FP8_143 P_tile + ml_out).
  //   - ZERO Pass 3 & ZERO write-back to S_tile (100% read-only & L0D-cached!).
  //   - Exact 0-ULP power-of-2 FP8 P scale via ceil(log2(|v_scale|)): <=128 < 240.
  //   - 24-TPC split-column parallelism via `MAT_FLAG_SM_SPLIT_P1` / `_P2`
  //     (`seq_b = k_splits`, `start_b = chunk_256`, `grid = {m_rows, k_splits}`, `box[1] = 1`).
  //   - Strictly constant-step tail zero loops (`+= 128` / `+= 256`; avoids tpc-clang var-step LOOP bug).
  // ---------------------------------------------------------------------------
  if (mode == 2) {
    const int num_rows = MAT_DIM(t0, 1);
    const int sp_p1    = (flags & MAT_FLAG_SM_SPLIT_P1) ? 1 : 0;
    const int sp_p2    = (flags & MAT_FLAG_SM_SPLIT_P2) ? 1 : 0;
    const int k_splits = ((sp_p1 || sp_p2) && seq_b > 1) ? seq_b : 1;
    int bad2 = (tile_len <= 0);
    bad2 |= ((tile_len & 255) != 0);
    bad2 |= (s_i32_min(MAT_DIM(t0, 0), MAT_DIM(t3, 0)) < tile_len);
    bad2 |= (MAT_DIM(t3, 1) < num_rows);
    bad2 |= (MAT_DIM(t4, 0) < 4);
    bad2 |= (MAT_DIM(t4, 1) < num_rows * k_splits);
    if (sp_p2) { bad2 |= (MAT_DIM(t6, 0) < 4); bad2 |= (MAT_DIM(t6, 1) < num_rows * k_splits); }
    const int use_ks  = (flags & MAT_FLAG_K_SCALE) ? 1 : 0;
    const int use_vs  = (flags & MAT_FLAG_V_SCALE) ? 1 : 0;
    const int use_qs  = (flags & MAT_FLAG_Q_SCALE) ? 1 : 0;
    const int use_sp  = (flags & MAT_FLAG_SPARSE) ? 1 : 0;
    const int p_fp8   = (flags & MAT_FLAG_P_FP8) ? 1 : 0;
    const int is_cver = (flags & MAT_FLAG_CAUSAL_VERIFY) ? 1 : 0;
    const int has_ksc = (use_ks || use_sp) ? 1 : 0;
    if (has_ksc) bad2 |= (MAT_DIM(t1, 0) < tile_len);
    if (use_vs)  bad2 |= (MAT_DIM(t2, 0) < tile_len);
    if (use_qs)  bad2 |= (MAT_DIM(t5, 0) < num_rows);
    if (is_cver) { bad2 |= use_sp; bad2 |= (q_per_kv <= 0); }
    if (bad2) return;

    const int b_cur   = seq_a & 0xFFFF;
    const int expl_ln = (flags & MAT_FLAG_EXPLICIT_LEN) ? 1 : 0;
    const int sl_dim  = expl_ln ? 0 : MAT_DIM(t9, 0);
    const int qpk     = q_per_kv;
    int valid_toks = tile_len;
    if (!use_sp) {
      int sl = limit_len;
      if (!expl_ln) {
        if (b_cur < 0 || b_cur >= sl_dim) return;
        sl = s_i32_ld_g(gen_addr((int5){b_cur, 0, 0, 0, 0}, t9));
      }
      valid_toks = s_i32_max(0, s_i32_min(tile_len, sl - start_a));
    } else if (limit_len > 0) {
      valid_toks = s_i32_max(0, s_i32_min(tile_len, limit_len - start_a));
    }

    const int r_beg    = s_i32_max(begin[0], 0), r_en = s_i32_min(end[0], num_rows);
    const int sp       = (k_splits > 1) ? s_i32_max(begin[1], 0) : 0;
    if (k_splits > 1 && (sp >= k_splits || sp >= end[1])) return;
    const int chunk    = (k_splits > 1 && start_b > 0) ? (start_b & ~255) : tile_len;
    const int c_beg    = (k_splits > 1) ? s_i32_min(sp * chunk, tile_len) : 0;
    const int c_end    = (k_splits > 1) ? s_i32_min(c_beg + chunk, tile_len) : tile_len;
    const int pad_step = p_fp8 ? 255 : 127;
    const float64 sent = (float64)MAT_MASK_SENT;
    const bfloat128 zb = (bfloat128)(bf16)0.0f;
    const minifloat256 zf8 = (minifloat256)(uchar256)(unsigned char)0u;

    int c_grp = 0, c_qrem = r_beg;
    if (is_cver) {
      #pragma clang loop unroll(disable)
      while (c_qrem >= qpk) { c_qrem -= qpk; ++c_grp; }
    }

    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_en; ++r) {
      int vtok = valid_toks;
      if (is_cver) {
        const int br  = b_cur + c_grp;
        const int slr = expl_ln ? (limit_len + c_grp)
                                : ((br >= 0 && br < sl_dim) ? s_i32_ld_g(gen_addr((int5){br, 0, 0, 0, 0}, t9)) : 0);
        vtok = slr - start_a;
        if (++c_qrem == qpk) { c_qrem = 0; ++c_grp; }
      }
      const int c_val  = s_i32_min(s_i32_max(0, vtok), c_end);
      const int c_vpad = (c_val > c_beg) ? s_i32_min(c_end, (c_val + pad_step) & ~pad_step) : c_beg;
      const float64 vrsc = (float64)(use_qs ? (scale * s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t5))) : scale);
      const int ml_row = r * k_splits + sp;

      float64 m_vec = sent, u_vec = sent;
      if (!sp_p2) {
        float64 mx = sent, ux = sent;
        #pragma clang loop unroll(disable)
        for (int col = c_beg; col < c_val; col += 64) {
          float64 sv = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, t0) * vrsc;
          uint64 ok = (col + 64 > c_val) ? v_u32_sel_less_i32_b(lid_i + col, c_val, 1u, 0u) : (uint64)1u;
          if (has_ksc) {
            const float64 kv = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t1);
            if (use_ks) sv = sv * kv;
            ok = ok & v_u32_sel_geq_f32_b(kv, zf, 1u, 0u);
          }
          sv = v_f32_sel_eq_u32_b(ok, 1u, v_f32_max_b(sv, (float64)MAT_NEG_INF_F32), sent);
          mx = v_f32_max_b(mx, sv);
          if (use_vs) {
            const float64 vt = v_f32_abs_b(v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t2));
            const int64 ec   = (int64)(((uint64)vt + 0x007FFFFFu) >> 23u) - 127;
            const float64 uv = v_f32_mac_b(v_convert_i32_to_f32_b(ec, SW_RHNE), 0.69314718f, sv, 0);
            const uint64 vok = ok & v_u32_sel_grt_f32_b(vt, 1.17549435e-38f, 1u, 0u);
            ux = v_f32_max_b(ux, v_f32_sel_eq_u32_b(vok, 1u, uv, sent));
          }
        }
        #pragma clang loop unroll(disable)
        for (int ri = 0; ri < 1 + use_vs; ++ri) {
          const float64 rv = mat_red((ri == 0) ? mx : ux, 0, m_xor4, m_xor2, m_xor1);
          if (ri == 0) m_vec = rv; else u_vec = rv;
        }
        if (sp_p1) {
          const float64 mu = v_f32_sel_eq_u32_b(lid, 0u, m_vec, u_vec);
          v_f32_st_tnsr_partial((int5){0, ml_row, 0, 0, 0}, t4, mu, 1, 0, 0);
          continue;
        }
      } else {
        float mg = MAT_MASK_SENT, ug = MAT_MASK_SENT;
        const int rb = r * k_splits;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < k_splits; ++k) {
          mg = s_f32_max(mg, s_f32_ld_g(gen_addr((int5){0, rb + k, 0, 0, 0}, t6)));
          if (use_vs) ug = s_f32_max(ug, s_f32_ld_g(gen_addr((int5){1, rb + k, 0, 0, 0}, t6)));
        }
        m_vec = (float64)mg;
        u_vec = (float64)ug;
      }

      const float64 neg_m = zf - m_vec;
      const uint64  any_u = v_u32_sel_grt_f32_b(m_vec, (float64)MAT_MASK_THRESH, 1u, 0u);
      const float64 any_f = v_f32_sel_eq_u32_b(any_u, 1u, (float64)1.0f, zf);
      float64 p_sc  = p_fp8 ? (float64)(1.0f / 128.0f) : (float64)1.0f;
      float64 inv_p = p_fp8 ? (float64)128.0f : (float64)1.0f;
      if (use_vs) {
        const uint64 uok = any_u & v_u32_sel_grt_f32_b(u_vec, (float64)MAT_MASK_THRESH, 1u, 0u);
        const float64 dl = (u_vec - m_vec) * TPC_LOG2E_F32 + 0.51f;
        const int64 kk   = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(dl, SW_RHNE), -118), 118);
        p_sc  = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(kk + 120, 23), (float64)1.0f);
        inv_p = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(134 - kk, 23), zf);
      }

      // Pass 2: 2-way interleaved 128-wide direct exp() -> BF16 or FP8_143 store (ZERO Pass 3!).
      float64 sm0 = zf, sm1 = zf;
      bfloat128 b_prev = zb;
      #pragma clang loop unroll(disable)
      for (int c2 = c_beg; c2 < c_vpad; c2 += 128) {
        float64 ev0 = zf, ev1 = zf;
        if (c2 < c_val) {
          const int tail = (c2 + 128 > c_val) ? 1 : 0;
          const float64 r0 = v_f32_ld_tnsr_b((int5){c2,      r, 0, 0, 0}, t0);
          const float64 r1 = v_f32_ld_tnsr_b((int5){c2 + 64, r, 0, 0, 0}, t0);
          uint64 ok0 = tail ? (any_u & v_u32_sel_less_i32_b(lid_i + c2, c_val, 1u, 0u)) : any_u;
          uint64 ok1 = tail ? (any_u & v_u32_sel_less_i32_b(lid_i + (c2 + 64), c_val, 1u, 0u)) : any_u;
          float64 x0, x1;
          if (has_ksc) {
            const float64 k0 = v_f32_ld_tnsr_b((int5){c2,      0, 0, 0, 0}, t1);
            const float64 k1 = v_f32_ld_tnsr_b((int5){c2 + 64, 0, 0, 0, 0}, t1);
            float64 s0 = r0 * vrsc, s1 = r1 * vrsc;
            if (use_ks) { s0 = s0 * k0; s1 = s1 * k1; }
            ok0 = ok0 & v_u32_sel_geq_f32_b(k0, zf, 1u, 0u);
            ok1 = ok1 & v_u32_sel_geq_f32_b(k1, zf, 1u, 0u);
            x0 = v_f32_max_b(s0, (float64)MAT_NEG_INF_F32) - m_vec;
            x1 = v_f32_max_b(s1, (float64)MAT_NEG_INF_F32) - m_vec;
          } else {
            x0 = v_f32_mac_b(r0, vrsc, neg_m, 0);
            x1 = v_f32_mac_b(r1, vrsc, neg_m, 0);
          }
          const float64 xc0 = v_f32_max_b(x0, -87.33654022f), xc1 = v_f32_max_b(x1, -87.33654022f);
          int64 n0 = v_convert_f32_to_i32_b(xc0 * TPC_LOG2E_F32, SW_RHNE);
          int64 n1 = v_convert_f32_to_i32_b(xc1 * TPC_LOG2E_F32, SW_RHNE);
          const float64 nf0 = v_convert_i32_to_f32_b(n0, SW_RHNE), nf1 = v_convert_i32_to_f32_b(n1, SW_RHNE);
          float64 r_0 = v_f32_mac_b(nf0, -TPC_LN2_HI_F32, xc0, 0), r_1 = v_f32_mac_b(nf1, -TPC_LN2_HI_F32, xc1, 0);
          r_0 = v_f32_mac_b(nf0, -TPC_LN2_LO_F32, r_0, 0); r_1 = v_f32_mac_b(nf1, -TPC_LN2_LO_F32, r_1, 0);
          n0 = v_i32_shl_b(n0, 23); n1 = v_i32_shl_b(n1, 23);
          const float64 s_0 = r_0 * r_0, s_1 = r_1 * r_1;
          const float64 a_0 = v_f32_mac_b(s_0, 1.3875052100e-03f, r_0 * 8.3728292957e-03f + 4.1667692363e-02f, 0);
          const float64 a_1 = v_f32_mac_b(s_1, 1.3875052100e-03f, r_1 * 8.3728292957e-03f + 4.1667692363e-02f, 0);
          const float64 b_0 = v_f32_mac_b(s_0, r_0 * 1.6666479409e-01f + 4.9999994040e-01f, r_0 + 1.0f, 0);
          const float64 b_1 = v_f32_mac_b(s_1, r_1 * 1.6666479409e-01f + 4.9999994040e-01f, r_1 + 1.0f, 0);
          ev0 = v_f32_sel_less_f32_b(x0, -87.33654022f, zf,
                                     (float64)v_i32_add_b((int64)v_f32_mac_b(s_0 * s_0, a_0, b_0, 0), n0));
          ev1 = v_f32_sel_less_f32_b(x1, -87.33654022f, zf,
                                     (float64)v_i32_add_b((int64)v_f32_mac_b(s_1 * s_1, a_1, b_1, 0), n1));
          ev0 = v_f32_sel_eq_u32_b(ok0, 1u, ev0, zf);
          ev1 = v_f32_sel_eq_u32_b(ok1, 1u, ev1, zf);
          sm0 = sm0 + ev0;
          sm1 = sm1 + ev1;
          if (use_vs) {
            ev0 = v_f32_sel_eq_u32_b(ok0, 1u, (ev0 * v_f32_ld_tnsr_b((int5){c2,      0, 0, 0, 0}, t2)) * inv_p, zf);
            ev1 = v_f32_sel_eq_u32_b(ok1, 1u, (ev1 * v_f32_ld_tnsr_b((int5){c2 + 64, 0, 0, 0, 0}, t2)) * inv_p, zf);
          } else if (p_fp8) {
            ev0 = ev0 * inv_p;
            ev1 = ev1 * inv_p;
          }
        }
        const bfloat128 bcur = convert_float128_to_bfloat128((float128){ev0, ev1}, SW_LINEAR | SW_RHNE);
        if (!p_fp8) {
          v_bf16_st_tnsr((int5){c2, r, 0, 0, 0}, t3, bcur);
        } else if ((c2 & 128) == 0) {
          b_prev = bcur;
        } else {
          v_f8_st_tnsr((int5){c2 - 128, r, 0, 0, 0}, t3,
                       convert_bfloat256_to_minifloat256((bfloat256){b_prev, bcur},
                                                         SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
      }

      #pragma clang loop unroll(disable)
      for (int cz = c_vpad; cz < c_end; cz += 128) {
        if (!p_fp8) v_bf16_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zb);
        else if ((cz & 128) == 0) v_f8_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zf8);
      }

      const float64 lv = mat_red(sm0 + sm1, 1, m_xor4, m_xor2, m_xor1);
      float64 ml = v_f32_sel_eq_u32_b(lid, 0u, v_f32_sel_eq_u32_b(any_u, 1u, m_vec, (float64)MAT_NEG_INF_F32), lv);
      ml = v_f32_sel_eq_u32_b(lid, 2u, p_sc, ml);
      ml = v_f32_sel_eq_u32_b(lid, 3u, any_f, ml);
      v_f32_st_tnsr_partial((int5){0, ml_row, 0, 0, 0}, t4, ml, 3, 0, 0);
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 3: Unified tile merge / two-accumulator cascade merge / BF16 finalize.
  // ---------------------------------------------------------------------------
  if (mode == 3) {
    const int d_head  = MAT_DIM(t2, 0), hq_dim = MAT_DIM(t2, 1), b_dim = MAT_DIM(t2, 2);
    const int fin_bf  = (flags & MAT_FLAG_FINALIZE_BF16) ? 1 : 0;
    const int unswz   = (flags & MAT_FLAG_SWZ) ? 1 : 0;
    const int two     = (flags & MAT_FLAG_MERGE_TWO) ? 1 : 0;
    const int is_tile = (!two && tile_len > 0) ? 1 : 0;
    int bad_m = (d_head != 256 && d_head != 512);
    bad_m |= (hq_dim <= 0); bad_m |= (b_dim <= 0);
    bad_m |= (MAT_DIM(t3, 0) < 2); bad_m |= (MAT_DIM(t3, 1) < hq_dim); bad_m |= (MAT_DIM(t3, 2) < b_dim);
    if (fin_bf) { bad_m |= (MAT_DIM(t4, 0) < d_head); bad_m |= (MAT_DIM(t4, 1) < hq_dim); bad_m |= (MAT_DIM(t4, 2) < b_dim); }
    const int m_rows = is_tile ? MAT_DIM(t0, 1) : 0;
    const int k_sp   = (is_tile && limit_len > 1) ? limit_len : 1;
    if (is_tile) { bad_m |= (MAT_DIM(t0, 0) < d_head); bad_m |= (MAT_DIM(t1, 0) < 4); bad_m |= (MAT_DIM(t1, 1) < m_rows * k_sp); }
    if (two) {
      bad_m |= (MAT_DIM(t0, 0) < d_head); bad_m |= (MAT_DIM(t0, 1) < hq_dim); bad_m |= (MAT_DIM(t0, 2) < b_dim);
      bad_m |= (MAT_DIM(t1, 0) < 2); bad_m |= (MAT_DIM(t1, 1) < hq_dim); bad_m |= (MAT_DIM(t1, 2) < b_dim);
    }
    if (bad_m) return;

    const int wr_f32  = (two && (!fin_bf || (flags & MAT_FLAG_RESET_ACC)) &&
                         MAT_DIM(t5, 0) >= d_head && MAT_DIM(t6, 0) >= 2 &&
                         s_i32_min(MAT_DIM(t5, 1), MAT_DIM(t6, 1)) >= hq_dim &&
                         s_i32_min(MAT_DIM(t5, 2), MAT_DIM(t6, 2)) >= b_dim) ? 1 : 0;
    const int b_idx   = seq_a & 0xFFFF, kh_idx = (seq_a >> 16) & 0xFFFF;
    const int is_casc = (flags & MAT_FLAG_CASCADE) ? 1 : 0;
    const int rst_acc = (flags & MAT_FLAG_RESET_ACC) ? 1 : 0;
    const int eff_qpk = (q_per_kv > 0) ? q_per_kv : m_rows;
    const int qpk_p2  = (eff_qpk > 0 && (eff_qpk & (eff_qpk - 1)) == 0) ? 1 : 0;
    const int qpk_sh  = qpk_p2 ? (int)s_u32_find_first((unsigned int)eff_qpk, SW_FIND_ONE | SW_LSB) : 0;
    const int i0_beg  = s_i32_max(begin[0], 0), i0_en = s_i32_min(end[0], is_tile ? m_rows : hq_dim);
    const int i1_beg  = is_tile ? 0 : s_i32_max(begin[1], 0), i1_en = is_tile ? 1 : s_i32_min(end[1], b_dim);
    const int n_tiles = d_head >> 8;

    #pragma clang loop unroll(disable)
    for (int i1 = i1_beg; i1 < i1_en; ++i1) {
      #pragma clang loop unroll(disable)
      for (int i0 = i0_beg; i0 < i0_en; ++i0) {
        const int b = is_tile ? (is_casc ? mat_div(i0, eff_qpk, qpk_p2, qpk_sh) : b_idx) : i1;
        const int h = is_tile ? (kh_idx * eff_qpk + (is_casc ? (i0 - b * eff_qpk) : i0)) : i0;
        if (h < 0 || h >= hq_dim || b < 0 || b >= b_dim) continue;

        const float mo = (is_tile && rst_acc) ? MAT_NEG_INF_F32 : s_f32_ld_g(gen_addr((int5){0, h, b, 0, 0}, t3));
        const float lo = (is_tile && rst_acc) ? 0.0f : s_f32_ld_g(gen_addr((int5){1, h, b, 0, 0}, t3));
        float mt = MAT_NEG_INF_F32, lt = 0.0f, ps = 1.0f;
        if (is_tile) {
          const int rb = i0 * k_sp;
          mt = s_f32_ld_g(gen_addr((int5){0, rb, 0, 0, 0}, t1));
          ps = s_f32_ld_g(gen_addr((int5){2, rb, 0, 0, 0}, t1));
          lt = 0.0f;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < k_sp; ++k) {
            lt += s_f32_ld_g(gen_addr((int5){1, rb + k, 0, 0, 0}, t1));
          }
          if (lt <= 0.0f && !rst_acc && !fin_bf) continue;
        } else if (two) {
          mt = s_f32_ld_g(gen_addr((int5){0, h, b, 0, 0}, t1));
          lt = s_f32_ld_g(gen_addr((int5){1, h, b, 0, 0}, t1));
        }

        float mn = MAT_NEG_INF_F32, ln = 0.0f, ao = 0.0f, an = 0.0f;
        if (lo > 0.0f && lt > 0.0f) {
          const int gt = (mt > mo) ? 1 : 0;
          mn = gt ? mt : mo;
          const float e = (mt == mo) ? 1.0f : tpc_scalar_exp_f32_safe(gt ? (mo - mt) : (mt - mo));
          ao = gt ? e : 1.0f; an = gt ? 1.0f : e;
          ln = lo * ao + lt * an;
        } else if (lo > 0.0f) { mn = mo; ln = lo; ao = 1.0f; }
        else if (lt > 0.0f)   { mn = mt; ln = lt; an = 1.0f; }

        const float64 vao = (float64)ao, van = (float64)(an * ps), inv_l = (float64)mat_srcp(ln);
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          const int col = ti << 8;
          bfloat128 bp[2];
          float64 prev = zf;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 4; ++k) {
            const int cc = col + (k << 6);
            float64 v = (lo > 0.0f) ? (v_f32_ld_tnsr_b((int5){cc, h, b, 0, 0}, t2) * vao) : zf;
            if (lt > 0.0f) {
              v = v_f32_mac_b(van, v_f32_ld_tnsr_b(is_tile ? (int5){cc, i0, 0, 0, 0} : (int5){cc, h, b, 0, 0}, t0), v, 0);
            }
            if (is_tile) v_f32_st_tnsr((int5){cc, h, b, 0, 0}, t2, v);
            else if (wr_f32) v_f32_st_tnsr((int5){cc, h, b, 0, 0}, t5, v);
            if (fin_bf) {
              const float64 vs = v * inv_l;
              if ((k & 1) == 0) prev = vs;
              else bp[k >> 1] = convert_float128_to_bfloat128((float128){prev, vs}, SW_LINEAR | SW_RHNE);
            }
          }
          if (fin_bf) {
            bfloat128 b0 = bp[0], b1 = bp[1];
            if (unswz) {
              const float128 e0 = v_convert_bf16_to_f32_all_b(b0);
              const float128 e1 = v_convert_bf16_to_f32_all_b(b1);
              b0 = convert_float128_to_bfloat128((float128){e0.v1, e1.v1}, SW_LINEAR | SW_RHNE);
              b1 = convert_float128_to_bfloat128((float128){e0.v2, e1.v2}, SW_LINEAR | SW_RHNE);
            }
            v_bf16_st_tnsr((int5){col,       h, b, 0, 0}, t4, b0);
            v_bf16_st_tnsr((int5){col + 128, h, b, 0, 0}, t4, b1);
          }
        }
        const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln);
        if (is_tile) v_f32_st_tnsr_partial((int5){0, h, b, 0, 0}, t3, ml, 1, 0, 0);
        else if (wr_f32) v_f32_st_tnsr_partial((int5){0, h, b, 0, 0}, t6, ml, 1, 0, 0);
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Mode 4: Quantize Q [D, M] BF16 -> Q_fp8 [D, M] FP8_143 + q_scales [M] FP32.
  // ---------------------------------------------------------------------------
  if (mode == 4) {
    const int d_head = MAT_DIM(t0, 0), m_rows = MAT_DIM(t0, 1);
    int bad4 = (d_head != 256 && d_head != 512);
    bad4 |= (m_rows <= 0);
    bad4 |= (MAT_DIM(t1, 0) < d_head); bad4 |= (MAT_DIM(t1, 1) < m_rows); bad4 |= (MAT_DIM(t2, 0) < m_rows);
    if (bad4) return;
    const int do_swz = (flags & MAT_FLAG_SWZ) ? 1 : 0;
    const int r_beg  = s_i32_max(begin[0], 0), r_en = s_i32_min(end[0], m_rows);
    const uint64 base_a  = 0x80u | grp_bit | ((lid & 7u) >> 1u);
    const uchar256 idx_a = (uchar256)(base_a * 0x01010101u);
    const uchar256 idx_b = (uchar256)((base_a | 4u) * 0x01010101u);
    const uint64 is_odd  = lid & 1u;

    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < r_en; ++r) {
      bfloat128 bmax = (bfloat128)(bf16)0.0f;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < d_head; c += 128) {
        bmax = v_bf16_max_b(bmax, v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0)));
      }
      const float128 fm   = v_convert_bf16_to_f32_all_b(bmax);
      const float64 amax  = mat_red(v_f32_max_b(fm.v1, fm.v2), 0, m_xor4, m_xor2, m_xor1);
      const float64 qsc   = v_f32_sel_grt_f32_b(amax, zf, amax * (1.0f / 240.0f), (float64)1.0f);
      const float64 inv_q = v_f32_sel_grt_f32_b(amax, zf, mat_vrcp(qsc), zf);
      v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, qsc, 0, 0, 0);

      #pragma clang loop unroll(disable)
      for (int col = 0; col < d_head; col += 256) {
        const float128 fa = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, t0), SW_LINEAR);
        const float128 fb = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, t0), SW_LINEAR);
        bfloat128 ob[2];
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          float64 o0 = (do_swz ? (p == 0 ? fa.v1 : fa.v2) : (p == 0 ? fa.v1 : fb.v1)) * inv_q;
          float64 o1 = (do_swz ? (p == 0 ? fb.v1 : fb.v2) : (p == 0 ? fa.v2 : fb.v2)) * inv_q;
          if (do_swz) {
            const float64 a = o0, b = o1;
            // Strictly intra-group FP32 even/odd zip (zero cross-group v_f32_shuffle_b!).
            const float64 z_a = v_f32_sel_eq_u32_b(
                is_odd, 0u, v_f32_shuffle_b(a, idx_a, 0, a), v_f32_shuffle_b(b, idx_a, 0, b));
            const float64 z_b = v_f32_sel_eq_u32_b(
                is_odd, 0u, v_f32_shuffle_b(a, idx_b, 0, a), v_f32_shuffle_b(b, idx_b, 0, b));
            const float64 zag = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, MAT_SW_G1_TO_G0, z_a);
            const float64 zbg = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, MAT_SW_G0_TO_G1, z_b);
            o0 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
            o0 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), o0);
            o0 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), o0);
            o0 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), o0);
            o1 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
            o1 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), o1);
            o1 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), o1);
            o1 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), o1);
          }
          ob[p] = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
        }
        v_f8_st_tnsr((int5){col, r, 0, 0, 0}, t1,
                     convert_bfloat256_to_minifloat256((bfloat256){ob[0], ob[1]},
                                                       SW_LINEAR | SW_RHNE | SW_CLIP_FP));
      }
    }
  }
}
