// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (W20 Die Lever #4): LUT-Free Fused `gu_scale + swiglu` TPC Kernel
// (`banz_moe_gu_scale_swiglu_f8_bf16.c`).
//
// Fuses `gu_scale_m2` (per-N-block-128 weight dequant scale + per-slot activation scale)
// directly with `swiglu_m3` (pure-VPU 4-way quad-interleaved Clamped SwiGLU -> FP8_143 or BF16)
// in a SINGLE pass over MME GU output `[2*E_ff, U]` BF16.
//
// Eliminates per MoE layer:
//   - 1 full TPC kernel launch + barrier (`gu_scale_m2` eliminated; 40/step Qwen4, 42/step GLM-5.3)
//   - 1 full `[2*E_ff, U]` BF16 HBM writeback + 1 full `[2*E_ff, U]` BF16 HBM re-read
//   - Intermediate BF16 quantization rounding between GU scale and SwiGLU!
//
// Supported shapes:
//   - Qwen4-35B-A3B:    E_ff = 512,  E = 256, K = 8, limit = 0.0f
//   - GLM-5.3-Flash:    E_ff = 512 (TP4) / 768 / 1024 (TP2) / 2048 (TP1), E = 288, K = 8, limit = 10.0f
//   - Generic MoE:      any E_ff > 0 with E_ff % 256 == 0 (E_ff <= 2048 in FP8 mode; unbounded in BF16 mode)
//
// LUT-Free & Direct-SCAL Guarantees:
//   - 0 SFU LUTs (`.tpc_metadata[4] == 0x00`, 0 `lookup_*` / `calc_fp_special` instructions)
//   - 0 `.rodata`, 0 ELF relocations, `.text` << 64 KiB I-cache limit
//   - 8 KiB static VLM (`g_sw_buf[32]`, fits `small_vlm = 0`)
//   - Exact `per_nblk128` scale indexing: `gen_addr((int5){nb, 0, eid, 0, 0}, w_scales)`
//
// Tensor ABI (6 tensors):
//   t0: gu_in        BF16      [2*E_ff, U]           (gate=[0..E_ff), up=[E_ff..2*E_ff))
//   t1: w_scales     FP32      [2*E_ff/128, >=1, E]  (per_nblk128, kb=0; l0cd=0)
//   t2: slot_exp     INT32     [U]                   (s_topk_ids / slot_exp; l0cd=0)
//   t3: slot_xsc     FP32      [U]                   (per-slot activation scale; skipped if flags & 1; l0cd=0)
//   t4: mid_out      U8/FP8    [E_ff, U]             (default FP8_143) OR BF16 [E_ff, U] (if flags & 2)
//   t5: mid_sc_or_rw FP32      [U]                   (FP8 dynamic row scale output if !(flags & 2);
//                                                     optional router weight input if (flags & 2) && (flags & 4))
//
// Scalar SRFs:
//   e_ff   : per-expert intermediate width (positive multiple of 256; <= 2048 for FP8 output)
//   m_tot  : total routed slots U = T * K
//   flags  : bit 0 (1) = skip_xsc (treat slot_xsc[m] = 1.0f)
//            bit 1 (2) = out_bf16 (write BF16 to t4 instead of FP8_143; no VLM pass, no mid_sc write)
//            bit 2 (4) = mul_rw   (when out_bf16 is set, multiply output by t5[m] router weight)
//            bit 3 (8) = bf16_round_mid (diagnostic parity: round scaled gate/up to BF16 before SwiGLU)
//            bit 4 (16) = half_wave_rows (process only `[row_start, row_end)`)
//   limit  : SwiGLU clamp limit (0.0f = unclamped Qwen4; >0.0f = gate <= limit, up in [-limit, limit] GLM-5.3)
//   row_start : SRF 4, inclusive row bound when flags & 16
//   row_end   : SRF 5, exclusive row bound when flags & 16
//
// Grid:
//   dim0 = U (m_tot), dim1 = 1, dim2 = 1; box0 = ceil(U / 24).

#include "tpc_math_safe.h"

// 8 KiB static VLM scratch (fits up to E_ff = 2048 FP32 activated elems = 32 float64).
static __local__ float64 g_sw_buf[32];

// Pure-VPU 6-step butterfly max reduction across all 64 float32 lanes (0 SFU LUTs).
static inline float64 w20_reduce_max_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

// Pure-VPU 2-step Newton-Raphson reciprocal for strictly positive finite normals (0 SFU LUTs).
static inline float64 w20_rcp_pos_f32(float64 x) {
  float64 r = (float64)((uint64)0x7EF311C3u - (uint64)x);
  r = r * v_f32_mac_b(-x, r, (float64)2.0f, 0);
  r = r * v_f32_mac_b(-x, r, (float64)2.0f, 0);
  return r;
}

// NaN / Inf sanitization to exact 0.0f (matches banz_moe_mme_ops_bf16.c `moe_sanitize_f32`).
static inline float64 w20_sanitize_f32(float64 x) {
  const uint64 ax = (uint64)x & 0x7FFFFFFFu;
  return v_f32_sel_geq_u32_b(ax, 0x7F800000u, (float64)0.0f, x);
}

void main(tensor gu_in,
          tensor w_scales,
          tensor slot_exp,
          tensor slot_xsc,
          tensor mid_out,
          tensor mid_sc_or_rw,
          int e_ff,
          int m_tot,
          int flags,
          float limit,
          int row_start,
          int row_end) {
  const int out_bf16 = (flags & 2) != 0;
  if (e_ff <= 0 || (e_ff & 255) != 0 || m_tot <= 0 || (!out_bf16 && e_ff > 2048)) {
    return;
  }

  const int skip_xsc = (flags & 1) != 0;
  const int mul_rw = out_bf16 && ((flags & 4) != 0);
  const int bf16_round_mid = (flags & 8) != 0;
  const int half_wave_rows = (flags & 16) != 0;
  const int gu_dim = e_ff << 1;
  const int n_blks_half = e_ff >> 7;
  const int n_blks_full = gu_dim >> 7;

  if ((int)get_dim_size(gu_in, 0) < gu_dim ||
      (int)get_dim_size(mid_out, 0) < e_ff ||
      (int)get_dim_size(w_scales, 0) < n_blks_full ||
      (int)get_dim_size(w_scales, 1) < 1) {
    return;
  }

  const int num_e = (int)get_dim_size(w_scales, 2);
  if (num_e <= 0) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int range_start = half_wave_rows ? s_i32_max(row_start, 0) : 0;
  const int range_end = half_wave_rows ? s_i32_min(s_i32_max(row_end, 0), m_tot) : m_tot;
  const int mb = s_i32_max(beg[0], range_start);
  int me = s_i32_min(end[0], s_i32_min(m_tot, s_i32_min((int)get_dim_size(gu_in, 1),
                                                         (int)get_dim_size(mid_out, 1))));
  me = s_i32_min(me, range_end);
  if (mb >= me) {
    return;
  }
  if (!skip_xsc) {
    me = s_i32_min(me, (int)get_dim_size(slot_xsc, 0));
  }
  if (!out_bf16 || mul_rw) {
    me = s_i32_min(me, (int)get_dim_size(mid_sc_or_rw, 0));
  }

  const int sexp_max = (int)get_dim_size(slot_exp, 0);
  const int do_clamp = (limit > 0.0f) ? 1 : 0;
  const float neg_lim = -limit;
  const int chunks256 = e_ff >> 8;
  (void)0;

  // ==== BEGIN ADDED: E_ff == 512 FP8 zero-VLM fast path (chunks256 == 2 && !out_bf16) ====
  // Same per-element math as the generic loop below; the 8 SwiGLU outputs stay in VRF
  // instead of g_sw_buf, and the 8 raw w_scales are cached across rows with the same eid.
#define W20_GU_CHUNK(COL0, SG0, SG1, SU0, SU1, Y0, Y1, Y2, Y3) do {                            \
    const float fq_sg0 = (SG0);                                                               \
    const float fq_sg1 = (SG1);                                                               \
    const float fq_su0 = (SU0);                                                               \
    const float fq_su1 = (SU1);                                                               \
    const bfloat128 fq_g0b = v_bf16_ld_tnsr_b((int5){(COL0), m, 0, 0, 0}, gu_in, SW_L0CS);     \
    const bfloat128 fq_g1b = v_bf16_ld_tnsr_b((int5){(COL0) + 128, m, 0, 0, 0}, gu_in, SW_L0CS); \
    const float128 fq_gf0 = v_convert_bf16_to_f32_all_b(fq_g0b);                              \
    const float128 fq_gf1 = v_convert_bf16_to_f32_all_b(fq_g1b);                              \
    float64 fq_gv0 = fq_gf0.v1 * fq_sg0;                                                      \
    float64 fq_gv1 = fq_gf0.v2 * fq_sg0;                                                      \
    float64 fq_gv2 = fq_gf1.v1 * fq_sg1;                                                      \
    float64 fq_gv3 = fq_gf1.v2 * fq_sg1;                                                      \
    if (bf16_round_mid) {                                                                     \
      const float128 fq_rg0 = v_convert_bf16_to_f32_all_b(                                    \
          convert_float128_to_bfloat128((float128){fq_gv0, fq_gv1}, SW_RHNE));                \
      const float128 fq_rg1 = v_convert_bf16_to_f32_all_b(                                    \
          convert_float128_to_bfloat128((float128){fq_gv2, fq_gv3}, SW_RHNE));                \
      fq_gv0 = fq_rg0.v1;                                                                     \
      fq_gv1 = fq_rg0.v2;                                                                     \
      fq_gv2 = fq_rg1.v1;                                                                     \
      fq_gv3 = fq_rg1.v2;                                                                     \
    }                                                                                         \
    fq_gv0 = w20_sanitize_f32(fq_gv0);                                                        \
    fq_gv1 = w20_sanitize_f32(fq_gv1);                                                        \
    fq_gv2 = w20_sanitize_f32(fq_gv2);                                                        \
    fq_gv3 = w20_sanitize_f32(fq_gv3);                                                        \
    if (do_clamp) {                                                                           \
      fq_gv0 = v_f32_min_b(fq_gv0, limit);                                                    \
      fq_gv1 = v_f32_min_b(fq_gv1, limit);                                                    \
      fq_gv2 = v_f32_min_b(fq_gv2, limit);                                                    \
      fq_gv3 = v_f32_min_b(fq_gv3, limit);                                                    \
    }                                                                                         \
    float64 fq_sgm0, fq_sgm1, fq_sgm2, fq_sgm3;                                               \
    TPC_SIGMOID_F32_QUAD(fq_gv0, fq_gv1, fq_gv2, fq_gv3, fq_sgm0, fq_sgm1, fq_sgm2, fq_sgm3);  \
    const bfloat128 fq_u0b =                                                                  \
        v_bf16_ld_tnsr_b((int5){(COL0) + e_ff, m, 0, 0, 0}, gu_in, SW_L0CS);                  \
    const bfloat128 fq_u1b =                                                                  \
        v_bf16_ld_tnsr_b((int5){(COL0) + 128 + e_ff, m, 0, 0, 0}, gu_in, SW_L0CS);            \
    const float128 fq_uf0 = v_convert_bf16_to_f32_all_b(fq_u0b);                              \
    const float128 fq_uf1 = v_convert_bf16_to_f32_all_b(fq_u1b);                              \
    float64 fq_uv0 = fq_uf0.v1 * fq_su0;                                                      \
    float64 fq_uv1 = fq_uf0.v2 * fq_su0;                                                      \
    float64 fq_uv2 = fq_uf1.v1 * fq_su1;                                                      \
    float64 fq_uv3 = fq_uf1.v2 * fq_su1;                                                      \
    if (bf16_round_mid) {                                                                     \
      const float128 fq_ru0 = v_convert_bf16_to_f32_all_b(                                    \
          convert_float128_to_bfloat128((float128){fq_uv0, fq_uv1}, SW_RHNE));                \
      const float128 fq_ru1 = v_convert_bf16_to_f32_all_b(                                    \
          convert_float128_to_bfloat128((float128){fq_uv2, fq_uv3}, SW_RHNE));                \
      fq_uv0 = fq_ru0.v1;                                                                     \
      fq_uv1 = fq_ru0.v2;                                                                     \
      fq_uv2 = fq_ru1.v1;                                                                     \
      fq_uv3 = fq_ru1.v2;                                                                     \
    }                                                                                         \
    fq_uv0 = w20_sanitize_f32(fq_uv0);                                                        \
    fq_uv1 = w20_sanitize_f32(fq_uv1);                                                        \
    fq_uv2 = w20_sanitize_f32(fq_uv2);                                                        \
    fq_uv3 = w20_sanitize_f32(fq_uv3);                                                        \
    if (do_clamp) {                                                                           \
      fq_uv0 = v_f32_min_b(v_f32_max_b(fq_uv0, neg_lim), limit);                              \
      fq_uv1 = v_f32_min_b(v_f32_max_b(fq_uv1, neg_lim), limit);                              \
      fq_uv2 = v_f32_min_b(v_f32_max_b(fq_uv2, neg_lim), limit);                              \
      fq_uv3 = v_f32_min_b(v_f32_max_b(fq_uv3, neg_lim), limit);                              \
    }                                                                                         \
    (Y0) = w20_sanitize_f32((fq_gv0 * fq_sgm0) * fq_uv0);                                     \
    (Y1) = w20_sanitize_f32((fq_gv1 * fq_sgm1) * fq_uv1);                                     \
    (Y2) = w20_sanitize_f32((fq_gv2 * fq_sgm2) * fq_uv2);                                     \
    (Y3) = w20_sanitize_f32((fq_gv3 * fq_sgm3) * fq_uv3);                                     \
  } while (0)

#define W20_GU_ST_FP8(COL, Y0, Y1, Y2, Y3) do {                                                \
    const float64 fq_c0 = v_f32_min_b(v_f32_max_b((Y0) * isc, -240.0f), 240.0f);             \
    const float64 fq_c1 = v_f32_min_b(v_f32_max_b((Y1) * isc, -240.0f), 240.0f);             \
    const float64 fq_c2 = v_f32_min_b(v_f32_max_b((Y2) * isc, -240.0f), 240.0f);             \
    const float64 fq_c3 = v_f32_min_b(v_f32_max_b((Y3) * isc, -240.0f), 240.0f);             \
    const bfloat128 fq_q0 = convert_float128_to_bfloat128((float128){fq_c0, fq_c1}, SW_RHNE); \
    const bfloat128 fq_q1 = convert_float128_to_bfloat128((float128){fq_c2, fq_c3}, SW_RHNE); \
    const minifloat256 fq_mf = convert_bfloat256_to_minifloat256(                             \
        (bfloat256){fq_q0, fq_q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);                         \
    v_u8_st_tnsr((int5){(COL), m, 0, 0, 0}, mid_out, (uchar256)fq_mf, 0);                    \
  } while (0)

  if (chunks256 == 2 && !out_bf16) {
    int prev_eid = -1;
    float ws0 = 0.0f;
    float ws1 = 0.0f;
    float ws2 = 0.0f;
    float ws3 = 0.0f;
    float ws4 = 0.0f;
    float ws5 = 0.0f;
    float ws6 = 0.0f;
    float ws7 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int m = mb; m < me; ++m) {
      const int eid = (m < sexp_max) ? s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_exp)) : 0;
      if (eid < 0 || eid >= num_e) {
        continue;
      }
      const float xs = skip_xsc ? 1.0f : s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_xsc));
      if (eid != prev_eid) {
        // E_ff == 512: gate blocks nb 0..3, up blocks nb 4..7 (n_blks_half == 4).
        prev_eid = eid;
        ws0 = s_f32_ld_g(gen_addr((int5){0, 0, eid, 0, 0}, w_scales));
        ws1 = s_f32_ld_g(gen_addr((int5){1, 0, eid, 0, 0}, w_scales));
        ws2 = s_f32_ld_g(gen_addr((int5){2, 0, eid, 0, 0}, w_scales));
        ws3 = s_f32_ld_g(gen_addr((int5){3, 0, eid, 0, 0}, w_scales));
        ws4 = s_f32_ld_g(gen_addr((int5){4, 0, eid, 0, 0}, w_scales));
        ws5 = s_f32_ld_g(gen_addr((int5){5, 0, eid, 0, 0}, w_scales));
        ws6 = s_f32_ld_g(gen_addr((int5){6, 0, eid, 0, 0}, w_scales));
        ws7 = s_f32_ld_g(gen_addr((int5){7, 0, eid, 0, 0}, w_scales));
      }

      float64 y00, y01, y02, y03, y10, y11, y12, y13;
      W20_GU_CHUNK(0, ws0 * xs, ws1 * xs, ws4 * xs, ws5 * xs, y00, y01, y02, y03);
      float64 vmax = (float64)0.0f;
      const float64 am0a = v_f32_max_b(v_f32_abs_b(y00), v_f32_abs_b(y01));
      const float64 am0b = v_f32_max_b(v_f32_abs_b(y02), v_f32_abs_b(y03));
      vmax = v_f32_max_b(vmax, v_f32_max_b(am0a, am0b));
      W20_GU_CHUNK(256, ws2 * xs, ws3 * xs, ws6 * xs, ws7 * xs, y10, y11, y12, y13);
      const float64 am1a = v_f32_max_b(v_f32_abs_b(y10), v_f32_abs_b(y11));
      const float64 am1b = v_f32_max_b(v_f32_abs_b(y12), v_f32_abs_b(y13));
      vmax = v_f32_max_b(vmax, v_f32_max_b(am1a, am1b));

      const float64 rmax = w20_reduce_max_f32(vmax);
      const float64 sc_v = v_f32_max_b(rmax * (1.0f / 240.0f), (float64)1e-12f);
      const float64 isc = w20_rcp_pos_f32(sc_v);
      v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, mid_sc_or_rw, sc_v, 0, 0, 0);
      W20_GU_ST_FP8(0, y00, y01, y02, y03);
      W20_GU_ST_FP8(256, y10, y11, y12, y13);
    }
    return;
  }
#undef W20_GU_ST_FP8
#undef W20_GU_CHUNK
  // ==== END ADDED: E_ff == 512 FP8 zero-VLM fast path ====

  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
    const int eid = (m < sexp_max) ? s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_exp)) : 0;
    const int e_valid = (eid >= 0 && eid < num_e);

    if (!e_valid) {
      // Wave-25 #4: skip dead zero-writes on inactive/padding rows (never read by scatter_add).
      continue;
    }

    const float xs = skip_xsc ? 1.0f : s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_xsc));
    const float rw = mul_rw ? s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, mid_sc_or_rw)) : 1.0f;

    float64 vmax = (float64)0.0f;

    // Single-pass 256-elem 4-way quad-interleaved per_nblk128 GU scale + Clamped SwiGLU.
    #pragma clang loop unroll(disable)
    for (int c = 0; c < chunks256; ++c) {
      const int col0 = c << 8;
      const int col1 = col0 + 128;
      const int nb_g0 = c << 1;
      const int nb_g1 = nb_g0 + 1;
      const int nb_u0 = n_blks_half + nb_g0;
      const int nb_u1 = nb_u0 + 1;

      // Per-N-block-128 gate weight scales (kb=0) fused with per-slot activation scale xs.
      const float sg0_sc = s_f32_ld_g(gen_addr((int5){nb_g0, 0, eid, 0, 0}, w_scales)) * xs;
      const float sg1_sc = s_f32_ld_g(gen_addr((int5){nb_g1, 0, eid, 0, 0}, w_scales)) * xs;

      // Stream raw MME gate [0..E_ff) first to minimize live VRF across 4-way sigmoid.
      const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){col0, m, 0, 0, 0}, gu_in, SW_L0CS);
      const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){col1, m, 0, 0, 0}, gu_in, SW_L0CS);

      const float128 gf0 = v_convert_bf16_to_f32_all_b(g0b);
      const float128 gf1 = v_convert_bf16_to_f32_all_b(g1b);
      float64 gv0 = gf0.v1 * sg0_sc;
      float64 gv1 = gf0.v2 * sg0_sc;
      float64 gv2 = gf1.v1 * sg1_sc;
      float64 gv3 = gf1.v2 * sg1_sc;
      if (bf16_round_mid) {
        const float128 rg0 =
            v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){gv0, gv1}, SW_RHNE));
        const float128 rg1 =
            v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){gv2, gv3}, SW_RHNE));
        gv0 = rg0.v1;
        gv1 = rg0.v2;
        gv2 = rg1.v1;
        gv3 = rg1.v2;
      }
      gv0 = w20_sanitize_f32(gv0);
      gv1 = w20_sanitize_f32(gv1);
      gv2 = w20_sanitize_f32(gv2);
      gv3 = w20_sanitize_f32(gv3);
      if (do_clamp) {
        gv0 = v_f32_min_b(gv0, limit);
        gv1 = v_f32_min_b(gv1, limit);
        gv2 = v_f32_min_b(gv2, limit);
        gv3 = v_f32_min_b(gv3, limit);
      }

      float64 sg0, sg1, sg2, sg3;
      TPC_SIGMOID_F32_QUAD(gv0, gv1, gv2, gv3, sg0, sg1, sg2, sg3);

      // Now load up [E_ff..2*E_ff) + up weight scales after sigmoid frees VRF pressure.
      const float su0_sc = s_f32_ld_g(gen_addr((int5){nb_u0, 0, eid, 0, 0}, w_scales)) * xs;
      const float su1_sc = s_f32_ld_g(gen_addr((int5){nb_u1, 0, eid, 0, 0}, w_scales)) * xs;
      const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){col0 + e_ff, m, 0, 0, 0}, gu_in, SW_L0CS);
      const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){col1 + e_ff, m, 0, 0, 0}, gu_in, SW_L0CS);

      const float128 uf0 = v_convert_bf16_to_f32_all_b(u0b);
      const float128 uf1 = v_convert_bf16_to_f32_all_b(u1b);
      float64 uv0 = uf0.v1 * su0_sc;
      float64 uv1 = uf0.v2 * su0_sc;
      float64 uv2 = uf1.v1 * su1_sc;
      float64 uv3 = uf1.v2 * su1_sc;
      if (bf16_round_mid) {
        const float128 ru0 =
            v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){uv0, uv1}, SW_RHNE));
        const float128 ru1 =
            v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){uv2, uv3}, SW_RHNE));
        uv0 = ru0.v1;
        uv1 = ru0.v2;
        uv2 = ru1.v1;
        uv3 = ru1.v2;
      }
      uv0 = w20_sanitize_f32(uv0);
      uv1 = w20_sanitize_f32(uv1);
      uv2 = w20_sanitize_f32(uv2);
      uv3 = w20_sanitize_f32(uv3);
      if (do_clamp) {
        uv0 = v_f32_min_b(v_f32_max_b(uv0, neg_lim), limit);
        uv1 = v_f32_min_b(v_f32_max_b(uv1, neg_lim), limit);
        uv2 = v_f32_min_b(v_f32_max_b(uv2, neg_lim), limit);
        uv3 = v_f32_min_b(v_f32_max_b(uv3, neg_lim), limit);
      }

      const float64 y0 = w20_sanitize_f32((gv0 * sg0) * uv0);
      const float64 y1 = w20_sanitize_f32((gv1 * sg1) * uv1);
      const float64 y2 = w20_sanitize_f32((gv2 * sg2) * uv2);
      const float64 y3 = w20_sanitize_f32((gv3 * sg3) * uv3);

      if (out_bf16) {
        v_bf16_st_tnsr((int5){col0, m, 0, 0, 0}, mid_out,
                       convert_float128_to_bfloat128((float128){y0 * rw, y1 * rw}, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){col1, m, 0, 0, 0}, mid_out,
                       convert_float128_to_bfloat128((float128){y2 * rw, y3 * rw}, SW_RHNE), 0);
      } else {
        const int vi = c << 2;
        g_sw_buf[vi + 0] = y0;
        g_sw_buf[vi + 1] = y1;
        g_sw_buf[vi + 2] = y2;
        g_sw_buf[vi + 3] = y3;
        const float64 am01 = v_f32_max_b(v_f32_abs_b(y0), v_f32_abs_b(y1));
        const float64 am23 = v_f32_max_b(v_f32_abs_b(y2), v_f32_abs_b(y3));
        vmax = v_f32_max_b(vmax, v_f32_max_b(am01, am23));
      }
    }

    if (!out_bf16) {
      const float64 rmax = w20_reduce_max_f32(vmax);
      const float64 sc_v = v_f32_max_b(rmax * (1.0f / 240.0f), (float64)1e-12f);
      const float64 isc = w20_rcp_pos_f32(sc_v);
      v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, mid_sc_or_rw, sc_v, 0, 0, 0);

      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col = c << 8;
        const int vi = c << 2;
        const float64 c0 = v_f32_min_b(v_f32_max_b(g_sw_buf[vi + 0] * isc, -240.0f), 240.0f);
        const float64 c1 = v_f32_min_b(v_f32_max_b(g_sw_buf[vi + 1] * isc, -240.0f), 240.0f);
        const float64 c2 = v_f32_min_b(v_f32_max_b(g_sw_buf[vi + 2] * isc, -240.0f), 240.0f);
        const float64 c3 = v_f32_min_b(v_f32_max_b(g_sw_buf[vi + 3] * isc, -240.0f), 240.0f);
        const bfloat128 q0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
        const bfloat128 q1 = convert_float128_to_bfloat128((float128){c2, c3}, SW_RHNE);
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_u8_st_tnsr((int5){col, m, 0, 0, 0}, mid_out, (uchar256)mf, 0);
      }
    }
  }
}
