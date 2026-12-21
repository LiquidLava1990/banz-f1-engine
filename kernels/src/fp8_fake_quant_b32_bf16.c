// Banz F1 Engine: FP8 E4M3 block fake quant of BF16 activations, block 32, UE8M0 scales (pure VPU, 0 SFU LUTs).
//
// Bit for bit DeepSeek V4.1 1214 kernel.py act_quant(x, 32, scale_fmt="ue8m0", inplace=True), which model.py
// applies to the attention output before the grouped wo_a (model.py:785-790), to the window KV (:670) and,
// inside linear(), to the input of every FP8 and FP4 weight GEMM (:48, :58):
//   amax = max(max |x| over the 32-element block, 1e-4)                 (fp32)
//   s    = 2^ceil(log2(fp32(amax * fp32(1/448))))                         (IEEE exponent trick, kernel.py:22-37)
//   y    = bf16(e4m3fn_rne(clamp(x / s, -448, 448)) * s)                 (exact: x / s and the * s are powers of 2)
// The E4M3FN rounding is emulated in fp32 (Gaudi 2 FP8_143 tops out at 240, E4M3FN at 448): with
// a = |x / s| <= 448, adding then subtracting M = 1.5 * 2^(max(e(a) - 3, -9) + 23) rounds a half to even onto
// the E4M3 grid of its binade (quantum 2^(e - 3), subnormal quantum 2^-9). The sign of x is kept, so -0 and
// negative values that round to 0 stay -0 as in torch.
//
// Tensor 0 (input):     BF16 {width, d1, d2, d3}, width % 32 == 0 (a block never crosses a row)
// Tensor 1 (output):    BF16, same dims; may alias input (every element is read before it is written)
// Tensor 2 (out_f8):    OPTIONAL FP8_143 {width, R} where R = d1 * d2 * d3 (ONLY touched when (scale_fmt & 8) != 0)
// Tensor 3 (out_f8_sc): OPTIONAL FP32 {R} per-row FP8_143 scale (ONLY touched when (scale_fmt & 8) != 0)
// SRF scale_fmt:
//   0  = ue8m0 BF16-only (legacy; out_f8 & out_f8_sc never accessed)
//   8  = ue8m0 dual-plane: writes BF16 output AND native FP8_143 out_f8 + FP32 out_f8_sc in 1 HBM read
//   24 = ue8m0 FP8-only (8 | 16): skips dead BF16 output store, writes out_f8 + out_f8_sc in 1 HBM read
//   any other value writes nothing (fail-closed).
// Index space: {ceil(width / 128), d1, d2, d3}; a member owns whole 128-column chunks (and whole rows for dual-plane).

#include "../common/tpc_math_safe.h"

#define FQ_FP8_MAX     240.0f
#define FQ_INV_FP8_MAX (1.0f / 240.0f)
#define FQ_AMAX_FLOOR  1.0e-30f
#define FQ_VLM_MAX_K   6144
#define FQ_VLM_VECS    (FQ_VLM_MAX_K / 128)  // 48 x 256 B = 12 KiB (< 16 KiB small_vlm ceiling)

static __local__ bfloat128 g_fq_row[FQ_VLM_VECS];

#define FQ_SW_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// The interleaved bf16 -> f32 conversion puts element 2j in v1 lane j and 2j + 1 in v2 lane j, so block b
// (elements 32b .. 32b + 31) is dual group b of both halves: a max over each 16-lane dual group of
// max(|v1|, |v2|) is the block amax. After the group swap both 8-lane groups of a dual group hold the same
// values, so the shuffles read the same data whichever group they address.
static inline float64 fq_block_amax(float128 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m4, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m2, 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, m1, 0, t);
  return v_f32_max_b(a, t);
}

// 2^ceil(log2(fp32(max(amax, 1e-4) * fp32(1/448)))), from the ratio's IEEE exponent and mantissa bits.
// Since max.f32(amax, 1e-4f) yields a positive non-NaN value (>= 1e-4f), ratio is in [1e-4/448, +Inf]; adding
// 0x007FFFFFu carries into bit 23 iff any mantissa bit is nonzero, matching pow2 / pow2 * 2 bit-for-bit.
static inline float64 fq_scale(float64 amax) {
  const float64 ratio = v_f32_max_b(amax, 1.0e-4f) * (1.0f / 448.0f);
  return (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
}

static inline float64 fq_dequant(float64 x, float64 s, float64 inv_s) {
  const float64 a = v_f32_min_b(v_f32_abs_b(x * inv_s), 448.0f);
  const float64 magic = v_f32_max_b((float64)((uint64)a & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r = (a + magic) - magic;
  const float64 rs = r * s;
  return v_f32_form_fp_num_b(rs, x, rs, 0);
}

static inline bfloat128 fq_chunk(bfloat128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  const float64 s = fq_scale(fq_block_amax(x, m4, m2, m1));
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)s);
  x.v1 = fq_dequant(x.v1, s, inv_s);
  x.v2 = fq_dequant(x.v2, s, inv_s);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// 2-way pair-interleaved full 256B chunks (256 BF16 elements). SW_L0CS on full 256B loads only, never on stores.
static inline void fq_chunk_2x(tensor input, tensor output, int5 c0, int5 c1, uchar256 m4, uchar256 m2, uchar256 m1) {
  const bfloat128 v0 = v_bf16_ld_tnsr_b(c0, input, SW_L0CS);
  const bfloat128 v1 = v_bf16_ld_tnsr_b(c1, input, SW_L0CS);

  float128 x0 = v_convert_bf16_to_f32_all_b(v0);
  float128 x1 = v_convert_bf16_to_f32_all_b(v1);

  float64 a0 = v_f32_abs_b(x0.v1);
  float64 t0 = v_f32_abs_b(x0.v2);
  float64 a1 = v_f32_abs_b(x1.v1);
  float64 t1 = v_f32_abs_b(x1.v2);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m4, 0, t0);
  t1 = v_f32_shuffle_b(a1, m4, 0, t1);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m2, 0, t0);
  t1 = v_f32_shuffle_b(a1, m2, 0, t1);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  t0 = v_f32_shuffle_b(a0, m1, 0, t0);
  t1 = v_f32_shuffle_b(a1, m1, 0, t1);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);

  a0 = v_f32_max_b(a0, 1.0e-4f);
  a1 = v_f32_max_b(a1, 1.0e-4f);
  a0 = a0 * (1.0f / 448.0f);
  a1 = a1 * (1.0f / 448.0f);

  const float64 s0 = (float64)(((uint64)a0 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s1 = (float64)(((uint64)a1 + 0x007FFFFFu) & 0x7F800000u);
  const float64 is0 = (float64)((uint64)0x7F000000u - (uint64)s0);
  const float64 is1 = (float64)((uint64)0x7F000000u - (uint64)s1);

  float64 d0 = x0.v1 * is0;
  float64 d1 = x0.v2 * is0;
  float64 d2 = x1.v1 * is1;
  float64 d3 = x1.v2 * is1;

  d0 = v_f32_abs_b(d0);
  d1 = v_f32_abs_b(d1);
  d2 = v_f32_abs_b(d2);
  d3 = v_f32_abs_b(d3);

  d0 = v_f32_min_b(d0, 448.0f);
  d1 = v_f32_min_b(d1, 448.0f);
  d2 = v_f32_min_b(d2, 448.0f);
  d3 = v_f32_min_b(d3, 448.0f);

  float64 g0 = (float64)((uint64)d0 & 0x7F800000u);
  float64 g1 = (float64)((uint64)d1 & 0x7F800000u);
  float64 g2 = (float64)((uint64)d2 & 0x7F800000u);
  float64 g3 = (float64)((uint64)d3 & 0x7F800000u);

  g0 = g0 * 1572864.0f;
  g1 = g1 * 1572864.0f;
  g2 = g2 * 1572864.0f;
  g3 = g3 * 1572864.0f;

  g0 = v_f32_max_b(g0, 24576.0f);
  g1 = v_f32_max_b(g1, 24576.0f);
  g2 = v_f32_max_b(g2, 24576.0f);
  g3 = v_f32_max_b(g3, 24576.0f);

  d0 = d0 + g0;
  d1 = d1 + g1;
  d2 = d2 + g2;
  d3 = d3 + g3;

  d0 = d0 - g0;
  d1 = d1 - g1;
  d2 = d2 - g2;
  d3 = d3 - g3;

  d0 = d0 * s0;
  d1 = d1 * s0;
  d2 = d2 * s1;
  d3 = d3 * s1;

  x0.v1 = v_f32_form_fp_num_b(d0, x0.v1, d0, 0);
  x0.v2 = v_f32_form_fp_num_b(d1, x0.v2, d1, 0);
  x1.v1 = v_f32_form_fp_num_b(d2, x1.v1, d2, 0);
  x1.v2 = v_f32_form_fp_num_b(d3, x1.v2, d3, 0);

  const bfloat128 o0 = convert_float128_to_bfloat128(x0, SW_RHNE);
  const bfloat128 o1 = convert_float128_to_bfloat128(x1, SW_RHNE);
  v_bf16_st_tnsr(c0, output, o0);
  v_bf16_st_tnsr(c1, output, o1);
}

// 4-way quad-interleaved full 256B chunks (512 BF16 elements). Interleaves all 4 chunks across amax/scale and all
// 8 fp32 halves across dequant to saturate the 4-6 cycle VPU pipelines with 0 VLM spills. SW_L0CS on full 256B
// loads only; all 4 loads complete before any store so output may alias input.
static inline void fq_chunk_4x(tensor input, tensor output, int5 c0, int5 c1, int5 c2, int5 c3, uchar256 m4,
                               uchar256 m2, uchar256 m1) {
  const bfloat128 v0 = v_bf16_ld_tnsr_b(c0, input, SW_L0CS);
  const bfloat128 v1 = v_bf16_ld_tnsr_b(c1, input, SW_L0CS);
  const bfloat128 v2 = v_bf16_ld_tnsr_b(c2, input, SW_L0CS);
  const bfloat128 v3 = v_bf16_ld_tnsr_b(c3, input, SW_L0CS);

  float128 x0 = v_convert_bf16_to_f32_all_b(v0);
  float128 x1 = v_convert_bf16_to_f32_all_b(v1);
  float128 x2 = v_convert_bf16_to_f32_all_b(v2);
  float128 x3 = v_convert_bf16_to_f32_all_b(v3);

  float64 a0 = v_f32_abs_b(x0.v1);
  float64 t0 = v_f32_abs_b(x0.v2);
  float64 a1 = v_f32_abs_b(x1.v1);
  float64 t1 = v_f32_abs_b(x1.v2);
  float64 a2 = v_f32_abs_b(x2.v1);
  float64 t2 = v_f32_abs_b(x2.v2);
  float64 a3 = v_f32_abs_b(x3.v1);
  float64 t3 = v_f32_abs_b(x3.v2);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  t2 = v_f32_mov_group_b(a2, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  t3 = v_f32_mov_group_b(a3, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m4, 0, t0);
  t1 = v_f32_shuffle_b(a1, m4, 0, t1);
  t2 = v_f32_shuffle_b(a2, m4, 0, t2);
  t3 = v_f32_shuffle_b(a3, m4, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m2, 0, t0);
  t1 = v_f32_shuffle_b(a1, m2, 0, t1);
  t2 = v_f32_shuffle_b(a2, m2, 0, t2);
  t3 = v_f32_shuffle_b(a3, m2, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m1, 0, t0);
  t1 = v_f32_shuffle_b(a1, m1, 0, t1);
  t2 = v_f32_shuffle_b(a2, m1, 0, t2);
  t3 = v_f32_shuffle_b(a3, m1, 0, t3);

  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  a0 = v_f32_max_b(a0, 1.0e-4f);
  a1 = v_f32_max_b(a1, 1.0e-4f);
  a2 = v_f32_max_b(a2, 1.0e-4f);
  a3 = v_f32_max_b(a3, 1.0e-4f);

  a0 = a0 * (1.0f / 448.0f);
  a1 = a1 * (1.0f / 448.0f);
  a2 = a2 * (1.0f / 448.0f);
  a3 = a3 * (1.0f / 448.0f);

  const uint64 u0 = (uint64)a0 + 0x007FFFFFu;
  const uint64 u1 = (uint64)a1 + 0x007FFFFFu;
  const uint64 u2 = (uint64)a2 + 0x007FFFFFu;
  const uint64 u3 = (uint64)a3 + 0x007FFFFFu;

  const float64 s0 = (float64)(u0 & 0x7F800000u);
  const float64 s1 = (float64)(u1 & 0x7F800000u);
  const float64 s2 = (float64)(u2 & 0x7F800000u);
  const float64 s3 = (float64)(u3 & 0x7F800000u);

  const float64 is0 = (float64)((uint64)0x7F000000u - (uint64)s0);
  const float64 is1 = (float64)((uint64)0x7F000000u - (uint64)s1);
  const float64 is2 = (float64)((uint64)0x7F000000u - (uint64)s2);
  const float64 is3 = (float64)((uint64)0x7F000000u - (uint64)s3);

  float64 d0 = x0.v1 * is0;
  float64 d1 = x0.v2 * is0;
  float64 d2 = x1.v1 * is1;
  float64 d3 = x1.v2 * is1;
  float64 d4 = x2.v1 * is2;
  float64 d5 = x2.v2 * is2;
  float64 d6 = x3.v1 * is3;
  float64 d7 = x3.v2 * is3;

  d0 = v_f32_abs_b(d0);
  d1 = v_f32_abs_b(d1);
  d2 = v_f32_abs_b(d2);
  d3 = v_f32_abs_b(d3);
  d4 = v_f32_abs_b(d4);
  d5 = v_f32_abs_b(d5);
  d6 = v_f32_abs_b(d6);
  d7 = v_f32_abs_b(d7);

  d0 = v_f32_min_b(d0, 448.0f);
  d1 = v_f32_min_b(d1, 448.0f);
  d2 = v_f32_min_b(d2, 448.0f);
  d3 = v_f32_min_b(d3, 448.0f);
  d4 = v_f32_min_b(d4, 448.0f);
  d5 = v_f32_min_b(d5, 448.0f);
  d6 = v_f32_min_b(d6, 448.0f);
  d7 = v_f32_min_b(d7, 448.0f);

  float64 g0 = (float64)((uint64)d0 & 0x7F800000u);
  float64 g1 = (float64)((uint64)d1 & 0x7F800000u);
  float64 g2 = (float64)((uint64)d2 & 0x7F800000u);
  float64 g3 = (float64)((uint64)d3 & 0x7F800000u);
  float64 g4 = (float64)((uint64)d4 & 0x7F800000u);
  float64 g5 = (float64)((uint64)d5 & 0x7F800000u);
  float64 g6 = (float64)((uint64)d6 & 0x7F800000u);
  float64 g7 = (float64)((uint64)d7 & 0x7F800000u);

  g0 = g0 * 1572864.0f;
  g1 = g1 * 1572864.0f;
  g2 = g2 * 1572864.0f;
  g3 = g3 * 1572864.0f;
  g4 = g4 * 1572864.0f;
  g5 = g5 * 1572864.0f;
  g6 = g6 * 1572864.0f;
  g7 = g7 * 1572864.0f;

  g0 = v_f32_max_b(g0, 24576.0f);
  g1 = v_f32_max_b(g1, 24576.0f);
  g2 = v_f32_max_b(g2, 24576.0f);
  g3 = v_f32_max_b(g3, 24576.0f);
  g4 = v_f32_max_b(g4, 24576.0f);
  g5 = v_f32_max_b(g5, 24576.0f);
  g6 = v_f32_max_b(g6, 24576.0f);
  g7 = v_f32_max_b(g7, 24576.0f);

  d0 = d0 + g0;
  d1 = d1 + g1;
  d2 = d2 + g2;
  d3 = d3 + g3;
  d4 = d4 + g4;
  d5 = d5 + g5;
  d6 = d6 + g6;
  d7 = d7 + g7;

  d0 = d0 - g0;
  d1 = d1 - g1;
  d2 = d2 - g2;
  d3 = d3 - g3;
  d4 = d4 - g4;
  d5 = d5 - g5;
  d6 = d6 - g6;
  d7 = d7 - g7;

  d0 = d0 * s0;
  d1 = d1 * s0;
  d2 = d2 * s1;
  d3 = d3 * s1;
  d4 = d4 * s2;
  d5 = d5 * s2;
  d6 = d6 * s3;
  d7 = d7 * s3;

  x0.v1 = v_f32_form_fp_num_b(d0, x0.v1, d0, 0);
  x0.v2 = v_f32_form_fp_num_b(d1, x0.v2, d1, 0);
  x1.v1 = v_f32_form_fp_num_b(d2, x1.v1, d2, 0);
  x1.v2 = v_f32_form_fp_num_b(d3, x1.v2, d3, 0);
  x2.v1 = v_f32_form_fp_num_b(d4, x2.v1, d4, 0);
  x2.v2 = v_f32_form_fp_num_b(d5, x2.v2, d5, 0);
  x3.v1 = v_f32_form_fp_num_b(d6, x3.v1, d6, 0);
  x3.v2 = v_f32_form_fp_num_b(d7, x3.v2, d7, 0);

  const bfloat128 o0 = convert_float128_to_bfloat128(x0, SW_RHNE);
  const bfloat128 o1 = convert_float128_to_bfloat128(x1, SW_RHNE);
  const bfloat128 o2 = convert_float128_to_bfloat128(x2, SW_RHNE);
  const bfloat128 o3 = convert_float128_to_bfloat128(x3, SW_RHNE);

  v_bf16_st_tnsr(c0, output, o0);
  v_bf16_st_tnsr(c1, output, o1);
  v_bf16_st_tnsr(c2, output, o2);
  v_bf16_st_tnsr(c3, output, o3);
}

// The member's 128-column chunks [c_begin, c_end) of one row: quad-interleaved full chunks, 2-way/1-way full tails,
// and an optional narrower partial tail (never using SW_L0CS on partial loads or any store).
static inline void fq_row(tensor input, tensor output, int5 at, int c_begin, int full_end, int n4, int rem,
                          int c_tail, int has_part, int has_tail, int width, uchar256 m4, uchar256 m2, uchar256 m1) {
  if (n4 > 0) {
    int5 a0 = at;
    a0[0] = c_begin << 7;
    int5 a1 = a0;
    a1[0] += 128;
    int5 a2 = a0;
    a2[0] += 256;
    int5 a3 = a0;
    a3[0] += 384;
    for (int q = 0; q < n4; ++q) {
      fq_chunk_4x(input, output, a0, a1, a2, a3, m4, m2, m1);
      a0[0] += 512;
      a1[0] += 512;
      a2[0] += 512;
      a3[0] += 512;
    }
  }
  if (has_tail) {
    int c = c_tail;
    if (rem >= 2) {
      int5 a0 = at;
      a0[0] = c << 7;
      int5 a1 = a0;
      a1[0] += 128;
      fq_chunk_2x(input, output, a0, a1, m4, m2, m1);
      c += 2;
    }
    if (rem & 1) {
      at[0] = c << 7;
      v_bf16_st_tnsr(at, output, fq_chunk(v_bf16_ld_tnsr_b(at, input, SW_L0CS), m4, m2, m1));
    }
    if (has_part) {
      at[0] = full_end << 7;
      const int valid = width - at[0];
      const bfloat128 v = v_bf16_ld_tnsr_partial_b(at, input, (char)(valid - 1), 0);
      v_bf16_st_tnsr_partial(at, output, fq_chunk(v, m4, m2, m1), (char)(valid - 1), 0);
    }
  }
}

static inline bfloat128 fq_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 fq_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 fq_reduce_max_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, x));
  return x;
}

// Single-rounded FP32 -> round-to-odd BF16 -> RHNE FP8_143 (bit-exact with `banz_dsv4_bf16_to_f8_row.c`).
static inline bfloat128 fq_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -FQ_FP8_MAX), FQ_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -FQ_FP8_MAX), FQ_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

static inline void fq_store_f8_256(tensor out_f8,
                                   const int col,
                                   const int flat_r,
                                   const bfloat128 x0,
                                   const bfloat128 x1,
                                   const float64 isc) {
  const bfloat128 q0    = fq_scale_clamp_rto_bf16(x0, isc);
  const bfloat128 q1    = fq_scale_clamp_rto_bf16(x1, isc);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){col, flat_r, 0, 0, 0}, out_f8, mf, 0);
}

static inline void fq_store_f8_tail(tensor out_f8,
                                    const int col,
                                    const int flat_r,
                                    const int rem,
                                    const bfloat128 x0,
                                    const bfloat128 x1,
                                    const float64 isc) {
  const int v0          = s_i32_min(128, rem);
  const bfloat128 q0    = fq_scale_clamp_rto_bf16(x0, isc);
  const minifloat256 m0 = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr_partial((int5){col, flat_r, 0, 0, 0}, out_f8, m0, (char)(v0 - 1), 0, 0);
  if (rem > 128) {
    const int v1          = rem - 128;
    const bfloat128 q1    = fq_scale_clamp_rto_bf16(x1, isc);
    const minifloat256 m1 = convert_bfloat256_to_minifloat256(
        (bfloat256){q1, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    v_f8_st_tnsr_partial((int5){col + 128, flat_r, 0, 0, 0}, out_f8, m1, (char)(v1 - 1), 0, 0);
  }
}

static inline bfloat128 fq_load_bf16_clean(tensor t,
                                           int5 pos,
                                           const int valid,
                                           const int do_q32,
                                           const ushort128 lid16,
                                           const uchar256 m4,
                                           const uchar256 m2,
                                           const uchar256 m1) {
  bfloat128 v = (valid == 128)
                    ? v_bf16_ld_tnsr_b(pos, t, SW_L0CS)
                    : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
  if (do_q32) {
    v = fq_chunk(v, m4, m2, m1);
  }
  v = fq_sanitize_bf16(v);
  if (valid < 128) {
    v = v_bf16_sel_less_u16_b(lid16, (unsigned short)valid, v, (bfloat128)(bf16)0.0f);
  }
  return v;
}

// 4-way quad-interleaved Q32 fake-quant + optional BF16 output store + VLM cache + running absmax.
static inline bfloat128 fq_chunk_4x_dual(tensor input,
                                         tensor output,
                                         int5 c0,
                                         int5 c1,
                                         int5 c2,
                                         int5 c3,
                                         const int vi,
                                         const int use_vlm,
                                         const int write_bf16,
                                         bfloat128 vmax_bf,
                                         uchar256 m4,
                                         uchar256 m2,
                                         uchar256 m1) {
  const bfloat128 v0 = v_bf16_ld_tnsr_b(c0, input, SW_L0CS);
  const bfloat128 v1 = v_bf16_ld_tnsr_b(c1, input, SW_L0CS);
  const bfloat128 v2 = v_bf16_ld_tnsr_b(c2, input, SW_L0CS);
  const bfloat128 v3 = v_bf16_ld_tnsr_b(c3, input, SW_L0CS);

  float128 x0 = v_convert_bf16_to_f32_all_b(v0);
  float128 x1 = v_convert_bf16_to_f32_all_b(v1);
  float128 x2 = v_convert_bf16_to_f32_all_b(v2);
  float128 x3 = v_convert_bf16_to_f32_all_b(v3);

  float64 a0 = v_f32_max_b(v_f32_abs_b(x0.v1), v_f32_abs_b(x0.v2));
  float64 a1 = v_f32_max_b(v_f32_abs_b(x1.v1), v_f32_abs_b(x1.v2));
  float64 a2 = v_f32_max_b(v_f32_abs_b(x2.v1), v_f32_abs_b(x2.v2));
  float64 a3 = v_f32_max_b(v_f32_abs_b(x3.v1), v_f32_abs_b(x3.v2));

  float64 t0 = v_f32_mov_group_b(a0, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  float64 t1 = v_f32_mov_group_b(a1, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  float64 t2 = v_f32_mov_group_b(a2, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  float64 t3 = v_f32_mov_group_b(a3, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m4, 0, t0);
  t1 = v_f32_shuffle_b(a1, m4, 0, t1);
  t2 = v_f32_shuffle_b(a2, m4, 0, t2);
  t3 = v_f32_shuffle_b(a3, m4, 0, t3);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m2, 0, t0);
  t1 = v_f32_shuffle_b(a1, m2, 0, t1);
  t2 = v_f32_shuffle_b(a2, m2, 0, t2);
  t3 = v_f32_shuffle_b(a3, m2, 0, t3);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  t0 = v_f32_shuffle_b(a0, m1, 0, t0);
  t1 = v_f32_shuffle_b(a1, m1, 0, t1);
  t2 = v_f32_shuffle_b(a2, m1, 0, t2);
  t3 = v_f32_shuffle_b(a3, m1, 0, t3);
  a0 = v_f32_max_b(a0, t0);
  a1 = v_f32_max_b(a1, t1);
  a2 = v_f32_max_b(a2, t2);
  a3 = v_f32_max_b(a3, t3);

  a0 = v_f32_max_b(a0, 1.0e-4f) * (1.0f / 448.0f);
  a1 = v_f32_max_b(a1, 1.0e-4f) * (1.0f / 448.0f);
  a2 = v_f32_max_b(a2, 1.0e-4f) * (1.0f / 448.0f);
  a3 = v_f32_max_b(a3, 1.0e-4f) * (1.0f / 448.0f);

  const float64 s0  = (float64)(((uint64)a0 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s1  = (float64)(((uint64)a1 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s2  = (float64)(((uint64)a2 + 0x007FFFFFu) & 0x7F800000u);
  const float64 s3  = (float64)(((uint64)a3 + 0x007FFFFFu) & 0x7F800000u);
  const float64 is0 = (float64)((uint64)0x7F000000u - (uint64)s0);
  const float64 is1 = (float64)((uint64)0x7F000000u - (uint64)s1);
  const float64 is2 = (float64)((uint64)0x7F000000u - (uint64)s2);
  const float64 is3 = (float64)((uint64)0x7F000000u - (uint64)s3);

  float64 d0 = v_f32_min_b(v_f32_abs_b(x0.v1 * is0), 448.0f);
  float64 d1 = v_f32_min_b(v_f32_abs_b(x0.v2 * is0), 448.0f);
  float64 d2 = v_f32_min_b(v_f32_abs_b(x1.v1 * is1), 448.0f);
  float64 d3 = v_f32_min_b(v_f32_abs_b(x1.v2 * is1), 448.0f);
  float64 d4 = v_f32_min_b(v_f32_abs_b(x2.v1 * is2), 448.0f);
  float64 d5 = v_f32_min_b(v_f32_abs_b(x2.v2 * is2), 448.0f);
  float64 d6 = v_f32_min_b(v_f32_abs_b(x3.v1 * is3), 448.0f);
  float64 d7 = v_f32_min_b(v_f32_abs_b(x3.v2 * is3), 448.0f);

  const float64 g0 = v_f32_max_b((float64)((uint64)d0 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g1 = v_f32_max_b((float64)((uint64)d1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2 = v_f32_max_b((float64)((uint64)d2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g3 = v_f32_max_b((float64)((uint64)d3 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g4 = v_f32_max_b((float64)((uint64)d4 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g5 = v_f32_max_b((float64)((uint64)d5 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g6 = v_f32_max_b((float64)((uint64)d6 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g7 = v_f32_max_b((float64)((uint64)d7 & 0x7F800000u) * 1572864.0f, 24576.0f);

  d0 = ((d0 + g0) - g0) * s0;
  d1 = ((d1 + g1) - g1) * s0;
  d2 = ((d2 + g2) - g2) * s1;
  d3 = ((d3 + g3) - g3) * s1;
  d4 = ((d4 + g4) - g4) * s2;
  d5 = ((d5 + g5) - g5) * s2;
  d6 = ((d6 + g6) - g6) * s3;
  d7 = ((d7 + g7) - g7) * s3;

  x0.v1 = v_f32_form_fp_num_b(d0, x0.v1, d0, 0);
  x0.v2 = v_f32_form_fp_num_b(d1, x0.v2, d1, 0);
  x1.v1 = v_f32_form_fp_num_b(d2, x1.v1, d2, 0);
  x1.v2 = v_f32_form_fp_num_b(d3, x1.v2, d3, 0);
  x2.v1 = v_f32_form_fp_num_b(d4, x2.v1, d4, 0);
  x2.v2 = v_f32_form_fp_num_b(d5, x2.v2, d5, 0);
  x3.v1 = v_f32_form_fp_num_b(d6, x3.v1, d6, 0);
  x3.v2 = v_f32_form_fp_num_b(d7, x3.v2, d7, 0);

  const bfloat128 o0 = convert_float128_to_bfloat128(x0, SW_RHNE);
  const bfloat128 o1 = convert_float128_to_bfloat128(x1, SW_RHNE);
  const bfloat128 o2 = convert_float128_to_bfloat128(x2, SW_RHNE);
  const bfloat128 o3 = convert_float128_to_bfloat128(x3, SW_RHNE);

  if (write_bf16) {
    v_bf16_st_tnsr(c0, output, o0);
    v_bf16_st_tnsr(c1, output, o1);
    v_bf16_st_tnsr(c2, output, o2);
    v_bf16_st_tnsr(c3, output, o3);
  }

  const bfloat128 q0 = fq_sanitize_bf16(o0);
  const bfloat128 q1 = fq_sanitize_bf16(o1);
  const bfloat128 q2 = fq_sanitize_bf16(o2);
  const bfloat128 q3 = fq_sanitize_bf16(o3);
  if (use_vlm) {
    g_fq_row[vi]     = q0;
    g_fq_row[vi + 1] = q1;
    g_fq_row[vi + 2] = q2;
    g_fq_row[vi + 3] = q3;
  }
  const bfloat128 m01 = v_bf16_max_b(v_bf16_abs_b(q0), v_bf16_abs_b(q1));
  const bfloat128 m23 = v_bf16_max_b(v_bf16_abs_b(q2), v_bf16_abs_b(q3));
  return v_bf16_max_b(vmax_bf, v_bf16_max_b(m01, m23));
}

// Dual-plane full-row Q32 fake-quant + dynamic per-row FP8_143 + FP32 row_scale emission.
// Single HBM read for all width <= 6144 via 12 KiB VLM cache; clean 2-pass streaming fallback for width > 6144.
static inline void fq_row_dual(tensor input,
                               tensor output,
                               tensor out_f8,
                               tensor out_f8_sc,
                               int5 at,
                               const int flat_r,
                               const int full_end,
                               const int n4,
                               const int rem,
                               const int c_tail,
                               const int has_part,
                               const int has_tail,
                               const int width,
                               const int write_bf16,
                               const ushort128 lid16,
                               uchar256 m4,
                               uchar256 m2,
                               uchar256 m1) {
  const int use_vlm = (width <= FQ_VLM_MAX_K) ? 1 : 0;
  const bfloat128 zbf = (bfloat128)(bf16)0.0f;
  bfloat128 vmax_bf = zbf;
  int vi = 0;

  if (n4 > 0) {
    int5 a0 = at;
    a0[0] = 0;
    int5 a1 = a0;
    a1[0] = 128;
    int5 a2 = a0;
    a2[0] = 256;
    int5 a3 = a0;
    a3[0] = 384;
    #pragma clang loop unroll(disable)
    for (int q = 0; q < n4; ++q, vi += 4) {
      vmax_bf = fq_chunk_4x_dual(input, output, a0, a1, a2, a3, vi, use_vlm, write_bf16, vmax_bf, m4, m2, m1);
      a0[0] += 512;
      a1[0] += 512;
      a2[0] += 512;
      a3[0] += 512;
    }
  }
  if (has_tail) {
    int c = c_tail;
    for (int k = 0; k < rem; ++k, ++c, ++vi) {
      at[0] = c << 7;
      const bfloat128 o = fq_chunk(v_bf16_ld_tnsr_b(at, input, SW_L0CS), m4, m2, m1);
      if (write_bf16) v_bf16_st_tnsr(at, output, o);
      const bfloat128 q = fq_sanitize_bf16(o);
      if (use_vlm) g_fq_row[vi] = q;
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
    }
    if (has_part) {
      at[0] = full_end << 7;
      const int valid = width - at[0];
      const bfloat128 v = v_bf16_ld_tnsr_partial_b(at, input, (char)(valid - 1), 0);
      const bfloat128 o = fq_chunk(v, m4, m2, m1);
      if (write_bf16) v_bf16_st_tnsr_partial(at, output, o, (char)(valid - 1), 0);
      bfloat128 q = fq_sanitize_bf16(o);
      q = v_bf16_sel_less_u16_b(lid16, (unsigned short)valid, q, zbf);
      if (use_vlm) g_fq_row[vi] = q;
      vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
    }
  }

  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = fq_sanitize_f32(fq_reduce_max_f32(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
  const float64 sc   = v_f32_max_b(amax, FQ_AMAX_FLOOR) * FQ_INV_FP8_MAX;
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){flat_r, 0, 0, 0, 0}, out_f8_sc, sc, 0, 0, 0);

  if (use_vlm) {
    int col = 0;
    int idx = 0;
    #pragma clang loop unroll(disable)
    for (; col + 256 <= width; col += 256, idx += 2) {
      fq_store_f8_256(out_f8, col, flat_r, g_fq_row[idx], g_fq_row[idx + 1], isc);
    }
    if (col < width) {
      const int tail = width - col;
      const bfloat128 x0 = g_fq_row[idx];
      const bfloat128 x1 = (tail > 128) ? g_fq_row[idx + 1] : zbf;
      fq_store_f8_tail(out_f8, col, flat_r, tail, x0, x1, isc);
    }
    return;
  }

  // Streaming 2-pass fallback for width > 6144: reuse already-quantized `output` when written, else recompute from `input`.
  #pragma clang loop unroll(disable)
  for (int col = 0; col < width; col += 256) {
    const int tail = s_i32_min(256, width - col);
    const int v0 = s_i32_min(128, tail);
    int5 p0 = at;
    p0[0] = col;
    const bfloat128 x0 = write_bf16 ? fq_load_bf16_clean(output, p0, v0, 0, lid16, m4, m2, m1)
                                    : fq_load_bf16_clean(input, p0, v0, 1, lid16, m4, m2, m1);
    bfloat128 x1 = zbf;
    if (tail > 128) {
      int5 p1 = at;
      p1[0] = col + 128;
      x1 = write_bf16 ? fq_load_bf16_clean(output, p1, tail - 128, 0, lid16, m4, m2, m1)
                      : fq_load_bf16_clean(input, p1, tail - 128, 1, lid16, m4, m2, m1);
    }
    if (tail == 256) {
      fq_store_f8_256(out_f8, col, flat_r, x0, x1, isc);
    } else {
      fq_store_f8_tail(out_f8, col, flat_r, tail, x0, x1, isc);
    }
  }
}

void main(tensor input, tensor output, tensor out_f8, tensor out_f8_sc, int scale_fmt) {
  const int width = get_dim_size(input, 0);
  const int d1 = get_dim_size(input, 1);
  const int d2 = get_dim_size(input, 2);
  const int d3 = get_dim_size(input, 3);
  const int valid_fmt = (scale_fmt == 0) || (scale_fmt == 8) || (scale_fmt == 24);
  const int do_dual = (scale_fmt & 8) != 0;
  const int write_bf16 = (scale_fmt & 16) == 0;
  const int bad = (int)(!valid_fmt) + (int)(width <= 0) + (int)((width & 31) != 0) +
                  (int)((int)get_dim_size(output, 0) != width) +
                  (int)((int)get_dim_size(output, 1) != d1) +
                  (int)((int)get_dim_size(output, 2) != d2) +
                  (int)((int)get_dim_size(output, 3) != d3);
  if (bad != 0) return;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int total_chunks = (width + 127) >> 7;
  const int c_end = s_i32_min(end[0], total_chunks);
  const int r_end = s_i32_min(end[1], d1);
  const int z_end = s_i32_min(end[2], d2);
  const int w_end = s_i32_min(end[3], d3);
  const int full_end = s_i32_min(c_end, width >> 7);
  const int n_full = s_i32_max(0, full_end - begin[0]);
  const int n4 = n_full >> 2;
  const int rem = n_full & 3;
  const int c_tail = begin[0] + (n4 << 2);
  const int has_part = (int)(full_end < c_end && begin[0] < c_end);
  const int has_tail = (int)(rem != 0 || has_part != 0);
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  if (!do_dual) {
    for (int w = begin[3]; w < w_end; ++w) {
      for (int z = begin[2]; z < z_end; ++z) {
        for (int r = begin[1]; r < r_end; ++r) {
          fq_row(input, output, (int5){0, r, z, w, 0}, begin[0], full_end, n4, rem, c_tail, has_part, has_tail, width,
                 m4, m2, m1);
        }
      }
    }
    return;
  }

  // Dual-plane mode requires each member to own whole rows and valid out_f8/out_f8_sc bindings.
  const int total_rows = d1 * d2 * d3;
  if (begin[0] != 0 || c_end < total_chunks ||
      (int)get_dim_size(out_f8, 0) < width ||
      (int)get_dim_size(out_f8, 1) < total_rows ||
      (int)get_dim_size(out_f8_sc, 0) < total_rows) {
    return;
  }

  const ushort128 lid16 = (ushort128)read_lane_id_2b_b();
  for (int w = begin[3]; w < w_end; ++w) {
    for (int z = begin[2]; z < z_end; ++z) {
      for (int r = begin[1]; r < r_end; ++r) {
        const int flat_r = r + (z + w * d2) * d1;
        fq_row_dual(input, output, out_f8, out_f8_sc, (int5){0, r, z, w, 0}, flat_r,
                    full_end, n4, rem, c_tail, has_part, has_tail, width, write_bf16,
                    lid16, m4, m2, m1);
      }
    }
  }
}
