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
// Tensor 0 (input):  BF16 {width, d1, d2, d3}, width % 32 == 0 (a block never crosses a row)
// Tensor 1 (output): BF16, same dims; may alias input (every element is read before it is written)
// SRF scale_fmt: 0 = ue8m0, the only scale mode computed; any other value writes nothing (the binder refuses it).
// Index space: {ceil(width / 128), d1, d2, d3}; a member owns whole 128-column chunks.

#define FQ_SW_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// The interleaved bf16 -> f32 conversion puts element 2j in v1 lane j and 2j + 1 in v2 lane j, so block b
// (elements 32b .. 32b + 31) is dual group b of both halves: a max over each 16-lane dual group of
// max(|v1|, |v2|) is the block amax. After the group swap both 8-lane groups of a dual group hold the same
// values, so the shuffles read the same data whichever group they address.
static inline float64 fq_block_amax(float128 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  a = v_f32_max_b(a, v_f32_mov_group_b(a, 0xFFFFFFFFu, FQ_SW_SWAP_GRP, 0));
  a = v_f32_max_b(a, v_f32_shuffle_b(a, m4, 0, 0));
  a = v_f32_max_b(a, v_f32_shuffle_b(a, m2, 0, 0));
  return v_f32_max_b(a, v_f32_shuffle_b(a, m1, 0, 0));
}

// 2^ceil(log2(fp32(max(amax, 1e-4) * fp32(1/448)))), from the ratio's IEEE exponent and mantissa bits.
static inline float64 fq_scale(float64 amax) {
  const float64 ratio = v_f32_max_b(amax, 1.0e-4f) * (1.0f / 448.0f);
  const uint64 bits = (uint64)ratio;
  const float64 pow2 = (float64)(bits & 0x7F800000u);
  return v_f32_sel_eq_u32_b(bits & 0x007FFFFFu, 0u, pow2, pow2 * 2.0f);
}

static inline float64 fq_dequant(float64 x, float64 s, float64 inv_s) {
  const float64 a = v_f32_min_b(v_f32_abs_b(x * inv_s), 448.0f);
  const float64 magic = v_f32_max_b((float64)((uint64)a & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r = (a + magic) - magic;
  return (float64)((uint64)(r * s) | ((uint64)x & 0x80000000u));
}

static inline bfloat128 fq_chunk(bfloat128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  const float64 s = fq_scale(fq_block_amax(x, m4, m2, m1));
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)s);
  x.v1 = fq_dequant(x.v1, s, inv_s);
  x.v2 = fq_dequant(x.v2, s, inv_s);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// The member's 128-column chunks [c_begin, c_end) of one row; a narrower tail chunk loads and stores partially.
static inline void fq_row(tensor input, tensor output, int5 at, int c_begin, int c_end, int width, uchar256 m4,
                          uchar256 m2, uchar256 m1) {
  for (int c = c_begin; c < c_end; ++c) {
    at[0] = c << 7;
    const int valid = s_i32_min(128, width - at[0]);
    if (valid == 128) {
      v_bf16_st_tnsr(at, output, fq_chunk(v_bf16_ld_tnsr_b(at, input), m4, m2, m1));
    } else {
      const bfloat128 v = v_bf16_ld_tnsr_partial_b(at, input, (char)(valid - 1), 0);
      v_bf16_st_tnsr_partial(at, output, fq_chunk(v, m4, m2, m1), (char)(valid - 1), 0);
    }
  }
}

void main(tensor input, tensor output, int scale_fmt) {
  const int width = get_dim_size(input, 0);
  const int bad = (int)(scale_fmt != 0) + (int)(width <= 0) + (int)((width & 31) != 0) +
                  (int)((int)get_dim_size(output, 0) != width) +
                  (int)(get_dim_size(output, 1) != get_dim_size(input, 1)) +
                  (int)(get_dim_size(output, 2) != get_dim_size(input, 2)) +
                  (int)(get_dim_size(output, 3) != get_dim_size(input, 3));
  if (bad != 0) return;
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int c_end = s_i32_min(end[0], (width + 127) >> 7);
  const int r_end = s_i32_min(end[1], get_dim_size(input, 1));
  const int z_end = s_i32_min(end[2], get_dim_size(input, 2));
  const int w_end = s_i32_min(end[3], get_dim_size(input, 3));
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  for (int w = begin[3]; w < w_end; ++w) {
    for (int z = begin[2]; z < z_end; ++z) {
      for (int r = begin[1]; r < r_end; ++r) {
        fq_row(input, output, (int5){0, r, z, w, 0}, begin[0], c_end, width, m4, m2, m1);
      }
    }
  }
}
