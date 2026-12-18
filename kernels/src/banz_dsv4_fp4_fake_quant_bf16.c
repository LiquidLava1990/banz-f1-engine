// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: FP4 E2M1 block fake quant of BF16 activations (pure VPU, 0 SFU LUTs).
//
// Bit for bit DeepSeek V4.1 1214 kernel.py fp4_act_quant(x, block, inplace=True) as P2's golden port computes it
// (dsv41cpu/quant.py fake_quant_fp4_act):
//   mode 0, block 32, UE8M0 scale (the indexer's query and keys, model.py:546 and :553):
//     amax = max(max |x| over the block, 6 * 2^-126);  s = 2^ceil(log2(fp32(amax * fp32(1/6))))
//   mode 1, block 16, E4M3 scale (the compressed KV latent, model.py:761):
//     amax = max(max |x| over the block, 6 * 2^-9);    s = e4m3_rne(fp32(amax / 6)), at most 448
//   y = bf16(e2m1_rne(clamp(x / s, -6, 6)) * s), a zero code written as +0.0 (the port signs nonzero codes only)
// No division rounds x: x / s lands on a midpoint between E2M1 magnitudes only when |x| equals midpoint * s exactly
// (|x| holds 8 significant bits and midpoint * s at most 7, so unequal values differ by 2^-8 of |x| or more), so |x|
// is compared with each midpoint * s (exact products) and ties go to the even code (up at 0.75, 1.75 and 3.5). The
// value times s has at most 6 significant bits, so the BF16 store is exact. Mode 1's amax / 6 is the IEEE quotient
// (reciprocal product plus one FMA residual step; the CPU test checks every BF16 amax), rounded onto the E4M3 grid
// as fp8_fake_quant_b32_bf16 does (quantum 2^(e - 3), subnormal 2^-9). Past 448 torch's cast gives NaN; this
// kernel saturates at 448 (activations never get there).
//
// Tensor 0 (input):  BF16 {width, d1, d2, d3}, width % 32 == 0 (a block never crosses a row)
// Tensor 1 (output): BF16, same dims; may alias input (every element is read before it is written)
// SRF mode: 0 or 1 as above; any other value writes nothing (the binder refuses it).
// Index space: {ceil(width / 128), d1, d2, d3}; a member owns whole 128-column chunks.

#define F4_DUALS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define F4_SW_SWAP (SW_GROUP0_EN | SW_GROUP1_EN | F4_DUALS)
#define F4_SW_TO_G0 (SW_GROUP0_EN | F4_DUALS)
#define F4_SW_TO_G1 (SW_GROUP1_EN | F4_DUALS)

// Max over the 8 lanes of each group. Both groups of a dual group hold the same values whenever this runs, so the
// shuffles read the same data whichever group they address (as in fp8_fake_quant_b32_bf16).
static inline float64 f4_max8(float64 a, uchar256 m4, uchar256 m2, uchar256 m1) {
  a = v_f32_max_b(a, v_f32_shuffle_b(a, m4, 0, 0));
  a = v_f32_max_b(a, v_f32_shuffle_b(a, m2, 0, 0));
  return v_f32_max_b(a, v_f32_shuffle_b(a, m1, 0, 0));
}

// The block amax in every lane. The interleaved bf16 to f32 conversion puts element 2j in v1 lane j and 2j + 1 in
// v2 lane j, so a 32 element block is a dual group of max(|v1|, |v2|) and a 16 element block one 8 lane group.
// Mode 1 copies group 0 over group 1 (then group 1 over group 0), reduces each, and gives each group its own.
static inline float64 f4_block_amax(float128 x, int mode, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  if (mode == 0) return f4_max8(v_f32_max_b(a, v_f32_mov_group_b(a, 0xFFFFFFFFu, F4_SW_SWAP, 0)), m4, m2, m1);
  const float64 g0 = f4_max8(v_f32_mov_group_b(a, 0xFFFFFFFFu, F4_SW_TO_G1, a), m4, m2, m1);
  const float64 g1 = f4_max8(v_f32_mov_group_b(a, 0xFFFFFFFFu, F4_SW_TO_G0, a), m4, m2, m1);
  return v_f32_mov_group_b(g1, 0xFFFFFFFFu, F4_SW_TO_G1, g0);
}

// Mode 0: 2^ceil(log2(fp32(max(amax, 6 * 2^-126) * fp32(1/6)))) from the ratio's exponent and mantissa bits.
static inline float64 f4_scale_e8m0(float64 amax) {
  const float64 ratio = v_f32_max_b(amax, 0x1.8p-124f) * (1.0f / 6.0f);
  const uint64 bits = (uint64)ratio;
  const float64 pow2 = (float64)(bits & 0x7F800000u);
  return v_f32_sel_eq_u32_b(bits & 0x007FFFFFu, 0u, pow2, pow2 * 2.0f);
}

// Mode 1: fp32(max(amax, 6 * 2^-9) / 6) as the IEEE quotient, at most 448, rounded half to even onto the E4M3 grid.
static inline float64 f4_scale_e4m3(float64 amax) {
  const float64 a = v_f32_max_b(amax, 0x1.8p-7f);
  const float64 neg6 = -6.0f, inv6 = 1.0f / 6.0f;
  const float64 q0 = a * inv6;
  const float64 q = v_f32_min_b(v_f32_mac_b(v_f32_mac_b(q0, neg6, a, 0), inv6, q0, 0), 448.0f);
  const float64 magic = v_f32_max_b((float64)((uint64)q & 0x7F800000u) * 1572864.0f, 24576.0f);
  return (q + magic) - magic;
}

// |x| onto the E2M1 grid times s (0.5 steps up to 2, then 3, 4 and 6), x's sign on a nonzero result.
static inline float64 f4_dequant(float64 x, float64 s) {
  const float64 a = v_f32_abs_b(x), zero = 0.0f;
  float64 m = v_f32_sel_grt_f32_b(a, s * 0.25f, 0.5f, zero);
  m = m + v_f32_sel_geq_f32_b(a, s * 0.75f, 0.5f, zero);
  m = m + v_f32_sel_grt_f32_b(a, s * 1.25f, 0.5f, zero);
  m = m + v_f32_sel_geq_f32_b(a, s * 1.75f, 0.5f, zero);
  m = m + v_f32_sel_grt_f32_b(a, s * 2.5f, 1.0f, zero);
  m = m + v_f32_sel_geq_f32_b(a, s * 3.5f, 1.0f, zero);
  m = m + v_f32_sel_grt_f32_b(a, s * 5.0f, 2.0f, zero);
  const float64 y = (float64)((uint64)(m * s) | ((uint64)x & 0x80000000u));
  return v_f32_sel_grt_f32_b(m, zero, y, zero);
}

static inline bfloat128 f4_chunk(bfloat128 v, int mode, uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  const float64 amax = f4_block_amax(x, mode, m4, m2, m1);
  float64 s;
  if (mode == 0) {
    s = f4_scale_e8m0(amax);
  } else {
    s = f4_scale_e4m3(amax);
  }
  x.v1 = f4_dequant(x.v1, s);
  x.v2 = f4_dequant(x.v2, s);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// The member's 128-column chunks [c_begin, c_end) of one row; a narrower tail chunk loads and stores partially.
static inline void f4_row(tensor input, tensor output, int5 at, int c_begin, int c_end, int width, int mode,
                          uchar256 m4, uchar256 m2, uchar256 m1) {
  for (int c = c_begin; c < c_end; ++c) {
    at[0] = c << 7;
    const int valid = s_i32_min(128, width - at[0]);
    if (valid == 128) {
      v_bf16_st_tnsr(at, output, f4_chunk(v_bf16_ld_tnsr_b(at, input), mode, m4, m2, m1));
    } else {
      const bfloat128 v = v_bf16_ld_tnsr_partial_b(at, input, (char)(valid - 1), 0);
      v_bf16_st_tnsr_partial(at, output, f4_chunk(v, mode, m4, m2, m1), (char)(valid - 1), 0);
    }
  }
}

void main(tensor input, tensor output, int mode) {
  const int width = get_dim_size(input, 0);
  const int bad = (int)(mode != 0 && mode != 1) + (int)(width <= 0) + (int)((width & 31) != 0) +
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
        f4_row(input, output, (int5){0, r, z, w, 0}, begin[0], c_end, width, mode, m4, m2, m1);
      }
    }
  }
}
