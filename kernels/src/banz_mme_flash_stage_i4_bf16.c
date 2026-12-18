// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: fast paged INT4 -> BF16 SRAM stage for the tiled prefill attention
// (`kernels/src/banz_mme_flash_stage_i4_bf16.c`).
//
// Same 8 tensors, 13 SRFs and output bits as mode 1 (stage_kv) of `banz_mme_prefill_flash_bf16.c` for the one shape the
// long prompt path uses: D = 512, paged, swizzled INT4, BF16 out. Four tokens run side by side with no per token branch.
// Any other request returns without writing, so the dispatcher must route only matching plans here.

#define ST_FLAG_FP8          (1 << 0)
#define ST_FLAG_SWZ          (1 << 1)
#define ST_FLAG_KV_INT4      (1 << 3)
#define ST_FLAG_KV_PAGED     (1 << 4)
#define ST_FLAG_FLAT_SCALES  (1 << 5)
#define ST_D                 512
#define ST_DIM(T, D)         ((int)get_dim_size((T), (D)))

static inline bf16 st_scale(tensor sc, int si, int sl, int kh, int pb, int flat) {
  const float f = s_f32_ld_g(gen_addr(flat ? (int5){sl * 2 + si, kh, pb, 0, 0} : (int5){si, sl, kh, pb, 0}, sc));
  return s_convert_f32_to_bf16(f, SW_RHNE);
}

static inline bfloat256 st_unpack(tensor src, int col, int sl, int kh, int pb) {
  const uchar256 u = v_u8_ld_tnsr_b((int5){col, sl, kh, pb, 0}, src, SW_UNPACK | SW_UNPCK_4_TO_8);
  return v_convert_i8_to_bf16_all_b(((char256)(u << (unsigned char)4u)) >> (char)4, 0);
}

static inline void st_store(tensor dst, int col, int r, bfloat256 v, bf16 s) {
  v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, dst, v_bf16_mul_b(v.v1, s));
  v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, dst, v_bf16_mul_b(v.v2, s));
}

// Rows [r, r_to) are all outside the prompt or on a missing block: exact zeros.
static inline void st_zero(tensor dst, int r, int r_to) {
  const bfloat128 z = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (; r < r_to; ++r) {
    v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, dst, z);
    v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, dst, z);
    v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, dst, z);
    v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, dst, z);
  }
}

// Rows [r, r_to) come from one physical block, starting at block slot `sl`.
static inline void st_copy(tensor src, tensor sc, tensor dst, int r, int r_to, int sl, int kh, int pb, int flat) {
  #pragma clang loop unroll(disable)
  for (; r + 4 <= r_to; r += 4, sl += 4) {
    const bf16 a0 = st_scale(sc, 0, sl, kh, pb, flat);
    const bf16 b0 = st_scale(sc, 0, sl + 1, kh, pb, flat);
    const bf16 c0 = st_scale(sc, 0, sl + 2, kh, pb, flat);
    const bf16 d0 = st_scale(sc, 0, sl + 3, kh, pb, flat);
    const bf16 a1 = st_scale(sc, 1, sl, kh, pb, flat);
    const bf16 b1 = st_scale(sc, 1, sl + 1, kh, pb, flat);
    const bf16 c1 = st_scale(sc, 1, sl + 2, kh, pb, flat);
    const bf16 d1 = st_scale(sc, 1, sl + 3, kh, pb, flat);
    const bfloat256 va0 = st_unpack(src, 0, sl, kh, pb);
    const bfloat256 va1 = st_unpack(src, 128, sl, kh, pb);
    const bfloat256 vb0 = st_unpack(src, 0, sl + 1, kh, pb);
    const bfloat256 vb1 = st_unpack(src, 128, sl + 1, kh, pb);
    const bfloat256 vc0 = st_unpack(src, 0, sl + 2, kh, pb);
    const bfloat256 vc1 = st_unpack(src, 128, sl + 2, kh, pb);
    const bfloat256 vd0 = st_unpack(src, 0, sl + 3, kh, pb);
    const bfloat256 vd1 = st_unpack(src, 128, sl + 3, kh, pb);
    st_store(dst, 0, r, va0, a0);
    st_store(dst, 256, r, va1, a1);
    st_store(dst, 0, r + 1, vb0, b0);
    st_store(dst, 256, r + 1, vb1, b1);
    st_store(dst, 0, r + 2, vc0, c0);
    st_store(dst, 256, r + 2, vc1, c1);
    st_store(dst, 0, r + 3, vd0, d0);
    st_store(dst, 256, r + 3, vd1, d1);
  }
  #pragma clang loop unroll(disable)
  for (; r < r_to; ++r, ++sl) {
    const bf16 s0 = st_scale(sc, 0, sl, kh, pb, flat);
    const bf16 s1 = st_scale(sc, 1, sl, kh, pb, flat);
    st_store(dst, 0, r, st_unpack(src, 0, sl, kh, pb), s0);
    st_store(dst, 256, r, st_unpack(src, 128, sl, kh, pb), s1);
  }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int flags, float scale_log2e,
          int tile_len, int q_per_kv, int q_start, int k_start,
          int t_q, int t_kv, int q_offset, int kv_h, int window_size,
          float softcap) {
  (void)t2; (void)t5; (void)t6; (void)t7; (void)scale_log2e; (void)q_per_kv; (void)q_start; (void)t_q;
  (void)q_offset; (void)window_size; (void)softcap;
  const int need = ST_FLAG_SWZ | ST_FLAG_KV_INT4 | ST_FLAG_KV_PAGED;
  const int flat     = (flags & ST_FLAG_FLAT_SCALES) ? 1 : 0;
  const int blk_toks = ST_DIM(t0, 1);
  const int num_blks = ST_DIM(t0, 3);
  const int max_blks = ST_DIM(t4, 0);
  int bad = (int)(mode != 1) + (int)((flags & need) != need) + (int)((flags & ST_FLAG_FP8) != 0);
  bad += (int)(ST_DIM(t1, 0) != ST_D) + (int)(ST_DIM(t0, 0) < (ST_D >> 1)) + (int)(tile_len <= 0);
  bad += (int)(ST_DIM(t1, 1) < tile_len) + (int)(kv_h < 0) + (int)(kv_h >= ST_DIM(t0, 2)) + (int)(k_start < 0);
  bad += (int)(blk_toks <= 0) + (int)((blk_toks & (blk_toks - 1)) != 0) + (int)(num_blks <= 0) + (int)(max_blks <= 0);
  bad += flat ? ((int)(ST_DIM(t3, 0) < 2 * blk_toks) + (int)(ST_DIM(t3, 1) <= kv_h) + (int)(ST_DIM(t3, 2) < num_blks))
              : ((int)(ST_DIM(t3, 0) < 2) + (int)(ST_DIM(t3, 1) < blk_toks) + (int)(ST_DIM(t3, 2) <= kv_h) +
                 (int)(ST_DIM(t3, 3) < num_blks));
  if (bad != 0) return;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int r_en   = s_i32_min(end[0], tile_len);
  const int r_tok  = s_i32_min(r_en, t_kv - k_start); // first row past the prompt
  const int sh     = (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB);

  int r = s_i32_max(begin[0], 0);
  #pragma clang loop unroll(disable)
  while (r < r_tok) {
    const int tok  = k_start + r;
    const int lb   = tok >> sh;
    const int sl   = tok & (blk_toks - 1);
    const int r_to = s_i32_min(r_tok, r + (blk_toks - sl));
    const int pb   = (lb < max_blks) ? s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4)) : -1;
    if (pb >= 0 && pb < num_blks) st_copy(t0, t3, t1, r, r_to, sl, kv_h, pb, flat);
    else                          st_zero(t1, r, r_to);
    r = r_to;
  }
  if (r < r_en) st_zero(t1, r, r_en);
}
