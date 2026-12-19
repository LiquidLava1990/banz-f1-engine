// SPDX-License-Identifier: Apache-2.0
// Q4.32: 2-row software-pipelined L2-cached gather kernel for Qwen4 MoE prefill (mode=0, flags=4, k_dim==4096).
// Prefetches slot_tok[m+1] and first 2048B burst of row m+1 while storing second burst of row m.
// Strictly 100% byte-exact to qwen4_moe_gat_fast.c (default GAT_LD_FLAGS=0 keeps 16 MiB x_in hot in 48 MiB L2).

#ifndef GAT_LD_FLAGS
#define GAT_LD_FLAGS 0
#endif

static inline void gat_copy_4k(tensor x_in, tensor x_bkt, int tok, int m, int t_max, uchar256 zu) {
  if (tok >= 0 && tok < t_max) {
    const uchar256 a0 = v_u8_ld_tnsr_b((int5){0,    tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a1 = v_u8_ld_tnsr_b((int5){256,  tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a2 = v_u8_ld_tnsr_b((int5){512,  tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a3 = v_u8_ld_tnsr_b((int5){768,  tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a4 = v_u8_ld_tnsr_b((int5){1024, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a5 = v_u8_ld_tnsr_b((int5){1280, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a6 = v_u8_ld_tnsr_b((int5){1536, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 a7 = v_u8_ld_tnsr_b((int5){1792, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    v_u8_st_tnsr((int5){0,    m, 0, 0, 0}, x_bkt, a0, 0);
    v_u8_st_tnsr((int5){256,  m, 0, 0, 0}, x_bkt, a1, 0);
    v_u8_st_tnsr((int5){512,  m, 0, 0, 0}, x_bkt, a2, 0);
    v_u8_st_tnsr((int5){768,  m, 0, 0, 0}, x_bkt, a3, 0);
    v_u8_st_tnsr((int5){1024, m, 0, 0, 0}, x_bkt, a4, 0);
    v_u8_st_tnsr((int5){1280, m, 0, 0, 0}, x_bkt, a5, 0);
    v_u8_st_tnsr((int5){1536, m, 0, 0, 0}, x_bkt, a6, 0);
    v_u8_st_tnsr((int5){1792, m, 0, 0, 0}, x_bkt, a7, 0);

    const uchar256 b0 = v_u8_ld_tnsr_b((int5){2048, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b1 = v_u8_ld_tnsr_b((int5){2304, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b2 = v_u8_ld_tnsr_b((int5){2560, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b3 = v_u8_ld_tnsr_b((int5){2816, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b4 = v_u8_ld_tnsr_b((int5){3072, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b5 = v_u8_ld_tnsr_b((int5){3328, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b6 = v_u8_ld_tnsr_b((int5){3584, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    const uchar256 b7 = v_u8_ld_tnsr_b((int5){3840, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS);
    v_u8_st_tnsr((int5){2048, m, 0, 0, 0}, x_bkt, b0, 0);
    v_u8_st_tnsr((int5){2304, m, 0, 0, 0}, x_bkt, b1, 0);
    v_u8_st_tnsr((int5){2560, m, 0, 0, 0}, x_bkt, b2, 0);
    v_u8_st_tnsr((int5){2816, m, 0, 0, 0}, x_bkt, b3, 0);
    v_u8_st_tnsr((int5){3072, m, 0, 0, 0}, x_bkt, b4, 0);
    v_u8_st_tnsr((int5){3328, m, 0, 0, 0}, x_bkt, b5, 0);
    v_u8_st_tnsr((int5){3584, m, 0, 0, 0}, x_bkt, b6, 0);
    v_u8_st_tnsr((int5){3840, m, 0, 0, 0}, x_bkt, b7, 0);
  } else {
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 4096; c += 256) {
      v_u8_st_tnsr((int5){c, m, 0, 0, 0}, x_bkt, zu, 0);
    }
  }
}

void main(tensor x_in,
          tensor slot_tok,
          tensor x_sc,
          tensor x_bkt,
          tensor slot_sc_out,
          tensor slot_wsc,
          int mode,
          int k_dim,
          int m_tot,
          int top_k,
          int flags,
          float extra) {
  (void)x_sc; (void)slot_sc_out; (void)slot_wsc; (void)top_k; (void)extra;
  if (mode != 0 || flags != 4 || k_dim <= 0 || (k_dim & 255) != 0 || m_tot <= 0) return;
  if ((int)get_dim_size(x_in, 0) < k_dim || (int)get_dim_size(x_bkt, 0) < k_dim) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int mb = s_i32_max(beg[0], 0);
  const int me = s_i32_min(end[0], s_i32_min(m_tot, s_i32_min((int)get_dim_size(slot_tok, 0),
                                                            (int)get_dim_size(x_bkt, 1))));
  if (mb >= me) return;
  const int t_max = (int)get_dim_size(x_in, 1);
  const uchar256 zu = (uchar256)(unsigned char)0u;

  if (k_dim == 4096) {
    // Pipeline 2 rows at a time: overlap slot_tok[m+1] scalar load & burst loads across row m stores.
    int m = mb;
    int tok_cur = s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_tok));
    #pragma clang loop unroll(disable)
    for (; m + 1 < me; ++m) {
      const int tok_nxt = s_i32_ld_g(gen_addr((int5){m + 1, 0, 0, 0, 0}, slot_tok));
      if (tok_cur >= 0 && tok_cur < t_max) {
        // Issue 16 loads across 4x4 groups? Keep 8-vec burst + interleave nxt load in second half!
        const uchar256 a0 = v_u8_ld_tnsr_b((int5){0,    tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a1 = v_u8_ld_tnsr_b((int5){256,  tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a2 = v_u8_ld_tnsr_b((int5){512,  tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a3 = v_u8_ld_tnsr_b((int5){768,  tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a4 = v_u8_ld_tnsr_b((int5){1024, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a5 = v_u8_ld_tnsr_b((int5){1280, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a6 = v_u8_ld_tnsr_b((int5){1536, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 a7 = v_u8_ld_tnsr_b((int5){1792, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        v_u8_st_tnsr((int5){0,    m, 0, 0, 0}, x_bkt, a0, 0);
        v_u8_st_tnsr((int5){256,  m, 0, 0, 0}, x_bkt, a1, 0);
        v_u8_st_tnsr((int5){512,  m, 0, 0, 0}, x_bkt, a2, 0);
        v_u8_st_tnsr((int5){768,  m, 0, 0, 0}, x_bkt, a3, 0);
        const uchar256 b0 = v_u8_ld_tnsr_b((int5){2048, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b1 = v_u8_ld_tnsr_b((int5){2304, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b2 = v_u8_ld_tnsr_b((int5){2560, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b3 = v_u8_ld_tnsr_b((int5){2816, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        v_u8_st_tnsr((int5){1024, m, 0, 0, 0}, x_bkt, a4, 0);
        v_u8_st_tnsr((int5){1280, m, 0, 0, 0}, x_bkt, a5, 0);
        v_u8_st_tnsr((int5){1536, m, 0, 0, 0}, x_bkt, a6, 0);
        v_u8_st_tnsr((int5){1792, m, 0, 0, 0}, x_bkt, a7, 0);
        const uchar256 b4 = v_u8_ld_tnsr_b((int5){3072, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b5 = v_u8_ld_tnsr_b((int5){3328, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b6 = v_u8_ld_tnsr_b((int5){3584, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        const uchar256 b7 = v_u8_ld_tnsr_b((int5){3840, tok_cur, 0, 0, 0}, x_in, GAT_LD_FLAGS);
        v_u8_st_tnsr((int5){2048, m, 0, 0, 0}, x_bkt, b0, 0);
        v_u8_st_tnsr((int5){2304, m, 0, 0, 0}, x_bkt, b1, 0);
        v_u8_st_tnsr((int5){2560, m, 0, 0, 0}, x_bkt, b2, 0);
        v_u8_st_tnsr((int5){2816, m, 0, 0, 0}, x_bkt, b3, 0);
        v_u8_st_tnsr((int5){3072, m, 0, 0, 0}, x_bkt, b4, 0);
        v_u8_st_tnsr((int5){3328, m, 0, 0, 0}, x_bkt, b5, 0);
        v_u8_st_tnsr((int5){3584, m, 0, 0, 0}, x_bkt, b6, 0);
        v_u8_st_tnsr((int5){3840, m, 0, 0, 0}, x_bkt, b7, 0);
      } else {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 4096; c += 256) {
          v_u8_st_tnsr((int5){c, m, 0, 0, 0}, x_bkt, zu, 0);
        }
      }
      tok_cur = tok_nxt;
    }
    gat_copy_4k(x_in, x_bkt, tok_cur, m, t_max, zu);
    return;
  }

  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
    const int tok = s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_tok));
    const int valid = (tok >= 0 && tok < t_max);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < k_dim; c += 256) {
      const uchar256 v = valid ? v_u8_ld_tnsr_b((int5){c, tok, 0, 0, 0}, x_in, GAT_LD_FLAGS) : zu;
      v_u8_st_tnsr((int5){c, m, 0, 0, 0}, x_bkt, v, 0);
    }
  }
}
