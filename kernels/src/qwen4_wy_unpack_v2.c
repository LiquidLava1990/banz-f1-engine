// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused single-launch WY unpack v2 (Q/K/V + a/b + conv_st + staged a_log/dt_bias/ssm_in).
// Pure VPU, zero SFU LUTs, zero spills, zero var_loops. Eliminates 3-4 extra hc_ops_bf16.o launches (~4.9 ms/4K!).

#include "../common/tpc_math_safe.h"

static inline void copy_bf16_row_fast(tensor src,
                                      int src_col0,
                                      tensor dst,
                                      int dst_col0,
                                      int dim,
                                      int row) {
  int c = 0;
  #pragma clang loop unroll(disable)
  for (; c + 511 < dim; c += 512) {
    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){src_col0 + c,       row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){src_col0 + c + 128, row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){src_col0 + c + 256, row, 0, 0, 0}, src, SW_L0CS);
    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){src_col0 + c + 384, row, 0, 0, 0}, src, SW_L0CS);
    v_bf16_st_tnsr((int5){dst_col0 + c,       row, 0, 0, 0}, dst, v0, 0);
    v_bf16_st_tnsr((int5){dst_col0 + c + 128, row, 0, 0, 0}, dst, v1, 0);
    v_bf16_st_tnsr((int5){dst_col0 + c + 256, row, 0, 0, 0}, dst, v2, 0);
    v_bf16_st_tnsr((int5){dst_col0 + c + 384, row, 0, 0, 0}, dst, v3, 0);
  }
  #pragma clang loop unroll(disable)
  for (; c + 127 < dim; c += 128) {
    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){src_col0 + c, row, 0, 0, 0}, src, SW_L0CS);
    v_bf16_st_tnsr((int5){dst_col0 + c, row, 0, 0, 0}, dst, v0, 0);
  }
  if (c < dim) {
    const char cnt = (char)(dim - c - 1);
    const bfloat128 v0 = v_bf16_ld_tnsr_partial_b((int5){src_col0 + c, row, 0, 0, 0}, src, cnt, 0);
    v_bf16_st_tnsr_partial((int5){dst_col0 + c, row, 0, 0, 0}, dst, v0, cnt, 0);
  }
}

static inline void copy_bf16_256_row(tensor src, tensor dst, int row) {
  const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0,   row, 0, 0, 0}, src, SW_L0CS);
  const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, row, 0, 0, 0}, src, SW_L0CS);
  v_bf16_st_tnsr((int5){0,   row, 0, 0, 0}, dst, v0, 0);
  v_bf16_st_tnsr((int5){128, row, 0, 0, 0}, dst, v1, 0);
}

void main(tensor qkvz,
          tensor vq,
          tensor vk,
          tensor vv,
          tensor ab_bf,
          tensor va,
          tensor vb,
          tensor conv_src,
          tensor conv_dst,
          tensor alog_src,
          tensor alog_dst,
          tensor dtb_src,
          tensor dtb_dst,
          tensor ssm_src,
          tensor ssm_dst,
          int q_dim,
          int k_dim,
          int v_dim,
          int hv,
          int conv_dim,
          int ssm_rows,
          int do_staged) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int rows = (int)get_dim_size(qkvz, 1);
  const int r_beg = s_i32_max(beg[1], 0);
  const int r_end = s_i32_min(end[1], rows);
  if (r_beg >= r_end) return;

  // [Q4.7A] Fused staged copies (eliminates 3 extra hc_ops_bf16.o launches!)
  if (do_staged != 0) {
    if (r_beg == 0) {
      copy_bf16_row_fast(alog_src, 0, alog_dst, 0, hv * 2, 0);
      copy_bf16_row_fast(dtb_src,  0, dtb_dst,  0, hv * 2, 0);
    }
    if (ssm_rows > 0) {
      const int sr_beg = (r_beg * ssm_rows) / rows;
      const int sr_end = (r_end * ssm_rows) / rows;
      #pragma clang loop unroll(disable)
      for (int sr = sr_beg; sr < sr_end; ++sr) {
        copy_bf16_256_row(ssm_src, ssm_dst, sr);
      }
    }
  }

  if (conv_dim > 0 && r_beg < 3) {
    const int cr_end = s_i32_min(r_end, 3);
    #pragma clang loop unroll(disable)
    for (int r = r_beg; r < cr_end; ++r) {
      copy_bf16_row_fast(conv_src, 0, conv_dst, 0, conv_dim, r);
    }
  }

  const int qk_dim = q_dim + k_dim;
  const int ab_fast = (hv > 0 && hv <= 64) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    copy_bf16_row_fast(qkvz, 0,      vq, 0, q_dim, r);
    copy_bf16_row_fast(qkvz, q_dim,  vk, 0, k_dim, r);
    copy_bf16_row_fast(qkvz, qk_dim, vv, 0, v_dim, r);

    if (ab_fast != 0) {
      const char cnt = (char)(hv - 1);
      const bfloat128 ra = v_bf16_ld_tnsr_partial_b((int5){0,  r, 0, 0, 0}, ab_bf, cnt, 0);
      const bfloat128 rb = v_bf16_ld_tnsr_partial_b((int5){hv, r, 0, 0, 0}, ab_bf, cnt, 0);
      const float64 fa = convert_bfloat128_to_float128(ra, SW_LINEAR).v1;
      const float64 fb = convert_bfloat128_to_float128(rb, SW_LINEAR).v1;
      if (hv == 64) {
        v_f32_st_tnsr((int5){0, r, 0, 0, 0}, va, fa, 0);
        v_f32_st_tnsr((int5){0, r, 0, 0, 0}, vb, fb, 0);
      } else {
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, va, fa, cnt, 0);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, vb, fb, cnt, 0);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < hv; c += 64) {
        const int valid = s_i32_min(64, hv - c);
        const char cnt = (char)(valid - 1);
        const bfloat128 ra = v_bf16_ld_tnsr_partial_b((int5){c,      r, 0, 0, 0}, ab_bf, cnt, 0);
        const bfloat128 rb = v_bf16_ld_tnsr_partial_b((int5){hv + c, r, 0, 0, 0}, ab_bf, cnt, 0);
        const float64 fa = convert_bfloat128_to_float128(ra, SW_LINEAR).v1;
        const float64 fb = convert_bfloat128_to_float128(rb, SW_LINEAR).v1;
        if (valid == 64) {
          v_f32_st_tnsr((int5){c, r, 0, 0, 0}, va, fa, 0);
          v_f32_st_tnsr((int5){c, r, 0, 0, 0}, vb, fb, 0);
        } else {
          v_f32_st_tnsr_partial((int5){c, r, 0, 0, 0}, va, fa, cnt, 0);
          v_f32_st_tnsr_partial((int5){c, r, 0, 0, 0}, vb, fb, cnt, 0);
        }
      }
    }
  }
}
