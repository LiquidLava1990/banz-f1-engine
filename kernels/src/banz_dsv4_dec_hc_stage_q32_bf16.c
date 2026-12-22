// SPDX-License-Identifier: Apache-2.0
// One launch: sublayer residual + 4-stream ms + hc_pre collapse + RMSNorm + per-32 act_quant + FP8 row codes.
// Replaces hc_fused_fp8 mode 0 followed by hc_norm_q32, with the same arithmetic in the same order.
// Tensors: 0 x_streams 1 h_sub 2 hc_post 3 hc_res 4 pre 5 norm_w 6 ms 7 out_norm 8 out_q32 9 out_f8 [H,R,2] 10 h_peers
// Grid: token rows. Bit 3 of `flags` is reused (HCF pow2 scale has no meaning here): the Direct-RX flag
// sentinel keeps only the low 6 bits.
#define BANZ_HCF_NO_MAIN
#define BANZ_HCN_NO_MAIN
#define HCF_COLLAPSE_HALF(X0, X1, X2, X3, P0, P1, P2, P3) \
  ((((0.0f + (P0) * (X0)) + (P1) * (X1)) + (P2) * (X2)) + (P3) * (X3))
#include "banz_dsv4_dec_hc_fused_fp8.c"
#pragma clang fp contract(on)
#include "banz_dsv4_hc_norm_q32_bf16.c"
#pragma clang fp contract(off)

#define HCS_FLAG_OUT_Q32 (1 << 3)

void main(tensor x_streams, tensor h_sub, tensor hc_post, tensor hc_res, tensor pre, tensor norm_w,
          tensor ms_out, tensor out_norm, tensor out_q32, tensor out_f8, tensor h_peers,
          int flags, float norm_eps, int num_rows) {
  const int H     = (int)get_dim_size(x_streams, 0);
  const int R_cap = (int)get_dim_size(x_streams, 2);
  if (H <= 0 || (H & 255) != 0 || H > HCN_VLM_MAX_CHUNKS * 128) return;
  const int5 beg  = get_index_space_offset();
  const int5 end  = beg + get_index_space_size();
  const int R     = (num_rows > 0) ? s_i32_min(num_rows, R_cap) : R_cap;
  const int r_beg = s_i32_max(beg[0], 0);
  const int r_end = s_i32_min(end[0], R);
  if (r_beg >= r_end || (r_end << 2) > H) return;

  const int bcast  = (flags & HCF_FLAG_POST_BCAST) ? 1 : 0;
  const int do_ms  = (flags & HCF_FLAG_SKIP_MS) ? 0 : 1;
  const int rx_3p  = (flags & HCF_FLAG_DIRECT_RX_3P) ? 1 : 0;
  const int l_rank = (flags & HCF_FLAG_LOCAL_RANK_MASK) >> HCF_FLAG_LOCAL_RANK_SHIFT;
  const int q_flg  = 2 | 32 | ((flags & HCS_FLAG_OUT_Q32) ? 4 : 0);
  if (rx_3p && (int)get_dim_size(h_peers, 2) < 3) return;

  const int n_tiles = H >> 7;
  const int w_cache = (r_end - r_beg > 1) ? 1 : 0;
  if (w_cache) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; ++t) g_hcn_w[t] = v_bf16_ld_tnsr_b((int5){t << 7, 0, 0, 0, 0}, norm_w);
  }
  const uint64 g       = read_lane_id_4b_b() & 7u;
  const uchar256 h4    = hcf_xor_mask(g, 4u);
  const uchar256 h2    = hcf_xor_mask(g, 2u);
  const uchar256 h1    = hcf_xor_mask(g, 1u);
  const uchar256 m4    = dsv4_xor_mask(4u);
  const uchar256 m2    = dsv4_xor_mask(2u);
  const uchar256 m1    = dsv4_xor_mask(1u);
  const float64 d_vec  = (float)H;
  const float64 inv_d  = tpc_rcp_nonneg_f32(d_vec);
  const float64 inv_4h = inv_d * (float64)0.25f;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    hcf_load_row_coeffs(hc_post, hc_res, pre, r, 1, 1, bcast, 0);
    const float64 zf = (float64)0.0f;
    float128 xsq = {zf, zf}, ss0 = {zf, zf}, ss1 = {zf, zf};
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; t += 2) {
      const hcf_tile_res_t a = hcf_update_tile128(x_streams, h_sub, h_peers, t << 7, r, bcast, 0, rx_3p,
                                                  l_rank, do_ms, 1, xsq);
      const hcf_tile_res_t b = hcf_update_tile128(x_streams, h_sub, h_peers, (t + 1) << 7, r, bcast, 0, rx_3p,
                                                  l_rank, do_ms, 1, a.xsq);
      xsq            = b.xsq;
      g_hcn_y[t]     = a.collapsed;
      g_hcn_y[t + 1] = b.collapsed;
      ss0            = hcn_sq_acc(a.collapsed, ss0);
      ss1            = hcn_sq_acc(b.collapsed, ss1);
    }
    if (do_ms) {
      hcf_store_row_f32(ms_out, r, 0, hcf_reduce_sum(xsq.v1 + xsq.v2, h4, h2, h1) * inv_4h);
    }
    const float64 sumsq = hcn_all_add((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2), m4, m2, m1);
    const float64 rstd  = hcn_rstd(sumsq, d_vec, inv_d, norm_eps);
    hcn_write_f8(norm_w, out_norm, out_q32, out_f8, r, H, q_flg, rstd, 1, w_cache, r << 2, 0, m4, m2, m1);
  }
}
