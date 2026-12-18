// SPDX-License-Identifier: Apache-2.0
// Shared TPC recurrence body for Gated Delta Net (GDN, scalar per-head gate)
// and Kimi Delta Attention (KDA, per-K-channel decay + optional safe-gate lower_bound).
// Included by gdn_recurrent.c and kda_recurrent.c.
#include "gdn_recurrent_common.h"

static inline float64 gdn_extract_v4_from_dg(float64 v_dg, uchar256 m_v0123, uchar256 m_v4567,
                                             int j) {
  const int sw_swap = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  float64 src = (j >= 8) ? v_f32_mov_group_b(v_dg, 0xffffffff, sw_swap, 0) : v_dg;
  uchar256 m = ((j & 4) != 0) ? m_v4567 : m_v0123;
  return v_f32_shuffle_b(src, m, 0, 0);
}

static inline float64 gdn_select_dg(float64 v_half, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v_half, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v_half, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v_half, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v_half, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

#if defined(GDN_IS_KDA) && GDN_IS_KDA
// Rolled 2-half KDA decay evaluation sharing one pure-VPU exp(-|z|) and one rcp(base + e)
// across the safe-gate sigmoid (lower_bound < 0) and softplus (lower_bound >= 0) branches.
// Bit-identical to calling tpc_sigmoid_f32_safe / tpc_softplus_f32_safe while keeping
// kda_recurrent.o .text well below Gaudi 2's 64 KiB I-cache limit.
static inline float128 kda_compute_decay_pair(
    float64 a0, float64 a1, float64 dtb0, float64 dtb1,
    int fuse_gating, float exp_a_s, float lower_bound) {
  float64 decay0 = 0.0f, decay1 = 0.0f;
  const int is_safe_gate = (lower_bound < 0.0f) ? 1 : 0;
  const float rcp_base = (is_safe_gate != 0) ? 1.0f : 2.0f;
  #pragma clang loop unroll(disable)
  for (int kh = 0; kh < 2; ++kh) {
    float64 a_h = (kh == 0) ? a0 : a1;
    float64 g_h = a_h;
    if (fuse_gating != 0) {
      float64 x_h = a_h + ((kh == 0) ? dtb0 : dtb1);
      float64 z = (is_safe_gate != 0) ? ((float64)exp_a_s * x_h) : x_h;
      uint64 zabs = (uint64)z & 0x7fffffffu;
      float64 az = (float64)zabs;
      float64 e = tpc_exp_f32_safe(-az);
      float64 inv = tpc_rcp_nonneg_f32(rcp_base + e);
      if (is_safe_gate != 0) {
        float64 sig = v_f32_sel_geq_f32_b(z, 0.0f, inv, e * inv);
        sig = v_f32_sel_grt_u32_b(zabs, 0x7f800000u, z, sig);
        g_h = (float64)lower_bound * sig;
      } else {
        float64 s = e * inv;
        float64 s2 = s * s;
        float64 poly = (1.0f / 11.0f);
        poly = v_f32_mac_b(poly, s2, 1.0f / 9.0f, 0);
        poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
        poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
        poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
        poly = v_f32_mac_b(poly, s2, 1.0f, 0);
        float64 sp_small = v_f32_max_b(z, 0.0f) + 2.0f * s * poly;
        float64 sp = v_f32_sel_grt_f32_b(z, 20.0f, z, sp_small);
        g_h = (float64)(-exp_a_s) * sp;
      }
    }
    float64 d_h = tpc_exp_f32_safe(g_h);
    if (kh == 0) decay0 = d_h;
    else decay1 = d_h;
  }
  return (float128){decay0, decay1};
}
#endif

// Rolled L2 normalization for (q, k) pair to emit only one pure-VPU tpc_rsqrt_f32_safe per path.
#define GDN_L2_NORM_QK(q0, q1, k0, k1, q_scale) do { \
  _Pragma("clang loop unroll(disable)") \
  for (int _w = 0; _w < 2; ++_w) { \
    float64 _v0 = (_w == 0) ? (q0) : (k0); \
    float64 _v1 = (_w == 0) ? (q1) : (k1); \
    float _sc = (_w == 0) ? (q_scale) : 1.0f; \
    float64 _ss = v_f32_reduce_add(_v0 * _v0 + _v1 * _v1); \
    float64 _mul = tpc_rsqrt_f32_safe(_ss + 1e-6f) * _sc; \
    if (_w == 0) { \
      (q0) = _v0 * _mul; \
      (q1) = _v1 * _mul; \
    } else { \
      (k0) = _v0 * _mul; \
      (k1) = _v1 * _mul; \
    } \
  } \
} while (0)

static inline float64 gdn_decode_half64_k128(
    tensor ssm_in, tensor ssm_out, int v_half_base, int hv, int slot, int has_init,
    float64 q0, float64 q1, float64 k0, float64 k1, float64 decay0, float64 decay1,
    float64 beta_v, float64 v_half) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 mod4 = lid & 3u;
  const uint64 lane_div4 = lid >> 2;
  const uint64 g8 = lid & 7u;
  const uint64 dg_id = (lid >> 4) & 3u;
  const uchar256 m_xor4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_v0123 = (uchar256)((128u + dg_id) * 0x01010101u);
  const uchar256 m_v4567 = (uchar256)((128u + (dg_id + 4u)) * 0x01010101u);

  float64 out_half = 0.0f;
  #pragma clang loop unroll(disable)
  for (int dg = 0; dg < 4; ++dg) {
    float64 v_dg = gdn_select_dg(v_half, dg);
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 16; j += 4) {
      float64 v4 = gdn_extract_v4_from_dg(v_dg, m_v0123, m_v4567, j);
      const int row_base = v_half_base + (dg << 4) + j;
      float64 o4 = tpc_gdn_decode_step4_k128(
          ssm_in, ssm_out, row_base, hv, slot, has_init,
          q0, q1, k0, k1, decay0, decay1, beta_v, v4, m_xor4, m_xor2, m_xor1);
      float64 o4_lin = tpc_gdn_pack4_mod4(o4, mod4);
      const unsigned grp_idx = (unsigned)((dg << 2) + (j >> 2));
      out_half = v_f32_sel_eq_u32_b(lane_div4, grp_idx, o4_lin, out_half);
    }
  }
  return out_half;
}

static inline void gdn_recurrent_kernel_body(
    tensor q, tensor k, tensor v, tensor a_or_g, tensor b_or_beta,
    tensor A_log, tensor dt_bias, tensor query_start_loc, tensor cache_indices,
    tensor has_initial_state, tensor ssm_in, tensor ssm_out, tensor out,
    tensor cow_slot_table,
    int batch_size, int fuse_gating, int pad_slot_id, float q_scale, int b_stride,
    float lower_bound, int cow_mode) {
  (void)lower_bound;
  const int K = get_dim_size(q, 0);
  const int H = get_dim_size(q, 1);
  const int V = get_dim_size(v, 0);
  const int HV = get_dim_size(v, 1);
  const int num_slots = get_dim_size(ssm_in, 3);
  const int num_out_slots = get_dim_size(ssm_out, 3);
  if (K <= 0 || K > 128 || V <= 0 || H <= 0 || HV <= 0 || (HV % H) != 0 || b_stride <= 0) {
    return;
  }
  const int gqa_ratio = HV / H;
  const int cow_max_k = (cow_mode != 0) ? get_dim_size(cow_slot_table, 0) : 0;
  const int cow_max_b = (cow_mode != 0) ? get_dim_size(cow_slot_table, 1) : 0;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  // Guard against host grid dim2 > b_stride causing two TPCs to double-update the same batch row.
  const int bw_end = s_i32_min(end[2], b_stride);

  for (int b_w = begin[2]; b_w < bw_end; ++b_w) {
    for (int b_idx = b_w; b_idx < batch_size; b_idx += b_stride) {
      const int start = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, query_start_loc));
      const int seq_end = s_i32_ld_g(gen_addr((int5){b_idx + 1, 0, 0, 0, 0}, query_start_loc));
      if (seq_end < 0) break;
      const int slot = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_indices));
      const int has_init = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, has_initial_state));
      const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;
      if (!valid_slot && start >= seq_end) continue;

      for (int hv = begin[1]; hv < end[1]; ++hv) {
        if (hv >= HV) continue;
        const int h_qk = hv / gqa_ratio;
#if defined(GDN_IS_KDA) && GDN_IS_KDA
        const float exp_a_s =
            (fuse_gating != 0)
                ? tpc_scalar_exp_f32_safe(s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log)))
                : 0.0f;
        float64 dtb0 = (float64)0.0f, dtb1 = (float64)0.0f;
        if (fuse_gating != 0) {
          if (K == 128) {
            dtb0 = v_f32_ld_tnsr_b((int5){0, hv, 0, 0, 0}, dt_bias);
            dtb1 = v_f32_ld_tnsr_b((int5){64, hv, 0, 0, 0}, dt_bias);
          } else {
            const int c0 = s_i32_min(64, K) - 1;
            dtb0 = (c0 == 63) ? v_f32_ld_tnsr_b((int5){0, hv, 0, 0, 0}, dt_bias)
                              : v_f32_ld_tnsr_partial_b((int5){0, hv, 0, 0, 0}, dt_bias, (char)c0, 0);
            if (K > 64) {
              const int c1 = K - 64 - 1;
              dtb1 = (c1 == 63) ? v_f32_ld_tnsr_b((int5){64, hv, 0, 0, 0}, dt_bias)
                                : v_f32_ld_tnsr_partial_b((int5){64, hv, 0, 0, 0}, dt_bias, (char)c1, 0);
            }
          }
        }
#else
        const float dtb_s =
            (fuse_gating != 0) ? s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, dt_bias)) : 0.0f;
        const float neg_exp_a_s =
            (fuse_gating != 0)
                ? -tpc_scalar_exp_f32_safe(s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log)))
                : 0.0f;
#endif

        for (int vb = begin[0]; vb < end[0]; ++vb) {
          const int v0 = vb << 7;
          const int v_cnt = s_i32_min(128, V - v0);
          if (v_cnt <= 0) continue;

          if (!valid_slot) {
            bfloat128 bz = (bfloat128)0.0bf;
            const char out_cnt = (char)(v_cnt - 1);
            #pragma clang loop unroll(disable)
            for (int t = start; t < seq_end; ++t) {
              v_bf16_st_tnsr_partial((int5){v0, hv, t, 0, 0}, out, bz, out_cnt, 0);
            }
            continue;
          }

          if (start >= seq_end) {
            if (has_init == 0 && (cow_mode == 0 || cow_mode == 2) && slot < num_out_slots) {
              float64 z = 0.0f;
              #pragma clang loop unroll(disable)
              for (int vr = 0; vr < v_cnt; ++vr) {
                store_state_row_128(ssm_out, v0 + vr, hv, slot, K, z, z);
              }
            }
            continue;
          }

          // Fast T==1 decode path (K==128, v_cnt==128, non-CoW): compute q/k/gating + load v ONCE,
          // stream 4 rows at a time, write 1 aligned 256B cache line to out.
          if (cow_mode == 0 && seq_end - start == 1 && K == 128 && v_cnt == 128 &&
              slot < num_out_slots) {
            const int t = start;
            float128 fq = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, q), SW_LINEAR);
            float128 fk = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, k), SW_LINEAR);
            float64 q0 = fq.v1, q1 = fq.v2;
            float64 k0 = fk.v1, k1 = fk.v2;

            GDN_L2_NORM_QK(q0, q1, k0, k1, q_scale);

#if defined(GDN_IS_KDA) && GDN_IS_KDA
            float128 fa = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, a_or_g), SW_LINEAR);
            float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
            float64 beta_v = (fuse_gating != 0) ? tpc_sigmoid_f32_safe(bb_v) : bb_v;
            float128 dec = kda_compute_decay_pair(
                fa.v1, fa.v2, dtb0, dtb1, fuse_gating, exp_a_s, lower_bound);
            float64 decay0 = dec.v1;
            float64 decay1 = dec.v2;
#else
            float64 ag_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, a_or_g));
            float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
            float64 gv = (fuse_gating != 0)
                             ? ((float64)neg_exp_a_s *
                                tpc_softplus_f32_safe(ag_v + dtb_s, 1.0f, 20.0f))
                             : ag_v;
            float64 beta_v = (fuse_gating != 0) ? tpc_sigmoid_f32_safe(bb_v) : bb_v;
            float64 decay0 = tpc_exp_f32_safe(gv);
            float64 decay1 = decay0;
#endif

            float128 fv = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v0, hv, t, 0, 0}, v), SW_LINEAR);

            float64 out_lo = 0.0f, out_hi = 0.0f;
            #pragma clang loop unroll(disable)
            for (int vh = 0; vh < 2; ++vh) {
              float64 v_half = (vh == 0) ? fv.v1 : fv.v2;
              float64 res = gdn_decode_half64_k128(
                  ssm_in, ssm_out, v0 + (vh << 6), hv, slot, has_init,
                  q0, q1, k0, k1, decay0, decay1, beta_v, v_half);
              if (vh == 0) out_lo = res;
              else out_hi = res;
            }

            bfloat128 obf = convert_float128_to_bfloat128(
                (float128){out_lo, out_hi}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr((int5){v0, hv, t, 0, 0}, out, obf);
            continue;
          }

          // General path (multi-token T > 1, or K < 128, or partial v_cnt < 128):
          const uint64 lid = read_lane_id_4b_b();
          const int64 lane = (int64)lid;
          const uint64 mod4 = lid & 3u;
          const uint64 g8 = lid & 7u;
          const uint64 dg_id = (lid >> 4) & 3u;
          const uchar256 m_xor4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
          const uchar256 m_xor2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
          const uchar256 m_xor1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
          const uchar256 m_v0123 = (uchar256)((128u + dg_id) * 0x01010101u);

          #pragma clang loop unroll(disable)
          for (int vr = 0; vr < v_cnt; vr += 4) {
            const int rem = s_i32_min(4, v_cnt - vr);
            float64 h0a = 0.0f, h0b = 0.0f, h1a = 0.0f, h1b = 0.0f;
            float64 h2a = 0.0f, h2b = 0.0f, h3a = 0.0f, h3b = 0.0f;
            if (has_init != 0) {
              #pragma clang loop unroll(disable)
              for (int ri = 0; ri < rem; ++ri) {
                float128 r = load_state_row_128(ssm_in, v0 + vr + ri, hv, slot, K);
                if (ri == 0) { h0a = r.v1; h0b = r.v2; }
                else if (ri == 1) { h1a = r.v1; h1b = r.v2; }
                else if (ri == 2) { h2a = r.v1; h2b = r.v2; }
                else { h3a = r.v1; h3b = r.v2; }
              }
            }

            #pragma clang loop unroll(disable)
            for (int t = start; t < seq_end; ++t) {
              bfloat128 bq = (K == 128)
                                 ? v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, q)
                                 : v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, q, (char)(K - 1), 0);
              float128 fq = convert_bfloat128_to_float128(bq, SW_LINEAR);
              float64 q0 = (K < 64) ? v_f32_sel_less_i32_b(lane, K, fq.v1, 0.0f) : fq.v1;
              float64 q1 = (K == 128) ? fq.v2
                           : ((K > 64) ? v_f32_sel_less_i32_b(lane, K - 64, fq.v2, 0.0f) : (float64)0.0f);

              bfloat128 bk = (K == 128)
                                 ? v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, k)
                                 : v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, k, (char)(K - 1), 0);
              float128 fk = convert_bfloat128_to_float128(bk, SW_LINEAR);
              float64 k0 = (K < 64) ? v_f32_sel_less_i32_b(lane, K, fk.v1, 0.0f) : fk.v1;
              float64 k1 = (K == 128) ? fk.v2
                           : ((K > 64) ? v_f32_sel_less_i32_b(lane, K - 64, fk.v2, 0.0f) : (float64)0.0f);

              GDN_L2_NORM_QK(q0, q1, k0, k1, q_scale);

#if defined(GDN_IS_KDA) && GDN_IS_KDA
              bfloat128 ba = (K == 128)
                                 ? v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, a_or_g)
                                 : v_bf16_ld_tnsr_partial_b((int5){0, hv, t, 0, 0}, a_or_g, (char)(K - 1), 0);
              float128 fa = convert_bfloat128_to_float128(ba, SW_LINEAR);
              float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
              float64 beta_v = (fuse_gating != 0) ? tpc_sigmoid_f32_safe(bb_v) : bb_v;
              float128 dec = kda_compute_decay_pair(
                  fa.v1, fa.v2, dtb0, dtb1, fuse_gating, exp_a_s, lower_bound);
              float64 decay0 = dec.v1;
              float64 decay1 = dec.v2;
#else
              float64 ag_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, a_or_g));
              float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
              float64 gv = (fuse_gating != 0)
                               ? ((float64)neg_exp_a_s *
                                  tpc_softplus_f32_safe(ag_v + dtb_s, 1.0f, 20.0f))
                               : ag_v;
              float64 beta_v = (fuse_gating != 0) ? tpc_sigmoid_f32_safe(bb_v) : bb_v;
              float64 decay0 = tpc_exp_f32_safe(gv);
              float64 decay1 = decay0;
#endif

              if (rem == 4) {
                h0a *= decay0; h0b *= decay1;
                h1a *= decay0; h1b *= decay1;
                h2a *= decay0; h2b *= decay1;
                h3a *= decay0; h3b *= decay1;
                float64 p4 = tpc_gdn_reduce4_f32(
                    v_f32_mac_b(h0b, k1, h0a * k0, 0),
                    v_f32_mac_b(h1b, k1, h1a * k0, 0),
                    v_f32_mac_b(h2b, k1, h2a * k0, 0),
                    v_f32_mac_b(h3b, k1, h3a * k0, 0),
                    m_xor4, m_xor2, m_xor1);
                float64 v_raw = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_partial_b((int5){v0 + vr, hv, t, 0, 0}, v, 3, 0), SW_LINEAR).v1;
                float64 v_dg = v_f32_mov_dual_group_all_b(
                    v_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                float64 v4 = v_f32_shuffle_b(v_dg, m_v0123, 0, 0);
                float64 d4 = (v4 - p4) * beta_v;
                float64 d0 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                float64 d1 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                float64 d2 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                float64 d3 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
                h0a = v_f32_mac_b(k0, d0, h0a, 0); h0b = v_f32_mac_b(k1, d0, h0b, 0);
                h1a = v_f32_mac_b(k0, d1, h1a, 0); h1b = v_f32_mac_b(k1, d1, h1b, 0);
                h2a = v_f32_mac_b(k0, d2, h2a, 0); h2b = v_f32_mac_b(k1, d2, h2b, 0);
                h3a = v_f32_mac_b(k0, d3, h3a, 0); h3b = v_f32_mac_b(k1, d3, h3b, 0);
                float64 o4 = tpc_gdn_reduce4_f32(
                    v_f32_mac_b(h0b, q1, h0a * q0, 0),
                    v_f32_mac_b(h1b, q1, h1a * q0, 0),
                    v_f32_mac_b(h2b, q1, h2a * q0, 0),
                    v_f32_mac_b(h3b, q1, h3a * q0, 0),
                    m_xor4, m_xor2, m_xor1);
                float64 out_v = tpc_gdn_pack4_mod4(o4, mod4);
                bfloat128 obf = convert_float128_to_bfloat128(
                    (float128){out_v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
                v_bf16_st_tnsr_partial((int5){v0 + vr, hv, t, 0, 0}, out, obf, 3, 0);
              } else {
                float64 out_v = 0.0f;
                #pragma clang loop unroll(disable)
                for (int ri = 0; ri < rem; ++ri) {
                  float64 ha = (ri == 0) ? h0a : ((ri == 1) ? h1a : h2a);
                  float64 hb = (ri == 0) ? h0b : ((ri == 1) ? h1b : h2b);
                  ha *= decay0;
                  hb *= decay1;
                  float64 pr = v_f32_reduce_add(ha * k0 + hb * k1);
                  float vr_s = s_bf16_ld_g(gen_addr((int5){v0 + vr + ri, hv, t, 0, 0}, v));
                  float64 dl = ((float64)vr_s - pr) * beta_v;
                  ha = v_f32_mac_b(k0, dl, ha, 0);
                  hb = v_f32_mac_b(k1, dl, hb, 0);
                  out_v = v_f32_sel_eq_i32_b(lane, ri, v_f32_reduce_add(ha * q0 + hb * q1), out_v);
                  if (ri == 0) { h0a = ha; h0b = hb; }
                  else if (ri == 1) { h1a = ha; h1b = hb; }
                  else { h2a = ha; h2b = hb; }
                }
                bfloat128 obf = convert_float128_to_bfloat128(
                    (float128){out_v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
                v_bf16_st_tnsr_partial((int5){v0 + vr, hv, t, 0, 0}, out, obf, (char)(rem - 1), 0);
              }
              // Unified per-position CoW state save + canonical final state write
              // (single rolled store_state_row_128 site to keep .text strictly < 64 KiB):
              //   cow_mode == 0: write final canonical `slot` only.
              //   cow_mode == 1: write per-draft-pos CoW slots ONLY (preserve canonical slot).
              //   cow_mode == 2: write per-draft-pos CoW slots AND final canonical `slot`.
              const int write_canon =
                  ((cow_mode == 0 || cow_mode == 2) && (t + 1 == seq_end) && slot < num_out_slots)
                      ? 1
                      : 0;
              if (cow_mode != 0 || write_canon != 0) {
                int cow_slot = -1;
                if (cow_mode != 0) {
                  const int t_rel = t - start;
                  if (t_rel < cow_max_k && b_idx < cow_max_b) {
                    const int ps =
                        s_i32_ld_g(gen_addr((int5){t_rel, b_idx, 0, 0, 0}, cow_slot_table));
                    if (ps >= 0 && ps != pad_slot_id && ps < num_out_slots) {
                      cow_slot = ps;
                    }
                  }
                }
                #pragma clang loop unroll(disable)
                for (int sp = 0; sp < 2; ++sp) {
                  const int dst_slot = (sp == 0) ? cow_slot : ((write_canon != 0) ? slot : -1);
                  if (dst_slot < 0) continue;
                  #pragma clang loop unroll(disable)
                  for (int ri = 0; ri < rem; ++ri) {
                    float64 sa = (ri == 0) ? h0a : ((ri == 1) ? h1a : ((ri == 2) ? h2a : h3a));
                    float64 sb = (ri == 0) ? h0b : ((ri == 1) ? h1b : ((ri == 2) ? h2b : h3b));
                    store_state_row_128(ssm_out, v0 + vr + ri, hv, dst_slot, K, sa, sb);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
