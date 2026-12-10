// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Fused GLM-5.3-Flash Turbo TPC-C Kernel (BF16/FP32/INT4).
//
// Five LUT-free, full-64KiB-VLM (`meta4 == 0x00`, `.text << 60 KiB`) modes:
//   mode 0 = kda_vlm_fast:           VLM-hoisted 16-token chunked KDA recurrence (K=128, V=128,
//                                    safe-gate lower_bound < 0, cow_mode in {0, 1}, v_splits == 1).
//                                    Eliminates 32x redundant exp/rsqrt/sigmoid/rcp recompute and
//                                    32x 8-byte partial output stores per token in gdn_recurrent_body.h.
//   mode 1 = route_sort_u32:         Single-core O(R + E) SLM counting sort of MoE routes
//                                    (R <= 4096, E <= 512) for zero-host-sync `flags=0x20` reuse.
//   mode 2 = mla_transpose_bf16:     Single-launch 3D BF16 transpose [D, d1, d2] -> [D, d2, d1].
//   mode 3 = kv_quant_scatter_bf16:  Single-launch paged scattered split-halves INT4 KV quant
//                                    (D=512, exact match to banz_int4_kv_quant_bf16.c).
//   mode 4 = kda_onorm_sigmul_bf16:  Single-step FP32 RMSNorm(128, eps) * sigmoid(g2), rounded
//                                    once to BF16 RHNE (eliminates 34 bars).
//
// Hygiene guarantees:
//   - ZERO SFU LUT usage (`lookup_* == 0`, `calc_fp_special == 0`)
//   - `.tpc_metadata[4] == 0x00` (`small_vlm == 0`, 64 KiB VLM unlocked)
//   - `.rodata == 0`, `.text < 60 KiB`
//   - ZERO `SW_L0CS` on stores, ZERO `SW_LANE_*` swizzles
//   - Explicit `0` element-offset on all `*_partial` tensor intrinsics
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I/repo/kernels/src -I/repo/kernels/common \
//       -c glm53_mhc_kda_fused_bf16.c -o glm53_mhc_kda_fused_bf16.o

#include "../common/tpc_math_safe.h"

#define G53_KDA_CHUNK 16
#define G53_MAX_EXPERTS 512
#define G53_SW_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                   \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Static VLM staging for mode 0 (11 * 16 * 256 B = 45,056 B = 44 KiB; small_vlm=0 mandatory, 0 spills!)
static float64 g_vlm_q0[G53_KDA_CHUNK];
static float64 g_vlm_q1[G53_KDA_CHUNK];
static float64 g_vlm_k0[G53_KDA_CHUNK];
static float64 g_vlm_k1[G53_KDA_CHUNK];
static float64 g_vlm_d0[G53_KDA_CHUNK];
static float64 g_vlm_d1[G53_KDA_CHUNK];
static float64 g_vlm_v0[G53_KDA_CHUNK];
static float64 g_vlm_v1[G53_KDA_CHUNK];
static float64 g_vlm_o0[G53_KDA_CHUNK];
static float64 g_vlm_o1[G53_KDA_CHUNK];
static float64 g_vlm_bet[G53_KDA_CHUNK];

// Static SLM staging for mode 0 (cow) and mode 1 (counting sort) (2,120 B static arrays)
static int   g_slm_cow[G53_KDA_CHUNK];
static int   g_slm_cnt[G53_MAX_EXPERTS + 2];

static inline float64 g53_reduce_add_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, G53_SW_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 g53_reduce_max_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, G53_SW_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline float64 g53_reduce4_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                      uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  float64 p01 = a01 + b01;

  float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 q = u + w;

  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, G53_SW_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m4, 0, 0);
  q = q + v_f32_shuffle_b(q, m2, 0, 0);
  q = q + v_f32_shuffle_b(q, m1, 0, 0);
  return q;
}

static inline float64 g53_pack4_mod4(float64 o4, uint64 mod4) {
  float64 b0 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  float64 b1 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 b2 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  float64 b3 = v_f32_mov_dual_group_all_b(o4, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  float64 e = v_f32_sel_eq_u32_b(mod4, 0u, b0, b2);
  float64 o = v_f32_sel_eq_u32_b(mod4, 1u, b1, b3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, e, o);
}

static inline float64 g53_select_dg(float64 v_half, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v_half, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v_half, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v_half, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v_half, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 g53_extract_v4(float64 v_half, int dg, int j,
                                     uchar256 m_v0123, uchar256 m_v4567) {
  float64 v_dg = g53_select_dg(v_half, dg);
  float64 src = (j >= 8) ? v_f32_mov_group_b(v_dg, 0xFFFFFFFFu, G53_SW_SWAP_GRP, 0) : v_dg;
  uchar256 m = ((j & 4) != 0) ? m_v4567 : m_v0123;
  return v_f32_shuffle_b(src, m, 0, 0);
}

static inline ushort128 g53_quant_tile_swz(const bfloat128 b0, const bfloat128 b1,
                                           uchar256 m4, uchar256 m2, uchar256 m1,
                                           float inv_7, tensor out_scales, int5 cs) {
  const bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1));
  const float128 fm = convert_bfloat128_to_float128(bmax, SW_LINEAR);
  const float64 amax_v = g53_reduce_max_f32(v_f32_max_b(fm.v1, fm.v2), m4, m2, m1);

  const float64 raw_sc = amax_v * inv_7;
  const bfloat128 sc_bf = convert_float128_to_bfloat128((float128){raw_sc, raw_sc}, SW_RHNE);
  const float64 scale_bf = v_convert_bf16_to_f32_all_b(sc_bf).v1;
  const float64 scale_v = v_f32_sel_grt_f32_b(scale_bf, 0.0f, scale_bf, 1.0f);
  v_f32_st_tnsr_partial(cs, out_scales, scale_v, 0, 0);
  const float64 inv_scale_v =
      v_f32_sel_grt_f32_b(scale_bf, 0.0f, tpc_rcp_nonneg_f32(scale_v), 0.0f);

  const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);

  const int64 q0 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q1 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f0.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q2 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v1 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;
  const int64 q3 = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b(f1.v2 * inv_scale_v, SW_RHNE), -7), 7) & 0x0F;

  const short128 s_lo = convert_int128_to_short128((int128){q0, q1}, SW_LINEAR);
  const short128 s_hi = convert_int128_to_short128((int128){q2, q3}, SW_LINEAR);
  return ((ushort128)s_lo & (unsigned short)0x000Fu) |
         (((ushort128)s_hi & (unsigned short)0x000Fu) << (unsigned short)4);
}

static inline void run_kda_vlm_fast(
    tensor q, tensor k, tensor v, tensor a_g, tensor b_beta,
    tensor A_log, tensor dt_bias, tensor qsl, tensor cache_idx,
    tensor has_init_t, tensor ssm_in, tensor ssm_out, tensor out,
    tensor cow_tbl,
    int batch_size, int b_stride, int cow_mode, int v_splits,
    float q_scale, float lower_bound) {
  const int K = (int)get_dim_size(q, 0);
  const int H = (int)get_dim_size(q, 1);
  const int q_t = (int)get_dim_size(q, 2);
  const int V = (int)get_dim_size(v, 0);
  const int HV = (int)get_dim_size(v, 1);
  const int beta_hv = (int)get_dim_size(b_beta, 0);
  const int beta_t = (int)get_dim_size(b_beta, 1);
  const int alog_hv = (int)get_dim_size(A_log, 0);
  const int num_slots = (int)get_dim_size(ssm_in, 3);
  const int num_out_slots = (int)get_dim_size(ssm_out, 3);
  if (K != 128 || V != 128 || H <= 0 || HV <= 0 || (HV % H) != 0 || b_stride <= 0) return;
  if (alog_hv < HV || beta_hv < HV || q_t <= 0 || beta_t <= 0) return;
  if (cow_mode != 0 && cow_mode != 1) return;
  if (v_splits != 1) return;
  const int gqa_ratio = HV / H;
  const int cow_max_k = (cow_mode != 0) ? (int)get_dim_size(cow_tbl, 0) : 0;
  const int cow_max_b = (cow_mode != 0) ? (int)get_dim_size(cow_tbl, 1) : 0;
  const int qsl_sz = (int)get_dim_size(qsl, 0);
  const int ci_sz = (int)get_dim_size(cache_idx, 0);
  const int hi_sz = (int)get_dim_size(has_init_t, 0);

  const uint64 lid = read_lane_id_4b_b();
  const uint64 mod4 = lid & 3u;
  const uint64 lane_div4 = lid >> 2;
  const uint64 g8 = lid & 7u;
  const uint64 dg_id = (lid >> 4) & 3u;
  const uchar256 m4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_v0123 = (uchar256)((128u + dg_id) * 0x01010101u);
  const uchar256 m_v4567 = (uchar256)((128u + (dg_id + 4u)) * 0x01010101u);

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  if (begin[0] != 0) return;
  const int bw_end = s_i32_min(end[2], b_stride);
  const int hv_end = s_i32_min(end[1], HV);

  #pragma clang loop unroll(disable)
  for (int b_w = begin[2]; b_w < bw_end; ++b_w) {
    #pragma clang loop unroll(disable)
    for (int b_idx = b_w; b_idx < batch_size; b_idx += b_stride) {
      if (b_idx + 1 >= qsl_sz || b_idx >= ci_sz || b_idx >= hi_sz) continue;
      const int start = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, qsl));
      const int seq_end = s_i32_ld_g(gen_addr((int5){b_idx + 1, 0, 0, 0, 0}, qsl));
      if (start < 0 || seq_end <= start || seq_end > q_t || seq_end > beta_t) continue;
      const int seq_len = seq_end - start;
      if (cow_mode == 1 && (seq_len > G53_KDA_CHUNK || seq_len > cow_max_k)) continue;
      const int slot = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_idx));
      if (slot < 0 || slot >= num_slots) continue;
      if (cow_mode == 0 && slot >= num_out_slots) continue;
      const int init0 = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, has_init_t));

      #pragma clang loop unroll(disable)
      for (int hv = begin[1]; hv < hv_end; ++hv) {
        const int h_qk = hv / gqa_ratio;
        const float exp_a_s = tpc_scalar_exp_f32_safe(
            s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log)));
        const float64 dtb0 = v_f32_ld_tnsr_b((int5){0, hv, 0, 0, 0}, dt_bias);
        const float64 dtb1 = v_f32_ld_tnsr_b((int5){64, hv, 0, 0, 0}, dt_bias);

        // Process sequence in chunks of up to 16 tokens; hoist q/k/decay/beta/v ONCE per chunk!
        #pragma clang loop unroll(disable)
        for (int c0 = start; c0 < seq_end; c0 += G53_KDA_CHUNK) {
          const int c_len = s_i32_min(G53_KDA_CHUNK, seq_end - c0);
          const int chunk_has_init = (c0 > start) ? 1 : init0;

          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            const int t = c0 + ci;
            float128 fq = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, q), SW_LINEAR);
            float128 fk = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, k), SW_LINEAR);
            float64 q0 = fq.v1, q1 = fq.v2, k0 = fk.v1, k1 = fk.v2;
            #pragma clang loop unroll(disable)
            for (int w = 0; w < 2; ++w) {
              float64 x0 = (w == 0) ? q0 : k0;
              float64 x1 = (w == 0) ? q1 : k1;
              float sc = (w == 0) ? q_scale : 1.0f;
              float64 ss = g53_reduce_add_f32(x0 * x0 + x1 * x1, m4, m2, m1);
              float64 mul = tpc_rsqrt_f32_safe(ss + 1e-6f) * sc;
              if (w == 0) { q0 = x0 * mul; q1 = x1 * mul; }
              else        { k0 = x0 * mul; k1 = x1 * mul; }
            }
            g_vlm_q0[ci] = q0;
            g_vlm_q1[ci] = q1;
            g_vlm_k0[ci] = k0;
            g_vlm_k1[ci] = k1;

            float128 fa = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, a_g), SW_LINEAR);
            #pragma clang loop unroll(disable)
            for (int kh = 0; kh < 2; ++kh) {
              float64 xh = ((kh == 0) ? fa.v1 : fa.v2) + ((kh == 0) ? dtb0 : dtb1);
              float64 z = (float64)exp_a_s * xh;
              uint64 zabs = (uint64)z & 0x7FFFFFFFu;
              float64 e = tpc_exp_f32_safe(-(float64)zabs);
              float64 inv = tpc_rcp_nonneg_f32(1.0f + e);
              float64 sig = v_f32_sel_geq_f32_b(z, 0.0f, inv, e * inv);
              sig = v_f32_sel_grt_u32_b(zabs, 0x7F800000u, z, sig);
              float64 dh = tpc_exp_f32_safe((float64)lower_bound * sig);
              if (kh == 0) g_vlm_d0[ci] = dh;
              else         g_vlm_d1[ci] = dh;
            }

            float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_beta));
            g_vlm_bet[ci] = tpc_sigmoid_f32_safe(bb_v);

            float128 fv = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, v), SW_LINEAR);
            g_vlm_v0[ci] = fv.v1;
            g_vlm_v1[ci] = fv.v2;
            g_vlm_o0[ci] = (float64)0.0f;
            g_vlm_o1[ci] = (float64)0.0f;

            int cs = -1;
            if (cow_mode != 0) {
              const int t_rel = t - start;
              if (t_rel < cow_max_k && b_idx < cow_max_b) {
                const int ps = s_i32_ld_g(gen_addr((int5){t_rel, b_idx, 0, 0, 0}, cow_tbl));
                if (ps >= 0 && ps < num_out_slots) cs = ps;
              }
            }
            g_slm_cow[ci] = cs;
          }

          // Stream state rows (4 rows at a time in registers across ALL c_len tokens!)
          // Note: v_splits == 1 enforced above (eliminates partial 128B store race).
          #pragma clang loop unroll(disable)
          for (int vh = 0; vh < 2; ++vh) {
            const int v_half_base = vh << 6;
            #pragma clang loop unroll(disable)
            for (int dg = 0; dg < 4; ++dg) {
              #pragma clang loop unroll(disable)
              for (int j = 0; j < 16; j += 4) {
                const int rbase = v_half_base + (dg << 4) + j;
                const unsigned grp_idx = (unsigned)((dg << 2) + (j >> 2));
                float64 h0a = 0.0f, h0b = 0.0f, h1a = 0.0f, h1b = 0.0f;
                float64 h2a = 0.0f, h2b = 0.0f, h3a = 0.0f, h3b = 0.0f;
                if (chunk_has_init != 0) {
                  // Chunk 2+ reloads recurrent state from ssm_out (correct even if ssm_in != ssm_out).
                  if (c0 > start) {
                    h0a = v_f32_ld_tnsr_b((int5){0,  rbase + 0, hv, slot, 0}, ssm_out);
                    h0b = v_f32_ld_tnsr_b((int5){64, rbase + 0, hv, slot, 0}, ssm_out);
                    h1a = v_f32_ld_tnsr_b((int5){0,  rbase + 1, hv, slot, 0}, ssm_out);
                    h1b = v_f32_ld_tnsr_b((int5){64, rbase + 1, hv, slot, 0}, ssm_out);
                    h2a = v_f32_ld_tnsr_b((int5){0,  rbase + 2, hv, slot, 0}, ssm_out);
                    h2b = v_f32_ld_tnsr_b((int5){64, rbase + 2, hv, slot, 0}, ssm_out);
                    h3a = v_f32_ld_tnsr_b((int5){0,  rbase + 3, hv, slot, 0}, ssm_out);
                    h3b = v_f32_ld_tnsr_b((int5){64, rbase + 3, hv, slot, 0}, ssm_out);
                  } else {
                    h0a = v_f32_ld_tnsr_b((int5){0,  rbase + 0, hv, slot, 0}, ssm_in);
                    h0b = v_f32_ld_tnsr_b((int5){64, rbase + 0, hv, slot, 0}, ssm_in);
                    h1a = v_f32_ld_tnsr_b((int5){0,  rbase + 1, hv, slot, 0}, ssm_in);
                    h1b = v_f32_ld_tnsr_b((int5){64, rbase + 1, hv, slot, 0}, ssm_in);
                    h2a = v_f32_ld_tnsr_b((int5){0,  rbase + 2, hv, slot, 0}, ssm_in);
                    h2b = v_f32_ld_tnsr_b((int5){64, rbase + 2, hv, slot, 0}, ssm_in);
                    h3a = v_f32_ld_tnsr_b((int5){0,  rbase + 3, hv, slot, 0}, ssm_in);
                    h3b = v_f32_ld_tnsr_b((int5){64, rbase + 3, hv, slot, 0}, ssm_in);
                  }
                }

                #pragma clang loop unroll(disable)
                for (int ci = 0; ci < c_len; ++ci) {
                  const float64 d0 = g_vlm_d0[ci];
                  const float64 d1 = g_vlm_d1[ci];
                  const float64 k0 = g_vlm_k0[ci];
                  const float64 k1 = g_vlm_k1[ci];
                  const float64 q0 = g_vlm_q0[ci];
                  const float64 q1 = g_vlm_q1[ci];
                  const float64 bv = g_vlm_bet[ci];

                  h0a *= d0; h0b *= d1;
                  h1a *= d0; h1b *= d1;
                  h2a *= d0; h2b *= d1;
                  h3a *= d0; h3b *= d1;

                  const float64 p4 = g53_reduce4_f32(
                      v_f32_mac_b(h0b, k1, h0a * k0, 0),
                      v_f32_mac_b(h1b, k1, h1a * k0, 0),
                      v_f32_mac_b(h2b, k1, h2a * k0, 0),
                      v_f32_mac_b(h3b, k1, h3a * k0, 0), m4, m2, m1);

                  const float64 v_half = (vh == 0) ? g_vlm_v0[ci] : g_vlm_v1[ci];
                  const float64 v4 = g53_extract_v4(v_half, dg, j, m_v0123, m_v4567);
                  const float64 d4 = (v4 - p4) * bv;
                  const float64 dd0 = v_f32_mov_dual_group_all_b(d4, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                  const float64 dd1 = v_f32_mov_dual_group_all_b(d4, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                  const float64 dd2 = v_f32_mov_dual_group_all_b(d4, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                  const float64 dd3 = v_f32_mov_dual_group_all_b(d4, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

                  h0a = v_f32_mac_b(k0, dd0, h0a, 0); h0b = v_f32_mac_b(k1, dd0, h0b, 0);
                  h1a = v_f32_mac_b(k0, dd1, h1a, 0); h1b = v_f32_mac_b(k1, dd1, h1b, 0);
                  h2a = v_f32_mac_b(k0, dd2, h2a, 0); h2b = v_f32_mac_b(k1, dd2, h2b, 0);
                  h3a = v_f32_mac_b(k0, dd3, h3a, 0); h3b = v_f32_mac_b(k1, dd3, h3b, 0);

                  const float64 o4 = g53_reduce4_f32(
                      v_f32_mac_b(h0b, q1, h0a * q0, 0),
                      v_f32_mac_b(h1b, q1, h1a * q0, 0),
                      v_f32_mac_b(h2b, q1, h2a * q0, 0),
                      v_f32_mac_b(h3b, q1, h3a * q0, 0), m4, m2, m1);
                  const float64 o4_lin = g53_pack4_mod4(o4, mod4);
                  if (vh == 0) {
                    g_vlm_o0[ci] = v_f32_sel_eq_u32_b(lane_div4, grp_idx, o4_lin, g_vlm_o0[ci]);
                  } else {
                    g_vlm_o1[ci] = v_f32_sel_eq_u32_b(lane_div4, grp_idx, o4_lin, g_vlm_o1[ci]);
                  }

                  if (cow_mode != 0) {
                    const int dst_s = g_slm_cow[ci];
                    if (dst_s >= 0) {
                      v_f32_st_tnsr((int5){0,  rbase + 0, hv, dst_s, 0}, ssm_out, h0a);
                      v_f32_st_tnsr((int5){64, rbase + 0, hv, dst_s, 0}, ssm_out, h0b);
                      v_f32_st_tnsr((int5){0,  rbase + 1, hv, dst_s, 0}, ssm_out, h1a);
                      v_f32_st_tnsr((int5){64, rbase + 1, hv, dst_s, 0}, ssm_out, h1b);
                      v_f32_st_tnsr((int5){0,  rbase + 2, hv, dst_s, 0}, ssm_out, h2a);
                      v_f32_st_tnsr((int5){64, rbase + 2, hv, dst_s, 0}, ssm_out, h2b);
                      v_f32_st_tnsr((int5){0,  rbase + 3, hv, dst_s, 0}, ssm_out, h3a);
                      v_f32_st_tnsr((int5){64, rbase + 3, hv, dst_s, 0}, ssm_out, h3b);
                    }
                  }
                }

                // Write canonical state once per chunk when cow_mode == 0 (cow_mode in {0, 1}).
                if (cow_mode == 0 && slot < num_out_slots) {
                  v_f32_st_tnsr((int5){0,  rbase + 0, hv, slot, 0}, ssm_out, h0a);
                  v_f32_st_tnsr((int5){64, rbase + 0, hv, slot, 0}, ssm_out, h0b);
                  v_f32_st_tnsr((int5){0,  rbase + 1, hv, slot, 0}, ssm_out, h1a);
                  v_f32_st_tnsr((int5){64, rbase + 1, hv, slot, 0}, ssm_out, h1b);
                  v_f32_st_tnsr((int5){0,  rbase + 2, hv, slot, 0}, ssm_out, h2a);
                  v_f32_st_tnsr((int5){64, rbase + 2, hv, slot, 0}, ssm_out, h2b);
                  v_f32_st_tnsr((int5){0,  rbase + 3, hv, slot, 0}, ssm_out, h3a);
                  v_f32_st_tnsr((int5){64, rbase + 3, hv, slot, 0}, ssm_out, h3b);
                }
              }
            }
          }

          // Store full aligned 256B BF16 output ONCE per token (v_splits == 1).
          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            const int t = c0 + ci;
            bfloat128 obf = convert_float128_to_bfloat128(
                (float128){g_vlm_o0[ci], g_vlm_o1[ci]}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr((int5){0, hv, t, 0, 0}, out, obf);
          }
        }
      }
    }
  }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          tensor t8, tensor t9, tensor t10, tensor t11,
          tensor t12, tensor t13,
          int mode, int p0, int p1, int p2,
          float f0, float f1, int p3, int p4) {
  (void)p4;
  if (mode == 0) {
    // VLM-hoisted multi-token KDA recurrence (p0=batch, p1=b_stride, p2=cow_mode, p3=v_splits, f0=q_scale, f1=lower_bound)
    run_kda_vlm_fast(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13,
                     p0, p1, p2, p3, f0, f1);
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  if (mode == 1) {
    // Stable O(R + E) counting sort of MoE routes on 1 TPC core:
    // t0=in_exp[R] I32, t1=in_w[R] F32, t2=out_exp[R] I32, t3=out_tok[R] I32, t4=out_w[R] F32
    // p0=R, p1=E (<=512), p2=top_k (>0)
    if (begin[0] != 0 || begin[1] != 0 || begin[2] != 0) return;
    const int R = p0;
    const int E = p1;
    const int top_k = p2;
    if (R <= 0 || E <= 0 || E > G53_MAX_EXPERTS || top_k <= 0) return;
    if ((int)get_dim_size(t0, 0) < R || (int)get_dim_size(t1, 0) < R ||
        (int)get_dim_size(t2, 0) < R || (int)get_dim_size(t3, 0) < R || (int)get_dim_size(t4, 0) < R) return;

    #pragma clang loop unroll(disable)
    for (int e = 0; e <= E; ++e) {
      g_slm_cnt[e] = 0;
    }
    #pragma clang loop unroll(disable)
    for (int r = 0; r < R; ++r) {
      const int ex = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t0));
      const int bk = (ex >= 0 && ex < E) ? ex : E;
      g_slm_cnt[bk] = g_slm_cnt[bk] + 1;
    }
    int acc = 0;
    #pragma clang loop unroll(disable)
    for (int e = 0; e <= E; ++e) {
      const int c = g_slm_cnt[e];
      g_slm_cnt[e] = acc;
      acc += c;
    }
    #pragma clang loop unroll(disable)
    for (int r = 0; r < R; ++r) {
      const int ex = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t0));
      const float wt = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t1));
      const int bk = (ex >= 0 && ex < E) ? ex : E;
      const int dst = g_slm_cnt[bk];
      g_slm_cnt[bk] = dst + 1;
      const int tok = (top_k == 8) ? (r >> 3) : (r / top_k);
      s_i32_st_g(gen_addr((int5){dst, 0, 0, 0, 0}, t2), ex);
      s_i32_st_g(gen_addr((int5){dst, 0, 0, 0, 0}, t3), tok);
      s_f32_st_g(gen_addr((int5){dst, 0, 0, 0, 0}, t4), wt);
    }
    return;
  }

  if (mode == 2) {
    // Single-launch 3D BF16 transpose: t0 [D, d1, d2] -> t1 [D, d2, d1] (D multiple of 128)
    // p0=D, p1=d1, p2=d2; grid={d1, d2, 1}
    const int D = p0, d1 = p1, d2 = p2;
    if (D <= 0 || (D & 127) != 0 || d1 <= 0 || d2 <= 0) return;
    if ((int)get_dim_size(t0, 0) < D || (int)get_dim_size(t0, 1) < d1 || (int)get_dim_size(t0, 2) < d2) return;
    if ((int)get_dim_size(t1, 0) < D || (int)get_dim_size(t1, 1) < d2 || (int)get_dim_size(t1, 2) < d1) return;
    const int i_end = s_i32_min(end[0], d1);
    const int j_end = s_i32_min(end[1], d2);
    #pragma clang loop unroll(disable)
    for (int j = begin[1]; j < j_end; ++j) {
      #pragma clang loop unroll(disable)
      for (int i = begin[0]; i < i_end; ++i) {
        #pragma clang loop unroll(disable)
        for (int col = 0; col < D; col += 128) {
          const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, i, j, 0, 0}, t0);
          v_bf16_st_tnsr((int5){col, j, i, 0, 0}, t1, v);
        }
      }
    }
    return;
  }

  if (mode == 3) {
    // Single-launch paged scattered split-halves INT4 KV quant (D=512, 2 tiles of 256):
    // t0=in_bf16[512, T], t1=dst_slots[T] I32, t2=out_packed[256, total_slots] U8,
    // t3=out_scales[2, total_slots] F32; p0=T, p1=total_slots; grid={T, 1, 1}
    const int T = p0;
    const int total_slots = p1;
    if (T <= 0 || total_slots <= 0) return;
    if ((int)get_dim_size(t0, 0) < 512 || (int)get_dim_size(t0, 1) < T || (int)get_dim_size(t1, 0) < T) return;
    if ((int)get_dim_size(t2, 0) < 256 || (int)get_dim_size(t2, 1) < total_slots ||
        (int)get_dim_size(t3, 0) < 2   || (int)get_dim_size(t3, 1) < total_slots) return;
    const uint64 g8 = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
    const float inv_7 = 1.0f / 7.0f;
    const int r_end = s_i32_min(end[0], T);
    #pragma clang loop unroll(disable)
    for (int r = begin[0]; r < r_end; ++r) {
      const int sl = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t1));
      if (sl < 0 || sl >= total_slots) continue;
      const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t0);
      const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, t0);
      const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0);
      const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, t0);
      const ushort128 p_lo = g53_quant_tile_swz(b0, b1, m4, m2, m1, inv_7, t3, (int5){0, sl, 0, 0, 0});
      const ushort128 p_hi = g53_quant_tile_swz(b2, b3, m4, m2, m1, inv_7, t3, (int5){1, sl, 0, 0, 0});
      const uchar256 packed = convert_ushort256_to_uchar256((ushort256){p_lo, p_hi}, SW_LINEAR);
      v_u8_st_tnsr((int5){0, sl, 0, 0, 0}, t2, packed);
    }
    return;
  }

  if (mode == 4) {
    // Fused KDA gated o_norm: out[128, r] = bf16((o * rsqrt(mean(o^2) + eps) * gamma) * sigmoid(g2))
    // Single-step FP32 rounded once to BF16 RHNE (matches GLM53_EXACT_MATH_CONTRACT.md:255,310).
    // t0=o[128, rows], t1=gamma[128], t2=g2[128, rows], t3=out[128, rows] (may alias t0)
    // p0=rows, f0=eps; grid={rows, 1, 1}
    const int rows = p0;
    const float eps = f0;
    if (rows <= 0 || !(eps > 0.0f)) return;
    if ((int)get_dim_size(t0, 0) < 128 || (int)get_dim_size(t1, 0) < 128 ||
        (int)get_dim_size(t2, 0) < 128 || (int)get_dim_size(t3, 0) < 128 ||
        (int)get_dim_size(t0, 1) < rows || (int)get_dim_size(t2, 1) < rows ||
        (int)get_dim_size(t3, 1) < rows) return;
    const uint64 g8 = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
    const float128 gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t1));
    const int r_end = s_i32_min(end[0], rows);
    const float inv128 = 1.0f / 128.0f;
    #pragma clang loop unroll(disable)
    for (int r = begin[0]; r < r_end; ++r) {
      const int5 pos = {0, r, 0, 0, 0};
      const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, t0));
      const float64 ss = g53_reduce_add_f32(xf.v1 * xf.v1 + xf.v2 * xf.v2, m4, m2, m1);
      const float64 inv = tpc_rsqrt_f32_safe(ss * inv128 + eps);
      const float64 n0 = xf.v1 * inv * gf.v1;
      const float64 n1 = xf.v2 * inv * gf.v2;
      const float128 g2f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, t2));
      const float64 y0 = n0 * tpc_sigmoid_f32_safe(g2f.v1);
      const float64 y1 = n1 * tpc_sigmoid_f32_safe(g2f.v2);
      v_bf16_st_tnsr(pos, t3, convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE));
    }
    return;
  }
}
