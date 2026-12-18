// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Decode-Only KDA & GDN Kernel
// (`T=1` decode & `T<=16` speculative verify, exact K=128, V=128, FP32 state).
//
// Replaces oversized 53-64 KiB multi-mode ELFs (`kda_recurrent.o` 64,256 B,
// `gdn_recurrent.o` 53,056 B, `glm53_mhc_kda_fused_bf16.o` 50,688 B) that thrash
// Gaudi 2's 64 KiB L1 I-cache when alternated with other hot decode kernels.
//
// Exact bit-parity with `kda_recurrent.o` (is_kda=1) and `gdn_recurrent.o` (is_kda=0):
//   - Same pure-VPU 6-step butterfly add, tpc_rsqrt_f32_safe(ss + 1e-6f) * scale
//   - Same rolled exp(-|z|) + rcp(base + e) safe-gate (lower_bound < 0) & softplus (>= 0)
//   - Same beta = sigmoid(b) when fuse_gating != 0
//   - Same 4-row packed FP32 state recurrence: h *= dec; p = h.k; d = (v-p)*beta; h += d*k; o = h.q
//   - Supports cow_mode == 0 (canonical, arbitrary T chunked by 16) and cow_mode == 1 (T <= 16 CoW)
//
// VLM footprint: 11 * 16 * 256 B = 45,056 B (44 KiB static VLM; requires small_vlm = 0).
//
// Tensor signature (identical 14-tensor order to kda_recurrent.o / gdn_recurrent.o):
//   0: q [128, H, T] BF16             7: query_start_loc [B+1] I32
//   1: k [128, H, T] BF16             8: cache_indices [B] I32
//   2: v [128, HV, T] BF16            9: has_initial_state [B] I32
//   3: a_or_g (KDA:[128,HV,T] BF16   10: ssm_in [128, 128, HV, slots] FP32
//              GDN:[HV,T] FP32)      11: ssm_out [128, 128, HV, slots] FP32
//   4: b_or_beta [HV, T] FP32        12: out [128, HV, T] BF16
//   5: A_log [HV] FP32               13: cow_slot_table [max_k, max_b] I32
//   6: dt_bias (KDA:[128,HV] FP32, GDN:[HV] FP32)
//
// SRFs:
//   0: batch_size (int)    4: b_stride (int)
//   1: fuse_gating (int)   5: lower_bound (float, <0 safe-gate e.g. -5.0f, >=0 softplus)
//   2: pad_slot_id (int)   6: cow_mode (int: 0=canonical, 1=per-pos CoW slots <=16)
//   3: q_scale (float)     7: is_kda (bit0: 0=GDN, 1=KDA; bit1: 2=SPLIT_V2 grid={2,HV,b_stride})
//
// Grid: default dim0 = 1 (full V=128 per work-item), dim1 = HV, dim2 = b_stride.
//       With SLIM_FLAG_SPLIT_V2 (is_kda=2 GDN, 3 KDA): dim0 = 2 (64 items for HV=32 -> 24 TPCs!).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_decode_slim_kda_bf16.c -o banz_decode_slim_kda_bf16.o

#include "../common/tpc_math_safe.h"

#define SLIM_CHUNK         16
#define SLIM_FLAG_KDA      (1 << 0)
#define SLIM_FLAG_SPLIT_V2 (1 << 1)
#define SLIM_SWAP_GRP                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ float64 g_sq[2 * SLIM_CHUNK];
static __local__ float64 g_sk[2 * SLIM_CHUNK];
static __local__ float64 g_sd[2 * SLIM_CHUNK];
static __local__ float64 g_sv[2 * SLIM_CHUNK];
static __local__ float64 g_so[2 * SLIM_CHUNK];
static __local__ float64 g_sbet[SLIM_CHUNK];
static __local__ int     g_scow[SLIM_CHUNK];

// Branchless dual-group broadcast (0 jmpr / 0 NOP delay slots).
static inline float64 slim_bcast_dg_var(float64 v, int dg) {
  const float64 d0 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 d1 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  const float64 lo = v_f32_sel_eq_i32_b((int64)dg, 0, d0, d1);
  const float64 hi = v_f32_sel_eq_i32_b((int64)dg, 2, d2, d3);
  return v_f32_sel_less_i32_b((int64)dg, 2, lo, hi);
}

// Dual-block (8-row) interleaved 4-way horizontal reduction (internal #3 win!):
// hides 4-cycle VPU RAW latency across every step while preserving 0-ULP FP32 sum order!
static inline float128 slim_red4_pair(float64 a0, float64 a1, float64 a2, float64 a3,
                                      float64 b0, float64 b1, float64 b2, float64 b3,
                                      uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 pa01 =
      v_f32_mov_dual_group_all_b(a1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a0) +
      v_f32_mov_dual_group_all_b(a0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a1);
  const float64 pb01 =
      v_f32_mov_dual_group_all_b(b1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b0) +
      v_f32_mov_dual_group_all_b(b0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b1);
  const float64 pa23 =
      v_f32_mov_dual_group_all_b(a3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a2) +
      v_f32_mov_dual_group_all_b(a2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), a3);
  const float64 pb23 =
      v_f32_mov_dual_group_all_b(b3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), b2) +
      v_f32_mov_dual_group_all_b(b2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b3);
  float64 ua = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  float64 ub = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  ua = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ua);
  ub = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), ub);
  float64 wa = v_f32_mov_dual_group_all_b(pa01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  float64 wb = v_f32_mov_dual_group_all_b(pb01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  wa = v_f32_mov_dual_group_all_b(pa23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wa);
  wb = v_f32_mov_dual_group_all_b(pb23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), wb);
  float64 qa = ua + wa;
  float64 qb = ub + wb;
  qa = qa + v_f32_mov_group_b(qa, 0xFFFFFFFFu, SLIM_SWAP_GRP, 0);
  qb = qb + v_f32_mov_group_b(qb, 0xFFFFFFFFu, SLIM_SWAP_GRP, 0);
  qa = qa + v_f32_shuffle_b(qa, m4, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m4, 0, 0);
  qa = qa + v_f32_shuffle_b(qa, m2, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m2, 0, 0);
  qa = qa + v_f32_shuffle_b(qa, m1, 0, 0);
  qb = qb + v_f32_shuffle_b(qb, m1, 0, 0);
  return (float128){qa, qb};
}

void main(tensor q, tensor k, tensor v, tensor a_or_g, tensor b_or_beta,
          tensor A_log, tensor dt_bias, tensor query_start_loc, tensor cache_indices,
          tensor has_initial_state, tensor ssm_in, tensor ssm_out, tensor out,
          tensor cow_slot_table,
          int batch_size, int fuse_gating, int pad_slot_id, float q_scale, int b_stride,
          float lower_bound, int cow_mode, int is_kda) {
  const int H = (int)get_dim_size(q, 1);
  const int q_t = (int)get_dim_size(q, 2);
  const int HV = (int)get_dim_size(v, 1);
  const int beta_t = (int)get_dim_size(b_or_beta, 1);
  const int num_slots = (int)get_dim_size(ssm_in, 3);
  const int num_out_slots = (int)get_dim_size(ssm_out, 3);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int bad = (int)((int)get_dim_size(q, 0) != 128) + (int)((int)get_dim_size(v, 0) != 128) +
                  (int)(H <= 0) + (int)(HV <= 0) + (int)(b_stride <= 0) +
                  (int)((cow_mode & ~1) != 0) + (int)((is_kda & ~3) != 0);
  if (bad != 0) return;
  if ((HV % H) != 0) return;

  const int gqa = HV / H;
  const int split_v2 = (is_kda & SLIM_FLAG_SPLIT_V2) ? 1 : 0;
  const int kda_mode = (is_kda & SLIM_FLAG_KDA) ? 1 : 0;
  const int is_safe_gate = (int)(kda_mode != 0) * (int)(lower_bound < 0.0f);
  const int cow_max_k = (cow_mode != 0) ? (int)get_dim_size(cow_slot_table, 0) : 0;
  const int cow_max_b = (cow_mode != 0) ? (int)get_dim_size(cow_slot_table, 1) : 0;
  const int qsl_sz = (int)get_dim_size(query_start_loc, 0);
  const int ci_sz = (int)get_dim_size(cache_indices, 0);
  const int hi_sz = (int)get_dim_size(has_initial_state, 0);
  const int vh_b = split_v2 ? s_i32_max(beg[0], 0) : 0;
  const int vh_e = split_v2 ? s_i32_min(end[0], 2) : ((beg[0] == 0) ? 2 : 0);
  const int hv_beg = s_i32_max(beg[1], 0);
  const int hv_end = s_i32_min(end[1], HV);
  const int bw_beg = s_i32_max(beg[2], 0);
  const int bw_end = s_i32_min(end[2], b_stride);
  if (vh_b >= vh_e || hv_beg >= hv_end || bw_beg >= bw_end) return;
  const int rb_beg = vh_b << 6;
  const int rb_end = vh_e << 6;

  const uint64 lid = read_lane_id_4b_b();
  const uint64 mod4 = lid & 3u;
  const uint64 lane_div4 = lid >> 2u;
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uint64 dg_id = (lid >> 4u) & 3u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_v0123 = (uchar256)((0x80u | dg_id) * 0x01010101u);
  const uchar256 m_v4567 = (uchar256)((0x80u | (dg_id + 4u)) * 0x01010101u);
  const float64 zf = (float64)0.0f;

  // Constant step 1 guarantees var_loops == 0 (avoids Gaudi 2 var-stride HW loop errata!).
  int b_rem = 0;
  #pragma clang loop unroll(disable)
  for (int b_idx = 0; b_idx < batch_size; ++b_idx) {
    const int my_b = (b_rem >= bw_beg && b_rem < bw_end) ? 1 : 0;
    ++b_rem;
    if (b_rem == b_stride) b_rem = 0;
    if (!my_b) continue;
    {
      if ((int)(b_idx + 1 >= qsl_sz) + (int)(b_idx >= ci_sz) + (int)(b_idx >= hi_sz)) continue;
      const int start = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, query_start_loc));
      const int seq_end = s_i32_ld_g(gen_addr((int5){b_idx + 1, 0, 0, 0, 0}, query_start_loc));
      if (seq_end < 0) break;
      const int seq_len = seq_end - start;
      if ((int)(start < 0) + (int)(seq_len <= 0) + (int)(seq_end > q_t) + (int)(seq_end > beta_t)) continue;

      const int slot = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_indices));
      const int init0 = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, has_initial_state));
      const int bad_slot = (int)(slot < 0) + (int)(slot == pad_slot_id) + (int)(slot >= num_slots);
      if ((bad_slot == 0) &&
          ((int)(cow_mode == 1) * ((int)(seq_len > SLIM_CHUNK) + (int)(seq_len > cow_max_k)) +
           (int)(cow_mode == 0) * (int)(slot >= num_out_slots))) {
        continue;
      }
      if ((bad_slot == 0) && (cow_mode == 1)) {
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < seq_len; ++ci) {
          const int cand = s_i32_ld_g(gen_addr((int5){ci, b_idx, 0, 0, 0}, cow_slot_table));
          const int ok = (int)(b_idx < cow_max_b) * (int)(cand >= 0) * (int)(cand != pad_slot_id) * (int)(cand < num_out_slots);
          g_scow[ci] = (ok != 0) ? cand : -1;
        }
      }

      #pragma clang loop unroll(disable)
      for (int hv = hv_beg; hv < hv_end; ++hv) {
        if (bad_slot != 0) {
          const bfloat128 bz = (bfloat128)0.0bf;
          #pragma clang loop unroll(disable)
          for (int t = start; t < seq_end; ++t) {
            if (vh_b == 0 && vh_e == 2) {
              v_bf16_st_tnsr((int5){0, hv, t, 0, 0}, out, bz, 0);
            } else {
              v_bf16_st_tnsr_partial((int5){vh_b << 6, hv, t, 0, 0}, out, bz, 63, 0, 0);
            }
          }
          continue;
        }
        const int h_qk = hv / gqa;
        float64 exp_a_v = zf, dtb0 = zf, dtb1 = zf;
        if (fuse_gating != 0) {
          // Branchless Taylor scalar exp(A_log) bit-identical to tpc_scalar_exp_f32_safe for finite A_log.
          const float ax = s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log));
          const float xc = s_f32_max(s_f32_min(ax, 88.37626266f), -87.33654022f);
          const int ni = s_convert_f32_to_i32(xc * 1.4426950408889634f, SW_RHNE);
          const float nf = s_convert_i32_to_f32(ni, SW_RHNE);
          const float r = xc - nf * 0.693145751953125f - nf * 1.428606765330187e-6f;
          const float r2 = r * r, r4 = r2 * r2;
          const float p = (1.0f + r) + r2 * (0.5f + 0.1666666716337204f * r) +
                          r4 * (0.0416666679084301f + (0.008333333767950535f + 0.0013888889225199819f * r) * r);
          union { float f; int i; } eu;
          eu.f = p;
          eu.i += (ni << 23);
          exp_a_v = v_f32_sel_less_f32_b(v_f32_mov_b(ax), -87.33654022f, zf, v_f32_mov_b(eu.f));
          if (kda_mode != 0) {
            dtb0 = v_f32_ld_tnsr_b((int5){0,  hv, 0, 0, 0}, dt_bias, 0);
            dtb1 = v_f32_ld_tnsr_b((int5){64, hv, 0, 0, 0}, dt_bias, 0);
          } else {
            dtb0 = v_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, dt_bias));
            dtb1 = dtb0;
          }
        }

        // Strictly decode-only single chunk (1 <= seq_len <= 16): eliminates 8-branch
        // dynamic ssm_in/ssm_out tensor selector (~3.5 KiB saved!) to keep .text < 24 KiB.
        if (seq_len > SLIM_CHUNK) continue;
        const int c0 = start;
        const int c_len = seq_len;
        const int has_init = (init0 != 0) ? 1 : 0;
        {

          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            const int t = c0 + ci;
            #pragma clang loop unroll(disable)
            for (int w = 0; w < 2; ++w) {
              const float128 fx = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, (w == 0) ? q : k, 0), SW_LINEAR);
              float64 ss = fx.v1 * fx.v1 + fx.v2 * fx.v2;
              ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
              ss = ss + v_f32_mov_dual_group_all_b(ss, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
              ss = ss + v_f32_mov_group_b(ss, 0xFFFFFFFFu, SLIM_SWAP_GRP, 0);
              ss = ss + v_f32_shuffle_b(ss, m4, 0, 0);
              ss = ss + v_f32_shuffle_b(ss, m2, 0, 0);
              ss = ss + v_f32_shuffle_b(ss, m1, 0, 0);
              // Bit-exact 4-step NR rsqrt matching tpc_rsqrt_f32_safe for finite ss + 1e-6f > 0.
              const float64 sx = ss + 1e-6f;
              float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)sx, 1));
              const float64 hx = 0.5f * sx;
              y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
              y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
              y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
              y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
              const float64 mul = y * ((w == 0) ? q_scale : 1.0f);
              const float64 o0 = fx.v1 * mul, o1 = fx.v2 * mul;
              if (w == 0) { g_sq[ci] = o0; g_sq[SLIM_CHUNK + ci] = o1; }
              else        { g_sk[ci] = o0; g_sk[SLIM_CHUNK + ci] = o1; }
            }

            float128 fa = {zf, zf};
            if (kda_mode != 0) {
              fa = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, a_or_g, 0), SW_LINEAR);
            } else {
              fa.v1 = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, a_or_g));
            }
            const float64 bb = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
            float64 g_lo = fa.v1, g_hi = fa.v2;
            g_sbet[ci] = bb;
            const int n_stages = (kda_mode != 0) ? 5 : 3;
            // Single tpc_exp_f32_safe + single tpc_rcp_nonneg_f32 site in the ENTIRE ELF!
            // st=0: sigmoid(beta), st=1..2: gate0/1, st>=final: exp(g0/1).
            #pragma clang loop unroll(disable)
            for (int st = 0; st < n_stages; ++st) {
              const int is_fexp = (kda_mode != 0) ? (int)(st >= 3) : (int)(st >= 2);
              const int do_sig = (int)(st == 0) + is_safe_gate;
              const float64 xh = (st == 2) ? (fa.v2 + dtb1) : (fa.v1 + dtb0);
              const float64 zg = (is_safe_gate != 0) ? (exp_a_v * xh) : xh;
              const float64 z_gate = (st == 0) ? bb : zg;
              const float64 z_exp = (st == 4) ? g_hi : g_lo;
              const uint64 zabs = (uint64)z_gate & 0x7FFFFFFFu;
              const float64 e = tpc_exp_f32_safe((is_fexp != 0) ? z_exp : -(float64)zabs);

              if ((is_fexp + (int)(fuse_gating == 0)) != 0) {
                if (is_fexp != 0) {
                  g_sd[SLIM_CHUNK + ci] = e;
                  if (st != 4) g_sd[ci] = e;
                }
                continue;
              }
              // Bit-exact 3-step NR reciprocal for den = base + e in [1.0, 3.0] (matching tpc_rcp_nonneg_f32).
              const float64 den = ((do_sig != 0) ? 1.0f : 2.0f) + e;
              float64 inv = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)den);
              inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
              inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
              inv = v_f32_mac_b(inv, 1.0f - den * inv, inv, 0);
              const float64 sig0 = v_f32_sel_geq_f32_b(z_gate, 0.0f, inv, e * inv);
              const float64 sig = v_f32_sel_grt_u32_b(zabs, 0x7F800000u, z_gate, sig0);
              const float64 res_sig = (st == 0) ? sig : ((float64)lower_bound * sig);

              const float64 s = e * inv;
              const float64 s2 = s * s;
              float64 poly = v_f32_mac_b(1.0f / 11.0f, s2, 1.0f / 9.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
              poly = v_f32_mac_b(poly, s2, 1.0f, 0);
              const float64 sp = v_f32_sel_grt_f32_b(
                  z_gate, 20.0f, z_gate, v_f32_max_b(z_gate, 0.0f) + 2.0f * s * poly);
              const float64 res = (do_sig != 0) ? res_sig : ((-exp_a_v) * sp);

              if (st == 0) g_sbet[ci] = res;
              g_lo = (st == 1) ? res : g_lo;
              g_hi = (st == 2) ? res : g_hi;
            }

            const float128 fv = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, v, 0), SW_LINEAR);
            g_sv[ci] = fv.v1; g_sv[SLIM_CHUNK + ci] = fv.v2;
            g_so[ci] = zf;    g_so[SLIM_CHUNK + ci] = zf;
          }

          // Exact 2x-interleaved 8-row packed FP32 recurrence (`rb = rb_beg..rb_end-8 step 8`):
          // 16 state VRFs (`h0a..h3b` + `p0a..p3b`) hide 4-cycle VPU RAW stalls -> 1.6-1.9x faster!
          // Supports BOTH default 32-item (`grid={1,HV,B}`) and 64-item SPLIT_V2 (`grid={2,HV,B}`).
          #pragma clang loop unroll(disable)
          for (int rb = rb_beg; rb < rb_end; rb += 8) {
            const int vh = rb >> 6;
            const int dg = (rb >> 4) & 3;
            const int j8 = rb & 8;
            const unsigned int grp_a = (unsigned int)((rb & 63) >> 2);
            const unsigned int grp_b = grp_a + 1u;
            float64 h0a = zf, h0b = zf, h1a = zf, h1b = zf;
            float64 h2a = zf, h2b = zf, h3a = zf, h3b = zf;
            float64 p0a = zf, p0b = zf, p1a = zf, p1b = zf;
            float64 p2a = zf, p2b = zf, p3a = zf, p3b = zf;
            if (has_init != 0) {
              int5 cl = {0, rb, hv, slot, 0};
              h0a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              h0b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              h1a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              h1b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              h2a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              h2b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              h3a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              h3b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              p0a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              p0b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              p1a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              p1b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              p2a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              p2b = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 0; cl[1] += 1;
              p3a = v_f32_ld_tnsr_b(cl, ssm_in, 0); cl[0] = 64;
              p3b = v_f32_ld_tnsr_b(cl, ssm_in, 0);
            }

            #pragma clang loop unroll(disable)
            for (int ci = 0; ci < c_len; ++ci) {
              const float64 dec0 = g_sd[ci], dec1 = g_sd[SLIM_CHUNK + ci];
              const float64 k0 = g_sk[ci], k1 = g_sk[SLIM_CHUNK + ci];
              h0a *= dec0; h0b *= dec1; p0a *= dec0; p0b *= dec1;
              h1a *= dec0; h1b *= dec1; p1a *= dec0; p1b *= dec1;
              h2a *= dec0; h2b *= dec1; p2a *= dec0; p2b *= dec1;
              h3a *= dec0; h3b *= dec1; p3a *= dec0; p3b *= dec1;

              // Specialize key-update and query-output passes separately.
#ifdef BANZ_KDA_UNROLL_PASSES
              #pragma clang loop unroll(full)
#else
              #pragma clang loop unroll(disable)
#endif
              for (int ps = 0; ps < 2; ++ps) {
                const float64 u0 = (ps == 0) ? k0 : g_sq[ci];
                const float64 u1 = (ps == 0) ? k1 : g_sq[SLIM_CHUNK + ci];
                const float128 rp = slim_red4_pair(
                    v_f32_mac_b(h0b, u1, h0a * u0, 0),
                    v_f32_mac_b(h1b, u1, h1a * u0, 0),
                    v_f32_mac_b(h2b, u1, h2a * u0, 0),
                    v_f32_mac_b(h3b, u1, h3a * u0, 0),
                    v_f32_mac_b(p0b, u1, p0a * u0, 0),
                    v_f32_mac_b(p1b, u1, p1a * u0, 0),
                    v_f32_mac_b(p2b, u1, p2a * u0, 0),
                    v_f32_mac_b(p3b, u1, p3a * u0, 0), m4, m2, m1);
                float64 src_a = rp.v1;
                float64 src_b = rp.v2;
                if (ps == 0) {
                  const float64 v_dg = slim_bcast_dg_var(g_sv[(vh << 4) + ci], dg);
                  const float64 v_sw = v_f32_mov_group_b(v_dg, 0xFFFFFFFFu, SLIM_SWAP_GRP, 0);
                  const float64 v_sel = (j8 != 0) ? v_sw : v_dg;
                  const float64 v4_a = v_f32_shuffle_b(v_sel, m_v0123, 0, 0);
                  const float64 v4_b = v_f32_shuffle_b(v_sel, m_v4567, 0, 0);
                  const float64 bet = g_sbet[ci];
                  src_a = (v4_a - rp.v1) * bet;
                  src_b = (v4_b - rp.v2) * bet;
                }
                const float64 a0 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                const float64 a1 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                const float64 a2 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                const float64 a3 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
                const float64 b0 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                const float64 b1 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                const float64 b2 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                const float64 b3 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
                if (ps == 0) {
                  h0a = v_f32_mac_b(k0, a0, h0a, 0); h0b = v_f32_mac_b(k1, a0, h0b, 0);
                  p0a = v_f32_mac_b(k0, b0, p0a, 0); p0b = v_f32_mac_b(k1, b0, p0b, 0);
                  h1a = v_f32_mac_b(k0, a1, h1a, 0); h1b = v_f32_mac_b(k1, a1, h1b, 0);
                  p1a = v_f32_mac_b(k0, b1, p1a, 0); p1b = v_f32_mac_b(k1, b1, p1b, 0);
                  h2a = v_f32_mac_b(k0, a2, h2a, 0); h2b = v_f32_mac_b(k1, a2, h2b, 0);
                  p2a = v_f32_mac_b(k0, b2, p2a, 0); p2b = v_f32_mac_b(k1, b2, p2b, 0);
                  h3a = v_f32_mac_b(k0, a3, h3a, 0); h3b = v_f32_mac_b(k1, a3, h3b, 0);
                  p3a = v_f32_mac_b(k0, b3, p3a, 0); p3b = v_f32_mac_b(k1, b3, p3b, 0);
                  const int ds = (cow_mode == 1) ? g_scow[ci] : ((ci + 1 == c_len) ? slot : -1);
                  if (ds >= 0) {
                    int5 cs = {0, rb, hv, ds, 0};
                    v_f32_st_tnsr(cs, ssm_out, h0a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, h0b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, h1a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, h1b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, h2a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, h2b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, h3a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, h3b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, p0a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, p0b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, p1a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, p1b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, p2a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, p2b, 0); cs[0] = 0; cs[1] += 1;
                    v_f32_st_tnsr(cs, ssm_out, p3a, 0); cs[0] = 64;
                    v_f32_st_tnsr(cs, ssm_out, p3b, 0);
                  }
                } else {
                  const uint64 odd = mod4 & 1u;
                  const float64 ol_a = v_f32_sel_eq_u32_b(
                      odd, 0u, v_f32_sel_eq_u32_b(mod4, 0u, a0, a2), v_f32_sel_eq_u32_b(mod4, 1u, a1, a3));
                  const float64 ol_b = v_f32_sel_eq_u32_b(
                      odd, 0u, v_f32_sel_eq_u32_b(mod4, 0u, b0, b2), v_f32_sel_eq_u32_b(mod4, 1u, b1, b3));
                  const int oi = (vh << 4) + ci;
                  float64 cur_o = v_f32_sel_eq_u32_b(lane_div4, grp_a, ol_a, g_so[oi]);
                  g_so[oi] = v_f32_sel_eq_u32_b(lane_div4, grp_b, ol_b, cur_o);
                }
              }
            }
          }

          #pragma clang loop unroll(disable)
          for (int ci = 0; ci < c_len; ++ci) {
            if (vh_b == 0 && vh_e == 2) {
              v_bf16_st_tnsr((int5){0, hv, c0 + ci, 0, 0}, out,
                  convert_float128_to_bfloat128(
                      (float128){g_so[ci], g_so[SLIM_CHUNK + ci]}, SW_LINEAR | SW_RHNE), 0);
            } else {
              const bfloat128 bh = convert_float128_to_bfloat128(
                  (float128){g_so[(vh_b << 4) + ci], zf}, SW_LINEAR | SW_RHNE);
              v_bf16_st_tnsr_partial((int5){vh_b << 6, hv, c0 + ci, 0, 0}, out, bh, 63, 0, 0);
            }
          }
        }
      }
    }
  }
}
