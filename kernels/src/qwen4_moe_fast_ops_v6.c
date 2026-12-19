// SPDX-License-Identifier: Apache-2.0
// Zero-spill, pure-VPU (0 SFU LUTs) Qwen4 MoE BF16 SwiGLU + coalesced Scatter-Add v6.
// Combines v3 clean SwiGLU loop (no cross-row branch overhead) + optional SW_NO_SAN + SC_COLS={2,4} (512B/1024B bursts).

#include "../common/tpc_math_safe.h"
#include "q4_sigmoid_exact.h"

#ifndef SW_LD_FLAGS
#define SW_LD_FLAGS SW_L0CS
#endif
#ifndef SC_LD_FLAGS
#define SC_LD_FLAGS SW_L0CS
#endif
#ifndef SW_UNROLL
#define SW_UNROLL 1
#endif
#ifndef SW_NO_SAN
#define SW_NO_SAN 0
#endif
#ifndef SC_COLS
#define SC_COLS 2
#endif

static inline float64 moef_sanitize(float64 x) {
#if SW_NO_SAN
  return x;
#else
  const uint64 ab = (uint64)x & 0x7fffffffu;
  return v_f32_sel_less_u32_b(ab, 0x7f800000u, x, (float64)0.0f);
#endif
}

static inline void qwen4_swiglu_m3_v6(tensor t0, tensor t3, int width, int m_tot, int5 beg, int5 end) {
  const int mb = s_i32_max(beg[0], 0);
  const int me = s_i32_min(end[0], s_i32_min(m_tot, s_i32_min((int)get_dim_size(t0, 1), (int)get_dim_size(t3, 1))));
  const int chunks256 = width >> 8;
  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
#if SW_UNROLL == 2
    if (chunks256 == 2) {
      const bfloat128 g0a = v_bf16_ld_tnsr_b((int5){0,   m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 g1a = v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 u0a = v_bf16_ld_tnsr_b((int5){512, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 u1a = v_bf16_ld_tnsr_b((int5){640, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){256, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){384, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){768, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){896, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 2; ++c) {
        const float128 gf0 = v_convert_bf16_to_f32_all_b(c == 0 ? g0a : g0b);
        const float128 gf1 = v_convert_bf16_to_f32_all_b(c == 0 ? g1a : g1b);
        const float64 gv0 = moef_sanitize(gf0.v1), gv1 = moef_sanitize(gf0.v2);
        const float64 gv2 = moef_sanitize(gf1.v1), gv3 = moef_sanitize(gf1.v2);
        float64 sg0, sg1, sg2, sg3;
        Q4_SIGMOID_F32_QUAD_EXACT(gv0, gv1, gv2, gv3, sg0, sg1, sg2, sg3);
        const float128 uf0 = v_convert_bf16_to_f32_all_b(c == 0 ? u0a : u0b);
        const float128 uf1 = v_convert_bf16_to_f32_all_b(c == 0 ? u1a : u1b);
        const float64 y0 = moef_sanitize((gv0 * sg0) * moef_sanitize(uf0.v1));
        const float64 y1 = moef_sanitize((gv1 * sg1) * moef_sanitize(uf0.v2));
        const float64 y2 = moef_sanitize((gv2 * sg2) * moef_sanitize(uf1.v1));
        const float64 y3 = moef_sanitize((gv3 * sg3) * moef_sanitize(uf1.v2));
        const int col0 = c << 8;
        v_bf16_st_tnsr((int5){col0,       m, 0, 0, 0}, t3, convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){col0 + 128, m, 0, 0, 0}, t3, convert_float128_to_bfloat128((float128){y2, y3}, SW_RHNE), 0);
      }
      continue;
    }
#endif
    #pragma clang loop unroll(disable)
    for (int c = 0; c < chunks256; ++c) {
      const int col0 = c << 8;
      const int col1 = col0 + 128;
      const float128 gf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m, 0, 0, 0}, t0, SW_LD_FLAGS));
      const float128 gf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, m, 0, 0, 0}, t0, SW_LD_FLAGS));
      const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){col0 + width, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){col1 + width, m, 0, 0, 0}, t0, SW_LD_FLAGS);
      const float64 gv0 = moef_sanitize(gf0.v1), gv1 = moef_sanitize(gf0.v2);
      const float64 gv2 = moef_sanitize(gf1.v1), gv3 = moef_sanitize(gf1.v2);
      float64 sg0, sg1, sg2, sg3;
      Q4_SIGMOID_F32_QUAD_EXACT(gv0, gv1, gv2, gv3, sg0, sg1, sg2, sg3);
      const float128 uf0 = v_convert_bf16_to_f32_all_b(u0b);
      const float128 uf1 = v_convert_bf16_to_f32_all_b(u1b);
      const float64 y0 = moef_sanitize((gv0 * sg0) * moef_sanitize(uf0.v1));
      const float64 y1 = moef_sanitize((gv1 * sg1) * moef_sanitize(uf0.v2));
      const float64 y2 = moef_sanitize((gv2 * sg2) * moef_sanitize(uf1.v1));
      const float64 y3 = moef_sanitize((gv3 * sg3) * moef_sanitize(uf1.v2));
      v_bf16_st_tnsr((int5){col0, m, 0, 0, 0}, t3, convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE), 0);
      v_bf16_st_tnsr((int5){col1, m, 0, 0, 0}, t3, convert_float128_to_bfloat128((float128){y2, y3}, SW_RHNE), 0);
    }
  }
}

static inline void qwen4_scatter_m4_v6(tensor dn_bkt,
                                       tensor tok_slot,
                                       tensor tok_w,
                                       tensor out_bf16,
                                       int H,
                                       int T,
                                       int top_k,
                                       int5 beg,
                                       int5 end) {
  const int n_tiles = H >> 7;
  const int m_max = (int)get_dim_size(dn_bkt, 1);
  const int nb = s_i32_max(beg[0], 0);
  const int ne = s_i32_min(end[0], n_tiles);
  const int tb = s_i32_max(beg[1], 0);
  const int te = s_i32_min(end[1], s_i32_min(T, (int)get_dim_size(out_bf16, 1)));
  const float64 zf = (float64)0.0f;
  int sl_cache[32];
  float sc_cache[32];

  #pragma clang loop unroll(disable)
  for (int t = tb; t < te; ++t) {
    int n_act = 0;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < top_k; ++k) {
      const int sl = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot));
      if (sl >= 0 && sl < m_max) {
        sl_cache[n_act] = sl;
        sc_cache[n_act] = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_w));
        ++n_act;
      }
    }
    int nt = nb;
#if SC_COLS == 4
    #pragma clang loop unroll(disable)
    for (; nt + 3 < ne; nt += 4) {
      const int c0 = (nt + 0) << 7;
      const int c1 = c0 + 128;
      const int c2 = c0 + 256;
      const int c3 = c0 + 384;
      float64 a0 = zf, a1 = zf, b0 = zf, b1 = zf, d0 = zf, d1 = zf, e0 = zf, e1 = zf;
      if (n_act == 8) {
        // 2-row x 4-col (1024B coalesced burst/row!) software-pipelined across k=0..7!
        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c0, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c1, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c2, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c3, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
          const bfloat128 r0 = x0, r1 = x1, r2 = x2, r3 = x3;
          if (k + 1 < 8) {
            const int s = sl_cache[k + 1];
            x0 = v_bf16_ld_tnsr_b((int5){c0, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
            x1 = v_bf16_ld_tnsr_b((int5){c1, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
            x2 = v_bf16_ld_tnsr_b((int5){c2, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
            x3 = v_bf16_ld_tnsr_b((int5){c3, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
          }
          const float w = sc_cache[k];
          float128 v;
          v = v_convert_bf16_to_f32_all_b(r0); a0 = v_f32_mac_b(v.v1, w, a0, 0); a1 = v_f32_mac_b(v.v2, w, a1, 0);
          v = v_convert_bf16_to_f32_all_b(r1); b0 = v_f32_mac_b(v.v1, w, b0, 0); b1 = v_f32_mac_b(v.v2, w, b1, 0);
          v = v_convert_bf16_to_f32_all_b(r2); d0 = v_f32_mac_b(v.v1, w, d0, 0); d1 = v_f32_mac_b(v.v2, w, d1, 0);
          v = v_convert_bf16_to_f32_all_b(r3); e0 = v_f32_mac_b(v.v1, w, e0, 0); e1 = v_f32_mac_b(v.v2, w, e1, 0);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          const int s = sl_cache[k];
          const float w = sc_cache[k];
          float128 v;
          v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS)); a0 = v_f32_mac_b(v.v1, w, a0, 0); a1 = v_f32_mac_b(v.v2, w, a1, 0);
          v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS)); b0 = v_f32_mac_b(v.v1, w, b0, 0); b1 = v_f32_mac_b(v.v2, w, b1, 0);
          v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS)); d0 = v_f32_mac_b(v.v1, w, d0, 0); d1 = v_f32_mac_b(v.v2, w, d1, 0);
          v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, s, 0, 0, 0}, dn_bkt, SC_LD_FLAGS)); e0 = v_f32_mac_b(v.v1, w, e0, 0); e1 = v_f32_mac_b(v.v2, w, e1, 0);
        }
      }
      v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
      v_bf16_st_tnsr((int5){c1, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){b0, b1}, SW_RHNE), 0);
      v_bf16_st_tnsr((int5){c2, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){d0, d1}, SW_RHNE), 0);
      v_bf16_st_tnsr((int5){c3, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){e0, e1}, SW_RHNE), 0);
    }
#elif SC_COLS == 2
    #pragma clang loop unroll(disable)
    for (; nt + 1 < ne; nt += 2) {
      const int col0 = nt << 7;
      const int col1 = col0 + 128;
      float64 a0 = zf, a1 = zf, c0 = zf, c1 = zf;
      int k = 0;
      if (n_act == 8) {
        const bfloat128 b00 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b01 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b10 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[1], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b11 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[1], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b20 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[2], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b21 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[2], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b30 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[3], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b31 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[3], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b40 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[4], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b41 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[4], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        float128 v;
        #define SC_ACC2(x0, x1, w) do { \
          v = v_convert_bf16_to_f32_all_b(x0); a0 = v_f32_mac_b(v.v1, w, a0, 0); a1 = v_f32_mac_b(v.v2, w, a1, 0); \
          v = v_convert_bf16_to_f32_all_b(x1); c0 = v_f32_mac_b(v.v1, w, c0, 0); c1 = v_f32_mac_b(v.v2, w, c1, 0); \
        } while (0)
        SC_ACC2(b00, b01, sc_cache[0]);
        const bfloat128 b50 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[5], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b51 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[5], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        SC_ACC2(b10, b11, sc_cache[1]);
        const bfloat128 b60 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[6], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b61 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[6], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        SC_ACC2(b20, b21, sc_cache[2]);
        const bfloat128 b70 = v_bf16_ld_tnsr_b((int5){col0, sl_cache[7], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b71 = v_bf16_ld_tnsr_b((int5){col1, sl_cache[7], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        SC_ACC2(b30, b31, sc_cache[3]);
        SC_ACC2(b40, b41, sc_cache[4]);
        SC_ACC2(b50, b51, sc_cache[5]);
        SC_ACC2(b60, b61, sc_cache[6]);
        SC_ACC2(b70, b71, sc_cache[7]);
        #undef SC_ACC2
        k = 8;
      }
      #pragma clang loop unroll(disable)
      for (; k < n_act; ++k) {
        const float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, sl_cache[k], 0, 0, 0}, dn_bkt, SC_LD_FLAGS));
        const float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, sl_cache[k], 0, 0, 0}, dn_bkt, SC_LD_FLAGS));
        a0 = v_f32_mac_b(v0.v1, sc_cache[k], a0, 0); a1 = v_f32_mac_b(v0.v2, sc_cache[k], a1, 0);
        c0 = v_f32_mac_b(v1.v1, sc_cache[k], c0, 0); c1 = v_f32_mac_b(v1.v2, sc_cache[k], c1, 0);
      }
      v_bf16_st_tnsr((int5){col0, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
      v_bf16_st_tnsr((int5){col1, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE), 0);
    }
#endif
    #pragma clang loop unroll(disable)
    for (; nt < ne; ++nt) {
      const int col = nt << 7;
      float64 a0 = zf, a1 = zf;
      int k = 0;
      if (n_act == 8) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){col, sl_cache[0], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){col, sl_cache[1], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){col, sl_cache[2], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){col, sl_cache[3], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){col, sl_cache[4], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){col, sl_cache[5], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){col, sl_cache[6], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){col, sl_cache[7], 0, 0, 0}, dn_bkt, SC_LD_FLAGS);
        float128 v;
        v = v_convert_bf16_to_f32_all_b(b0); a0 = v_f32_mac_b(v.v1, sc_cache[0], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[0], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b1); a0 = v_f32_mac_b(v.v1, sc_cache[1], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[1], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b2); a0 = v_f32_mac_b(v.v1, sc_cache[2], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[2], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b3); a0 = v_f32_mac_b(v.v1, sc_cache[3], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[3], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b4); a0 = v_f32_mac_b(v.v1, sc_cache[4], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[4], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b5); a0 = v_f32_mac_b(v.v1, sc_cache[5], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[5], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b6); a0 = v_f32_mac_b(v.v1, sc_cache[6], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[6], a1, 0);
        v = v_convert_bf16_to_f32_all_b(b7); a0 = v_f32_mac_b(v.v1, sc_cache[7], a0, 0); a1 = v_f32_mac_b(v.v2, sc_cache[7], a1, 0);
        k = 8;
      }
      #pragma clang loop unroll(disable)
      for (; k < n_act; ++k) {
        const float128 v = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){col, sl_cache[k], 0, 0, 0}, dn_bkt, SC_LD_FLAGS));
        a0 = v_f32_mac_b(v.v1, sc_cache[k], a0, 0);
        a1 = v_f32_mac_b(v.v2, sc_cache[k], a1, 0);
      }
      v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
    }
  }
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
          int mode,
          int width,
          int height,
          int top_k,
          int flags,
          float extra) {
  (void)t5; (void)extra;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  if (mode == 3 && flags == 12 && (width & 255) == 0 && (int)get_dim_size(t0, 0) == (width << 1)) {
    qwen4_swiglu_m3_v6(t0, t3, width, height, beg, end);
  } else if (mode == 4 && flags == 2 && (width & 127) == 0 && top_k > 0 && top_k <= 32) {
    qwen4_scatter_m4_v6(t0, t1, t2, t4, width, height, top_k, beg, end);
  }
}

