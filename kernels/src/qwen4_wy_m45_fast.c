// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pipelined 4-row Mode 4/5/6 WY helper (0-ULP bit-exact to banz_wy_prefill_ops_bf16.c).
// Pure VPU, zero spills, zero SFU LUTs. Targets WY Stage 4 (29.3 ms/4K, 128 TPC launches/layer).

#include "../common/tpc_math_safe.h"

static inline void wy_st_bf128_f(tensor t, int5 pos, float64 v0, float64 v1) {
  v_bf16_st_tnsr(pos, t, convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE), 0);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8, tensor t9,
          tensor t10, tensor t11, tensor t12, tensor t13, tensor t14,
          int mode, int C, int p0, int p1, int p2, int p3, int flags,
          float f0, float f1) {
  (void)t5; (void)t6; (void)t7; (void)t8; (void)t9;
  (void)t10; (void)t11; (void)t12; (void)t13; (void)t14;
  (void)f0; (void)f1;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  // Mode 5: H_f32 = H_f32 * decay + dH_c [+ optional BF16 H_bf16 store], 4-row pipelined!
  if (mode == 5) {
    const int HV = p0;
    const int r_beg = beg[0];
    const int r_end = s_i32_min(end[0], 128);
    const int hv_end = s_i32_min(end[1], HV);
    const int out_slot = p3;
    const int write_bf = ((flags & 1) == 0);
    #pragma clang loop unroll(disable)
    for (int hv = beg[1]; hv < hv_end; ++hv) {
      const int ch = p1 * HV + hv;
      const float64 d0 = (p2 != 0) ? v_f32_ld_tnsr_b((int5){0, ch, 0, 0, 0}, t2, SW_L0CS)
                                   : v_f32_ld_g(gen_addr((int5){C, ch, 0, 0, 0}, t2));
      const float64 d1 = (p2 != 0) ? v_f32_ld_tnsr_b((int5){64, ch, 0, 0, 0}, t2, SW_L0CS) : d0;
      int vr = r_beg;
      #pragma clang loop unroll(disable)
      for (; vr + 3 < r_end; vr += 4) {
        const float64 n0a = v_f32_ld_tnsr_b((int5){0,  vr + 0, hv, 0, 0}, t0, SW_L0CS);
        const float64 n1a = v_f32_ld_tnsr_b((int5){64, vr + 0, hv, 0, 0}, t0, SW_L0CS);
        const float64 u0a = v_f32_ld_tnsr_b((int5){0,  vr + 0, hv, 0, 0}, t1, SW_L0CS);
        const float64 u1a = v_f32_ld_tnsr_b((int5){64, vr + 0, hv, 0, 0}, t1, SW_L0CS);
        const float64 n0b = v_f32_ld_tnsr_b((int5){0,  vr + 1, hv, 0, 0}, t0, SW_L0CS);
        const float64 n1b = v_f32_ld_tnsr_b((int5){64, vr + 1, hv, 0, 0}, t0, SW_L0CS);
        const float64 u0b = v_f32_ld_tnsr_b((int5){0,  vr + 1, hv, 0, 0}, t1, SW_L0CS);
        const float64 u1b = v_f32_ld_tnsr_b((int5){64, vr + 1, hv, 0, 0}, t1, SW_L0CS);
        const float64 n0c = v_f32_ld_tnsr_b((int5){0,  vr + 2, hv, 0, 0}, t0, SW_L0CS);
        const float64 n1c = v_f32_ld_tnsr_b((int5){64, vr + 2, hv, 0, 0}, t0, SW_L0CS);
        const float64 u0c = v_f32_ld_tnsr_b((int5){0,  vr + 2, hv, 0, 0}, t1, SW_L0CS);
        const float64 u1c = v_f32_ld_tnsr_b((int5){64, vr + 2, hv, 0, 0}, t1, SW_L0CS);
        const float64 n0d = v_f32_ld_tnsr_b((int5){0,  vr + 3, hv, 0, 0}, t0, SW_L0CS);
        const float64 n1d = v_f32_ld_tnsr_b((int5){64, vr + 3, hv, 0, 0}, t0, SW_L0CS);
        const float64 u0d = v_f32_ld_tnsr_b((int5){0,  vr + 3, hv, 0, 0}, t1, SW_L0CS);
        const float64 u1d = v_f32_ld_tnsr_b((int5){64, vr + 3, hv, 0, 0}, t1, SW_L0CS);

        const float64 r0a = v_f32_mac_b(n0a, d0, u0a, 0), r1a = v_f32_mac_b(n1a, d1, u1a, 0);
        const float64 r0b = v_f32_mac_b(n0b, d0, u0b, 0), r1b = v_f32_mac_b(n1b, d1, u1b, 0);
        const float64 r0c = v_f32_mac_b(n0c, d0, u0c, 0), r1c = v_f32_mac_b(n1c, d1, u1c, 0);
        const float64 r0d = v_f32_mac_b(n0d, d0, u0d, 0), r1d = v_f32_mac_b(n1d, d1, u1d, 0);

        v_f32_st_tnsr((int5){0,  vr + 0, hv, out_slot, 0}, t3, r0a, 0);
        v_f32_st_tnsr((int5){64, vr + 0, hv, out_slot, 0}, t3, r1a, 0);
        v_f32_st_tnsr((int5){0,  vr + 1, hv, out_slot, 0}, t3, r0b, 0);
        v_f32_st_tnsr((int5){64, vr + 1, hv, out_slot, 0}, t3, r1b, 0);
        v_f32_st_tnsr((int5){0,  vr + 2, hv, out_slot, 0}, t3, r0c, 0);
        v_f32_st_tnsr((int5){64, vr + 2, hv, out_slot, 0}, t3, r1c, 0);
        v_f32_st_tnsr((int5){0,  vr + 3, hv, out_slot, 0}, t3, r0d, 0);
        v_f32_st_tnsr((int5){64, vr + 3, hv, out_slot, 0}, t3, r1d, 0);
        if (write_bf != 0) {
          wy_st_bf128_f(t4, (int5){0, vr + 0, hv, 0, 0}, r0a, r1a);
          wy_st_bf128_f(t4, (int5){0, vr + 1, hv, 0, 0}, r0b, r1b);
          wy_st_bf128_f(t4, (int5){0, vr + 2, hv, 0, 0}, r0c, r1c);
          wy_st_bf128_f(t4, (int5){0, vr + 3, hv, 0, 0}, r0d, r1d);
        }
      }
      #pragma clang loop unroll(disable)
      for (; vr < r_end; ++vr) {
        const float64 n0 = v_f32_ld_tnsr_b((int5){0,  vr, hv, 0, 0}, t0, SW_L0CS);
        const float64 n1 = v_f32_ld_tnsr_b((int5){64, vr, hv, 0, 0}, t0, SW_L0CS);
        const float64 u0 = v_f32_ld_tnsr_b((int5){0,  vr, hv, 0, 0}, t1, SW_L0CS);
        const float64 u1 = v_f32_ld_tnsr_b((int5){64, vr, hv, 0, 0}, t1, SW_L0CS);
        const float64 r0 = v_f32_mac_b(n0, d0, u0, 0);
        const float64 r1 = v_f32_mac_b(n1, d1, u1, 0);
        v_f32_st_tnsr((int5){0,  vr, hv, out_slot, 0}, t3, r0, 0);
        v_f32_st_tnsr((int5){64, vr, hv, out_slot, 0}, t3, r1, 0);
        if (write_bf != 0) wy_st_bf128_f(t4, (int5){0, vr, hv, 0, 0}, r0, r1);
      }
    }
    return;
  }

  // Mode 4: Delta_c = U_c - WH_c, 8-row pipelined!
  if (mode == 4) {
    const int d0_end = s_i32_min(end[0], s_i32_min(p0, (int)get_dim_size(t2, 1)));
    int x = beg[0];
    #pragma clang loop unroll(disable)
    for (; x + 7 < d0_end; x += 8) {
      const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, x + 0, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, x + 0, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, x + 1, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, x + 1, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, x + 2, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, x + 2, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, x + 3, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, x + 3, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a4 = v_bf16_ld_tnsr_b((int5){0, x + 4, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){0, x + 4, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a5 = v_bf16_ld_tnsr_b((int5){0, x + 5, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){0, x + 5, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a6 = v_bf16_ld_tnsr_b((int5){0, x + 6, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){0, x + 6, 0, 0, 0}, t1, SW_L0CS);
      const bfloat128 a7 = v_bf16_ld_tnsr_b((int5){0, x + 7, 0, 0, 0}, t0, SW_L0CS);
      const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){0, x + 7, 0, 0, 0}, t1, SW_L0CS);
      #define M4_EMIT(k, ak, bk) do { \
        const float128 _fa = convert_bfloat128_to_float128((ak), SW_LINEAR); \
        const float128 _fb = convert_bfloat128_to_float128((bk), SW_LINEAR); \
        wy_st_bf128_f(t2, (int5){0, x + (k), 0, 0, 0}, _fa.v1 - _fb.v1, _fa.v2 - _fb.v2); \
      } while (0)
      M4_EMIT(0, a0, b0); M4_EMIT(1, a1, b1); M4_EMIT(2, a2, b2); M4_EMIT(3, a3, b3);
      M4_EMIT(4, a4, b4); M4_EMIT(5, a5, b5); M4_EMIT(6, a6, b6); M4_EMIT(7, a7, b7);
      #undef M4_EMIT
    }
    #pragma clang loop unroll(disable)
    for (; x < d0_end; ++x) {
      const float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, x, 0, 0, 0}, t0, SW_L0CS), SW_LINEAR);
      const float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, x, 0, 0, 0}, t1, SW_L0CS), SW_LINEAR);
      wy_st_bf128_f(t2, (int5){0, x, 0, 0, 0}, a.v1 - b.v1, a.v2 - b.v2);
    }
    return;
  }

  // Mode 6: out = O_inter + O_intra, 4-row pipelined!
  if (mode == 6) {
    const int d0_end = s_i32_min(end[0], p0);
    const int d1_end = s_i32_min(end[1], p3);
    const int seq_lim = s_i32_min(p2, (int)get_dim_size(t2, 2));
    #pragma clang loop unroll(disable)
    for (int c = beg[1]; c < d1_end; ++c) {
      const int tok0 = p1 + c * C;
      const int i_end = s_i32_min(C, seq_lim - tok0);
      #pragma clang loop unroll(disable)
      for (int x = beg[0]; x < d0_end; ++x) {
        const int ch = c * p0 + x;
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i + 3 < i_end; i += 4) {
          const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, i + 0, ch, 0, 0}, t0, SW_L0CS);
          const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, i + 0, ch, 0, 0}, t1, SW_L0CS);
          const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, i + 1, ch, 0, 0}, t0, SW_L0CS);
          const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, i + 1, ch, 0, 0}, t1, SW_L0CS);
          const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, i + 2, ch, 0, 0}, t0, SW_L0CS);
          const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, i + 2, ch, 0, 0}, t1, SW_L0CS);
          const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, i + 3, ch, 0, 0}, t0, SW_L0CS);
          const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, i + 3, ch, 0, 0}, t1, SW_L0CS);
          #define M6_EMIT(k, ak, bk) do { \
            const float128 _fa = convert_bfloat128_to_float128((ak), SW_LINEAR); \
            const float128 _fb = convert_bfloat128_to_float128((bk), SW_LINEAR); \
            wy_st_bf128_f(t2, (int5){0, x, tok0 + i + (k), 0, 0}, _fa.v1 + _fb.v1, _fa.v2 + _fb.v2); \
          } while (0)
          M6_EMIT(0, a0, b0); M6_EMIT(1, a1, b1); M6_EMIT(2, a2, b2); M6_EMIT(3, a3, b3);
          #undef M6_EMIT
        }
        #pragma clang loop unroll(disable)
        for (; i < i_end; ++i) {
          const float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, i, ch, 0, 0}, t0, SW_L0CS), SW_LINEAR);
          const float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, i, ch, 0, 0}, t1, SW_L0CS), SW_LINEAR);
          wy_st_bf128_f(t2, (int5){0, x, tok0 + i, 0, 0}, a.v1 + b.v1, a.v2 + b.v2);
        }
      }
    }
  }
}
