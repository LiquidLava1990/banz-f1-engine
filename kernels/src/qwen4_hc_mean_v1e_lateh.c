// SPDX-License-Identifier: Apache-2.0
// Zero-spill, latency-hidden 4-vector QUAD Qwen4 HC gated mean4 kernel v1e.
// Keeps `for (int half = 0; half < 2; ++half)` with unroll(disable) so LLVM runs 1 QUAD (4 vectors)
// per half WITHOUT hoisting half 1's loads across half 0's sigmoid -> target st_lv=0, low NOPs!
// Mode HC_SIG_MODE: 0 = exact magic+3NR, 1 = exact exp + quad 2NR, 2 = base2 deg-5 + quad 2NR (0 BF16 diff).

#include "../common/tpc_math_safe.h"
#include "q4_sigmoid_exact.h"

#ifndef HC_SIG_MODE
#define HC_SIG_MODE 0
#endif

#define HC_E2_C0 1.000000075f
#define HC_E2_C1 6.931472067e-01f
#define HC_E2_C2 2.402210736e-01f
#define HC_E2_C3 5.550327214e-02f
#define HC_E2_C4 9.676037098e-03f
#define HC_E2_C5 1.340043216e-03f
#define HC_R2_C0 2.142748368f
#define HC_R2_C1 -1.484414822f
#define HC_R2_C2 3.330444827e-01f

#define HC_SIG_QUAD_Q2(x0, x1, x2, x3, o0, o1, o2, o3) do { \
  const float64 _sx0=(x0),_sx1=(x1),_sx2=(x2),_sx3=(x3); \
  const uint64 _ab0=(uint64)_sx0&0x7fffffffu,_ab1=(uint64)_sx1&0x7fffffffu; \
  const uint64 _ab2=(uint64)_sx2&0x7fffffffu,_ab3=(uint64)_sx3&0x7fffffffu; \
  const float64 _in0=-(float64)_ab0,_in1=-(float64)_ab1,_in2=-(float64)_ab2,_in3=-(float64)_ab3; \
  const float64 _x0=v_f32_max_b(_in0,-87.33654022f),_x1=v_f32_max_b(_in1,-87.33654022f); \
  const float64 _x2=v_f32_max_b(_in2,-87.33654022f),_x3=v_f32_max_b(_in3,-87.33654022f); \
  int64 _n0=v_convert_f32_to_i32_b(_x0*TPC_LOG2E_F32,SW_RHNE),_n1=v_convert_f32_to_i32_b(_x1*TPC_LOG2E_F32,SW_RHNE); \
  int64 _n2=v_convert_f32_to_i32_b(_x2*TPC_LOG2E_F32,SW_RHNE),_n3=v_convert_f32_to_i32_b(_x3*TPC_LOG2E_F32,SW_RHNE); \
  const float64 _nf0=v_convert_i32_to_f32_b(_n0,SW_RHNE),_nf1=v_convert_i32_to_f32_b(_n1,SW_RHNE); \
  const float64 _nf2=v_convert_i32_to_f32_b(_n2,SW_RHNE),_nf3=v_convert_i32_to_f32_b(_n3,SW_RHNE); \
  float64 _r0=v_f32_mac_b(_nf0,-TPC_LN2_HI_F32,_x0,0),_r1=v_f32_mac_b(_nf1,-TPC_LN2_HI_F32,_x1,0); \
  float64 _r2=v_f32_mac_b(_nf2,-TPC_LN2_HI_F32,_x2,0),_r3=v_f32_mac_b(_nf3,-TPC_LN2_HI_F32,_x3,0); \
  _r0=v_f32_mac_b(_nf0,-TPC_LN2_LO_F32,_r0,0);_r1=v_f32_mac_b(_nf1,-TPC_LN2_LO_F32,_r1,0); \
  _r2=v_f32_mac_b(_nf2,-TPC_LN2_LO_F32,_r2,0);_r3=v_f32_mac_b(_nf3,-TPC_LN2_LO_F32,_r3,0); \
  _n0=v_i32_shl_b(_n0,23);_n1=v_i32_shl_b(_n1,23);_n2=v_i32_shl_b(_n2,23);_n3=v_i32_shl_b(_n3,23); \
  const float64 _s0=_r0*_r0,_s1=_r1*_r1,_s2=_r2*_r2,_s3=_r3*_r3; \
  const float64 _f0=_s0*_s0,_f1=_s1*_s1,_f2=_s2*_s2,_f3=_s3*_s3; \
  const float64 _a0=v_f32_mac_b(_s0,1.3875052100e-03f,_r0*8.3728292957e-03f+4.1667692363e-02f,0); \
  const float64 _a1=v_f32_mac_b(_s1,1.3875052100e-03f,_r1*8.3728292957e-03f+4.1667692363e-02f,0); \
  const float64 _a2=v_f32_mac_b(_s2,1.3875052100e-03f,_r2*8.3728292957e-03f+4.1667692363e-02f,0); \
  const float64 _a3=v_f32_mac_b(_s3,1.3875052100e-03f,_r3*8.3728292957e-03f+4.1667692363e-02f,0); \
  float64 _b0=v_f32_mac_b(_s0,_r0*1.6666479409e-01f+4.9999994040e-01f,_r0+1.0f,0); \
  float64 _b1=v_f32_mac_b(_s1,_r1*1.6666479409e-01f+4.9999994040e-01f,_r1+1.0f,0); \
  float64 _b2=v_f32_mac_b(_s2,_r2*1.6666479409e-01f+4.9999994040e-01f,_r2+1.0f,0); \
  float64 _b3=v_f32_mac_b(_s3,_r3*1.6666479409e-01f+4.9999994040e-01f,_r3+1.0f,0); \
  _b0=v_f32_mac_b(_f0,_a0,_b0,0);_b1=v_f32_mac_b(_f1,_a1,_b1,0); \
  _b2=v_f32_mac_b(_f2,_a2,_b2,0);_b3=v_f32_mac_b(_f3,_a3,_b3,0); \
  const float64 _e0=v_f32_sel_less_f32_b(_in0,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_b0,_n0)); \
  const float64 _e1=v_f32_sel_less_f32_b(_in1,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_b1,_n1)); \
  const float64 _e2=v_f32_sel_less_f32_b(_in2,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_b2,_n2)); \
  const float64 _e3=v_f32_sel_less_f32_b(_in3,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_b3,_n3)); \
  const float64 _d0=1.0f+_e0,_d1=1.0f+_e1,_d2=1.0f+_e2,_d3=1.0f+_e3; \
  float64 _y0=v_f32_mac_b(_d0,v_f32_mac_b(_d0,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y1=v_f32_mac_b(_d1,v_f32_mac_b(_d1,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y2=v_f32_mac_b(_d2,v_f32_mac_b(_d2,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y3=v_f32_mac_b(_d3,v_f32_mac_b(_d3,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  _y0=v_f32_mac_b(_y0,1.0f-_d0*_y0,_y0,0);_y1=v_f32_mac_b(_y1,1.0f-_d1*_y1,_y1,0); \
  _y2=v_f32_mac_b(_y2,1.0f-_d2*_y2,_y2,0);_y3=v_f32_mac_b(_y3,1.0f-_d3*_y3,_y3,0); \
  _y0=v_f32_mac_b(_y0,1.0f-_d0*_y0,_y0,0);_y1=v_f32_mac_b(_y1,1.0f-_d1*_y1,_y1,0); \
  _y2=v_f32_mac_b(_y2,1.0f-_d2*_y2,_y2,0);_y3=v_f32_mac_b(_y3,1.0f-_d3*_y3,_y3,0); \
  const float64 _o0r=v_f32_sel_geq_f32_b(_sx0,0.0f,_y0,_e0*_y0); \
  const float64 _o1r=v_f32_sel_geq_f32_b(_sx1,0.0f,_y1,_e1*_y1); \
  const float64 _o2r=v_f32_sel_geq_f32_b(_sx2,0.0f,_y2,_e2*_y2); \
  const float64 _o3r=v_f32_sel_geq_f32_b(_sx3,0.0f,_y3,_e3*_y3); \
  (o0)=v_f32_sel_grt_u32_b(_ab0,0x7f800000u,_sx0,_o0r); \
  (o1)=v_f32_sel_grt_u32_b(_ab1,0x7f800000u,_sx1,_o1r); \
  (o2)=v_f32_sel_grt_u32_b(_ab2,0x7f800000u,_sx2,_o2r); \
  (o3)=v_f32_sel_grt_u32_b(_ab3,0x7f800000u,_sx3,_o3r); \
} while (0)

#define HC_SIG_QUAD_B2(x0, x1, x2, x3, o0, o1, o2, o3) do { \
  const float64 _sx0=(x0),_sx1=(x1),_sx2=(x2),_sx3=(x3); \
  const uint64 _ab0=(uint64)_sx0&0x7fffffffu,_ab1=(uint64)_sx1&0x7fffffffu; \
  const uint64 _ab2=(uint64)_sx2&0x7fffffffu,_ab3=(uint64)_sx3&0x7fffffffu; \
  const float64 _in0=-(float64)_ab0,_in1=-(float64)_ab1,_in2=-(float64)_ab2,_in3=-(float64)_ab3; \
  const float64 _t0=v_f32_max_b(_in0,-87.33654022f)*TPC_LOG2E_F32; \
  const float64 _t1=v_f32_max_b(_in1,-87.33654022f)*TPC_LOG2E_F32; \
  const float64 _t2=v_f32_max_b(_in2,-87.33654022f)*TPC_LOG2E_F32; \
  const float64 _t3=v_f32_max_b(_in3,-87.33654022f)*TPC_LOG2E_F32; \
  int64 _n0=v_convert_f32_to_i32_b(_t0,SW_RHNE),_n1=v_convert_f32_to_i32_b(_t1,SW_RHNE); \
  int64 _n2=v_convert_f32_to_i32_b(_t2,SW_RHNE),_n3=v_convert_f32_to_i32_b(_t3,SW_RHNE); \
  const float64 _f0=_t0-v_convert_i32_to_f32_b(_n0,SW_RHNE),_f1=_t1-v_convert_i32_to_f32_b(_n1,SW_RHNE); \
  const float64 _f2=_t2-v_convert_i32_to_f32_b(_n2,SW_RHNE),_f3=_t3-v_convert_i32_to_f32_b(_n3,SW_RHNE); \
  const float64 _s0=_f0*_f0,_s1=_f1*_f1,_s2=_f2*_f2,_s3=_f3*_f3; \
  const float64 _p0=v_f32_mac_b(_s0,v_f32_mac_b(_s0,v_f32_mac_b(_f0,HC_E2_C5,HC_E2_C4,0),v_f32_mac_b(_f0,HC_E2_C3,HC_E2_C2,0),0),v_f32_mac_b(_f0,HC_E2_C1,HC_E2_C0,0),0); \
  const float64 _p1=v_f32_mac_b(_s1,v_f32_mac_b(_s1,v_f32_mac_b(_f1,HC_E2_C5,HC_E2_C4,0),v_f32_mac_b(_f1,HC_E2_C3,HC_E2_C2,0),0),v_f32_mac_b(_f1,HC_E2_C1,HC_E2_C0,0),0); \
  const float64 _p2=v_f32_mac_b(_s2,v_f32_mac_b(_s2,v_f32_mac_b(_f2,HC_E2_C5,HC_E2_C4,0),v_f32_mac_b(_f2,HC_E2_C3,HC_E2_C2,0),0),v_f32_mac_b(_f2,HC_E2_C1,HC_E2_C0,0),0); \
  const float64 _p3=v_f32_mac_b(_s3,v_f32_mac_b(_s3,v_f32_mac_b(_f3,HC_E2_C5,HC_E2_C4,0),v_f32_mac_b(_f3,HC_E2_C3,HC_E2_C2,0),0),v_f32_mac_b(_f3,HC_E2_C1,HC_E2_C0,0),0); \
  const float64 _e0=v_f32_sel_less_f32_b(_in0,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p0,v_i32_shl_b(_n0,23))); \
  const float64 _e1=v_f32_sel_less_f32_b(_in1,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p1,v_i32_shl_b(_n1,23))); \
  const float64 _e2=v_f32_sel_less_f32_b(_in2,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p2,v_i32_shl_b(_n2,23))); \
  const float64 _e3=v_f32_sel_less_f32_b(_in3,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p3,v_i32_shl_b(_n3,23))); \
  const float64 _d0=1.0f+_e0,_d1=1.0f+_e1,_d2=1.0f+_e2,_d3=1.0f+_e3; \
  float64 _y0=v_f32_mac_b(_d0,v_f32_mac_b(_d0,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y1=v_f32_mac_b(_d1,v_f32_mac_b(_d1,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y2=v_f32_mac_b(_d2,v_f32_mac_b(_d2,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  float64 _y3=v_f32_mac_b(_d3,v_f32_mac_b(_d3,HC_R2_C2,HC_R2_C1,0),HC_R2_C0,0); \
  _y0=v_f32_mac_b(_y0,1.0f-_d0*_y0,_y0,0);_y1=v_f32_mac_b(_y1,1.0f-_d1*_y1,_y1,0); \
  _y2=v_f32_mac_b(_y2,1.0f-_d2*_y2,_y2,0);_y3=v_f32_mac_b(_y3,1.0f-_d3*_y3,_y3,0); \
  _y0=v_f32_mac_b(_y0,1.0f-_d0*_y0,_y0,0);_y1=v_f32_mac_b(_y1,1.0f-_d1*_y1,_y1,0); \
  _y2=v_f32_mac_b(_y2,1.0f-_d2*_y2,_y2,0);_y3=v_f32_mac_b(_y3,1.0f-_d3*_y3,_y3,0); \
  const float64 _o0r=v_f32_sel_geq_f32_b(_sx0,0.0f,_y0,_e0*_y0); \
  const float64 _o1r=v_f32_sel_geq_f32_b(_sx1,0.0f,_y1,_e1*_y1); \
  const float64 _o2r=v_f32_sel_geq_f32_b(_sx2,0.0f,_y2,_e2*_y2); \
  const float64 _o3r=v_f32_sel_geq_f32_b(_sx3,0.0f,_y3,_e3*_y3); \
  (o0)=v_f32_sel_grt_u32_b(_ab0,0x7f800000u,_sx0,_o0r); \
  (o1)=v_f32_sel_grt_u32_b(_ab1,0x7f800000u,_sx1,_o1r); \
  (o2)=v_f32_sel_grt_u32_b(_ab2,0x7f800000u,_sx2,_o2r); \
  (o3)=v_f32_sel_grt_u32_b(_ab3,0x7f800000u,_sx3,_o3r); \
} while (0)

void main(tensor a, tensor b, tensor c, tensor out, int mode, int param0, float scale) {
  (void)c;
  if (mode != 1) return;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int H = (param0 > 0) ? param0 : get_dim_size(out, 0);
  const int rows = s_i32_min(get_dim_size(out, 1),
                             s_i32_min(get_dim_size(a, 1), get_dim_size(b, 1)));
  if (H <= 0 || (H & 127) != 0 || rows <= 0 ||
      (int)get_dim_size(out, 0) < H ||
      (int)get_dim_size(a, 0) < H * 4 ||
      (int)get_dim_size(b, 0) < H * 4) return;
  const int r_end = s_i32_min(end[1], rows);
  const int t_end = s_i32_min(end[0], H >> 7);
  const int H2 = H + H;

  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < r_end; ++r) {
    #pragma clang loop unroll(disable)
    for (int tile = begin[0]; tile < t_end; ++tile) {
      const int col = tile << 7;
      float64 acc0 = (float64)0.0f, acc1 = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int hf = 0; hf < 2; ++hf) {
        const int c0 = col + (hf ? H2 : 0);
        const bfloat128 u0b = v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, a, SW_L0CS);
        const bfloat128 u1b = v_bf16_ld_tnsr_b((int5){c0 + H, r, 0, 0, 0}, a, SW_L0CS);
        const float128 u0 = v_convert_bf16_to_f32_all_b(u0b);
        const float128 u1 = v_convert_bf16_to_f32_all_b(u1b);
        float64 g00, g01, g10, g11;
#if HC_SIG_MODE == 2
        HC_SIG_QUAD_B2(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
#elif HC_SIG_MODE == 1
        HC_SIG_QUAD_Q2(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
#else
        Q4_SIGMOID_F32_QUAD_EXACT(u0.v1, u0.v2, u1.v1, u1.v2, g00, g01, g10, g11);
#endif
        const bfloat128 h0b = v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, b, SW_L0CS);
        const bfloat128 h1b = v_bf16_ld_tnsr_b((int5){c0 + H, r, 0, 0, 0}, b, SW_L0CS);
        const float128 h0 = v_convert_bf16_to_f32_all_b(h0b);
        const float128 h1 = v_convert_bf16_to_f32_all_b(h1b);
        acc0 = v_f32_mac_b(g00, h0.v1, acc0, 0);
        acc1 = v_f32_mac_b(g01, h0.v2, acc1, 0);
        acc0 = v_f32_mac_b(g10, h1.v1, acc0, 0);
        acc1 = v_f32_mac_b(g11, h1.v2, acc1, 0);
      }
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out,
          convert_float128_to_bfloat128((float128){acc0 * scale, acc1 * scale}, SW_RHNE));
    }
  }
}

