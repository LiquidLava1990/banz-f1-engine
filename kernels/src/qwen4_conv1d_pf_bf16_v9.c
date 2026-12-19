// SPDX-License-Identifier: Apache-2.0
// Zero-spill, latency-hidden 2-token QUAD causal depthwise Conv1D (k=4, optional SiLU) for Qwen4 prefill.
// Hoists float128 w[0..3] in VRF/VLM once per chunk, converts each input token ONCE, uses Q4 exact / q2nr / b2 QUAD.
// CONV_MODE: 0 = Q4_SIGMOID_F32_QUAD_EXACT (0 ULP), 1 = exact exp + quad 2NR, 2 = base2 deg-5 + quad 2NR (0 BF16 diff).

#include "../common/tpc_math_safe.h"
#include "q4_sigmoid_exact.h"

#ifndef CONV_MODE
#define CONV_MODE 0
#endif

#define CV_E2_C0 1.000000075f
#define CV_E2_C1 6.931472067e-01f
#define CV_E2_C2 2.402210736e-01f
#define CV_E2_C3 5.550327214e-02f
#define CV_E2_C4 9.676037098e-03f
#define CV_E2_C5 1.340043216e-03f
#define CV_R2_C0 2.142748368f
#define CV_R2_C1 -1.484414822f
#define CV_R2_C2 3.330444827e-01f

#define CV_SIG_QUAD_Q2(x0, x1, x2, x3, o0, o1, o2, o3) do { \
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
  float64 _y0=v_f32_mac_b(_d0,v_f32_mac_b(_d0,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y1=v_f32_mac_b(_d1,v_f32_mac_b(_d1,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y2=v_f32_mac_b(_d2,v_f32_mac_b(_d2,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y3=v_f32_mac_b(_d3,v_f32_mac_b(_d3,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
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

#define CV_SIG_QUAD_B2(x0, x1, x2, x3, o0, o1, o2, o3) do { \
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
  const float64 _p0=v_f32_mac_b(_s0,v_f32_mac_b(_s0,v_f32_mac_b(_f0,CV_E2_C5,CV_E2_C4,0),v_f32_mac_b(_f0,CV_E2_C3,CV_E2_C2,0),0),v_f32_mac_b(_f0,CV_E2_C1,CV_E2_C0,0),0); \
  const float64 _p1=v_f32_mac_b(_s1,v_f32_mac_b(_s1,v_f32_mac_b(_f1,CV_E2_C5,CV_E2_C4,0),v_f32_mac_b(_f1,CV_E2_C3,CV_E2_C2,0),0),v_f32_mac_b(_f1,CV_E2_C1,CV_E2_C0,0),0); \
  const float64 _p2=v_f32_mac_b(_s2,v_f32_mac_b(_s2,v_f32_mac_b(_f2,CV_E2_C5,CV_E2_C4,0),v_f32_mac_b(_f2,CV_E2_C3,CV_E2_C2,0),0),v_f32_mac_b(_f2,CV_E2_C1,CV_E2_C0,0),0); \
  const float64 _p3=v_f32_mac_b(_s3,v_f32_mac_b(_s3,v_f32_mac_b(_f3,CV_E2_C5,CV_E2_C4,0),v_f32_mac_b(_f3,CV_E2_C3,CV_E2_C2,0),0),v_f32_mac_b(_f3,CV_E2_C1,CV_E2_C0,0),0); \
  const float64 _e0=v_f32_sel_less_f32_b(_in0,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p0,v_i32_shl_b(_n0,23))); \
  const float64 _e1=v_f32_sel_less_f32_b(_in1,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p1,v_i32_shl_b(_n1,23))); \
  const float64 _e2=v_f32_sel_less_f32_b(_in2,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p2,v_i32_shl_b(_n2,23))); \
  const float64 _e3=v_f32_sel_less_f32_b(_in3,-87.33654022f,0.0f,(float64)v_i32_add_b((int64)_p3,v_i32_shl_b(_n3,23))); \
  const float64 _d0=1.0f+_e0,_d1=1.0f+_e1,_d2=1.0f+_e2,_d3=1.0f+_e3; \
  float64 _y0=v_f32_mac_b(_d0,v_f32_mac_b(_d0,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y1=v_f32_mac_b(_d1,v_f32_mac_b(_d1,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y2=v_f32_mac_b(_d2,v_f32_mac_b(_d2,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
  float64 _y3=v_f32_mac_b(_d3,v_f32_mac_b(_d3,CV_R2_C2,CV_R2_C1,0),CV_R2_C0,0); \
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

static inline bfloat128 load_bf16(tensor t, int5 coord, int valid) {
  return (valid == 128) ? v_bf16_ld_tnsr_b(coord, t)
                        : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0);
}

static inline void store_f32_as_bf16(tensor t, int5 coord, float128 val, int valid) {
  const bfloat128 out = convert_float128_to_bfloat128(val, SW_RHNE);
  if (valid == 128) v_bf16_st_tnsr(coord, t, out);
  else              v_bf16_st_tnsr_partial(coord, t, out, (char)(valid - 1), 0);
}

void main(tensor in_x, tensor weight, tensor conv_state_in, tensor out_y,
          int apply_silu, int has_init_state, int t_chunk, int channels) {
  const int T = get_dim_size(in_x, 1);
  if (T <= 0 || channels <= 0 || t_chunk <= 0) return;
  bfloat128 w_vlm[4];
  bfloat128 s_vlm[3];
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  for (int c_tile = begin[0]; c_tile < end[0]; ++c_tile) {
    const int c0 = c_tile * 128;
    const int valid = s_i32_min(128, channels - c0);
    if (valid <= 0) continue;
    w_vlm[0] = load_bf16(weight, (int5){c0, 0, 0, 0, 0}, valid);
    w_vlm[1] = load_bf16(weight, (int5){c0, 1, 0, 0, 0}, valid);
    w_vlm[2] = load_bf16(weight, (int5){c0, 2, 0, 0, 0}, valid);
    w_vlm[3] = load_bf16(weight, (int5){c0, 3, 0, 0, 0}, valid);

    for (int tc = begin[1]; tc < end[1]; ++tc) {
      const int t_start = tc * t_chunk;
      if (t_start >= T) continue;
      const int t_end = s_i32_min(t_start + t_chunk, T);
      bfloat128 sb0 = (bfloat128)0, sb1 = (bfloat128)0, sb2 = (bfloat128)0;
      if (t_start >= 3) {
        sb0 = load_bf16(in_x, (int5){c0, t_start - 3, 0, 0, 0}, valid);
        sb1 = load_bf16(in_x, (int5){c0, t_start - 2, 0, 0, 0}, valid);
        sb2 = load_bf16(in_x, (int5){c0, t_start - 1, 0, 0, 0}, valid);
      } else if (has_init_state != 0) {
        if (t_start == 0) {
          sb0 = load_bf16(conv_state_in, (int5){c0, 0, 0, 0, 0}, valid);
          sb1 = load_bf16(conv_state_in, (int5){c0, 1, 0, 0, 0}, valid);
          sb2 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
        } else if (t_start == 1) {
          sb0 = load_bf16(conv_state_in, (int5){c0, 1, 0, 0, 0}, valid);
          sb1 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
        } else {
          sb0 = load_bf16(conv_state_in, (int5){c0, 2, 0, 0, 0}, valid);
          sb1 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 1, 0, 0, 0}, valid);
        }
      } else {
        if (t_start == 1) sb2 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
        else if (t_start == 2) {
          sb1 = load_bf16(in_x, (int5){c0, 0, 0, 0, 0}, valid);
          sb2 = load_bf16(in_x, (int5){c0, 1, 0, 0, 0}, valid);
        }
      }
      s_vlm[0] = sb0; s_vlm[1] = sb1; s_vlm[2] = sb2;
      int t = t_start;
      if (valid == 128 && apply_silu != 0) {
        const float128 w0 = v_convert_bf16_to_f32_all_b(w_vlm[0]);
        const float128 w1 = v_convert_bf16_to_f32_all_b(w_vlm[1]);
        const float128 w2 = v_convert_bf16_to_f32_all_b(w_vlm[2]);
        const float128 w3 = v_convert_bf16_to_f32_all_b(w_vlm[3]);
        #pragma clang loop unroll(disable)
        for (; t + 1 < t_end; t += 2) {
          const bfloat128 x0b = v_bf16_ld_tnsr_b((int5){c0, t,     0, 0, 0}, in_x, SW_L0CS);
          const bfloat128 x1b = v_bf16_ld_tnsr_b((int5){c0, t + 1, 0, 0, 0}, in_x, SW_L0CS);
          const float128 f0 = v_convert_bf16_to_f32_all_b(s_vlm[0]);
          const float128 f1 = v_convert_bf16_to_f32_all_b(s_vlm[1]);
          const float128 f2 = v_convert_bf16_to_f32_all_b(s_vlm[2]);
          const float128 f3 = v_convert_bf16_to_f32_all_b(x0b);
          const float128 f4 = v_convert_bf16_to_f32_all_b(x1b);
          s_vlm[0] = s_vlm[2];
          s_vlm[1] = x0b;
          s_vlm[2] = x1b;
          float64 a0 = v_f32_mac_b(f0.v1, w0.v1, (float64)0.0f, 0);
          float64 a1 = v_f32_mac_b(f0.v2, w0.v2, (float64)0.0f, 0);
          float64 b0 = v_f32_mac_b(f1.v1, w0.v1, (float64)0.0f, 0);
          float64 b1 = v_f32_mac_b(f1.v2, w0.v2, (float64)0.0f, 0);
          a0 = v_f32_mac_b(f1.v1, w1.v1, a0, 0); a1 = v_f32_mac_b(f1.v2, w1.v2, a1, 0);
          b0 = v_f32_mac_b(f2.v1, w1.v1, b0, 0); b1 = v_f32_mac_b(f2.v2, w1.v2, b1, 0);
          a0 = v_f32_mac_b(f2.v1, w2.v1, a0, 0); a1 = v_f32_mac_b(f2.v2, w2.v2, a1, 0);
          b0 = v_f32_mac_b(f3.v1, w2.v1, b0, 0); b1 = v_f32_mac_b(f3.v2, w2.v2, b1, 0);
          a0 = v_f32_mac_b(f3.v1, w3.v1, a0, 0); a1 = v_f32_mac_b(f3.v2, w3.v2, a1, 0);
          b0 = v_f32_mac_b(f4.v1, w3.v1, b0, 0); b1 = v_f32_mac_b(f4.v2, w3.v2, b1, 0);
          float64 sig0, sig1, sig2, sig3;
#if CONV_MODE == 2
          CV_SIG_QUAD_B2(a0, a1, b0, b1, sig0, sig1, sig2, sig3);
#elif CONV_MODE == 1
          CV_SIG_QUAD_Q2(a0, a1, b0, b1, sig0, sig1, sig2, sig3);
#else
          Q4_SIGMOID_F32_QUAD_EXACT(a0, a1, b0, b1, sig0, sig1, sig2, sig3);
#endif
          v_bf16_st_tnsr((int5){c0, t,     0, 0, 0}, out_y,
                         convert_float128_to_bfloat128((float128){a0 * sig0, a1 * sig1}, SW_RHNE));
          v_bf16_st_tnsr((int5){c0, t + 1, 0, 0, 0}, out_y,
                         convert_float128_to_bfloat128((float128){b0 * sig2, b1 * sig3}, SW_RHNE));
        }
      }
      for (; t < t_end; ++t) {
        const bfloat128 xtb = load_bf16(in_x, (int5){c0, t, 0, 0, 0}, valid);
        const float128 w0 = v_convert_bf16_to_f32_all_b(w_vlm[0]);
        const float128 w1 = v_convert_bf16_to_f32_all_b(w_vlm[1]);
        const float128 w2 = v_convert_bf16_to_f32_all_b(w_vlm[2]);
        const float128 w3 = v_convert_bf16_to_f32_all_b(w_vlm[3]);
        const float128 s0 = v_convert_bf16_to_f32_all_b(s_vlm[0]);
        const float128 s1 = v_convert_bf16_to_f32_all_b(s_vlm[1]);
        const float128 s2 = v_convert_bf16_to_f32_all_b(s_vlm[2]);
        const float128 xt = v_convert_bf16_to_f32_all_b(xtb);
        float64 y0 = v_f32_mac_b(s0.v1, w0.v1, (float64)0.0f, 0);
        float64 y1 = v_f32_mac_b(s0.v2, w0.v2, (float64)0.0f, 0);
        y0 = v_f32_mac_b(s1.v1, w1.v1, y0, 0); y1 = v_f32_mac_b(s1.v2, w1.v2, y1, 0);
        y0 = v_f32_mac_b(s2.v1, w2.v1, y0, 0); y1 = v_f32_mac_b(s2.v2, w2.v2, y1, 0);
        y0 = v_f32_mac_b(xt.v1, w3.v1, y0, 0); y1 = v_f32_mac_b(xt.v2, w3.v2, y1, 0);
        if (apply_silu != 0) {
          y0 = y0 * tpc_sigmoid_f32_safe(y0);
          y1 = y1 * tpc_sigmoid_f32_safe(y1);
        }
        store_f32_as_bf16(out_y, (int5){c0, t, 0, 0, 0}, (float128){y0, y1}, valid);
        s_vlm[0] = s_vlm[1]; s_vlm[1] = s_vlm[2]; s_vlm[2] = xtb;
      }
    }
  }
}

