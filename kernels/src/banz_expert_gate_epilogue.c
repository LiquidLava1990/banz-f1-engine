// SPDX-License-Identifier: Apache-2.0
// C2 GLM gate/up epilogue for grouped FP32 MME output. Diagnostic only.
// Input scalars are indexed by token. Output scales always use route order.
#include "../common/tpc_math_safe.h"
#ifndef BANZ_GATE_SCALE_PITCH
#define BANZ_GATE_SCALE_PITCH 1
#endif
#define F8GU_SWAP_GRP (SW_GROUP0_EN|SW_GROUP1_EN|SW_DUAL_GROUP0_EN|SW_DUAL_GROUP1_EN|SW_DUAL_GROUP2_EN|SW_DUAL_GROUP3_EN)
static inline float64 f8gu_reduce_max_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, F8GU_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static __local__ float64 y[8];
static inline float64 clip(float64 a){
    return v_f32_min_b(v_f32_max_b(a,-240.0f),240.0f);
}
void main(tensor dots,tensor routes,tensor scales,tensor act,tensor mid,tensor out_scales){
    int5 start=get_index_space_offset(),end=start+get_index_space_size();
    #pragma clang loop unroll(disable)
#ifdef BANZ_GATE_SCHEDULED
    for(int task=start[0];task<end[0];++task){
        // Each task encodes the physical MME row and the original route.
        const unsigned pair=s_u32_ld_g(gen_addr((int5){0,task,0,0,0},routes));
        const int row=pair&255,r=pair>>8;
        const int expert=s_i32_ld_g(gen_addr((int5){1,task,0,0,0},routes));
#else
    for(int r=start[0];r<end[0];++r){
        const int row=s_i32_ld_g(gen_addr((int5){0,r,0,0,0},routes));
        const int expert=s_i32_ld_g(gen_addr((int5){1,r,0,0,0},routes));
#endif
        const float xs=s_f32_ld_g(gen_addr((int5){r>>3,0,0,0,0},act));
        float64 vm=0;
        #pragma clang loop unroll(disable)
        for(int j=0;j<8;++j){
            float gs=s_f32_ld_g(gen_addr((int5){j>>1,BANZ_GATE_SCALE_PITCH*expert,0,0,0},scales));
            float us=s_f32_ld_g(gen_addr((int5){4+(j>>1),BANZ_GATE_SCALE_PITCH*expert,0,0,0},scales));
            float64 g=v_f32_ld_tnsr_b((int5){64*j,row,0,0,0},dots)*gs;
            float64 u=v_f32_ld_tnsr_b((int5){512+64*j,row,0,0,0},dots)*us;
            float128 bf=v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){g*xs,u*xs},SW_RHNE));
            g=v_f32_min_b(bf.v1,10.0f);
            u=v_f32_min_b(v_f32_max_b(bf.v2,-10.0f),10.0f);
            float64 v=(g*tpc_sigmoid_f32_safe(g))*u;
            y[j]=v;
            vm=v_f32_max_b(vm,v_f32_abs_b(v));
        }
        float64 scale=v_f32_max_b(f8gu_reduce_max_f32(vm)*(1.0f/240.0f),1.0e-12f);
        v_f32_st_tnsr_partial((int5){r,0,0,0,0},out_scales,scale,0,0,0);
        float64 inv=tpc_rcp_nonneg_f32(scale);
        for(int i=0;i<8;i+=4){
            bfloat128 a=convert_float128_to_bfloat128((float128){clip(y[i]*inv),clip(y[i+1]*inv)},SW_LINEAR|SW_RHNE);
            bfloat128 b=convert_float128_to_bfloat128((float128){clip(y[i+2]*inv),clip(y[i+3]*inv)},SW_LINEAR|SW_RHNE);
            minifloat256 q=convert_bfloat256_to_minifloat256((bfloat256){a,b},SW_LINEAR|SW_RHNE|SW_CLIP_FP);
#ifdef BANZ_GATE_GROUPED
            v_u8_st_tnsr((int5){64*i,row,0,0,0},mid,(uchar256)q,0);
#else
            v_u8_st_tnsr((int5){64*i,r,0,0,0},mid,(uchar256)q,0);
#endif
        }
    }
}
