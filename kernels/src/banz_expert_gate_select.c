// SPDX-License-Identifier: Apache-2.0
// C2 GLM gate/up epilogue for grouped FP32 MME output. Diagnostic only.
// Input scalars are indexed by token. Output rows keep original route order.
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

// Empirical 1/4 raw-dot window, not a proof for arbitrary weights.
static inline float64 rb(float64 x){
    uint64 v=(uint64)x;
    return (float64)((v+32767u+((v>>16)&1u))&0xffff0000u);
}
static inline uint64 quant(float64 x){
    float64 a=v_f32_abs_b(rb(x));
    // Subnormal spacing is 2^-9. Bias by the first normal value so
    // rounding uses the same three fraction bits down to zero.
    uint64 code=v_u32_sel_less_f32_b(a,0.015625f,(uint64)(a+0.015625f)-0x00800000u,(uint64)a);
    return ((code+524287u+((code>>20)&1u))>>20)|(((uint64)x)>>31<<12);
}
static __local__ float64 lower[8],upper[8];
void main(tensor dots,tensor routes,tensor scales,tensor act,tensor flags){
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
        uint64 possible=0;
        float64 floor_max=0,ceil_max=0;
        #pragma clang loop unroll(disable)
        for(int j=0;j<8;++j){
            float gs=s_f32_ld_g(gen_addr((int5){j>>1,BANZ_GATE_SCALE_PITCH*expert,0,0,0},scales));
            float us=s_f32_ld_g(gen_addr((int5){4+(j>>1),BANZ_GATE_SCALE_PITCH*expert,0,0,0},scales));
            float64 g=v_f32_ld_tnsr_b((int5){64*j,row,0,0,0},dots);
            float64 u=v_f32_ld_tnsr_b((int5){512+64*j,row,0,0,0},dots);
            float64 gl=v_f32_min_b(rb((g-0.25f)*gs*xs),10.0f);
            float64 gh=v_f32_min_b(rb((g+0.25f)*gs*xs),10.0f);
            float64 ul=v_f32_min_b(v_f32_max_b(rb((u-0.25f)*us*xs),-10.0f),10.0f);
            float64 uh=v_f32_min_b(v_f32_max_b(rb((u+0.25f)*us*xs),-10.0f),10.0f);
            possible|=v_u32_sel_eq_f32_b(gl,gh,(uint64)0,(uint64)(1u<<j));
            possible|=v_u32_sel_eq_f32_b(ul,uh,(uint64)0,(uint64)(256u<<j));
            float64 a=gl*tpc_sigmoid_f32_safe(gl),b=gh*tpc_sigmoid_f32_safe(gh);
            float64 lo=v_f32_min_b(v_f32_min_b(a*ul,a*uh),v_f32_min_b(b*ul,b*uh));
            float64 hi=v_f32_max_b(v_f32_max_b(a*ul,a*uh),v_f32_max_b(b*ul,b*uh));
            lower[j]=lo;upper[j]=hi;
            ceil_max=v_f32_max_b(ceil_max,v_f32_max_b(-lo,hi));
            floor_max=v_f32_max_b(floor_max,v_f32_max_b(lo,-hi));
        }
        // Repairing the largest activation can change the FP8 scale
        // for every other column. Test both possible scale extremes.
        float64 mx=f8gu_reduce_max_f32(floor_max);
        float64 inv=tpc_rcp_nonneg_f32(v_f32_max_b(mx*(1.0f/240.0f),1.0e-12f));
        float64 low_inv=tpc_rcp_nonneg_f32(v_f32_max_b(f8gu_reduce_max_f32(ceil_max)*(1.0f/240.0f),1.0e-12f));
        uint64 bits=0;
        #pragma clang loop unroll(disable)
        for(int j=0;j<8;++j){
            float64 l=lower[j],h=upper[j];
            uint64 mask=possible&(257u<<j);
            bits|=v_u32_sel_eq_u32_b(quant(v_f32_min_b(l*inv,l*low_inv)),quant(v_f32_max_b(h*inv,h*low_inv)),(uint64)0,mask);
            bits|=v_u32_sel_less_f32_b(v_f32_max_b(-l,h),mx,(uint64)0,mask);
        }
        v_u32_st_tnsr((int5){0,r,0,0,0},flags,bits,0);

        uint64 lanes=read_lane_id_4b_b();
        uint64 active=v_u32_sel_eq_u32_b(bits,0,(uint64)0,((uint64)1<<(lanes&31)));
        active|=v_u32_mov_dual_group_all_b(active,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),0);
        active|=v_u32_mov_group_b(active,0xffffffffu,SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,active);
        bits|=v_u32_mov_dual_group_all_b(bits,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),0);
        bits|=v_u32_mov_group_b(bits,0xffffffffu,SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,bits);
        active=v_u32_mov_dual_group_all_b(bits,0xffffffffu,0,1,2,3,MkWrA(0,3,0,3),active);
        uint64 summary=active;
        #pragma clang loop unroll(full)
        for(int u=1;u<8;++u)summary|=v_u32_shuffle_b(active,(uchar256)(0x80+u),0,0);
        v_u32_st_tnsr((int5){64,r,0,0,0},flags,summary,0);
    }
}
