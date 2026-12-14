// SPDX-License-Identifier: Apache-2.0
// Recompute selected gate/up columns in panel order using C2 KxN weights.
// One task per original route, with positive activation
// and block scales. Factor out the scales only after the BF16 boundary.
// Low and high halves of a load cover two consecutive K128 panels.
#include "../common/tpc_math_safe.h"
#ifndef BANZ_GATE_SCALE_PITCH
#define BANZ_GATE_SCALE_PITCH 1
#endif
#define PAIR_DG(x,j) v_f32_mov_dual_group_all_b(x,0xffffffffu,j,j,j+2,j+2,MkWrA(3,3,3,3),0)
#define DG(x,j) v_f32_mov_dual_group_all_b(x,0xffffffffu,j,j,j,j,MkWrA(3,3,3,3),0)
#define SWAP(x) v_f32_mov_group_b(x,0xffffffffu,SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,x)
// Dual groups [A,C,A,C] and [B,D,B,D] keep both K128 panels in flight.
// Add adjacent banks before exchanging the two partial sums in each panel.
// Lane zero of dual groups 0 and 2 feeds the ordered scale FMAs below.
#define INTERLEAVE(A,C,J) v_f32_mov_dual_group_all_b(C,0xffffffffu,J,J,J+2,J+2,MkWrA(0,3,0,3),PAIR_DG(A,J))
#define PAIR_SUM() _Pragma("clang loop unroll(full)") \
for(int l=0;l<8;++l){ \
    ac+=v_f32_shuffle_b(x_ac,(uchar256)(0x80+l),0,0); \
    bd+=v_f32_shuffle_b(x_bd,(uchar256)(0x80+l),0,0); \
}
#define PACK_SUM(J) { \
    float64 x_ac=INTERLEAVE(prod.v1,prod.v3,J); \
    float64 x_bd=INTERLEAVE(prod.v2,prod.v4,J); \
    PAIR_SUM() \
    x_ac=SWAP(x_ac); x_bd=SWAP(x_bd); \
    PAIR_SUM() \
}

void main(tensor activation,tensor weight,tensor routes,tensor scales,tensor act,tensor flags,tensor dots) {
    const int5 beg=get_index_space_offset(), end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
#ifdef BANZ_GATE_SCHEDULED
    for(int task=beg[0];task<end[0];++task){
        // Each task encodes the physical MME row and the original route.
        const unsigned pair=s_u32_ld_g(gen_addr((int5){0,task,0,0,0},routes));
        const int row=pair&255,r=pair>>8;
        const int expert=s_i32_ld_g(gen_addr((int5){1,task,0,0,0},routes));
        unsigned low=s_u32_ld_g(gen_addr((int5){64,r,0,0,0},flags));
        unsigned high=s_u32_ld_g(gen_addr((int5){96,r,0,0,0},flags));
        if(!(low|high))continue;
#else
    for(int r=beg[0];r<end[0];++r){
        unsigned low=s_u32_ld_g(gen_addr((int5){64,r,0,0,0},flags));
        unsigned high=s_u32_ld_g(gen_addr((int5){96,r,0,0,0},flags));
        if(!(low|high))continue;
        int row=s_i32_ld_g(gen_addr((int5){0,r,0,0,0},routes));
        int expert=s_i32_ld_g(gen_addr((int5){1,r,0,0,0},routes));
#endif
        float xs=s_f32_ld_g(gen_addr((int5){r>>3,0,0,0,0},act));
        while(low|high){
            int bank=low?0:32;
            unsigned lane=s_u32_find_first(low?low:high,SW_FIND_ONE|SW_LSB)+bank;
            if(low)low&=low-1;else high&=high-1;
            unsigned bits=s_u32_ld_g(gen_addr((int5){lane,r,0,0,0},flags));
            while(bits){
                unsigned j=s_u32_find_first(bits,SW_FIND_ONE|SW_LSB);
                bits&=bits-1;
                int col=expert*1024+j*64+lane;
                float ws=s_f32_ld_g(gen_addr((int5){j>>1,BANZ_GATE_SCALE_PITCH*expert,0,0,0},scales));
                float64 inv=tpc_rcp_nonneg_f32((float64)(xs*ws));
                float64 acc=0;
                #pragma clang loop unroll(disable)
                for(int p=0;p<16;++p){
                    minifloat256 x=(minifloat256)v_u8_ld_tnsr_b((int5){256*p,row,0,0,0},activation,0);
#ifdef BANZ_GATE_NXK
                    // One 6 MiB expert stride spans 1536 contiguous K4096 rows.
                    uchar256 w=v_u8_ld_tnsr_b((int5){256*p,(col>>10)*1536+(col&1023),0,0,0},weight,0);
#else
                    uchar256 w=0;
                    #pragma clang loop unroll_count(8)
                    for(int u=0;u<256;++u)
                        w=v_u8_ld_tnsr_partial_b((int5){col&1023,(col>>10)*6144+p*256+u,0,0,0},weight,0,(char)u,0,w);
#endif
                    float256 prod=v_f8_mac_acc32_b(x,(minifloat256)w,(float256){0,0,0,0},0);
                    float64 ac=0,bd=0;
                    PACK_SUM(0)
                    PACK_SUM(1)
                    float64 pairs=ac+bd;
                    float64 sum=pairs+v_f32_mov_dual_group_all_b(pairs,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),0);
                    acc=v_f32_mac_b(DG(sum,0),ws,acc,0);
                    acc=v_f32_mac_b(DG(sum,2),ws,acc,0);
                }
                uint64 v=(uint64)(acc*xs);
                float64 rounded=(float64)((v+32767u+((v>>16)&1u))&0xffff0000u);
                v_f32_st_tnsr_partial((int5){col&1023,row,0,0,0},dots,rounded*inv,0,0);
            }
        }
    }
}
