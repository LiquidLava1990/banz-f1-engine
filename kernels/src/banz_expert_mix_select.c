// SPDX-License-Identifier: Apache-2.0
// Route table entries contain grouped input row and compact expert index.
// A mask bit tags one route of one column. Each task owns 256 columns.
// Experimental 1/16 envelope. Replay only, no general error guarantee.
static inline float64 rb(float64 v){
    uint64 u=(uint64)v;
    return (float64)((u+32767u+((u>>16)&1u))&0xffff0000u);
}
// Matching packed conversions preserve the order of the two bounds.
// Keep the integer reference available for comparisons on each new pack.
#ifdef BANZ_MIX_PAIRED_BOUNDS
#define BOUNDS() \
    float128 limits; limits.v1=v-delta; limits.v2=v+delta; \
    float128 rounded=convert_bfloat128_to_float128(convert_float128_to_bfloat128(limits,SW_RHNE),0); \
    float64 l=rounded.v1,h=rounded.v2
#else
#define BOUNDS() float64 l=rb(v-delta),h=rb(v+delta)
#endif
void main(tensor dots,tensor routes,tensor scales,tensor act,tensor result,tensor flags,tensor mix,tensor residual) {
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
    for(int i=beg[0];i<end[0];++i){
        int t=i>>4;
        uint64 bits=0;
        // Reuse each route lookup across four groups and each scale across two.
        const int j=256*(i&15);
#ifdef BANZ_MIX_BF16
        float128 a0=convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){j,t,0,0,0},residual),SW_LINEAR);
        float128 a1=convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){j+128,t,0,0,0},residual),SW_LINEAR);
        float64 lo0=a0.v1,lo1=a0.v2,lo2=a1.v1,lo3=a1.v2;
#define START(Q) float64 hi##Q=lo##Q; uint64 candidates##Q=0
#else
#define START(Q) float64 lo##Q=v_f32_ld_tnsr_b((int5){j+64*Q,t,0,0,0},residual); \
                 float64 hi##Q=lo##Q; uint64 candidates##Q=0
#endif
        START(0); START(1); START(2); START(3);
        #pragma clang loop unroll(disable)
        for(int k=0;k<8;k++){
            int r=t*8+k;
            int row=s_i32_ld_g(gen_addr((int5){0,r,0,0,0},routes));
            int e=s_i32_ld_g(gen_addr((int5){1,r,0,0,0},routes));
            float a=s_f32_ld_g(gen_addr((int5){r,0,0,0,0},act));
            float w=s_f32_ld_g(gen_addr((int5){r,0,0,0,0},mix));
            float ws0=s_f32_ld_g(gen_addr((int5){j>>7,e*4,0,0,0},scales));
            float ws1=s_f32_ld_g(gen_addr((int5){(j>>7)+1,e*4,0,0,0},scales));
#define GROUP(Q,WS) { \
    float64 v=v_f32_ld_tnsr_b((int5){j+64*Q,row,0,0,0},dots)*WS*a; \
    float delta=WS*a*0.0625f; \
    BOUNDS(); \
    candidates##Q|=v_u32_sel_eq_f32_b(l,h,(uint64)0,(uint64)(1u<<(Q*8+k))); \
    lo##Q=v_f32_mac_b(l,w,lo##Q,0); \
    hi##Q=v_f32_mac_b(h,w,hi##Q,0); \
    v_f32_st_tnsr((int5){j+64*Q,r,0,0,0},result,v,0); \
}
            GROUP(0,ws0) GROUP(1,ws0) GROUP(2,ws1) GROUP(3,ws1)
        }
#define FINISH(Q) bits|=v_u32_sel_eq_f32_b(rb(lo##Q),rb(hi##Q),(uint64)0,candidates##Q)
        FINISH(0); FINISH(1); FINISH(2); FINISH(3);
        v_u32_st_tnsr((int5){0,i,0,0,0},flags,bits,0);
        // Bit k marks a nonempty route mask in lane k of a 32-lane bank.
        // Words 64 and 96 hold occupancy. Words 80 and 112 hold the OR
        // of all task masks in the corresponding 32-lane bank.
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
        v_u32_st_tnsr((int5){64,i,0,0,0},flags,summary,0);
    }
}
