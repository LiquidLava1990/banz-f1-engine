// SPDX-License-Identifier: Apache-2.0
// Reproduce BF16 rounding before each weighted FMA and after the ordered sum.
static inline float64 rb(float64 v){
    uint64 u=(uint64)v;
    return (float64)((u+32767u+((u>>16)&1u))&0xffff0000u);
}
void main(tensor result,tensor mix,tensor residual,tensor output){
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    for(int i=beg[0];i<end[0];++i){
#ifdef BANZ_MIX_BF16
        int t=i>>5,j=(i&31)*128;
        int5 pos={j,t,0,0,0};
        float128 sum=convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(pos,residual),SW_LINEAR);
        #pragma clang loop unroll(full)
        for(int k=0;k<8;k++){
            int r=t*8+k;
            float w=s_f32_ld_g(gen_addr((int5){r,0,0,0,0},mix));
            float64 x=v_f32_ld_tnsr_b((int5){j,r,0,0,0},result);
            float64 y=v_f32_ld_tnsr_b((int5){j+64,r,0,0,0},result);
            sum.v1=v_f32_mac_b(rb(x),w,sum.v1,0);
            sum.v2=v_f32_mac_b(rb(y),w,sum.v2,0);
        }
        v_bf16_st_tnsr(pos,output,convert_float128_to_bfloat128(sum,SW_LINEAR|SW_RHNE));
#else
        int t=i>>6,j=(i&63)*64;
        float64 v=v_f32_ld_tnsr_b((int5){j,t,0,0,0},residual);
        #pragma clang loop unroll(full)
        for(int k=0;k<8;k++){
            int r=t*8+k;
            float w=s_f32_ld_g(gen_addr((int5){r,0,0,0,0},mix));
            float64 x=v_f32_ld_tnsr_b((int5){j,r,0,0,0},result);
            v=v_f32_mac_b(rb(x),w,v,0);
        }
        v_f32_st_tnsr((int5){j,t,0,0,0},output,rb(v),0);
#endif
    }
}
