#include "../common/tpc_fp8_zip.h"
void main(tensor src,tensor scale,tensor weight,tensor out) {
    const int5 beg=get_index_space_offset(), end=beg+get_index_space_size();
    for(int t=beg[1];t<end[1];++t) {
        for(int j=beg[0];j<end[0];++j) {
            int n=j*256;
            int5 lo={n,t,0,0,0},hi={n+128,t,0,0,0};
            float128 a=v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(lo,out,0));
            float128 b=v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hi,out,0));
            #pragma clang loop unroll(disable)
            for(int k=0;k<8;++k) {
                int r=t*8+k;
                float s=s_f32_ld_g(gen_addr((int5){r,0,0,0,0},scale));
                float w=s_f32_ld_g(gen_addr((int5){k,t,0,0,0},weight));
                float256 z;
                z.v1=v_f32_ld_tnsr_b((int5){n,r,0,0,0},src,0)*s;
                z.v2=v_f32_ld_tnsr_b((int5){n+64,r,0,0,0},src,0)*s;
                z.v3=v_f32_ld_tnsr_b((int5){n+128,r,0,0,0},src,0)*s;
                z.v4=v_f32_ld_tnsr_b((int5){n+192,r,0,0,0},src,0)*s;
                z=f8gu_fixed_zip(z);
                float128 x=v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){z.v1,z.v2},SW_RHNE));
                float128 y=v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128((float128){z.v3,z.v4},SW_RHNE));
                a.v1=v_f32_mac_b(x.v1,w,a.v1,0);
                a.v2=v_f32_mac_b(x.v2,w,a.v2,0);
                b.v1=v_f32_mac_b(y.v1,w,b.v1,0);
                b.v2=v_f32_mac_b(y.v2,w,b.v2,0);
            }
            v_bf16_st_tnsr(lo,out,convert_float128_to_bfloat128(a,SW_RHNE),0);
            v_bf16_st_tnsr(hi,out,convert_float128_to_bfloat128(b,SW_RHNE),0);
        }
    }
}
