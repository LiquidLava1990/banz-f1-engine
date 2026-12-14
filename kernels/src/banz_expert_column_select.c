// SPDX-License-Identifier: Apache-2.0
// One half-row per task. Pack 2048 rounding decisions in 64 lane masks.
// Input follows grouped row order. Output follows original route order.
void main(tensor dots,tensor routes,tensor scales,tensor act,tensor result,tensor flags) {
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    for(int i=beg[0];i<end[0];++i){
        int row=i>>1, start=(i&1)*2048;
        int dst=s_i32_ld_g(gen_addr((int5){0,row,0,0,0},routes));
        int expert=s_i32_ld_g(gen_addr((int5){1,row,0,0,0},routes));
        float scale=s_f32_ld_g(gen_addr((int5){dst,0,0,0,0},act));
        uint64 bits=0;
        #pragma clang loop unroll_count(4)
        for(int q=0;q<32;q++){
            int j=start+64*q;
            float ws=s_f32_ld_g(gen_addr((int5){j>>7,expert*4,0,0,0},scales));
            float64 raw=v_f32_ld_tnsr_b((int5){j,row,0,0,0},dots);
            float64 val=(raw*ws)*scale;
            float64 edge=(float64)(((uint64)val & 0xffff0000u)|32768u);
            float64 gap=v_f32_abs_b(edge-val);
            bits |= v_u32_sel_leq_f32_b(gap,ws*scale*0.03125f,(uint64)(1u<<q),(uint64)0);
            v_f32_st_tnsr((int5){j,dst,0,0,0},result,val,0);
        }
        v_u32_st_tnsr((int5){0,i,0,0,0},flags,bits,0);
    }
}
