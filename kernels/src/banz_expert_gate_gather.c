// SPDX-License-Identifier: Apache-2.0
// Expand each input token to eight routed FP8 rows. routes[0,r] is the destination permutation.
// The host validates that every destination appears exactly once.
void main(tensor src,tensor routes,tensor packed){
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
    for(int r=beg[0];r<end[0];++r){
        int d=s_i32_ld_g(gen_addr((int5){0,r,0,0,0},routes));
        for(int j=beg[1];j<end[1];++j){
            uchar256 v=v_u8_ld_tnsr_b((int5){256*j,r>>3,0,0,0},src);
            v_u8_st_tnsr((int5){256*j,d,0,0,0},packed,v);
        }
    }
}
