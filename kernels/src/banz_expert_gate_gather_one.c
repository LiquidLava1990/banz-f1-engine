// SPDX-License-Identifier: Apache-2.0
// One token, eight distinct local expert IDs validated by the caller.
// Bind src U8[4096,1], ids I32[8,1], packed U8[4096,8], maps I32[2,16].
// Launch [8,16]. The first eight map rows are in expert order, the
// final eight in router order with three weight slots per expert.
void main(tensor src,tensor ids,tensor packed,tensor maps){
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    for(int r=beg[0];r<end[0];++r){
        int e=s_i32_ld_g(gen_addr((int5){r,0,0,0,0},ids));
        int row=0;
        #pragma clang loop unroll(full)
        for(int j=0;j<8;++j){
            int other=s_i32_ld_g(gen_addr((int5){j,0,0,0,0},ids));
            row+=(other<e);
        }
        if(!beg[1]){
            // Separate constant-field stores failed the guard test on Gaudi 2.
            #pragma clang loop unroll(disable)
            for(int field=0;field<2;++field){
                s_i32_st_g(gen_addr((int5){field,row,0,0,0},maps),field?e:(row|(r<<8)));
                s_i32_st_g(gen_addr((int5){field,8+r,0,0,0},maps),field?3*e:row);
            }
        }
        for(int j=beg[1];j<end[1];++j){
            uchar256 v=v_u8_ld_tnsr_b((int5){256*j,0,0,0,0},src);
            v_u8_st_tnsr((int5){256*j,row,0,0,0},packed,v);
        }
    }
}
