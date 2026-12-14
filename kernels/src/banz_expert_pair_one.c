// SPDX-License-Identifier: Apache-2.0
// Single token, eight distinct IDs. The router must enforce uniqueness and range.
// Table rows [0,E) contain gate and down addresses as low/high uint32 pairs.
// The last eight rows hold the two engine word offsets for each sorted slot.
// Both command images must be independently validated against the host builder.
// Finish this launch before issuing either MME command (including prefetch).
// Only bind dedicated scratch and command images with matching slot geometry.
#ifndef BANZ_PAIR_EXPERTS
#define BANZ_PAIR_EXPERTS 288
#endif
#ifndef BANZ_PAIR_WORDS
#define BANZ_PAIR_WORDS 768
#endif
#ifndef BANZ_PAIR_SCALE_STRIDE
#define BANZ_PAIR_SCALE_STRIDE 3
#endif
#if BANZ_PAIR_EXPERTS < 8 || BANZ_PAIR_WORDS < 2 || BANZ_PAIR_SCALE_STRIDE < 1
#error Invalid paired expert geometry
#endif
void main(tensor src,tensor ids,tensor packed,tensor maps,tensor table,tensor gate,tensor down){
    const int5 beg=get_index_space_offset(),end=beg+get_index_space_size();
    for(int r=beg[0];r<end[0];++r){
        int e=s_i32_ld_g(gen_addr((int5){r,0,0,0,0},ids));
        if(e<0 || e>=BANZ_PAIR_EXPERTS)continue;
        int row=0;
        #pragma clang loop unroll(full)
        for(int j=0;j<8;++j){
            int other=s_i32_ld_g(gen_addr((int5){j,0,0,0,0},ids));
            row+=(other<e);
        }
        if(!beg[1]){
            int start=s_i32_ld_g(gen_addr((int5){0,BANZ_PAIR_EXPERTS+row,0,0,0},table));
            int other=s_i32_ld_g(gen_addr((int5){1,BANZ_PAIR_EXPERTS+row,0,0,0},table));
            if(start<0 || other<0 || start>(BANZ_PAIR_WORDS-2) || other>(BANZ_PAIR_WORDS-2))continue;
            #pragma clang loop unroll(disable)
            for(int field=0;field<2;++field){
                unsigned g=s_u32_ld_g(gen_addr((int5){field,e,0,0,0},table));
                unsigned d=s_u32_ld_g(gen_addr((int5){field+2,e,0,0,0},table));
                s_u32_st_g(gen_addr((int5){start+field,0,0,0,0},gate),g,SW_L0CS);
                s_u32_st_g(gen_addr((int5){other+field,0,0,0,0},gate),g,SW_L0CS);
                s_u32_st_g(gen_addr((int5){start+field,0,0,0,0},down),d,SW_L0CS);
                s_u32_st_g(gen_addr((int5){other+field,0,0,0,0},down),d,SW_L0CS);
                s_i32_st_g(gen_addr((int5){field,row,0,0,0},maps),field?e:(row|(r<<8)));
                s_i32_st_g(gen_addr((int5){field,8+r,0,0,0},maps),field?BANZ_PAIR_SCALE_STRIDE*e:row);
            }
        }
        for(int j=beg[1];j<end[1];++j){
            uchar256 v=v_u8_ld_tnsr_b((int5){256*j,0,0,0,0},src);
            v_u8_st_tnsr((int5){256*j,row,0,0,0},packed,v);
        }
    }
}
