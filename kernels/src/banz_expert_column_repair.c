// SPDX-License-Identifier: Apache-2.0
// Each job is one K512 column. Activations are row-major.
// BANZ_REPAIR_KXN reads original KxN bytes. The default is packed NxK.
#if defined(BANZ_REPAIR_KXN) && !defined(BANZ_MIX_REPAIR)
#error "KxN repair requires inverse routes"
#endif
// Low and high halves of a load cover two consecutive K128 panels.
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
// Compile with BANZ_MASK_REPAIR to consume the packed device selection.
// Otherwise consume an explicit list of (row, column) pairs for the control.
// BANZ_MIX_REPAIR uses inverse routes and eight experts per token.
#if defined(BANZ_MIX_REPAIR) && defined(BANZ_MASK_REPAIR)
#error "Select only one mask format"
#endif
#ifdef BANZ_MIX_REPAIR
// Read just the nonempty lanes selected by the two occupancy words.
void main(tensor activation,tensor weight,tensor routes,tensor scales,tensor result,tensor flags,tensor act) {
    const int5 beg=get_index_space_offset(), end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
    for(int i=beg[0];i<end[0];++i) {
        unsigned low=s_u32_ld_g(gen_addr((int5){64,i,0,0,0},flags));
        unsigned high=s_u32_ld_g(gen_addr((int5){96,i,0,0,0},flags));
        // Exactly one occupied lane makes the bank union its exact mask.
        // With several occupied lanes read each individual mask instead.
        unsigned first=s_u32_ld_g(gen_addr((int5){80,i,0,0,0},flags));
        unsigned second=s_u32_ld_g(gen_addr((int5){112,i,0,0,0},flags));
        #pragma clang loop unroll(disable)
        for(int bank=0;bank<2;++bank){
          unsigned lanes=bank?high:low;
          unsigned single=(lanes & (lanes-1))==0;
          while(lanes){
            int lane=32*bank+s_u32_find_first(lanes,SW_FIND_ONE | SW_LSB);
            lanes &= lanes-1;
            unsigned bits=single?(bank?second:first):s_u32_ld_g(gen_addr((int5){lane,i,0,0,0},flags));
          while(bits){
            unsigned b=s_u32_find_first(bits,SW_FIND_ONE | SW_LSB);
            bits &= bits-1;
            int dst=(i>>4)*8+(b&7);
            int row=s_i32_ld_g(gen_addr((int5){0,dst,0,0,0},routes));
            int expert=s_i32_ld_g(gen_addr((int5){1,dst,0,0,0},routes));
            float scale=s_f32_ld_g(gen_addr((int5){dst,0,0,0,0},act));
            int j=(i&15)*256+64*(b>>3)+lane;
            int col=expert*4096+j;
#elif defined(BANZ_MASK_REPAIR)
void main(tensor activation,tensor weight,tensor routes,tensor scales,tensor result,tensor flags,tensor act) {
    const int5 beg=get_index_space_offset(), end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
    for(int i=beg[0];i<end[0];++i) {
        int row=i>>1;
        int dst=s_i32_ld_g(gen_addr((int5){0,row,0,0,0},routes));
        int expert=s_i32_ld_g(gen_addr((int5){1,row,0,0,0},routes));
        float scale=s_f32_ld_g(gen_addr((int5){dst,0,0,0,0},act));
        #pragma clang loop unroll(disable)
        for(int lane=0;lane<64;lane++){
          unsigned bits=s_u32_ld_g(gen_addr((int5){lane,i,0,0,0},flags));
          while(bits){
            unsigned b=s_u32_find_first(bits,SW_FIND_ONE | SW_LSB);
            bits &= bits-1;
            int j=(i&1)*2048+64*b+lane;
            int col=expert*4096+j;
#else
void main(tensor activation,tensor weight,tensor jobs,tensor scales,tensor result) {
    const int5 beg=get_index_space_offset(), end=beg+get_index_space_size();
    #pragma clang loop unroll(disable)
    for(int i=beg[0];i<end[0];++i) {
        int row=s_i32_ld_g(gen_addr((int5){0,i,0,0,0},jobs));
        int col=s_i32_ld_g(gen_addr((int5){1,i,0,0,0},jobs));
#endif
        float64 acc=0;
        #pragma clang loop unroll(disable)
        for(int p=0;p<2;++p) {
            minifloat256 x=(minifloat256)v_u8_ld_tnsr_b((int5){256*p,row,0,0,0},activation,0);
#ifdef BANZ_REPAIR_KXN
            // The source stride is N bytes. Partial loads insert one FP8
            // byte per lane, preserving the four-bank accumulation order.
            uchar256 gathered=0;
            #pragma clang loop unroll_count(8)
            for(int u=0;u<256;++u){
                gathered=v_u8_ld_tnsr_partial_b((int5){col&4095,(col>>12)*512+256*p+u,0,0,0},
                                                weight,0,(char)u,0,gathered);
            }
            minifloat256 w=(minifloat256)gathered;
#else
            minifloat256 w=(minifloat256)v_u8_ld_tnsr_b((int5){256*p,col,0,0,0},weight,0);
#endif
            float256 prod=v_f8_mac_acc32_b(x,w,(float256){0,0,0,0},0);
            float64 ac=0,bd=0;
            PACK_SUM(0)
            PACK_SUM(1)
            float64 pairs=ac+bd;
            float64 sum=pairs+v_f32_mov_dual_group_all_b(pairs,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),0);
            float lo=s_f32_ld_g(gen_addr((int5){(col>>7)&31,(col>>12)*4+p*2,0,0,0},scales));
            float hi=s_f32_ld_g(gen_addr((int5){(col>>7)&31,(col>>12)*4+p*2+1,0,0,0},scales));
            acc=v_f32_mac_b(DG(sum,0),lo,acc,0);
            acc=v_f32_mac_b(DG(sum,2),hi,acc,0);
        }
#if defined(BANZ_MASK_REPAIR) || defined(BANZ_MIX_REPAIR)
        v_f32_st_tnsr_partial((int5){j,dst,0,0,0},result,acc*scale,0,0);
          }
#ifdef BANZ_MIX_REPAIR
          }
#endif
        }
#else
        v_f32_st_tnsr((int5){0,i,0,0,0},result,acc,0);
#endif
    }
}
