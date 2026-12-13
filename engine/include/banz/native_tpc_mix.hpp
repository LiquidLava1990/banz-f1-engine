// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/native_tpc.hpp"
namespace ge::native_tpc {
namespace detail {
inline constexpr unsigned mix_loop = 56;
inline constexpr unsigned mix_store = mix_loop + 102;
inline constexpr unsigned mix_end = mix_store + 6;
}
// Two 128-column tiles per loop iteration. Tensor 0 is the FP32 residual, tensors 1..8
// are FP32 route views in router order, tensor 9 holds [8,tokens]
// FP32 weights and tensor 10 is the BF16-rounded sum in FP32.
inline Program compile_ordered_mix8(uint32_t columns, unsigned tiles) {
    if(!columns || columns%128 || columns>0x0fffffff)throw std::invalid_argument("Expected complete 128-column vectors");
    auto p=detail::begin(columns,detail::mix_end+8);
    auto& c=p.code;

    // S3 = token. I5 = (0,token), I2 = (column,token).
    c[20].put(2,6,38); c[20].put(8,7,64); c[20].put(22,7,3); c[20].put(38,7,1);
    c[24].put(2,6,39); c[24].put(8,7,112); c[24].put(22,7,69);
    c[24].put(29,4,2); c[24].put(38,7,116);
    for(unsigned pc:{24u,28u}){
        c[pc].put(130,8,67); c[pc].put(138,8,pc==24?133:130);
        c[pc].put(146,5,4); c[pc].put(151,9,8);
    }
    auto advance=[&](unsigned pc,unsigned idx,int step){
        auto& x=c[pc];
        x.put(2,6,2); x.put(8,7,127); x.put(15,7,64+idx);
        x.put(22,7,64+idx); x.put(29,4,2); x.put(38,7,4);
        x.put(96,32,uint32_t(step));
    };
    auto widen=[&](unsigned pc,unsigned v){
        c[pc].put(45,6,22); c[pc].put(75,4,1);
        c[pc].put(51,8,v); c[pc].put(67,8,v);
    };
    auto narrow=[&](unsigned pc,unsigned v){
        c[pc].put(45,6,22); c[pc].put(51,8,v); c[pc].put(59,8,1); c[pc].put(67,8,v);
    };
    if ((tiles!=8 && tiles!=16 && tiles!=32) || p.grid%tiles)
        throw std::invalid_argument("Expected 8, 16 or 32 tiles per worker and no partial worker");
    p.grid/=tiles;
    // Issue addresses two bundles apart. The load consumes each address
    // seven bundles later, one bundle before the fourth successor reuses it.
    for(unsigned k=0;k<8;++k){
        unsigned pc=30+2*k;
        c[pc].put(173,8,133); c[pc].put(181,8,9); c[pc].put(189,5,0);
        c[pc].put(194,8,160+k%4);
        advance(pc,5,1);
        auto& ld=c[pc+7];
        ld.put(130,8,160+k%4); ld.put(138,8,70+k); ld.put(146,5,12);
    }
    constexpr unsigned loop=detail::mix_loop,body=loop+2,store=detail::mix_store,end=detail::mix_end;
    auto& l=c[loop];
    l.words.fill(0);
    l.put(2,6,34); l.put(15,7,tiles/2); l.put(22,7,65); l.put(29,4,3);
    l.put(38,7,tiles/2); l.put(75,16,end-loop);
    l.put(128,1,1); l.put(160,2,2);
    // BF16 conversion interleaves the two FP32 vectors. Widen back
    // before mixing so the two adjacent column blocks keep their order.
    // Process two tiles together. Four independent MACs per route
    // cover the four-cycle FP32 recurrence without reordering the sum.
    const unsigned stride=p.grid*128;
    for(unsigned tile=0;tile<2;++tile){
        const unsigned base=18*tile;
        for(unsigned half=0;half<2;++half){
            unsigned pc=body+18*tile+9*half;
            for(unsigned slot=0;slot<9;++slot)
                detail::load(c[pc+slot],slot,base+2*slot+half);
            int step=half?(tile?-int(stride)-64:int(stride)-64):64;
            advance(pc+8,2,step);
        }
        for(unsigned k=0;k<8;++k){
            const unsigned reg=base+2+2*k;
            narrow(body+16+18*tile+k,reg);
            widen(body+24+18*tile+k,reg);
            for(unsigned half=0;half<2;++half){
                auto& mac=c[body+50+4*k+2*tile+half];
                mac.put(45,6,0); mac.put(51,8,reg+half);
                mac.put(59,8,70+k); mac.put(67,8,base+half);
            }
        }
        narrow(body+87+tile,base);
        widen(body+93+tile,base);
        for(unsigned half=0;half<2;++half){
            unsigned pc=store+2*tile+half;
            auto& st=c[pc];
            st.put(189,5,11); st.put(173,8,130); st.put(181,8,10); st.put(194,8,base+half);
            advance(pc,2,half?stride-64:64);
        }
    }
    c[end+1].put(2,6,32); c[end+1].put(45,6,32);
    return p;
}

// 3 x 8 workers. Each owns one complete token and part of a fourth
// bank of eight tokens. Tensor coordinates are [column, token%8, bank].
inline Program compile_ordered_mix8_32x4096(){
    auto p=compile_ordered_mix8(4096,32);
    auto& c=p.code;
    const auto orig=c;
    p.grid=3;
    // S4 retains the worker's bank. S0 holds the starting column for phase two.
    c[19]=orig[18]; c[19].put(22,7,4);
    c[26].put(130,8,112);
    auto coord=[&](unsigned pc,unsigned idx,unsigned src,unsigned dim){
        c[pc].put(130,8,src); c[pc].put(138,8,128+idx);
        c[pc].put(146,5,4); c[pc].put(151,9,4<<dim);
    };
    coord(25,5,68,2);
    coord(29,2,68,2);
    // Drop the first HALT and keep the loop through its delay slots.
    constexpr unsigned phase=detail::mix_end+1;
    c.resize(phase);
    // Reset route index and use the fourth token bank.
    c.resize(phase+9);
    coord(phase,5,112,0);
    coord(phase+1,5,115,2);
    coord(phase+2,2,64,0);
    coord(phase+3,2,115,2);
    // Pair adjacent tiles. Bank b starts at 256*b and advances by
    // 768 columns. Bank zero owns 6 pairs, banks one and two own 5.
    c[22].put(15,7,120); // Shift by eight. Phase one still starts at column zero.
    // SP1 = (bank == 0). Initialize S14 to five, override to six on SP1.
    c[phase].put(2,6,9); c[phase].put(8,7,4); c[phase].put(15,7,112);
    c[phase].put(22,7,49); c[phase].put(29,4,2);
    for(unsigned pc : {phase+1,phase+6}){
        c[pc].put(2,6,8); c[pc].put(8,7,pc==phase+1?117:118);
        c[pc].put(22,7,14); c[pc].put(29,4,2);
    }
    c[phase+6].put(34,4,1);
    const unsigned off=c.size()-30;
    c.insert(c.end(),orig.begin()+30,orig.end());
    auto& loop=c[detail::mix_loop+off];
    loop.put(15,7,14); loop.put(29,4,2); loop.put(38,7,0);
    // Three advances of 64 plus 576 reach the next pair for this bank.
    c[detail::mix_store+3+off].put(96,32,576);
    return p;
}
} // namespace ge::native_tpc
