// SPDX-License-Identifier: Apache-2.0
#include "banz/expert_transpose.hpp"
#include <cstdio>
#include <vector>

int main(){
    unsigned cases=0;
    for(unsigned rows:{1u,16u,31u,32u,48u,64u,80u,512u})
        for(unsigned cols:{1u,16u,33u,64u,128u,4096u}){
            const size_t bytes=rows*cols;
            std::vector<uint8_t> input(bytes+2),output(bytes+2,0xa5);
            for(size_t i=0;i<bytes;++i)input[i+1]=uint8_t(i*31u+i/cols*13u+i/97);
            ge::transpose_expert_fp8({input.data()+1,bytes},{output.data()+1,bytes},rows,cols);
            for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;++c)
                if(output[1+c*rows+r]!=input[1+r*cols+c])return 1;
            if(output.front()!=0xa5||output.back()!=0xa5)return 2;
            ++cases;
        }
    std::vector<uint8_t> data(64);
    for(unsigned i=0;i<5;++i){
        try {
            ge::transpose_expert_fp8({data.data()+(i==1),16},
                {data.data()+(i==2?1:i==0||i==1?0:32),i==3?15u:16u},4,i==4?0:4);
            return 3;
        } catch(const std::invalid_argument&) {}
    }
    std::vector<uint32_t> scales(128), packed(128), restored(128);
    for(unsigned i=0;i<128;++i)scales[i]=0xff800001u+i;
    ge::transpose_expert_scales(scales,packed,512,4096);
    for(unsigned i=0;i<128;++i)
        if(packed[i]!=scales[(i%4)*32+i/4])return 4;
    ge::transpose_expert_scales(packed,restored,4096,512);
    if(restored!=scales)return 5;
    for(unsigned i=0;i<6;++i){
        try {
            ge::transpose_expert_scales({scales.data(),i==0?127u:128u},
                {i==1?scales.data():packed.data(),i==2?127u:128u},
                i==3?0u:i==4?513u:512u,i==5?4097u:4096u);
            return 6;
        } catch(const std::invalid_argument&) {}
    }
    std::printf("%u shapes, scale grid round trip and 11 invalid cases passed\n",cases);
}
