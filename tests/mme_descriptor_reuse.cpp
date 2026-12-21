// SPDX-License-Identifier: Apache-2.0
#include "banz_glm53_p3_helpers.hpp"
#include "banz/native_mme_desc.hpp"
#include <cstdio>
using namespace banz_glm53_p3;
int main(){
    unsigned wrong=0;
    for(bool cache:{false,true}){
        FastMmeEcbPatcher patcher;
        ge::MmeDescriptorTemplate temp;
        std::vector<uint8_t> image;
        uint64_t bound=0;
        banz_moe_mme::BatchedMmeBuildOpts opts{true,false,true};
        for(unsigned m:{1u,8u,2u,1u,1u}){
            auto desc=ge::synthesize_gaudi2_mme_template({m,512,4096,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1});
            if(!desc || !ge::validate_gaudi2_mme_desc(*desc,nullptr))return 2;
            temp=std::move(*desc);
            std::vector<banz_moe_mme::MmeOpItem> ops{{&temp,0x100000000ULL,0x200000000ULL,0x300000000ULL}};
            MmeImageMeta meta{};
            std::string err;
            if(!patcher.build_or_patch_vec(ops,opts,image,meta,&bound,cache,&err))return 3;
            std::vector<uint8_t> ref;
            uint32_t dyn,stat;
            uint16_t chunks;
            bool single;
            if(!banz_moe_mme::build_batched_mme_static_image(ops,opts,ref,dyn,stat,chunks,single,&err))return 4;
            if(image!=ref || meta.total_bytes!=ref.size() || meta.dyn_off!=dyn ||
               meta.stat_off!=stat || meta.eng_offset_chunks!=chunks || meta.single_static!=single){
                ++wrong;
                std::printf("stale cache=%d rows=%u\n",int(cache),m);
            }
        }
    }
    std::printf("changed descriptor at same address: %u/10 mismatches\n",wrong);
    return wrong?1:0;
}
