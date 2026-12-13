// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/c2_gate.hpp"
#include <algorithm>

namespace ge {
// Compile a single submission for both grouped projections. The down
// selector and repair must support absolute token-major task offsets.
struct C2PairBoundary {
    unsigned complete=0, repair_after=0;
};

template<class Upload>
inline bool prepare_c2_pair(DirectScalCard& card,const C2GateInvocation& gate,
        const C2MixInvocation& down,std::span<const uint32_t> ids,
        unsigned ready,unsigned tokens,bool verify,Upload upload,
        PreparedChain& result,C2PairBoundary& boundary,std::string* error) {
    boundary={};
    const unsigned batch=ids.size()/8;
    if(result.valid() || (tokens && tokens>=batch))return false;
    return gate.prepare_scheduled_pair<true,true>(ids,ready,down,verify,upload,
        [&](const auto& groups,const auto& gather,const auto& front,const auto& back,
            unsigned prefix,const auto& products,const auto& tail,unsigned done){
            if(!prefix || prefix>=groups.size() || done>prefix)return false;
            // Gate and down use the same permutation. Leave all complete
            // products in place to overlap them with the late gate epilogue.
            auto order=products;
            unsigned border=order.size();
            if(tokens){
                std::array<bool,288> needed{};
                for(unsigned r=0;r<tokens*8;++r)needed[ids[r]]=true;
                const auto first=order.begin()+done;
                border=std::stable_partition(first,order.end(),[&](const auto& g){
                    return needed[(g.weight-down.weights)/(6*C2MixInvocation::mib)];
                })-order.begin();
                // At least one product must wait for the late epilogue
                // before dropping waits on the remaining matrix queues.
                if(border==done)++border;
            }
            const bool split=border<order.size();
            auto compose=[&](auto& ops,auto& chain,auto& opts,auto* why){
                ops[prefix].signal_after=true;
                for(unsigned j=prefix+1;j<ops.size();++j)
                    ops[j].wait_before=ChainBarrierMode::kNone;
                ops.insert(ops.begin()+prefix+1,front.begin(),front.end());
                auto finish=[&](auto& p,auto&,auto&,auto*){
                    for(auto& g:p)g.wait_before=ChainBarrierMode::kWaitTpc;
                    ops.insert(ops.end(),p.begin(),p.begin()+done);
                    ops.insert(ops.end(),back.begin(),back.end());
                    if(!split){
                        ops.insert(ops.end(),p.begin()+done,p.end());
                        ops.insert(ops.end(),tail.begin(),tail.end());
                    }else{
                        p[border-1].signal_after=true;
                        for(unsigned j=border;j<p.size();++j)
                            p[j].wait_before=ChainBarrierMode::kNone;
                        ops.insert(ops.end(),p.begin()+done,p.begin()+border);
                        auto early=tail,late=tail;
                        for(unsigned j=0;j<2;++j){
                            early[j].tpc.grid_size[0]=16*tokens;
                            early[j].tpc.box_size[0]=(16*tokens+23)/24;
                            late[j].tpc.base_cord[0]=16*tokens;
                            late[j].tpc.grid_size[0]=16*(batch-tokens);
                            late[j].tpc.box_size[0]=(16*(batch-tokens)+23)/24;
                        }
                        ops.insert(ops.end(),early.begin(),early.begin()+2);
                        ops.insert(ops.end(),p.begin()+border,p.end());
                        ops.insert(ops.end(),late.begin(),late.end());
                    }
                    return card.prepare_chain(ops,chain,opts,why);
                };
                return with_expert_products(finish,512,4096,order,chain,why,down.layout);
            };
            if(!with_expert_products(compose,4096,1024,groups,result,error,gate.layout,{},&gather))
                return false;
            boundary={done,border};
            return true;
        });
}
} // namespace ge
