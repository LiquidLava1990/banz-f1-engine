// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/expert_products.hpp"
#include "banz/expert_route_plan.hpp"
#include <array>
#include <optional>

namespace ge {
// Diagnostic C2 TP4 down projection. The 6 MiB expert pitch and 384
// scale elements both span three down-sized slots in the original pack.
struct C2MixInvocation {
    static constexpr uint64_t mib=1ULL<<20, bytes=10*mib;
    uint64_t scratch, inputs, scales, mix, residual, weights, weight_scales;
    uint64_t pack_code, select_code, repair_code, merge_code;
    // NxK needs the matching repair ELF and transposed MME descriptor.
    ExpertWeightLayout layout=ExpertWeightLayout::KxN;
    // Optional rank-private BF16 destination. The caller owns synchronization,
    // includes this address in the prepared-chain key and keeps the input live.
    // No override means in-place accumulation. Verification always uses scratch.
    struct Output { uint64_t address, capacity; } output{};
    uint64_t merge_destination(bool verify) const {
        return verify ? candidate() : (output.address ? output.address : residual);
    }
    uint64_t candidate() const {return scratch+9*mib;}
    uint64_t reference() const {return candidate()+mib/2;}

    template<class Upload>
    bool prepare(DirectScalCard& card, std::span<const uint32_t> ids, bool verify,
                 Upload upload, PreparedChain& chain, std::string& error) const {
        return prepare(ids,verify,upload,[&](const auto& groups,const auto& pack,const auto& tail){
            return prepare_expert_products(card,512,4096,groups,chain,&error,
                                           layout,tail,&pack);
        });
    }

    // A split scheduler may retain the two TPC plans and patch only the
    // independent products. All views must be consumed before returning.
    template<class Upload,class Dispatch>
    bool prepare(std::span<const uint32_t> ids, bool verify,
                 Upload upload, Dispatch dispatch) const {
        return prepare_impl(ids,verify,0,upload,dispatch);
    }

    // Requires banz_expert_gate_grouped and the down map from the same step.
    // FP8 rows already match the MME order. No pack operation is dispatched.
    template<class Dispatch>
    bool prepare_grouped(std::span<const uint32_t> ids, bool verify,
                         uint64_t routes, Dispatch dispatch) const {
        if(!routes)return false;
        return prepare_impl(ids,verify,routes,[](auto...){return false;},
            [&](const auto& groups,const auto&,const auto& tail){return dispatch(groups,tail);});
    }

private:
    friend struct C2GateInvocation;
    bool valid_output(size_t routes, bool verify) const {
        if(!output.address)return !output.capacity;
        if(verify || !routes || routes>256 || routes%8 || output.address%256)return false;
        const uint64_t required=(routes/8)*4096*2;
        if(output.capacity<required || output.capacity>UINT64_MAX-output.address)return false;
        const auto separate=[&](uint64_t base,uint64_t length){
            return base<=output.address ? output.address-base>=length : base-output.address>=required;
        };
        return separate(residual,required) && separate(scratch,bytes) &&
               separate(mix,4*routes) && separate(inputs,512*routes) &&
               separate(scales,4*routes) && separate(weights,288*6*mib) &&
               separate(weight_scales,288*384*4);
    }
    bool valid_grouped_binding() const noexcept {
        return (layout==ExpertWeightLayout::KxN || layout==ExpertWeightLayout::NxK) &&
               scratch && inputs && scales && mix && residual && weights &&
               weight_scales && select_code && repair_code && merge_code;
    }
    template<class Upload,class Dispatch>
    bool prepare_impl(std::span<const uint32_t> ids, bool verify, uint64_t grouped_routes,
                      Upload upload, Dispatch dispatch,
                      const ExpertRoutePlan<288,256>* shared=nullptr,
                      const ExpertRoutePlan<288,256>::Schedule* order=nullptr) const {
        constexpr unsigned n=4096,k=512,experts=288,extent=3*(experts-1)+1;
        if(ids.empty() || ids.size()>256 || ids.size()%8 || !valid_grouped_binding() ||
           !valid_output(ids.size(),verify) || (!grouped_routes && !pack_code))return false;
        const unsigned rows=ids.size(),b=rows/8;
        const uint64_t packed=grouped_routes?inputs:scratch;
        const uint64_t routes=grouped_routes?grouped_routes:scratch+mib/4, flags=scratch+mib/2;
        const uint64_t dots=scratch+mib,result=scratch+5*mib;
        std::optional<ExpertRoutePlan<experts,256>> local;
        if(!shared && !local.emplace().build(ids,experts,8))return false;
        const auto& plan=shared?*shared:*local;
        std::vector<ExpertProduct> groups;
        groups.reserve(plan.count);
        for(unsigned i=0;i<plan.count;++i){
            const auto [e,pos,amount]=plan.groups[order?order->product[i]:i];
            groups.push_back({amount,packed+pos*k,weights+uint64_t(e)*3*k*n,dots+4*pos*n});
        }
        if(!grouped_routes){
            std::array<uint32_t,512> map{};
            for(unsigned r=0;r<rows;++r){
                map[2*r]=plan.route_to_row[r];
                map[2*r+1]=3*ids[r];
            }
            if(!upload(routes,map.data(),rows*8))return false;
        }
        auto tensor=[](uint64_t addr,auto type,unsigned width,unsigned height){
            return make_tpc_tensor_2d(addr,type,width,height);
        };
        const auto x=tensor(packed,kTpcDtUint8,k,rows);
        const auto rt=tensor(routes,kTpcDtInt32,2,rows);
        const auto sc=tensor(weight_scales,kTpcDtFp32,32,extent*4);
        const auto a=tensor(scales,kTpcDtFp32,rows,1);
        const auto y=tensor(result,kTpcDtFp32,n,rows);
        const auto f=tensor(flags,kTpcDtUint32,128,2*rows);
        const auto w=tensor(mix,kTpcDtFp32,rows,1);
        const auto res=tensor(residual,kTpcDtBf16,n,b);
        ChainOpSpec pack{};
        std::array<ChainOpSpec,3> tail{};
        auto init=[](ChainOpSpec& op,uint64_t code,unsigned tasks){
            op.tpc.kernel_text_hbm_va=code;
            op.tpc.grid_size[0]=tasks;
            op.tpc.box_size[0]=(tasks+23)/24;
        };
        if(!grouped_routes){
            init(pack,pack_code,rows);
            pack.tpc.grid_size[1]=pack.tpc.box_size[1]=k/256;
            pack.tpc.tensors={tensor(inputs,kTpcDtUint8,k,rows),rt,x};
        }
        init(tail[0],select_code,2*rows);
        tail[0].tpc.tensors={tensor(dots,kTpcDtFp32,n,rows),rt,sc,a,y,f,w,res};
        init(tail[1],repair_code,2*rows);
        const auto wt=layout==ExpertWeightLayout::NxK?
            tensor(weights,kTpcDtUint8,k,extent*n):tensor(weights,kTpcDtUint8,n,extent*k);
        tail[1].tpc.tensors={x,wt,rt,sc,y,f,a};
        init(tail[2],merge_code,b*32);
        tail[2].tpc.tensors={y,w,res,tensor(merge_destination(verify),kTpcDtBf16,n,b)};
        return dispatch(groups,pack,tail);
    }
};
} // namespace ge
