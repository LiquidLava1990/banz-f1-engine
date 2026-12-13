// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/expert_products.hpp"
#include "banz/expert_route_plan.hpp"
#include "banz/c2_mix.hpp"

namespace ge {
// Diagnostic packed C2 gate/up. Each expert has 4 MiB of gate/up
// after 2 MiB of down. Scales for each 128-column block repeat across K.
struct C2GateInvocation {
    static constexpr uint64_t mib=1ULL<<20,bytes=3*mib;
    uint64_t scratch,inputs,act,weights,scales;
    uint64_t gather,select,repair,epilogue;
    // NxK needs the matching repair ELF and transposed MME descriptor.
    ExpertWeightLayout layout=ExpertWeightLayout::KxN;
    uint64_t mid() const {return scratch+2*mib;}
    uint64_t mid_sc() const {return mid()+mib/4;}
    template<class Upload>
    bool prepare(DirectScalCard& card,std::span<const uint32_t> ids,Upload upload,
                 PreparedChain& chain,std::string& error) const {
        return prepare(ids,upload,[&](const auto& groups,const auto& pack,const auto& tail){
            return prepare_expert_products(card,4096,1024,groups,chain,&error,
                                           layout,tail,&pack);
        });
    }

    // Split execution may cache the TPC commands and patch only MME
    // products. The callback must consume its arguments synchronously.
    template<class Upload,class Dispatch>
    bool prepare(std::span<const uint32_t> ids,Upload upload,Dispatch dispatch) const {
        return prepare_impl<false>(ids,upload,dispatch);
    }

    // Bind the grouped epilogue, then pass the second map address to down.
    // Keep both maps together so a single DMA publishes the permutation.
    // Optional dedicated device-visible map. Upload must publish both halves
    // before submission. Keep the binding stable through cached replay and
    // wait for completion before reusing the storage.
    uint64_t route_map=0,route_capacity=0;
    uint64_t routes_va() const {return route_map?route_map:mid()+mib/2;}
    uint64_t down_routes(unsigned rows) const {return routes_va()+rows*8;}
    template<class Upload,class Dispatch>
    bool prepare_grouped(std::span<const uint32_t> ids,Upload upload,Dispatch dispatch) const {
        return prepare_impl<true>(ids,upload,dispatch);
    }

    // Use the scheduled select, repair and grouped epilogue ELFs together.
    // The first map is in task order. Gather and down share the second map
    // in route order. Only tasks [0,ready) may overlap the remaining products.
    template<bool FitBoundary=false,class Upload,class Dispatch>
    bool prepare_scheduled(std::span<const uint32_t> ids,unsigned ready,
                           Upload upload,Dispatch dispatch) const {
        if(!ready || ready>=ids.size())return false;
        return prepare_impl<true,true,FitBoundary>(ids,upload,
            [&](const auto&,const auto& schedule,const auto&... args){
                return dispatch(args...,schedule.prefix);
            },ready);
    }

    // Build one route plan for the whole FFN. Both sets of products must be
    // consumed inside dispatch, with a barrier before reading the gate output.
    // Pipeline orders down products like gate products. Only the first
    // complete products may read mid() after the early epilogue barrier.
    // A product crossing ready must wait for the late epilogue.
    // FitBoundary moves a matching smaller product forward when that
    // finishes the early slice with no additional matrix launches.
    template<bool Pipeline=false,bool FitBoundary=false,class Upload,class Dispatch>
    bool prepare_scheduled_pair(std::span<const uint32_t> ids,unsigned ready,
                                const C2MixInvocation& down,bool verify,
                                Upload upload,Dispatch dispatch) const {
        static_assert(!FitBoundary || Pipeline);
        // Both projections consume one map. Validate both before publishing it.
        if(!ready || ready>=ids.size() || !down.valid_grouped_binding() ||
           !down.valid_output(ids.size(),verify) || down.inputs!=mid() || down.scales!=mid_sc())
            return false;
        if(const auto dst=down.output.address;dst &&
           (dst<=scratch ? scratch-dst<(ids.size()/8)*8192 : dst-scratch<bytes))return false;
        if(scratch<=down.scratch ? down.scratch-scratch<bytes :
                                  scratch-down.scratch<C2MixInvocation::bytes)return false;
        if(route_map){
            const auto overlaps=[&](uint64_t va,uint64_t size){
                return route_map<=va ? va-route_map<ids.size()*16 : route_map-va<size;
            };
            if(overlaps(down.scratch,C2MixInvocation::bytes) ||
               overlaps(down.residual,ids.size()*1024) ||
               (down.output.address && overlaps(down.output.address,ids.size()*1024)))return false;
        }
        return prepare_impl<true,true,FitBoundary>(ids,upload,
            [&](const auto& plan,const auto& schedule,const auto& groups,const auto& pack,
                const auto& early,const auto& late){
                return down.prepare_impl(ids,verify,down_routes(plan.rows),
                    [](auto...){return false;},
                    [&](const auto& products,const auto&,const auto& tail){
                        if constexpr(Pipeline){
                            return dispatch(groups,pack,early,late,schedule.prefix,products,tail,schedule.complete);
                        }else return dispatch(groups,pack,early,late,schedule.prefix,products,tail);
                    },&plan,Pipeline?&schedule:nullptr);
            },ready);
    }

private:
    template<bool Grouped,bool Scheduled=false,bool FitBoundary=false,class Upload,class Dispatch>
    bool prepare_impl(std::span<const uint32_t> ids,Upload upload,Dispatch dispatch,
                      unsigned ready=0) const {
        constexpr unsigned k=4096,n=1024;
        if(layout!=ExpertWeightLayout::KxN && layout!=ExpertWeightLayout::NxK)return false;
        ExpertRoutePlan<288,256> plan;
        if(!plan.build(ids,288,8) || !scratch || !inputs || !act || !weights || !scales ||
           !gather || !select || !repair || !epilogue)return false;
        unsigned rows=plan.rows,b=rows/8;
        const auto dots=scratch+mib,rt=routes_va(),mask=mid()+3*mib/4;
        const auto map_bytes=rows*(Grouped?16u:8u);
        if(route_map && ((rt&7) || route_capacity<map_bytes || rt>UINT64_MAX-map_bytes ||
           (rt<scratch+bytes && rt+map_bytes>scratch)))return false;
        std::array<uint32_t,Grouped?1024:512> map{};
        ExpertRoutePlan<288,256>::Schedule schedule;
        if constexpr(Scheduled){
            if(!plan.schedule(ready,schedule,FitBoundary))return false;
        }
        for(unsigned r=0;r<rows;++r){
            if constexpr(Scheduled){
                const auto row=schedule.task_row[r],route=plan.row_to_route[row];
                map[2*r]=row|(route<<8);
                map[2*r+1]=ids[route];
            }else{
                map[2*r]=plan.route_to_row[r];
                map[2*r+1]=ids[r];
            }
            if constexpr(Grouped){
                map[2*rows+2*r]=plan.route_to_row[r];
                map[2*rows+2*r+1]=3*ids[r];
            }
        }
        std::vector<ExpertProduct> groups;
        groups.reserve(plan.count);
        for(unsigned i=0;i<plan.count;++i){
            const auto [e,pos,m]=plan.groups[Scheduled?schedule.product[i]:i];
            groups.push_back({m,scratch+pos*k,weights+e*6*mib,dots+4*pos*n});
        }
        if(!upload(rt,map.data(),map_bytes))return false;
        auto make=[&](uint64_t code){
            ChainOpSpec op{};
            op.tpc.kernel_text_hbm_va=code;
            op.tpc.grid_size[0]=rows;
            op.tpc.box_size[0]=(rows+23)/24;
            return op;
        };
        auto f=[](uint64_t va,unsigned x,unsigned y){return make_tpc_tensor_2d(va,kTpcDtFp32,x,y);};
        auto u=[](uint64_t va,unsigned x,unsigned y){return make_tpc_tensor_2d(va,kTpcDtUint8,x,y);};
        auto x=u(scratch,k,rows),routes=make_tpc_tensor_2d(rt,kTpcDtInt32,2,rows);
        auto y=f(dots,n,rows),ws=f(scales,8,287*48+32),xs=f(act,b,1);
        auto flags=make_tpc_tensor_2d(mask,kTpcDtUint32,128,rows);
        auto pack=make(gather);
        pack.tpc.grid_size[1]=pack.tpc.box_size[1]=k/256;
        const auto gather_routes=Scheduled?
            make_tpc_tensor_2d(down_routes(rows),kTpcDtInt32,2,rows):routes;
        pack.tpc.tensors={u(inputs,k,b),gather_routes,x};
        std::array<ChainOpSpec,3> tail{make(select),make(repair),make(epilogue)};
        tail[0].tpc.tensors={y,routes,ws,xs,flags};
        const auto w=layout==ExpertWeightLayout::NxK?
            u(weights,k,287*1536+n):u(weights,n,287*6144+k);
        tail[1].tpc.tensors={x,w,routes,ws,xs,flags,y};
        tail[2].tpc.tensors={y,routes,ws,xs,u(mid(),512,rows),f(mid_sc(),rows,1)};
        if constexpr(Scheduled){
            auto early=tail;
            for(auto& op:early){
                op.tpc.grid_size[0]=ready;
                op.tpc.box_size[0]=(ready+23)/24;
            }
            for(auto& op:tail){
                op.tpc.base_cord[0]=ready;
                op.tpc.grid_size[0]=rows-ready;
                op.tpc.box_size[0]=(rows-ready+23)/24;
            }
            return dispatch(plan,schedule,groups,pack,early,tail);
        }else return dispatch(groups,pack,tail);
    }
};
} // namespace ge
