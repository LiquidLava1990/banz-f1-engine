// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <span>

namespace ge {
// One stable permutation for both projections. Expert ID is local to
// the weight table. Route numbers are token-major, then router rank.
template<unsigned MaxExperts, unsigned MaxRoutes>
struct ExpertRoutePlan {
    struct Group { uint32_t expert, first, rows; };
    std::array<Group,MaxRoutes> groups{};
    std::array<uint32_t,MaxRoutes> route_to_row{},row_to_route{};
    uint32_t count=0,rows=0,top_k=0;

    // Consumers reducing all routes of a token can start once every
    // expert touching that token has finished. Keep shared groups whole.
    // build() appends rows in route order, so the first row is decisive.
    struct TokenSchedule {
        std::array<uint32_t,MaxRoutes> product{};
        uint32_t prefix=0;
    };
    bool schedule_tokens(unsigned tokens,TokenSchedule& out) const {
        out.prefix=0;
        if(!count || !top_k || !tokens || tokens>=rows/top_k)return false;
        const unsigned limit=tokens*top_k;
        for(unsigned i=0;i<count;++i)
            if(row_to_route[groups[i].first]<limit)out.product[out.prefix++]=i;
        unsigned next=out.prefix;
        for(unsigned i=0;i<count;++i)
            if(row_to_route[groups[i].first]>=limit)out.product[next++]=i;
        return out.prefix && out.prefix<count;
    }

    // Start the busiest experts first without changing their physical row
    // offsets. The first 'ready' tasks may run once 'prefix' products finish.
    // A product crossing the boundary stays whole. Both consumers retain
    // access to the original token-major route through row_to_route.
    struct Schedule {
        std::array<uint32_t,MaxRoutes> product{},task_row{};
        // Prefix counts producers required by the cut. Complete counts
        // consumers whose whole input has been written at that cut.
        uint32_t prefix=0,complete=0;
    };
    bool schedule(unsigned ready,Schedule& out,bool fit_boundary=false) const {
        out.prefix=out.complete=0;
        if(!count || !rows || !top_k || ready>rows)return false;
        std::array<unsigned,MaxRoutes+1> next{};
        for(unsigned i=0;i<count;++i)++next[groups[i].rows];
        unsigned cursor=0;
        for(unsigned n=rows/top_k;n>0;--n){
            const auto size=next[n];
            next[n]=cursor;
            cursor+=size;
        }
        for(unsigned i=0;i<count;++i)out.product[next[groups[i].rows]++]=i;
        unsigned task=0;
        for(unsigned i=0;i<count;++i){
            // If the cut splits a product, move one exact fit into its place.
            // Keep the same producer count and preserve the remaining order.
            if(fit_boundary && task<ready && groups[out.product[i]].rows>ready-task){
                for(unsigned j=i+1;j<count;++j){
                    const auto candidate=out.product[j];
                    const auto size=groups[candidate].rows;
                    if(size<ready-task)break;
                    if(size!=ready-task)continue;
                    for(unsigned k=j;k>i;--k)out.product[k]=out.product[k-1];
                    out.product[i]=candidate;
                    break;
                }
            }
            const auto& g=groups[out.product[i]];
            if(task<ready)out.prefix=i+1;
            for(unsigned j=0;j<g.rows;++j)out.task_row[task++]=g.first+j;
            if(task<=ready)out.complete=i+1;
        }
        return task==rows;
    }

    bool build(std::span<const uint32_t> ids,unsigned experts,unsigned k){
        count=rows=top_k=0;
        if(!k || k>experts || experts>MaxExperts || ids.empty() ||
           ids.size()>MaxRoutes || ids.size()%k)return false;
        std::array<uint32_t,MaxExperts> seen{},next{};
        for(unsigned r=0;r<ids.size();++r){
            const auto e=ids[r],token=r/k+1;
            if(e>=experts || seen[e]==token)return false;
            seen[e]=token;
            ++next[e];
        }
        top_k=k;
        for(unsigned e=0;e<experts;++e){
            if(!next[e])continue;
            groups[count++]={e,rows,next[e]};
            rows+=next[e];
            next[e]=groups[count-1].first;
        }
        for(unsigned r=0;r<rows;++r){
            const auto i=next[ids[r]]++;
            route_to_row[r]=i;
            row_to_route[i]=r;
        }
        return true;
    }
};
} // namespace ge
