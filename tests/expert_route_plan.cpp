// SPDX-License-Identifier: Apache-2.0
// Read decompressed R77 CSV on stdin. Check each row against an independent
// ordered grouping and verify the exact layer/step coverage, including warmup.
#include "banz/expert_route_plan.hpp"
#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

int main(int argc,char** argv){
    if(argc!=2)return 2;
    const std::string name=argv[1];
    if(name!="qwen4" && name!="glm53")return 2;
    const unsigned experts=name=="qwen4"?256:288;
    const unsigned layers=experts==256?40:42;
    const unsigned steps=experts==256?66:67;
    std::map<unsigned,std::set<std::pair<unsigned,unsigned>>> seen;
    std::map<unsigned,uint64_t> inputs,products,split,remaining,unlocked;
    std::string line;
    ge::ExpertRoutePlan<288,256> plan;
    while(std::getline(std::cin,line)){
        if(!line.starts_with("ROUTE_IDS,"))continue;
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream in(line);
        std::string tag;
        unsigned b,s,l;
        if(!(in>>tag>>b>>s>>l) || (b!=1 && b!=8 && b!=16 && b!=32) ||
           s<1 || s>steps || l>=layers || !seen[b].emplace(s,l).second)return 3;
        std::vector<uint32_t> ids(b*8);
        std::map<unsigned,std::vector<unsigned>> expected;
        for(unsigned r=0;r<ids.size();++r){
            if(!(in>>ids[r]))return 4;
            expected[ids[r]].push_back(r);
        }
        if(in>>tag)return 5;
        if(!plan.build(ids,experts,8) || plan.count!=expected.size() ||
           plan.rows!=ids.size() || plan.top_k!=8)return 6;
        unsigned i=0,j=0;
        for(const auto& [e,rs]:expected){
            auto g=plan.groups[i++];
            if(g.expert!=e || g.first!=j || g.rows!=rs.size())return 7;
            for(unsigned r:rs){
                if(plan.row_to_route[j]!=r || plan.route_to_row[r]!=j)return 8;
                ++j;
            }
        }
        decltype(plan)::TokenSchedule wave;
        if(plan.schedule_tokens(0,wave) || plan.schedule_tokens(b,wave) ||
           plan.schedule_tokens(b+1,wave))return 24;
        for(unsigned tokens=1;tokens<b;++tokens){
            std::array<bool,288> early{};
            for(unsigned r=0;r<tokens*8;++r)early[ids[r]]=true;
            const auto needed=unsigned(std::count(early.begin(),early.end(),true));
            if(plan.schedule_tokens(tokens,wave)!=(needed<plan.count) ||
               wave.prefix!=needed)return 25;
            unsigned pos=0;
            for(bool first:{true,false})for(unsigned p=0;p<plan.count;++p){
                if(early[plan.groups[p].expert]==first && wave.product[pos++]!=p)return 26;
            }
            if(pos!=plan.count)return 27;
        }
        decltype(plan)::Schedule schedule;
        if(plan.schedule(plan.rows+1,schedule) || schedule.prefix || schedule.complete)return 12;
        std::vector<unsigned> order(plan.count);
        for(unsigned p=0;p<plan.count;++p)order[p]=p;
        std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){
            return plan.groups[a].rows>plan.groups[b].rows;
        });
        const unsigned ready=b==8?24u:b==16?72u:b==32?144u:4u;
        for(unsigned cut:{0u,plan.rows/4,plan.rows/2,plan.rows*3/4,plan.rows,ready}){
            if(!plan.schedule(cut,schedule))return 13;
            unsigned task=0;
            for(unsigned p=0;p<plan.count;++p){
                if(schedule.product[p]!=order[p] || (p<schedule.prefix)!=(task<cut))return 14;
                auto g=plan.groups[order[p]];
                for(unsigned r:expected.at(g.expert)){
                    if(plan.row_to_route[schedule.task_row[task++]]!=r)return 15;
                }
                if((p<schedule.complete)!=(task<=cut))return 17;
            }
            if(task!=plan.rows || schedule.prefix>plan.count || schedule.complete>schedule.prefix ||
               schedule.prefix-schedule.complete>1)return 16;
            decltype(plan)::Schedule fit;
            if(!plan.schedule(cut,fit,true) || fit.prefix!=schedule.prefix ||
               fit.complete<schedule.complete || fit.complete>fit.prefix)return 18;
            auto reference=order;
            unsigned whole=0;
            for(unsigned i=0;i<schedule.complete;++i)whole+=plan.groups[order[i]].rows;
            auto pos=reference.begin()+schedule.complete;
            auto match=std::find_if(pos,reference.end(),[&](unsigned g){
                return plan.groups[g].rows==cut-whole;
            });
            if(match!=reference.end())std::rotate(pos,match,match+1);
            task=0;
            for(unsigned i=0;i<plan.count;++i){
                if(fit.product[i]!=reference[i] || (i<fit.prefix)!=(task<cut))return 19;
                for(unsigned r:expected.at(plan.groups[reference[i]].expert))
                    if(plan.row_to_route[fit.task_row[task++]]!=r)return 20;
                if((i<fit.complete)!=(task<=cut))return 21;
            }
            if(task!=plan.rows)return 22;
        }
        if(s>steps-64){
            inputs[b]+=plan.rows;
            products[b]+=plan.count;
            decltype(plan)::Schedule fit;
            if(!plan.schedule(ready,schedule) || !plan.schedule(ready,fit,true))return 23;
            split[b]+=schedule.prefix-schedule.complete;
            remaining[b]+=fit.prefix-fit.complete;
            if(fit.complete>schedule.complete)unlocked[b]+=plan.groups[fit.product[fit.complete-1]].rows;
        }
    }
    for(unsigned b:{1u,8u,16u,32u}){
        if(seen[b].size()!=steps*layers)return 9;
        std::cout<<name<<" B="<<b<<" verified="<<seen[b].size()
                 <<" measured_routes="<<inputs[b]<<" groups="<<products[b]
                 <<" split="<<split[b]<<" remaining="<<remaining[b]<<" earlier_rows="<<unlocked[b]<<"\n";
    }
    const std::array<uint32_t,6> ids{0,1,2,2,1,0};
    if(!plan.build(ids,3,3) || plan.count!=3 || plan.rows!=6)return 10;
    for(const auto& [e,k]:{std::pair{3u,0u},{2u,3u},{3u,4u},{289u,3u},{3u,2u}}){
        if(plan.build(ids,e,k) || plan.count || plan.rows || plan.top_k)return 11;
    }
}
