// SPDX-License-Identifier: Apache-2.0
// No device required. Check the map and addresses sent to a split scheduler.
#include "banz/c2_mix.hpp"
#include "banz/c2_gate.hpp"
#include <cstdio>
#include <cstring>

int main(){
    ge::C2MixInvocation x{0x1000000,1,2,3,4,0x10000000,6,7,8,9,10};
    std::array<uint32_t,256> ids{};
    std::array<uint32_t,512> map{};
    for(unsigned b:{1u,8u,16u,32u}){
        for(unsigned r=0;r<8*b;++r)ids[r]=r%8;
        const std::span<const uint32_t> routes{ids.data(),8*b};
        const uint64_t dst=0x120000000ULL,required=8192*b;
        ge::C2GateInvocation gate{0x3000000,1,2,3,4,5,6,7,8};
        auto down=x;
        down.inputs=gate.mid();
        down.scales=gate.mid_sc();
        down.residual=0x100000000ULL;
        auto addr=[](const auto& t){return (uint64_t(t.base_addr_high)<<32)|t.base_addr_low;};
        unsigned sent=0;
        auto upload=[&](auto...){++sent;return true;};
        auto prepare=[&](bool verify,uint64_t expected){
            return gate.prepare_scheduled_pair<true>(routes,4,down,verify,upload,
                [&](const auto&,const auto&,const auto&,const auto&,unsigned,const auto&,
                    const auto& finish,unsigned){
                    const auto& t=finish[2].tpc.tensors;
                    return t.size()==4 && addr(t[2])==down.residual && addr(t[3])==expected &&
                           t[3].dim_0_size==4096 && t[3].dim_1_size==b;
                });
        };
        if(!prepare(false,down.residual) || !prepare(true,down.candidate()))return 11;
        gate.route_map=0x400000000ULL;
        gate.route_capacity=routes.size()*16;
        if(!gate.prepare_grouped(routes,[&](auto va,auto,auto len){
                return va==gate.route_map && len==gate.route_capacity;
            },[&](const auto&,const auto& pack,const auto& tail){
                return addr(pack.tpc.tensors[1])==gate.route_map &&
                       addr(tail[0].tpc.tensors[1])==gate.route_map &&
                       addr(tail[0].tpc.tensors[4])==gate.mid()+3*gate.mib/4;
            }))return 40;
        const auto before=sent;
        --gate.route_capacity;
        if(prepare(false,down.residual))return 41;
        ++gate.route_capacity;
        for(uint64_t va:{gate.scratch,gate.mid(),down.scratch,down.residual,uint64_t(9),uint64_t(UINT64_MAX-7)}){
            gate.route_map=va;
            if(prepare(false,down.residual) || sent!=before)return 42;
        }
        gate.route_map=gate.route_capacity=0;
        down.output={dst,required};
        if(!prepare(false,dst))return 12;
        gate.layout=down.layout=ge::ExpertWeightLayout::NxK;
        if(!prepare(false,dst) || prepare(true,dst))return 13;
        for(uint64_t invalid:std::array<uint64_t,7>{0,dst+1,UINT64_MAX-255,
                down.residual-256,down.scratch,gate.scratch,down.weights}){
            down.output={invalid,required};
            if(prepare(false,invalid))return 14;
        }
        down.output={dst,required-1};
        if(prepare(false,dst) || sent!=4)return 15;
    }
    std::puts("PASS 4 batch sizes, both merge layouts, preserved residual, invalid destinations rejected before upload");
    unsigned uploads=0,dispatches=0;
    for(unsigned b:{8u,16u,32u}){
        unsigned rows=8*b;
        for(unsigned r=0;r<rows;++r)ids[r]=(287-r%8);
        auto upload=[&](uint64_t addr,const void* src,size_t len){
            if(addr!=x.scratch+x.mib/4 || len!=8*rows)return false;
            std::memcpy(map.data(),src,len);
            ++uploads;
            return true;
        };
        auto run=[&](const auto& groups,const auto& pack,const auto& tail){
            if(groups.size()!=8 || pack.tpc.grid_size[0]!=rows ||
               tail[2].tpc.grid_size[0]!=32*b)return false;
            for(unsigned j=0;j<8;++j){
                const auto& g=groups[j];
                if(g.rows!=b || g.weight!=x.weights+6*x.mib*(280+j) ||
                   g.input!=x.scratch+j*b*512 ||
                   g.output!=x.scratch+x.mib+j*b*4096*4)return false;
            }
            for(unsigned r=0;r<rows;++r)
                if(map[2*r]!=(7-r%8)*b+r/8 || map[2*r+1]!=3*ids[r])return false;
            ++dispatches;
            return true;
        };
        auto invoke=[&](){return x.prepare({ids.data(),rows},true,upload,run);};
        if(!invoke())return 1;
        ge::C2GateInvocation gate{0x3000000,1,2,3,4,5,6,7,8};
        auto down=x;
        down.inputs=gate.mid();
        down.scales=gate.mid_sc();
        down.pack_code=0;
        unsigned paired=0;
        auto transfer=[&](uint64_t addr,const void* data,size_t len){
            if(addr+rows*8!=gate.down_routes(rows) || len!=16*rows)return false;
            const auto* words=static_cast<const uint32_t*>(data);
            for(unsigned r=0;r<rows;++r){
                if(words[2*r]!=map[2*r] || words[2*r+1]!=ids[r] ||
                   words[2*rows+2*r]!=map[2*r] || words[2*rows+2*r+1]!=map[2*r+1])return false;
            }
            return ++paired==1;
        };
        auto launch=[&](const auto& groups,const auto&,const auto& tail){
            return groups.size()==8 && tail.size()==3 && ++paired==2;
        };
        auto consume=[&](const auto& groups,const auto& tail){
            if(groups.size()!=8 || tail.size()!=3)return false;
            for(unsigned j=0;j<8;++j)
                if(groups[j].input!=gate.mid()+j*b*512 || groups[j].rows!=b)return false;
            return ++paired==3;
        };
        if(!gate.prepare_grouped({ids.data(),rows},transfer,launch) ||
           !down.prepare_grouped({ids.data(),rows},false,gate.down_routes(rows),consume) ||
           down.prepare_grouped({ids.data(),rows},false,0,consume) || paired!=3)return 5;
        gate.layout=down.layout=ge::ExpertWeightLayout::NxK;
        paired=0;
        if(!gate.prepare_grouped({ids.data(),rows},transfer,
            [&](const auto& groups,const auto& pack,const auto& tail){
                return tail[1].tpc.tensors.at(1).dim_1_stride==4096 && launch(groups,pack,tail);
            }) || !down.prepare_grouped({ids.data(),rows},false,gate.down_routes(rows),
            [&](const auto& groups,const auto& tail){
                return tail[1].tpc.tensors.at(1).dim_1_stride==512 && consume(groups,tail);
            }) || paired!=3)return 6;
        // Two singleton experts sort behind the seven full groups and
        // one shortened group. Split inside the second product.
        auto varied=ids;
        varied[0]=0;
        varied[8]=1;
        const unsigned ready=b+1;
        unsigned scheduled=0;
        std::array<uint32_t,1024> pairs{};
        auto publish=[&](uint64_t addr,const void* data,size_t len){
            if(addr+8*rows!=gate.down_routes(rows) || len!=16*rows)return false;
            std::memcpy(pairs.data(),data,len);
            return ++scheduled==1;
        };
        auto pipeline=[&](const auto& groups,const auto& pack,const auto& early,
                          const auto& late,unsigned prefix){
            if(prefix!=2 || groups.size()!=10 || pack.tpc.grid_size[0]!=rows)return false;
            for(unsigned j=0;j<3;++j){
                if(early[j].tpc.grid_size[0]!=ready || early[j].tpc.base_cord[0] ||
                   late[j].tpc.grid_size[0]!=rows-ready || late[j].tpc.base_cord[0]!=ready)return false;
            }
            std::array<bool,256> seen{};
            unsigned task=0,last=rows;
            for(auto& g:groups){
                if(g.rows>last)return false;
                last=g.rows;
                for(unsigned i=0;i<g.rows;++i,++task){
                    unsigned p=pairs.at(2*task),r=p>>8,row=p&255,e=pairs.at(2*task+1);
                    if(r>=rows || seen[r] || varied[r]!=e || g.weight!=gate.weights+6*gate.mib*e ||
                       gate.scratch+4096*row!=g.input+4096*i ||
                       pairs[2*rows+2*r]!=row || pairs[2*rows+2*r+1]!=3*e)return false;
                    seen[r]=true;
                }
            }
            return task==rows && ++scheduled==2;
        };
        if(gate.prepare_scheduled({varied.data(),rows},0,publish,pipeline) ||
           gate.prepare_scheduled({varied.data(),rows},rows,publish,pipeline) ||
           !gate.prepare_scheduled({varied.data(),rows},ready,publish,pipeline) || scheduled!=2)return 8;
        auto joined=[&](const auto& groups,const auto& pack,const auto& early,
                        const auto& late,unsigned prefix,const auto& products,const auto& tail){
            if(!pipeline(groups,pack,early,late,prefix) || products.size()!=groups.size() ||
               tail[2].tpc.grid_size[0]!=b*32)return false;
            unsigned row=0;
            for(const auto& g:products){
                if(g.input!=gate.mid()+512*row || g.output!=down.scratch+down.mib+16384*row)
                    return false;
                for(unsigned j=0;j<g.rows;++j,++row){
                    unsigned task=0;
                    while(task<rows && (pairs[2*task]&255)!=row)++task;
                    if(task==rows || g.weight!=down.weights+6*down.mib*pairs[2*task+1])return false;
                }
            }
            return row==rows;
        };
        auto pair=[&](const auto& d){
            return gate.prepare_scheduled_pair({varied.data(),rows},ready,d,true,publish,joined);
        };
        scheduled=0;
        auto bad=down;
        ++bad.inputs;
        if(pair(bad))return 9;
        bad=down;
        ++bad.scales;
        if(pair(bad))return 9;
        bad=down;
        bad.scratch=gate.scratch-down.bytes+1;
        if(pair(bad))return 9;
        bad.scratch=gate.scratch+gate.bytes-1;
        if(pair(bad) || scheduled || !pair(down) || scheduled!=2)return 9;
        // A rejected down binding must not publish a new map to a live gate.
        scheduled=0;
        bad=down;
        bad.layout=static_cast<ge::ExpertWeightLayout>(99);
        if(pair(bad) || scheduled)return 11;
        bad=down;
        bad.repair_code=0;
        if(pair(bad) || scheduled)return 12;
        // Match the mixed projection layout with the actual decode boundary.
        gate.layout=ge::ExpertWeightLayout::KxN;
        if(!gate.prepare_scheduled_pair<true>({varied.data(),rows},b==8?24u:9*b/2,
            down,false,publish,[&](const auto&,const auto&,const auto& early,
                                   const auto& late,unsigned,const auto&,const auto& tail,unsigned){
                for(const auto* ops:{&early,&late}){
                    const auto& w=ops->at(1).tpc.tensors.at(1);
                    if(w.dim_0_size!=1024 || w.dim_1_stride!=1024 ||
                       w.dim_1_size!=287*6144+4096)return false;
                }
                const auto& w=tail[1].tpc.tensors.at(1);
                return w.dim_0_size==512 && w.dim_1_stride==512 &&
                       w.dim_1_size==(3*287+1)*4096 && scheduled==1;
            }))return 13;
        gate.layout=ge::ExpertWeightLayout::NxK;
        scheduled=0;
        if(!gate.prepare_scheduled_pair<true,true>({varied.data(),rows},ready,down,true,publish,
            [&](const auto& groups,const auto&,const auto&,const auto&,unsigned prefix,
                const auto& products,const auto&,unsigned complete){
                if(scheduled!=1 || prefix!=2 || complete!=2 || groups.size()!=products.size() ||
                   groups[0].rows!=b || groups[1].rows!=1)return false;
                unsigned task=0;
                for(unsigned i=0;i<groups.size();++i){
                    const auto& g=groups[i];
                    if(g.rows!=products[i].rows || g.weight-gate.weights!=products[i].weight-down.weights ||
                       g.input-gate.scratch!=8*(products[i].input-gate.mid()))return false;
                    for(unsigned j=0;j<g.rows;++j,++task){
                        const auto packed=pairs.at(2*task),r=packed>>8,row=packed&255;
                        if(r>=rows || pairs[2*rows+2*r]!=row || varied[r]!=pairs[2*task+1] ||
                           gate.scratch+4096*row!=g.input+4096*j)return false;
                    }
                }
                return task==rows;
            }))return 14;
        for(unsigned cut:{1u,b,b+1,2*b,rows-1}){
            scheduled=0;
            if(!gate.prepare_scheduled_pair<true>({varied.data(),rows},cut,down,true,publish,
                [&](const auto& groups,const auto&,const auto&,const auto&,unsigned prefix,
                    const auto& products,const auto&,unsigned complete){
                    if(products.size()!=groups.size() || scheduled!=1)return false;
                    unsigned done=0;
                    for(unsigned i=0;i<groups.size();++i){
                        const auto& g=groups[i];
                        const auto& d=products[i];
                        if((done<cut)!=(i<prefix) || g.rows!=d.rows ||
                           g.weight-gate.weights!=d.weight-down.weights ||
                           g.input-gate.scratch!=8*(d.input-gate.mid()))return false;
                        done+=g.rows;
                        if((done<=cut)!=(i<complete))return false;
                    }
                    return done==rows;
                }))return 10;
        }
        gate.layout=down.layout=static_cast<ge::ExpertWeightLayout>(99);
        paired=0;
        if(gate.prepare_grouped({ids.data(),rows},transfer,launch) ||
           down.prepare_grouped({ids.data(),rows},false,gate.down_routes(rows),consume) || paired)return 7;
        std::swap(ids[0],ids[9]); // same histogram, two tokens have duplicate IDs
        if(invoke())return 2;
        std::swap(ids[0],ids[9]);
        ids[0]=288;
        if(invoke())return 3;
    }
    if(uploads!=3 || dispatches!=3)return 4;
    std::puts("PASS 3 mixed layouts, 6 rejected before upload, 15 pipeline cuts, 3 shared plans, 12 invalid bindings, 3 scheduled maps, 6 invalid splits, 3 maps, 6 paired transfers, 3 NxK stride pairs, 6 invalid layouts, 3 missing maps, 3 duplicates, 3 out-of-range");
}
