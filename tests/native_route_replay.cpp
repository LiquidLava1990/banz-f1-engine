// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Eight routes per token, expert-major inputs, FP8 +/-1, K128 scales = 1.
// Usage: native_route_replay 5 qwen-route.log glm-route.log (BANZ_ROUTE_REPLAY_EXPORT).
// Optional final argument widths sweeps bounded MME group sizes both ways
// on full warm captures, omitting Qwen seed and GLM warmup steps.
// Select the 10th, 50th and 90th percentiles by number of distinct experts.
// Mode 2 times both engines in one chain. No overlap or end-to-end gain is assumed.
// Mode 3 uses independent expert products with a single final signal.
// Compare identical projections, excluding routing, activation and scattering.
#include "banz/hw_direct_scal.hpp"
#include "banz/expert_products.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/native_tpc_projection.hpp"
#ifdef BANZ_HBM_READ_TRACE
#include "hbm_read_trace.hpp"
#endif
#include <algorithm>
#include <bit>
#include <fstream>
#include <map>
#include <sstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    bool profile=false;
#ifdef BANZ_HBM_READ_TRACE
    // Link hl-thunk and configure profileApi with payload 13 on all controllers.
    // Read counts are diagnostic only. Time separate launches without capture.
    profile=argc==5 && (std::string(argv[4])=="hbm" || std::string(argv[4])=="hbm3");
    const auto expected_tracks=profile && std::string(argv[4])=="hbm3"?3u:12u;
#endif
    const bool widths=profile || (argc==5 && std::string(argv[4])=="widths");
    if((argc!=4 && !widths) || std::string(argv[1])!="5") return 2;
    using namespace ge::native_tpc;
    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned unit=1u<<20, input=unit, ids=3*unit, scales=4*unit;
    constexpr unsigned out=5*unit, weights=7*unit, size=weights+1024*unit;
    auto dev=card.alloc_hbm(size,&error);
    check(dev.valid());
    const auto base=dev.dev_va;
    std::vector<uint8_t> buf(size);
    const auto host=card.map_host(buf.data(),size,&error);
    check(host!=0);
    constexpr unsigned n=1024;
    for(unsigned k:{2048u,4096u}) {
        const unsigned max_experts=256;
        RoutedProjection plan(n,k/128,0,BroadcastSchedule::Load,WeightLayout::NFast,
                              DotOrder::FourWay,4);
        std::memcpy(buf.data(),plan.code().data(),plan.code().size_bytes());
        for(unsigned e=0;e<max_experts;++e) {
            for(unsigned i=0;i<k;++i) for(unsigned j=0;j<n;++j)
                buf[weights+(e*k+i)*n+j]=(std::popcount(i&(j^(e*53)))&1)?0xb8:0x38;
        }
        for(unsigned i=0;i<max_experts*(k/128)*(n/128);++i) {
            float one=1.f;
            std::memcpy(buf.data()+scales+4*i,&one,4);
        }
        check(card.memcpy_h2d(base,host,size,nullptr,&error));
        std::ifstream log(argv[k==2048?2:3]);
        std::map<unsigned,std::vector<std::vector<unsigned>>> samples;
        for(std::string line;std::getline(log,line);) {
            if(!line.starts_with("ROUTE_IDS,")) continue;
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream stream(line);
            std::string tag;
            unsigned batch,step,layer;
            if(!(stream>>tag>>batch>>step>>layer)||!batch||batch>32) return 6;
            std::vector<unsigned> route(batch*8);
            for(auto& id:route) if(!(stream>>id)||id>=(k==2048?256u:288u)) return 7;
            if(stream>>tag) return 8;
            if(widths && step<=(k==2048?2u:3u))continue;
            samples[batch].push_back(route);
        }
        for(unsigned users:{1u,8u,16u,32u}) {
            auto& cases=samples[users];
            if(cases.empty() || (widths && cases.size()!=64*(k==2048?40u:42u))) return 9;
            auto histogram=[](const auto& route) {
                std::map<unsigned,std::vector<unsigned>> h;
                for(unsigned i=0;i<route.size();++i) h[route[i]].push_back(i/8);
                return h;
            };
            std::stable_sort(cases.begin(),cases.end(),[&](const auto& a,const auto& b){
                return histogram(a).size()<histogram(b).size();
            });
            for(unsigned percentile:{10u,50u,90u}) {
                if(profile && (percentile!=50 || (k==4096 && users==32)))continue;
                const auto h=histogram(cases[(cases.size()-1)*percentile/100]);
                const unsigned rows=users*8,count=h.size();
                std::vector<unsigned> tokens,expert,frequency;
                for(unsigned pass:{1u,2u}) for(const auto& [id,group]:h) {
                    if((group.size()==1)!=(pass==1)) continue;
                    for(auto t:group) { tokens.push_back(t);expert.push_back(frequency.size()); }
                    frequency.push_back(group.size());
                }
                std::vector<int> expected(rows*n);
                for(unsigned r=0;r<rows;++r) {
                    const unsigned e=expert[r], token=tokens[r];
                    std::memcpy(buf.data()+ids+4*r,&e,4);
                    std::vector<int> x(k);
                    unsigned rng=token+101;
                    for(unsigned i=0;i<k;++i) {
                        rng=rng*1664525u+1013904223u;
                        x[i]=(rng>>31)?-1:1;
                        buf[input+r*k+i]=x[i]<0?0xb8:0x38;
                    }
                    for(unsigned d=1;d<k;d*=2)
                        for(unsigned i=0;i<k;i+=2*d)
                            for(unsigned j=i;j<i+d;++j) {
                                const int a=x[j],b=x[j+d];
                                x[j]=a+b;
                                x[j+d]=a-b;
                            }
                    for(unsigned j=0;j<n;++j) expected[r*n+j]=x[(j^(e*53))&(k-1)];
                }
                check(card.memcpy_h2d(base+input,host+input,scales-input,nullptr,&error));
                // Width sweeps mirror the order. The separate HBM diagnostic
                // compares native TPC, per-route MME and per-expert MME.
                std::vector<unsigned> schedule{0,1,2,3};
                if(profile){
                    schedule={0,1,32};
                }else if(widths){
                    schedule={0};
                    for(unsigned limit:{1u,2u,3u,4u,5u,8u,10u,16u,32u})
                        if(limit<=users)schedule.push_back(limit);
                    auto forward=schedule;
                    schedule.insert(schedule.end(),forward.rbegin(),forward.rend());
                }
                for(unsigned option:schedule) {
                    const unsigned mode=widths && option?3:option;
                    const unsigned limit=widths?option:32;
                    // 0 all TPC, 1 grouped MME, 2 TPC singletons then grouped MME.
                    unsigned singles=std::count(frequency.begin(),frequency.end(),1u);
                    const unsigned tpc_rows=mode==0?rows:mode==2?singles:0;
                    std::vector<ge::ChainOpSpec> ops;
                    std::vector<ge::ExpertProduct> products;
                    if(tpc_rows) {
                        ge::ChainOpSpec op{};
                        op.tpc=plan.bind(tpc_rows,count,base,base+input,base+weights,base+out,base+ids,base+scales);
                        ops.push_back(op);
                    }
                    using Template=decltype(ge::synthesize_gaudi2_mme_template(
                        {1,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1}));
                    std::map<unsigned,Template> templates;
                    for(unsigned r=tpc_rows;r<rows;) {
                        const unsigned e=expert[r],m=frequency[e];
                        if(mode==3){
                            for(unsigned left=m;left;){
                                const unsigned take=std::min(left,limit);
                                products.push_back({take,base+input+r*k,base+weights+e*k*n,base+out+4*r*n});
                                r+=take;
                                left-=take;
                            }
                            continue;
                        }
                        auto& desc=templates[m];
                        if(!desc) desc=ge::synthesize_gaudi2_mme_template(
                            {m,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1});
                        check(desc && ge::validate_gaudi2_mme_desc(*desc,&error));
                        ge::ChainOpSpec op{};
                        op.engine_group=ge::kScalGroupMme;
                        op.mme_tmpl=&*desc;
                        op.mme_addr_a=base+input+r*k;
                        op.mme_addr_b=base+weights+e*k*n;
                        op.mme_addr_c=base+out+4*r*n;
                        ops.push_back(op);
                        r+=m;
                    }
                    std::fill_n(buf.data()+out,2*unit,0xa5);
                    check(card.memcpy_h2d(base+out,host+out,2*unit,nullptr,&error));
                    ge::PreparedChain chain;
                    ge::ChainBuildOptions opts;
                    opts.enable_mme_hw_autosignal=true;
                    opts.enable_qman_compaction=true;
                    const auto before=std::chrono::steady_clock::now();
                    if(mode==3)check(ge::prepare_expert_products(card,k,n,products,chain,&error));
                    else check(card.prepare_chain(ops,chain,opts,&error));
                    const double prepare_us=std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-before).count();
                    std::vector<double> times;
                    for(int rep=-5;rep<51;++rep) {
                        auto start=std::chrono::steady_clock::now();
                        check(card.launch_chain_sync(chain,nullptr,&error));
                        if(rep>=0) times.push_back(std::chrono::duration<double,std::micro>(
                            std::chrono::steady_clock::now()-start).count());
                    }
#ifdef BANZ_HBM_READ_TRACE
                    if(profile){
                        std::fill_n(buf.data()+out,2*unit,0xa5);
                        check(card.memcpy_h2d(base+out,host+out,2*unit,nullptr,&error));
                        ge::HbmReadTrace trace;
                        check(trace.capture(card.fd(),[&]{return card.launch_chain_sync(chain,nullptr,&error);}));
                        std::printf("HBM K=%u B=%u width=%u reads=%lu tracks=%zu",k,users,limit,
                                    static_cast<unsigned long>(trace.reads),trace.per_controller.size());
                        for(auto [id,reads]:trace.per_controller)
                            std::printf(" %u:%lu",id,static_cast<unsigned long>(reads));
                        std::puts("");
                        check(trace.reads && trace.per_controller.size()==expected_tracks);
                    }
#endif
                    card.free_prepared_chain(chain);
                    check(card.memcpy_d2h(host+out,base+out,2*unit,nullptr,&error));
                    for(unsigned r=0;r<rows;++r) for(unsigned j=0;j<n;++j) {
                        unsigned col=r>=tpc_rows?j:(j/256)*256+(j%4)*64+(j%256)/4;
                        float got;
                        std::memcpy(&got,buf.data()+out+4*(r*n+col),4);
                        if(got!=expected[r*n+j]) {
                            std::fprintf(stderr,"mode=%u K=%u row=%u col=%u got=%g expected=%d\n",
                                mode,k,r,j,got,expected[r*n+j]);
                            return 4;
                        }
                    }
                    if(!std::all_of(buf.begin()+out+4*rows*n,buf.begin()+weights,
                                    [](uint8_t x){return x==0xa5;})) return 5;
                    std::sort(times.begin(),times.end());
                    std::printf("SCHEDULE K=%u users=%u experts=%u percentile=%u singles=%u mode=%u ops=%zu exact=%u p10=%.2f median=%.2f p90=%.2f prepare_us=%.2f width=%u\n",
                        k,users,count,percentile,singles,mode,ops.size()+products.size(),rows*n,times[5],times[25],times[45],prepare_us,limit);
                    std::fflush(stdout);
                }
            }
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
