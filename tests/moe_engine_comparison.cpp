// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Eight routes per token, expert-major inputs, FP8 +/-1, K128 scales = 1.
// Compare identical projections, excluding routing, activation and scattering.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/native_tpc_projection.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1])!="5") return 2;
    using namespace ge::native_tpc;
    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned unit=1u<<20, input=unit, ids=3*unit, scales=4*unit;
    constexpr unsigned out=5*unit, weights=7*unit, size=weights+256*unit;
    auto dev=card.alloc_hbm(size,&error);
    check(dev.valid());
    const auto base=dev.dev_va;
    std::vector<uint8_t> buf(size);
    const auto host=card.map_host(buf.data(),size,&error);
    check(host!=0);
    constexpr unsigned n=1024;
    for(unsigned k:{2048u,4096u}) {
        const unsigned max_experts=256*unit/(n*k);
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
        for(unsigned users:{1u,8u,16u,32u}) for(unsigned count:{8u,32u,64u,128u}) {
            const unsigned rows=users*8;
            if(count>rows || count>max_experts) continue;
            const unsigned group=rows/count;
            std::vector<int> expected(rows*n);
            for(unsigned r=0;r<rows;++r) {
                const unsigned e=r/group, token=(e/8)*group+r%group;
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
            for(unsigned mode:{0u,1u,2u}) {
                const unsigned m=mode==1?1:group;
                auto desc=ge::synthesize_gaudi2_mme_template(
                    {m,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1});
                check(desc && ge::validate_gaudi2_mme_desc(*desc,&error));
                std::vector<ge::ChainOpSpec> ops;
                if(!mode) {
                    ge::ChainOpSpec op{};
                    op.tpc=plan.bind(rows,count,base,base+input,base+weights,base+out,base+ids,base+scales);
                    ops.push_back(op);
                } else {
                    for(unsigned r=0;r<rows;r+=m) {
                        ge::ChainOpSpec op{};
                        op.engine_group=ge::kScalGroupMme;
                        op.mme_tmpl=&*desc;
                        op.mme_addr_a=base+input+r*k;
                        op.mme_addr_b=base+weights+(r/group)*k*n;
                        op.mme_addr_c=base+out+4*r*n;
                        ops.push_back(op);
                    }
                }
                std::fill_n(buf.data()+out,2*unit,0xa5);
                check(card.memcpy_h2d(base+out,host+out,2*unit,nullptr,&error));
                ge::PreparedChain chain;
                ge::ChainBuildOptions opts;
                opts.enable_mme_hw_autosignal=true;
                opts.enable_qman_compaction=true;
                check(card.prepare_chain(ops,chain,opts,&error));
                std::vector<double> times;
                for(int rep=-5;rep<51;++rep) {
                    auto start=std::chrono::steady_clock::now();
                    check(card.launch_chain_sync(chain,nullptr,&error));
                    if(rep>=0) times.push_back(std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count());
                }
                card.free_prepared_chain(chain);
                check(card.memcpy_d2h(host+out,base+out,2*unit,nullptr,&error));
                for(unsigned r=0;r<rows;++r) for(unsigned j=0;j<n;++j) {
                    unsigned col=mode?j:(j/256)*256+(j%4)*64+(j%256)/4;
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
                std::printf("SCHEDULE K=%u users=%u experts=%u mode=%u ops=%zu exact=%u p10=%.2f median=%.2f p90=%.2f us\n",
                    k,users,count,mode,ops.size(),rows*n,times[5],times[25],times[45]);
                std::fflush(stdout);
            }
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
