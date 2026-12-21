// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Real GLM down projection. Compare compacted TPC and grouped MME to captured FP32 outputs.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/native_tpc_projection.hpp"
#include "banz/chained_step_ecb.hpp"
#include <algorithm>
#include <bit>
#include <map>
#include <fstream>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if(argc!=3 || std::string(argv[1])!="5") return 2;
    using namespace ge::native_tpc;
    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned n=4096,k=512,unit=1u<<20,input=unit,packed=2*unit,ids=3*unit,scales=4*unit;
    constexpr unsigned out=5*unit,weights=22*unit,size=weights+512*unit;
    auto dev=card.alloc_hbm(size,&error);
    check(dev.valid());
    const auto base=dev.dev_va;
    std::vector<uint8_t> buf(size);
    const auto host=card.map_host(buf.data(),size,&error);
    check(host!=0);
    for(unsigned b:{8u,16u,32u}) {
        const unsigned rows=b*8;
        std::ifstream f(std::string(argv[2])+"/down"+std::to_string(b)+".bin",std::ios::binary);
        auto read=[&](void* dest,size_t bytes){
            if(!f.read(static_cast<char*>(dest),bytes)){std::fprintf(stderr,"short capture\n"); std::exit(6);}
        };
        std::vector<unsigned> original(rows),order,group,expert;
        std::vector<uint8_t> x(k*rows);
        std::vector<float> oracle(n*rows);
        read(original.data(),rows*4);read(x.data(),rows*k);read(oracle.data(),oracle.size()*4);
        std::map<unsigned,std::vector<unsigned>> routes;
        std::map<unsigned,unsigned> compact;
        for(unsigned r=0;r<rows;++r){
            const unsigned id=original[r];
            if(id>=288) return 7;
            if(routes[id].empty()){
                unsigned e=compact.size();
                compact[id]=e;
                read(buf.data()+weights+e*n*k,n*k);
                read(buf.data()+scales+e*512,512);
            }
            routes[id].push_back(r);
        }
        if(f.peek()!=EOF) return 8;
        unsigned singles=0;
        for(unsigned pass:{1u,2u}) for(auto& [id,list]:routes) {
            if((list.size()==1)!=(pass==1)) continue;
            singles+=list.size()==1;
            for(unsigned r:list) {
                unsigned row=order.size(),e=compact[id];
                order.push_back(r);group.push_back(list.size());expert.push_back(e);
                std::memcpy(buf.data()+ids+4*row,&e,4);
                std::memcpy(buf.data()+input+k*row,x.data()+k*r,k);
                for(unsigned p=0;p<4;++p)
                    std::memcpy(buf.data()+packed+(p*rows+row)*128,x.data()+k*r+p*128,128);
            }
        }
        auto scale=[&](unsigned e,unsigned nb,unsigned p) {
            float s;
            std::memcpy(&s,buf.data()+scales+e*512+4*(32*p+nb),4);
            return s;
        };
        // Independent four-bank CPU reference. Decode Gaudi 2 E4M3 without
        // rounding away small values. Only the scale FMA is contracted.
        float lut[256]{};
        for(unsigned c=0;c<256;++c) {
            const int exp=(c>>3)&15;
            lut[c]=exp==15?NAN:std::ldexp(float((c&7)+(exp?8:0))*(c&128?-1:1),exp?exp-10:-9);
        }
        unsigned cpu_diff=0, cpu_nonfinite=0, whole_diff=0;
        std::vector<float> sums(4*n),cpu(n),whole(n);
        for(unsigned r=0;r<rows;++r) {
            std::fill(cpu.begin(),cpu.end(),0.f);
            std::fill(whole.begin(),whole.end(),0.f);
            for(unsigned p=0;p<4;++p){
                std::fill(sums.begin(),sums.end(),0.f);
                for(unsigned i=p*128;i<(p+1)*128;++i){
                    const float a=lut[buf[input+r*k+i]];
                    const auto* w=buf.data()+weights+(expert[r]*k+i)*n;
                    auto* accum=sums.data()+(i%4)*n;
                    for(unsigned j=0;j<n;++j)accum[j]+=a*lut[w[j]];
                }
                for(unsigned j=0;j<n;++j){
                    float dot=(sums[j]+sums[j+n])+(sums[j+2*n]+sums[j+3*n]);
                    cpu[j]=std::fma(dot,scale(expert[r],j/128,p),cpu[j]);
                    whole[j]+=dot;
                }
            }
            for(unsigned j=0;j<n;++j){
                const unsigned col=(j/256)*256+(j%4)*64+(j%256)/4;
                const float want=oracle[order[r]*n+col];
                cpu_diff+=cpu[j]!=want;
                cpu_nonfinite+=!std::isfinite(cpu[j])||!std::isfinite(want);
                whole_diff+=whole[j]*scale(expert[r],j/128,0)!=want;
            }
        }
        std::printf("CPU B=%u values=%u four_bank_diff=%u scale_once_diff=%u invalid=%u\n",b,rows*n,cpu_diff,whole_diff,cpu_nonfinite);
        unsigned varied=0;
        for(unsigned e=0;e<compact.size();++e) for(unsigned j=0;j<32;++j)
            for(unsigned p=1;p<4;++p) varied+=scale(e,j,p)!=scale(e,j,0);
        std::printf("INPUT B=%u unique=%zu singles=%u varied_scales=%u\n",b,compact.size(),singles,varied);
        check(card.memcpy_h2d(base,host,weights+compact.size()*k*n,nullptr,&error));
        if(cpu_diff || cpu_nonfinite || varied) return 11;
        struct Arm { unsigned mode, tile=16, policy=0, rate=4; };
        std::vector<Arm> arms;
        for(unsigned tile:{1u,4u,8u,16u}) for(unsigned policy:{0u,1u,2u,3u,3u,2u,1u,0u})
            arms.push_back({0,tile,policy});
        for(unsigned mode:{1u,2u}) for(unsigned rate:{4u,2u,8u,1u,1u,8u,2u,4u})
            arms.push_back({mode,16,0,rate});
        for(unsigned mode:{3u,4u,5u,6u,7u}) arms.push_back({mode});
        for(auto [mode,tile,policy,rate]:arms) {
            ge::NativeMmeOptions options{};
            options.rate_limiter=rate*0x010101u;
            RoutedProjection plan(n,4,0,BroadcastSchedule::Load,WeightLayout::NFast,DotOrder::FourWay,tile);
            std::memcpy(buf.data(),plan.code().data(),plan.code().size_bytes());
            check(card.memcpy_h2d(base,host,plan.code().size_bytes(),nullptr,&error));
            // Modes 1/2 use whole dots. Modes 3/4 use four K128 dots. Even modes preserve TPC singletons.
            // After testing MME, reorder residual singleton rows then complete pairs.
            const bool pairs=mode>=5;
            if(mode==5) {
                std::vector<unsigned> next;
                for(const auto& [id,list]:routes) if(list.size()%2)next.push_back(list.front());
                singles=next.size();
                for(const auto& [id,list]:routes)
                    next.insert(next.end(),list.begin()+list.size()%2,list.end());
                order=next;
                for(unsigned r=0;r<rows;++r){
                    unsigned e=compact.at(original[order[r]]);
                    expert[r]=e;
                    std::memcpy(buf.data()+input+r*k,x.data()+order[r]*k,k);
                    if(r<singles)std::memcpy(buf.data()+ids+r*4,&e,4);
                    else if(!((r-singles)%2))std::memcpy(buf.data()+ids+4096+2*(r-singles),&e,4);
                    else if(expert[r-1]!=e)return 12;
                }
                check(card.memcpy_h2d(base+input,host+input,scales-input,nullptr,&error));
            }
            unsigned tpc=pairs?singles:mode==0?rows:mode%2?0:singles;
            unsigned panels=mode>=3&&!pairs?4:1;
            std::vector<ge::ChainOpSpec> ops;
            if(tpc){
                ge::ChainOpSpec op{};
                op.tpc=plan.bind(tpc,compact.size(),base,base+input,base+weights,base+out,base+ids,base+scales);
                // Weight stream only. Leave activation, scale and result tensors unchanged.
                auto& cfg=op.tpc.tensors.at(1).tensor_config;
                cfg &= ~(banz::kTpcTensorCfgL0cdBit|banz::kTpcTensorCfgTPrefDisBit);
                if(policy&1)cfg|=banz::kTpcTensorCfgL0cdBit;
                if(policy&2)cfg|=banz::kTpcTensorCfgTPrefDisBit;
                ops.push_back(op);
            }
            if(pairs && rows>singles) {
                RoutedProjection pairplan(n,4,0,BroadcastSchedule::Load,WeightLayout::NFast,
                                          DotOrder::FourWay,4u<<(mode-5),RouteGrouping::Pair);
                const auto image=pairplan.code();
                const unsigned offset=(mode-4)*128*1024;
                check(image.size_bytes()<128*1024);
                std::memcpy(buf.data()+offset,image.data(),image.size_bytes());
                check(card.memcpy_h2d(base+offset,host+offset,image.size_bytes(),nullptr,&error));
                ge::ChainOpSpec op{};
                op.tpc=pairplan.bind(rows-singles,compact.size(),base+offset,base+input+singles*k,
                                   base+weights,base+out+singles*n*4,base+ids+4096,base+scales);
                ops.push_back(op);
                tpc=rows;
            }
            using Template=decltype(ge::synthesize_gaudi2_mme_template(
                {1,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1}));
            std::map<unsigned,Template> templates;
            for(unsigned r=tpc;r<rows;r+=group[r]){
                auto& desc=templates[group[r]];
                if(!desc)desc=ge::synthesize_gaudi2_mme_template(
                    {group[r],k/panels,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1},options);
                check(desc && ge::validate_gaudi2_mme_desc(*desc,&error));
                for(unsigned p=0;p<panels;++p){
                    ge::ChainOpSpec op{};
                    op.engine_group=ge::kScalGroupMme;
                    op.mme_tmpl=&*desc;
                    op.mme_addr_a=base+(panels==1?input+r*k:packed+(p*rows+r)*128);
                    op.mme_addr_b=base+weights+expert[r]*k*n+p*128*n;
                    op.mme_addr_c=base+out+4*(p*rows+r)*n;
                    ops.push_back(op);
                }
            }
            std::fill(buf.begin()+out,buf.begin()+weights,0xa5);
            check(card.memcpy_h2d(base+out,host+out,weights-out,nullptr,&error));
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
            check(card.memcpy_d2h(host+out,base+out,weights-out,nullptr,&error));
            if(!std::all_of(buf.begin()+out+4*rows*n*panels,buf.begin()+weights,[](uint8_t x){return x==0xa5;})) return 9;
            unsigned diff=0,bfdiff=0,invalid=0,first=rows*n;
            float peak=0;
            auto bf=[](float a){unsigned i=std::bit_cast<unsigned>(a);return (i+32767+((i>>16)&1))>>16;};
            for(unsigned r=0;r<rows;++r) for(unsigned j=0;j<n;++j){
                unsigned col=(j/256)*256+(j%4)*64+(j%256)/4;
                float want=oracle[order[r]*n+col],got=0;
                for(unsigned p=0;p<(r<tpc?1:panels);++p){
                    float part;
                    std::memcpy(&part,buf.data()+out+4*((p*rows+r)*n+(r<tpc?col:j)),4);
                    got=r<tpc?part:std::fma(part,scale(expert[r],j/128,p),got);
                }
                if(!std::isfinite(got)||!std::isfinite(want))++invalid;
                if(got!=want){++diff;first=std::min(first,r*n+j);}
                bfdiff+=bf(got)!=bf(want);
                peak=std::max(peak,std::abs(got-want));
            }
            std::sort(times.begin(),times.end());
            std::printf("REAL B=%u mode=%u tile=%u policy=%u rate=%u ops=%zu values=%u diff=%u bf_diff=%u first=%u peak=%g invalid=%u median_us=%.3f\n",
                        b,mode,tile,policy,rate,ops.size(),rows*n,diff,bfdiff,first,peak,invalid,times[25]);
            std::fflush(stdout);
            if(invalid||((!mode||pairs)&&diff))return 10;
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
