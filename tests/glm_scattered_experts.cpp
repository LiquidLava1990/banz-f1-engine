// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Compare scattered expert products with a serialized reference on changing inputs.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/expert_products.hpp"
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

    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned n=4096,k=512,unit=1u<<20,input=unit,scales=4*unit;
    constexpr unsigned out=5*unit,weights=22*unit,size=weights+512*unit;
    auto dev=card.alloc_hbm(size+288ULL*3*k*n,&error);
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
        std::vector<unsigned> original(rows),order;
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
        for(const auto& [id,e]:compact)
            check(card.memcpy_h2d(base+size+id*3ULL*k*n,host+weights+e*k*n,k*n,nullptr,&error));
        std::vector<ge::ExpertProduct> groups;
        std::vector<ge::ChainOpSpec> ops;
        std::map<unsigned,ge::MmeDescriptorTemplate> descs;
        for(const auto& [id,list]:routes){
            const unsigned m=list.size(), row=order.size();
            order.insert(order.end(),list.begin(),list.end());
            groups.push_back({m,base+input+row*k,base+size+3ULL*k*n*id,base+out+4*row*n});
            auto& d=descs[m];
            if(d.descs.empty()){
                auto t=ge::synthesize_gaudi2_mme_template({m,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1});
                check(t && ge::validate_gaudi2_mme_desc(*t,&error));
                d=std::move(*t);
            }
            auto& op=ops.emplace_back();
            op.engine_group=ge::kScalGroupMme;
            op.mme_tmpl=&d;
            op.mme_addr_a=groups.back().input;
            op.mme_addr_b=groups.back().weight;
            op.mme_addr_c=groups.back().output;
        }
        ge::PreparedChain slow,fast;
        ge::ChainBuildOptions opts;
        opts.enable_mme_hw_autosignal=true;
        opts.enable_qman_compaction=true;
        check(card.prepare_chain(ops,slow,opts,&error));
        for(unsigned i=0;i<7;++i){
            auto bad=groups;
            if(i==0)bad.back().output=bad.front().input;
            if(i==1)bad.back().output=bad.front().output;
            if(i==2)bad.back().input=bad.front().output;
            if(i==3)bad.front().weight=UINT64_MAX-127;
            if(i==4)bad.front().rows=0;
            if(i==5)bad.front().input++;
            if(i==6)bad.front().output=bad.front().weight;
            if(ge::prepare_expert_products(card,k,n,bad,fast,&error) || fast.valid())return 14;
        }
        error.clear();
        check(ge::prepare_expert_products(card,k,n,groups,fast,&error));
        check(fast.mme_eb_elided>0);
        const unsigned payload=4*rows*n, guarded=payload+4096;
        std::vector<uint8_t> ref(payload),prev(payload);
        std::vector<double> times[2];
        for(unsigned step=0;step<60;++step){
            for(unsigned r=0;r<rows;++r)
                std::memcpy(buf.data()+input+k*r,x.data()+k*((order[r]+step)%rows),k);
            check(card.memcpy_h2d(base+input,host+input,k*rows,nullptr,&error));
            for(unsigned pass=0;pass<2;++pass){
                const bool candidate=(step%2)^pass;
                std::fill_n(buf.data()+out,guarded,0xa5);
                check(card.memcpy_h2d(base+out,host+out,guarded,nullptr,&error));
                auto start=std::chrono::steady_clock::now();
                check(card.launch_chain_sync(candidate?fast:slow,nullptr,&error));
                if(step>=8)times[candidate].push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count());
                check(card.memcpy_d2h(host+out,base+out,guarded,nullptr,&error));
                if(!std::all_of(buf.begin()+out+payload,buf.begin()+out+guarded,[](uint8_t x){return x==0xa5;}))return 9;
                if(!pass)std::memcpy(ref.data(),buf.data()+out,payload);
                else if(std::memcmp(ref.data(),buf.data()+out,payload))return 10;
            }
            if(step && prev==ref)return 11;
            prev=ref;
            for(unsigned j=0;j<payload;j+=4){
                float v;
                std::memcpy(&v,ref.data()+j,4);
                if(!std::isfinite(v))return 12;
            }
        }
        for(auto& t:times)std::sort(t.begin(),t.end());
        std::printf("REAL B=%u groups=%zu rejected=7 changed=59 exact=%u elided=%u serial_us=%.3f grouped_us=%.3f\n",
                    b,groups.size(),60*rows*n,fast.mme_eb_elided,(times[0][25]+times[0][26])/2,(times[1][25]+times[1][26])/2);
        card.free_prepared_chain(slow);
        card.free_prepared_chain(fast);
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
