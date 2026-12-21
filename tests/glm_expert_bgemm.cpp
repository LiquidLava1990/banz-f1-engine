// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Compare one matrix call per active expert with contiguous, equal-row batched calls.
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

    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned n=4096,k=512,unit=1u<<20,input=unit,scales=4*unit;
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
        std::map<unsigned,std::vector<unsigned>> bins;
        for(const auto& [id,list]:routes)bins[list.size()].push_back(id);
        std::vector<uint8_t> copy(buf.begin()+weights,buf.begin()+weights+compact.size()*n*k);
        unsigned count=0;
        for(const auto& [m,list]:bins)for(auto id:list){
            std::memcpy(buf.data()+weights+count++*n*k,copy.data()+compact.at(id)*n*k,n*k);
            for(unsigned r:routes.at(id)){
                std::memcpy(buf.data()+input+order.size()*k,x.data()+r*k,k);
                order.push_back(r);
            }
        }
        check(count==compact.size() && order.size()==rows);
        check(card.memcpy_h2d(base,host,weights+count*k*n,nullptr,&error));
        std::vector<uint8_t> reference;
        for(unsigned limit:{1u,2u,4u,8u,256u,256u,8u,4u,2u,1u}){
            using Template=decltype(ge::synthesize_gaudi2_mme_template(
                {1,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,1}));
            std::map<std::pair<unsigned,unsigned>,Template> templates;
            std::vector<ge::ChainOpSpec> ops;
            unsigned row=0,e=0;
            for(const auto& [m,list]:bins){
                for(unsigned i=0;i<list.size();){
                    unsigned batch=std::min(limit,unsigned(list.size())-i);
                    auto& desc=templates[{m,batch}];
                    if(!desc)desc=ge::synthesize_gaudi2_mme_template(
                        {m,k,n,ge::MmeDType::FP8_143,0,0,ge::MmeDType::FP32,batch});
                    check(desc && ge::validate_gaudi2_mme_desc(*desc,&error));
                    ge::ChainOpSpec op{};
                    op.engine_group=ge::kScalGroupMme;
                    op.mme_tmpl=&*desc;
                    op.mme_addr_a=base+input+row*k;
                    op.mme_addr_b=base+weights+e*k*n;
                    op.mme_addr_c=base+out+4*row*n;
                    ops.push_back(op);
                    i+=batch;
                    e+=batch;
                    row+=batch*m;
                }
            }
            check(row==rows && e==count);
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
            if(!std::all_of(buf.begin()+out+4*rows*n,buf.begin()+weights,[](uint8_t x){return x==0xa5;}))return 9;
            if(reference.empty()) {
                reference.assign(buf.begin()+out,buf.begin()+out+4*rows*n);
                for(unsigned i=0;i<rows*n;++i){
                    float v;
                    std::memcpy(&v,reference.data()+4*i,4);
                    if(!std::isfinite(v)) return 11;
                }
            }
            if(std::memcmp(buf.data()+out,reference.data(),4*rows*n))return 10;
            std::sort(times.begin(),times.end());
            std::printf("REAL B=%u limit=%u calls=%zu exact=%u median_us=%.3f\n",b,limit,ops.size(),rows*n,times[25]);
            std::fflush(stdout);
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
