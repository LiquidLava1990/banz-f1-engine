// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Compare production and transposed FP8 expert storage at the same device
// addresses. Arguments: 5 <GLM capture directory with residuals>
#include "banz/expert_transpose.hpp"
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
        std::vector<float> act(rows),mix(rows);
        read(act.data(),4*rows);
        read(mix.data(),4*rows);
        std::vector<uint16_t> before(n*b),after(n*b);
        read(before.data(),2*n*b);
        read(after.data(),2*n*b);
        if(f.peek()!=EOF) return 8;
        for(unsigned r=0;r<rows;++r)
            check(std::isfinite(act[r]) && act[r]>0 && std::isfinite(mix[r]) && mix[r]>=0);
        const auto captured=x;
        std::vector<ge::ExpertProduct> groups;
        for(const auto& [id,list]:routes){
            const unsigned row=order.size();
            groups.push_back({unsigned(list.size()),base+input+row*k,
                              base+weights+compact.at(id)*k*n,base+out+4*row*n});
            order.insert(order.end(),list.begin(),list.end());
        }
        std::vector<uint8_t> scratch(n*k);
        std::vector<std::vector<uint8_t>> refs;
        const unsigned payload=4*rows*n;
        for(unsigned pass=0;pass<3;++pass){
            double pack_us=0;
            for(unsigned e=0;e<compact.size();++e){
                auto* wt=buf.data()+weights+e*n*k;
                auto matrix=std::span<uint8_t>(wt,n*k);
                if(pass==1){
                    auto start=std::chrono::steady_clock::now();
                    ge::transpose_expert_fp8(matrix,scratch,k,n);
                    pack_us+=std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count();
                    std::swap_ranges(matrix.begin(),matrix.end(),scratch.begin());
                }
                check(card.memcpy_h2d(base+weights+e*n*k,host+weights+e*n*k,n*k,nullptr,&error));
                if(pass==1){
                    std::vector<uint8_t> reverse(n*k);
                    ge::transpose_expert_fp8(matrix,reverse,n,k);
                    check(reverse==scratch);
                    std::copy(reverse.begin(),reverse.end(),wt);
                }
            }
            ge::PreparedChain chain;
            auto layout=pass==1?ge::ExpertWeightLayout::NxK:ge::ExpertWeightLayout::KxN;
            check(ge::prepare_expert_products(card,k,n,groups,chain,&error,layout));
            std::vector<double> times;
            unsigned changed=0,index=0;
            for(unsigned rotation:{0u,1u,3u,7u,11u,17u,23u,31u,2u,4u,5u,6u,8u,10u,29u,43u}){
                for(unsigned r=0;r<rows;++r)
                    std::memcpy(buf.data()+input+r*k,captured.data()+((order[r]+rotation)%rows)*k,k);
                check(card.memcpy_h2d(base+input,host+input,rows*k,nullptr,&error));
                std::fill_n(buf.data()+out,payload+4096,0xa5);
                check(card.memcpy_h2d(base+out,host+out,payload+4096,nullptr,&error));
                for(int rep=-5;rep<51;++rep){
                    auto start=std::chrono::steady_clock::now();
                    check(card.launch_chain_sync(chain,nullptr,&error));
                    if(rep>=0)times.push_back(std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count());
                }
                check(card.memcpy_d2h(host+out,base+out,payload+4096,nullptr,&error));
                check(std::all_of(buf.begin()+out+payload,buf.begin()+out+payload+4096,
                                  [](uint8_t x){return x==0xa5;}));
                if(!pass)refs.emplace_back(buf.begin()+out,buf.begin()+out+payload);
                if(index)check(refs[index]!=refs[index-1]);
                for(unsigned j=0;j<payload;j+=4){
                    float f;
                    std::memcpy(&f,buf.data()+out+j,4);
                    check(std::isfinite(f));
                    changed+=std::memcmp(buf.data()+out+j,refs[index].data()+j,4)!=0;
                }
                ++index;
            }
            card.free_prepared_chain(chain);
            std::sort(times.begin(),times.end());
            auto m=times.size()/2;
            std::printf("REAL B=%u pass=%u groups=%zu pack_us=%.3f median_us=%.3f values=%u changed=%u\n",
                        b,pass,groups.size(),pack_us,(times[m-1]+times[m])/2,index*rows*n,changed);
            if(changed)return 10;
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
