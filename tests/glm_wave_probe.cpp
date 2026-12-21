// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Controlled working-set and submission test using a single real GLM projection.
#include "banz/hw_direct_scal.hpp"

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
    constexpr unsigned n=4096,k=512,unit=1u<<20,input=unit,ids=3*unit,scales=4*unit;
    constexpr unsigned out=5*unit,weights=22*unit,size=weights+32*unit;
    auto dev=card.alloc_hbm(size,&error);
    check(dev.valid());
    const auto base=dev.dev_va;
    std::vector<uint8_t> buf(size);
    const auto host=card.map_host(buf.data(),size,&error);
    check(host!=0);
    // Repeat one captured expert at different addresses. Arithmetic, routing
    // kernel, launch geometry and outputs stay fixed across working sets.
    std::ifstream f(std::string(argv[2])+"/down8.bin",std::ios::binary);
    auto read=[&](void* dest,size_t bytes){check(bool(f.read(static_cast<char*>(dest),bytes)));};
    unsigned original[64];
    read(original,sizeof original);
    read(buf.data()+input,64*k);
    std::vector<float> oracle(64*n);
    read(oracle.data(),oracle.size()*4);
    read(buf.data()+weights,k*n);
    read(buf.data()+scales,512);
    for(unsigned i=1;i<256;++i){
        std::memcpy(buf.data()+input+i*k,buf.data()+input,k);
        if(i<16)std::memcpy(buf.data()+weights+i*k*n,buf.data()+weights,k*n);
        std::memcpy(buf.data()+scales+i*512,buf.data()+scales,512);
    }
    check(card.memcpy_h2d(base,host,size,nullptr,&error));
    auto win=card.query_sram_window();
    check(win && win->bytes>=40ULL*unit);
    const auto sram=win->base+4ULL*unit;
    check(card.memcpy_h2d(sram,host+weights,16*k*n,nullptr,&error));
    std::fill(buf.begin()+weights,buf.end(),0);
    check(card.memcpy_d2h(host+weights,sram,16*k*n,nullptr,&error));
    f.clear(); f.seekg(64*(4+k+4*n));
    std::vector<uint8_t> verify(k*n);
    read(verify.data(),k*n);
    for(unsigned i=0;i<16;++i) check(!std::memcmp(buf.data()+weights+i*k*n,verify.data(),k*n));
    for(unsigned tile:{4u,8u,16u}) {
    RoutedProjection plan(n,4,0,BroadcastSchedule::Load,WeightLayout::NFast,DotOrder::FourWay,tile);
    std::memcpy(buf.data(),plan.code().data(),plan.code().size_bytes());
    check(card.memcpy_h2d(base,host,plan.code().size_bytes(),nullptr,&error));
        for(unsigned rows:{1u,6u,7u,8u,12u,13u,16u,23u,24u,25u,32u,47u,48u,49u,64u,128u}) {
            const unsigned unique=8;
            for(unsigned i=0;i<rows;++i){
                unsigned id=i%unique;
                std::memcpy(buf.data()+ids+i*4,&id,4);
            }
            check(card.memcpy_h2d(base+ids,host+ids,rows*4,nullptr,&error));
            for(bool local:{false,true}) {
            constexpr unsigned depth=8;
            ge::ChainOpSpec op{};
            op.tpc=plan.bind(rows,16,base,base+input,local?sram:base+weights,base+out,base+ids,base+scales);
            std::vector<ge::ChainOpSpec> ops(depth,op);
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
            for(unsigned i=0;i<rows;++i)
                if(std::memcmp(buf.data()+out+4*i*n,oracle.data(),4*n))return 10;
            std::sort(times.begin(),times.end());
            std::printf("REAL rows=%u tile=%u sram=%u exact=%u chain_us=%.3f per_op_us=%.3f\n",
                        rows,tile,local,rows*n,times[25],times[25]/depth);
            std::fflush(stdout);
            }
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
