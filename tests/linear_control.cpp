// SPDX-License-Identifier: Apache-2.0
// Deterministic dependent BF16 projections. No model files or token generation.
// The caller must verify exclusive access to test module 5 before launching.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
constexpr unsigned width=4096, layers=32, max_rows=32;
constexpr size_t matrix=size_t(width)*width, slot=width*max_rows;
constexpr size_t weights=layers*matrix, elements=weights+(layers+1)*slot;

int sign(unsigned bits) { return (std::popcount(bits)&1) ? -1 : 1; }
unsigned mask(unsigned layer) { return (layer*433+101)&(width-1); }
uint16_t bf16(int x) { return std::bit_cast<unsigned>(float(x))>>16; }

// Independently compute the normalized Walsh transform in integer arithmetic.
// The quadratic input makes each transformed value exactly +/-1, even after
// multiplying each layer by a distinct column sign pattern.
void reference(std::vector<int>& x,unsigned layer) {
    for(unsigned d=1;d<width;d*=2)
        for(unsigned i=0;i<width;i+=2*d)
            for(unsigned j=i;j<i+d;++j) {
                const int a=x[j],b=x[j+d];
                x[j]=a+b;
                x[j+d]=a-b;
            }
    for(unsigned j=0;j<width;++j) {
        if(std::abs(x[j])!=64) std::abort();
        x[j]=x[j]/64*sign(mask(layer)&j);
    }
}
}

int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1])!="5") return 2;
    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"linear test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    auto dev=card.alloc_hbm(2*elements,&error);
    check(dev.valid());
    // Reuse a single mapped staging matrix. All 32 device matrices are disjoint.
    std::vector<uint16_t> buf(matrix);
    const auto host=card.map_host(buf.data(),2*matrix,&error);
    check(host!=0);
    for(unsigned l=0;l<layers;++l) {
        for(unsigned k=0;k<width;++k)
            for(unsigned j=0;j<width;++j)
                buf[k*width+j]=sign((k^mask(l))&j)>0 ? 0x3c80 : 0xbc80;
        check(card.memcpy_h2d(dev.dev_va+2*matrix*l,host,2*matrix,nullptr,&error));
    }
    for(unsigned rows:{1u,8u,16u,32u}) {
        auto desc=ge::synthesize_gaudi2_mme_template({rows,width,width});
        check(desc && ge::validate_gaudi2_mme_desc(*desc,&error));
        const auto acts=dev.dev_va+2*weights;
        std::vector<ge::ChainOpSpec> ops(layers);
        for(unsigned l=0;l<layers;++l) {
            auto& op=ops[l];
            op.engine_group=ge::kScalGroupMme;
            op.mme_tmpl=&*desc;
            op.mme_addr_a=acts+2*l*slot;
            op.mme_addr_b=dev.dev_va+2*l*matrix;
            op.mme_addr_c=acts+2*(l+1)*slot;
        }
        for(unsigned mode:{0u,1u,2u}) {
            std::fill(buf.begin(),buf.end(),0x7fc1);
            std::vector<uint16_t> want((layers+1)*slot,0x7fc1);
            for(unsigned r=0;r<rows;++r) {
                std::vector<int> x(width);
                for(unsigned j=0;j<width;++j) {
                    x[j]=sign(j&(j>>1)&0x555)*sign(j&(r*43+1));
                    buf[r*width+j]=want[r*width+j]=bf16(x[j]);
                }
                for(unsigned l=0;l<layers;++l) {
                    reference(x,l);
                    for(unsigned j=0;j<width;++j) want[(l+1)*slot+r*width+j]=bf16(x[j]);
                }
            }
            check(card.memcpy_h2d(acts,host,2*want.size(),nullptr,&error));
            ge::ChainBuildOptions opts;
            opts.enable_mme_hw_autosignal=mode==2;
            opts.enable_qman_compaction=mode==2;
            std::vector<ge::PreparedChain> chains(mode==0 ? layers : 1);
            for(unsigned i=0;i<chains.size();++i)
                check(card.prepare_chain(mode==0 ? std::vector<ge::ChainOpSpec>{ops[i]} : ops,
                                         chains[i],opts,&error));
            std::vector<double> times;
            for(int rep=-5;rep<51;++rep) {
                const auto begin=std::chrono::steady_clock::now();
                for(auto& ch:chains) check(card.launch_chain_sync(ch,nullptr,&error));
                if(rep>=0) times.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-begin).count());
            }
            check(card.memcpy_d2h(host,acts,2*want.size(),nullptr,&error));
            for(auto& ch:chains) card.free_prepared_chain(ch);
            for(size_t i=0;i<want.size();++i) if(buf[i]!=want[i]) {
                std::fprintf(stderr,"rows=%u mode=%u layer=%zu index=%zu got=%04x want=%04x\n",
                             rows,mode,i/slot,i%slot,buf[i],want[i]);
                return 4;
            }
            std::sort(times.begin(),times.end());
            std::printf("LINEAR rows=%u mode=%u launches=%zu bytes=%zu exact=%u p10_us=%.2f median_us=%.2f p90_us=%.2f useful_GBs=%.2f\n",
                        rows,mode,chains.size(),2*weights,rows*width*layers,
                        times[5],times[25],times[45],2*weights/(times[25]*1000));
            std::fflush(stdout);
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
