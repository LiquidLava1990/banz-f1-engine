// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Check empirical BF16 correction against independent four-bank math on changing inputs.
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
        std::vector<float> act(rows),mix(rows);
        read(act.data(),4*rows);
        read(mix.data(),4*rows);
        if(f.peek()!=EOF) return 8;
        for(unsigned r=0;r<rows;++r)
            check(std::isfinite(act[r]) && act[r]>0 && std::isfinite(mix[r]) && mix[r]>=0);
        for(const auto& [id,e]:compact)
            check(card.memcpy_h2d(base+size+id*3ULL*k*n,host+weights+e*k*n,k*n,nullptr,&error));
        const auto captured=x;
        for(unsigned rotation:{0u,1u,3u,7u,11u,17u,23u,31u,2u,4u,5u,6u,8u,10u,29u,43u}){
            for(unsigned r=0;r<rows;++r)
                std::memcpy(x.data()+r*k,captured.data()+((r+rotation)%rows)*k,k);
            // Only the first rotation is an actual model step. The others stress rounding.
            constexpr unsigned panels=1;
            const unsigned width=k/panels;
            std::vector<ge::ExpertProduct> groups;
            order.clear();
            for(const auto& [id,list]:routes)order.insert(order.end(),list.begin(),list.end());
            for(unsigned p=0;p<panels;++p){
                unsigned row=p*rows;
                for(const auto& [id,list]:routes){
                    groups.push_back({unsigned(list.size()),base+input+row*width,
                                      base+size+3ULL*k*n*id+p*width*n,base+out+4*row*n});
                    for(unsigned r:list){
                        std::memcpy(buf.data()+input+row*width,x.data()+k*r+p*width,width);
                        ++row;
                    }
                }
            }
            check(card.memcpy_h2d(base+input,host+input,rows*k,nullptr,&error));
            ge::PreparedChain chain;
            check(ge::prepare_expert_products(card,width,n,groups,chain,&error));
            std::fill(buf.begin()+out,buf.begin()+weights,0xa5);
            check(card.memcpy_h2d(base+out,host+out,weights-out,nullptr,&error));
            std::vector<double> times;
            for(int rep=-5;rep<51;++rep){
                auto start=std::chrono::steady_clock::now();
                check(card.launch_chain_sync(chain,nullptr,&error));
                if(rep>=0)times.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count());
            }
            card.free_prepared_chain(chain);
            check(card.memcpy_d2h(host+out,base+out,weights-out,nullptr,&error));
            check(std::all_of(buf.begin()+out+4*rows*n*panels,buf.begin()+weights,[](uint8_t x){return x==0xa5;}));
            auto bf=[](float a){
                unsigned u=std::bit_cast<unsigned>(a);
                return std::bit_cast<float>((u+32767+((u>>16)&1))&0xffff0000u);
            };
            unsigned raw=0,scaled=0,mixed=0,corrected=0;
            unsigned flagged[13]{},missed[13]{},tiles[13]{};
            float lut[256]{};
            for(unsigned c=0;c<256;++c) {
                const int exp=(c>>3)&15;
                lut[c]=exp==15?NAN:std::ldexp(float((c&7)+(exp?8:0))*(c&128?-1:1),exp?exp-10:-9);
            }
            std::vector<float> cur(rows*n),ref(rows*n);
            for(unsigned i=0;i<rows;++i){
                unsigned r=order[i],e=compact.at(original[r]);
                float exact[n]{};
                for(unsigned p=0;p<4;++p){
                    float sums[4][n]{};
                    for(unsigned q=p*128;q<(p+1)*128;++q){
                        const float a=lut[x[r*k+q]];
                        const auto* w=buf.data()+weights+(e*k+q)*n;
                        for(unsigned j=0;j<n;++j)sums[q%4][j]+=a*lut[w[j]];
                    }
                    for(unsigned j=0;j<n;++j){
                        float scale;
                        std::memcpy(&scale,buf.data()+scales+e*512+4*(32*p+j/128),4);
                        exact[j]=std::fma((sums[0][j]+sums[1][j])+(sums[2][j]+sums[3][j]),scale,exact[j]);
                    }
                }
                unsigned any=0;
                for(unsigned j=0;j<n;++j){
                    unsigned col=(j/256)*256+(j%4)*64+(j%256)/4;
                    float want=exact[j],got=0;
                    if(!rotation && want!=oracle[r*n+col])return 21;
                    for(unsigned p=0;p<panels;++p){
                        float partial,scale;
                        std::memcpy(&partial,buf.data()+out+4*((p*rows+i)*n+j),4);
                        std::memcpy(&scale,buf.data()+scales+e*512+4*(p*32+j/128),4);
                        got=std::fma(partial,scale,got);
                    }
                    check(std::isfinite(got)&&std::isfinite(want));
                    raw+=got!=want;
                    cur[r*n+j]=bf(got*act[r]);
                    ref[r*n+j]=bf(want*act[r]);
                    const bool mismatch=cur[r*n+j]!=ref[r*n+j];
                    scaled+=mismatch;
                    float ws;
                    std::memcpy(&ws,buf.data()+scales+e*512+4*(j/128),4);
                    check(ws>0);
                    const unsigned u=std::bit_cast<unsigned>(got*act[r]);
                    const float edge=std::bit_cast<float>((u&0xffff0000u)|32768u);
                    const double gap=std::abs(double(edge)-double(got*act[r]))/(double(ws)*act[r]);
                    for(unsigned t=0;t<13;++t){
                        if(gap<=std::ldexp(1.0,int(t)-17)){
                            ++flagged[t];
                            any|=1u<<t;
                        } else missed[t]+=mismatch;
                    }
                    if((j&255)==255){
                        for(unsigned t=0;t<13;++t)tiles[t]+=(any>>t)&1;
                        any=0;
                    }
                    if(gap<=std::ldexp(1.0,-5)){
                        float acc=0;
                        for(unsigned p=0;p<4;++p){
                            float sums[4]{},scale;
                            std::memcpy(&scale,buf.data()+scales+e*512+4*(p*32+j/128),4);
                            for(unsigned q=p*128;q<(p+1)*128;++q)
                                sums[q%4]+=lut[x[r*k+q]]*lut[buf[weights+(e*k+q)*n+j]];
                            acc=std::fma((sums[0]+sums[1])+(sums[2]+sums[3]),scale,acc);
                        }
                        if(acc!=want)return 17;
                        cur[r*n+j]=bf(acc*act[r]);
                    }
                    corrected+=cur[r*n+j]!=ref[r*n+j];
                }
            }
            for(unsigned t=0;t<b;++t)for(unsigned j=0;j<n;++j){
                float a=0,c=0;
                for(unsigned r=t*8;r<t*8+8;++r){
                    a=std::fma(ref[r*n+j],mix[r],a);
                    c=std::fma(cur[r*n+j],mix[r],c);
                }
                mixed+=bf(a)!=bf(c);
            }
            for(unsigned t=9;t<13;++t)std::printf("BAND B=%u rotation=%u power=%d flagged=%u tiles=%u missed=%u\n",b,rotation,int(t)-17,flagged[t],tiles[t],missed[t]);
            std::sort(times.begin(),times.end());
            std::printf("REAL B=%u rotation=%u corrected_diff=%u groups=%zu raw_diff=%u scaled_bf_diff=%u zero_residual_bf_diff=%u us=%.3f\n",
                        b,rotation,corrected,groups.size(),raw,scaled,mixed,times[25]);
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
