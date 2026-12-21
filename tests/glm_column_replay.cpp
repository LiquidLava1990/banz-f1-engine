// SPDX-License-Identifier: Apache-2.0
// Isolated MoE diagnostic. Explicitly guard test module 5 before running.
// Check empirical BF16 correction against independent four-bank math on changing inputs.
// Arguments: 5 <capture directory with before/after BF16 residuals> <mix selector ELF> <BANZ_MIX_REPAIR ELF> [merge ELF] [--c2-layout] [--bf16] [--pack ELF]
// Append --shift-merge to move either merge image by 32 KiB within its slot.
// The C2 layout requires a repair object compiled with BANZ_REPAIR_KXN.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/native_tpc_mix.hpp"
#include "banz/expert_products.hpp"
#include "banz/expert_route_plan.hpp"
#include "banz/expert_transpose.hpp"
#include "banz/tpc_elf.hpp"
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
#include <string_view>

int main(int argc,char** argv) {
    // Append --down-waves for prepacked inputs. The first repair wave
    // overlaps the remaining products in the same submission.
    const bool waves=argc>1 && std::string_view(argv[argc-1])=="--down-waves";
    if(waves)--argc;
    const bool shifted=argc>1 && std::string_view(argv[argc-1])=="--shift-merge";
    if(shifted)--argc;
    const unsigned merge_code=131072+(shifted?32768:0);
    const char* pack_file=nullptr;
    if(argc>2 && std::string_view(argv[argc-2])=="--pack"){
        pack_file=argv[argc-1];
        if(waves)return 2;
        argc-=2;
    }
    // Both selector and merge must be compiled with BANZ_MIX_BF16.
    const bool bf16=argc>1 && std::string_view(argv[argc-1])=="--bf16";
    if(bf16)--argc;
    const bool c2=argc>1 && std::string_view(argv[argc-1])=="--c2-layout";
    if(c2)--argc;
    if((bf16 && argc!=6) || (argc!=5 && argc!=6) || std::string(argv[1])!="5") return 2;

    ge::DirectScalCard card;
    std::string error;
    auto check=[&](bool ok) {
        if(!ok) { std::fprintf(stderr,"MoE test failed: %s\n",error.c_str()); std::exit(3); }
    };
    check(card.open(5,&error));
    constexpr unsigned n=4096,k=512,unit=1u<<20,input=unit,scales=4*unit;
    constexpr unsigned out=5*unit,weights=22*unit,size=weights+289*n*k;
    // The GLM C2 pack has three equally sized projection slots per expert.
    // Use the real expert IDs and pitches for both weights and scales.
    constexpr unsigned slots=3*287+1;
    const auto layout=c2?ge::ExpertWeightLayout::KxN:ge::ExpertWeightLayout::NxK;
    auto dev=card.alloc_hbm(c2?weights+slots*n*k:size,&error);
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
        auto slot=[&](unsigned id){ return c2?3*id:compact.at(id); };
        const unsigned extent=c2?slots:unsigned(compact.size());
        // Leave the host oracle's compact scales untouched above the C2 region.
        constexpr unsigned scale_copy=scales+512*1024;
        static_assert(scale_copy+288*512<=out);
        if(c2)std::memcpy(buf.data()+scale_copy,buf.data()+scales,compact.size()*512);
        const unsigned oracle_scales=c2?scale_copy:scales;
        // Pack once per capture. Both engines use the same device allocation.
        constexpr unsigned staging=weights+288*n*k;
        static_assert(staging+n*k<=size);
        for(const auto& [id,e]:compact){
            // A single whole-dot scale is valid only for equal K-panel scales.
            const auto* sc=buf.data()+oracle_scales+e*512;
            for(unsigned p=1;p<4;++p) check(std::memcmp(sc,sc+128*p,128)==0);
            const auto offset=weights+e*n*k;
            if(c2){
                std::memcpy(buf.data()+scales+slot(id)*512,sc,512);
                check(card.memcpy_h2d(base+weights+slot(id)*n*k,host+offset,n*k,nullptr,&error));
                continue;
            }
            ge::transpose_expert_fp8(std::span<const uint8_t>(buf.data()+offset,n*k),
                                     std::span<uint8_t>(buf.data()+staging,n*k),k,n);
            check(card.memcpy_h2d(base+offset,host+staging,n*k,nullptr,&error));
        }
        std::vector<uint8_t> first_input,first_output;
        const auto captured=x;
        for(unsigned rotation:{0u,1u,3u,7u,11u,17u,23u,31u,2u,4u,5u,6u,8u,10u,29u,43u}){
            for(unsigned r=0;r<rows;++r)
                std::memcpy(x.data()+r*k,captured.data()+((r+rotation)%rows)*k,k);
            // Only the first rotation is an actual model step. The others stress rounding.
            std::vector<ge::ExpertProduct> groups;
            order.clear();
            for(const auto& [id,list]:routes){
                const unsigned row=order.size();
                groups.push_back({unsigned(list.size()),base+input+row*k,
                                  base+weights+slot(id)*k*n,base+out+4*row*n});
                for(unsigned r:list){
                    std::memcpy(buf.data()+input+order.size()*k,x.data()+k*r,k);
                    order.push_back(r);
                }
            }
            check(card.memcpy_h2d(base+input,host+input,rows*k,nullptr,&error));
            ge::PreparedChain chain;
            check(ge::prepare_expert_products(card,k,n,groups,chain,&error,layout));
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
            check(std::all_of(buf.begin()+out+4*rows*n,buf.begin()+weights,[](uint8_t x){return x==0xa5;}));
            auto bf=[](float a){
                unsigned u=std::bit_cast<unsigned>(a);
                return std::bit_cast<float>((u+32767+((u>>16)&1))&0xffff0000u);
            };
            std::vector<float> lo(rows*n),hi(rows*n);
            double worst=0;
            unsigned outside=0, flagged=0,rawOutside=0;
            unsigned scaled=0;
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
                        std::memcpy(&scale,buf.data()+oracle_scales+e*512+4*(32*p+j/128),4);
                        exact[j]=std::fma((sums[0][j]+sums[1][j])+(sums[2][j]+sums[3][j]),scale,exact[j]);
                    }
                }
                for(unsigned j=0;j<n;++j){
                    unsigned col=(j/256)*256+(j%4)*64+(j%256)/4;
                    float want=exact[j],got=0;
                    if(!rotation && want!=oracle[r*n+col])return 21;
                    oracle[r*n+col]=want;
                    float partial,ws;
                    std::memcpy(&partial,buf.data()+out+4*(i*n+j),4);
                    std::memcpy(&ws,buf.data()+oracle_scales+e*512+4*(j/128),4);
                    check(ws>0);
                    got=partial*ws;
                    check(std::isfinite(got)&&std::isfinite(want));
                    cur[r*n+j]=bf(got*act[r]);
                    ref[r*n+j]=bf(want*act[r]);
                    const bool mismatch=cur[r*n+j]!=ref[r*n+j];
                    scaled+=mismatch;
                    // Empirical envelope only. The reference below checks every mixed output.
                    float delta=ws*act[r]*0.0625f;
                    rawOutside+=want*act[r]<got*act[r]-delta || want*act[r]>got*act[r]+delta;
                    lo[r*n+j]=bf(got*act[r]-delta);
                    hi[r*n+j]=bf(got*act[r]+delta);
                    flagged+=lo[r*n+j]!=hi[r*n+j];
                    outside+=ref[r*n+j]<lo[r*n+j] || ref[r*n+j]>hi[r*n+j];
                    worst=std::max(worst,std::abs(double(got*act[r])-double(want*act[r]))/(double(ws)*act[r]));
                }
            }
            std::vector<unsigned> expected(rows*128);
            std::vector<float> output(b*n);
            unsigned bad=0,uncertain=0,missed=0,jobs=0;
            auto expand=[](unsigned v){return std::bit_cast<float>(v<<16);};
            for(unsigned t=0;t<b;++t)for(unsigned j=0;j<n;++j){
                const unsigned pos=t*n+j;
                float a=expand(before[pos]),c=a,l=a,h=a;
                unsigned count=0;
                for(unsigned r=t*8;r<t*8+8;++r){
                    const unsigned i=r*n+j;
                    a=std::fma(ref[i],mix[r],a);
                    c=std::fma(cur[i],mix[r],c);
                    l=std::fma(lo[i],mix[r],l);
                    h=std::fma(hi[i],mix[r],h);
                    count+=lo[i]!=hi[i];
                }
                if(!rotation && bf(a)!=expand(after[pos])){
                    std::fprintf(stderr,"SCATTER t=%u j=%u got=%a want=%a before=%a\n",t,j,bf(a),expand(after[pos]),expand(before[pos]));
                    return 22;
                }
                output[pos]=bf(a);
                bad+=bf(a)!=bf(c);
                if(bf(l)!=bf(h)){
                    ++uncertain;
                    jobs+=count;
                    for(unsigned r=t*8;r<t*8+8;++r)
                        if(lo[r*n+j]!=hi[r*n+j])
                            expected[(t*16+j/256)*64+j%64]|=1u<<(((j/64)%4)*8+r%8);
                }
                else missed+=bf(a)!=bf(c);
            }
            check(!missed && !outside && !rawOutside);
            std::sort(times.begin(),times.end());
            const double matrix=times[25];
            constexpr unsigned ids=3*unit, acts=2*unit,flags=10*unit,result=11*unit;
            constexpr unsigned mixAddr=acts+4096,resid=acts+8192,final=16*unit;
            constexpr unsigned raw=input+256*1024,pack_code=196608;
            auto code=[&](const char* file,unsigned offset){
                auto image=ge::load_tpc_elf_text(file,"repair",true);
                check(image && image->raw_size && image->text_bytes.size()<65536 && !image->special_function_used);
                if(offset==merge_code)check(image->text_bytes.size()<=pack_code-merge_code);
                std::memcpy(buf.data()+offset,image->text_bytes.data(),image->text_bytes.size());
            };
            if(pack_file){
                code(pack_file,pack_code);
                std::copy(x.begin(),x.end(),buf.begin()+raw);
            }
            code(argv[3],0);
            code(argv[4],65536);
            const bool split=b==32;
            const auto native=split?ge::native_tpc::compile_ordered_mix8_32x4096():
                ge::native_tpc::compile_ordered_mix8(n,b==8?16:32);
            if(argc==6) code(argv[5],merge_code);
            else {
                const auto bytes=std::as_bytes(std::span(native.code));
                check(bytes.size()<=pack_code-merge_code);
                std::memcpy(buf.data()+merge_code,bytes.data(),bytes.size());
            }
            std::memcpy(buf.data()+mixAddr,mix.data(),4*rows);
            const unsigned out_bytes=bf16?2:4;
            if(bf16)std::memcpy(buf.data()+resid,before.data(),2*b*n);
            else for(unsigned i=0;i<b*n;++i){
                float residual=expand(before[i]);
                std::memcpy(buf.data()+resid+4*i,&residual,4);
            }
            std::memcpy(buf.data()+acts,act.data(),4*rows);
            for(unsigned i=0;i<rows;++i){
                unsigned r=order[i],job[2]={i,slot(original[r])};
                std::memcpy(buf.data()+ids+8*r,job,8);
            }
            check(card.memcpy_h2d(base,host,out,nullptr,&error));
            ge::ChainOpSpec scan{},op{};
            scan.tpc.kernel_text_hbm_va=base;
            op.tpc.kernel_text_hbm_va=base+65536;
            scan.tpc.grid_size[0]=op.tpc.grid_size[0]=2*rows;
            scan.tpc.box_size[0]=op.tpc.box_size[0]=(2*rows+23)/24;
            auto routes_t=ge::make_tpc_tensor_2d(base+ids,ge::kTpcDtInt32,2,rows);
            auto scales_t=ge::make_tpc_tensor_2d(base+scales,ge::kTpcDtFp32,32,extent*4);
            auto act_t=ge::make_tpc_tensor_2d(base+acts,ge::kTpcDtFp32,rows,1);
            auto res_t=ge::make_tpc_tensor_2d(base+result,ge::kTpcDtFp32,n,rows);
            auto flags_t=ge::make_tpc_tensor_2d(base+flags,ge::kTpcDtUint32,128,2*rows);
            auto mix_t=ge::make_tpc_tensor_2d(base+mixAddr,ge::kTpcDtFp32,rows,1);
            auto resid_t=ge::make_tpc_tensor_2d(base+resid,bf16?ge::kTpcDtBf16:ge::kTpcDtFp32,n,b);
            ge::ChainOpSpec merge{};
            merge.tpc.kernel_text_hbm_va=base+merge_code;
            auto output_t=ge::make_tpc_tensor_2d(base+final,bf16?ge::kTpcDtBf16:ge::kTpcDtFp32,n,b);
            if(argc==6){
                merge.tpc.grid_size[0]=b*(bf16?32:64);
                merge.tpc.box_size[0]=(merge.tpc.grid_size[0]+23)/24;
                merge.tpc.tensors={res_t,mix_t,resid_t,output_t};
            } else {
                merge.tpc.grid_size[0]=native.grid;
                merge.tpc.grid_size[1]=b;
                merge.tpc.tensors={resid_t};
                for(unsigned route=0;route<8;++route){
                    auto view=ge::make_tpc_tensor_2d(base+result+4*route*n,ge::kTpcDtFp32,n,b);
                    view.dim_1_stride=8*n;
                    merge.tpc.tensors.push_back(view);
                }
                merge.tpc.tensors.push_back(ge::make_tpc_tensor_2d(base+mixAddr,ge::kTpcDtFp32,8,b));
                merge.tpc.tensors.push_back(output_t);
                if(split){
                    merge.tpc.grid_size[1]=8;
                    for(auto& t:merge.tpc.tensors){
                        t.dim_1_size=8;
                        t.dim_2_size=4;
                        t.dim_2_stride=8*t.dim_1_stride;
                    }
                }
            }
            scan.tpc.tensors={ge::make_tpc_tensor_2d(base+out,ge::kTpcDtFp32,n,rows),
                              routes_t,scales_t,act_t,res_t,flags_t,mix_t,resid_t};
            op.tpc.tensors={
                ge::make_tpc_tensor_2d(base+input,ge::kTpcDtUint8,k,rows),
                ge::make_tpc_tensor_2d(base+weights,ge::kTpcDtUint8,c2?n:k,extent*(c2?k:n)),
                routes_t,scales_t,res_t,flags_t,act_t};
            ge::PreparedChain fix,prefix;
            check(card.prepare_chain({scan,op},prefix,{},&error));
            check(card.prepare_chain({scan,op,merge},fix,{},&error));
            times.clear();
            // Pair each full chain with the same prefix. The difference
            // includes switching to the merge and any scheduling effects.
            std::vector<double> first_merge;
            for(int rep=-5;rep<51;++rep){
                double elapsed[2]{};
                for(int pass=0;pass<2;++pass){
                    const bool full=((rep+5)%2)^pass;
                    auto start=std::chrono::steady_clock::now();
                    check(card.launch_chain_sync(full?fix:prefix,nullptr,&error));
                    elapsed[full]=std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count();
                }
                if(rep>=0){
                    times.push_back(elapsed[1]);
                    first_merge.push_back(elapsed[1]-elapsed[0]);
                }
            }
            std::sort(first_merge.begin(),first_merge.end());
            card.free_prepared_chain(prefix);
            card.free_prepared_chain(fix);
            check(card.memcpy_d2h(host+out,base+out,weights-out,nullptr,&error));
            auto guard=[&](unsigned first,unsigned stop){
                check(std::all_of(buf.begin()+first,buf.begin()+stop,[](uint8_t x){return x==0xa5;}));
            };
            guard(out+4*rows*n,flags);
            guard(flags+1024*rows,result);
            guard(result+4*rows*n,final);
            guard(final+b*n*out_bytes,weights);
            for(unsigned i=0;i<expected.size();++i){
                unsigned actual;
                std::memcpy(&actual,buf.data()+flags+4*(128*(i/64)+i%64),4);
                if(actual!=expected[i]){
                    std::fprintf(stderr,"MASK i=%u got=%x expected=%x\n",i,actual,expected[i]);
                    return 23;
                }
            }
            // The repair kernel consumes two occupancy and two task words per 256 columns.
            for(unsigned group=0;group<2*rows;++group){
                for(unsigned bank=0;bank<2;++bank){
                    uint32_t want=0,actual,task_union=0;
                    for(unsigned lane=0;lane<32;++lane){
                        const uint32_t mask=expected[64*group+32*bank+lane];
                        if(mask)want|=1u<<lane;
                        task_union|=mask;
                    }
                    std::memcpy(&actual,buf.data()+flags+4*(128*group+80+32*bank),4);
                    if(actual!=task_union){
                        std::fprintf(stderr,"UNION group=%u bank=%u got=%x expected=%x\n",group,bank,actual,task_union);
                        return 29;
                    }
                    std::memcpy(&actual,buf.data()+flags+4*(128*group+64+32*bank),4);
                    if(actual!=want){
                        std::fprintf(stderr,"SUMMARY group=%u bank=%u got=%x expected=%x\n",group,bank,actual,want);
                        return 26;
                    }
                }
            }
            // A bad repair can disappear after the weighted BF16 merge.
            // Compare every selected FP32 value before that rounding step.
            unsigned checked_jobs=0;
            for(unsigned i=0;i<expected.size();++i){
                for(unsigned mask=expected[i];mask;mask&=mask-1){
                    const unsigned bit=std::countr_zero(mask);
                    const unsigned r=(i/1024)*8+bit%8;
                    const unsigned j=((i/64)%16)*256+(bit/8)*64+i%64;
                    const unsigned col=(j/256)*256+(j%4)*64+(j%256)/4;
                    const float want=oracle[r*n+col]*act[r];
                    float actual;
                    std::memcpy(&actual,buf.data()+result+4*(r*n+j),4);
                    if(std::bit_cast<unsigned>(actual)!=std::bit_cast<unsigned>(want)){
                        std::fprintf(stderr,"REPAIR r=%u j=%u got=%a expected=%a\n",r,j,actual,want);
                        return 28;
                    }
                    ++checked_jobs;
                }
            }
            check(checked_jobs==jobs);
            auto read_output=[&](unsigned i){
                unsigned raw=0;
                std::memcpy(&raw,buf.data()+final+out_bytes*i,out_bytes);
                return std::bit_cast<float>(bf16?raw<<16:raw);
            };
            auto verify=[&](){
                for(unsigned i=0;i<output.size();++i){
                    const float actual=read_output(i);
                    if(actual!=output[i]){
                        std::fprintf(stderr,"OUTPUT i=%u got=%a expected=%a\n",i,actual,output[i]);
                        return false;
                    }
                }
                return true;
            };
            if(!verify())return 24;
            std::sort(times.begin(),times.end());
            ge::ChainOpSpec pack{};
            const ge::ChainOpSpec* producer=nullptr;
            if(pack_file){
                pack.tpc.kernel_text_hbm_va=base+pack_code;
                pack.tpc.grid_size[0]=rows;
                pack.tpc.grid_size[1]=k/256;
                pack.tpc.box_size[0]=(rows+23)/24;
                pack.tpc.box_size[1]=k/256;
                pack.tpc.tensors={ge::make_tpc_tensor_2d(base+raw,ge::kTpcDtUint8,k,rows),
                                  routes_t,ge::make_tpc_tensor_2d(base+input,ge::kTpcDtUint8,k,rows)};
                producer=&pack;
                // A stale packed buffer must not make a missing producer pass.
                std::fill_n(buf.data()+input,rows*k+4096,0xa5);
                check(card.memcpy_h2d(base+input,host+input,rows*k+4096,nullptr,&error));
            }
            const std::array<ge::ChainOpSpec,3> consumers{scan,op,merge};
            check(ge::prepare_expert_products(card,k,n,groups,fix,&error,
                                              layout,consumers,producer));
            if(!rotation)
                std::printf("BARRIERS B=%u products=%zu emitted=%u elided=%u deferred=%u\n",
                            b,groups.size(),fix.mme_eb_emitted,fix.mme_eb_elided,fix.mme_eb_deferred);
            // Check the first launch with poisoned intermediates. Repeated
            // identical launches could otherwise hide a stale MME result.
            std::vector<uint8_t> reference(buf.begin()+out,buf.begin()+weights);
            std::fill(buf.begin()+out,buf.begin()+weights,0xa5);
            check(card.memcpy_h2d(base+out,host+out,weights-out,nullptr,&error));
            auto compare=[&](const std::vector<uint8_t>& expected_bytes){
                check(card.memcpy_d2h(host+out,base+out,weights-out,nullptr,&error));
                auto it=std::mismatch(expected_bytes.begin(),expected_bytes.end(),buf.begin()+out);
                if(it.first!=expected_bytes.end()){
                    std::fprintf(stderr,"JOIN mismatch at byte %zu\n",size_t(it.first-expected_bytes.begin()));
                    std::exit(27);
                }
            };
            check(card.launch_chain_sync(fix,nullptr,&error));
            compare(reference);
            if(pack_file){
                check(card.memcpy_d2h(host+input,base+input,rows*k+4096,nullptr,&error));
                for(unsigned r=0;r<rows;++r)
                    check(std::memcmp(buf.data()+input+r*k,x.data()+order[r]*k,k)==0);
                guard(input+rows*k,input+rows*k+4096);
            }
            const unsigned source=pack_file?raw:input;
            // Alternate real and rotated activations on the SAME compiled
            // chain. Never refresh intermediate or output buffers here.
            if(!rotation){
                first_input.assign(buf.begin()+source,buf.begin()+source+rows*k);
                first_output=reference;
            } else {
                std::vector<uint8_t> current(buf.begin()+source,buf.begin()+source+rows*k);
                check(current!=first_input && reference!=first_output);
                for(int turn=0;turn<4;++turn){
                    const auto& src=turn%2?current:first_input;
                    std::copy(src.begin(),src.end(),buf.begin()+source);
                    check(card.memcpy_h2d(base+source,host+source,rows*k,nullptr,&error));
                    check(card.launch_chain_sync(fix,nullptr,&error));
                    compare(turn%2?reference:first_output);
                }
            }
            // Move the complete producer set for each early token ahead
            // of its consumers. Products keep their original output rows.
            if(waves){
              ge::ExpertRoutePlan<288,256> plan;
              check(plan.build(original,288,8) && plan.count==groups.size());
              check(std::equal(order.begin(),order.end(),plan.row_to_route.begin()));
              for(unsigned ready=std::max(1u,b/8);ready<=3*b/8;ready+=std::max(1u,b/16)){
                decltype(plan)::TokenSchedule schedule;
                if(!plan.schedule_tokens(ready,schedule))continue;
                const auto count=schedule.prefix;
                auto sorted=groups;
                for(unsigned i=0;i<groups.size();++i){
                    sorted[i]=groups[schedule.product[i]];
                    const size_t row=(sorted[i].input-base-input)/k;
                    check((i<count)==std::any_of(order.begin()+row,order.begin()+row+sorted[i].rows,
                                                 [&](unsigned r){return r<ready*8;}));
                }
                ge::PreparedChain wave;
                check(ge::prepare_token_repair(card,k,n,plan,groups,ready,consumers,wave,&error,layout));
                ge::PreparedChain ordered;
                check(ge::prepare_expert_products(card,k,n,sorted,ordered,&error,layout,consumers));
                std::fill(buf.begin()+out,buf.begin()+weights,0xa5);
                check(card.memcpy_h2d(base+out,host+out,weights-out,nullptr,&error));
                check(card.launch_chain_sync(wave,nullptr,&error));
                compare(reference);
                if(rotation){
                    const std::vector<uint8_t> saved(buf.begin()+source,buf.begin()+source+rows*k);
                    for(int turn=0;turn<4;turn++){
                        const auto& src=turn%2?saved:first_input;
                        std::copy(src.begin(),src.end(),buf.begin()+source);
                        check(card.memcpy_h2d(base+source,host+source,rows*k,nullptr,&error));
                        check(card.launch_chain_sync(wave,nullptr,&error));
                        compare(turn%2?reference:first_output);
                    }
                }
                check(card.launch_chain_sync(ordered,nullptr,&error));
                compare(reference);
                std::vector<double> us[3];
                for(int rep=-5;rep<51;++rep)for(int pass=0;pass<3;++pass){
                    const unsigned split=(rep+5+pass)%3;
                    const auto start=std::chrono::steady_clock::now();
                    check(card.launch_chain_sync(split==2?ordered:(split?wave:fix),nullptr,&error));
                    if(rep>=0)us[split].push_back(std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count());
                }
                compare(reference);
                for(auto& v:us)std::sort(v.begin(),v.end());
                std::printf("WAVE B=%u rotation=%u ready=%u early=%u groups=%zu base=%.3f split=%.3f ordered=%.3f\n",
                            b,rotation,ready,count,groups.size(),us[0][25],us[1][25],us[2][25]);
                card.free_prepared_chain(ordered);
                card.free_prepared_chain(wave);
              }
            }
            std::vector<double> joined;
            for(int rep=-5;rep<51;++rep){
                auto start=std::chrono::steady_clock::now();
                check(card.launch_chain_sync(fix,nullptr,&error));
                if(rep>=0)joined.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count());
            }
            compare(reference);
            card.free_prepared_chain(fix);
            std::sort(joined.begin(),joined.end());
            // Negative control. Keep the same scan and ordered merge and
            // omit only the corrective dot products. Never use for inference.
            const std::array<ge::ChainOpSpec,2> unchecked{scan,merge};
            check(ge::prepare_expert_products(card,k,n,groups,fix,&error,
                                              layout,unchecked,producer));
            std::vector<double> skipped;
            for(int rep=-5;rep<51;++rep){
                auto start=std::chrono::steady_clock::now();
                check(card.launch_chain_sync(fix,nullptr,&error));
                if(rep>=0)skipped.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count());
            }
            card.free_prepared_chain(fix);
            std::sort(skipped.begin(),skipped.end());
            check(card.memcpy_d2h(host+final,base+final,out_bytes*b*n,nullptr,&error));
            unsigned uncorrected=0;
            for(unsigned i=0;i<output.size();++i){
                const float actual=read_output(i);
                uncorrected+=actual!=output[i];
            }
            check(uncorrected==bad);
            // Restore the corrected route data for the isolated merge.
            std::copy(reference.begin(),reference.end(),buf.begin()+out);
            check(card.memcpy_h2d(base+result,host+result,4*rows*n,nullptr,&error));
            // Time twelve ordered merges in one submit. Poison the output
            // first to detect partial grid coverage independently of the chain.
            std::fill(buf.begin()+final,buf.begin()+weights,0xa5);
            check(card.memcpy_h2d(base+final,host+final,weights-final,nullptr,&error));
            std::vector<ge::ChainOpSpec> repeats(12,merge);
            check(card.prepare_chain(repeats,fix,{},&error));
            std::vector<double> standalone;
            for(int rep=-5;rep<51;++rep){
                auto start=std::chrono::steady_clock::now();
                check(card.launch_chain_sync(fix,nullptr,&error));
                if(rep>=0)standalone.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count()/repeats.size());
            }
            card.free_prepared_chain(fix);
            check(card.memcpy_d2h(host+final,base+final,weights-final,nullptr,&error));
            guard(final+b*n*out_bytes,weights);
            if(!verify())return 25;
            std::sort(standalone.begin(),standalone.end());
            std::printf("REAL B=%u rotation=%u route_diff=%u mixed_diff=%u flagged=%u uncertain=%u jobs=%u missed=%u outside=%u rawOutside=%u maxgap=%.9g matrix_us=%.3f tail_us=%.3f sum_us=%.3f merge_us=%.4f joined_us=%.3f skipped_us=%.3f wrong=%u first_us=%.3f\n",
                         b,rotation,scaled,bad,flagged,uncertain,jobs,missed,outside,rawOutside,worst,matrix,times[25],matrix+times[25],standalone[25],joined[25],skipped[25],uncorrected,first_merge[25]);
        }
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
