// SPDX-License-Identifier: Apache-2.0
// Arguments: 5 captures rank_pack weight_offset gate_elf_dir mix_elf_dir scale_offset
// Captured GLM final routed layer. Only step 3 has a captured residual,
// router weights and final BF16 output. Other steps reuse that residual
// and those weights to compare schedules with changing inputs and routes.
#include "banz/c2_pair.hpp"
#include "banz/expert_transpose.hpp"
#include "banz/tpc_elf.hpp"
#include "banz/expert_route_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc,char** argv){
    if(argc!=8 || std::string(argv[1])!="5")return 2;
    ge::DirectScalCard card;
    std::string err;
    auto check=[&](bool ok){
        if(!ok){std::fprintf(stderr,"ERROR %s\n",err.c_str());std::exit(3);}
    };
    check(card.open(5,&err));
    constexpr uint64_t unit=1ULL<<20,pitch=6*unit,weight=24*unit;
    auto dev=card.alloc_hbm(weight+288*pitch,&err);
    check(dev.valid());
    std::vector<uint8_t> buf(24*unit);
    const auto base=dev.dev_va,host=card.map_host(buf.data(),buf.size(),&err);
    check(host!=0);
    std::ifstream pack(argv[3],std::ios::binary);
    const auto offset=std::stoull(argv[4]);
    pack.seekg(offset);
    std::ifstream gu(std::string(argv[2])+"/guweights.bin",std::ios::binary);
    constexpr unsigned code=0,scales=unit/4,act=unit-4096,source=8*unit,space=9*unit;
    std::vector<float> table(384*288);
    for(unsigned e=0;e<288;++e){
        check(bool(pack.read((char*)buf.data(),pitch)));
        check(bool(gu.read((char*)buf.data()+pitch,4*unit)));
        check(!std::memcmp(buf.data()+pitch,buf.data()+2*unit,4*unit));
        check(bool(gu.read((char*)&table[e*384],1024)));
        for(unsigned j=8;j<256;++j)check(table[e*384+j]==table[e*384+j%8]);
        ge::transpose_expert_fp8({buf.data()+pitch,4*unit},{buf.data()+2*unit,4*unit},4096,1024);
        std::memcpy(buf.data()+pitch,buf.data(),2*unit);
        ge::transpose_expert_fp8({buf.data()+pitch,2*unit},{buf.data(),2*unit},512,4096);
        check(card.memcpy_h2d(base+weight+e*pitch,host,pitch,nullptr,&err));
    }
    auto load=[&](const std::string& name,unsigned i){
        auto file=std::string(argv[5])+(i?"/banz_gate_task_":"/banz_expert_gate_")+name+".o";
        auto im=ge::load_tpc_elf_text(file.c_str(),"gate",true);
        check(im && im->raw_size && im->text_bytes.size()<65536 && !im->special_function_used);
        auto offset=code+65536*i;
        std::memcpy(buf.data()+offset,im->text_bytes.data(),im->text_bytes.size());
        return base+offset;
    };
    ge::C2GateInvocation gate{base+space,base+source,base+act,base+weight+2*unit,base+scales,
        load("gather",0),load("select",1),load("repair_nxk",2),
        load("grouped",3),
        ge::ExpertWeightLayout::NxK};
    std::memcpy(buf.data()+scales,table.data(),table.size()*4);
    check(card.memcpy_h2d(base,host,unit,nullptr,&err));
    std::puts("GU_PACK_MATCH 288");
    auto kernel=[&](const std::string& name,unsigned i){
        auto path=std::string(argv[6])+"/"+name+".o";
        auto im=ge::load_tpc_elf_text(path.c_str(),"mix",true);
        check(im && im->raw_size && im->text_bytes.size()<65536 && !im->special_function_used);
        auto offset=unit+i*65536;
        std::memcpy(buf.data()+offset,im->text_bytes.data(),im->text_bytes.size());
        return base+offset;
    };
    constexpr unsigned ds=7*unit,residual=22*unit,mix=2*unit+4096,ms=12*unit;
    pack.seekg(std::stoull(argv[7]));
    check(bool(pack.read((char*)buf.data()+ds,384*288*4)));
    check(card.memcpy_h2d(base+ds,host+ds,384*288*4,nullptr,&err));
    ge::C2MixInvocation down{base+ms,gate.mid(),gate.mid_sc(),base+mix,base+residual,
        base+weight,base+ds,0,kernel("banz_expert_mix_select",0),kernel("banz_expert_column_repair",1),
        kernel("banz_expert_mix_merge",2),ge::ExpertWeightLayout::NxK};
    check(card.memcpy_h2d(base+unit,host+unit,3*65536,nullptr,&err));
    using Clock=std::chrono::steady_clock;
    for(unsigned b:{8u,16u,32u}){
        const unsigned rows=b*8,bytes=b*8192;
        const auto dir=std::string(argv[2]);
        std::ifstream f(dir+"/gu"+std::to_string(b)+".bin",std::ios::binary);
        std::ifstream d(dir+"/down"+std::to_string(b)+".bin",std::ios::binary);
        auto read=[&](auto& in,void* p,size_t n){check(bool(in.read((char*)p,n)));};
        std::vector<uint32_t> ids(rows),truth(rows);
        std::vector<uint8_t> mid(512*rows),captured(mid.size()),answer(bytes);
        std::vector<float> msc(rows),sc(rows);
        read(d,truth.data(),4*rows);read(d,captured.data(),captured.size());
        d.seekg(-int(8*rows+2*bytes),std::ios::end);
        read(d,sc.data(),4*rows);read(d,buf.data()+mix,4*rows);
        read(d,buf.data()+residual,bytes);read(d,answer.data(),bytes);
        check(card.memcpy_h2d(base+mix,host+mix,4*rows,nullptr,&err));
        check(card.memcpy_h2d(base+residual,host+residual,bytes,nullptr,&err));
        const unsigned ready=b==8?24:9*b/2;
        const unsigned tokens=b==8?1:b==16?4:6;
        const auto upload=[&](uint64_t dst,const void* p,size_t len){
            if(len>4096)return false;
            std::memcpy(buf.data()+2*unit,p,len);
            return card.memcpy_h2d(dst,host+2*unit,len,nullptr,&err);
        };
        for(unsigned step=0;step<67;++step){
            read(f,ids.data(),4*rows);read(f,buf.data()+source,b*4096);read(f,buf.data()+act,4*b);
            read(f,mid.data(),mid.size());read(f,msc.data(),4*rows);
            if(step==3)check(ids==truth && mid==captured && sc==msc);
            check(card.memcpy_h2d(base+source,host+source,b*4096,nullptr,&err));
            check(card.memcpy_h2d(base+act,host+act,4*b,nullptr,&err));
            ge::ExpertRoutePlan<288,256> plan;
            check(plan.build(ids,288,8));
            ge::PreparedChain chains[2];
            ge::C2PairBoundary baseline,wave;
            check(ge::prepare_c2_pair(card,gate,down,ids,ready,0,true,upload,chains[0],baseline,&err));
            check(ge::prepare_c2_pair(card,gate,down,ids,ready,tokens,true,upload,chains[1],wave,&err));
            check(baseline.complete==wave.complete && baseline.repair_after==plan.count);
            std::vector<uint8_t> ref;
            double us[2]{};
            for(unsigned pass=0;pass<2;++pass){
                unsigned arm=pass^(step&1);
                std::fill_n(buf.data()+ms,10*unit,0xa5);
                check(card.memcpy_h2d(base+ms,host+ms,10*unit,nullptr,&err));
                check(card.memcpy_h2d(gate.scratch,host+ms,2*unit+unit/4+4096,nullptr,&err));
                const auto start=Clock::now();
                check(card.launch_chain_sync(chains[arm],nullptr,&err));
                us[arm]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                check(card.memcpy_d2h(host+space,gate.mid(),unit/4+4096,nullptr,&err));
                for(unsigned r=0;r<rows;++r){
                    check(!std::memcmp(buf.data()+space+512*plan.route_to_row[r],mid.data()+512*r,512));
                    check(!std::memcmp(buf.data()+space+unit/4+4*r,&msc[r],4));
                }
                check(card.memcpy_d2h(host+ms,base+ms,10*unit,nullptr,&err));
                if(!pass)ref.assign(buf.begin()+ms,buf.begin()+ms+10*unit);
                else check(!std::memcmp(ref.data(),buf.data()+ms,ref.size()));
                if(step==3)check(!std::memcmp(answer.data(),buf.data()+ms+9*unit,bytes));
                for(unsigned j=0;j<128;++j)check(buf[ms+9*unit+bytes+j]==0xa5);
                card.free_prepared_chain(chains[arm]);
            }
            std::printf("PAIR B=%u step=%u early=%u done=%u border=%u total=%u original=%.3f overlap=%.3f\n",
                        b,step,tokens,wave.complete,wave.repair_after,plan.count,us[0],us[1]);
        }
        std::fflush(stdout);
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
