// SPDX-License-Identifier: Apache-2.0
// Captured GLM final routed layer. Input per token for gate/up, per route
// for down. Compare raw MME dots only, before activation and scaling.
#include "banz/expert_products.hpp"
#include "banz/expert_route_plan.hpp"
#include "banz/tpc_elf.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc,char** argv){
    if(argc!=7 || std::string(argv[1])!="5")return 2;
    ge::DirectScalCard card;
    std::string err;
    auto check=[&](bool ok){
        if(!ok){std::fprintf(stderr,"ERROR %s\n",err.c_str());std::exit(3);}
    };
    check(card.open(5,&err));
    constexpr uint64_t unit=1ULL<<20,pitch=6*unit,input=unit,out=3*unit,weight=9*unit;
    auto dev=card.alloc_hbm(weight+288*pitch,&err);
    check(dev.valid());
    std::vector<uint8_t> buf(10*unit);
    const auto base=dev.dev_va,host=card.map_host(buf.data(),buf.size(),&err);
    check(host!=0);
    std::ifstream pack(argv[3],std::ios::binary);
    const auto offset=std::stoull(argv[4]);
    pack.seekg(offset);
    std::ifstream gu(std::string(argv[2])+"/guweights.bin",std::ios::binary);
    constexpr unsigned routes=65536,scales=131072,acts=196608,result=262144,osc=524288;
    std::array<float,288*8> table{};
    std::vector<uint8_t> weights(288ULL*4*unit);
    for(unsigned e=0;e<288;++e){
        check(bool(pack.read((char*)buf.data(),pitch)));
        check(bool(gu.read((char*)buf.data()+pitch,4*unit)));
        check(!std::memcmp(buf.data()+pitch,buf.data()+2*unit,4*unit));
        std::memcpy(weights.data()+4*unit*e,buf.data()+2*unit,4*unit);
        float block[256];
        check(bool(gu.read((char*)block,sizeof(block))));
        for(unsigned i=0;i<256;++i){
            if(block[i]!=block[i%8])return 17;
            table[8*e+i%8]=block[i];
        }
        check(card.memcpy_h2d(base+weight+e*pitch,host,pitch,nullptr,&err));
    }
    auto image=ge::load_tpc_elf_text(argv[5],"gu",true);
    check(image && image->raw_size && image->text_bytes.size()<65536 && !image->special_function_used);
    std::memcpy(buf.data(),image->text_bytes.data(),image->text_bytes.size());
    constexpr unsigned jobs=655360,factors=720896,repair=786432;
    auto fix_image=ge::load_tpc_elf_text(argv[6],"repair",true);
    check(fix_image && fix_image->raw_size && fix_image->text_bytes.size()<65536 && !fix_image->special_function_used);
    std::memcpy(buf.data()+repair,fix_image->text_bytes.data(),fix_image->text_bytes.size());
    std::memcpy(buf.data()+scales,table.data(),sizeof(table));
    check(card.memcpy_h2d(base,host,unit,nullptr,&err));
    std::puts("GU_PACK_MATCH 288");
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](auto t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
    auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return (v[31]+v[32])/2;};
    for(unsigned b:{8u,16u,32u}){
        std::ifstream f(std::string(argv[2])+"/gu"+std::to_string(b)+".bin",std::ios::binary);
        const unsigned rows=b*8;
        std::vector<uint32_t> ids(rows);
        std::vector<uint8_t> x(4096*b),mid(512*rows);
        std::vector<double> times[2][2],setup[2],joint[2],plan_us;
        std::vector<uint8_t> last[2];
        std::vector<float> xsc(b),msc(rows);
        std::vector<double> ep,rtime;
        unsigned work[8]{},repaired=0,remain=0;
        float lut[256]{};
        for(unsigned c=0;c<256;++c) {
            const int exp=(c>>3)&15;
            lut[c]=exp==15?NAN:std::ldexp(float((c&7)+(exp?8:0))*(c&128?-1:1),exp?exp-10:-9);
        }
        auto bf=[](float a){
            unsigned u=std::bit_cast<unsigned>(a);
            return std::bit_cast<float>((u+32767+((u>>16)&1))&0xffff0000u);
        };
        unsigned mismatches=0,wrongsc=0,dirty=0;
        ge::ChainOpSpec op{};
        op.tpc.kernel_text_hbm_va=base;
        op.tpc.grid_size[0]=rows;
        op.tpc.box_size[0]=(rows+23)/24;
        auto fp=[&](unsigned a,unsigned x,unsigned y){return ge::make_tpc_tensor_2d(base+a,ge::kTpcDtFp32,x,y);};
        op.tpc.tensors={fp(out,1024,rows),ge::make_tpc_tensor_2d(base+routes,ge::kTpcDtInt32,2,rows),
            fp(scales,8,288),fp(acts,b,1),ge::make_tpc_tensor_2d(base+result,ge::kTpcDtUint8,512,rows),fp(osc,rows,1)};
        ge::PreparedChain tail;
        check(card.prepare_chain({op},tail,{},&err));
        unsigned distinct=0,changed=0;
        for(unsigned step=0;step<67;++step){
            auto read=[&](void* p,size_t n){check(bool(f.read((char*)p,n)));};
            read(ids.data(),4*rows);read(x.data(),x.size());read(xsc.data(),4*b);
            read(mid.data(),mid.size());read(msc.data(),4*rows);
            auto t=Clock::now();
            ge::ExpertRoutePlan<288,256> plan;
            check(plan.build(ids,288,8) && plan.rows==rows);
            if(step>=3){plan_us.push_back(elapsed(t));distinct+=plan.count;}
            double sum[2]{};
            for(unsigned side=0;side<2;++side){
                const unsigned k=side?512:4096,n=side?4096:1024;
                const uint64_t w=base+weight+(side?0:2*unit);
                for(unsigned j=0;j<rows;++j){
                    unsigned r=plan.row_to_route[j];
                    check(plan.route_to_row[r]==j);
                    std::memcpy(buf.data()+input+k*j,side?mid.data()+k*r:x.data()+k*(r/8),k);
                }
                check(card.memcpy_h2d(base+input,host+input,k*rows,nullptr,&err));
                std::vector<ge::ExpertProduct> ops[2];
                for(unsigned j=0;j<rows;++j)
                    ops[0].push_back({1,base+input+j*k,w+pitch*ids[plan.row_to_route[j]],base+out+4*j*n});
                for(unsigned j=0;j<plan.count;++j){
                    auto [e,i,m]=plan.groups[j];
                    ops[1].push_back({m,base+input+i*k,w+pitch*e,base+out+4*i*n});
                }
                const unsigned payload=4*rows*n;
                std::vector<uint8_t> ref(payload);
                for(unsigned pass=0;pass<2;++pass){
                    unsigned arm=pass^(step&1);
                    ge::PreparedChain chain;
                    t=Clock::now();
                    check(ge::prepare_expert_products(card,k,n,ops[arm],chain,&err));
                    if(arm && step>=3)setup[side].push_back(elapsed(t));
                    std::fill_n(buf.data()+out-4096,payload+8192,pass?0x55:0xaa);
                    check(card.memcpy_h2d(base+out-4096,host+out-4096,payload+8192,nullptr,&err));
                    t=Clock::now();
                    check(card.launch_chain_sync(chain,nullptr,&err));
                    double dt=elapsed(t);
                    if(step>=3){times[side][arm].push_back(dt);sum[arm]+=dt;}
                    check(card.memcpy_d2h(host+out-4096,base+out-4096,payload+8192,nullptr,&err));
                    card.free_prepared_chain(chain);
                    for(unsigned j=0;j<4096;++j)
                        if(buf[out-4096+j]!=(pass?0x55:0xaa) || buf[out+payload+j]!=(pass?0x55:0xaa))return 4;
                    if(!pass)std::memcpy(ref.data(),buf.data()+out,payload);
                    else if(std::memcmp(ref.data(),buf.data()+out,payload))return 5;
                }
                for(unsigned j=0;j<payload;j+=4){
                    float v;
                    std::memcpy(&v,ref.data()+j,4);
                    if(!std::isfinite(v))return 6;
                }
                if(!side){
                    std::vector<unsigned> map(2*rows);
                    for(unsigned r=0;r<rows;++r){
                        map[2*r]=plan.route_to_row[r];
                        map[2*r+1]=ids[r];
                    }
                    std::memcpy(buf.data()+routes,map.data(),rows*8);
                    std::memcpy(buf.data()+acts,xsc.data(),4*b);
                    std::fill(buf.begin()+result,buf.begin()+osc+4*rows+128,0xa5);
                    check(card.memcpy_h2d(base+routes,host+routes,osc+4*rows+128-routes,nullptr,&err));
                    t=Clock::now();
                    check(card.launch_chain_sync(tail,nullptr,&err));
                    if(step>=3)ep.push_back(elapsed(t));
                    check(card.memcpy_d2h(host+result,base+result,osc+4*rows+128-result,nullptr,&err));
                    for(unsigned j=0;j<128;++j)
                        if(buf[result+512*rows+j]!=0xa5 || buf[osc+4*rows+j]!=0xa5)return 18;
                    struct Job {unsigned row,col;};
                    struct Factors {float ws,xs,inv;};
                    std::vector<Job> targets;
                    std::vector<Factors> params;
                    std::vector<float> expected;
                    std::vector<uint8_t> predicted(rows*512);
                    const auto initial=std::vector<uint8_t>(buf.data()+result,buf.data()+result+rows*512);
                    const auto scales0=std::vector<uint8_t>(buf.data()+osc,buf.data()+osc+4*rows);
                    // Only the negative control below reads captured answers.
                    for(unsigned i=0;i<rows*512;++i)mismatches+=initial[i]!=mid[i];
                    for(unsigned r=0;r<rows;++r)wrongsc+=std::memcmp(scales0.data()+4*r,&msc[r],4)!=0;
                    constexpr float d=0.0625f;
                    for(unsigned sign=0;sign<4;++sign){
                        for(unsigned i=0;i<rows*1024;++i){
                            float dot;
                            std::memcpy(&dot,ref.data()+4*i,4);
                            dot+=(sign&(1u<<((i/512)%2)))?d:-d;
                            std::memcpy(buf.data()+out+4*i,&dot,4);
                        }
                        check(card.memcpy_h2d(base+out,host+out,payload,nullptr,&err));
                        check(card.launch_chain_sync(tail,nullptr,&err));
                        check(card.memcpy_d2h(host+result,base+result,osc+4*rows+128-result,nullptr,&err));
                        for(unsigned r=0;r<rows;++r){
                            const bool altered=std::memcmp(scales0.data()+4*r,buf.data()+osc+4*r,4)!=0;
                            for(unsigned j=r*512;j<(r+1)*512;++j)
                                predicted[j]|=altered || initial[j]!=buf[result+j];
                        }
                    }
                    std::memcpy(buf.data()+out,ref.data(),payload);
                    for(unsigned r=0;r<rows;++r){
                        bool used=false;
                        for(unsigned j=0;j<512;++j){
                            if(!predicted[r*512+j])continue;
                            unsigned e=ids[r];
                            for(unsigned z:{j,j+512}){
                                const auto index=plan.route_to_row[r]*1024+z;
                                float dot;
                                std::memcpy(&dot,ref.data()+4*index,4);
                                float sc=table[e*8+z/128],a=xsc[r/8];
                                if(bf((dot-d)*sc*a)==bf((dot+d)*sc*a))continue;
                                used=true;
                                ++work[0];
                                float exact=0;
                                for(unsigned p=0;p<32;++p){
                                    float sum[4]{};
                                    for(unsigned k=p*128;k<(p+1)*128;++k)
                                        sum[k%4]+=lut[x[(r/8)*4096+k]]*lut[weights[e*4*unit+k*1024+z]];
                                    exact=std::fma((sum[0]+sum[1])+(sum[2]+sum[3]),sc,exact);
                                }
                                check(sc>0 && a>0 && std::isfinite(1.f/(sc*a)));
                                targets.push_back({plan.route_to_row[r],e*1024+z});
                                params.push_back({sc,a,1.f/(sc*a)});
                                expected.push_back(bf(exact*a));
                                if(bf(exact*a)!=bf(dot*sc*a)){
                                    ++repaired;

                                }
                            }
                        }
                        dirty+=used;
                    }
                    if(!card.memcpy_h2d(base+out,host+out,payload,nullptr,&err))return 22;
                    unsigned count=targets.size();
                    if(count){
                        check(count<=4096);
                        std::memcpy(buf.data()+jobs,targets.data(),count*8);
                        std::memcpy(buf.data()+factors,params.data(),count*12);
                        check(card.memcpy_h2d(base+jobs,host+jobs,factors-jobs+count*12,nullptr,&err));
                        ge::ChainOpSpec repair_op{};
                        repair_op.tpc.kernel_text_hbm_va=base+repair;
                        repair_op.tpc.grid_size[0]=count;
                        repair_op.tpc.box_size[0]=(count+23)/24;
                        repair_op.tpc.tensors={ge::make_tpc_tensor_2d(base+input,ge::kTpcDtUint8,4096,rows),
                            ge::make_tpc_tensor_2d(base+weight+2*unit,ge::kTpcDtUint8,1024,6144*288-2048),
                            ge::make_tpc_tensor_2d(base+jobs,ge::kTpcDtInt32,2,count),fp(factors,3,count),fp(out,1024,rows)};
                        ge::PreparedChain fix;
                        check(card.prepare_chain({repair_op},fix,{},&err));
                        t=Clock::now();
                        check(card.launch_chain_sync(fix,nullptr,&err));
                        if(step>=3)rtime.push_back(elapsed(t));
                        card.free_prepared_chain(fix);
                        check(card.memcpy_d2h(host+out,base+out,payload,nullptr,&err));
                        for(unsigned i=0;i<count;++i){
                            float v;
                            std::memcpy(&v,buf.data()+out+4*(targets[i].row*1024+targets[i].col%1024),4);
                            if(bf(v*params[i].ws*params[i].xs)!=expected[i])return 24;
                        }
                    }else if(step>=3)rtime.push_back(0.);
                    check(card.launch_chain_sync(tail,nullptr,&err));
                    check(card.memcpy_d2h(host+result,base+result,osc+4*rows+128-result,nullptr,&err));
                    for(unsigned i=0;i<512*rows;++i)remain+=buf[result+i]!=mid[i];
                    for(unsigned i=0;i<rows;++i)remain+=std::memcmp(buf.data()+osc+4*i,&msc[i],4)!=0;
                }
                if(step && last[side]!=ref)++changed;
                last[side]=std::move(ref);
            }
            if(step>=3)for(unsigned a=0;a<2;++a)joint[a].push_back(sum[a]);
        }
        check(f.peek()==EOF);
        card.free_prepared_chain(tail);
        std::printf("REPAIR B=%u median_us=%.3f\n",b,median(rtime));
        if(remain)return 25;
        std::printf("SELECT B=%u flagged=%u changed=%u remain=%u\n",b,work[0],repaired,remain);
        std::printf("ACT B=%u rows=%u selected_rows=%u fp8=%u scales=%u ep_us=%.3f\n",b,67*rows,dirty,mismatches,wrongsc,median(ep));
        std::printf("REAL B=%u groups=%.3f changed=%u exact=%u plan_us=%.3f gu_us=%.3f/%.3f down_us=%.3f/%.3f joint_us=%.3f/%.3f build_us=%.3f/%.3f\n",
            b,distinct/64.,changed,67*rows*(4096+1024),median(plan_us),
            median(times[0][0]),median(times[0][1]),median(times[1][0]),median(times[1][1]),
            median(joint[0]),median(joint[1]),median(setup[0]),median(setup[1]));
        std::fflush(stdout);
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
