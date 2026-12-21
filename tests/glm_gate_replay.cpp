// SPDX-License-Identifier: Apache-2.0
// Captured GLM final routed layer. Input per token for gate/up, per route
// for down. Compare both raw MME dots and the intermediate FP8 values and scales.
#include "banz/c2_gate.hpp"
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
    const bool nxk=argc==7 && std::string(argv[6])=="--compare-layouts";
    const bool joined=argc>=7 && argc<=9 && std::string(argv[6])=="--join-boundary";
    unsigned cut=0,first=0;
    if(joined && argc>=8){
        // Give the initial task count as a fraction of the batch's routes
        // in sixteenths. For example 8 requests an even split.
        const std::string arg=argv[7];
        if(arg.empty() || arg.size()>2 || arg.find_first_not_of("0123456789")!=std::string::npos)
            return 2;
        cut=std::stoul(arg);
        if(!cut || cut>=16)return 2;
        if(argc==9){
            const std::string start=argv[8];
            if(start.empty() || start.size()>2 || start.find_first_not_of("0123456789")!=std::string::npos)
                return 2;
            first=std::stoul(start);
            if(!first || first>=cut)return 2;
        }
    }
    const bool down=joined || (argc==7 && std::string(argv[6])=="--check-early-down");
    const bool split=down || (argc==7 && std::string(argv[6])=="--check-boundary");
    if((argc!=6 && !nxk && !split) || std::string(argv[1])!="5")return 2;
    ge::DirectScalCard card;
    std::string err;
    auto check=[&](bool ok){
        if(!ok){std::fprintf(stderr,"ERROR %s\n",err.c_str());std::exit(3);}
    };
    check(card.open(5,&err));
    constexpr uint64_t unit=1ULL<<20,pitch=6*unit,input=unit,out=3*unit,weight=13*unit;
    auto dev=card.alloc_hbm(weight+(nxk?576:288)*pitch,&err);
    check(dev.valid());
    std::vector<uint8_t> buf(10*unit);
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
        check(card.memcpy_h2d(base+weight+e*pitch,host,pitch,nullptr,&err));
        if(nxk){
            ge::transpose_expert_fp8({buf.data()+pitch,4*unit},{buf.data()+2*unit,4*unit},4096,1024);
            std::memcpy(buf.data()+pitch,buf.data(),2*unit);
            ge::transpose_expert_fp8({buf.data()+pitch,2*unit},{buf.data(),2*unit},512,4096);
            check(card.memcpy_h2d(base+weight+(288+e)*pitch,host,pitch,nullptr,&err));
        }
    }
    auto load=[&](const std::string& name,unsigned i){
        auto file=std::string(argv[5])+(split && i?"/banz_gate_task_":"/banz_expert_gate_")+name+".o";
        auto im=ge::load_tpc_elf_text(file.c_str(),"gate",true);
        check(im && im->raw_size && im->text_bytes.size()<65536 && !im->special_function_used);
        auto offset=code+65536*i;
        std::memcpy(buf.data()+offset,im->text_bytes.data(),im->text_bytes.size());
        return base+offset;
    };
    ge::C2GateInvocation gate{base+space,base+source,base+act,base+weight+(nxk?288*pitch:0)+2*unit,base+scales,
        load("gather",0),load("select",1),load(split?"repair":nxk?"repair_nxk":"mask_repair",2),
        load(split?"grouped":"epilogue",3),
        nxk?ge::ExpertWeightLayout::NxK:ge::ExpertWeightLayout::KxN};
    std::memcpy(buf.data()+scales,table.data(),table.size()*4);
    check(card.memcpy_h2d(base,host,unit,nullptr,&err));
    std::puts("GU_PACK_MATCH 288");
    std::puts(split?"COMPARE fixed / fitted gate boundary":
              nxk?"COMPARE grouped KxN / grouped NxK":"COMPARE per-route KxN / grouped KxN");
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
        std::vector<float> msc(rows);
        std::vector<double> gu_time;
        unsigned distinct=0,changed=0;
        unsigned crossings[2]{};
        unsigned eligible[2]{};
        std::vector<double> serial_us[2];
        for(unsigned step=0;step<67;++step){
            auto read=[&](void* p,size_t n){check(bool(f.read((char*)p,n)));};
            read(ids.data(),4*rows);read(x.data(),x.size());read(buf.data()+act,4*b);
            read(mid.data(),mid.size());read(msc.data(),4*rows);
            auto t=Clock::now();
            ge::ExpertRoutePlan<288,256> plan;
            check(plan.build(ids,288,8) && plan.rows==rows);
            if(step>=3){plan_us.push_back(elapsed(t));distinct+=plan.count;}
            std::memcpy(buf.data()+source,x.data(),x.size());
            check(card.memcpy_h2d(base+source,host+source,x.size(),nullptr,&err));
            check(card.memcpy_h2d(base+act,host+act,4*b,nullptr,&err));
            auto upload=[&](uint64_t dst,const void* p,size_t len){
                if(len>4096)return false;
                std::memcpy(buf.data()+2*unit,p,len);
                return card.memcpy_h2d(dst,host+2*unit,len,nullptr,&err);
            };
            constexpr unsigned span=unit/4+4096;
            if(split){
                const unsigned ready=cut?rows*cut/16:(b==8?24:9*b/2);
                constexpr unsigned row_bytes=4096*4;
                const unsigned payload=rows*row_bytes;
                std::vector<uint8_t> reference;
                if(down){
                    // Independent reference in router order, using captured FP8
                    // rather than the current gate's grouped intermediate.
                    std::vector<ge::ExpertProduct> singles;
                    for(unsigned r=0;r<rows;++r)
                        singles.push_back({1,base+input+512*r,base+weight+pitch*ids[r],
                                           base+out+row_bytes*r});
                    std::memcpy(buf.data()+input,mid.data(),mid.size());
                    check(card.memcpy_h2d(base+input,host+input,mid.size(),nullptr,&err));
                    ge::PreparedChain ref;
                    check(ge::prepare_expert_products(card,512,4096,singles,ref,&err));
                    check(card.launch_chain_sync(ref,nullptr,&err));
                    card.free_prepared_chain(ref);
                    check(card.memcpy_d2h(host+out,base+out,payload,nullptr,&err));
                    reference.assign(buf.data()+out,buf.data()+out+payload);
                }
                // Verify both sides of each barrier separately. Timings exclude
                // the checks and include each synchronous launch, without overlap.
                auto run=[&]<bool Fit>(){
                    decltype(plan)::Schedule order;
                    check(plan.schedule(ready,order,Fit));
                    if(step>=3)crossings[Fit]+=order.prefix-order.complete;
                    ge::PreparedChain compiled,late;
                    ge::PreparedChain first_down,rest_down,fused,serial;
                    std::vector<ge::ExpertProduct> jobs;
                    unsigned complete_rows=0;
                    if(down){
                        for(unsigned j=0;j<plan.count;++j){
                            const auto [e,pos,m]=plan.groups[order.product[j]];
                            jobs.push_back({m,gate.mid()+512*pos,base+weight+pitch*e,
                                            base+out+row_bytes*pos});
                            if(j<order.complete)complete_rows+=m;
                        }
                        if(step>=3)eligible[Fit]+=complete_rows;
                        const std::span<const ge::ExpertProduct> all(jobs);
                        check(complete_rows<=ready && order.complete && order.complete<all.size());
                        check(ge::prepare_expert_products(card,512,4096,all.first(order.complete),first_down,&err));
                        check(ge::prepare_expert_products(card,512,4096,all.subspan(order.complete),rest_down,&err));
                        std::fill_n(buf.data()+out,payload+128,0xa5);
                        check(card.memcpy_h2d(base+out,host+out,payload+128,nullptr,&err));
                    }
                    auto verify_down=[&](unsigned written){
                        check(card.memcpy_d2h(host+out,base+out,payload+128,nullptr,&err));
                        auto* data=buf.data()+out;
                        for(unsigned j=0;j<rows;++j){
                            const unsigned row=order.task_row[j],r=plan.row_to_route[row];
                            auto* dst=data+row_bytes*row;
                            if(j<written)check(!std::memcmp(dst,reference.data()+row_bytes*r,row_bytes));
                            else check(std::all_of(dst,dst+row_bytes,[](uint8_t v){return v==0xa5;}));
                        }
                        check(std::all_of(data+payload,data+payload+128,[](uint8_t v){return v==0xa5;}));
                    };
                    check(gate.prepare_scheduled<Fit>(ids,ready,upload,
                        [&](const auto& groups,const auto& pack,const auto& front,
                            const auto& back,unsigned prefix){
                            const std::span<const ge::ExpertProduct> all(groups);
                            if(joined){
                                if(!prefix || prefix>=all.size() || prefix!=order.prefix)return false;
                                // Gate scratch is above the down output. Each initial
                                // down product reads only complete, verified rows.
                                // Both MME queues wait for gather in the prefix.
                                auto gate_ops=[&](auto& ops,auto& chain,auto& opts,auto* why){
                                    ops[prefix].signal_after=true;
                                    for(unsigned j=prefix+1;j<ops.size();++j)
                                        ops[j].wait_before=ge::ChainBarrierMode::kNone;
                                    ops.insert(ops.begin()+prefix+1,front.begin(),front.end());
                                    auto down_ops=[&](auto& products,auto&,auto&,auto*){
                                        for(auto& op:products)op.wait_before=ge::ChainBarrierMode::kWaitTpc;
                                        // Early down waits on the early epilogue.
                                        // The late epilogue waits on the final gate signal.
                                        auto cut=products.begin()+order.complete;
                                        ops.insert(ops.end(),products.begin(),cut);
                                        ops.insert(ops.end(),back.begin(),back.end());
                                        ops.insert(ops.end(),cut,products.end());
                                        if(!card.prepare_chain(ops,chain,opts,why))return false;
                                        if(first){
                                            // Split the first epilogue in place. The second
                                            // arm keeps the product order and final down boundary.
                                            const unsigned initial=rows*first/16;
                                            unsigned count=0,covered=0;
                                            while(count<prefix && covered<initial)
                                                covered+=all[count++].rows;
                                            if(!count || count>=prefix)return false;
                                            ops[count].signal_after=true;
                                            for(unsigned j=count+1;j<=prefix;++j)
                                                ops[j].wait_before=ge::ChainBarrierMode::kNone;
                                            auto early=front;
                                            for(unsigned j=0;j<early.size();++j){
                                                auto& head=early[j].tpc;
                                                auto& middle=ops[prefix+1+j].tpc;
                                                head.grid_size[0]=initial;
                                                head.box_size[0]=(initial+23)/24;
                                                middle.base_cord[0]=initial;
                                                middle.grid_size[0]=ready-initial;
                                                middle.box_size[0]=(ready-initial+23)/24;
                                            }
                                            ops.insert(ops.begin()+count+1,early.begin(),early.end());
                                            return card.prepare_chain(ops,serial,opts,why);
                                        }
                                        // Same products and launch count. Serialize the
                                        // second gate wave behind the first epilogue,
                                        // and all down products behind the second.
                                        const auto late_gate=prefix+1+front.size();
                                        const auto early_down=1+all.size()+front.size();
                                        for(auto j=late_gate;j<early_down;++j)
                                            ops[j].wait_before=ge::ChainBarrierMode::kWaitTpc;
                                        std::rotate(ops.begin()+early_down,
                                                    ops.begin()+early_down+order.complete,
                                                    ops.begin()+early_down+order.complete+back.size());
                                        return card.prepare_chain(ops,serial,opts,why);
                                    };
                                    return ge::with_expert_products(down_ops,512,4096,jobs,chain,why);
                                };
                                if(!ge::with_expert_products(gate_ops,4096,1024,all,fused,&err,
                                                           gate.layout,{},&pack))return false;
                            }
                            return prefix==order.prefix && prefix && prefix<all.size() &&
                                ge::prepare_expert_products(card,4096,1024,all.first(prefix),
                                    compiled,&err,gate.layout,front,&pack) &&
                                ge::prepare_expert_products(card,4096,1024,all.subspan(prefix),
                                    late,&err,gate.layout,back);
                        }));
                    std::fill_n(buf.data()+source,span,0xa5);
                    check(card.memcpy_h2d(gate.mid(),host+source,span,nullptr,&err));
                    auto verify=[&](unsigned written){
                        check(card.memcpy_d2h(host+source,gate.mid(),span,nullptr,&err));
                        auto* data=buf.data()+source;
                        auto poison=[](const uint8_t* p,unsigned n){
                            return std::all_of(p,p+n,[](uint8_t v){return v==0xa5;});
                        };
                        for(unsigned j=0;j<rows;++j){
                            unsigned row=order.task_row[j],r=plan.row_to_route[row];
                            auto* v=data+row*512;
                            auto* scale=data+unit/4+r*4;
                            if(j<written){
                                check(!std::memcmp(v,mid.data()+r*512,512));
                                check(!std::memcmp(scale,&msc[r],4));
                            }else check(poison(v,512) && poison(scale,4));
                        }
                        check(poison(data+rows*512,128) && poison(data+unit/4+rows*4,128));
                    };
                    check(card.launch_chain_sync(compiled,nullptr,&err));
                    verify(ready);
                    if(down){
                        check(card.launch_chain_sync(first_down,nullptr,&err));
                        verify_down(complete_rows);
                    }
                    check(card.launch_chain_sync(late,nullptr,&err));
                    verify(rows);
                    if(down){
                        check(card.launch_chain_sync(rest_down,nullptr,&err));
                        verify_down(rows);
                    }
                    auto poison_buffers=[&](){
                        // Invalidate all intermediate data before the joined launch.
                        std::fill_n(buf.data()+out,payload+128,0xa5);
                        check(card.memcpy_h2d(base+out,host+out,payload+128,nullptr,&err));
                        std::fill_n(buf.data()+out,2*unit,0xa5);
                        check(card.memcpy_h2d(gate.scratch,host+out,2*unit,nullptr,&err));
                        std::fill_n(buf.data()+source,span,0xa5);
                        check(card.memcpy_h2d(gate.mid(),host+source,span,nullptr,&err));
                    };
                    if(joined)poison_buffers();
                    const auto start=Clock::now();
                    check(card.launch_chain_sync(compiled,nullptr,&err));
                    if(down)check(card.launch_chain_sync(first_down,nullptr,&err));
                    const auto early_us=elapsed(start);
                    check(card.launch_chain_sync(late,nullptr,&err));
                    if(down)check(card.launch_chain_sync(rest_down,nullptr,&err));
                    const auto total_us=elapsed(start);
                    if(step>=3){
                        times[Fit][0].push_back(early_us);
                        joint[Fit].push_back(total_us);
                    }
                    verify(rows);
                    if(down){
                        verify_down(rows);
                        if(joined){
                            for(unsigned pass=0;pass<2;++pass){
                                const bool overlap=pass^((step>>1)&1);
                                poison_buffers();
                                const auto begin=Clock::now();
                                check(card.launch_chain_sync(overlap?fused:serial,nullptr,&err));
                                const auto us=elapsed(begin);
                                if(step>=3)(overlap?times[Fit][1]:serial_us[Fit]).push_back(us);
                                verify(rows);
                                verify_down(rows);
                            }
                            card.free_prepared_chain(serial);
                            card.free_prepared_chain(fused);
                        }
                        card.free_prepared_chain(first_down);
                        card.free_prepared_chain(rest_down);
                    }
                    card.free_prepared_chain(compiled);
                    card.free_prepared_chain(late);
                };
                if(step%2){run.template operator()<true>();run.template operator()<false>();}
                else {run.template operator()<false>();run.template operator()<true>();}
                continue;
            }
            ge::PreparedChain compiled;
            check(gate.prepare(card,ids,upload,compiled,err));
            std::fill_n(buf.data()+source,span,0xa5);
            check(card.memcpy_h2d(gate.mid(),host+source,span,nullptr,&err));
            t=Clock::now();
            check(card.launch_chain_sync(compiled,nullptr,&err));
            if(step>=3)gu_time.push_back(elapsed(t));
            card.free_prepared_chain(compiled);
            check(card.memcpy_d2h(host+source,gate.mid(),span,nullptr,&err));
            check(!std::memcmp(buf.data()+source,mid.data(),mid.size()));
            check(!std::memcmp(buf.data()+source+unit/4,msc.data(),4*rows));
            for(unsigned j=0;j<128;++j)
                check(buf[source+mid.size()+j]==0xa5 && buf[source+unit/4+4*rows+j]==0xa5);
            double sum[2]{};
            for(unsigned side=0;side<2;++side){
                const unsigned k=side?512:4096,n=side?4096:1024;
                const uint64_t w=base+weight+(side?0:2*unit);
                for(unsigned j=0;j<rows;++j){
                    unsigned r=plan.row_to_route[j];
                    check(plan.route_to_row[r]==j);
                    std::memcpy(buf.data()+input+k*j,side?buf.data()+source+k*r:x.data()+k*(r/8),k);
                }
                check(card.memcpy_h2d(base+input,host+input,k*rows,nullptr,&err));
                std::vector<ge::ExpertProduct> ops[2];

                if(!nxk)for(unsigned j=0;j<rows;++j)
                    ops[0].push_back({1,base+input+j*k,w+pitch*ids[plan.row_to_route[j]],base+out+4*j*n});
                for(unsigned j=0;j<plan.count;++j){
                    auto [e,i,m]=plan.groups[j];
                    if(nxk)ops[0].push_back({m,base+input+i*k,w+pitch*e,base+out+4*i*n});
                    ops[1].push_back({m,base+input+i*k,w+pitch*(nxk?e+288:e),base+out+4*i*n});
                }
                const unsigned payload=4*rows*n;
                std::vector<uint8_t> ref(payload);
                for(unsigned pass=0;pass<2;++pass){
                    unsigned arm=pass^(step&1);
                    ge::PreparedChain chain;
                    t=Clock::now();
                    check(ge::prepare_expert_products(card,k,n,ops[arm],chain,&err,arm && nxk?ge::ExpertWeightLayout::NxK:ge::ExpertWeightLayout::KxN));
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
                if(step && last[side]!=ref)++changed;
                last[side]=std::move(ref);
            }
            if(step>=3)for(unsigned a=0;a<2;++a)joint[a].push_back(sum[a]);
        }
        check(f.peek()==EOF);
        if(split){
            if(joined)std::printf(first?"JOIN B=%u fixed_us=%.3f fit_us=%.3f three_us=%.3f/%.3f\n":
                                  "JOIN B=%u fixed_us=%.3f fit_us=%.3f serial_us=%.3f/%.3f\n",
                                  b,median(times[0][1]),median(times[1][1]),
                                  median(serial_us[0]),median(serial_us[1]));
            if(down)std::printf("DOWN B=%u early_rows=%u/%u exact_fp32_per_arm=%u\n",
                                b,eligible[0],eligible[1],67*rows*4096);
            std::printf("BOUNDARY B=%u rows=%u splits=%u/%u early_us=%.3f/%.3f total_us=%.3f/%.3f\n",
                        b,67*rows,crossings[0],crossings[1],median(times[0][0]),median(times[1][0]),
                        median(joint[0]),median(joint[1]));
            std::fflush(stdout);
            continue;
        }
        std::printf("GATE B=%u exact_fp8=%u exact_scales=%u prepared_us=%.3f\n",b,67*rows*512,67*rows,median(gu_time));
        std::printf("REAL B=%u groups=%.3f changed=%u exact=%u plan_us=%.3f gu_us=%.3f/%.3f down_us=%.3f/%.3f joint_us=%.3f/%.3f build_us=%.3f/%.3f\n",
            b,distinct/64.,changed,67*rows*(4096+1024),median(plan_us),
            median(times[0][0]),median(times[0][1]),median(times[1][0]),median(times[1][1]),
            median(joint[0]),median(joint[1]),median(setup[0]),median(setup[1]));
        std::fflush(stdout);
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
