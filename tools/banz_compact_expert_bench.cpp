// CPU reference timing only. Shared synthetic weights intentionally isolate routing and math.
#include "banz_compact_experts.hpp"
#include <cblas.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
using namespace banz::compact;

static bool run(unsigned experts, unsigned hidden, unsigned tokens) {
    constexpr int mid=512;
    Layout l{tokens,8,experts};
    std::mt19937 gen(73);
    std::vector<int> ids(l.slots());
    for (unsigned t=0; t<tokens; ++t) {
        unsigned first=gen()%experts;
        for (unsigned k=0; k<8; ++k) ids[t*8+k]=(first+17*k)%experts;
    }
    std::vector<float> gu(hidden*2*mid), down(mid*hidden), input(tokens*hidden);
    for (auto* v : {&gu,&down,&input})
        for (auto& f : *v) f=(int(gen()%101)-50)*0.001f;
    std::vector<float> x(8*hidden), z(8*2*mid), a(8*mid), y(l.rows()*hidden), out(tokens*hidden);
    Plan p;
    auto start=std::chrono::steady_clock::now();
    if (!pack(l,ids,p)) return false;
    for (unsigned s=0; s<p.active; ++s) {
        for (unsigned j=0; j<8; ++j) {
            int route=p.row_route[s*8+j];
            for (unsigned h=0; h<hidden; ++h)
                x[j*hidden+h]=route<0 ? 0.f : input[(route/8)*hidden+h]*(1.f+p.slot_expert[s]*0.001f);
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,8,2*mid,hidden,1,x.data(),hidden,
                    gu.data(),2*mid,0,z.data(),2*mid);
        for (int j=0; j<8; ++j) for (int k=0; k<mid; ++k) {
            auto i=j*2*mid+k;
            a[j*mid+k]=z[i]*z[i+mid]/(1.f+std::exp(-z[i]));
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,8,hidden,mid,1,a.data(),mid,
                    down.data(),hidden,0,y.data()+s*8*hidden,hidden);
    }
    for (unsigned r=0; r<ids.size(); ++r)
        for (unsigned h=0; h<hidden; ++h)
            out[(r/8)*hidden+h]+=y[p.route_row[r]*hidden+h]*float(1+r%8)/36.f;
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    double norm=0;
    for (float value: out) norm+=double(value)*value;
    std::printf("%s B=%u CPU_FP32_ms=%.3f routes=%u active_M8=%u planned_expert_GEMMs=%u "
                "planned_inter_slot_EB=0 planned_terminal_EB=2 per_engine norm=%.9g\n",
                experts==256?"Qwen4":"GLM-5.3 TP4 rank",tokens,ms,l.slots(),p.active,p.active*2,norm);
    return std::isfinite(norm) && norm>0;
}
int main() {
    std::puts("CPU single layer, shared synthetic weights. No device counters or throughput claim.");
    for (unsigned t: {16u,32u}) if (!run(256,2048,t) || !run(288,4096,t)) return 1;
}
