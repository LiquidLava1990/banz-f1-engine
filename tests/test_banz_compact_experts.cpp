#include "banz_compact_experts.hpp"
#include <cstdio>
#include <numeric>
using namespace banz::compact;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d\n", __LINE__); return 1; } } while (0)
int main() {
    static_assert(!selected(1) && !selected(8) && !selected(24) && !selected(64));
    static_assert(selected(16) == enabled && selected(32) == enabled);
    Plan p;
    CHECK(pack({0,8,256}, {}, p) && !p.active);
    CHECK(!pack({64,8,256}, std::vector<int>(512), p));
    CHECK(!pack({1,1,288}, std::vector<int>{288}, p));
    CHECK(!pack({1,1,256}, std::vector<int>{-1}, p));
    for (unsigned e : {256u,288u}) for (unsigned t : {1u,8u,16u,32u}) {
        Layout l{t,8,e};
        std::vector<int> ids(l.slots());
        for (unsigned pattern : {0u,1u,2u,3u}) {
            for (unsigned i=0; i<ids.size(); ++i)
                ids[i] = pattern==0 ? i : pattern==1 ? i%8 : pattern==2 ? 0 : (i*13+i/8*17)%e;
            CHECK(pack(l,ids,p));
            std::vector<unsigned> counts(e);
            for (auto id : ids) ++counts[id];
            unsigned expected=0;
            for (auto n : counts) expected += (n+7)/8;
            CHECK(p.active==expected);
            for (unsigned s=0; s<l.slots(); ++s) {
                CHECK((p.slot_expert[s]>=0)==(s<p.active));
                if (s<p.active) CHECK(p.row_route[8*s]>=0);
            }
            for (unsigned token=0; token<t; ++token) {
                float sum=0, ref=0;
                for (unsigned k=0; k<8; ++k) {
                    auto i=token*8+k;
                    auto row=unsigned(p.route_row[i]);
                    CHECK(row<l.rows() && p.row_route[row]==int(i));
                    CHECK(p.slot_expert[row/8]==ids[i]);
                    float w=(k+1)*0.03125f;
                    sum += w*(p.slot_expert[row/8]+p.row_route[row]/8);
                    ref += w*(ids[i]+int(token));
                }
                CHECK(sum==ref);
            }
        }
    }
    ge::TpcLaunchParams a{};
    a.tensors.resize(11);
    a.srfs={0,2048,32,8,256,256,0,0,0,0,0};
    a.grid_size[0]=2048;
    a.tensors[4].dim_0_size=256;
    a.tensors[5].dim_0_size=a.tensors[6].dim_0_size=a.tensors[8].dim_1_size=a.tensors[9].dim_0_size=2048;
    ge::BlockTpcTensor c{};
    c.tensor_config=ge::kTpcDtInt32; c.dim_0_size=2; c.dim_0_stride=1; c.base_addr_low=64;
    CHECK(!bind_count(a,c,64,1024));
    CHECK(!bind_count(a,c,72,2048));
    auto bad = c;
    bad.base_addr_low = 68;
    CHECK(!bind_count(a,bad,68,2048));
    bad = c;
    bad.tensor_config = ge::kTpcDtFp32;
    CHECK(!bind_count(a,bad,64,2048));
    bad = c;
    bad.dim_0_size = 1;
    CHECK(!bind_count(a,bad,64,2048));
    a.tensors[8].dim_1_size = 2047;
    CHECK(!bind_count(a,c,64,2048));
    a.tensors[8].dim_1_size = 2048;
    a.srfs[9] = 32;
    CHECK(!bind_count(a,c,64,2048));
    a.srfs[9] = 0;
    a.srfs[6]=1;
    CHECK(!bind_count(a,c,64,2048));
    a.srfs[6]=0;
    CHECK(bind_count(a,c,64,2048) && a.srfs[9]==16 && a.tensors[10].base_addr_low==64);
    CHECK(!bind_count(a,c,64,2048));
    std::puts("Compact routing and count binding passed");
}
