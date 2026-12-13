#include "banz/native_queue.hpp"
#include "banz/fold_int4_kv.hpp"
#include "banz/native_tpc_launch.hpp"
#include "banz/native_tpc_projection.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include <cstdio>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #condition); return 1; \
} } while (false)

int main() {
    using namespace ge::native_tpc;
    {
        const std::array<uint32_t,4> valid{0,8,511,1023};
        const uint32_t pos[]{0,7,511,1023};
        CHECK(ge::can_append_kv_batch(4,1024,4,valid,pos,0,false,0));
        CHECK(ge::can_append_kv_batch(4,1024,4,valid,nullptr,0,false,0));
        CHECK(!ge::can_append_kv_batch(4,1024,4,valid,nullptr,1,false,0));
        CHECK(!ge::can_append_kv_batch(4,1024,3,valid,pos,0,false,0));
        CHECK(!ge::can_append_kv_batch(4,1024,4,valid,pos,0,true,0));
        CHECK(!ge::can_append_kv_batch(4,1024,4,valid,pos,0,false,2));
        CHECK(!ge::can_append_kv_batch(4,1023,4,valid,pos,0,false,0));
        CHECK(!ge::can_append_kv_batch(4,1u<<29,4,valid,pos,0,false,0));
        CHECK(!ge::can_append_kv_batch(5,1024,5,valid,pos,0,false,0));
    }
    for (unsigned width : {256u,512u,1024u}) {
        for (unsigned slots : {2u,3u,8u,16u,32u}) {
            const auto f = ge::fold_int4_kv(256,512,768,slots,512,8192,width);
            CHECK(f && f->tiles==2*width && f->box%64==0 && f->box>0);
            CHECK(f->packed.dim_1_size==slots && f->packed.dim_1_stride==4096*width);
            CHECK(f->scales.dim_0_size==2*width && f->scales.dim_1_stride==32*width);
            CHECK(f->output.dim_0_size==512*width && f->output.dim_1_stride==8192*width);
        }
    }
    CHECK(!ge::fold_int4_kv(256,512,0,8,512,8192,512));
    CHECK(!ge::fold_int4_kv(256,512,768,33,512,8192,512));
    CHECK(!ge::fold_int4_kv(256,512,768,8,512,512,512));
    CHECK(!ge::fold_int4_kv(256,512,768,8,511,8192,512));
    CHECK(!ge::fold_int4_kv(256,512,768,8,512,8193,512));
    CHECK(!ge::fold_int4_kv(256,512,768,8,512,1u<<28,512));
    {
        const RoutedProjection plan(1024,16);
        const RoutedProjection quad(1024,16,0,BroadcastSchedule::Load,
                                    WeightLayout::NFast,DotOrder::FourWay);
        const RoutedProjection pair(1024,16,0,BroadcastSchedule::Load);
        const RoutedProjection down(4096,4,0,BroadcastSchedule::Load,
                                    WeightLayout::NFast,DotOrder::FourWay);
        auto strided = [&](ExpertPitch pitch) {
            return down.bind(256,288,0x10000,0x20000,0x1000000,0x80000000,
                             0x50000,0x81000000,pitch);
        };
        const auto glm=strided({6291456,384});
        const RoutedProjection twins(1024,16,0,BroadcastSchedule::Load,
            WeightLayout::NFast,DotOrder::EvenOdd,4,RouteGrouping::Pair);
        auto pair_launch=[&](unsigned rows) {
            return twins.bind(rows,256,0x10000,0x20000,0x1000000,0x30000000,0x40000000,0x30100000);
        };
        const auto paired=pair_launch(128);
        const RoutedProjection glm_pair(4096,4,0,BroadcastSchedule::Load,
            WeightLayout::NFast,DotOrder::FourWay,16,RouteGrouping::Pair);
        const auto paired_down=glm_pair.bind(128,288,0x10000,0x20000,0x1000000,
            0x80000000,0x50000,0x81000000,{6291456,384});
        CHECK(paired_down.grid_size[0]==1 && paired_down.grid_size[2]==64);
        CHECK(paired_down.tensors[5].dim_1_stride==1024 && glm_pair.code().size_bytes()<65536);
        // Verify the emitted panel, independent of whether the numerical
        // oracle could also pass with duplicate weight reads.
        std::array<unsigned,40> pending{};
        std::array<bool,128> visited{};
        unsigned column=0, reads=0, macs=0;
        for (const auto& bundle : glm_pair.code()) {
            const auto& w=bundle.words;
            const unsigned load=(w[4]>>18)&31, slot=(w[4]>>23)&511;
            if (load==17 && slot==1) {
                const unsigned reg=(w[4]>>10)&255;
                CHECK(reg<pending.size() && !pending[reg]);
                CHECK(column<128 && !visited[column]);
                visited[column]=true;
                pending[reg]=2;
                ++reads;
                // ADD.I32 I3 with either inline 1 or a full immediate.
                CHECK(((w[0]>>2)&63)==2 && ((w[0]>>22)&127)==67);
                column+=((w[0]>>8)&127)==113 ? 1u : w[3];
            }
            if (((w[1]>>13)&63)==0 && ((w[2]>>11)&15)==13) {
                const unsigned reg=(w[1]>>19)&255;
                CHECK(reg<pending.size() && pending[reg]);
                --pending[reg];
                ++macs;
            }
        }
        CHECK(reads==128 && macs==256 && column==128);
        CHECK(paired.grid_size[0]==1 && paired.grid_size[2]==64 && paired.tensors.size()==7);
        CHECK(paired.tensors[3].dim_0_size==64 && paired.tensors[5].dim_1_stride==4096);
        CHECK(paired.tensors[2].dim_2_stride==2048 && paired.tensors[6].dim_2_stride==2048);
        try { (void)pair_launch(127); return 1; }
        catch (const std::invalid_argument&) {}
        try { (void)RoutedProjection(1024,16,3,BroadcastSchedule::Load,
            WeightLayout::NFast,DotOrder::EvenOdd,4,RouteGrouping::Pair); return 1; }
        catch (const std::invalid_argument&) {}
        for (unsigned tiles : {1u,2u,4u,8u,16u}) {
            const RoutedProjection grouped_down(4096,4,0,BroadcastSchedule::Load,
                                                WeightLayout::NFast,DotOrder::FourWay,tiles);
            const auto launch=grouped_down.bind(256,288,0x10000,0x20000,0x1000000,
                0x80000000,0x50000,0x81000000,{6291456,384});
            CHECK(launch.grid_size[0]*tiles==16 && launch.grid_size[2]==256);
            CHECK((launch.code_hash==glm.code_hash)==(tiles==1));
            CHECK(grouped_down.code().size_bytes()<=down.code().size_bytes()+320);
        }
        for (unsigned tiles : {0u,3u,8u,32u}) {
            try { (void)RoutedProjection(1024,16,3,BroadcastSchedule::Load,
                WeightLayout::NFast,DotOrder::EvenOdd,tiles); return 1; }
            catch (const std::invalid_argument&) {}
        }
        CHECK(glm.tensors[1].dim_2_stride==6291456 && glm.tensors[4].dim_2_stride==384);
        for (ExpertPitch pitch : {ExpertPitch{1,384},ExpertPitch{6291456,127},
                                  ExpertPitch{6291457,384},ExpertPitch{8388608,384},
                                  ExpertPitch{6291456,UINT32_MAX}}) {
            try { (void)strided(pitch); return 1; }
            catch (const std::invalid_argument&) {}
        }
        CHECK(quad.code().size_bytes()>pair.code().size_bytes() && quad.code().size_bytes()<=32768);
        try {
            (void)RoutedProjection(1024,16,0,BroadcastSchedule::Lookahead,
                                   WeightLayout::NFast,DotOrder::FourWay);
            return 1;
        } catch (const std::invalid_argument&) {}
        auto bind = [&](uint64_t dst, uint64_t scales) {
            return plan.bind(256,256,0x10000,0x20000,0x1000000,dst,0x40000000,scales);
        };
        const auto p=bind(0x30000000,0x30100000);
        CHECK(p.grid_size[0]==4 && p.grid_size[1]==1 && p.grid_size[2]==256);
        CHECK(p.tensors.size()==5 && p.tensors[2].dim_2_stride==1024);
        CHECK(p.tensors[4].dim_2_stride==128 && plan.code().size_bytes()<=32768);
        for (uint64_t scale : std::array<uint64_t,5>{0,0x300ffffc,0x40000004,0x10000,UINT64_MAX-3}) {
            try { (void)bind(0x30000000,scale); return 1; }
            catch (const std::invalid_argument&) {}
        }
        const RoutedProjection shared(1024,16,3);
        auto grouped = [&](unsigned routes) {
            return shared.bind(routes,256,0x10000,0x20000,0x1000000,0x30000000,0x40000000,0x30100000);
        };
        const auto g=grouped(256);
        const RoutedProjection tiled(1024,16,3,BroadcastSchedule::Load,WeightLayout::Tile256);
        const auto t=tiled.bind(256,256,0x10000,0x20000,0x1000000,0x30000000,0x40000000,0x30100000);
        CHECK(t.tensors[1].dim_1_stride==256 && t.tensors[1].dim_2_stride==2048*1024);
        CHECK(t.tensors[1].dim_3_stride==2048*256 && t.tensors[1].dim_3_size==4);
        std::vector<uint8_t> weights(2048*1024+1);
        try { tiled.pack_expert({weights.data(),2048*1024},{weights.data()+1,2048*1024}); return 1; }
        catch (const std::invalid_argument&) {}
        CHECK(g.tensors[0].dim_1_size==32 && g.tensors[0].dim_1_stride==2048);
        CHECK(g.grid_size[2]==256 && g.code_hash!=p.code_hash);
        for (unsigned count : {0u,1u,7u,9u,255u}) {
            try { (void)grouped(count); return 1; }
            catch (const std::invalid_argument&) {}
        }
        try { (void)RoutedProjection(1024,16,6); return 1; }
        catch (const std::invalid_argument&) {}
        for (unsigned count : {0u,1u,15u,17u,33u,UINT32_MAX}) {
            try { (void)RoutedProjection(1024,count); return 1; }
            catch (const std::invalid_argument&) {}
        }
    }
    {
        auto bind = [](uint32_t n, uint64_t input, uint64_t output) {
            return bind_fp8_k128(n,0x10000,input,0x40000,output);
        };
        const auto launch = bind(6144,0x20000,0x100000);
        CHECK(launch.grid_size[0] == 24 && launch.tensors.size() == 3);
        CHECK(launch.code_hash && launch.code_hash == bind(256,0x20000,0x100000).code_hash);
        auto panels = [](uint32_t count, uint64_t dst) {
            return bind_fp8_k128(1024,0x10000,0x20000,0x40000,dst,count);
        };
        const auto full = panels(16,0x240000);
        CHECK(full.grid_size[0] == 4 && full.grid_size[1] == 16);
        CHECK(full.code_hash == launch.code_hash);
        auto routed = [](uint32_t routes, uint32_t experts, uint64_t ids) {
            return bind_routed_fp8_k128(1024,16,routes,experts,0x10000,0x20000,
                                        0x1000000,0x30000000,ids);
        };
        const auto batch = routed(256,256,0x40000000);
        CHECK(batch.grid_size[2] == 256 && batch.tensors.size() == 4);
        CHECK(batch.code_hash && batch.code_hash != full.code_hash);
        CHECK(batch.tensors[0].dim_1_stride == 2048 && batch.tensors[0].dim_0_size == 2176);
        CHECK(batch.tensors[1].dim_2_stride == 2097152 && batch.tensors[2].dim_2_stride == 16384);
        for (uint64_t ids : std::array<uint64_t,5>{0,0x30000000,0x30000001,0x20000000,UINT64_MAX-3}) {
            try { (void)routed(256,256,ids); return 1; }
            catch (const std::invalid_argument&) {}
        }
        for (auto bad : {0u,UINT32_MAX}) {
            try { (void)routed(bad,256,0x40000000); return 1; }
            catch (const std::invalid_argument&) {}
            try { (void)routed(256,bad,0x40000000); return 1; }
            catch (const std::invalid_argument&) {}
        }
        for (auto count : {0u,16384u,UINT32_MAX}) {
            try { (void)panels(count,0x240000); return 1; }
            catch (const std::invalid_argument&) {}
        }
        try { (void)panels(16,0x23fffc); return 1; }
        catch (const std::invalid_argument&) {}
        for (uint64_t input : std::array<uint64_t,5>{0,0x10020,0x3ff80,0x100004,UINT64_MAX-200}) {
            try { (void)bind(6144,input,0x100000); return 1; }
            catch (const std::invalid_argument&) {}
        }
        for (uint32_t n : {0u,128u,257u,0x80000000u}) {
            try { (void)compile_fp8_k128(n); return 1; }
            catch (const std::invalid_argument&) {}
        }
    }
    for (unsigned terms : {1u, 2u, 3u, 4u}) {
        const auto p = compile_fp8_mac(6144, terms);
        CHECK(p.grid == 24 && p.code.size() == 44 + (terms-1)*8);
        if (terms == 1) {
            uint64_t digest = 14695981039346656037ULL;
            for (auto byte : std::as_bytes(std::span(p.code)))
                digest = (digest ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
            CHECK(digest == 0xa57c2d52aa2e9dacULL);
        }
    }
    for (unsigned n : {0u, 128u, 256u, 257u, 0x80000000u}) {
        for (unsigned terms : {0u, 1u, 5u}) {
            bool rejected = false;
            try { (void)compile_fp8_mac(n, terms); }
            catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected == (n != 256 || terms != 1));
        }
    }
    for (unsigned ranks : {4u, 8u}) {
        banz::DeterministicReduceDesc d{};
        d.world_size = ranks;
        d.local_rank = ranks - 1;
        d.numel = 32768;
        for (unsigned r = 0; r < ranks; ++r) d.slot_hbm_vas[r] = 65536u * (r + 1);
        d.dst_hbm_va = d.slot_hbm_vas[d.local_rank];
        ge::TpcLaunchParams launch;
        auto kind = ranks == 4 ? banz::RoceReduceKernelKind::NativeRankSum4
                                     : banz::RoceReduceKernelKind::NativeRankSum8;
        auto build = [&] {
            return banz::build_roce_reduce_tpc_params(kind, 0x100000, 123, d, launch, 0, 24, nullptr);
        };
        CHECK(build());
        CHECK(launch.grid_size[0] == 256 && launch.box_size[0] == 1);
        CHECK(launch.tensors.size() == ranks + 1 && launch.srfs.empty() && launch.code_hash == 123);
        d.dst_hbm_va += 2;
        CHECK(!build());
        d.dst_hbm_va = 65536u * (ranks + 1);
        CHECK(build());
        d.slot_hbm_vas[ranks - 1] = 0;
        CHECK(!build());
        d.slot_hbm_vas[ranks - 1] = 65536u * ranks;
        d.numel = 129;
        CHECK(!build());
        d.numel = 128;
        d.fuse_residual_add = true;
        d.residual_hbm_va = 0x200000;
        CHECK(!build());
        kind = ranks == 4 ? banz::RoceReduceKernelKind::NativeRankSum4Residual
                          : banz::RoceReduceKernelKind::NativeRankSum8Residual;
        CHECK(build() && launch.tensors.size() == ranks + 2);
        d.residual_hbm_va = 0;
        CHECK(!build());
        d.residual_hbm_va = d.dst_hbm_va + 2;
        CHECK(!build());
        d.residual_hbm_va = d.dst_hbm_va;
        CHECK(build());
        d.fuse_residual_add = false;
        CHECK(!build());
    }
    // Full uncompressed Gaudi 2 .text from the independent C reference builds.
    constexpr uint64_t expected[] = {0x51f5fb7160b243a5ULL, 0x38d50d952e2fe885ULL, 0x190816fba5c5551aULL};
    for (unsigned i = 0; i < 3; ++i) {
        Op ops[] = {i == 1 ? Op::Multiply : Op::Add, Op::Multiply};
        auto p = compile_bf16(3072, {ops, i == 2 ? 2u : 1u});
        CHECK(p.grid == 24);
        uint64_t digest = 14695981039346656037ULL;
        for (auto byte : std::as_bytes(std::span(p.code)))
            digest = (digest ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
        CHECK(digest == expected[i]);
    }
    const auto tp4 = compile_rank_sum(4096, 4);
    const Step fused[] = {{Op::Add, 41}, {Op::Multiply, 41}};
    auto chain = compile_bf16_chain(3072, fused);
    CHECK(chain.rhs_ids.size() == 1 && chain.rhs_ids[0] == 41);
    uint64_t chain_hash = 14695981039346656037ULL;
    for (auto byte : std::as_bytes(std::span(chain.program.code)))
        chain_hash = (chain_hash ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
    CHECK(chain_hash == expected[2]);
    // A dependent add at +4 or +5 after multiply read a stale operand on Gaudi 2.
    const Step mixed[] = {{Op::Add, 2}, {Op::Multiply, 4}, {Op::Add, 3}};
    auto dependent = compile_bf16_chain(128, mixed);
    auto opcode = [&](unsigned pc) { return (dependent.program.code.at(pc).words[1] >> 13) & 63u; };
    CHECK(dependent.program.code.size() == 51);
    CHECK(opcode(32) == 2 && opcode(36) == 1 && opcode(40) == 63 &&
          opcode(41) == 63 && opcode(42) == 2);
    uint64_t table[42]{};
    table[41] = 0x20000;
    auto bind = [&](uint64_t out) {
        return bind_bf16_chain(chain, 0x40000, 0x10000, table, out);
    };
    CHECK(bind(0x10000).code_hash == expected[2] && bind(0x30000).tensors.size() == 3);
    for (uint64_t out : {0ULL, 0x10002ULL, 0x1fffeULL, 0x40000ULL, ~1ULL}) {
        try { (void)bind(out); return 1; }
        catch (const std::invalid_argument&) {}
    }
    table[41] = 0;
    try { (void)bind(0x30000); return 1; }
    catch (const std::invalid_argument&) {}
    Step many[9]{};
    for (unsigned i = 0; i < 9; ++i) many[i] = {Op::Add, 9 - i};
    CHECK(compile_bf16_chain(128, {many, 8}).rhs_ids.back() == 2);
    try { (void)compile_bf16_chain(128, many); return 1; }
    catch (const std::invalid_argument&) {}
    try { (void)compile_bf16_chain(128, {}); return 1; }
    catch (const std::invalid_argument&) {}
    for (uint32_t start : {0u, 0xfffffffcu, 0xfffffff8u})
        for (uint32_t used = 0; used <= 16; used += 4)
            for (uint32_t len = 0; len <= 20; len += 4)
                CHECK(ge::native_ring_fits(start + used, start, 16, 4, len) ==
                      (len != 0 && used + len <= 12));
    uint64_t hash = 14695981039346656037ULL;
    for (auto byte : std::as_bytes(std::span(tp4.code)))
        hash = (hash ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
    CHECK(hash == 0xcb2a905c1206d3cfULL && tp4.grid == 32);
    try { (void)compile_rank_sum(4096, 3); return 1; }
    catch (const std::invalid_argument&) {}
    for (unsigned count : {0u, 127u, 129u, 0x80000000u}) {
        const Op add[] = {Op::Add};
        try { (void)compile_bf16(count, add); return 1; }
        catch (const std::invalid_argument&) {}
    }
    uint8_t ring[16]{}, packet[] = {1,2,3,4,5,6,7,8};
    uint32_t pi = 0xfffffffcu;
    unsigned calls = 0;
    auto publish = [&](uint32_t next) { ++calls; return next == 4 && ring[15] == 4 && ring[0] == 5 ? 0 : 1; };
    CHECK(ge::submit_native_ring(ring,16,0,pi,packet,8,publish) != 0);
    CHECK(ge::submit_native_ring(ring,16,4,pi,packet,16,publish) != 0);
    CHECK(calls == 0);
    CHECK(ge::submit_native_ring(ring,16,4,pi,packet,8,publish) == 0);
    CHECK(pi == 4 && calls == 1);
    CHECK(ge::submit_native_ring(ring,16,4,pi,packet,8,publish) != 0 && pi == 4);
    {
        uint64_t credits = 11;
        pi = 0xfffffffcu;
        calls = 0;
        auto send = [&](unsigned n, int result) {
            return ge::submit_native_pair(ring,16,4,pi,credits,packet,4,packet+4,n,
                [&](uint32_t next) {
                    ++calls;
                    return next == 4 && ring[15]==4 && ring[0]==5 && ring[3]==8 ? result : -2;
                });
        };
        CHECK(send(3,0)!=0 && send(12,0)!=0 && calls==0);
        CHECK(send(4,7)==7 && pi==0xfffffffcu && credits==11 && calls==1);
        CHECK(send(4,0)==0 && pi==4 && credits==13 && calls==2);
        credits=UINT64_MAX-1;
        CHECK(send(4,0)!=0 && calls==2 && pi==4);
    }
    uint64_t mapped = 1, value = 0, scheduler = 1;
    auto read = [&](uint64_t& v) { v = scheduler; ++calls; return true; };
    ge::NativeCompletion c{&mapped};
    CHECK(c.poll(1, 1, value, read) && c.checks == 1);
    mapped = scheduler = 2;
    CHECK(c.poll(2, 2, value, read) && c.checks == 2);
    calls = 0;
    mapped = 3;
    CHECK(c.poll(3, 3, value, read) && value == 3 && calls == 0 && c.hits == 1);
    mapped = 5;
    scheduler = 3;
    CHECK(c.poll(4, 4, value, read) && value == 3 && calls == 1 && !c.counter);
    mapped = 1;
    scheduler = 0;
    c = ge::NativeCompletion{&mapped};
    CHECK(c.poll(1, 1, value, read) && !c.counter && value == 0);
    uint64_t completed = 0;
    auto wait = [&](uint64_t target, uint64_t submitted) {
        return ge::wait_native_compute(c, target, submitted, completed,
            std::chrono::steady_clock::now(), read, [] {});
    };
    CHECK(wait(1, 1) == ge::WaitResult::Fallback);
    c = ge::NativeCompletion{&mapped};
    scheduler = 1;
    CHECK(wait(1, 1) == ge::WaitResult::Complete && completed == 1);
    scheduler = mapped = 4;
    CHECK(wait(3, 4) == ge::WaitResult::Complete && completed == 4);
    calls = 0;
    mapped = 5;
    CHECK(wait(5, 5) == ge::WaitResult::Complete && calls == 0);
    CHECK(wait(7, 6) == ge::WaitResult::Failed);
    scheduler = 6;
    CHECK(wait(6, 6) == ge::WaitResult::Complete && !c.counter && completed == 6);
    c = ge::NativeCompletion{&mapped};
    scheduler = mapped = 9;
    CHECK(wait(7, 7) == ge::WaitResult::Failed && completed == 6);
}
