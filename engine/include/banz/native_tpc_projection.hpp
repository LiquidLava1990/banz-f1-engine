#pragma once
#include "banz/native_tpc_launch.hpp"
#include <algorithm>

namespace ge::native_tpc {
// Reduce K panels in registers. The low/high halves of each FP32 bank
// use separate per-128-column scales. The activation scale follows outside.
enum class BroadcastSchedule { Vector, Load, Lookahead };
enum class WeightLayout { NFast, Tile256 };
// Fused gate/up alternates two sums. Standalone GEMV and packed GLM
// require four sums and a pairwise tree before each panel scale.
enum class DotOrder { EvenOdd, FourWay };
// Pair inputs are consecutive rows for the same expert, one ID per pair.
enum class RouteGrouping { Single, Pair };
// A negative expert ID marks an inactive slot in a fixed-size device grid.
enum class RouteActivity { Dense, SkipNegative };
// Distances between expert starts in elements of the corresponding tensor.
// Zero selects a compact tensor. A packed gate/up/down arena uses a wider pitch.
struct ExpertPitch { uint32_t weights=0, scales=0; };
inline Program compile_routed_fp8_sum(uint32_t n, unsigned panels, unsigned route_shift=0,
                                      BroadcastSchedule schedule=BroadcastSchedule::Vector,
                                      WeightLayout layout=WeightLayout::NFast,
                                      DotOrder order=DotOrder::EvenOdd,
                                      unsigned tiles_per_worker=1,
                                      RouteGrouping grouping=RouteGrouping::Single,
                                      RouteActivity activity=RouteActivity::Dense) {
    const bool quad = order == DotOrder::FourWay;
    const bool paired = grouping == RouteGrouping::Pair;
    if (paired && (route_shift || schedule!=BroadcastSchedule::Load))
        throw std::invalid_argument("Paired projections require packed rows and load-slot masks");
    if (quad && schedule != BroadcastSchedule::Load)
        throw std::invalid_argument("Four-way dot requires load-slot masks");
    if (route_shift > 5) throw std::invalid_argument("Unsupported routes per token");
    if (panels != 2 && panels != 4 && panels != 16 && panels != 32)
        throw std::invalid_argument("Unsupported native loop count");
    auto p = compile_routed_fp8_k128(n);
    if (!std::has_single_bit(tiles_per_worker) || tiles_per_worker>16 ||
        p.grid%tiles_per_worker)
        throw std::invalid_argument("Expected equal power-of-two tile groups");
    auto& c = p.code;
    constexpr unsigned loop = 54, body = loop+2;
    const bool early = schedule == BroadcastSchedule::Lookahead;
    const unsigned mac_start = body + (paired ? 42 : quad ? 40 : early ? 25 : 36);
    const bool load_masks = schedule == BroadcastSchedule::Load || early;
    // The last two shuffles issue at 76/77. Start replicating the next
    // group at 80, between the MACs at 78/79 and 82/83.
    const unsigned pair_group=quad ? 80 : 160;
    const unsigned pass_size=4*pair_group+(quad ? 10 : 0);
    constexpr unsigned restart=32;
    const unsigned pair_span=quad ? 2*pass_size+restart : pass_size;
    const unsigned merge = mac_start + (paired ? pair_span : (load_masks ? 127*2+13 : 127*3+14) + 6);
    const unsigned scale = merge + (paired && quad ? 30 : quad ? 20 : paired ? 12 : 8);
    const unsigned finish = scale+(paired ? 14 : 10);
    if (route_shift) {
        // I4 indexes the shared input token. I2 and the expert ID still use the route.
        auto& shift=c[25];
        shift.put(2,6,21); shift.put(8,7,3); shift.put(15,7,127);
        shift.put(22,7,8); shift.put(29,4,2); shift.put(38,7,1);
        shift.put(96,32,0u-route_shift);
        c[29].put(130,8,72);
    }
    const auto base = c;
    c.resize(finish+(paired ? 16 : 12));
    std::fill(c.begin()+36,c.end(),Bundle{});
    // I3 holds the expert. S4 is the output tile, S5 the first scale.
    c[37].put(130,8,67); c[37].put(138,8,131); c[37].put(146,5,4); c[37].put(151,9,16);
    c[38].put(2,6,38); c[38].put(8,7,64); c[38].put(22,7,4);
    c[42].put(2,6,20); c[42].put(8,7,4); c[42].put(15,7,113);
    c[42].put(22,7,5); c[42].put(29,4,2);
    c[39].put(130,8,67); c[39].put(138,8,133); c[39].put(146,5,4); c[39].put(151,9,16);
    c[40].put(45,6,8); c[40].put(51,8,42); c[40].put(67,8,28);
    if (layout == WeightLayout::Tile256) {
        // I3 = {0, k, expert, tile}. One worker streams contiguous 256-byte rows.
        auto& reset=c[42];
        reset.put(130,8,112); reset.put(138,8,131); reset.put(146,5,4); reset.put(151,9,4);
        auto& tile=c[47];
        tile.put(130,8,68); tile.put(138,8,131); tile.put(146,5,4); tile.put(151,9,32);
    }
    auto zero = [&](unsigned pc,unsigned reg) {
        c[pc].put(45,6,8); c[pc].put(51,8,112); c[pc].put(67,8,reg);
    };
    for(unsigned j=0;j<4;++j) zero(44+j,36+j);
    if (paired) for(unsigned j=0;j<4;++j) zero(48+j,32+j);
    // Gaudi 2 hardware LOOP has a delay bundle, S32 counts from zero.
    auto& l=c[loop];
    l.words.fill(0);
    l.put(2,6,34); l.put(15,7,panels); l.put(22,7,65); l.put(29,4,3);
    l.put(38,7,panels); l.put(75,16,finish-loop);
    l.put(128,1,1); l.put(160,2,2);
    // Load one activation panel. I3 advances inside the 128 MACs.
    detail::load(c[body],0,8); c[body].put(130,8,132);
    auto increment = [&](unsigned pc,unsigned idx,unsigned amount) {
        auto& a=c[pc];
        a.put(2,6,2); a.put(8,7,amount==1?113:127); a.put(15,7,64+idx);
        a.put(22,7,64+idx); a.put(29,4,2); a.put(38,7,4);
        if (amount!=1) a.put(96,32,amount);
    };
    if (paired) {
        detail::load(c[body+4],5,9);
        c[body+4].put(130,8,132);
    }
    increment(body+(paired ? 4 : 0),4,128);
    for(unsigned j=0;j<8;++j) zero(body+1+j,j);
    auto& q=c[body+1];
    q.put(130,8,96); q.put(138,8,133); q.put(146,5,4); q.put(151,9,8);
    q.put(173,8,69); q.put(181,8,4); q.put(189,5,4); q.put(194,8,133);
    increment(body+2,5,1);
    for (unsigned i=0;i<2;++i) {
        auto& gen=c[body+2+i];
        gen.put(173,8,133); gen.put(181,8,4); gen.put(189,5,0); gen.put(194,8,160+i);
        auto& mov=c[body+22+i];
        mov.put(45,6,8); mov.put(51,8,70+i); mov.put(67,8,30+i);
    }
    if (!paired) for(unsigned j=0;j<4;++j) {
        c[body+10+j]=base[36+j];
        c[body+16+j]=base[42+j];
    }
    // Scale loads share bundles with activation broadcast.
    for(unsigned j=0;j<2;++j) {
        auto& ld=c[body+10+j];
        ld.put(130,8,160+j); ld.put(138,8,70+j); ld.put(146,5,12);
    }
    auto& sel=c[body+28];
    sel.put(45,6,36); sel.put(51,8,28); sel.put(59,8,127); sel.put(67,8,30);
    sel.put(75,4,3); sel.put(96,32,32); sel.put(224,16,30+256*31);
    if (quad || paired) {
        for (unsigned j=0;j<8;++j) zero(body+30+j,12+j);
    }
    if (paired) {
        // Hold both input rows in V8/V9. Replicate one 32-byte group
        // at a time so all 16 partial and 8 running sums stay resident.
        // Four-way pairs visit K residues 0,1 then 2,3. Save only the
        // first two rounded sums per row group in 2 KiB of local memory.
        // Both inputs use each weight before the next load reuses its bank.
        const auto add=base[56+127*3+14+6];
        if (quad) for(unsigned i=0;i<8;++i) {
            const unsigned first=mac_start+pass_size;
            const unsigned reg=i<4 ? i : i+8;
            auto& sum=c[first+i];
            sum=add;
            sum.put(51,8,reg); sum.put(59,8,reg+4); sum.put(67,8,reg);
            auto& save=c[first+8+i];
            save.put(189,5,7); save.put(173,8,127); save.put(194,8,reg);
            save.put(96,32,256*i);
            zero(first+12+i,i);
            zero(first+20+i,12+i);
            auto& restore=c[merge+i];
            restore=sum;
            restore.put(146,5,14); restore.put(130,8,127); restore.put(138,8,20+i);
            restore.put(96,32,256*i);
            auto& combine=c[merge+14+i];
            combine=add;
            combine.put(51,8,20+i); combine.put(59,8,reg); combine.put(67,8,reg);
        }
        for (unsigned pass=0;pass<(quad ? 2u : 1u);++pass)
        for (unsigned g=0;g<4;++g) {
            const unsigned start=mac_start+pass*(pass_size+restart)+g*pair_group;
            for (unsigned row=0;row<2;++row) {
                auto& dual=c[start+row];
                dual=base[36+g];
                dual.put(51,8,8+row); dual.put(67,8,10+row);
                auto& group=c[start+6+row];
                group=base[42+g];
                group.put(51,8,10+row); group.put(67,8,10+row);
            }
            for (unsigned k=0;k<(quad ? 16u : 32u);++k) {
                const unsigned pc=start+10+4*k, mask=24+k%2;
                constexpr unsigned weights[]{26,27,29,31};
                const unsigned weight=weights[k%4];
                auto& idx=c[pc];
                idx.put(130,8,127); idx.put(138,8,mask); idx.put(146,5,5);
                const unsigned col=quad ? 4*(k/2)+2*pass+k%2 : k;
                idx.put(151,9,64); idx.put(96,32,128+col);
                auto& ld=c[pc+1];
                detail::load(ld,1,weight); ld.put(130,8,131);
                // Last columns of the passes advance 125 -> 2 and 127 -> 128.
                unsigned step=quad && k%2 ? 3 : 1;
                if (quad && g==3 && k==15) step=pass ? 1u : uint32_t(-123);
                increment(pc+1,3,step); ld.put(38,7,8);
                for (unsigned row=0;row<2;++row) {
                    const unsigned broadcast=20+2*row+k%2;
                    auto& sh=c[pc+6+row];
                    sh.put(45,6,44); sh.put(51,8,10+row); sh.put(59,8,mask);
                    sh.put(67,8,broadcast); sh.put(75,4,5);
                    detail::mac_fp8(c[pc+12+row],weight,broadcast,12*row+4*(k%2));
                }
            }
        }
        if (!quad) std::copy_n(base.begin()+56+127*3+14+6,4,c.begin()+merge);
    } else if (load_masks) {
        // Interleave MOV.I8 on the load slot with weight reads. This leaves
        // the vector unit free for one shuffle and one MAC per input.
        for (unsigned k=0;k<128;++k) {
            const unsigned pc=mac_start+2*k;
            // Use V12..19 and V32..35 as a rolling weight buffer. The
            // first read at body+18 overlaps activation replication.
            // Odd mask issue avoids the immediate used by scale select.
            const unsigned mask=8+k%4, broadcast=20+k%4;
            const unsigned slot=k%12;
            // Four-way sums occupy V0..7 and V12..19. V31 is free
            // after scale selection, V30 remains live through the loop.
            constexpr unsigned quad_weights[]{32,33,34,35,29,31};
            const unsigned weight=quad ? quad_weights[k%6] :
                early ? (slot<8 ? 12+slot : 24+slot) : 12+k%8;
            auto& idx=c[pc];
            idx.put(130,8,127); idx.put(138,8,mask); idx.put(146,5,5);
            idx.put(151,9,64); idx.put(96,32,128+k%32);
            // Read-to-use / reuse distances in bundles are 10/12 for
            // four-way sums, 20/24 with lookahead, otherwise 12/16.
            const unsigned issue=quad ? pc+3 : early ? pc-7 : pc+1;
            auto& ld=c[issue];
            detail::load(ld,1,weight); ld.put(130,8,131);
            increment(issue,3,1);
            ld.put(38,7,8);
            auto& sh=c[pc+6];
            sh.put(45,6,44); sh.put(51,8,24+k/32); sh.put(59,8,mask);
            sh.put(67,8,broadcast); sh.put(75,4,5);
            constexpr unsigned accumulators[]{0,4,12,16};
            detail::mac_fp8(c[pc+13],weight,broadcast,accumulators[k%(quad ? 4 : 2)]);
        }
        std::copy_n(base.begin()+56+127*3+14+6,4,c.begin()+merge);
    } else {
        std::copy_n(base.begin()+56,merge+4-mac_start,c.begin()+mac_start);
    }
    for (unsigned j=0;j<4;++j) {
        if (quad && !paired) {
            // The standard merge already computes t0+t1. Add t2+t3
            // independently, then combine both rounded sums.
            auto& pair=c[merge+4+j];
            pair=c[merge+j];
            pair.put(51,8,12+j); pair.put(59,8,16+j); pair.put(67,8,12+j);
            auto& sum=c[merge+12+j];
            sum=c[merge+j];
            sum.put(59,8,12+j);
        }
        auto& fma=c[scale+j];
        fma.put(45,6,0); fma.put(51,8,j); fma.put(59,8,30); fma.put(67,8,36+j);
        if (paired) {
            auto& other=c[merge+4+j];
            if (!quad) other=c[merge+j];
            other.put(51,8,12+j); other.put(59,8,16+j); other.put(67,8,12+j);
            auto& acc=c[scale+4+j];
            acc=fma; acc.put(51,8,12+j); acc.put(67,8,32+j);
        }
    }
    std::copy_n(base.end()-7,7,c.end()-7);
    for(unsigned j=0;j<4;++j) {
        const auto& store=base[base.size()-11+j];
        const unsigned pc=finish+1+j*(paired ? 2 : 1);
        if (paired) {
            // Only the second store increments the shared column coordinate.
            c[pc]=base[base.size()-8];
            c[pc].put(181,8,6); c[pc].put(194,8,32+j);
        }
        c[pc+paired]=store;
        c[pc+paired].put(194,8,36+j);
    }
    if (tiles_per_worker>1) {
        // Run multiple tiles in one hardware box. Adjacent boxes still
        // visit adjacent columns, with one grid-width step between passes.
        p.grid/=tiles_per_worker;
        // Outer LOOP owns S32. The scale index must read the inner S33.
        c[body+1].put(130,8,97);
        const auto single=c;
        constexpr unsigned outer=18, halt_bundles=7;
        c.resize(outer);
        auto repeat=single[loop];
        repeat.put(15,7,tiles_per_worker);
        repeat.put(38,7,tiles_per_worker);
        c.push_back(repeat);
        c.emplace_back();
        c.insert(c.end(),single.begin()+outer,single.end()-halt_bundles);
        const unsigned step=unsigned(c.size());
        c.resize(step+7);
        increment(step,0,p.grid);
        c[step].put(38,7,4); // I0[0] advances, route stays fixed.
        c[outer].put(75,16,unsigned(c.size())-1-outer);
        c.insert(c.end(),single.end()-halt_bundles,single.end());
    }
    if (activity==RouteActivity::SkipNegative) {
        // Test once per box, before entering either tile or panel loop.
        // Skip directly to HALT so no output row or weight is touched.
        constexpr unsigned entry=18, guard_size=28, branch=22;
        c.insert(c.begin()+entry,guard_size,Bundle{});
        auto* guard=c.data()+entry;
        guard[0]=base[20]; // S3 = route
        guard[4]=base[24]; // I5[0] = route
        guard[5]=base[25]; // AD0 = &ids[route]
        guard[12]=base[32]; // S3 = expert
        guard[18].put(2,6,11); guard[18].put(8,7,3); // CMP_LESS.I32 SP1,S3,0
        guard[18].put(15,7,112); guard[18].put(22,7,49); guard[18].put(29,4,2);
        guard[branch].put(2,6,36); guard[branch].put(8,7,127); // JMPR halt,SP1
        guard[branch].put(34,4,1);
        guard[branch].put(96,32,(c.size()-7-entry-branch)*sizeof(Bundle));
    }
    return p;
}

// A compiled image owns the loop bound. Bind panel count and buffer
// extents from the same plan to prevent disagreement with the device.
class RoutedProjection {
    const uint32_t n_, panels_, shift_;
    const bool paired_;
    const WeightLayout layout_;
    const Program program_;
    uint64_t hash_ = 14695981039346656037ULL;
public:
    RoutedProjection(uint32_t n, uint32_t panels, unsigned route_shift=0,
                     BroadcastSchedule schedule=BroadcastSchedule::Vector,
                     WeightLayout layout=WeightLayout::NFast,
                     DotOrder order=DotOrder::EvenOdd, unsigned tiles_per_worker=1,
                     RouteGrouping grouping=RouteGrouping::Single,
                     RouteActivity activity=RouteActivity::Dense)
        : n_(n), panels_(panels), shift_(route_shift), paired_(grouping==RouteGrouping::Pair), layout_(layout),
          program_(compile_routed_fp8_sum(n,panels,route_shift,schedule,layout,order,tiles_per_worker,grouping,activity)) {
        if (n > 0x7fffffff/(128*panels))
            throw std::invalid_argument("FP8 weight panel too large");
        for (auto b : std::as_bytes(std::span(program_.code)))
            hash_ = (hash_ ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
    }
    std::span<const Bundle> code() const { return program_.code; }
    // One expert per call. Source and destination are separate to allow
    // direct packing from a mapped weight file into the upload buffer.
    void pack_expert(std::span<const uint8_t> source, std::span<uint8_t> dest) const {
        const size_t k=128*panels_, bytes=k*n_;
        if (source.size()!=bytes || dest.size()!=bytes ||
            (uintptr_t(source.data())<=uintptr_t(dest.data()) ?
             uintptr_t(dest.data())-uintptr_t(source.data()) :
             uintptr_t(source.data())-uintptr_t(dest.data())) < bytes)
            throw std::invalid_argument("Invalid FP8 expert buffers");
        if (layout_==WeightLayout::NFast) {
            std::copy(source.begin(),source.end(),dest.begin());
            return;
        }
        for (size_t tile=0;tile<n_/256;++tile)
            for (size_t row=0;row<k;++row)
                std::copy_n(source.data()+row*n_+tile*256,256,dest.data()+(tile*k+row)*256);
    }
    TpcLaunchParams bind(uint32_t routes, uint32_t experts, uint64_t text, uint64_t x,
                         uint64_t w, uint64_t dst, uint64_t ids, uint64_t scales,
                         ExpertPitch pitch={}) const {
        const unsigned k = 128*panels_, nb = n_/128;
        const unsigned tokens = routes >> shift_;
        const unsigned groups = paired_ ? routes/2 : routes;
        if ((paired_ && routes%2) || !tokens || (tokens << shift_) != routes || !experts || experts > 0x7fffffff/(k*n_) ||
            routes > (0x7fffffff-128)/k || routes > 0x7fffffff/n_ ||
            text%32 || dst%4 || ids%4 || scales%4)
            throw std::invalid_argument("Invalid FP8 projection launch");
        const uint32_t weight_size=k*n_, scale_size=nb*panels_;
        if (!pitch.weights) pitch.weights=weight_size;
        if (!pitch.scales) pitch.scales=scale_size;
        // The last expert ends at its own payload, without trailing padding.
        const uint64_t weight_span=uint64_t(experts-1)*pitch.weights+weight_size;
        const uint64_t scale_span=uint64_t(experts-1)*pitch.scales+scale_size;
        if (pitch.weights<weight_size || pitch.scales<scale_size ||
            pitch.weights%256 || pitch.weights>0x7fffffffu || pitch.scales>0x7fffffffu ||
            weight_span>0x7fffffffu || scale_span>0x7fffffffu)
            throw std::invalid_argument("Invalid FP8 expert pitch");
        const std::array<uint64_t,6> va{text,x,w,dst,ids,scales};
        const std::array<uint64_t,6> size{code().size_bytes(),uint64_t(k)*tokens+128,
            weight_span,4ULL*n_*routes,4ULL*groups,4ULL*scale_span};
        for (unsigned i=0;i<va.size();++i) {
            if (!va[i] || va[i]>UINT64_MAX-size[i])
                throw std::invalid_argument("Invalid FP8 projection address");
            for (unsigned j=0;j<i;++j)
                if (va[i]<va[j]+size[j] && va[j]<va[i]+size[i])
                    throw std::invalid_argument("Overlapping FP8 projection buffers");
        }
        TpcLaunchParams launch;
        launch.kernel_text_hbm_va=text;
        launch.code_hash=hash_;
        launch.grid_size[0]=program_.grid;
        launch.grid_size[2]=groups;
        auto tensor3 = [](uint64_t addr,TpcTensorDataType type,unsigned a,unsigned b,unsigned count) {
            auto t=make_tpc_tensor_2d(addr,type,a,b);
            t.tensor_config=(t.tensor_config&~(7u<<16))|(2u<<16);
            t.dim_2_size=count;
            t.dim_2_stride=a*b;
            return t;
        };
        auto input=make_tpc_tensor_2d(x,kTpcDtUint8,k+128,paired_ ? groups : tokens);
        input.dim_1_stride=paired_ ? 2*k : k;
        auto weight=tensor3(w,kTpcDtUint8,n_,k,experts);
        if (layout_==WeightLayout::Tile256) {
            weight.tensor_config=(weight.tensor_config&~(7u<<16))|(3u<<16);
            weight.dim_0_size=256;
            weight.dim_1_stride=256;
            weight.dim_3_size=n_/256;
            weight.dim_3_stride=256*k;
        }
        weight.dim_2_stride=pitch.weights;
        auto scale=tensor3(scales,kTpcDtFp32,nb,panels_,experts);
        scale.dim_2_stride=pitch.scales;
        auto output=tensor3(dst,kTpcDtFp32,n_,1,groups);
        if (paired_) output.dim_2_stride=2*n_;
        launch.tensors={input,weight,output,make_tpc_tensor_2d(ids,kTpcDtInt32,groups,1),scale};
        if (paired_) {
            auto second=make_tpc_tensor_2d(x+k,kTpcDtUint8,k+128,groups);
            second.dim_1_stride=2*k;
            auto result=tensor3(dst+4ULL*n_,kTpcDtFp32,n_,1,groups);
            result.dim_2_stride=2*n_;
            launch.tensors.push_back(second);
            launch.tensors.push_back(result);
        }
        return launch;
    }
};
} // namespace ge::native_tpc
