#include "banz/hw_direct_scal.hpp"
#include "banz/native_tpc_launch.hpp"
#include "banz/native_tpc_projection.hpp"
#include "banz/moe_k128_panel.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/fast_ar_shm.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Isolated silicon test. Caller must explicitly select an available test module.
int main(int argc, char** argv) {
    if (argc != 2 || (std::string(argv[1]) != "5" && std::string(argv[1]) != "0")) return 2;
    using namespace ge::native_tpc;
    ge::DirectScalCard card;
    std::string error;
    auto check = [&](bool ok) {
        if (!ok) { std::fprintf(stderr, "Native TPC failure %s\n", error.c_str()); std::exit(3); }
    };
    constexpr unsigned region = 65536, bytes = 200 * region;
    std::vector<uint16_t> data(bytes / 2);
    check(card.open(unsigned(argv[1][0] - '0'), &error));
    auto dev = card.alloc_hbm(bytes, &error);
    check(dev.valid());
    const auto host = card.map_host(data.data(), bytes, &error);
    check(host != 0);
    const auto bf16 = [](float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); };
    const auto x = [](unsigned i) { return float(int(i % 17) - 8); };
    const auto y = [](unsigned i) { return float(1 + i % 5); };
    for (unsigned i = 0; i < 24 * 128; ++i) {
        data[3 * region / 2 + i] = bf16(x(i));
        data[4 * region / 2 + i] = bf16(y(i));
    }
    for (unsigned mode = 0; mode < 3; ++mode) {
        Op steps[] = {mode == 1 ? Op::Multiply : Op::Add, Op::Multiply};
        for (unsigned width : {1u, 8u, 24u}) {
            auto p = compile_bf16(width * 128, {steps, mode == 2 ? 2u : 1u});
            std::memcpy(data.data() + mode * region / 2, p.code.data(), p.code.size() * sizeof(Bundle));
            std::fill(data.begin() + 5 * region / 2, data.end(), 0xdead);
            check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
            ge::ChainOpSpec op{};
            op.tpc.kernel_text_hbm_va = dev.dev_va + mode * region;
            op.tpc.grid_size[0] = p.grid;
            for (unsigned slot : {3u, 4u, 5u})
                op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(dev.dev_va + slot * region,
                                                              ge::kTpcDtBf16, width * 128, 1));
            ge::PreparedChain chain;
            ge::ChainBuildOptions options;
            options.enable_tpc_shadow_preload_fix = true;
            check(card.prepare_chain({op}, chain, options, &error));
            check(card.launch_chain_sync(chain, nullptr, &error));
            check(card.memcpy_d2h(host + 5 * region, dev.dev_va + 5 * region, region, nullptr, &error));
            for (unsigned i = 0; i < region / 2; ++i) {
                float result = mode == 1 ? x(i) * y(i) : x(i) + y(i);
                if (mode == 2) result *= y(i);
                const uint16_t expected = i < width * 128 ? bf16(result) : 0xdead;
                if (data[5 * region / 2 + i] != expected) {
                    std::fprintf(stderr, "Mismatch mode=%u width=%u index=%u got=%x expected=%x\n",
                                 mode, width, i, data[5 * region / 2 + i], expected);
                    return 4;
                }
            }
            card.free_prepared_chain(chain);
            std::printf("PASS mode=%u width=%u elements=%u tail=unchanged\n", mode, width, width * 128);
        }
    }
    // Compare the same rounded expression in two prepared launches versus
    // one generated program. Check every independent destination after timing.
    constexpr unsigned pairs = 128;
    for (unsigned width : {1u, 8u, 24u}) {
        const unsigned stride = width * 256u;
        const unsigned out_offset = 6 * region;
        for (bool fused : {false, true, false}) {
            std::fill(data.begin() + 5 * region / 2, data.end(), 0xdead);
            check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
            std::vector<ge::ChainOpSpec> ops;
            auto append = [&](unsigned kernel, unsigned a, unsigned b, unsigned out) {
                ge::ChainOpSpec op{};
                op.wait_before = ops.empty() ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
                op.tpc.kernel_text_hbm_va = dev.dev_va + kernel * region;
                op.tpc.grid_size[0] = width;
                for (unsigned offset : {a,b,out})
                    op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(dev.dev_va + offset,
                                                                  ge::kTpcDtBf16, width * 128, 1));
                ops.push_back(op);
            };
            for (unsigned i = 0; i < pairs; ++i) {
                const unsigned dst = out_offset + i * stride;
                if (fused) append(2, 3 * region, 4 * region, dst);
                else {
                    append(0, 3 * region, 4 * region, 5 * region);
                    append(1, 5 * region, 4 * region, dst);
                }
            }
            ge::PreparedChain chain;
            ge::ChainBuildOptions options;
            options.enable_tpc_shadow_preload_fix = true;
            options.enable_qman_delta_compaction = true;
            check(card.prepare_chain(ops, chain, options, &error));
            std::array<double,51> samples{};
            for (int j = -5; j < 51; ++j) {
                const auto start = std::chrono::steady_clock::now();
                check(card.launch_chain_sync(chain, nullptr, &error));
                if (j >= 0) samples[j] = std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now() - start).count();
            }
            check(card.memcpy_d2h(host + out_offset, dev.dev_va + out_offset,
                                  bytes - out_offset, nullptr, &error));
            for (unsigned i = 0; i < (bytes - out_offset) / 2; ++i) {
                const unsigned lane = i % (width * 128);
                const auto expected = i < pairs * width * 128 ?
                    bf16((x(lane) + y(lane)) * y(lane)) : 0xdead;
                if (data[out_offset / 2 + i] != expected) return 5;
            }
            std::sort(samples.begin(), samples.end());
            std::printf("FUSION width=%u launches=%zu checked=%u median_us=%.3f p95_us=%.3f\n",
                        width, ops.size(), pairs * width * 128, samples[25], samples[48]);
            card.free_prepared_chain(chain);
        }
    }
    for (bool residual : {false, true})
    for (unsigned ranks : {4u, 8u}) {
        for (unsigned width : {1u, 8u, 24u, 32u, 128u, 256u}) {
            const unsigned count = width * 128;
            auto p = compile_rank_sum(count, ranks, residual);
            const unsigned kernel = residual ? (ranks == 4 ? 16 : 17) : (ranks == 4 ? 0 : 1);
            std::memcpy(data.data() + kernel * region / 2, p.code.data(), p.code.size() * sizeof(Bundle));
            ge::ChainOpSpec op{};
            banz::DeterministicReduceDesc desc{};
            desc.world_size = ranks;
            desc.numel = count;
            desc.dst_hbm_va = dev.dev_va + (3 + ranks) * region;
            const uint16_t* inputs[8]{};
            for (unsigned r = 0; r <= ranks; ++r) {
                const unsigned offset = (3 + r) * region;
                auto* src = data.data() + offset / 2;
                if (r == ranks) { std::fill_n(src, region / 2, 0xdead); break; }
                desc.slot_hbm_vas[r] = dev.dev_va + offset;
                inputs[r] = src;
                for (unsigned i = 0; i < count; ++i) {
                    uint32_t mix = (i + 17u) * 2654435761u + r * 2246822519u;
                    src[i] = uint16_t(((mix >> 16) & 0x807f) | ((111u + mix % 32) << 7));
                }
            }
            std::vector<uint16_t> reference(region / 2, 0xdead);
            ge::FastArShmReducer::sum_bf16_n(inputs, ranks, count, reference.data());
            using Kind = banz::RoceReduceKernelKind;
            auto kind = ranks == 4 ? Kind::NativeRankSum4 : Kind::NativeRankSum8;
            if (residual) {
                kind = ranks == 4 ? Kind::NativeRankSum4Residual : Kind::NativeRankSum8Residual;
                desc.fuse_residual_add = true;
                desc.residual_hbm_va = dev.dev_va + 14 * region;
                auto* extra = data.data() + 14 * region / 2;
                auto widen = [](uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); };
                unsigned different = 0;
                for (unsigned i = 0; i < count; ++i) {
                    extra[i] = bf16(float(int(i % 23) - 11) * 3.125f);
                    float sum = widen(inputs[0][i]);
                    for (unsigned r = 1; r < ranks; ++r) sum += widen(inputs[r][i]);
                    uint32_t bits = std::bit_cast<uint32_t>(sum + widen(extra[i]));
                    uint16_t rounded = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                    different += rounded != reference[i];
                    reference[i] = rounded;
                }
                if (!different) return 11;
            }
            auto rejected = [&](banz::DeterministicReduceDesc bad) {
                ge::TpcLaunchParams ignored{};
                return !banz::build_roce_reduce_tpc_params(kind, dev.dev_va + kernel * region,
                                                           0, bad, ignored, 0, 24, nullptr);
            };
            auto invalid = desc;
            invalid.numel--;
            if (!rejected(invalid)) return 7;
            invalid = desc;
            invalid.dst_hbm_va = desc.slot_hbm_vas[0] + 2;
            if (!rejected(invalid)) return 8;
            invalid = desc;
            invalid.fuse_residual_add = !residual;
            invalid.residual_hbm_va = desc.slot_hbm_vas[0];
            if (!rejected(invalid)) return 9;
            invalid = desc;
            invalid.world_size = ranks == 4 ? 8 : 4;
            if (!rejected(invalid)) return 10;
            if (width == 256) desc.dst_hbm_va = desc.slot_hbm_vas[0];
            check(banz::build_roce_reduce_tpc_params(kind, dev.dev_va + kernel * region, 0,
                                                     desc, op.tpc, 0, 24, &error));
            check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
            ge::PreparedChain chain;
            ge::ChainBuildOptions options;
            options.enable_tpc_shadow_preload_fix = true;
            check(card.prepare_chain({op}, chain, options, &error));
            check(card.launch_chain_sync(chain, nullptr, &error));
            const unsigned offset = unsigned(desc.dst_hbm_va - dev.dev_va);
            check(card.memcpy_d2h(host + offset, dev.dev_va + offset, region, nullptr, &error));
            if (!std::equal(reference.begin(), reference.end(), data.begin() + offset / 2)) {
                std::fprintf(stderr, "Rank sum mismatch ranks=%u count=%u\n", ranks, count);
                return 6;
            }
            std::printf("REDUCE ranks=%u residual=%d count=%u exact %s invalid=4/4\n", ranks, residual, count,
                        width == 256 ? "in-place" : "tail=unchanged");
            card.free_prepared_chain(chain);
        }
    }
    // Exercise overlapping load/arithmetic bundles and a reused coefficient.
    const Step expr[] = {{Op::Add, 7}, {Op::Multiply, 3}, {Op::Add, 2}, {Op::Add, 6},
                         {Op::Add, 5}, {Op::Add, 4}, {Op::Add, 8}, {Op::Add, 1},
                         {Op::Multiply, 3}};
    for (unsigned width : {1u, 8u, 24u, 256u}) {
        const unsigned n = width * 128;
        auto plan = compile_bf16_chain(n, expr);
        constexpr unsigned code_offset = 19 * region;
        std::memcpy(data.data() + code_offset / 2, plan.program.code.data(), plan.program.code.size() * sizeof(Bundle));
        ge::ChainOpSpec op{};
        const unsigned dst = width == 256 ? 1 : 10;
        uint64_t table[9]{};
        for (unsigned slot = 0; slot < 9; ++slot) {
            const unsigned offset = (slot + 1) * region;
            table[slot] = dev.dev_va + offset;
            for (unsigned i = 0; i < region / 2; ++i)
                data[offset / 2 + i] = bf16(slot ? float(slot - 1) : x(i));
        }
        op.tpc = bind_bf16_chain(plan, dev.dev_va + code_offset, table[0], table, dev.dev_va + dst * region);
        std::fill_n(data.begin() + 10 * region / 2, region / 2, 0xdead);
        check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
        ge::PreparedChain chain;
        ge::ChainBuildOptions options;
        options.enable_tpc_shadow_preload_fix = true;
        check(card.prepare_chain({op}, chain, options, &error));
        check(card.launch_chain_sync(chain, nullptr, &error));
        check(card.memcpy_d2h(host + dst * region, dev.dev_va + dst * region, region, nullptr, &error));
        for (unsigned i = 0; i < region / 2; ++i) {
            float v = x(i);
            for (const auto step : expr) {
                float rhs = float(int(step.rhs) - 1);
                v = step.op == Op::Add ? v + rhs : v * rhs;
            }
            if (data[dst * region / 2 + i] != (i < n ? bf16(v) : 0xdead)) {
                std::fprintf(stderr, "Chain mismatch n=%u index=%u got=%x expected=%x\n",
                             n, i, data[dst * region / 2 + i], i < n ? bf16(v) : 0xdead);
                return 11;
            }
        }
        card.free_prepared_chain(chain);
        std::printf("CHAIN elements=%u inputs=9 operations=9 exact %s\n", n, dst == 1 ? "in-place" : "tail=unchanged");
    }
    // The same packed bytes must support matrix products and scalar repair.
    auto* raw = reinterpret_cast<uint8_t*>(data.data());
    constexpr unsigned bo = region, co = 12 * region;
    for (unsigned n : {512u, 1024u, 2048u, 4096u}) {
        ge::MoeK128Panel layout(n);
        std::vector<uint8_t> scratch(layout.bytes());
        auto panel = std::span(raw + bo, layout.bytes());
        for (unsigned k = 0; k < 128; ++k)
            for (unsigned j = 0; j < n; ++j)
                panel[k*n + j] = ((k * 73 + j * 13 + j / 113) % 101 < 47) ? 0x38 : 0xb8;
        layout.pack(panel, scratch);
        for (unsigned m : {1u, 8u, 16u, 32u}) {
            auto desc = ge::synthesize_gaudi2_mme_template(layout.shape(m));
            check(desc.has_value() && ge::validate_gaudi2_mme_desc(*desc, &error));
            std::fill_n(raw, bo, 0);
            for (unsigned i = 0; i < m; ++i) raw[i*128 + (i*37+3)%128] = 0x38;
            std::fill(raw + co, raw + bytes, 0xa5);
            check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
            check(card.launch_mme_sync(*desc, dev.dev_va, dev.dev_va + bo, dev.dev_va + co, nullptr, &error));
            check(card.memcpy_d2h(host + co, dev.dev_va + co, bytes - co, nullptr, &error));
            for (unsigned i = 0; i < m; ++i) {
                for (unsigned j = 0; j < n; ++j) {
                    float value;
                    std::memcpy(&value, raw + co + (i*n+j)*4, 4);
                    const auto col = layout.column(panel, j);
                    if (value != (col[(i*37+3)%128] == 0x38 ? 1.f : -1.f)) {
                        std::fprintf(stderr, "Panel mismatch M=%u N=%u row=%u col=%u got=%g\n", m,n,i,j,value);
                        return 12;
                    }
                }
            }
            if (!std::all_of(raw + co + m*n*4, raw + bytes, [](uint8_t x){return x == 0xa5;})) return 13;
            std::printf("PANEL M=%u K=128 N=%u FP8 transposed to FP32 exact tail=unchanged\n", m,n);
        }
    }
    for (unsigned terms : {1u, 2u, 3u, 4u}) {
        for (unsigned count : {256u, 6144u, 32768u}) {
            auto p = compile_fp8_mac(count, terms);
            std::memcpy(raw, p.code.data(), p.code.size()*sizeof(Bundle));
            ge::ChainOpSpec op{};
            op.tpc.kernel_text_hbm_va = dev.dev_va;
            op.tpc.grid_size[0] = p.grid;
            for (unsigned t = 0; t < terms*2; ++t) {
                const unsigned offset = region*(1+t);
                for (unsigned i = 0; i < count; ++i) {
                    const unsigned h = (i*73 + i/(t+1) + 19*t + i/257) % 101;
                    raw[offset+i] = uint8_t(0x30 + (h%3)*8 + (h<49 ? 128 : 0));
                }
                op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(dev.dev_va+offset, ge::kTpcDtUint8, count, 1));
            }
            op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(dev.dev_va+co, ge::kTpcDtFp32, count, 1));
            std::fill(raw + co, raw + bytes, 0xa5);
            check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
            ge::PreparedChain chain;
            ge::ChainBuildOptions options;
            options.enable_tpc_shadow_preload_fix = true;
            check(card.prepare_chain({op}, chain, options, &error));
            check(card.launch_chain_sync(chain, nullptr, &error));
            check(card.memcpy_d2h(host+co, dev.dev_va+co, bytes-co, nullptr, &error));
            card.free_prepared_chain(chain);
            for (unsigned i = 0; i < count; ++i) {
                auto value = [&](unsigned t) {
                    const uint8_t b = raw[region*(1+t)+i];
                    return (b & 128 ? -0.5f : 0.5f) * float(1u << (((b&127)-48)/8));
                };
                float expected = 0, got;
                for (unsigned j = 0; j < terms; ++j) expected += value(2*j)*value(2*j+1);
                const unsigned pos = (i/256)*256 + (i%4)*64 + (i%256)/4;
                std::memcpy(&got, raw+co+pos*4, 4);
                if (got != expected) {
                    std::fprintf(stderr, "FP8 mismatch terms=%u i=%u got=%g expected=%g\n", terms,i,got,expected);
                    return 14;
                }
            }
            if (!std::all_of(raw+co+count*4, raw+bytes, [](uint8_t x){return x == 0xa5;})) return 15;
            std::printf("MAC terms=%u count=%u FP8 to FP32 exact tail=unchanged\n", terms,count);
        }
    }
    const auto fp8_normal = [](uint8_t b) {
        return std::ldexp(float(8+(b&7)) * (b&128 ? -1.f : 1.f), int((b>>3)&15)-10);
    };
    for (bool mixed : {false, true}) for (unsigned n : {256u, 1024u, 2048u, 6144u}) {
        const auto p = compile_fp8_k128(n);
        const unsigned wo = 2*region, dst = 16*region;
        std::memcpy(raw, p.code.data(), p.code.size()*sizeof(Bundle));
        for (unsigned k = 0; k < 256; ++k)
            raw[region+k] = ((k*53+1)%71 < 36) ? 0x38 : 0xb8;
        for (unsigned j = 0; j < n*128; ++j)
            raw[wo+j] = ((j*73+j/107+11)%97 < 47) ? 0x38 : 0xb8;
        if (mixed) {
            uint32_t state = 147;
            auto sample = [&]() {
                state = state*1664525u + 1013904223u;
                return uint8_t((state>>31)*128 + 8 + (state>>8)%112);
            };
            for (unsigned k = 0; k < 256; ++k) raw[region+k] = sample();
            for (unsigned j = 0; j < n*128; ++j) raw[wo+j] = sample();
        }
        std::fill(raw+dst, raw+bytes, 0xa5);
        check(card.memcpy_h2d(dev.dev_va, host, bytes, nullptr, &error));
        ge::ChainOpSpec op{};
        op.tpc = bind_fp8_k128(n,dev.dev_va,dev.dev_va+region,dev.dev_va+wo,dev.dev_va+dst);
        ge::PreparedChain chain;
        ge::ChainBuildOptions options;
        options.enable_tpc_shadow_preload_fix = true;
        check(card.prepare_chain({op}, chain, options, &error));
        check(card.launch_chain_sync(chain, nullptr, &error));
        check(card.memcpy_d2h(host+dst, dev.dev_va+dst, bytes-dst, nullptr, &error));
        card.free_prepared_chain(chain);
        unsigned different = 0;
        for (unsigned i = 0; i < n; ++i) {
            float sums[2]{}, serial = 0, got;
            for (unsigned k = 0; k < 128; ++k) {
                float product = fp8_normal(raw[region+k])*fp8_normal(raw[wo+k*n+i]);
                sums[k%2] += product;
                serial += product;
            }
            const float expected = sums[0]+sums[1];
            different += serial != expected;
            const unsigned pos = (i/256)*256 + (i%4)*64 + (i%256)/4;
            std::memcpy(&got, raw+dst+pos*4, 4);
            if (got != expected) {
                std::fprintf(stderr,"K128 mismatch n=%u i=%u got=%g expected=%g\n",n,i,got,expected);
                return 16;
            }
        }
        if (!std::all_of(raw+dst+n*4,raw+bytes,[](uint8_t x){return x==0xa5;})) return 17;
        if (mixed && !different) return 18;
        std::printf("K128 n=%u mixed=%d FP8 projection exact serial_diff=%u tail=unchanged\n",n,mixed,different);
    }
    {
        constexpr unsigned n=1024, panels=2, k=128*panels, experts=4;
        constexpr unsigned wo=2*region, dst=22*region, ids=20*region;
        constexpr std::array<uint32_t,8> route{3,0,2,3,1,0,0,2};
        const auto p=compile_routed_fp8_k128(n);
        std::memcpy(raw,p.code.data(),p.code.size()*sizeof(Bundle));
        std::memcpy(raw+ids,route.data(),sizeof(route));
        for (unsigned i=0;i<route.size()*k+128;++i)
            raw[region+i]=((i*23+i/17)%59<25)?0x38:0xb8;
        for (unsigned i=0;i<k*n*experts;++i)
            raw[wo+i]=((i*19+i/101)%83<43)?0x38:0xb8;
        std::fill(raw+dst,raw+bytes,0xa5);
        check(card.memcpy_h2d(dev.dev_va,host,bytes,nullptr,&error));
        ge::ChainOpSpec op{};
        op.tpc=bind_routed_fp8_k128(n,panels,route.size(),experts,dev.dev_va,
            dev.dev_va+region,dev.dev_va+wo,dev.dev_va+dst,dev.dev_va+ids);
        ge::PreparedChain chain;
        ge::ChainBuildOptions opts;
        opts.enable_tpc_shadow_preload_fix=true;
        check(card.prepare_chain({op},chain,opts,&error));
        check(card.launch_chain_sync(chain,nullptr,&error));
        check(card.memcpy_d2h(host+dst,dev.dev_va+dst,bytes-dst,nullptr,&error));
        card.free_prepared_chain(chain);
        for (unsigned r=0;r<route.size();++r) for (unsigned b=0;b<panels;++b) {
            for (unsigned i=0;i<n;++i) {
                float want=0,got;
                for (unsigned j=b*128;j<(b+1)*128;++j)
                    want+=raw[region+r*k+j]==raw[wo+(route[r]*k+j)*n+i]?1.f:-1.f;
                const unsigned pos=(r*panels+b)*n+(i/256)*256+(i%4)*64+(i%256)/4;
                std::memcpy(&got,raw+dst+pos*4,4);
                if (want!=got) {
                    std::fprintf(stderr,"Route mismatch r=%u b=%u i=%u got=%g want=%g\n",r,b,i,got,want);
                    return 19;
                }
            }
        }
        if (!std::all_of(raw+dst+route.size()*panels*n*4,raw+bytes,[](uint8_t x){return x==0xa5;})) return 20;
        std::printf("ROUTED 8 routes 4 experts 2 panels exact tail=unchanged\n");
    }
    // Same input rows, repeated experts and group-specific scales. Check
    // both dot orders and the ordered fused reduction across K.
    for (bool sparse : {true,false})
    for (bool paired : {true,false})
    for (auto layout : {WeightLayout::NFast,WeightLayout::Tile256})
    for (auto schedule : {BroadcastSchedule::Vector,BroadcastSchedule::Load,BroadcastSchedule::Lookahead})
    for (auto order : {DotOrder::EvenOdd,DotOrder::FourWay})
    for (unsigned shift : {0u,3u}) for (unsigned panels : {2u,4u,16u,32u})
    for (unsigned n : {512u,1024u,2048u,4096u})
    for (unsigned tiles=1;tiles<=(n==512 ? 1 : n/256);tiles*=2) {
        if (order==DotOrder::FourWay && schedule!=BroadcastSchedule::Load) continue;
        if (paired && (shift || schedule!=BroadcastSchedule::Load)) continue;
        if (paired && order==DotOrder::EvenOdd && (n!=1024 || (panels!=16 && panels!=2))) continue;
        if (paired && order==DotOrder::FourWay &&
            !((n==1024 && panels==32) || (n==4096 && panels==4))) continue;
        const unsigned lanes=order==DotOrder::FourWay ? 4 : 2;
        // Cover the actual down projections and both packed gate/up shapes.
        const bool down = panels==4 && shift==0 && (n==2048 || n==4096) && lanes==4;
        if (sparse && !(down && n==4096 && (tiles==1 || tiles==16))) continue;
        const bool gate = n==1024 && shift==3 && ((panels==16 && lanes==2) ||
                                                   (panels==32 && lanes==4));
        if (n!=512 && !(down || gate || paired)) continue;
        constexpr unsigned experts=2, wo=3*region, dst=180*region, ids=178*region;
        // GLM TP4 interleaves its two gate/up matrices and down matrix.
        // Keep the CPU oracle compact so a skipped device pitch is observable.
        const bool interleaved = (down && n==4096) || ((gate || paired) && panels==32);
        const ExpertPitch pitch = interleaved ? ExpertPitch{6291456,384} : ExpertPitch{};
        std::array<uint32_t,16> route{1,0,0,1,1,0,0,0,0,1,1,1,0,0,1,0};
        if (sparse) for (unsigned j : {0u,3u,7u,10u,15u}) route[j]=UINT32_MAX;
        const unsigned k=128*panels;
        const RoutedProjection plan(n,panels,shift,schedule,layout,order,tiles,
                                    paired ? RouteGrouping::Pair : RouteGrouping::Single,
                                    sparse ? RouteActivity::SkipNegative : RouteActivity::Dense);
        std::memcpy(raw,plan.code().data(),plan.code().size_bytes());
        std::memcpy(raw+ids,route.data(),paired ? sizeof(route)/2 : sizeof(route));
        std::vector<float> scales(experts*panels*(n/128));
        for (unsigned i=0;i<scales.size();++i) scales[i]=float(i%23+1)/37.f;
        const unsigned ns=panels*(n/128);
        for (unsigned e=0;e<experts;++e)
            std::memcpy(raw+ids+1024+4*e*(interleaved ? pitch.scales : ns),
                        scales.data()+e*ns,ns*sizeof(float));
        uint32_t state=193;
        auto sample = [&]() {
            state=state*1664525u+1013904223u;
            return uint8_t((state>>31)*128+8+(state>>8)%112);
        };
        for (unsigned i=0;i<route.size()*k+128;++i) raw[region+i]=sample();
        std::vector<uint8_t> original(k*n*experts);
        for (auto& weight:original) weight=sample();
        for (unsigned e=0;e<experts;++e)
            plan.pack_expert({original.data()+e*k*n,k*n},
                             {raw+wo+e*(interleaved ? pitch.weights : k*n),k*n});
        std::fill(raw+dst,raw+bytes,0xa5);
        check(card.memcpy_h2d(dev.dev_va,host,bytes,nullptr,&error));
        ge::ChainOpSpec op{};
        op.tpc=plan.bind(route.size(),experts,dev.dev_va,dev.dev_va+region,dev.dev_va+wo,
                         dev.dev_va+dst,dev.dev_va+ids,dev.dev_va+ids+1024,pitch);
        ge::PreparedChain chain;
        ge::ChainBuildOptions opts;
        opts.enable_tpc_shadow_preload_fix=true;
        check(card.prepare_chain({op},chain,opts,&error));
        check(card.launch_chain_sync(chain,nullptr,&error));
        check(card.memcpy_d2h(host+dst,dev.dev_va+dst,bytes-dst,nullptr,&error));
        card.free_prepared_chain(chain);
        unsigned order_differences=0, untouched=0;
        for (unsigned r=0;r<route.size();++r) for (unsigned i=0;i<n;++i) {
            if (route[paired ? r/2 : r]==UINT32_MAX) {
                uint32_t bits;
                std::memcpy(&bits,raw+dst+4*(r*n+i),4);
                if (bits!=0xa5a5a5a5u) return 24;
                ++untouched;
                continue;
            }
            float want=0,alternate=0,got;
            for (unsigned b=0;b<panels;++b) {
                float sums[4]{}, pair[2]{};
                for (unsigned j=b*128;j<(b+1)*128;++j) {
                    const float product=fp8_normal(raw[region+(r>>shift)*k+j])*
                                        fp8_normal(original[(route[paired ? r/2 : r]*k+j)*n+i]);
                    sums[j%4]+=product;
                    pair[j%2]+=product;
                }
                const float four=(sums[0]+sums[1])+(sums[2]+sums[3]);
                const float two=pair[0]+pair[1];
                const float scale=scales[(route[paired ? r/2 : r]*panels+b)*(n/128)+i/128];
                want=std::fma(lanes==4 ? four : two,scale,want);
                alternate=std::fma(lanes==4 ? two : four,scale,alternate);
            }
            order_differences += want!=alternate;
            const unsigned pos=r*n+(i/256)*256+(i%4)*64+(i%256)/4;
            std::memcpy(&got,raw+dst+pos*4,4);
            if (want!=got) {
                std::fprintf(stderr,"Loop mismatch panels=%u r=%u i=%u got=%a expected=%a\n",panels,r,i,got,want);
                return 21;
            }
        }
        if (!std::all_of(raw+dst+route.size()*n*4,raw+bytes,[](uint8_t x){return x==0xa5;})) return 22;
        if (!order_differences) return 23;
        std::printf("LOOP lanes=%u alternate_diff=%u K=%u N=%u panels=%u shift=%u image=%zu tile=%u group=%u pair=%u untouched=%u %zu exact scaled outputs tail=unchanged\n",
                    lanes,order_differences,k,n,panels,shift,plan.code().size_bytes(),
                    unsigned(layout==WeightLayout::Tile256),tiles,unsigned(paired),untouched,route.size()*n-untouched);
    }
    card.unmap_host(host);
    card.free_hbm(dev);
}
