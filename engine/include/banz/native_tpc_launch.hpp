#pragma once
#include "banz/hw_direct_scal.hpp"
#include "banz/native_tpc.hpp"

namespace ge::native_tpc {
// Each panel consumes 128 bytes of a 256-byte load. Reserve 128 bytes
// of padding after the last panel, independent of the panel count.
inline TpcLaunchParams bind_fp8_k128(uint32_t n, uint64_t code_va, uint64_t x,
                                     uint64_t weights, uint64_t partials, uint32_t panels = 1) {
    // The instruction stream is width-independent. Only the grid and
    // tensor descriptors change between panels.
    static const auto image = compile_fp8_k128(256);
    if (!n || n % 256 || !panels || panels > 0x7fffffff/128-1 ||
        n > 0x7fffffff/(128*panels) || code_va % 32 || partials % 4)
        throw std::invalid_argument("Invalid native FP8 panel launch");
    const std::array<uint64_t,4> va{code_va,x,weights,partials};
    const uint32_t k = panels*128;
    const std::array<uint64_t,4> len{image.code.size()*sizeof(Bundle),k+128,1ULL*k*n,4ULL*n*panels};
    for (unsigned i = 0; i < va.size(); ++i) {
        if (!va[i] || va[i] > UINT64_MAX-len[i])
            throw std::invalid_argument("Invalid native FP8 address");
        for (unsigned j = 0; j < i; ++j)
            if (va[i] < va[j]+len[j] && va[j] < va[i]+len[i])
                throw std::invalid_argument("Overlapping native FP8 buffers");
    }
    static const uint64_t hash = [] {
        uint64_t h = 14695981039346656037ULL;
        for (auto b : std::as_bytes(std::span(image.code)))
            h = (h ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
        return h;
    }();
    TpcLaunchParams launch;
    launch.kernel_text_hbm_va = code_va;
    launch.grid_size[0] = n/256;
    launch.grid_size[1] = panels;
    launch.code_hash = hash;
    launch.tensors = {make_tpc_tensor_2d(x,kTpcDtUint8,k+128,1),
                      make_tpc_tensor_2d(weights,kTpcDtUint8,n,k),
                      make_tpc_tensor_2d(partials,kTpcDtFp32,n,panels)};
    return launch;
}

inline TpcLaunchParams bind_routed_fp8_k128(uint32_t n, uint32_t panels,
                                            uint32_t routes, uint32_t experts,
                                            uint64_t code, uint64_t x, uint64_t w,
                                            uint64_t dst, uint64_t ids) {
    auto launch = bind_fp8_k128(n,code,x,w,dst,panels);
    const uint32_t k = panels*128;
    if (!routes || !experts || ids%4 || experts > 0x7fffffff/(k*n) ||
        routes > 0x7fffffff/(panels*n))
        throw std::invalid_argument("Invalid native FP8 routes");
    static const auto image = compile_routed_fp8_k128(256);
    const std::array<uint64_t,5> va{code,x,w,dst,ids};
    const std::array<uint64_t,5> len{image.code.size()*sizeof(Bundle),uint64_t(k)*routes+128,
        uint64_t(k)*n*experts,4ULL*n*panels*routes,4ULL*routes};
    for (unsigned i = 0; i < va.size(); ++i) {
        if (!va[i] || va[i] > UINT64_MAX-len[i])
            throw std::invalid_argument("Invalid native route address");
        for (unsigned j = 0; j < i; ++j)
            if (va[i] < va[j]+len[j] && va[j] < va[i]+len[i])
                throw std::invalid_argument("Overlapping native route buffers");
    }
    static const auto hash = [] {
        uint64_t h = 14695981039346656037ULL;
        for (auto b : std::as_bytes(std::span(image.code)))
            h = (h ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
        return h;
    }();
    launch.code_hash = hash;
    launch.grid_size[2] = routes;
    auto& t = launch.tensors;
    t[0].tensor_config |= 1u<<16;
    for (unsigned i : {1u,2u})
        t[i].tensor_config = (t[i].tensor_config & ~(7u<<16)) | (2u<<16);
    t[0].dim_1_size = routes;
    t[0].dim_1_stride = k;
    t[1].dim_2_size = experts;
    t[1].dim_2_stride = n*k;
    t[2].dim_2_size = routes;
    t[2].dim_2_stride = n*panels;
    t.push_back(make_tpc_tensor_2d(ids,kTpcDtInt32,routes,1));
    return launch;
}

// Lower a flat BF16 chain to a single prepared-chain operation. RHS IDs
// index the caller's tensor table. No scratch tensor or intermediate fence.
inline TpcLaunchParams bind_bf16_chain(const FusedProgram& plan, uint64_t code_va,
                                      uint64_t input, std::span<const uint64_t> tensors,
                                      uint64_t output) {
    const auto& p = plan.program;
    if (!p.grid || p.grid > 0x7fffffffu / 128 || p.code.empty() ||
        plan.rhs_ids.empty() || plan.rhs_ids.size() > 8 || !code_va || code_va % 32)
        throw std::invalid_argument("Invalid native BF16 launch");
    const uint32_t elements = p.grid * 128;
    const uint64_t bytes = uint64_t(elements) * 2;
    const uint64_t text_bytes = p.code.size() * sizeof(Bundle);
    if (code_va > UINT64_MAX - text_bytes || output > UINT64_MAX - bytes)
        throw std::invalid_argument("Native BF16 address overflow");
    TpcLaunchParams launch;
    launch.kernel_text_hbm_va = code_va;
    launch.grid_size[0] = p.grid;
    launch.code_hash = 14695981039346656037ULL;
    for (auto b : std::as_bytes(std::span(p.code)))
        launch.code_hash = (launch.code_hash ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
    auto bind = [&](uint64_t va) {
        if (!va || va % 2 || va > UINT64_MAX - bytes ||
            (va < code_va + text_bytes && code_va < va + bytes) ||
            (va != output && va < output + bytes && output < va + bytes))
            throw std::invalid_argument("Invalid or overlapping BF16 buffer");
        launch.tensors.push_back(make_tpc_tensor_2d(va, kTpcDtBf16, elements, 1));
    };
    bind(input);
    for (auto id : plan.rhs_ids) {
        if (id >= tensors.size()) throw std::invalid_argument("Missing BF16 operand");
        bind(tensors[id]);
    }
    bind(output);
    return launch;
}
} // namespace ge::native_tpc
