#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ge::native_tpc {
// Gaudi 2 full-width instruction bundles. Code goes directly into the TPC
// instruction buffer. No ELF reader, device library or external assembler.
struct Bundle {
    std::array<uint32_t, 8> words{};
    void put(unsigned bit, unsigned width, uint32_t value) {
        if (!width || width > 32 || bit > 256 - width ||
            (width != 32 && value >= (uint32_t{1} << width)))
            throw std::invalid_argument("Gaudi 2 instruction field out of range");
        for (unsigned i = 0; i < width; ++i) {
            auto& word = words[(bit + i) / 32];
            const uint32_t mask = uint32_t{1} << ((bit + i) % 32);
            word = (word & ~mask) | (((value >> i) & 1) ? mask : 0);
        }
    }
    Bundle() {
        put(2, 6, 63); put(45, 6, 63); put(146, 5, 31); put(189, 5, 31);
    }
};
static_assert(sizeof(Bundle) == 32 && std::endian::native == std::endian::little);

enum class Op { Add, Multiply };
struct Program {
    std::vector<Bundle> code;
    uint32_t grid;
};

namespace detail {
// Each index-space box owns one complete 128-element BF16 vector.
inline Program begin(uint32_t elements, unsigned bundles) {
    if (!elements || elements % 128 || elements > 0x7fffffff)
        throw std::invalid_argument("Unsupported native BF16 program size");
    Program p{{}, elements / 128};
    auto& code = p.code;
    code.resize(bundles);
    // Gaudi 2 entry protocol, including the standard local control mode.
    code[0].put(146, 5, 24); code[0].put(130, 8, 127);
    code[0].put(96, 32, 255); code[0].put(166, 7, 1);
    code[1].put(189, 5, 21); code[1].put(202, 6, 4);
    code[2].put(146, 5, 11); code[2].put(130, 8, 127);
    code[2].put(138, 8, 64); code[2].put(151, 9, 1); code[2].put(96, 32, 0x538);
    code[6].put(2, 6, 15); code[6].put(15, 7, 127);
    code[6].put(29, 4, 2); code[6].put(96, 32, 1u << 24);
    code[13].put(189, 5, 5); code[13].put(173, 8, 127); code[13].put(181, 8, 1);
    code[13].put(194, 8, 64); code[13].put(96, 32, 0x538);
    // S0 = I0[0] << 7. Build I2 = {S0,0,0,0,0} in parallel slots.
    code[18].put(2, 6, 38); code[18].put(8, 7, 64);
    code[22].put(2, 6, 20); code[22].put(15, 7, 119); code[22].put(29, 4, 2);
    code[26].put(2, 6, 39); code[26].put(8, 7, 112); code[26].put(22, 7, 66);
    code[26].put(29, 4, 2); code[26].put(38, 7, 120);
    code[26].put(130, 8, 64); code[26].put(138, 8, 130);
    code[26].put(146, 5, 4); code[26].put(151, 9, 4);
    return p;
}
inline void load(Bundle& ld, unsigned slot, unsigned reg) {
    ld.put(146, 5, 17); ld.put(130, 8, 130); ld.put(138, 8, reg); ld.put(151, 9, slot);
}
inline void finish(Program& p, unsigned slot) {
    auto& store = p.code[p.code.size() - 8];
    store.put(189, 5, 11); store.put(173, 8, 130); store.put(181, 8, slot);
    auto& halt = p.code[p.code.size() - 7];
    halt.put(2, 6, 32); halt.put(45, 6, 32);
}
} // namespace detail


// One BF16 rounding per instruction. The caller binds the accumulator input
// first, then the distinct RHS tensors in first-use order, then the output.
// Repeated values stay in registers, including the original accumulator
// when used as an RHS (bind it separately from the running result).
struct Step { Op op; uint32_t rhs; };
struct FusedProgram {
    Program program;
    std::vector<uint32_t> rhs_ids;
};
inline FusedProgram compile_bf16_chain(uint32_t elements, std::span<const Step> steps) {
    if (steps.empty() || steps.size() > 128)
        throw std::invalid_argument("Unsupported native BF16 chain length");
    // Dependent arithmetic reads BF16 add at +4 and multiply at +6.
    // The store bypass is separate and can issue immediately after either.
    const auto latency = [](Op op) { return op == Op::Multiply ? 6u : 4u; };
    unsigned bundles = 41;
    for (unsigned i = 1; i < steps.size(); ++i)
        bundles += latency(steps[i - 1].op);
    FusedProgram out{detail::begin(elements, bundles), {}};
    auto& code = out.program.code;
    detail::load(code[27], 0, 0);
    unsigned pc = 32;
    for (auto [op, id] : steps) {
        if (op != Op::Add && op != Op::Multiply)
            throw std::invalid_argument("Unsupported BF16 operation");
        unsigned index = 0;
        while (index < out.rhs_ids.size() && out.rhs_ids[index] != id) ++index;
        const unsigned reg = index + 1;
        if (index == out.rhs_ids.size()) {
            if (reg > 8) throw std::invalid_argument("Too many BF16 chain inputs");
            out.rhs_ids.push_back(id);
            // One load per cycle, four cycles before first use at minimum.
            // Loads for later operands share bundles with earlier arithmetic.
            detail::load(code[27 + reg], reg, reg);
        }
        auto& v = code[pc];
        v.put(45, 6, op == Op::Add ? 2 : 1);
        const bool swap = pc > 32 && op == Op::Multiply;
        v.put(51, 8, swap ? reg : 0); v.put(59, 8, swap ? 0 : reg);
        v.put(75, 4, 1);
        pc += latency(op);
    }
    detail::finish(out.program, unsigned(out.rhs_ids.size()) + 1);
    return out;
}

// Legacy two-input programs are a chain with one reused RHS.
inline Program compile_bf16(uint32_t elements, std::span<const Op> steps) {
    if (steps.size() > 128) throw std::invalid_argument("Unsupported BF16 chain length");
    std::array<Step, 128> chain;
    for (unsigned i = 0; i < steps.size(); ++i) chain[i] = {steps[i], 1};
    return compile_bf16_chain(elements, {chain.data(), steps.size()}).program;
}

namespace detail {
inline Program fp8_tile(uint32_t elements, unsigned last, unsigned output) {
    auto p = detail::begin(elements / 2, last + 12);
    auto& code = p.code;
    // Shift by eight and zero V0..V3 for accumulator A0.
    code[18].put(130, 8, 112); code[18].put(146, 5, 5);
    code[22].put(15, 7, 120);
    code[22].put(45, 6, 8); code[22].put(67, 8, 1);
    code[22].put(138, 8, 2); code[22].put(146, 5, 5);
    code[23].put(45, 6, 8); code[23].put(67, 8, 3);
    detail::finish(p, output);
    for (unsigned bank = 0; bank < 4; ++bank) {
        auto& st = code[last + 1 + bank];
        st.put(189, 5, 11); st.put(173, 8, 130); st.put(181, 8, output);
        st.put(194, 8, bank);
        if (bank == 3) break;
        st.put(2, 6, 2); st.put(8, 7, 127); st.put(15, 7, 66); st.put(22, 7, 66);
        st.put(29, 4, 2); st.put(38, 7, 4); st.put(96, 32, 64);
    }
    return p;
}
inline void mac_fp8(Bundle& mac, unsigned a, unsigned b, unsigned dst) {
    mac.put(45, 6, 0); mac.put(51, 8, a); mac.put(59, 8, b);
    mac.put(67, 8, dst); mac.put(75, 4, 13); mac.put(87, 1, 1);
}
} // namespace detail

// Interleaved (x,w) FP8_143 inputs. Keep all four FP32 banks live across
// products. Each 256-column tile stores column c at (c%4)*64 + c/4.
inline Program compile_fp8_mac(uint32_t elements, unsigned terms) {
    if (!elements || elements % 256 || elements > 0x7fffffff || !terms || terms > 4)
        throw std::invalid_argument("Expected complete FP8 tiles and one to four input pairs");
    auto p = detail::fp8_tile(elements, 32 + 8 * (terms - 1), 2*terms);
    for (unsigned i = 0; i < terms; ++i) {
        detail::load(p.code[27 + 2*i], 2*i, 4 + 2*i);
        detail::load(p.code[28 + 2*i], 2*i + 1, 5 + 2*i);
        detail::mac_fp8(p.code[32 + 8*i], 4 + 2*i, 5 + 2*i, 0);
    }
    return p;
}

// One padded activation vector and N-fast [N,128] weight panel. Split even
// and odd products exactly as the expert kernel does before applying scales.
inline Program compile_fp8_k128(uint32_t n) {
    if (!n || n % 256 || n > 0x7fffffff)
        throw std::invalid_argument("Expected whole FP8 projection tiles");
    constexpr unsigned first = 56, merge = first + 127*3 + 14 + 6;
    auto p = detail::fp8_tile(n, merge + 3, 2);
    auto& c = p.code;
    // S1 is the panel index, S2 its first K. I2 addresses output, I3
    // walks weights, I4 reads the panel from the padded activation.
    c[19].put(2,6,38); c[19].put(8,7,64); c[19].put(22,7,1); c[19].put(38,7,1);
    c[23].put(2,6,20); c[23].put(8,7,1); c[23].put(15,7,119);
    c[23].put(22,7,2); c[23].put(29,4,2);
    c[26].put(38,7,112);
    c[27].put(2,6,8); c[27].put(8,7,66); c[27].put(22,7,67);
    c[27].put(29,4,2); c[27].put(38,7,124);
    c[27].put(130,8,66); c[27].put(138,8,132); c[27].put(146,5,4); c[27].put(151,9,4);
    c[27].put(173,8,112); c[27].put(181,8,120); c[27].put(189,5,4); c[27].put(194,8,132);
    c[28].put(2,6,39); c[28].put(8,7,2); c[28].put(22,7,67);
    c[28].put(29,4,2); c[28].put(38,7,8);
    detail::load(c[28],0,8); c[28].put(130,8,132);
    c[28].put(173,8,65); c[28].put(181,8,8); c[28].put(189,5,4); c[28].put(194,8,130);
    for (unsigned i = 0; i < 4; ++i) {
        c[24+i].put(45,6,8); c[24+i].put(67,8,4+i);
        // SHUFFLE addresses one 32-byte group. Replicate each quarter of
        // the activation across all groups before entering the K loop.
        auto& dual = c[36+i];
        dual.put(45,6,49); dual.put(51,8,8); dual.put(59,8,(i/2)*85);
        dual.put(67,8,24+i); dual.put(85,1,1); dual.put(96,32,0xffffffff);
        dual.put(224,8,255);
        auto& group = c[42+i];
        group.put(45,6,50); group.put(51,8,24+i); group.put(59,8,62-i%2);
        group.put(67,8,24+i); group.put(96,32,0xffffffff);
    }
    for (unsigned k = 0; k < 128; ++k) {
        // Index, broadcast and MAC use separate VPU slots. Issue the
        // next tensor load and I3 increment alongside an older broadcast.
        const unsigned pc = first + 3*k, r = k%5;
        auto& index = c[pc];
        index.put(45,6,8); index.put(51,8,127); index.put(67,8,9+r);
        index.put(75,4,4); index.put(96,32,128+k%32);
        auto& ld = c[pc+1];
        detail::load(ld,1,14+r); ld.put(130,8,131);
        ld.put(2,6,2); ld.put(8,7,113); ld.put(15,7,67); ld.put(22,7,67);
        ld.put(29,4,2); ld.put(38,7,8);
        auto& sh = c[pc+7];
        sh.put(45,6,44); sh.put(51,8,24+k/32); sh.put(59,8,9+r);
        sh.put(67,8,19+r); sh.put(75,4,5);
        detail::mac_fp8(c[pc+14],14+r,19+r,(k%2)*4);
    }
    for (unsigned i = 0; i < 4; ++i) {
        auto& add = c[merge+i];
        add.put(45,6,2); add.put(51,8,i); add.put(59,8,4+i); add.put(67,8,i);
    }
    return p;
}

// Grid dimension 2 is the route. Tensor 3 supplies its expert index, so all
// routes can share one resident program and one weight descriptor.
inline Program compile_routed_fp8_k128(uint32_t n) {
    auto p = compile_fp8_k128(n);
    auto& c = p.code;
    // S3 = route, I5 = {route,0,0,0,0}. AD0 points at ids[route].
    c[20].put(2,6,38); c[20].put(8,7,64); c[20].put(22,7,3); c[20].put(38,7,2);
    c[24].put(2,6,39); c[24].put(8,7,112); c[24].put(22,7,69);
    c[24].put(29,4,2); c[24].put(38,7,120);
    c[24].put(130,8,67); c[24].put(138,8,133); c[24].put(146,5,4); c[24].put(151,9,4);
    c[25].put(173,8,133); c[25].put(181,8,3); c[25].put(189,5,0); c[25].put(194,8,160);
    // Defer x load until both the panel and route coordinates are valid.
    c[28].put(130,8,0); c[28].put(138,8,0); c[28].put(146,5,31);
    c[29].put(130,8,67); c[29].put(138,8,132); c[29].put(146,5,4); c[29].put(151,9,8);
    c[29].put(173,8,67); c[29].put(181,8,16); c[29].put(189,5,4); c[29].put(194,8,130);
    detail::load(c[30],0,8); c[30].put(130,8,132);
    c[32].put(130,8,160); c[32].put(138,8,67); c[32].put(146,5,12);
    // I3[2] = expert. Weight reads use the bounded tensor descriptor.
    c[37].put(130,8,67); c[37].put(138,8,131); c[37].put(146,5,4); c[37].put(151,9,16);
    return p;
}

// Local reduction after rank buffers arrive. Preserve rank order and perform
// one rounded BF16 conversion after the last FP32 addition. No transport.
inline Program compile_rank_sum(uint32_t elements, unsigned ranks, bool residual = false) {
    if (ranks != 4 && ranks != 8) throw std::invalid_argument("Expected TP4 or TP8");
    // TP8 overlaps conversion of ranks 0..3 with loads of ranks 4..7.
    // A residual occupies the last input slot and participates before rounding.
    const unsigned inputs = ranks + unsigned(residual);
    const unsigned first_add = ranks == 4 ? 36 : 31 + inputs;
    const unsigned narrow = first_add + 4 * (inputs - 2) + 5;
    auto p = detail::begin(elements, narrow + 9);
    for (unsigned i = 0; i < inputs; ++i) {
        detail::load(p.code[27 + i], i, i * 2);
        auto& widen = p.code[31 + i];
        widen.put(45, 6, 22); widen.put(75, 4, 1);
        widen.put(51, 8, i * 2); widen.put(67, 8, i * 2);
    }
    for (unsigned i = 1; i < inputs; ++i) {
        const unsigned pc = first_add + 4 * (i - 1);
        auto& lo = p.code[pc];
        auto& hi = p.code[pc + 1];
        lo.put(45, 6, 2); lo.put(59, 8, i * 2);
        hi.put(45, 6, 2); hi.put(51, 8, i * 2 + 1); hi.put(59, 8, 1); hi.put(67, 8, 1);
    }
    p.code[narrow].put(45, 6, 22); p.code[narrow].put(59, 8, 1);
    detail::finish(p, inputs);
    return p;
}
} // namespace ge::native_tpc
