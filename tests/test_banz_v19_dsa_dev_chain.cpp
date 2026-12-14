// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Wave-30 v1.9 Track 1 CPU unit test for kernels/src/dsa_decode_prep_bf16.c.
//
// The kernel source is compiled directly on the host through a tiny TPC intrinsic shim, so the
// exact scalar code that runs on the card is what gets checked:
//   (a) mode 0 pure-integer FP32 * (1/64) -> BF16 RNE vs f32_to_bf16_rne(x * 0.015625f), bit for
//       bit (NaN, +/-Inf, +/-0, subnormals, exponent 1..7 exhaustive, exponent 8..254 sampled,
//       +/-max finite, 100K random; pass --full for the exhaustive 2^32 sweep), plus the
//       end-to-end mode 0 launch (weights, nf limits, tile limits in both layouts).
//   (b) mode 1 closed-form pool-to-token expansion vs build_dsa_sparse_token_indices for
//       sl in {1, 2047, 2048, 2049, 2050, 2051, 2052, 4096, 4097, 4099, 8192, 8193, 11863, 32771}
//       and B in {1, 2, 16, 32}, with several index-space row splits.
//
// Build (host, C++20):
//   g++ -std=c++20 -O2 -Wall -Wextra -I engine/include -I tools tests/test_banz_v19_dsa_dev_chain.cpp -o test_banz_v19_dsa_dev_chain
// Returns 0 on PASS.

#include "banz_glm53_p3_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

// ---------------------------------------------------------------------------------------------
// Minimal TPC intrinsic shim (host). Tensors are indices into a 5-slot descriptor table.
// ---------------------------------------------------------------------------------------------
namespace tpc_shim {

struct int5 {
    int v[5];
    int5() : v{0, 0, 0, 0, 0} {}
    int5(int a, int b, int c, int d, int e) : v{a, b, c, d, e} {}
    int& operator[](int i) { return v[i]; }
    int operator[](int i) const { return v[i]; }
};

using tensor = int;

struct Desc {
    unsigned char* base = nullptr;
    int dims[5] = {1, 1, 1, 1, 1};
    int elem = 4;
};

inline Desc g_desc[5];
inline int5 g_is_offset;
inline int5 g_is_size;
inline uint64_t g_oob = 0u;
inline uint64_t g_flushes = 0u;
inline unsigned char g_sink[8] = {};

inline void* gen_addr(int5 c, tensor t) {
    if (t < 0 || t > 4 || !g_desc[t].base) {
        ++g_oob;
        return g_sink;
    }
    const Desc& d = g_desc[t];
    int64_t flat = 0;
    int64_t stride = 1;
    for (int i = 0; i < 5; ++i) {
        if (c[i] < 0 || c[i] >= d.dims[i]) {
            ++g_oob;
            return g_sink;
        }
        flat += int64_t(c[i]) * stride;
        stride *= d.dims[i];
    }
    return d.base + flat * d.elem;
}

inline int get_dim_size(tensor t, int dim) { return g_desc[t].dims[dim]; }
inline int5 get_index_space_offset() { return g_is_offset; }
inline int5 get_index_space_size() { return g_is_size; }
inline void cache_flush(int) { ++g_flushes; }

inline int s_i32_ld_g(void* p) {
    int v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void s_i32_st_g(void* p, int v) { std::memcpy(p, &v, sizeof(v)); }
inline void s_i16_st_g(void* p, short v) { std::memcpy(p, &v, sizeof(v)); }

#define main dsa_decode_prep_kernel_main
#include "../kernels/src/dsa_decode_prep_bf16.c"
#undef main

} // namespace tpc_shim

namespace {

constexpr uint32_t kTopKPools = 512u;
constexpr uint32_t kOutWidth  = 2176u;
constexpr uint32_t kKpool     = 4u;
constexpr uint32_t kTileN     = 2048u;
constexpr uint32_t kIdxHeads  = 32u;
constexpr int32_t  kPoison    = 0x5A5A5A5A;

int g_failures = 0;

void fail(const char* what, uint64_t a, uint64_t b, uint64_t c) {
    if (g_failures < 20) {
        std::fprintf(stderr, "FAIL %s: %llu %llu %llu\n", what, (unsigned long long)a,
                     (unsigned long long)b, (unsigned long long)c);
    }
    ++g_failures;
}

volatile float g_scale = 0.015625f; // volatile: the multiply happens at run time, IEEE RNE

uint16_t host_ref(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return banz_glm53_p3::f32_to_bf16_rne(x * g_scale);
}

void check_bits(uint32_t u) {
    const uint16_t got = uint16_t(tpc_shim::prep_scale64_bf16_bits(u));
    const uint16_t ref = host_ref(u);
    if (got != ref) fail("mode0 bits (input, got, ref)", u, got, ref);
}

// Host must keep subnormals (no FTZ/DAZ), otherwise the reference itself is wrong.
bool host_keeps_subnormals() {
    const uint32_t in = 0x00000040u; // 64 * 2^-149
    float x = 0.0f;
    std::memcpy(&x, &in, sizeof(x));
    const float y = x * g_scale;
    uint32_t out = 0u;
    std::memcpy(&out, &y, sizeof(out));
    return out == 1u;
}

void test_mode0_edges() {
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
        0x7F800001u, 0xFF800001u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FBFFFFFu, 0x7F7FFFFFu,
        0xFF7FFFFFu, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
        0x80800000u, 0x03800000u, 0x83800000u, 0x037FFFFFu, 0x03FFFFFFu, 0x04000000u,
    };
    for (uint32_t u : specials) check_bits(u);
    // Exponent 0..7 (subnormal inputs and every subnormal-result exponent), both signs, exhaustive.
    for (uint32_t s = 0u; s < 2u; ++s) {
        for (uint32_t e = 0u; e <= 7u; ++e) {
            for (uint32_t m = 0u; m < 0x00800000u; ++m) check_bits((s << 31) | (e << 23) | m);
        }
    }
    // Exponent 8..254: mantissa edges plus random mantissas.
    std::mt19937 rng(0xD5A0u);
    const uint32_t medges[] = {0u, 1u, 0x7FFFu, 0x8000u, 0x8001u, 0x18000u, 0x7F8000u, 0x7FFFFFu};
    for (uint32_t s = 0u; s < 2u; ++s) {
        for (uint32_t e = 8u; e <= 254u; ++e) {
            for (uint32_t m : medges) check_bits((s << 31) | (e << 23) | m);
            for (int r = 0; r < 256; ++r) check_bits((s << 31) | (e << 23) | (rng() & 0x7FFFFFu));
        }
    }
    for (int r = 0; r < 100000; ++r) check_bits(uint32_t(rng()));
}

void test_mode0_full_sweep() {
    uint32_t u = 0u;
    do {
        check_bits(u);
    } while (++u != 0u);
}

struct RowSplit {
    int chunk; // rows per index-space member (0 = one member covers all rows)
};

constexpr RowSplit kSplits[] = {{0}, {1}, {3}, {7}};

template <typename Fn>
void for_each_member(int rows, RowSplit sp, Fn&& launch) {
    const int chunk = sp.chunk > 0 ? sp.chunk : rows;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        tpc_shim::g_is_offset = tpc_shim::int5(r0, 0, 0, 0, 0);
        tpc_shim::g_is_size   = tpc_shim::int5(chunk, 1, 1, 1, 1);
        launch();
    }
}

void bind(int slot, void* base, int d0, int d1, int elem) {
    tpc_shim::Desc& d = tpc_shim::g_desc[slot];
    d.base = static_cast<unsigned char*>(base);
    d.dims[0] = d0;
    d.dims[1] = d1;
    d.dims[2] = d.dims[3] = d.dims[4] = 1;
    d.elem = elem;
}

void check_tile_lims(const std::vector<int32_t>& lens, const std::vector<int32_t>& tl,
                     uint32_t n_tiles) {
    const size_t B = lens.size();
    for (size_t b = 0; b < B; ++b) {
        const int32_t nf = std::max(lens[b], 0) >> 2;
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            const int32_t ref = std::clamp<int32_t>(nf - int32_t(ti * kTileN), 0, int32_t(kTileN));
            if (tl[ti * B + b] != ref) fail("mode0 tile lim (b, ti, got)", b, ti, uint32_t(tl[ti * B + b]));
        }
    }
}

void run_mode0_case(uint32_t B, bool flat_tiles, RowSplit sp, std::mt19937& rng) {
    const uint32_t n_tiles = 5u;
    std::vector<uint32_t> w(size_t(kIdxHeads) * B);
    for (auto& x : w) x = uint32_t(rng());
    w[0] = 0x7FC00001u;
    if (w.size() > 3u) { w[1] = 0x00000041u; w[2] = 0x80000060u; w[3] = 0xFF800000u; }
    std::vector<int32_t> lens(B);
    const int32_t picks[] = {0, 1, 3, 4, 2051, 8192, 8193, 11863, 32771, -5};
    for (uint32_t b = 0u; b < B; ++b) lens[b] = picks[(b + rng()) % 10u];
    std::vector<uint16_t> ow(w.size(), 0xDEADu);
    std::vector<int32_t> lim(B, kPoison);
    std::vector<int32_t> tl(size_t(n_tiles) * B, kPoison);
    bind(0, w.data(), int(kIdxHeads), int(B), 4);
    bind(1, lens.data(), int(B), 1, 4);
    bind(2, ow.data(), int(kIdxHeads), int(B), 2);
    bind(3, lim.data(), int(B), 1, 4);
    if (flat_tiles) bind(4, tl.data(), int(n_tiles * B), 1, 4);
    else            bind(4, tl.data(), int(B), int(n_tiles), 4);
    for_each_member(int(B), sp, [&] {
        tpc_shim::dsa_decode_prep_kernel_main(0, 1, 2, 3, 4, 0, int(n_tiles), int(kTileN));
    });
    for (size_t i = 0; i < w.size(); ++i) {
        if (ow[i] != host_ref(w[i])) fail("mode0 launch w (i, got, ref)", i, ow[i], host_ref(w[i]));
    }
    for (uint32_t b = 0u; b < B; ++b) {
        if (lim[b] != (std::max(lens[b], 0) >> 2)) fail("mode0 lim (b, got, sl)", b, uint32_t(lim[b]), uint32_t(lens[b]));
    }
    check_tile_lims(lens, tl, n_tiles);
}

void test_mode0_launch() {
    std::mt19937 rng(0x0A11u);
    for (uint32_t B : {1u, 2u, 16u, 32u}) {
        for (const RowSplit& sp : kSplits) {
            run_mode0_case(B, false, sp, rng);
            run_mode0_case(B, true, sp, rng);
        }
    }
}

// Strictly ascending unique sample of k values from [0, n) (selection sampling).
void ascending_sample(uint32_t n, uint32_t k, std::mt19937& rng, int32_t* out) {
    uint32_t chosen = 0u;
    for (uint32_t i = 0u; i < n && chosen < k; ++i) {
        const uint64_t need = k - chosen;
        const uint64_t left = n - i;
        if (uint64_t(rng()) % left < need) out[chosen++] = int32_t(i);
    }
}

void fill_topk_row(uint32_t sl, int pattern, std::mt19937& rng, int32_t* row) {
    const uint32_t nf = sl / kKpool;
    if (nf <= kTopKPools) {
        for (uint32_t i = 0u; i < kTopKPools; ++i) row[i] = i < nf ? int32_t(i) : -1;
        return;
    }
    if (pattern == 0) {
        ascending_sample(nf, kTopKPools, rng, row);
    } else {
        const uint32_t start = (pattern == 1) ? 0u : (nf - kTopKPools);
        for (uint32_t i = 0u; i < kTopKPools; ++i) row[i] = int32_t(start + i);
    }
}

void check_mode1_rows(const std::vector<int32_t>& lens, const std::vector<int32_t>& tk,
                      const std::vector<int32_t>& out) {
    std::vector<int32_t> ref(kOutWidth);
    for (size_t b = 0; b < lens.size(); ++b) {
        const uint32_t sl = uint32_t(lens[b]);
        const uint32_t nf = sl / kKpool;
        const int32_t* p_ptr = nf > kTopKPools ? tk.data() + b * kTopKPools : nullptr;
        const uint32_t p_cnt = nf > kTopKPools ? kTopKPools : 0u;
        banz_glm53_p3::build_dsa_sparse_token_indices(p_ptr, p_cnt, sl, kTopKPools, kKpool,
                                                      true, ref.data(), kOutWidth);
        const int32_t* got = out.data() + b * kOutWidth;
        for (uint32_t j = 0u; j < kOutWidth; ++j) {
            if (got[j] != ref[j]) {
                fail("mode1 (sl, j, got)", sl, j, uint32_t(got[j]));
                break;
            }
        }
    }
}

void run_mode1_case(const std::vector<uint32_t>& sls, uint32_t B, uint32_t rot, int pattern,
                    RowSplit sp, std::mt19937& rng) {
    std::vector<int32_t> lens(B);
    for (uint32_t b = 0u; b < B; ++b) lens[b] = int32_t(sls[(b + rot) % sls.size()]);
    std::vector<int32_t> tk(size_t(kTopKPools) * B);
    for (uint32_t b = 0u; b < B; ++b) fill_topk_row(uint32_t(lens[b]), pattern, rng, tk.data() + size_t(b) * kTopKPools);
    std::vector<int32_t> out(size_t(kOutWidth) * B, kPoison);
    int32_t dummy[1] = {0};
    bind(0, tk.data(), int(kTopKPools), int(B), 4);
    bind(1, lens.data(), int(B), 1, 4);
    bind(2, out.data(), int(kOutWidth), int(B), 4);
    bind(3, dummy, 1, 1, 4);
    bind(4, dummy, 1, 1, 4);
    for_each_member(int(B), sp, [&] {
        tpc_shim::dsa_decode_prep_kernel_main(0, 1, 2, 3, 4, 1, int(kOutWidth), int(kTopKPools));
    });
    check_mode1_rows(lens, tk, out);
}

void test_mode1() {
    const std::vector<uint32_t> sls = {1u, 2047u, 2048u, 2049u, 2050u, 2051u, 2052u,
                                       4096u, 4097u, 4099u, 8192u, 8193u, 11863u, 32771u};
    std::mt19937 rng(0x7E57u);
    for (uint32_t B : {1u, 2u, 16u, 32u}) {
        for (uint32_t rot = 0u; rot < sls.size(); ++rot) {
            for (int pattern = 0; pattern < 3; ++pattern) {
                run_mode1_case(sls, B, rot, pattern, kSplits[(rot + pattern) % 4], rng);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool full = argc > 1 && std::string_view(argv[1]) == "--full";
    if (!host_keeps_subnormals()) {
        std::fprintf(stderr, "FAIL host FPU flushes subnormals; reference invalid\n");
        return 2;
    }
    test_mode0_edges();
    if (full) test_mode0_full_sweep();
    test_mode0_launch();
    test_mode1();
    if (tpc_shim::g_oob != 0u) fail("out-of-bounds kernel accesses", tpc_shim::g_oob, 0u, 0u);
    if (tpc_shim::g_flushes == 0u) fail("cache_flush never called", 0u, 0u, 0u);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_banz_v19_dsa_dev_chain: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("test_banz_v19_dsa_dev_chain: PASS%s\n", full ? " (full 2^32 sweep)" : "");
    return 0;
}
