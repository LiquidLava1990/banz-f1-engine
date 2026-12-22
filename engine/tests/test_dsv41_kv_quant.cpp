// SPDX-License-Identifier: Apache-2.0
// FP4 KV pages (banz/dsv41_kv_quant.hpp): the byte layout packed and read back on the CPU against the graph's own fake
// quant, the page's size and offsets, the tables and views over the pages, and the binders' refusals.
#include "banz/dsv41_kv_quant.hpp"
#include "banz/dsv41_views.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;

constexpr std::array<float, 8> kCode{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
}

float peak(std::span<const float> x) {
    float a = 0.0f;
    for (const float v : x) a = std::max(a, std::fabs(v));
    return a;
}

// amax / 6 on the E4M3 grid, to nearest (the fake quant) or up (the packer); 2^-9 to 448.
float scale_e4m3(float amax, bool up) {
    const float q    = std::min(std::max(amax, 0x1.8p-7f) / 6.0f, 448.0f);
    const float step = std::ldexp(1.0f, std::max(std::ilogb(q), -6) - 3);
    return (up ? std::ceil(q / step) : std::nearbyint(q / step)) * step;
}

// 2^ceil(log2(amax / 6)).
float scale_e8m0(float amax) {
    const float q = std::max(amax, 0x1.8p-124f) * (1.0f / 6.0f);
    int         e = 0;
    return std::frexp(q, &e) == 0.5f ? q : std::ldexp(1.0f, e);
}

// The E2M1 code of |x| / s, ties to the even code.
uint32_t code_of(float x, float s) {
    const float a = std::fabs(x) / s;
    uint32_t    c = 0u;
    for (uint32_t i = 1u; i < 8u; ++i) {
        const float mid = (kCode[i - 1u] + kCode[i]) * 0.5f;
        if (a > mid || (a == mid && i % 2u == 0u)) c = i;
    }
    return c;
}

// model.py fp4_act_quant over blocks of `block` values.
std::vector<float> fake_quant(const std::vector<float>& x, uint32_t block) {
    std::vector<float> y(x.size());
    for (size_t b = 0u; b < x.size(); b += block) {
        const float amax = peak(std::span(x).subspan(b, block));
        const float s    = block == 16u ? scale_e4m3(amax, false) : scale_e8m0(amax);
        for (size_t i = b; i < b + block; ++i) y[i] = std::copysign(kCode[code_of(x[i], s)] * s, x[i]) + 0.0f;
    }
    return y;
}

uint32_t nibble(float y, float s) {
    const uint32_t c = code_of(y, s);
    return c == 0u ? 0u : c | (std::signbit(y) ? 8u : 0u);
}

float value(uint32_t n, float s) { return (n & 8u ? -1.0f : 1.0f) * kCode[n & 7u] * s; }

void put_nibble(uint8_t* line, uint32_t lane16, uint32_t at, uint32_t n) {
    line[lane16 * 2u + at / 2u] |= uint8_t(n << (at % 2u * 4u));
}
uint32_t get_nibble(const uint8_t* line, uint32_t lane16, uint32_t at) {
    return (line[lane16 * 2u + at / 2u] >> (at % 2u * 4u)) & 15u;
}

// Row `r` of a latent block of `rows` rows, as the header lays it out.
void pack_latent(const std::vector<float>& y, uint8_t* block, uint32_t r, uint32_t rows) {
    uint8_t* scales = block + (rows + r / 8u) * 256u + r % 8u * 32u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        const float s = scale_e4m3(peak(std::span(y).subspan(b * 16u, 16u)), true);
        scales[b]     = uint8_t(((std::bit_cast<uint32_t>(s) >> 16u) - 0x3600u) >> 4u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t v = b * 16u + i;
            put_nibble(block + r * 256u, v % 128u, v / 128u, nibble(y[v], s));
        }
    }
}
std::vector<float> unpack_latent(const uint8_t* block, uint32_t r, uint32_t rows) {
    std::vector<float> y(512u);
    const uint8_t*     scales = block + (rows + r / 8u) * 256u + r % 8u * 32u;
    for (uint32_t v = 0u; v < 512u; ++v) {
        const float s = std::bit_cast<float>((0x3600u + 16u * scales[v / 16u]) << 16u);
        y[v]          = value(get_nibble(block + r * 256u, v % 128u, v / 128u), s);
    }
    return y;
}

// Row `r` of an index key block of `rows` rows.
void pack_key(const std::vector<float>& y, uint8_t* block, uint32_t r, uint32_t rows) {
    uint8_t* scales = block + (rows / 4u + r / 64u) * 256u + r % 64u * 4u;
    for (uint32_t d = 0u; d < 4u; ++d) {
        const float s = scale_e8m0(peak(std::span(y).subspan(d * 32u, 32u)));
        scales[d]     = uint8_t(std::bit_cast<uint32_t>(s) >> 23u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            put_nibble(block + r / 4u * 256u + r % 4u * 64u, i, d, nibble(y[d * 32u + i], s));
        }
    }
}
std::vector<float> unpack_key(const uint8_t* block, uint32_t r, uint32_t rows) {
    std::vector<float> y(128u);
    const uint8_t*     scales = block + (rows / 4u + r / 64u) * 256u + r % 64u * 4u;
    for (uint32_t v = 0u; v < 128u; ++v) {
        const float s = std::ldexp(1.0f, int(scales[v / 32u]) - 127);
        y[v]          = value(get_nibble(block + r / 4u * 256u + r % 4u * 64u, v % 32u, v / 32u), s);
    }
    return y;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float x, float y) {
        return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    });
}

// Whole blocks of random rows, scales from the E4M3 subnormals up: written in random order, read back bit for bit.
void check_round_trip(uint32_t rows) {
    std::mt19937                    rng(rows);
    std::normal_distribution<float> normal;
    std::vector<uint8_t>            latents(dw::kvq_latent_lines(rows) * 256u), keys(dw::kvq_key_lines(rows) * 256u);
    std::vector<std::vector<float>> want_l(rows), want_k(rows);
    std::vector<uint32_t>           order(rows);
    for (uint32_t r = 0u; r < rows; ++r) order[r] = r;
    std::shuffle(order.begin(), order.end(), rng);
    for (const uint32_t r : order) {
        std::vector<float> l(512u), k(128u);
        for (float& v : l) v = std::ldexp(normal(rng), int(rng() % 20u) - 12);
        for (float& v : k) v = std::ldexp(normal(rng), int(rng() % 20u) - 12);
        want_l[r] = fake_quant(l, 16u);
        want_k[r] = fake_quant(k, 32u);
        pack_latent(want_l[r], latents.data(), r, rows);
        pack_key(want_k[r], keys.data(), r, rows);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        check(same_bits(unpack_latent(latents.data(), r, rows), want_l[r]), "latent row " + std::to_string(r));
        check(same_bits(unpack_key(keys.data(), r, rows), want_k[r]), "key row " + std::to_string(r));
    }
}

// Every scale of the E4M3 grid under a block with every code, and under one that peaks at 4.6 scales: at 2^-8 its fake
// quant leaves 4 as the largest code, whose sixth rounds to 2^-9, so only a scale rounded up finds the block again.
void check_every_scale() {
    for (uint32_t bits = 0x3B00u; bits <= 0x43E0u; bits += 0x10u) {
        const float s = std::bit_cast<float>(bits << 16u);
        if (scale_e4m3(6.0f * s, false) != s) continue;
        std::vector<float> x(512u, 0.0f);
        for (uint32_t i = 0u; i < 16u; ++i) x[i] = (i < 8u ? 1.0f : -1.0f) * kCode[i % 8u] * s;
        for (uint32_t i = 16u; i < 32u; ++i) x[i] = kCode[i % 6u] * s;
        x[20] = 4.6f * s;
        const std::vector<float> y = fake_quant(x, 16u);
        std::vector<uint8_t>     block(dw::kvq_latent_lines(64u) * 256u);
        pack_latent(y, block.data(), 5u, 64u);
        check(same_bits(unpack_latent(block.data(), 5u, 64u), y), "scale bits " + std::to_string(bits));
    }
}

// The 1214's four kv sources (2, 8, 14 at ratio 2 and 20 at ratio 1) and a window layer, over FP4 pages.
void check_pages() {
    std::vector<dw::DenseKvVa> layers;
    const std::vector<std::pair<int32_t, uint32_t>> kinds{{0, 0u}, {2, 2u}, {8, 2u}, {14, 2u}, {20, 1u}};
    for (const auto& [layer, ratio] : kinds) {
        dw::DenseKvVa kv;
        kv.layer      = layer;
        kv.kv_source  = ratio > 0u ? layer : -1;
        kv.kv_row     = 512u;
        kv.list_width = 640u;
        kv.window = kv.ring = 128u;
        kv.ratio = kv.read_ratio = ratio;
        kv.read_split            = true;
        kv.block_va = kv.table_va = 0x1000u * uint32_t(layer + 1);
        layers.push_back(kv);
    }
    dw::KvPageLayout page;
    dw::KvPoolLayout pool;
    std::string      err;
    check(dw::kv_page_layout(layers, page, &err) && page.bytes == 113920u, "a page is 890 bytes a token: " + err);
    check(page.sources.size() == 4u && page.find(20) != nullptr && page.find(20)->latent == 68352u && page.find(0) == nullptr,
          "the sources follow each other");
    check(dw::kv_pool_layout(layers, 0u, false, pool, &err, dw::KvRoom::Tokens) && pool.rows == 5u * 128u,
          "the pool keeps the rings alone: " + err);
    dw::page_tables(layers, 1280u, pool);
    dw::StepViews views;
    for (dw::DenseKvVa& kv : layers) {
        if (const auto* src = page.find(kv.kv_source); src != nullptr) {
            kv.comp_va    = 0x100000u + src->latent;
            kv.comp_pages = 8u * 1280u;
            kv.page_bytes = page.bytes;
        }
        views.kv.push_back(kv);
    }
    dw::page_slots(views, 8u);
    std::vector<dw::TableWrite> out;
    check(dw::slot_tables(views, pool, 3u, out, &err) && out.size() == 5u && out.back().values.front() == 3 * 1280 &&
              out.back().values.back() == 4 * 1280 - 1, "slot 3 names its own pages: " + err);
    const std::vector<int32_t> mine{5000, 7, 10239};
    const dw::SlotPages        shared{mine, 1280u};
    check(dw::slot_tables(views, pool, 3u, out, &err, &shared) && out.back().values[0] == 5000 &&
              out.back().values[2] == 10239 && out.back().values[3] == -1, "a shared page is its own table entry: " + err);
    layers[1].ratio = 4u;
    check(!dw::kv_page_layout(layers, page, &err), "ratio 4 has no FP4 block");
}

} // namespace

int main() {
    check_round_trip(128u);
    check_round_trip(64u);
    check_every_scale();
    check_pages();
    std::printf("%s\n", g_failed == 0 ? "PASS: dsv41 kv quant" : "FAILED");
    return g_failed == 0 ? 0 : 1;
}
