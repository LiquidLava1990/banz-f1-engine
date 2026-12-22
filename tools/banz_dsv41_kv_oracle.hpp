// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_DSV41_KV_QUANT_ORACLE=1: before the runner serves, 128 tokens of random rows on the model's FP4 grid go through
// the card's own FP4 page write and both gathers, for every kv source, and every BF16 bit must come back.
#include "banz_dsv41_session.hpp"

#include <cstring>
#include <random>

namespace banz::dsv41::session {

// Rows of `width` BF16 values as the graph's FP4 fake quant leaves them: blocks of 16 at E4M3 scales (512 wide) or of 32
// at power of two scales, each block with at least one 6, the code its scale came from.
inline std::vector<uint16_t> fp4_grid_rows(uint32_t width, uint32_t rows, std::mt19937& rng) {
    constexpr std::array<float, 8> kCode{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t                 block = width == 512u ? 16u : 32u;
    std::vector<uint16_t>          out(size_t(width) * rows);
    for (size_t b = 0u; b < out.size(); b += block) {
        const float s = std::ldexp(block == 16u ? 1.0f + float(rng() % 8u) / 8.0f : 1.0f, int(rng() % 15u) - 7);
        for (uint32_t i = 0u; i < block; ++i) {
            const float m = kCode[rng() % 8u] * s;
            out[b + i]    = banz::patch::f32_to_bf16_rtne(m > 0.0f && rng() % 2u == 0u ? -m : m);
        }
        out[b + rng() % block] = banz::patch::f32_to_bf16_rtne(6.0f * s);
    }
    return out;
}

// One launch of `k` over `grid` members, each its own box of rows.
inline bool oracle_launch(Rank& r, uint64_t text_va, bool small_vlm, uint32_t g0, uint32_t g1,
                          std::vector<ge::BlockTpcTensor> tensors, std::vector<uint32_t> srfs, std::string& err) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = text_va;
    p.small_vlm          = small_vlm;
    p.tensors            = std::move(tensors);
    p.srfs               = std::move(srfs);
    p.grid_size[0]       = g0;
    p.grid_size[1]       = g1;
    p.box_size[g1 > 1u ? 1 : 0] = (std::max(g0, g1) + 23u) / 24u;
    return r.card.dev().launch_tpc_sync(p, nullptr, &err);
}

// Writes 128 tokens of source `src` (latents, or keys) into the last page and counts the BF16 values that differ.
inline bool oracle_source(Rank& r, const dw::KvPageLayout::Source& src, uint32_t ratio, bool keys,
                          const dw::RoceFp32Kernel& gather, uint64_t scratch, std::mt19937& rng, size_t& wrong,
                          std::string& err) {
    const uint32_t width = keys ? 128u : 512u, rows = 128u / ratio, page = r.page_count - 1u;
    const uint32_t lines = keys ? dw::kvq_key_lines(rows) : dw::kvq_latent_lines(rows);
    const auto     pages = banz::binders::to_block(banz::binders::tensor_4d_strided(
        r.page_va + (keys ? src.key : src.latent), ge::kTpcDtUint8, dw::kKvqLine, lines, 1u, r.page_count, dw::kKvqLine,
        dw::kKvqLine * lines, r.page.bytes));
    const std::vector<uint16_t> in = fp4_grid_rows(width, 128u, rng);
    std::vector<int32_t>        at = ct::iota_positions(0u, 128u);  // positions, which are also the row slots' list
    std::vector<int32_t>        table(128u, int32_t(page));
    const uint64_t src_va = scratch, pos_va = scratch + (256u << 10u), tab_va = pos_va + 4096u;
    const uint64_t out_va = scratch + (512u << 10u);
    const ge::TpcKernelSlot* write = r.driver.registry().find(ge::kDsv41KvWriteKernel);
    if (write == nullptr || !r.card.put(src_va, in.data(), in.size() * 2u, err) ||
        !r.card.put(pos_va, at.data(), at.size() * 4u, err) || !r.card.put(tab_va, table.data(), table.size() * 4u, err)) {
        return (err = "KV oracle set up: " + err, false);
    }
    const auto i32 = [](uint64_t va, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(va, ge::kTpcDtInt32, a, b); };
    const auto out = ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, width, rows);
    if (!oracle_launch(r, write->hbm_va, write->image.small_vlm, 1u, 128u,
                       {ge::make_tpc_tensor_2d(src_va, ge::kTpcDtBf16, width, 128u), i32(pos_va, 128u, 1u),
                        i32(pos_va, 128u, 1u), i32(tab_va, 1u, 128u), pages}, {1u, ratio}, err)) {
        return false;
    }
    const std::vector<ge::BlockTpcTensor> views =
        keys ? std::vector<ge::BlockTpcTensor>{pages, i32(tab_va, 1u, 1u), i32(tab_va, 1u, 1u), out}
             : std::vector<ge::BlockTpcTensor>{pages, pages, i32(tab_va, rows, 1u), i32(pos_va, rows, 1u), out};
    const std::vector<uint32_t> srfs = keys ? std::vector<uint32_t>{0u, 0u, rows, rows, 0u, 0u}
                                            : std::vector<uint32_t>{rows, 0u};
    const bool read = oracle_launch(r, gather.dev_va(), gather.small_vlm, rows, 1u, views, srfs, err);
    std::vector<uint16_t> back(size_t(width) * rows);
    if (!read || !r.card.get(out_va, back.data(), back.size() * 2u, err)) return false;
    for (uint32_t row = 0u; row < rows; ++row) {
        const uint16_t* want = in.data() + size_t(width) * (row * ratio + ratio - 1u);
        for (uint32_t i = 0u; i < width; ++i) wrong += want[i] != back[size_t(width) * row + i] ? 1u : 0u;
    }
    return true;
}

inline bool kv_quant_oracle(Rank& r, std::string& err) {
    const char* v = std::getenv("BANZ_DSV41_KV_QUANT_ORACLE");
    if (r.page_va == 0u || v == nullptr || v[0] != '1') return true;
    dw::RoceFp32Kernel latents, keys;
    ge::HbmAlloc       scratch = r.card.dev().alloc_hbm(1u << 20u, &err);
    size_t             wrong = 0u, total = 0u;
    std::mt19937       rng(1214u + r.rank);
    const auto         load = [&](const char* file, dw::RoceFp32Kernel& k) {
        return dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file, k, err);
    };
    bool ok = scratch.valid() && load("banz_dsv4_kv_gather_fp4.o", latents) && load("banz_dsv41_idx_k_gather_fp4.o", keys);
    for (const dw::KvPageLayout::Source& s : r.page.sources) {
        const uint32_t ratio = s.key - s.latent == dw::kvq_latent_lines(128u) * dw::kKvqLine ? 1u : 2u;
        ok = ok && oracle_source(r, s, ratio, false, latents, scratch.dev_va, rng, wrong, err) &&
             oracle_source(r, s, ratio, true, keys, scratch.dev_va, rng, wrong, err);
        total += size_t(128u / ratio) * (512u + 128u);
    }
    for (ge::HbmAlloc* a : {&scratch, &latents.text_alloc, &keys.text_alloc}) r.card.dev().free_hbm(*a);
    if (!ok) return (err = "KV oracle: " + err, false);
    std::printf("[INFO] rank %u KV oracle: %zu of %zu BF16 values differ\n", r.rank, wrong, total);
    return wrong == 0u || (err = "the FP4 KV pages do not give back the rows written", false);
}

} // namespace banz::dsv41::session
