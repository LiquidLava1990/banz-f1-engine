// SPDX-License-Identifier: Apache-2.0
// CPU-only regression test: resident FlashAttention template scan vs BANZ_INLINE_FIRST_BOX.
//
// `compile_chain_images` folds box 0 coordinates into the TPC non-tensor bulk write when
// BANZ_INLINE_FIRST_BOX=1 (engine/src/hw_direct_scal.cpp emit_desc_and_box0). The resident
// template scanner (`scan_tpc_chain_patch_table`) must accept both layouts, otherwise every
// resident replay fails closed and Qwen4 prefill drops to TPC attention.
//
// Builds the same op families as `PrefillFlashTemplateCache::build_template_slot`
// (kStageQ and kEmptyTile) with the same `ChainBuildOptions`, compiles them with the real
// `ge::compile_chain_images`, and scans the resulting TPC image with and without folding.

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz_mme_prefill_flash_dispatch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace bmf = banz_mme_flash;

constexpr char kInlineEnv[] = "BANZ_INLINE_FIRST_BOX";

struct ScanResult {
    bool        ok = false;
    std::string err;
    size_t      srf_patches = 0u;
    size_t      tensor_patches = 0u;
    size_t      img_bytes = 0u;
};

bmf::detail::FlashResolvedDescriptors make_descriptors(uint32_t m_tile, uint32_t box_m) {
    bmf::detail::FlashResolvedDescriptors d{};
    d.flash_kva = 0x0000100000400000ULL;
    d.m_tile    = m_tile;
    d.box_m     = box_m;
    d.bk        = 2048u;
    d.qpk       = 8u;
    d.t_kv      = 4096u;
    uint64_t va = 0x0000100020000000ULL;
    auto next = [&va](uint32_t x, uint32_t y) {
        const auto t = ge::make_tpc_tensor_2d(va, ge::kTpcDtBf16, x, y);
        va += 0x100000ULL;
        return t;
    };
    d.q_in_t   = next(256u, 128u);
    d.o_out_t  = next(256u, 128u);
    d.ml_out_t = next(2u, 128u);
    d.dum      = next(16u, 1u);
    d.q_sr_t   = next(256u, 128u);
    d.q_sc_t   = next(16u, 128u);
    d.o_acc_t  = next(256u, 128u);
    d.ml_acc_t = next(2u, 128u);
    d.s_t[0]   = next(2048u, 128u);
    d.p_t[0]   = next(2048u, 128u);
    d.mlt_t[0] = next(2u, 128u);
    d.ot_t[0]  = next(256u, 128u);
    return d;
}

ge::ChainBuildOptions template_build_options() {
    ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset    = true;
    copts.use_tpc_auto_signal   = true;
    copts.enable_shadow_preload = true;
    copts.omit_mme_qman_delay   = true;
    copts.initial_cold_icache   = true;
    copts.rotate_single_box_tpc = false;
    return copts;
}

void build_ops(bool empty_tile, uint32_t m_tile, uint32_t box_m,
               std::vector<ge::ChainOpSpec>& ops,
               std::vector<bmf::detail::FlashTpcOpMeta>& metas) {
    const auto d = make_descriptors(m_tile, box_m);
    bmf::PrefillFlashConfig cfg{};
    cfg.t_q      = 128u;
    cfg.t_kv     = 4096u;
    cfg.h_q      = 16u;
    cfg.h_kv     = 2u;
    cfg.d_head   = 256u;
    ops.clear();
    metas.clear();
    if (empty_tile) {
        bmf::detail::emit_flash_empty_tile_ops(ops, &metas, d, cfg, 0u, 0u, ge::ChainBarrierMode::kNone);
    } else {
        bmf::detail::emit_flash_stage_q_op(ops, &metas, d, cfg, 0u, 0u, ge::ChainBarrierMode::kNone);
    }
}

ScanResult compile_and_scan(bool inline_first_box, bool empty_tile, uint32_t m_tile, uint32_t box_m) {
    if (inline_first_box) {
        REQUIRE(setenv(kInlineEnv, "1", 1) == 0);
    } else {
        REQUIRE(unsetenv(kInlineEnv) == 0);
    }
    std::vector<ge::ChainOpSpec> ops;
    std::vector<bmf::detail::FlashTpcOpMeta> metas;
    build_ops(empty_tile, m_tile, box_m, ops, metas);

    const ge::ChainSyncConfig sync_cfg{};
    ge::CompiledChainImages img{};
    std::string err;
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, template_build_options(), img, &err));
    REQUIRE(unsetenv(kInlineEnv) == 0);

    ScanResult r{};
    bmf::detail::TpcChainPatchTable pt{};
    r.img_bytes = img.tpc_img.size();
    r.ok = bmf::detail::scan_tpc_chain_patch_table(
        img.tpc_img.data(), img.tpc_img.size(), img.tpc_stat_chunks, img.tpc_eng_off_chunks,
        sync_cfg.num_tpc, ops, metas, pt, &r.err);
    r.srf_patches    = pt.srf_patches.size();
    r.tensor_patches = pt.tensor_patches.size();
    return r;
}

void check_case(const char* name, bool empty_tile, uint32_t m_tile, uint32_t box_m) {
    const ScanResult plain  = compile_and_scan(false, empty_tile, m_tile, box_m);
    const ScanResult folded = compile_and_scan(true, empty_tile, m_tile, box_m);
    std::printf("[CASE] %s plain_ok=%d folded_ok=%d plain_img=%zu folded_img=%zu folded_err=\"%s\"\n",
                name, int(plain.ok), int(folded.ok), plain.img_bytes, folded.img_bytes,
                folded.err.c_str());
    REQUIRE(plain.ok);
    REQUIRE(folded.ok);
    REQUIRE(folded.img_bytes < plain.img_bytes);
    REQUIRE(plain.srf_patches == folded.srf_patches);
    REQUIRE(plain.tensor_patches == folded.tensor_patches);
    REQUIRE(plain.srf_patches > 0u);
}

// A corrupted SRF dword must still be rejected after the box coordinate relaxation.
void check_srf_corruption_still_rejected() {
    REQUIRE(setenv(kInlineEnv, "1", 1) == 0);
    std::vector<ge::ChainOpSpec> ops;
    std::vector<bmf::detail::FlashTpcOpMeta> metas;
    build_ops(false, 48u, 1u, ops, metas);
    const ge::ChainSyncConfig sync_cfg{};
    ge::CompiledChainImages img{};
    std::string err;
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, template_build_options(), img, &err));
    REQUIRE(unsetenv(kInlineEnv) == 0);
    // Expect a different SRF value than the one compiled into the image.
    ops[0].tpc.srfs[3] ^= 0x5A5A5A5Au;
    bmf::detail::TpcChainPatchTable pt{};
    const bool ok = bmf::detail::scan_tpc_chain_patch_table(
        img.tpc_img.data(), img.tpc_img.size(), img.tpc_stat_chunks, img.tpc_eng_off_chunks,
        sync_cfg.num_tpc, ops, metas, pt, &err);
    std::printf("[CASE] srf_corruption_rejected ok=%d err=\"%s\"\n", int(ok), err.c_str());
    REQUIRE(!ok);
}

} // namespace

int main() {
    check_case("stage_q_one_box_per_tpc", false, 24u, 1u);
    check_case("stage_q_two_boxes_per_tpc", false, 48u, 1u);
    check_case("empty_tile_two_boxes_per_tpc", true, 48u, 1u);
    check_case("stage_q_partial_engines", false, 8u, 2u);
    check_srf_corruption_still_rejected();
    std::printf("[PASS] flash template scan accepts inline first box layout\n");
    return 0;
}
