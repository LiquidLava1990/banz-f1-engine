// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for HBM-only `recipe_base[1]` (`addr_index=1`) and `ChainOpKind::kDynHbmQmanMme`:
//   1) `emit_update_recipe_base_pair` encodes recipe_base[0]=base0, recipe_base[1]=base1, recipe_base[2]=base0
//      while keeping `emit_update_recipe_base0` bit-identical
//   2) `validate_dyn_hbm_qman_va` & `validate_dyn_hbm_qman_pair` enforce Gaudi 2 HBM-only VA range and
//      identical upper 32 bits (`CQ_PTR_HI_4`: rejects HostEcbArena `0xfff07800` vs `0x10016001` and
//      `hbm_shared` `0x10016001` vs `global_hbm` `0x10016016`)
//   3) `compile_chain_images` with `ChainOpKind::kDynHbmQmanMme` emits normal `EngCmdStaticDescV2` with
//      `addr_index == 0` and dynamic QMAN stages with `addr_index == 1`, exact `addr_offset` and `size`,
//      plus MON_ARM/FENCE3 wait + SOB signal + SWTC (while non-dyn chains keep `addr_index == 1`)
//   4) Fail-closed rejections: size >= 8192, size == 0, non-8B size, non-256B offset, bad engine mask,
//      wrong engine_group, `mme_rw_qman_hbm_va == 0`, host_shared/PCIe VA, low host-pool VA
//   5) `build_prepared_chain_single_ccb` encodes `[base0, base1, base0]` and rejects invalid HBM VAs
//      and mismatched hi32 (`CQ_PTR_HI_4` guard)
//   6) `build_dyn_hbm_qman_stage_template` builds valid HBM QMAN stage (FENCE3 + WREG_BULK + >=256B pad +
//      N x 64B NOP slots + MSG_LONG + FINISH) with exact slot offsets and <8192 B enforcement

#include "banz/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kValidHbmBase0   = 0x1001600152000000ULL;
constexpr uint64_t kValidHbmBase1   = 0x1001600153000000ULL;
constexpr uint64_t kGlobalHbmDiffHi = 0x1001601600000000ULL;
constexpr uint64_t kHostSharedVa    = 0xFFF0000010000000ULL;
constexpr uint64_t kHostEcbArenaVa  = 0xFFF0780010000000ULL;
constexpr uint64_t kHostHpageVa     = 0xFFF0800010000000ULL;
constexpr uint64_t kSynthHostPoolVa = 0x0000100080000000ULL;
constexpr uint64_t kSramVa          = 0x1000FFFFFD000000ULL;

ge::TpcLaunchParams make_dummy_tpc() {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x1001000000100000ULL;
    p.grid_size[0]       = 24u;
    p.box_size[0]        = 1u;
    p.tensors            = {
        ge::make_tpc_tensor_2d(0x1001000001000000ULL, ge::kTpcDtBf16, 128u, 1u),
        ge::make_tpc_tensor_2d(0x1001000002000000ULL, ge::kTpcDtBf16, 128u, 1u),
    };
    return p;
}

ge::NativeMmeCompileResult make_mme_tmpl() {
    ge::MmeShapeKey key{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
    ge::NativeMmeOptions mopts{};
    mopts.geometry                  = ge::MmeGeometry::Wide4x1;
    mopts.single_engine_independent = true;
    return ge::compile_gaudi2_mme_descriptor(key, mopts);
}

struct DecodedUpdateBase {
    uint8_t  group    = 0xFFu;
    uint64_t addrs[3] = {0ULL, 0ULL, 0ULL};
};

std::vector<DecodedUpdateBase> decode_ccb_update_bases(const std::vector<uint8_t>& buf) {
    std::vector<DecodedUpdateBase> out;
    size_t pos = 0u;
    while (pos < buf.size()) {
        uint32_t w0 = 0u;
        std::memcpy(&w0, buf.data() + pos, sizeof(w0));
        const uint32_t op = w0 & 0x1Fu;
        if (op == ge::kOpNop) {
            ge::SchedCmdNop nop{};
            std::memcpy(&nop, buf.data() + pos, sizeof(nop));
            pos += (static_cast<size_t>(nop.padding_count) + 1u) * 4u;
        } else if (op == ge::kOpUpdateRecipeBaseV2) {
            ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, buf.data() + pos, sizeof(hdr));
            CHECK(hdr.num_recipe_addrs == 3u);
            CHECK(hdr.recipe_base_index0 == 0u);
            CHECK(hdr.recipe_base_index1 == 1u);
            CHECK(hdr.recipe_base_index2 == 2u);
            DecodedUpdateBase d{};
            d.group = hdr.engine_group_type[0];
            for (int k = 0; k < 3; ++k) {
                std::memcpy(&d.addrs[k],
                            buf.data() + pos + sizeof(hdr) + static_cast<size_t>(k) * sizeof(uint64_t),
                            sizeof(uint64_t));
            }
            out.push_back(d);
            pos += sizeof(hdr) + 3u * sizeof(uint64_t);
        } else if (op == ge::kOpAllocBarrierV2) {
            pos += sizeof(ge::SchedCmdAllocBarrierV2);
        } else if (op == ge::kOpDispatchComputeEcbListV3) {
            pos += sizeof(ge::SchedCmdDispatchComputeEcbV3);
        } else if (op == ge::kOpDispatchBarrier) {
            pos += sizeof(ge::SchedCmdDispatchBarrier);
        } else if (op == ge::kOpLbwWrite) {
            pos += sizeof(ge::SchedCmdLbwWrite);
        } else {
            CHECK(false);
            break;
        }
    }
    CHECK(pos == buf.size());
    return out;
}

struct ParsedMmeStaticEcb {
    std::vector<ge::EngCmdStaticDescV2> descs;
    uint32_t fence_count     = 0u;
    uint32_t mon_arm_count   = 0u;
    uint32_t sob_inc_count   = 0u;
    uint32_t sob_reset_count = 0u;
    uint32_t swtc_count      = 0u;
    std::vector<uint64_t> sob_inc_addrs;
};

ParsedMmeStaticEcb parse_mme_static_ecb(const std::vector<uint8_t>& img,
                                        uint16_t stat_chunks,
                                        uint16_t eng_off_chunks,
                                        uint32_t eng,
                                        const ge::ChainSyncConfig& sync_cfg,
                                        bool has_dyn_hbm_qman = true) {
    ParsedMmeStaticEcb out{};
    const size_t per_eng = static_cast<size_t>(eng_off_chunks) * ge::kEcbChunkBytes;
    const size_t base    = static_cast<size_t>(stat_chunks) * ge::kEcbChunkBytes +
                           static_cast<size_t>(eng) * per_eng;
    const uint64_t mon_arm_addr = sync_cfg.sm_base_addr + 0x0E000ULL +
                                  4ULL * static_cast<uint64_t>(sync_cfg.mon_mme[eng]);

    size_t pos = 4u;
    while (pos < per_eng) {
        uint32_t w0 = 0u;
        std::memcpy(&w0, img.data() + base + pos, sizeof(w0));
        const uint32_t op = w0 & 0xFu;
        if (op == ge::kEcbNop) {
            ge::EngCmdNop nop{};
            std::memcpy(&nop, img.data() + base + pos, sizeof(nop));
            pos += 4u + static_cast<size_t>(nop.padding) * 4u;
        } else if (op == ge::kEcbStaticDescV2) {
            ge::EngCmdStaticDescV2 sd{};
            std::memcpy(&sd, img.data() + base + pos, sizeof(sd));
            out.descs.push_back(sd);
            if (!has_dyn_hbm_qman || sd.addr_index != ge::kDynHbmQmanRecipeBaseIndex) {
                CHECK(static_cast<size_t>(sd.addr_offset) + sd.size <= img.size());
                size_t qp = 0u;
                while (qp + 8u <= sd.size) {
                    uint32_t qw0 = 0u, qw1 = 0u;
                    std::memcpy(&qw0, img.data() + sd.addr_offset + qp, 4u);
                    std::memcpy(&qw1, img.data() + sd.addr_offset + qp + 4u, 4u);
                    const uint32_t qop = (qw1 >> 24) & 0x1Fu;
                    if (((qw1 >> 30) & 1u) != 0u) ++out.swtc_count;
                    if (qop == ge::kQmanMsgLong && qp + 16u <= sd.size) {
                        uint64_t addr = 0ULL;
                        std::memcpy(&addr, img.data() + sd.addr_offset + qp + 8u, 8u);
                        if (addr == mon_arm_addr) {
                            ++out.mon_arm_count;
                        } else if (qw0 == 0x80000001u) {
                            ++out.sob_inc_count;
                            out.sob_inc_addrs.push_back(addr);
                        } else if (qw0 == 0u && addr >= sync_cfg.sm_base_addr &&
                                   addr < sync_cfg.sm_base_addr + 0x08000ULL) {
                            ++out.sob_reset_count;
                        }
                        qp += 16u;
                    } else if (qop == ge::kQmanWregBulk) {
                        qp += 8u + static_cast<size_t>(qw0 & 0xFFFFu) * 8u;
                    } else {
                        if (qop == ge::kQmanFence) ++out.fence_count;
                        qp += 8u;
                    }
                }
                CHECK(qp == sd.size);
            }
            pos += sizeof(sd);
        } else {
            CHECK(false);
            break;
        }
    }
    CHECK(pos == per_eng);
    return out;
}

void test_emit_update_recipe_base_pair() {
    CHECK(ge::kDynHbmQmanRecipeBaseIndex == 1u);

    ge::CommandStreamBuilder ccb;
    ccb.emit_update_recipe_base_pair(kValidHbmBase0, kValidHbmBase1, ge::kScalGroupMme);
    ccb.pad_to_256();
    CHECK(!ccb.has_error());

    const auto updates = decode_ccb_update_bases(ccb.bytes());
    CHECK(updates.size() == 1u);
    CHECK(updates[0].group == ge::kScalGroupMme);
    CHECK(updates[0].addrs[0] == kValidHbmBase0);
    CHECK(updates[0].addrs[1] == kValidHbmBase1);
    CHECK(updates[0].addrs[2] == kValidHbmBase0);

    // Existing emit_update_recipe_base0 must remain bit-identical to pair(base0, base0).
    ge::CommandStreamBuilder b0, bp;
    const uint8_t grp = ge::kScalGroupMme;
    b0.emit_update_recipe_base0(kValidHbmBase0, &grp, 1u);
    bp.emit_update_recipe_base_pair(kValidHbmBase0, kValidHbmBase0, &grp, 1u);
    CHECK(!b0.has_error() && !bp.has_error());
    CHECK(b0.bytes() == bp.bytes());
    std::printf("[PASS] (1) emit_update_recipe_base_pair encodes [base0, base1, base0]\n");
}

void test_hbm_va_validation() {
    std::string err;
    CHECK(ge::is_valid_g2_hbm_qman_va(kValidHbmBase1));
    CHECK(ge::validate_dyn_hbm_qman_va(kValidHbmBase1, &err));
    CHECK(ge::validate_dyn_hbm_qman_va(0x1001500000001000ULL, &err)); // ARC-on-HBM window

    // Reject 0, host_shared / PCIe PMMU, synthetic host pool, SRAM, unaligned, host-pool overlap.
    CHECK(!ge::validate_dyn_hbm_qman_va(0ULL, &err));
    CHECK(!ge::validate_dyn_hbm_qman_va(kHostSharedVa, &err));
    CHECK(!ge::validate_dyn_hbm_qman_va(kHostHpageVa, &err));
    CHECK(!ge::validate_dyn_hbm_qman_va(kSynthHostPoolVa, &err));
    CHECK(!ge::validate_dyn_hbm_qman_va(kSramVa, &err));
    CHECK(!ge::validate_dyn_hbm_qman_va(kValidHbmBase1 + 64u, &err)); // Not 256B-aligned
    CHECK(!ge::validate_dyn_hbm_qman_va(ge::kG2HbmVaSpaceEnd, &err)); // Exclusive end
    CHECK(!ge::validate_dyn_hbm_qman_va(kValidHbmBase1, &err, kValidHbmBase1, 4096ULL, 0ULL, 0ULL));

    // Pair validator: identical hi32 in HBM passes; HostEcbArena or different HBM hi32 fails closed!
    CHECK(ge::validate_dyn_hbm_qman_pair(kValidHbmBase0, kValidHbmBase1, &err));
    err.clear();
    CHECK(!ge::validate_dyn_hbm_qman_pair(kHostEcbArenaVa, kValidHbmBase1, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!ge::validate_dyn_hbm_qman_pair(kValidHbmBase0, kGlobalHbmDiffHi, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!ge::validate_dyn_hbm_qman_pair(kGlobalHbmDiffHi, kValidHbmBase1, &err));
    CHECK(!err.empty());
    std::printf("[PASS] (2) validate_dyn_hbm_qman_va & pair enforce HBM-only + identical hi32 invariant\n");
}

void test_compile_dyn_hbm_qman_chain() {
    ge::ChainSyncConfig sync_cfg{};
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    opts.mme_rw_qman_hbm_va = kValidHbmBase1;

    ge::ChainOpSpec tpc_patch{};
    tpc_patch.engine_group    = ge::kScalGroupTpc;
    tpc_patch.kind            = ge::ChainOpKind::kNormal;
    tpc_patch.flags           = ge::kChainOpExplicitSobSlots;
    tpc_patch.wait_sob_mask   = 0u;
    tpc_patch.signal_after    = true;
    tpc_patch.signal_sob_slot = 2u;
    tpc_patch.tpc             = make_dummy_tpc();

    ge::ChainOpSpec dyn_mme{};
    dyn_mme.engine_group    = ge::kScalGroupMme;
    dyn_mme.kind            = ge::ChainOpKind::kDynHbmQmanMme;
    dyn_mme.flags           = ge::kChainOpExplicitSobSlots;
    dyn_mme.wait_sob_mask   = (1u << 2u); // Wait on TPC SOB slot 2
    dyn_mme.signal_after    = true;
    dyn_mme.signal_sob_slot = 1u;         // Signal MME SOB slot 1
    dyn_mme.mme_engine_mask = 0x3u;       // Both MME engines 0 and 1
    dyn_mme.dyn_qman_off    = {0x0000u, 0x2000u};
    dyn_mme.dyn_qman_size   = {2048u, 3072u};

    ge::ChainOpSpec tpc_consume{};
    tpc_consume.engine_group    = ge::kScalGroupTpc;
    tpc_consume.kind            = ge::ChainOpKind::kNormal;
    tpc_consume.flags           = ge::kChainOpExplicitSobSlots;
    tpc_consume.wait_sob_mask   = (1u << (ge::ChainSyncConfig::kNumTpcSobs + 1u)); // Wait on MME SOB slot 1
    tpc_consume.signal_after    = true;
    tpc_consume.signal_sob_slot = 3u;
    tpc_consume.tpc             = make_dummy_tpc();

    ge::CompiledChainImages img{};
    std::string err;
    CHECK(ge::compile_chain_images({tpc_patch, dyn_mme, tpc_consume}, sync_cfg, opts, img, &err));
    CHECK(img.op_count == 3u);
    CHECK(img.tpc_op_count == 2u);
    CHECK(img.mme_op_count == 1u);
    CHECK(img.dyn_hbm_qman_count == 1u);
    CHECK(img.mme_rw_qman_hbm_va == kValidHbmBase1);
    CHECK(img.barrier_count == 2u);

    const uint64_t expected_mme_sob_addr = sync_cfg.sm_base_addr + 4ULL * sync_cfg.mme_sobs[1];
    for (uint32_t e = 0u; e < 2u; ++e) {
        const auto parsed = parse_mme_static_ecb(img.mme_img, img.mme_stat_chunks,
                                                 img.mme_eng_off_chunks, e, sync_cfg,
                                                 /*has_dyn_hbm_qman=*/true);
        // Expected order: [0] pre (addr_index=0: MON_ARM+FENCE3), [1] dyn (addr_index=1), [2] post (addr_index=0: MSG_LONG+reset+SWTC).
        CHECK(parsed.descs.size() == 3u);
        if (parsed.descs.size() == 3u) {
            CHECK(parsed.descs[0].cpu_index == e && parsed.descs[0].addr_index == 0u);
            CHECK(parsed.descs[1].cpu_index == e);
            CHECK(parsed.descs[1].addr_index == ge::kDynHbmQmanRecipeBaseIndex);
            CHECK(parsed.descs[1].addr_offset == dyn_mme.dyn_qman_off[e]);
            CHECK(parsed.descs[1].size == dyn_mme.dyn_qman_size[e]);
            CHECK(parsed.descs[2].cpu_index == e && parsed.descs[2].addr_index == 0u);
        }
        CHECK(parsed.mon_arm_count >= 1u);
        CHECK(parsed.fence_count >= 1u);
        CHECK(parsed.sob_inc_count == 1u);
        CHECK(!parsed.sob_inc_addrs.empty() && parsed.sob_inc_addrs[0] == expected_mme_sob_addr);
        CHECK(parsed.swtc_count == 1u);
        if (e == 0u) {
            CHECK(parsed.sob_reset_count == img.used_sobs.size());
        }
    }

    // Single-engine mask (engine 1 only) must emit addr_index==1 on engine 1 and only addr_index==0 SWTC NOP on engine 0.
    ge::ChainOpSpec eng1_only = dyn_mme;
    eng1_only.mme_engine_mask = 0x2u;
    eng1_only.dyn_qman_off    = {0u, 0x4000u};
    eng1_only.dyn_qman_size   = {0u, 1536u};
    ge::CompiledChainImages img1{};
    CHECK(ge::compile_chain_images({tpc_patch, eng1_only}, sync_cfg, opts, img1, &err));
    const auto p0 = parse_mme_static_ecb(img1.mme_img, img1.mme_stat_chunks, img1.mme_eng_off_chunks, 0u, sync_cfg, true);
    const auto p1 = parse_mme_static_ecb(img1.mme_img, img1.mme_stat_chunks, img1.mme_eng_off_chunks, 1u, sync_cfg, true);
    for (const auto& sd : p0.descs) {
        CHECK(sd.addr_index == 0u);
    }
    CHECK(p0.swtc_count == 1u);
    bool found_e1_dyn = false;
    for (const auto& sd : p1.descs) {
        if (sd.addr_index == ge::kDynHbmQmanRecipeBaseIndex) {
            found_e1_dyn = true;
            CHECK(sd.addr_offset == 0x4000u && sd.size == 1536u);
        } else {
            CHECK(sd.addr_index == 0u);
        }
    }
    CHECK(found_e1_dyn);
    CHECK(p1.swtc_count == 1u);

    // Non-dyn MME chains must retain addr_index == 1u unchanged for backward compatibility.
    const auto mres = make_mme_tmpl();
    CHECK(mres.ok);
    if (mres.ok) {
        ge::ChainOpSpec norm_mme{};
        norm_mme.engine_group = ge::kScalGroupMme;
        norm_mme.kind         = ge::ChainOpKind::kNormal;
        norm_mme.mme_tmpl     = &mres.tmpl;
        norm_mme.mme_addr_a   = kValidHbmBase0;
        norm_mme.mme_addr_b   = kValidHbmBase0 + 0x100000ULL;
        norm_mme.mme_addr_c   = kValidHbmBase0 + 0x200000ULL;
        ge::ChainBuildOptions norm_opts{};
        norm_opts.in_chain_sob_reset = true;
        ge::CompiledChainImages norm_img{};
        CHECK(ge::compile_chain_images({norm_mme}, sync_cfg, norm_opts, norm_img, &err));
        CHECK(norm_img.dyn_hbm_qman_count == 0u);
        const auto pn = parse_mme_static_ecb(norm_img.mme_img, norm_img.mme_stat_chunks,
                                             norm_img.mme_eng_off_chunks, 0u, sync_cfg,
                                             /*has_dyn_hbm_qman=*/false);
        CHECK(!pn.descs.empty());
        for (const auto& sd : pn.descs) {
            CHECK(sd.addr_index == 1u);
        }
    }
    std::printf("[PASS] (3) compile_chain_images emits addr_index=0/1 (dyn) & preserves addr_index=1 (non-dyn)\n");
}

void test_compile_fail_closed_rejections() {
    ge::ChainSyncConfig sync_cfg{};
    ge::ChainBuildOptions valid_opts{};
    valid_opts.mme_rw_qman_hbm_va = kValidHbmBase1;

    ge::ChainOpSpec base_op{};
    base_op.engine_group    = ge::kScalGroupMme;
    base_op.kind            = ge::ChainOpKind::kDynHbmQmanMme;
    base_op.wait_before     = ge::ChainBarrierMode::kNone;
    base_op.signal_after    = true;
    base_op.mme_engine_mask = 0x3u;
    base_op.dyn_qman_off    = {0x0000u, 0x2000u};
    base_op.dyn_qman_size   = {1024u, 1024u};

    auto expect_fail = [&](const ge::ChainOpSpec& op, const ge::ChainBuildOptions& opts) {
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
        CHECK(!err.empty());
    };

    // Size >= 8192 (hardware EngCmdStaticDescV2::size limit is 13-bit: max 8191, max 8B-aligned = 8184).
    {
        auto op = base_op;
        op.dyn_qman_size[0] = 8192u;
        expect_fail(op, valid_opts);
    }
    {
        auto op = base_op;
        op.dyn_qman_size[1] = 16384u;
        expect_fail(op, valid_opts);
    }
    // Size == 0 or non-8B-aligned.
    {
        auto op = base_op;
        op.dyn_qman_size[0] = 0u;
        expect_fail(op, valid_opts);
    }
    {
        auto op = base_op;
        op.dyn_qman_size[0] = 1028u;
        expect_fail(op, valid_opts);
    }
    // Non-256B-aligned offset.
    {
        auto op = base_op;
        op.dyn_qman_off[1] = 128u;
        expect_fail(op, valid_opts);
    }
    // Invalid engine mask (0 or out-of-range bit 2).
    {
        auto op = base_op;
        op.mme_engine_mask = 0u;
        expect_fail(op, valid_opts);
    }
    {
        auto op = base_op;
        op.mme_engine_mask = 0x4u;
        expect_fail(op, valid_opts);
    }
    // Wrong engine_group.
    {
        auto op = base_op;
        op.engine_group = ge::kScalGroupTpc;
        expect_fail(op, valid_opts);
    }
    // mme_rw_qman_hbm_va == 0.
    {
        auto opts = valid_opts;
        opts.mme_rw_qman_hbm_va = 0ULL;
        expect_fail(base_op, opts);
    }
    // mme_rw_qman_hbm_va in host_shared / PCIe VA range (DMAR fault guard!).
    {
        auto opts = valid_opts;
        opts.mme_rw_qman_hbm_va = kHostSharedVa;
        expect_fail(base_op, opts);
    }
    // mme_rw_qman_hbm_va in low synthetic host-pool VA range.
    {
        auto opts = valid_opts;
        opts.mme_rw_qman_hbm_va = kSynthHostPoolVa;
        expect_fail(base_op, opts);
    }
    // Boundary acceptance: 8184 B (max 8B-aligned < 8192) must pass!
    {
        auto op = base_op;
        op.dyn_qman_size = {8184u, 8184u};
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(ge::compile_chain_images({op}, sync_cfg, valid_opts, out, &err));
    }
    std::printf("[PASS] (4) kDynHbmQmanMme fail-closed rejections verified\n");
}

void test_prepared_chain_single_ccb_recipe_base1() {
    ge::PreparedChain ch{};
    ch.op_count           = 2u;
    ch.tpc_op_count       = 1u;
    ch.mme_op_count       = 1u;
    ch.dyn_hbm_qman_count = 1u;
    ch.in_chain_sob_reset = true;
    ch.tpc_exec_dev_va    = kHostEcbArenaVa;
    ch.tpc_dyn_core_addr  = 0x41000000u;
    ch.tpc_stat_chunks    = 1u;
    ch.tpc_eng_off_chunks = 1u;
    ch.tpc_image_bytes    = 4096u;
    ch.mme_exec_dev_va    = kValidHbmBase0 + 0x10000ULL;
    ch.mme_rw_qman_hbm_va = kValidHbmBase1;
    ch.mme_dyn_core_addr  = 0x41010000u;
    ch.mme_stat_chunks    = 1u;
    ch.mme_eng_off_chunks = 1u;
    ch.mme_image_bytes    = 4096u;

    ge::CommandStreamBuilder ccb;
    std::string err;
    CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, &err));
    const auto updates = decode_ccb_update_bases(ccb.bytes());
    CHECK(updates.size() == 2u);
    if (updates.size() == 2u) {
        CHECK(updates[0].group == ge::kScalGroupTpc);
        CHECK(updates[0].addrs[0] == ch.tpc_exec_dev_va);
        CHECK(updates[0].addrs[1] == ch.tpc_exec_dev_va);
        CHECK(updates[0].addrs[2] == ch.tpc_exec_dev_va);
        CHECK(updates[1].group == ge::kScalGroupMme);
        CHECK(updates[1].addrs[0] == ch.mme_exec_dev_va);
        CHECK(updates[1].addrs[1] == kValidHbmBase1);
        CHECK(updates[1].addrs[2] == ch.mme_exec_dev_va);
    }

    // Reject mme_rw_qman_hbm_va == 0 when dyn_hbm_qman_count > 0.
    {
        auto bad = ch;
        bad.mme_rw_qman_hbm_va = 0ULL;
        err.clear();
        CHECK(!ge::build_prepared_chain_single_ccb(bad, 0u, 36u, 256u, ccb, &err));
        CHECK(!err.empty());
    }
    // Reject host_shared PCIe VA on PreparedChain::mme_rw_qman_hbm_va.
    {
        auto bad = ch;
        bad.mme_rw_qman_hbm_va = kHostSharedVa;
        err.clear();
        CHECK(!ge::build_prepared_chain_single_ccb(bad, 0u, 36u, 256u, ccb, &err));
        CHECK(!err.empty());
    }
    // Reject HostEcbArena (0xfff07800_...) mme_exec_dev_va paired with hbm_shared (0x10016001_...) qman_hbm_va!
    {
        auto bad = ch;
        bad.mme_exec_dev_va = kHostEcbArenaVa;
        err.clear();
        CHECK(!ge::build_prepared_chain_single_ccb(bad, 0u, 36u, 256u, ccb, &err));
        CHECK(!err.empty());
    }
    // Reject mismatched HBM hi32 (hbm_shared 0x10016001_... vs global_hbm 0x10016016_...)!
    {
        auto bad = ch;
        bad.mme_rw_qman_hbm_va = kGlobalHbmDiffHi;
        err.clear();
        CHECK(!ge::build_prepared_chain_single_ccb(bad, 0u, 36u, 256u, ccb, &err));
        CHECK(!err.empty());
    }
    std::printf("[PASS] (5) build_prepared_chain_single_ccb binds [base0, base1, base0] & enforces CQ_PTR_HI_4\n");
}

void test_dyn_hbm_qman_stage_template_builder() {
    const auto mres = make_mme_tmpl();
    CHECK(mres.ok);
    if (!mres.ok) return;

    ge::DynHbmQmanStageConfig cfg{};
    cfg.mme_tmpl            = &mres.tmpl;
    cfg.engine_id           = 0u;
    cfg.num_patch_slots     = 16u;
    cfg.include_entry_fence = true;
    cfg.msg_long_addr       = 0x1000007FFC300000ULL + 4ULL * 2558ULL;
    cfg.msg_long_value      = 0x80000001u;
    cfg.finish_eng_barrier  = true;
    cfg.finish_swtc         = false;

    ge::DynHbmQmanStageTemplate st{};
    std::string err;
    CHECK(ge::build_dyn_hbm_qman_stage_template(cfg, st, &err));
    CHECK(st.valid());
    CHECK(st.size_bytes() < 8192u);
    CHECK((st.size_bytes() & 7u) == 0u);
    CHECK(st.entry_fence_offset == 0u);
    CHECK(st.wreg_bulk_offset == sizeof(ge::QmanPacketFence));
    CHECK(st.pad_bytes >= ge::kDynHbmQmanPrefetchPadBytes);
    CHECK((st.slots_base_offset % ge::kDynHbmQmanSlotBytes) == 0u);
    CHECK(st.slot_offsets.size() == 16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        CHECK(st.slot_offsets[i] == st.slots_base_offset + i * ge::kDynHbmQmanSlotBytes);
    }

    // Verify exact QMAN packet encoding at every recorded offset.
    {
        ge::QmanPacketFence f{};
        std::memcpy(&f, st.bytes.data() + st.entry_fence_offset, sizeof(f));
        CHECK(f.opcode == ge::kQmanFence);
        CHECK(f.id == 3u && f.target_val == 1u && f.dec_val == 1u);
    }
    {
        ge::QmanPacketWregBulkHdr wb{};
        std::memcpy(&wb, st.bytes.data() + st.wreg_bulk_offset, sizeof(wb));
        CHECK(wb.opcode == ge::kQmanWregBulk);
        CHECK(wb.reg_offset == ge::kRegMmeBaseAddrCout1Lo);
        CHECK(wb.size64 == 91u);
        uint32_t dw80 = 0u;
        std::memcpy(&dw80, st.bytes.data() + st.wreg_bulk_offset + sizeof(wb) + 80u * 4u, sizeof(dw80));
        CHECK((dw80 & (0x40u | 0x4000u | 0x20000u)) == 0u);
    }
    {
        // Every 8B packet inside pad and all 16 x 64B slots must be valid QmanPacketNop.
        const size_t nops_start = st.pad_offset;
        const size_t nops_end   = st.slots_base_offset + 16u * ge::kDynHbmQmanSlotBytes;
        for (size_t off = nops_start; off < nops_end; off += sizeof(ge::QmanPacketNop)) {
            ge::QmanPacketNop n{};
            std::memcpy(&n, st.bytes.data() + off, sizeof(n));
            CHECK(n.opcode == ge::kQmanNop && n.swtc == 0u);
        }
    }
    {
        ge::QmanPacketMsgLong ml{};
        std::memcpy(&ml, st.bytes.data() + st.msg_long_offset, sizeof(ml));
        CHECK(ml.opcode == ge::kQmanMsgLong);
        CHECK(ml.addr == cfg.msg_long_addr && ml.value == cfg.msg_long_value);
        CHECK(ml.eng_barrier == 1u && ml.msg_barrier == 1u && ml.swtc == 0u);
    }
    {
        ge::QmanPacketNop fin{};
        std::memcpy(&fin, st.bytes.data() + st.finish_offset, sizeof(fin));
        CHECK(fin.opcode == ge::kQmanNop && fin.eng_barrier == 1u && fin.msg_barrier == 1u && fin.swtc == 0u);
        CHECK(st.finish_offset + sizeof(fin) == st.size_bytes());
    }

    // Fail closed if num_patch_slots pushes stage size >= 8192 bytes.
    auto over_cfg = cfg;
    over_cfg.num_patch_slots = 128u;
    ge::DynHbmQmanStageTemplate bad_st{};
    err.clear();
    CHECK(!ge::build_dyn_hbm_qman_stage_template(over_cfg, bad_st, &err));
    CHECK(!err.empty());
    std::printf("[PASS] (6) build_dyn_hbm_qman_stage_template layout & <8192 B guard verified\n");
}

} // namespace

int main() {
    test_emit_update_recipe_base_pair();
    test_hbm_va_validation();
    test_compile_dyn_hbm_qman_chain();
    test_compile_fail_closed_rejections();
    test_prepared_chain_single_ccb_recipe_base1();
    test_dyn_hbm_qman_stage_template_builder();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
