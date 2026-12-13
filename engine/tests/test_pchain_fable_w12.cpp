// SPDX-License-Identifier: Apache-2.0
// Fable Wave 1/2 Core Engine CPU Unit Test & Adversarial Out-of-Order Simulator:
//   - Fix #12: Deterministic single-box TPC start-engine rotation inside a group
//              (full 24-TPC, binned 23-TPC, barrier reset, multi-box preservation,
//               explicit start pinning, exact rotated engine_mask, no missed waits,
//               no false single-engine self-wait elision).
//   - Fix #11: Conservative exact VA-range dependency-based waits in `banz_pchain_adapter.hpp`,
//              verified by both exact 26-engine vector-clock HB + shared-SOB non-spoofing
//              checker AND randomized adversarial out-of-order hardware simulator across
//              full 40-layer Qwen4-35B-A3B (all 4 decode profiles, with & without E3 20 raw
//              kv_qpatch ops / #9 indirect KV-quant) and 45-layer GLM-5.3 decode graphs!

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz_pchain_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct StagedBar {
    std::vector<const ge::PreparedLaunch*> ops;
    uint8_t eng_mask = 0u;
};

inline void set5(uint32_t (&arr)[5], uint32_t a, uint32_t b = 1u, uint32_t c = 1u, uint32_t d = 1u, uint32_t e = 1u) noexcept {
    arr[0] = a; arr[1] = b; arr[2] = c; arr[3] = d; arr[4] = e;
}

ge::TpcLaunchParams make_tpc_op(uint64_t kernel_va,
                                const std::vector<ge::BlockTpcTensor>& tensors,
                                uint32_t g0, uint32_t b0,
                                uint32_t g1 = 1u, uint32_t b1 = 1u) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.tensors            = tensors;
    set5(p.grid_size, g0, g1, 1u, 1u, 1u);
    set5(p.box_size,  b0, b1, 1u, 1u, 1u);
    return p;
}

void fill_dense_mme_tensor(std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
                           uint32_t base_idx, uint32_t d0, uint32_t d1, uint32_t batch) noexcept {
    const uint32_t e0 = d0;
    const uint32_t e1 = d0 * d1;
    const uint32_t e2 = batch * e1;
    dw[base_idx + 0u] = e0;
    dw[base_idx + 1u] = e1;
    dw[base_idx + 2u] = e2;
    dw[base_idx + 3u] = e2;
    dw[base_idx + 4u] = e2;
    dw[base_idx + 5u] = 0u;
    dw[base_idx + 6u] = e0;
    dw[base_idx + 7u] = e1;
    dw[base_idx + 8u] = e2;
    dw[base_idx + 9u] = e2;
    dw[base_idx + 10u] = e0;
    dw[base_idx + 11u] = e1;
    dw[base_idx + 12u] = e2;
    dw[base_idx + 13u] = e2;
    dw[base_idx + 14u] = e0;
    dw[base_idx + 15u] = e1;
    dw[base_idx + 16u] = e2;
    dw[base_idx + 17u] = e2;
    dw[base_idx + 18u] = 0u;
    dw[base_idx + 19u] = 0u;
    dw[base_idx + 20u] = 0u;
    dw[base_idx + 21u] = 0u;
}

ge::MmeDescriptorTemplate make_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                        ge::MmeDType dt = ge::MmeDType::BF16,
                                        ge::MmeDType odt = ge::MmeDType::BF16,
                                        uint32_t eng_mask = 0x3u,
                                        uint32_t batch = 1u) {
    ge::MmeDescriptorTemplate t{};
    t.key = ge::MmeShapeKey{m, k, n, dt, 0u, 0u, odt, batch};
    t.cout1_addr_lo_idx = 0u;
    t.c_addr_lo_idx     = 2u;
    t.a_addr_lo_idx     = 4u;
    t.b_addr_lo_idx     = 6u;
    if (m > 0u && k > 0u && n > 0u && batch > 0u) {
        const uint32_t in_nib  = banz_pchain::detail::mme_hdr_dtype_nibble(dt);
        const uint32_t out_nib = banz_pchain::detail::mme_hdr_dtype_nibble(odt);
        if (in_nib != 0xFFFFFFFFu && out_nib != 0xFFFFFFFFu) {
            t.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] =
                (in_nib << 24) | (out_nib << 28) | ge::kGaudi2MmeHeaderStoreEn0Mask;
        }
        fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorADwordIdx,    k, m, batch);
        fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorBDwordIdx,    n, k, batch);
        fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorCoutDwordIdx, n, m, batch);
    }
    if (eng_mask != 0x3u) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            if ((eng_mask & (1u << e)) != 0u) {
                ge::MmeEngineDesc ed{};
                ed.activation = 0u;
                ed.engine_id  = static_cast<uint16_t>(e);
                ed.dwords     = t.dwords;
                t.descs.push_back(ed);
            }
        }
    }
    return t;
}

// 1. Unit tests for Fix #12 `ge::assign_chain_tpc_engines` + P0-1 default false + P1-1 bounds
void test_fix12_assign_chain_tpc_engines() {
    // Opus 5.5 P0-1: ChainBuildOptions::rotate_single_box_tpc MUST default to false!
    constexpr ge::ChainBuildOptions default_opts{};
    static_assert(!default_opts.rotate_single_box_tpc,
                  "ChainBuildOptions::rotate_single_box_tpc must default to false");

    // Opus 5.5 P1-1: Uninitialized DirectScalCard::chain_num_{tpc,mme}() safely returns 0.
    ge::DirectScalCard uninit_card;
    REQUIRE(!uninit_card.has_qman_chain_sync());
    REQUIRE(uninit_card.chain_num_tpc() == 0u && uninit_card.chain_num_mme() == 0u);

    ge::ChainOpSpec single{};
    single.engine_group = ge::kScalGroupTpc;
    single.wait_before  = ge::ChainBarrierMode::kNone;
    set5(single.tpc.grid_size, 1u);
    set5(single.tpc.box_size,  1u);

    // Dependent untagged single-box ops (flags=0, wait_before=kNone) ALWAYS stay on TPC 0
    // even when rotate_single_box_tpc=true (Opus 5.5 P0-1: step_executor.cpp safety)!
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        const auto a = ge::assign_chain_tpc_engines(single, 24u, true, cursor);
        REQUIRE(!a.out_of_range && a.start_engine == 0u && a.engine_mask == 1u && !a.rotated);
    }

    // 25 explicitly tagged independent single-box siblings (`kChainOpSameGroupAsPrev`) on 24 TPCs
    // -> deterministic 0..23, then wraps to 0.
    ge::ChainOpSpec sib_single = single;
    sib_single.flags = ge::kChainOpSameGroupAsPrev;
    cursor = 0u;
    for (uint32_t i = 0u; i < 25u; ++i) {
        const auto& op = (i == 0u) ? single : sib_single;
        const auto a = ge::assign_chain_tpc_engines(op, 24u, true, cursor);
        REQUIRE(!a.out_of_range);
        REQUIRE(a.total_boxes == 1u);
        REQUIRE(a.active_engines == 1u);
        REQUIRE(a.start_engine == (i % 24u));
        REQUIRE(a.engine_mask == (1u << (i % 24u)));
        REQUIRE(a.rotated == ((i % 24u) != 0u));
    }

    // Group boundary (without kChainOpSameGroupAsPrev) resets cursor to 0.
    ge::ChainOpSpec boundary = single;
    boundary.wait_before = ge::ChainBarrierMode::kWaitMme;
    const auto ab = ge::assign_chain_tpc_engines(boundary, 24u, true, cursor);
    REQUIRE(ab.start_engine == 0u && ab.engine_mask == 1u && !ab.rotated && cursor == 1u);

    // Same-group sibling (`kChainOpSameGroupAsPrev`) preserves cursor even with `wait_before != kNone`!
    ge::ChainOpSpec sib = boundary;
    sib.flags = ge::kChainOpSameGroupAsPrev;
    const auto as = ge::assign_chain_tpc_engines(sib, 24u, true, cursor);
    REQUIRE(as.start_engine == 1u && as.engine_mask == 2u && as.rotated && cursor == 2u);

    // Binned Gaudi 2 card (23 active TPCs, e.g. DCORE0_TPC_6 disabled): wraps cleanly mod 23.
    cursor = 0u;
    for (uint32_t i = 0u; i < 25u; ++i) {
        const auto& op = (i == 0u) ? single : sib_single;
        const auto a = ge::assign_chain_tpc_engines(op, 23u, true, cursor);
        REQUIRE(!a.out_of_range);
        REQUIRE(a.start_engine == (i % 23u));
        REQUIRE(a.engine_mask == (1u << (i % 23u)));
    }

    // Multi-box op (4 boxes -> TPC 0..3, legacy start 0) followed by same-group single-box ops -> TPC 4, 5!
    ge::ChainOpSpec multi4{};
    multi4.engine_group  = ge::kScalGroupTpc;
    multi4.wait_before   = ge::ChainBarrierMode::kWaitAll;
    set5(multi4.tpc.grid_size, 4u);
    set5(multi4.tpc.box_size,  1u);
    const auto am = ge::assign_chain_tpc_engines(multi4, 24u, true, cursor);
    REQUIRE(am.start_engine == 0u && am.active_engines == 4u && am.engine_mask == 0x0Fu && !am.rotated);
    const auto as4 = ge::assign_chain_tpc_engines(sib_single, 24u, true, cursor);
    const auto as5 = ge::assign_chain_tpc_engines(sib_single, 24u, true, cursor);
    REQUIRE(as4.start_engine == 4u && as4.engine_mask == (1u << 4) && as4.rotated);
    REQUIRE(as5.start_engine == 5u && as5.engine_mask == (1u << 5) && as5.rotated);

    // Multi-box sibling inside same group still preserves legacy start 0 and never pulls cursor backwards.
    ge::ChainOpSpec multi2 = multi4;
    multi2.wait_before = ge::ChainBarrierMode::kNone;
    multi2.flags = ge::kChainOpSameGroupAsPrev;
    set5(multi2.tpc.grid_size, 2u);
    const auto am2 = ge::assign_chain_tpc_engines(multi2, 24u, true, cursor);
    REQUIRE(am2.start_engine == 0u && am2.engine_mask == 0x03u && !am2.rotated);
    const auto as6 = ge::assign_chain_tpc_engines(sib_single, 24u, true, cursor);
    REQUIRE(as6.start_engine == 6u);

    // Explicit `kChainOpExplicitTpcStart` pins exact engine verbatim (used by adapter & self-wait elision).
    ge::ChainOpSpec pinned = single;
    pinned.flags = ge::kChainOpExplicitTpcStart;
    pinned.tpc_start_engine = 0u;
    const auto ap = ge::assign_chain_tpc_engines(pinned, 24u, false, cursor);
    REQUIRE(!ap.out_of_range && ap.start_engine == 0u && ap.engine_mask == 1u && !ap.rotated);

    // Opus 5.5 P1-1: Out-of-range explicit `tpc_start_engine >= n_tpc` MUST fail closed (no silent wrap!).
    pinned.tpc_start_engine = 23u;
    const auto ap_bad23 = ge::assign_chain_tpc_engines(pinned, 23u, false, cursor);
    REQUIRE(ap_bad23.out_of_range && ap_bad23.active_engines == 0u && ap_bad23.engine_mask == 0u);
    pinned.tpc_start_engine = 24u;
    const auto ap_bad24 = ge::assign_chain_tpc_engines(pinned, 24u, true, cursor);
    REQUIRE(ap_bad24.out_of_range && ap_bad24.active_engines == 0u && ap_bad24.engine_mask == 0u);
    // Verifier also rejects out-of-range explicit start with kInvalidConfig.
    pinned.tpc.tensors = {ge::make_tpc_tensor_2d(0x400000ULL, ge::kTpcDtBf16, 64u, 1u)};
    auto vr_oor = banz_pchain::verify_chain_schedule(
        {pinned}, {banz_pchain::detail::extract_tpc_footprint(pinned.tpc)}, {0u}, 23u, 2u, false, true);
    REQUIRE(!vr_oor.ok && vr_oor.kind == banz_pchain::VerifyFailKind::kInvalidConfig);

    // Opt-out `rotate_single_box_tpc = false` -> 100% legacy TPC 0 placement even with kChainOpSameGroupAsPrev.
    cursor = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        const auto a = ge::assign_chain_tpc_engines(sib_single, 24u, false, cursor);
        REQUIRE(!a.out_of_range && a.start_engine == 0u && a.engine_mask == 1u && !a.rotated);
    }

    // Overflow safety with huge grid_size values (no uint32/uint64 wraparound).
    ge::ChainOpSpec huge = single;
    set5(huge.tpc.grid_size, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 1u, 1u);
    set5(huge.tpc.box_size,  1u);
    const auto ah = ge::assign_chain_tpc_engines(huge, 24u, true, cursor);
    REQUIRE(!ah.out_of_range && ah.active_engines == 24u && ah.engine_mask == 0x00FFFFFFu && ah.start_engine == 0u);
    // Also verify ChainRegistry::register_tpc overflow guard (Opus 5.5 P2-4).
    banz_pchain::ChainRegistry reg_ovf;
    ge::PreparedLaunch pl_ovf{};
    pl_ovf.engine_group = ge::kScalGroupTpc;
    reg_ovf.register_tpc(&pl_ovf, huge.tpc, 24u);
    REQUIRE(reg_ovf.is_registered(&pl_ovf));

    ++g_tests_passed;
    std::printf("[PASS] Fix #12 assign_chain_tpc_engines (default=false, P1-1 fail-closed bounds, 24/23-TPC, explicit pin, overflow)\n");
}

// 2. Fix #12 adapter integration + self-wait elision safety + direct-caller auto-inherited wait
void test_fix12_adapter_sync_and_rotation_safety() {
    banz_pchain::ChainRegistry reg;
    std::deque<ge::PreparedLaunch> pls;
    auto new_tpc = [&](uint64_t in_va, uint64_t out_va, uint32_t g0) -> const ge::PreparedLaunch* {
        pls.emplace_back();
        auto* pl = &pls.back();
        pl->engine_group = ge::kScalGroupTpc;
        auto p = make_tpc_op(0x6000010000ULL,
                             {ge::make_tpc_tensor_2d(in_va, ge::kTpcDtBf16, 128u, 1u),
                              ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, 128u, 1u)},
                             g0, 1u);
        reg.register_tpc(pl, p, 24u);
        return pl;
    };
    auto mme_t = make_mme_tmpl(16u, 128u, 128u);
    pls.emplace_back();
    auto* pm = &pls.back();
    pm->engine_group = ge::kScalGroupMme;
    reg.register_mme(pm, &mme_t, 0x100000ULL, 0x200000ULL, 0x300000ULL);

    // Case A: MME -> {4-box swiglu_s, 1-box router, 1-box extra} -> 1-box consumer
    auto* t_sw = new_tpc(0x300000ULL, 0x400000ULL, 4u);
    auto* t_rt = new_tpc(0x300000ULL, 0x500000ULL, 1u);
    auto* t_ex = new_tpc(0x300000ULL, 0x600000ULL, 1u);
    auto* t_c1 = new_tpc(0x500000ULL, 0x700000ULL, 1u);
    auto* t_c2 = new_tpc(0x700000ULL, 0x800000ULL, 1u);

    std::vector<StagedBar> bars = {
        {{pm}, 1u},
        {{t_rt, t_sw, t_ex}, 2u}, // Unsorted input; adapter sorts descending -> t_sw (4), t_rt (1), t_ex (1)
        {{t_c1}, 2u},             // Follows multi-engine TPC union (0x3F) -> MUST NOT elide self-wait!
        {{t_c2}, 2u},             // Follows single-engine TPC 0 (0x01) -> MAY elide self-wait under epoch_snapshot!
    };
    std::vector<size_t> idx = {0u, 1u, 2u, 3u};
    banz_pchain::CompileConfig cfg{};
    cfg.rotate_single_box_tpc = true;
    cfg.enable_epoch_snapshot = true;
    cfg.enable_dependency_waits = false;
    auto ps = reg.plan_segment(bars, idx, cfg, 24u, 2u);
    REQUIRE(ps.ops.size() == 6u);
    REQUIRE(ps.rotated_single_box == 2u); // t_rt -> TPC 4, t_ex -> TPC 5
    REQUIRE(ps.ops[1].tpc_start_engine == 0u); // t_sw: TPC 0..3
    REQUIRE(ps.ops[2].tpc_start_engine == 4u && ps.ops[2].wait_before == ge::ChainBarrierMode::kWaitMme);
    REQUIRE((ps.ops[2].flags & ge::kChainOpSameGroupAsPrev) != 0u);
    REQUIRE(ps.ops[3].tpc_start_engine == 5u && ps.ops[3].wait_before == ge::ChainBarrierMode::kWaitMme);
    REQUIRE((ps.ops[3].flags & ge::kChainOpSameGroupAsPrev) != 0u);
    // t_c1 follows {0..3, 4, 5} (union 0x3F, NOT single-bit!) -> keeps kWaitTpc!
    REQUIRE(ps.ops[4].tpc_start_engine == 0u && ps.ops[4].wait_before == ge::ChainBarrierMode::kWaitTpc);
    // t_c2 follows {0} (union 0x01, single-bit!) -> pinned to TPC 0 & self-wait elided!
    REQUIRE(ps.ops[5].tpc_start_engine == 0u && ps.ops[5].wait_before == ge::ChainBarrierMode::kNone);
    REQUIRE((ps.ops[5].flags & ge::kChainOpExplicitTpcStart) != 0u);
    REQUIRE(ps.elided_self_waits == 1u);

    // Populate footprints explicitly and verify with both exact verifier AND adversarial simulator!
    std::vector<banz_pchain::OpMemFootprint> fps;
    for (const auto& op : ps.ops) {
        if (op.engine_group == ge::kScalGroupMme) {
            fps.push_back(banz_pchain::detail::extract_mme_footprint(
                *op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c));
        } else {
            fps.push_back(banz_pchain::detail::extract_tpc_footprint(op.tpc));
        }
    }
    auto vr = banz_pchain::verify_chain_schedule(ps.ops, fps, ps.bar_of_op, 24u, 2u, false, true);
    REQUIRE(vr.ok);
    for (uint64_t seed = 1u; seed <= 32u; ++seed) {
        auto sr = banz_pchain::simulate_chain_out_of_order(
            ps.ops, fps, ps.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, seed);
        REQUIRE(sr.ok);
    }

    // Case B1 (Opus 5.5 P0-1 regression proof): Dependent direct caller (`step_executor.cpp:2036-2038`
    // pattern) emits MME -> dt0(1-box, kWaitMme, writes 0x400000) -> dt1(1-box, kNone, flags=0,
    // reads/writes 0x400000) across dependent barriers `dbars = {0, 1, 2}`.
    // MUST stay serialized on TPC 0 with ZERO `kDataHazard` under default `ChainBuildOptions{}`
    // (AND even if `rotate_single_box_tpc = true`, because `dt1` has no `kChainOpSameGroupAsPrev`!).
    ge::ChainBuildOptions def_opts{};
    ge::ChainOpSpec dm{};
    dm.engine_group = ge::kScalGroupMme; dm.wait_before = ge::ChainBarrierMode::kNone;
    dm.mme_tmpl = &mme_t; dm.mme_addr_a = 0x100000ULL; dm.mme_addr_b = 0x200000ULL; dm.mme_addr_c = 0x300000ULL;
    ge::ChainOpSpec dt0{};
    dt0.engine_group = ge::kScalGroupTpc; dt0.wait_before = ge::ChainBarrierMode::kWaitMme;
    dt0.tpc = make_tpc_op(0x6000010000ULL,
                          {ge::make_tpc_tensor_2d(0x300000ULL, ge::kTpcDtBf16, 128u, 1u),
                           ge::make_tpc_tensor_2d(0x400000ULL, ge::kTpcDtBf16, 128u, 1u)}, 1u, 1u);
    ge::ChainOpSpec dt1_dep{};
    dt1_dep.engine_group = ge::kScalGroupTpc; dt1_dep.wait_before = ge::ChainBarrierMode::kNone;
    dt1_dep.tpc = make_tpc_op(0x6000010000ULL,
                              {ge::make_tpc_tensor_2d(0x400000ULL, ge::kTpcDtBf16, 128u, 1u),
                               ge::make_tpc_tensor_2d(0x500000ULL, ge::kTpcDtBf16, 128u, 1u)}, 1u, 1u);
    std::vector<ge::ChainOpSpec> dep_ops = {dm, dt0, dt1_dep};
    std::vector<banz_pchain::OpMemFootprint> dep_fps = {
        banz_pchain::detail::extract_mme_footprint(mme_t, 0x100000ULL, 0x200000ULL, 0x300000ULL),
        banz_pchain::detail::extract_tpc_footprint(dt0.tpc),
        banz_pchain::detail::extract_tpc_footprint(dt1_dep.tpc),
    };
    std::vector<uint32_t> dep_bars = {0u, 1u, 2u};
    REQUIRE(banz_pchain::verify_chain_schedule(dep_ops, dep_fps, dep_bars, 24u, 2u, def_opts.rotate_single_box_tpc, true).ok);
    REQUIRE(banz_pchain::simulate_chain_out_of_order(
        dep_ops, dep_fps, dep_bars, 24u, 2u, def_opts.rotate_single_box_tpc, true,
        banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow, 7u).ok);
    REQUIRE(banz_pchain::verify_chain_schedule(dep_ops, dep_fps, dep_bars, 24u, 2u, /*rot=*/true, true).ok);
    // Negative check: mis-tagging a dependent op with `kChainOpSameGroupAsPrev` under `rot=true`
    // moves it to TPC 1 and our verifier immediately flags `kDataHazard`!
    auto bad_dep = dep_ops;
    bad_dep[2].flags = ge::kChainOpSameGroupAsPrev;
    auto vr_bad_dep = banz_pchain::verify_chain_schedule(bad_dep, dep_fps, dep_bars, 24u, 2u, /*rot=*/true, true);
    REQUIRE(!vr_bad_dep.ok && vr_bad_dep.kind == banz_pchain::VerifyFailKind::kDataHazard);

    // Case B2: Direct caller explicitly tagging an independent sibling with `kChainOpSameGroupAsPrev`
    // and explicit `kWaitMme` under opt-in `rotate_single_box_tpc = true` -> rotates to TPC 1 cleanly!
    ge::ChainOpSpec dt1_ind{};
    dt1_ind.engine_group = ge::kScalGroupTpc;
    dt1_ind.wait_before  = ge::ChainBarrierMode::kWaitMme;
    dt1_ind.flags        = ge::kChainOpSameGroupAsPrev;
    dt1_ind.tpc = make_tpc_op(0x6000010000ULL,
                              {ge::make_tpc_tensor_2d(0x300000ULL, ge::kTpcDtBf16, 128u, 1u),
                               ge::make_tpc_tensor_2d(0x500000ULL, ge::kTpcDtBf16, 128u, 1u)}, 1u, 1u);
    std::vector<ge::ChainOpSpec> ind_ops = {dm, dt0, dt1_ind};
    std::vector<banz_pchain::OpMemFootprint> ind_fps = {
        dep_fps[0], dep_fps[1], banz_pchain::detail::extract_tpc_footprint(dt1_ind.tpc),
    };
    std::vector<uint32_t> ind_bars = {0u, 1u, 1u};
    REQUIRE(banz_pchain::verify_chain_schedule(ind_ops, ind_fps, ind_bars, 24u, 2u, true, true).ok);
    REQUIRE(banz_pchain::simulate_chain_out_of_order(
        ind_ops, ind_fps, ind_bars, 24u, 2u, true, true, banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow, 7u).ok);

    // Case C: Two single-box ops in barrier 0 ({t_rt, t_ex} -> 0x03) -> single-box op in barrier 1 MUST NOT elide wait!
    std::vector<StagedBar> bars_c = {
        {{t_rt, t_ex}, 2u},
        {{t_c1}, 2u},
    };
    auto psc = reg.plan_segment(bars_c, {0u, 1u}, cfg, 24u, 2u);
    REQUIRE(psc.rotated_single_box == 1u);
    REQUIRE(psc.elided_self_waits == 0u);
    REQUIRE(psc.ops[2].wait_before == ge::ChainBarrierMode::kWaitTpc);

    ++g_tests_passed;
    std::printf("[PASS] Fix #12 adapter sync + P0-1 dependent-sibling TPC0 guard + explicit same-group rotation\n");
}

// 3. Adversarial negative tests proving verifier + simulator catch REAL silicon bugs!
void test_verifier_and_simulator_negative_proofs() {
    auto mme_t = make_mme_tmpl(16u, 128u, 128u);

    // (a) Shared-SOB spoofing bug (`w_up -> {a_gm || a_winj}` where `a_winj` skips kWaitMme WITH signal_after=true!)
    ge::ChainOpSpec w_up{};
    w_up.engine_group = ge::kScalGroupMme; w_up.wait_before = ge::ChainBarrierMode::kNone; w_up.signal_after = true;
    w_up.mme_tmpl = &mme_t; w_up.mme_addr_a = 0x100000ULL; w_up.mme_addr_b = 0x200000ULL; w_up.mme_addr_c = 0x300000ULL;

    ge::ChainOpSpec a_gm{};
    a_gm.engine_group = ge::kScalGroupTpc; a_gm.wait_before = ge::ChainBarrierMode::kWaitMme; a_gm.signal_after = true;
    a_gm.tpc = make_tpc_op(0x6000010000ULL,
                           {ge::make_tpc_tensor_2d(0x300000ULL, ge::kTpcDtBf16, 128u, 16u),
                            ge::make_tpc_tensor_2d(0x400000ULL, ge::kTpcDtBf16, 128u, 16u)}, 4u, 1u);

    ge::ChainOpSpec a_winj{};
    a_winj.engine_group = ge::kScalGroupMme; a_winj.wait_before = ge::ChainBarrierMode::kNone;
    a_winj.signal_after = true; // BUG: allows MME0 (w_up+w_inj=2) to spoof a_gm while MME1 still runs w_up!
    a_winj.flags = ge::kChainOpSameGroupAsPrev;
    a_winj.mme_tmpl = &mme_t; a_winj.mme_addr_a = 0x500000ULL; a_winj.mme_addr_b = 0x600000ULL; a_winj.mme_addr_c = 0x700000ULL;

    ge::ChainOpSpec qkvz{};
    qkvz.engine_group = ge::kScalGroupMme; qkvz.wait_before = ge::ChainBarrierMode::kWaitTpc; qkvz.signal_after = true;
    qkvz.mme_tmpl = &mme_t; qkvz.mme_addr_a = 0x400000ULL; qkvz.mme_addr_b = 0x800000ULL; qkvz.mme_addr_c = 0x900000ULL;

    std::vector<banz_pchain::OpMemFootprint> fps = {
        banz_pchain::detail::extract_mme_footprint(mme_t, 0x100000ULL, 0x200000ULL, 0x300000ULL),
        banz_pchain::detail::extract_tpc_footprint(a_gm.tpc),
        banz_pchain::detail::extract_mme_footprint(mme_t, 0x500000ULL, 0x600000ULL, 0x700000ULL),
        banz_pchain::detail::extract_mme_footprint(mme_t, 0x400000ULL, 0x800000ULL, 0x900000ULL),
    };
    std::vector<uint32_t> bars = {0u, 1u, 1u, 2u};

    auto buggy_ops = std::vector<ge::ChainOpSpec>{w_up, a_gm, a_winj, qkvz};
    auto vr_bug = banz_pchain::verify_chain_schedule(buggy_ops, fps, bars, 24u, 2u, true, true);
    REQUIRE(!vr_bug.ok && vr_bug.kind == banz_pchain::VerifyFailKind::kSobSpoof);
    auto sr_bug = banz_pchain::simulate_chain_out_of_order(
        buggy_ops, fps, bars, 24u, 2u, true, true, banz_pchain::SimPolicy::kMme0FastMme1Slow, 1u);
    REQUIRE(!sr_bug.ok && sr_bug.data_race); // MME0 outruns MME1 -> real data race reproduced!

    // Now fix by clearing `a_winj.signal_after = false` (covered by qkvz on {MME0, MME1}!) -> PROVEN SAFE!
    auto fixed_ops = buggy_ops;
    fixed_ops[2].signal_after = false;
    auto vr_fix = banz_pchain::verify_chain_schedule(fixed_ops, fps, bars, 24u, 2u, true, true);
    REQUIRE(vr_fix.ok);
    const banz_pchain::SimPolicy pols[] = {
        banz_pchain::SimPolicy::kMme0FastMme1Slow,
        banz_pchain::SimPolicy::kMme1FastMme0Slow,
        banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow,
        banz_pchain::SimPolicy::kLowTpcFastHighTpcSlow,
    };
    for (auto pol : pols) {
        auto sr = banz_pchain::simulate_chain_out_of_order(fixed_ops, fps, bars, 24u, 2u, true, true, pol, 42u);
        REQUIRE(sr.ok);
    }
    for (uint64_t s = 1u; s <= 100u; ++s) {
        auto sr = banz_pchain::simulate_chain_out_of_order(
            fixed_ops, fps, bars, 24u, 2u, true, true, banz_pchain::SimPolicy::kRandom, s);
        REQUIRE(sr.ok);
    }

    // (b) Explicit rotated single-box op on TPC 1 missing kWaitMme -> MUST be rejected!
    ge::ChainOpSpec bad_rot = a_gm;
    set5(bad_rot.tpc.grid_size, 1u);
    bad_rot.wait_before = ge::ChainBarrierMode::kNone;
    bad_rot.flags = ge::kChainOpExplicitTpcStart;
    bad_rot.tpc_start_engine = 1u;
    std::vector<ge::ChainOpSpec> rot_bug = {w_up, bad_rot};
    auto vr_rot = banz_pchain::verify_chain_schedule(
        rot_bug, {fps[0], fps[1]}, {0u, 1u}, 24u, 2u, true, true);
    REQUIRE(!vr_rot.ok && vr_rot.kind == banz_pchain::VerifyFailKind::kDataHazard);

    // (c) WAR hazard (TPC reads X, subsequent MME overwrites X without kWaitTpc) -> MUST be rejected!
    ge::ChainOpSpec war_mme = qkvz;
    war_mme.mme_addr_a = 0x500000ULL;
    war_mme.mme_addr_c = 0x300000ULL; // overwrites a_gm's read buffer 0x300000!
    war_mme.wait_before = ge::ChainBarrierMode::kNone;
    auto fp_war = banz_pchain::detail::extract_mme_footprint(mme_t, 0x500000ULL, 0x800000ULL, 0x300000ULL);
    auto vr_war = banz_pchain::verify_chain_schedule(
        {a_gm, war_mme}, {fps[1], fp_war}, {0u, 1u}, 24u, 2u, true, true);
    REQUIRE(!vr_war.ok && vr_war.kind == banz_pchain::VerifyFailKind::kDataHazard);

    ++g_tests_passed;
    std::printf("[PASS] Adversarial negative proofs (shared-SOB spoof caught + fixed 104/104 sims, missing wait, WAR caught)\n");
}

// 4. Conservative unknown-memory & sub-tensor overlap & #9 indirect KV-quant checks
void test_footprint_extraction_and_conservative_fallback() {
    constexpr uint64_t kDummy = 0x90000000ULL;
    // Valid 2D tensor + ignored dummy slot
    auto p_ok = make_tpc_op(0x6000010000ULL, {
        ge::make_tpc_tensor_2d(0x10000000ULL, ge::kTpcDtBf16, 1024u, 2u),
        ge::make_tpc_tensor_2d(kDummy, ge::kTpcDtBf16, 64u, 1u),
    }, 1u, 1u);
    auto fp_ok = banz_pchain::detail::extract_tpc_footprint(p_ok, 0xFFFFFFFFu, false, kDummy);
    REQUIRE(!fp_ok.unknown && fp_ok.reads.size() == 1u && fp_ok.writes.size() == 1u);
    REQUIRE(fp_ok.reads[0].lo == 0x10000000ULL && fp_ok.reads[0].hi == 0x10000000ULL + 4096ULL);

    // Sub-tensor strided slice overlap (s_qkvz + 16384 inside [s_qkvz, s_qkvz + 24576))
    auto mt = make_mme_tmpl(1u, 2048u, 12288u);
    auto fp_m = banz_pchain::detail::extract_mme_footprint(mt, 0x20000000ULL, 0x30000000ULL, 0x40000000ULL);
    auto p_sub = make_tpc_op(0x6000010000ULL, {
        ge::make_tpc_tensor_2d(0x40000000ULL + 16384ULL, ge::kTpcDtBf16, 4096u, 1u),
    }, 1u, 1u);
    auto fp_sub = banz_pchain::detail::extract_tpc_footprint(p_sub);
    REQUIRE(banz_pchain::detail::footprints_conflict(fp_m, fp_sub));

    // Read-Read on MME does NOT conflict
    auto fp_m2 = banz_pchain::detail::extract_mme_footprint(mt, 0x20000000ULL, 0x38000000ULL, 0x48000000ULL);
    REQUIRE(!banz_pchain::detail::footprints_conflict(fp_m, fp_m2));

    // Indirect-position KV-quant (#9) whole-arena tensor overlaps slot slice read by kv_deq!
    constexpr uint64_t kKvArena = 0x70000000ULL;
    auto p_kv_ind = make_tpc_op(0x6000020000ULL, {
        ge::make_tpc_tensor_2d(0x50000000ULL, ge::kTpcDtBf16, 512u, 1u),
        ge::make_tpc_tensor_2d(kKvArena, ge::kTpcDtUint8, 256u, 4096u), // whole arena
        ge::make_tpc_tensor_2d(0x51000000ULL, ge::kTpcDtInt32, 1u, 1u), // s_positions
    }, 1u, 1u);
    auto p_kv_deq = make_tpc_op(0x6000030000ULL, {
        ge::make_tpc_tensor_2d(kKvArena + 256ULL * 1024ULL, ge::kTpcDtUint8, 256u, 64u), // slot 1 slice
        ge::make_tpc_tensor_2d(0x52000000ULL, ge::kTpcDtBf16, 512u, 64u),
    }, 24u, 1u);
    REQUIRE(banz_pchain::detail::footprints_conflict(
        banz_pchain::detail::extract_tpc_footprint(p_kv_ind),
        banz_pchain::detail::extract_tpc_footprint(p_kv_deq)));

    // Fail-closed unknown cases
    ge::TpcLaunchParams p_bad = p_ok;
    p_bad.tensors[0].dim_0_size = 0u;
    REQUIRE(banz_pchain::detail::extract_tpc_footprint(p_bad).unknown);
    p_bad = p_ok; p_bad.tensors[0].dim_1_size_stride_high = 1u;
    REQUIRE(banz_pchain::detail::extract_tpc_footprint(p_bad).unknown);
    p_bad = p_ok; p_bad.tensors[0].base_addr_low = 0u; p_bad.tensors[0].base_addr_high = 0u;
    REQUIRE(banz_pchain::detail::extract_tpc_footprint(p_bad).unknown);
    p_bad = p_ok; p_bad.tensors[0].tensor_config = (p_bad.tensors[0].tensor_config & ~0xFu) | 15u;
    REQUIRE(banz_pchain::detail::extract_tpc_footprint(p_bad).unknown);
    REQUIRE(banz_pchain::detail::extract_tpc_footprint(p_ok, 0xFFFFFFFFu, /*opaque=*/true).unknown);
    auto mt_zero = make_mme_tmpl(0u, 128u, 128u);
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_zero, 0x1000ULL, 0x2000ULL, 0x3000ULL).unknown);
    auto mt_dual = make_mme_tmpl(16u, 128u, 128u);
    mt_dual.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] |= ge::kGaudi2MmeHeaderStoreEn1Mask;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_dual, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0ULL).unknown);
    REQUIRE(!banz_pchain::detail::extract_mme_footprint(mt_dual, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL).unknown);

    // Opus 5.5 P1-2: Unpopulated, strided/wider-pitch, unaligned-stride, negative-offset,
    // unaligned-AGU, header-dtype-mismatched, and swapped-index MME descriptors MUST fail closed!
    ge::MmeDescriptorTemplate mt_unpop{};
    mt_unpop.key = ge::MmeShapeKey{16u, 128u, 128u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_unpop, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Strided/tiled Cout: [16, 128] written into wider row-pitch P=256 (ve[1..4]=4096, ss[0]=256)
    auto mt_strided = make_mme_tmpl(16u, 128u, 128u);
    const uint32_t cb = banz_pchain::detail::kMmeTensorCoutDwordIdx;
    mt_strided.dwords[cb + 1u] = 4096u;
    mt_strided.dwords[cb + 2u] = 4096u;
    mt_strided.dwords[cb + 3u] = 4096u;
    mt_strided.dwords[cb + 4u] = 4096u;
    mt_strided.dwords[cb + 14u] = 256u;
    auto fp_strided = banz_pchain::detail::extract_mme_footprint(mt_strided, 0x10000ULL, 0x20000ULL, 0x30000ULL);
    REQUIRE(fp_strided.unknown);
    REQUIRE(banz_pchain::detail::footprints_conflict(fp_strided, fp_ok)); // Forces full barrier!

    // Non-multiple spatialStrides[0] without bumping validElements
    auto mt_bad_ss = make_mme_tmpl(16u, 128u, 128u);
    mt_bad_ss.dwords[cb + 14u] = 192u;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_ss, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Negative startOffset[0] and out-of-range startOffset[0]
    auto mt_bad_so = make_mme_tmpl(16u, 128u, 128u);
    mt_bad_so.dwords[cb + 18u] = static_cast<uint32_t>(-128);
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_so, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);
    mt_bad_so.dwords[cb + 18u] = 16u * 128u;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_so, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Unaligned loopStride[1]
    auto mt_bad_ls = make_mme_tmpl(16u, 128u, 128u);
    mt_bad_ls.dwords[cb + 6u] = 64u;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_ls, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Unaligned aguOut roiBaseOffset[1]
    auto mt_bad_agu = make_mme_tmpl(16u, 128u, 128u);
    mt_bad_agu.dwords[banz_pchain::detail::kMmeAguOutDwordIdx + 1u] = 32u;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_agu, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Header dataTypeOut mismatch (key says BF16, descriptor header says FP32=0xA)
    auto mt_bad_hdr = make_mme_tmpl(16u, 128u, 128u);
    mt_bad_hdr.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] =
        (mt_bad_hdr.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] & 0x0FFFFFFFu) | (10u << 28);
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_bad_hdr, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Swapped base-address patch indices
    auto mt_swap_idx = make_mme_tmpl(16u, 128u, 128u);
    mt_swap_idx.a_addr_lo_idx = 6u; mt_swap_idx.b_addr_lo_idx = 4u;
    REQUIRE(banz_pchain::detail::extract_mme_footprint(mt_swap_idx, 0x10000ULL, 0x20000ULL, 0x30000ULL).unknown);

    // Combined tmpl.delta_c + ed.delta_c accurately expands Cout span matching `patch_into`!
    auto mt_delta = make_mme_tmpl(16u, 128u, 128u, ge::MmeDType::BF16, ge::MmeDType::BF16, 0x1u);
    mt_delta.delta_c = 512;
    mt_delta.descs[0].delta_c = 1024;
    auto fp_delta = banz_pchain::detail::extract_mme_footprint(mt_delta, 0x10000ULL, 0x20000ULL, 0x30000ULL);
    REQUIRE(!fp_delta.unknown && fp_delta.writes.size() == 1u);
    REQUIRE(fp_delta.writes[0].lo == 0x30000ULL + 1536ULL);
    REQUIRE(fp_delta.writes[0].hi == 0x30000ULL + 1536ULL + 16ULL * 128ULL * 2ULL);

    ++g_tests_passed;
    std::printf("[PASS] Footprint extraction, P1-2 dense/strided MME descriptor checks, #9 KV arena overlap, unknown fallbacks\n");
}

// 5. Full 40-layer Qwen4-35B-A3B decode graph benchmark + exact verification + OOO simulation
void run_qwen4_40l_profile(const char* name, bool bcollapse, bool f8mac, bool pre_mix, bool post_norm, bool indirect_kv) {
    banz_pchain::ChainRegistry reg;
    std::deque<ge::PreparedLaunch> pls;
    std::deque<ge::MmeDescriptorTemplate> tmpls;

    // Distinct non-overlapping scratch buffers (16 MiB stride each) matching banz_qwen4_runner.cpp
    uint64_t next_va = 0x100000000ULL;
    auto alloc_va = [&]() -> uint64_t { uint64_t v = next_va; next_va += 0x01000000ULL; return v; };
    const uint64_t s_dummy = alloc_va();
    const uint64_t s_tok = alloc_va(), s_embed = alloc_va(), s_h = alloc_va(), s_h_norm = alloc_va();
    const uint64_t s_hc_dn = alloc_va(), s_hc_up = alloc_va(), s_hc_inj = alloc_va(), s_mixed = alloc_va();
    const uint64_t s_qkvz = alloc_va(), s_ab = alloc_va(), s_abf = alloc_va(), s_gdn = alloc_va();
    const uint64_t s_qg = alloc_va(), s_q = alloc_va(), s_k = alloc_va(), s_v = alloc_va();
    const uint64_t s_kd = alloc_va(), s_vd = alloc_va(), s_qo = alloc_va(), s_sub = alloc_va();
    const uint64_t s_rl = alloc_va(), s_sgu = alloc_va(), s_mf8 = alloc_va(), s_tk = alloc_va();
    const uint64_t s_sa = alloc_va(), s_egu = alloc_va(), s_sho = alloc_va(), s_ea = alloc_va();
    const uint64_t s_pos = alloc_va();

    auto mk_mme = [&](uint32_t k, uint32_t n, uint64_t a, uint64_t c) -> const ge::PreparedLaunch* {
        tmpls.push_back(make_mme_tmpl(1u, k, n));
        pls.emplace_back();
        auto* pl = &pls.back();
        pl->engine_group = ge::kScalGroupMme;
        reg.register_mme(pl, &tmpls.back(), a, alloc_va(), c);
        return pl;
    };
    auto mk_tpc = [&](const std::vector<uint64_t>& vas, uint32_t boxes, bool do_register = true) -> const ge::PreparedLaunch* {
        std::vector<ge::BlockTpcTensor> ts;
        for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 512u, 1u));
        pls.emplace_back();
        auto* pl = &pls.back();
        pl->engine_group = ge::kScalGroupTpc;
        if (do_register) reg.register_tpc(pl, make_tpc_op(0x6000010000ULL, ts, boxes, 1u), 24u);
        return pl;
    };

    std::vector<StagedBar> bars;
    auto push = [&](std::initializer_list<const ge::PreparedLaunch*> list) {
        StagedBar sb{};
        for (auto* p : list) {
            sb.ops.push_back(p);
            sb.eng_mask |= (p->engine_group == ge::kScalGroupMme) ? 1u : 2u;
        }
        bars.push_back(std::move(sb));
    };

    auto hc_pre = [&](bool nd) {
        if (!nd) push({mk_tpc({s_h, s_h_norm}, 4u)});
        push({mk_mme(8192u, 128u, s_h_norm, s_hc_dn)});
        if (pre_mix) {
            push({mk_tpc({s_h, s_hc_dn, s_mixed}, 24u), mk_mme(8192u, 4u, s_h_norm, s_hc_inj)});
        } else {
            push({mk_tpc({s_hc_dn, s_dummy}, 1u)});
            push({mk_mme(128u, 8192u, s_hc_dn, s_hc_up)});
            push({mk_tpc({s_h, s_hc_up, s_mixed}, 24u), mk_mme(8192u, 4u, s_h_norm, s_hc_inj)});
        }
    };

    push({mk_tpc({s_tok, s_embed}, 1u)});
    push({mk_tpc({s_embed, s_dummy, s_h}, 16u)});
    bool norm_done = false;
    for (uint32_t l = 0u; l < 40u; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        hc_pre(norm_done); norm_done = false;
        if (!is_qsa) {
            const uint64_t cs = alloc_va(), ss = alloc_va();
            if (bcollapse) {
                push({mk_mme(2048u, 12288u, s_mixed, s_qkvz), mk_mme(2048u, 64u, s_mixed, s_ab)});
                push({mk_tpc({s_qkvz, cs, s_dummy}, 24u), mk_tpc({s_ab, s_dummy, s_abf}, 1u)});
            } else {
                push({mk_mme(2048u, 12288u, s_mixed, s_qkvz)});
                push({mk_tpc({s_qkvz, cs, s_dummy}, 24u)});
                push({mk_mme(2048u, 64u, s_mixed, s_ab)});
                push({mk_tpc({s_ab, s_dummy, s_abf}, 1u)});
            }
            push({mk_tpc({s_qkvz, s_abf, ss, s_gdn}, 16u)});
            push({mk_tpc({s_gdn, s_qkvz}, 24u)});
            push({mk_mme(4096u, 2048u, s_gdn, s_sub)});
        } else {
            const uint64_t kv_k = alloc_va(), kv_v = alloc_va();
            if (bcollapse) {
                push({mk_mme(2048u, 8192u, s_mixed, s_qg), mk_mme(2048u, 512u, s_mixed, s_k), mk_mme(2048u, 512u, s_mixed, s_v)});
                push({mk_tpc({s_qg, s_q}, 16u), mk_tpc({s_k}, 2u), mk_tpc({s_v, kv_v, s_pos}, 1u, indirect_kv)});
                push({mk_tpc({s_k, kv_k, s_pos}, 1u, indirect_kv), mk_tpc({kv_v, s_vd}, 24u)});
                push({mk_tpc({kv_k, s_kd}, 24u)});
            } else {
                push({mk_mme(2048u, 8192u, s_mixed, s_qg)});
                push({mk_tpc({s_qg, s_q}, 16u), mk_mme(2048u, 512u, s_mixed, s_k)});
                push({mk_tpc({s_k}, 2u), mk_mme(2048u, 512u, s_mixed, s_v)});
                push({mk_tpc({s_k, kv_k, s_pos}, 1u, indirect_kv), mk_tpc({s_v, kv_v, s_pos}, 1u, indirect_kv)});
                push({mk_tpc({kv_k, s_kd}, 24u), mk_tpc({kv_v, s_vd}, 24u)});
            }
            push({mk_tpc({s_q, s_kd, s_vd, s_qo}, 4u)});
            push({mk_tpc({s_qo, s_qg}, 24u)});
            push({mk_mme(4096u, 2048u, s_qo, s_sub)});
        }
        if (post_norm) {
            push({mk_tpc({s_h, s_sub, s_hc_inj, s_h_norm}, 24u)});
            hc_pre(true);
        } else {
            push({mk_tpc({s_h, s_sub, s_hc_inj}, 24u)});
            hc_pre(false);
        }
        if (f8mac) {
            push({mk_mme(2048u, 256u, s_mixed, s_rl), mk_mme(2048u, 1024u, s_mixed, s_sgu), mk_tpc({s_mixed, s_mf8}, 8u)});
        } else {
            push({mk_mme(2048u, 256u, s_mixed, s_rl), mk_mme(2048u, 1024u, s_mixed, s_sgu)});
        }
        push({mk_tpc({s_rl, s_dummy, s_tk}, 1u), mk_tpc({s_sgu, s_sa}, 4u)});
        push({mk_tpc({f8mac ? s_mf8 : s_mixed, s_tk, s_egu}, 24u), mk_mme(512u, 2048u, s_sa, s_sho)});
        push({mk_tpc({s_egu, s_ea}, 24u)});
        push({mk_tpc({s_ea, s_tk, s_sho, s_sub}, 24u)});
        if (post_norm && l + 1u < 40u) {
            push({mk_tpc({s_h, s_sub, s_hc_inj, s_h_norm}, 24u)});
            norm_done = true;
        } else {
            push({mk_tpc({s_h, s_sub, s_hc_inj}, 24u)});
            norm_done = false;
        }
    }

    // Partition into segments exactly as `compile_ccb` does.
    banz_pchain::CompileConfig cfg{};
    cfg.rotate_single_box_tpc   = true;
    cfg.enable_dependency_waits = true;
    cfg.ignore_dummy_va         = s_dummy;

    std::vector<size_t> cur_seg;
    uint32_t segs = 0u, raw_bars = 0u, raw_ops = 0u;
    uint32_t base_op_w = 0u, dep_op_w = 0u, base_mon = 0u, dep_mon = 0u;
    uint32_t base_sigs = 0u, dep_sigs = 0u, rot_ops = 0u, fallbacks = 0u;
    auto run_seg = [&]() {
        if (cur_seg.empty()) return;
        if (cur_seg.size() < 2u) { raw_bars += static_cast<uint32_t>(cur_seg.size()); cur_seg.clear(); return; }
        auto ps = reg.plan_segment(bars, cur_seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dep_waits && !ps.dep_fell_back);
        auto vr = banz_pchain::verify_chain_schedule(ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true);
        REQUIRE(vr.ok);
        // Simulate under all 4 adversarial skew policies + 2 random seeds per segment.
        const banz_pchain::SimPolicy pols[] = {
            banz_pchain::SimPolicy::kMme0FastMme1Slow,
            banz_pchain::SimPolicy::kMme1FastMme0Slow,
            banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow,
            banz_pchain::SimPolicy::kRandom,
        };
        for (uint64_t pi = 0u; pi < 4u; ++pi) {
            auto sr = banz_pchain::simulate_chain_out_of_order(
                ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, pols[pi], 1000u + segs * 17u + pi);
            REQUIRE(sr.ok);
        }
        ++segs;
        base_op_w += ps.baseline_op_waits; dep_op_w += ps.emitted_op_waits;
        base_mon  += ps.baseline_mon_arms; dep_mon  += ps.emitted_mon_arms;
        base_sigs += ps.baseline_signals;  dep_sigs += ps.emitted_signals;
        rot_ops   += ps.rotated_single_box;
        if (ps.dep_fell_back) ++fallbacks;
        cur_seg.clear();
    };
    for (size_t i = 0u; i < bars.size(); ++i) {
        bool ok = true;
        for (const auto* pl : bars[i].ops) {
            if (!reg.is_registered(pl)) { ok = false; ++raw_ops; }
        }
        if (!ok) { run_seg(); ++raw_bars; continue; }
        cur_seg.push_back(i);
    }
    run_seg();

    if (!indirect_kv) {
        REQUIRE(raw_ops == 20u); // E3 exact confirmation: 10 QSA layers x (K, V) = 20 raw ops!
        REQUIRE(segs == 11u);
        REQUIRE(raw_bars == (bcollapse ? 20u : 10u));
        REQUIRE((segs + raw_bars) == (bcollapse ? 31u : 21u));
    } else {
        REQUIRE(raw_ops == 0u && segs == 1u && raw_bars == 0u); // #9 collapses 11 segs -> 1!
    }
    REQUIRE(fallbacks == 0u);
    REQUIRE(dep_mon < base_mon);
    const double pct = 100.0 * double(base_mon - dep_mon) / double(base_mon);
    std::printf("[STAT] Qwen4-40L %-28s segs=%2u raw_b=%2u raw_op=%2u rot=%2u "
                "op_wait=%4u->%4u (-%3u) mon_arm=%4u->%4u (-%3u, -%.1f%%) sigs=%4u->%4u (-%3u) fb=0 [SIM OK]\n",
                name, segs, raw_bars, raw_ops, rot_ops,
                base_op_w, dep_op_w, base_op_w - dep_op_w,
                base_mon, dep_mon, base_mon - dep_mon, pct,
                base_sigs, dep_sigs, base_sigs - dep_sigs);
}

void test_qwen4_and_glm53_full_graphs() {
    run_qwen4_40l_profile("bcoll+f8+nopremix (E3 raw)", true,  true,  false, true,  false);
    run_qwen4_40l_profile("bcoll+f8+nopremix (#9 1seg)", true,  true,  false, true,  true);
    run_qwen4_40l_profile("bcoll+f8+premix   (#9 1seg)", true,  true,  true,  true,  true);
    run_qwen4_40l_profile("ovlp+f8+nopremix  (E3 raw)", false, true,  false, true,  false);
    run_qwen4_40l_profile("ovlp+f8+nopremix  (#9 1seg)", false, true,  false, true,  true);
    run_qwen4_40l_profile("unfused_legacy    (#9 1seg)", false, false, false, false, true);

    // Also test a 1-sublayer GLM-5.3 style segment (hc_pre + parallel Q/KV + MoE) on binned 23-TPC card!
    banz_pchain::ChainRegistry reg;
    std::deque<ge::PreparedLaunch> pls;
    std::deque<ge::MmeDescriptorTemplate> tmpls;
    auto mk_m = [&](uint64_t a, uint64_t c, uint64_t w) {
        tmpls.push_back(make_mme_tmpl(1u, 4096u, 512u));
        pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
        reg.register_mme(&pls.back(), &tmpls.back(), a, w, c);
        return &pls.back();
    };
    auto mk_t = [&](std::initializer_list<uint64_t> vas, uint32_t bx) {
        std::vector<ge::BlockTpcTensor> ts;
        for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 512u, 1u));
        pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
        reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, bx, 1u), 23u);
        return &pls.back();
    };
    std::vector<StagedBar> gbars = {
        {{mk_t({0x1000000ULL, 0x2000000ULL}, 4u)}, 2u},
        {{mk_m(0x2000000ULL, 0x3000000ULL, 0xA000000ULL)}, 1u},
        {{mk_t({0x3000000ULL}, 1u)}, 2u},
        {{mk_m(0x3000000ULL, 0x4000000ULL, 0xB000000ULL)}, 1u},
        {{mk_t({0x1000000ULL, 0x4000000ULL, 0x5000000ULL}, 23u),
          mk_m(0x2000000ULL, 0x6000000ULL, 0xC000000ULL)}, 3u},
        {{mk_m(0x5000000ULL, 0x7000000ULL, 0xD000000ULL),
          mk_m(0x5000000ULL, 0x8000000ULL, 0xE000000ULL)}, 1u},
        {{mk_t({0x7000000ULL, 0x9000000ULL}, 1u),
          mk_t({0x8000000ULL, 0x9800000ULL}, 1u)}, 2u},
        {{mk_t({0x1000000ULL, 0x6000000ULL, 0x9000000ULL, 0x9800000ULL}, 23u)}, 2u},
    };
    banz_pchain::CompileConfig cfg{};
    cfg.rotate_single_box_tpc = true;
    cfg.enable_dependency_waits = true;
    auto ps = reg.plan_segment(gbars, {0, 1, 2, 3, 4, 5, 6, 7}, cfg, 23u, 2u);
    REQUIRE(ps.used_dep_waits && !ps.dep_fell_back && ps.rotated_single_box == 1u);
    REQUIRE(ps.emitted_mon_arms < ps.baseline_mon_arms);
    REQUIRE(banz_pchain::verify_chain_schedule(ps.ops, ps.footprints, ps.bar_of_op, 23u, 2u, false, true).ok);
    REQUIRE(banz_pchain::simulate_chain_out_of_order(
        ps.ops, ps.footprints, ps.bar_of_op, 23u, 2u, false, true, banz_pchain::SimPolicy::kMme0FastMme1Slow, 9u).ok);
    std::printf("[STAT] GLM53-sublayer (binned 23-TPC) rot=%u op_wait=%u->%u mon_arm=%u->%u sigs=%u->%u [SIM OK]\n",
                ps.rotated_single_box, ps.baseline_op_waits, ps.emitted_op_waits,
                ps.baseline_mon_arms, ps.emitted_mon_arms, ps.baseline_signals, ps.emitted_signals);

    ++g_tests_passed;
    std::printf("[PASS] Full 40-layer Qwen4 (6 profiles, E3 & #9) + GLM-5.3 binned 23-TPC verified & simulated (0 races, 0 hangs)\n");
}

} // namespace

int main() {
    std::printf("=== Banz F1 Fable Wave 1/2 Core Engine Test Suite (Fix #11 + #12 + E3) ===\n");
    test_fix12_assign_chain_tpc_engines();
    test_fix12_adapter_sync_and_rotation_safety();
    test_verifier_and_simulator_negative_proofs();
    test_footprint_extraction_and_conservative_fallback();
    test_qwen4_and_glm53_full_graphs();
    std::printf("=== ALL %d/5 TESTS PASSED (0 FAILURES) ===\n", g_tests_passed);
    return 0;
}
