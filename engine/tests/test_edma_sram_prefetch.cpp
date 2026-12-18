// SPDX-License-Identifier: Apache-2.0
// CPU-only unit & contract tests for Wave 16-C live 5-EDMA static QMAN HBM->SRAM
// weight prefetch (`engine/include/banz/edma_sram_prefetch.hpp`).
//
// Strictly CPU-only (zero /dev/accel* touches). Verifies:
//   1. Exact 5-EDMA QMAN WREG32/MSG_LONG/FENCE/NOP descriptor & static ECB encoding,
//      256-byte alignment, and gap-free/overlap-free striped 5-engine byte coverage.
//   2. Strict zero SRAM aliasing against Qwen4's exact `hot_pin` (13.83 MiB) +
//      `decode_ovl` (hot_T=64, 19.54 MiB) + 64 KiB guard layout (`end <= sram_base + 50,329,600`).
//   3. Exact ping-pong monotonic SOB/MON producer-consumer dependency ordering across
//      all 40 layers (zero WAR/RAW hazard, strict < 32767 ceiling, SOB headroom fail-closed).
//   4. Zero regression / default-OFF invariant (`edma5_sram_prefetch == false`).

#include "banz/edma_sram_prefetch.hpp"
#include "banz/speed_levers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg)); \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

using namespace banz::sram_prefetch;

// Verifies that all decoded transfers for an expected item cover [dst_base, dst_base + total_bytes)
// with zero gaps, zero overlaps, exact HBM->SRAM offset correspondence, and 256B alignment.
bool check_exact_striped_coverage(const std::vector<VerifiedEdmaTransfer>& xfers,
                                  uint64_t expected_src_base,
                                  uint64_t expected_dst_base,
                                  uint64_t expected_total_bytes,
                                  uint32_t expected_engines) {
    struct Span {
        uint64_t dst;
        uint64_t src;
        uint64_t len;
        uint8_t  eng;
    };
    std::vector<Span> spans;
    for (const auto& t : xfers) {
        if (t.dst_va >= expected_dst_base && t.dst_va < expected_dst_base + expected_total_bytes) {
            spans.push_back(Span{t.dst_va, t.src_va, t.bytes, t.engine_id});
        }
    }
    if (spans.size() != expected_engines) return false;
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.dst < b.dst; });
    uint64_t cursor = 0ULL;
    for (size_t i = 0u; i < spans.size(); ++i) {
        if (spans[i].dst != expected_dst_base + cursor) return false;
        if (spans[i].src != expected_src_base + cursor) return false;
        if ((spans[i].dst % kEdmaQmanAlignBytes) != 0ULL) return false;
        if (spans[i].len == 0ULL) return false;
        cursor += spans[i].len;
    }
    return cursor == expected_total_bytes;
}

void test_edma_qm_addresses_and_256b_striping() {
    // Verify exact silicon Gaudi 2 compute_edma[0..4] physical QM base & CP_FENCE3 addresses.
    CHECK(gaudi2_compute_edma_qm_base(0u) == 0x1000007FFC1CA000ULL, "DCORE0_EDMA_0 QM base");
    CHECK(gaudi2_compute_edma_qm_base(1u) == 0x1000007FFC1DA000ULL, "DCORE0_EDMA_1 QM base");
    CHECK(gaudi2_compute_edma_qm_base(2u) == 0x1000007FFC3CA000ULL, "DCORE1_EDMA_0 QM base");
    CHECK(gaudi2_compute_edma_qm_base(3u) == 0x1000007FFC3DA000ULL, "DCORE1_EDMA_1 QM base");
    CHECK(gaudi2_compute_edma_qm_base(4u) == 0x1000007FFC5CA000ULL, "DCORE2_EDMA_0 QM base");
    CHECK(gaudi2_compute_edma_qm_base(5u) == 0ULL, "out-of-range compute_edma rejected");
    CHECK(gaudi2_compute_edma_fence_rdata_addr(0u) == 0x1000007FFC1CA2DCULL, "EDMA0 CP_FENCE3_RDATA_4");
    CHECK(gaudi2_compute_edma_fence_rdata_addr(4u) == 0x1000007FFC5CA2DCULL, "EDMA4 CP_FENCE3_RDATA_4");

    // Verify 256B-aligned 5-engine striped partitioning across exact Qwen4 + edge sizes.
    const std::array<uint64_t, 7> test_sizes = {{
        kQwen4ShGateUpBytes,           // 4 MiB
        kQwen4ShDownBytes,             // 2 MiB
        kQwen4RouterWBytes,            // 1 MiB
        7ULL * 1024ULL * 1024ULL,      // 7 MiB
        1234567ULL,                    // odd non-256B-multiple
        512ULL,                        // only 2x 256B chunks -> 2 active engines
        128ULL,                        // sub-256B -> 1 active engine
    }};
    const uint64_t hbm_base  = 0x300000000ULL;
    const uint64_t sram_base = kDefaultSramBaseAddr + (34ULL << 20);
    for (uint64_t sz : test_sizes) {
        EdmaTransferSlices plan{};
        std::string err;
        CHECK(partition_5edma_linear_transfer_256(hbm_base, sram_base, sz, 5u, plan, &err),
              "partition_5edma_linear_transfer_256 succeeds");
        CHECK(plan.total_bytes == sz, "total_bytes exact match");
        uint64_t cursor = 0ULL;
        for (uint32_t e = 0u; e < kMaxEdmaEngines; ++e) {
            const auto& sl = plan.slices[e];
            CHECK(sl.engine_id == e, "engine_id matches index");
            if (e < plan.active_engines) {
                CHECK(sl.byte_offset == cursor, "zero gap / zero overlap between slices");
                CHECK(sl.hbm_src_va == hbm_base + cursor, "hbm_src_va contiguous");
                CHECK(sl.sram_dst_va == sram_base + cursor, "sram_dst_va contiguous");
                CHECK((sl.sram_dst_va % kEdmaQmanAlignBytes) == 0ULL, "slice sram_dst_va 256B aligned");
                CHECK((sl.byte_offset % kEdmaQmanAlignBytes) == 0ULL, "slice offset 256B aligned");
                if (e + 1u < plan.active_engines) {
                    CHECK((sl.bytes % kEdmaQmanAlignBytes) == 0ULL, "non-tail slice length 256B multiple");
                }
                CHECK(sl.bytes > 0ULL, "active slice non-empty");
                cursor += sl.bytes;
            } else {
                CHECK(sl.bytes == 0ULL, "inactive engine slice has 0 bytes");
            }
        }
        CHECK(cursor == sz, "sum of 5-EDMA slices == exact transfer bytes");
        if (sz >= 5ULL * kEdmaQmanAlignBytes) {
            CHECK(plan.active_engines == 5u, "uses all 5 compute EDMAs for >= 1280B");
        }
    }

    // Fail-closed negative checks for 256B partitioner.
    EdmaTransferSlices bad{};
    std::string err;
    CHECK(!partition_5edma_linear_transfer_256(hbm_base, sram_base + 128ULL, 4096ULL, 5u, bad, &err),
          "rejects 128B-only aligned sram_dst_va when 256B required");
    CHECK(!partition_5edma_linear_transfer_256(0ULL, sram_base, 4096ULL, 5u, bad, &err),
          "rejects null hbm_src_va");
    CHECK(!partition_5edma_linear_transfer_256(hbm_base, sram_base, 4096ULL, 0u, bad, &err),
          "rejects 0 engines");
    CHECK(!partition_5edma_linear_transfer_256(hbm_base, sram_base, 4096ULL, 6u, bad, &err),
          "rejects >5 engines");
}

void test_qwen4_exact_sram_zero_aliasing() {
    // Exact live Gaudi 2 Qwen4 SRAM budget:
    //   sram_usable = 50,329,600 B (48 MiB - 2 KiB)
    //   guard       = 64 KiB (65,536 B)
    //   pins        = 13.83 MiB (14,501,888 B)
    //   decode_ovl  = 19.54 MiB (20,489,216 B, hot_T=64)  -> shared_win = 34.11 MiB
    //   free_tail   = 14.57 MiB (15,272,960 B)
    constexpr uint64_t kSramBase   = kDefaultSramBaseAddr;
    constexpr uint64_t kSramUsable = 50329600ULL;
    constexpr uint64_t kGuard      = kSramGuardBottomBytes; // 65,536 B
    constexpr uint64_t kPins       = 14501888ULL;           // 13.83 MiB
    constexpr uint64_t kOvl        = 20489216ULL;           // 19.54 MiB
    const uint64_t pin_base  = kSramBase + kGuard;
    const uint64_t ovl_base  = align_up_u64(pin_base + kPins, kEdmaQmanAlignBytes);
    const uint64_t tail_base = align_up_u64(ovl_base + kOvl, kEdmaQmanAlignBytes);
    const uint64_t sram_end  = kSramBase + kSramUsable;
    const uint64_t tail_sz   = sram_end - tail_base; // ~14.57 MiB

    const std::vector<SramReservedRegion> reserved = {
        {"guard",      kSramBase, kGuard},
        {"hot_pin",    pin_base,  kPins},
        {"decode_ovl", ovl_base,  kOvl},
    };

    constexpr uint32_t kQwen4Layers = 40u;
    std::vector<Qwen4LayerDenseWeights> lw40(kQwen4Layers);
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        lw40[l].sh_gate_up_hbm          = 0x300000000ULL + uint64_t(l) * (16ULL << 20);
        lw40[l].sh_down_hbm             = lw40[l].sh_gate_up_hbm + kQwen4ShGateUpBytes;
        lw40[l].router_w_hbm            = lw40[l].sh_down_hbm + kQwen4ShDownBytes;
        lw40[l].router_w_already_pinned = false;
    }

    Qwen4DecodePrefetchPlan plan{};
    SobBankPoolConfig scfg{};
    std::string err;
    CHECK(build_qwen4_decode_prefetch_plan(
              kSramBase, kSramUsable, tail_base, tail_sz,
              reserved, lw40, 5u, scfg, plan, &err),
          "40L Qwen4 non-aliasing tail plan builds cleanly");
    CHECK(plan.valid, "plan.valid == true");
    CHECK(plan.layer_maps.size() == kQwen4Layers, "40 layer maps generated");
    CHECK(plan.bytes_per_layer == (7ULL << 20), "packs sh_gate_up(4M)+sh_down(2M)+router_w(1M)=7 MiB/layer");
    CHECK(plan.total_prefetched_bytes == 40ULL * (7ULL << 20), "280 MiB/tok total prefetched");
    CHECK((plan.layout.bank_a_addr % 256ULL) == 0ULL, "Bank A 256B aligned");
    CHECK((plan.layout.bank_b_addr % 256ULL) == 0ULL, "Bank B 256B aligned");
    CHECK((plan.layout.bank_bytes  % 256ULL) == 0ULL, "bank_bytes 256B aligned");
    CHECK(plan.layout.bank_a_addr >= tail_base, "Bank A starts at/after free_tail_va");
    CHECK(plan.layout.bank_a_addr + plan.layout.bank_bytes <= plan.layout.bank_b_addr, "Bank A/B disjoint");
    CHECK(plan.layout.bank_b_addr + plan.layout.bank_bytes <= sram_end, "end <= sram_base + 50,329,600");
    CHECK(verify_zero_sram_aliasing(plan.layout, reserved, &err), "explicit zero-aliasing verification passes");

    // Verify per-layer SRAM bank alternation and strict containment.
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        const auto& lm = plan.layer_maps[l];
        const uint8_t bank = static_cast<uint8_t>(l & 1u);
        CHECK(lm.bank_idx == bank, "layer bank alternation");
        CHECK(plan.layout.contains_range(bank, lm.sh_gate_up_sram, kQwen4ShGateUpBytes), "sh_gate_up inside bank");
        CHECK(plan.layout.contains_range(bank, lm.sh_down_sram,    kQwen4ShDownBytes),   "sh_down inside bank");
        CHECK(plan.layout.contains_range(bank, lm.router_w_sram,   kQwen4RouterWBytes),  "router_w inside bank");
        CHECK(!ranges_overlap_u64(lm.sh_gate_up_sram, kQwen4ShGateUpBytes, lm.sh_down_sram, kQwen4ShDownBytes),
              "sh_gate_up vs sh_down disjoint");
        CHECK(!ranges_overlap_u64(lm.sh_down_sram, kQwen4ShDownBytes, lm.router_w_sram, kQwen4RouterWBytes),
              "sh_down vs router_w disjoint");
    }

    // When router_w is already pinned in hot_pin, pack sh_gate_up(4M)+sh_down(2M)=6 MiB only!
    for (auto& lw : lw40) lw.router_w_already_pinned = true;
    Qwen4DecodePrefetchPlan plan_pinned_router{};
    CHECK(build_qwen4_decode_prefetch_plan(
              kSramBase, kSramUsable, tail_base, tail_sz,
              reserved, lw40, 5u, scfg, plan_pinned_router, &err),
          "plan with already-pinned router_w succeeds");
    CHECK(plan_pinned_router.bytes_per_layer == (6ULL << 20), "6 MiB/layer when router_w already pinned");
    CHECK(plan_pinned_router.layer_maps[0].router_w_sram == 0ULL, "router_w stays at pinned SRAM VA");

    // Tight tail budget: 9 MiB tail -> 4.5 MiB/bank -> packs sh_gate_up (4 MiB) only.
    for (auto& lw : lw40) lw.router_w_already_pinned = false;
    Qwen4DecodePrefetchPlan plan_4m{};
    CHECK(build_qwen4_decode_prefetch_plan(
              kSramBase, kSramUsable, sram_end - (9ULL << 20), 9ULL << 20,
              reserved, lw40, 5u, scfg, plan_4m, &err),
          "9 MiB tail packs sh_gate_up (4 MiB) cleanly");
    CHECK(plan_4m.bytes_per_layer == (4ULL << 20), "4 MiB/layer on 9 MiB tail");
    CHECK(plan_4m.layer_maps[0].sh_down_sram == 0ULL, "sh_down stays in HBM on 9 MiB tail");

    // Negative fail-closed tests: ZERO SRAM aliasing tolerated!
    SramRingLayout bad_layout{};
    // 1) Tail starts 256B inside decode_ovl -> MUST REJECT!
    CHECK(!build_non_aliasing_sram_ring_layout(
              bad_layout, kSramBase, kSramUsable,
              tail_base - 256ULL, tail_sz + 256ULL, reserved, kDefaultMinPingPongBankBytes, kGuard, &err),
          "rejects 256B overlap into decode_ovl");
    // 2) Tail overlaps hot_pin -> MUST REJECT!
    CHECK(!build_non_aliasing_sram_ring_layout(
              bad_layout, kSramBase, kSramUsable,
              pin_base, 14ULL << 20, reserved, kDefaultMinPingPongBankBytes, kGuard, &err),
          "rejects overlap into hot_pin");
    // 3) Tail extends 256B past sram_base + 50,329,600 -> MUST REJECT!
    CHECK(!build_non_aliasing_sram_ring_layout(
              bad_layout, kSramBase, kSramUsable,
              tail_base, tail_sz + 256ULL, reserved, kDefaultMinPingPongBankBytes, kGuard, &err),
          "rejects overrun past sram_base + 50,329,600");
    // 4) Tail < 4 MiB (per-bank < 2 MiB) -> MUST REJECT fail-closed!
    CHECK(!build_non_aliasing_sram_ring_layout(
              bad_layout, kSramBase, kSramUsable,
              sram_end - (3ULL << 20), 3ULL << 20, reserved, kDefaultMinPingPongBankBytes, kGuard, &err),
          "rejects tiny 3 MiB tail (< 2x2 MiB)");
    // 5) hot_exp_cache claiming free_tail -> MUST REJECT!
    auto reserved_with_hot_exp = reserved;
    reserved_with_hot_exp.push_back({"hot_exp_cache", tail_base, 3ULL << 20});
    CHECK(!build_non_aliasing_sram_ring_layout(
              bad_layout, kSramBase, kSramUsable,
              tail_base, tail_sz, reserved_with_hot_exp, kDefaultMinPingPongBankBytes, kGuard, &err),
          "rejects aliasing with hot_exp_cache");
}

void test_static_qman_5edma_ecb_and_sob_mon_40_layers() {
    constexpr uint64_t kSramBase   = kDefaultSramBaseAddr;
    constexpr uint64_t kSramUsable = 50329600ULL;
    constexpr uint64_t kGuard      = kSramGuardBottomBytes;
    constexpr uint64_t kPins       = 14501888ULL;
    constexpr uint64_t kOvl        = 20489216ULL;
    const uint64_t pin_base  = kSramBase + kGuard;
    const uint64_t ovl_base  = align_up_u64(pin_base + kPins, kEdmaQmanAlignBytes);
    const uint64_t tail_base = align_up_u64(ovl_base + kOvl, kEdmaQmanAlignBytes);
    const uint64_t tail_sz   = (kSramBase + kSramUsable) - tail_base;
    const std::vector<SramReservedRegion> reserved = {
        {"guard", kSramBase, kGuard},
        {"hot_pin", pin_base, kPins},
        {"decode_ovl", ovl_base, kOvl},
    };

    // 1) Verify PreparedChain SOB/Monitor pool headroom allocator & fail-closed checks.
    EdmaSobPoolHeadroom hr{};
    hr.pchain_reserved_sobs = 6u;
    hr.pchain_reserved_mons = 26u;
    hr.edma_needed_sobs     = 4u;
    hr.edma_needed_mons     = 7u;
    hr.pool_sobs_total      = 512u;
    hr.pool_mons_total      = 128u;
    hr.pool_sob_base        = 2048u;
    hr.pool_mon_base        = 256u;
    hr.sm_index_sob         = 1u;
    hr.sm_index_mon         = 1u;
    SobBankPoolConfig scfg{};
    std::array<uint16_t, kMaxEdmaEngines> edma_mons{};
    std::array<uint16_t, 2> mme_mons{};
    std::string err;
    CHECK(check_edma_sob_pool_headroom(hr, scfg, edma_mons, mme_mons, &err),
          "realistic network_gp_sos_2/monitors_2 headroom succeeds");
    // [internal W16 P1-4] EDMA low-pool SOBs & MONs MUST start at base + 5 (strictly above wave fence slot base + 4)!
    CHECK(scfg.edma_done_sob_bank_a == (2048u + kEdmaLowPoolSlotOffset) &&
              scfg.mme_release_sob_bank_b == (2048u + kEdmaLowPoolSlotOffset + 3u) &&
              scfg.edma_done_sob_bank_a > (2048u + kWaveFenceSlotOffsetCeiling),
          "P1-4: EDMA SOBs [2053..2056] strictly disjoint from wave fence (2052) and PreparedChain top [2554..2559]");
    CHECK(edma_mons[0] == (256u + kEdmaLowPoolSlotOffset) &&
              edma_mons[4] == (256u + kEdmaLowPoolSlotOffset + 4u) &&
              mme_mons[1] == (256u + kEdmaLowPoolSlotOffset + 6u) &&
              edma_mons[0] > (256u + kWaveFenceSlotOffsetCeiling),
          "P1-4: EDMA MONs [261..267] strictly disjoint from wave fence (260) and PreparedChain top [358..383]");

    // Fail-closed SOB/MON headroom negative cases:
    {
        EdmaSobPoolHeadroom bad_hr = hr;
        bad_hr.low_reserved_slots = 4u; // Would alias Wave MME fence slot offset 4!
        CHECK(!check_edma_sob_pool_headroom(bad_hr, scfg, edma_mons, mme_mons, &err),
              "P1-4: rejects low_reserved_slots <= 4 aliasing Wave MME fence slot");
    }
    {
        EdmaSobPoolHeadroom bad_hr = hr;
        bad_hr.pool_sobs_total = 14u; // < 5 + 6 + 4
        CHECK(!check_edma_sob_pool_headroom(bad_hr, scfg, edma_mons, mme_mons, &err),
              "rejects insufficient SOB pool headroom");
    }
    {
        EdmaSobPoolHeadroom bad_hr = hr;
        bad_hr.pool_mons_total = 37u; // < 5 + 26 + 7
        CHECK(!check_edma_sob_pool_headroom(bad_hr, scfg, edma_mons, mme_mons, &err),
              "rejects insufficient Monitor pool headroom");
    }
    {
        EdmaSobPoolHeadroom bad_hr = hr;
        bad_hr.sm_index_mon = 3u; // different SM!
        CHECK(!check_edma_sob_pool_headroom(bad_hr, scfg, edma_mons, mme_mons, &err),
              "rejects cross-SM SOB/Monitor mismatch");
    }
    {
        EdmaSobPoolHeadroom bad_hr = hr;
        bad_hr.pool_sob_base = 2041u; // 2041+5=2046 .. 2049 crosses 2048 msb_sid boundary!
        CHECK(!check_edma_sob_pool_headroom(bad_hr, scfg, edma_mons, mme_mons, &err),
              "rejects SOBs crossing 2048 msb_sid boundary");
    }
    // Restore valid scfg after negative checks.
    CHECK(check_edma_sob_pool_headroom(hr, scfg, edma_mons, mme_mons, &err), "restore valid scfg");

    // 2) Build full 40-layer Qwen4 plan & verify zero WAR/RAW hazards across all 40 layers!
    constexpr uint32_t kQwen4Layers = 40u;
    std::vector<Qwen4LayerDenseWeights> lw40(kQwen4Layers);
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        lw40[l].sh_gate_up_hbm = 0x400000000ULL + uint64_t(l) * (16ULL << 20);
        lw40[l].sh_down_hbm    = lw40[l].sh_gate_up_hbm + kQwen4ShGateUpBytes;
        lw40[l].router_w_hbm   = lw40[l].sh_down_hbm + kQwen4ShDownBytes;
    }
    Qwen4DecodePrefetchPlan plan{};
    CHECK(build_qwen4_decode_prefetch_plan(
              kSramBase, kSramUsable, tail_base, tail_sz,
              reserved, lw40, 5u, scfg, plan, &err),
          "40L plan builds cleanly");
    CHECK(plan.dag_audit.ok, "40L ping-pong SOB DAG audit ok");
    CHECK(plan.dag_audit.layers_checked == kQwen4Layers, "all 40 layers audited");
    CHECK(plan.dag_audit.raw_hazards == 0u, "zero RAW hazards across 40 layers");
    CHECK(plan.dag_audit.war_hazards == 0u, "zero WAR hazards across 40 layers");
    CHECK(plan.dag_audit.monotonic_violations == 0u, "zero monotonic SOB violations");
    CHECK(plan.dag_audit.sob_ceiling_violations == 0u, "zero 15-bit SOB ceiling violations");
    CHECK(plan.dag_audit.slice_coverage_errors == 0u, "zero 5-EDMA slice coverage errors");
    CHECK(plan.dag_audit.max_edma_sob_value <= kMaxHardwareSobValue, "EDMA SOB < 32767");
    CHECK(plan.dag_audit.max_mme_sob_value  <= kMaxHardwareSobValue, "MME SOB < 32767");
    CHECK(plan.sim.ok && plan.sim.zero_bank_aliasing && plan.sim.sob_ordering_errors == 0u,
          "overlap simulator reports zero bank aliasing and zero SOB errors");

    // Check explicit producer-consumer SOB edges for every layer 0..39!
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        const auto& st = plan.schedule.steps[l];
        if (l < 2u) {
            CHECK(!st.edma_wait_mme_release.enabled, "L0/L1 initial bank fill has no prior MME release wait");
        } else {
            const auto& prev_same_bank = plan.schedule.steps[l - 2u];
            CHECK(st.edma_wait_mme_release.enabled, "L>=2 EDMA waits on MME_{L-2} bank release");
            CHECK(st.edma_wait_mme_release.sob_id == prev_same_bank.mme_signal_release.sob_id,
                  "WAR wait SOB matches MME_{L-2} release SOB");
            CHECK(st.edma_wait_mme_release.target == prev_same_bank.mme_signal_release.new_value,
                  "WAR wait target == MME_{L-2} release value");
        }
        CHECK(st.mme_wait_edma_done.enabled, "MME_L waits on EDMA_L completion SOB");
        CHECK(st.mme_wait_edma_done.sob_id == st.edma_signal_done.sob_id, "RAW wait SOB == EDMA_L done SOB");
        CHECK(st.mme_wait_edma_done.target == st.edma_signal_done.new_value, "RAW wait target == EDMA_L done value");
    }

    // 3) Emit & binary-verify static QMAN 5-EDMA ECBs for ALL 40 layers in BOTH sync modes!
    const uint64_t sm_base = kG2Dcore0SmObjsBase + kG2DcoreStride; // SM 1
    const uint64_t sink_sob = 0x1000007FFC101000ULL;
    for (uint32_t l = 0u; l < kQwen4Layers; ++l) {
        const auto& st = plan.schedule.steps[l];
        // 3a) OuterBarrierSink mode (silicon-verified live Qwen4 decode CCB mode)
        EdmaStaticEcbResult ecb_outer{};
        CHECK(build_static_qman_5edma_ecb_image(
                  st.resolved_items, 5u, 5u, sink_sob,
                  EdmaQmanSyncMode::OuterBarrierSink, nullptr, ecb_outer, &err),
              "build OuterBarrierSink 5-EDMA ECB");
        const auto vr_outer = verify_static_qman_5edma_ecb_image(ecb_outer, &plan.layout, st.bank_idx);
        CHECK(vr_outer.ok, "verify OuterBarrierSink 5-EDMA ECB");
        CHECK(vr_outer.engines_with_swtc == 5u, "all 5 EDMA engines end with SWTC=1");
        CHECK(vr_outer.mon_arms_found == 0u && vr_outer.fence_waits_found == 0u,
              "OuterBarrierSink emits no inner MON_ARM/FENCE");
        CHECK(vr_outer.total_bytes == st.total_prefetch_bytes, "exact 7 MiB total transfer bytes");
        CHECK(vr_outer.transfers.size() == 15u, "3 items x 5 EDMAs = 15 linear DMA commits");
        for (const auto& t : vr_outer.transfers) {
            CHECK(t.shadow_regs_zeroed, "all 21 shadow-persistent DMA_CORE_CTX regs zeroed before COMMIT");
            CHECK(t.commit_val == kEdmaQmanCommitLinearWrComp, "COMMIT == 0x80000001u");
            CHECK(t.wr_comp_addr == sink_sob && t.wr_comp_wdata == kEdmaSobAtomicNoop,
                  "sink SOB atomic +0");
        }
        // Check exact gap-free/overlap-free coverage for every item in layer l!
        for (const auto& it : st.resolved_items) {
            CHECK(check_exact_striped_coverage(vr_outer.transfers, it.hbm_src_va, it.sram_va, it.bytes, 5u),
                  "exact 5-EDMA striped coverage with zero gaps/overlaps");
        }

        // 3b) MonotonicSobMon mode (pre-wait MON_ARM + CP_FENCE3 for L>=2, atomic +=1 WR_COMP to done_sob)
        const uint64_t done_sob_va = sm_base + 4ULL * static_cast<uint64_t>(st.edma_signal_done.sob_id);
        EdmaQmanSobWaitSpec ws{};
        ws.enabled      = st.edma_wait_mme_release.enabled;
        ws.sm_base_addr = sm_base;
        ws.mon_edma_ids = edma_mons;
        ws.wait_sob_id  = st.edma_wait_mme_release.sob_id;
        ws.wait_target  = static_cast<uint16_t>(st.edma_wait_mme_release.target);

        EdmaStaticEcbResult ecb_sob{};
        CHECK(build_static_qman_5edma_ecb_image(
                  st.resolved_items, 5u, 5u, done_sob_va,
                  EdmaQmanSyncMode::MonotonicSobMon, &ws, ecb_sob, &err),
              "build MonotonicSobMon 5-EDMA ECB");
        const auto vr_sob = verify_static_qman_5edma_ecb_image(ecb_sob, &plan.layout, st.bank_idx);
        CHECK(vr_sob.ok, "verify MonotonicSobMon 5-EDMA ECB");
        CHECK(vr_sob.engines_with_swtc == 5u, "all 5 EDMA engines end with SWTC=1");
        if (l < 2u) {
            CHECK(vr_sob.mon_arms_found == 0u && vr_sob.fence_waits_found == 0u,
                  "L0/L1 MonotonicSobMon has 0 pre-wait MON_ARM/FENCE");
        } else {
            CHECK(vr_sob.mon_arms_found == 5u && vr_sob.fence_waits_found == 5u,
                  "L>=2 MonotonicSobMon emits 5 MON_ARM + 5 CP_FENCE3 waits (1 per EDMA)");
        }
        uint32_t sig_count = 0u;
        for (const auto& t : vr_sob.transfers) {
            CHECK(t.wr_comp_addr == done_sob_va && t.wr_comp_wdata == kDefaultSobIncOne,
                  "WR_COMP writes atomic +=1 (0x80000001u) to bank edma_done_sob");
            ++sig_count;
        }
        CHECK(sig_count == st.edma_signal_done.increment,
              "hardware WR_COMP +=1 count matches schedule edma_signal_done.increment");
    }

    // 4) Negative tamper checks: verifier catches wrong bank, and DAG auditor catches RAW/WAR hazards!
    {
        EdmaStaticEcbResult ecb0{};
        CHECK(build_static_qman_5edma_ecb_image(
                  plan.schedule.steps[0].resolved_items, 5u, 5u, sink_sob,
                  EdmaQmanSyncMode::OuterBarrierSink, nullptr, ecb0, &err),
              "build L0 ECB for negative bank check");
        const auto wrong_bank = verify_static_qman_5edma_ecb_image(ecb0, &plan.layout, /*expected_bank_idx=*/1u);
        CHECK(!wrong_bank.ok, "verifier rejects Bank 0 transfers checked against Bank 1");
    }
    {
        PrefetchRingSchedule bad_war = plan.schedule;
        bad_war.steps[2].edma_wait_mme_release.enabled = false;
        const auto a = verify_ping_pong_sob_dag(bad_war);
        CHECK(!a.ok && a.war_hazards > 0u, "DAG auditor catches missing WAR wait on L2");
    }
    {
        PrefetchRingSchedule bad_raw = plan.schedule;
        bad_raw.steps[5].mme_wait_edma_done.target -= 1u;
        const auto a = verify_ping_pong_sob_dag(bad_raw);
        CHECK(!a.ok && a.raw_hazards > 0u, "DAG auditor catches stale RAW wait target on L5");
    }
}

void test_default_off_zero_regression() {
    // SpeedLevers default MUST keep edma5_sram_prefetch OFF so there is zero behavior change by default!
    const banz::SpeedLevers def{};
    CHECK(!def.edma5_sram_prefetch, "SpeedLevers::edma5_sram_prefetch defaults to OFF");

    // Verify clean opt-in toggle via apply_cli_args and revert back to OFF.
    banz::SpeedLevers lv{};
    const std::array<std::string_view, 2> args_on = {{"--lever", "edma5_sram_prefetch=on"}};
    const auto r_on = lv.apply_cli_args(args_on);
    CHECK(r_on.ok() && lv.edma5_sram_prefetch, "edma5_sram_prefetch=on opt-in works");
    const std::array<std::string_view, 2> args_off = {{"--lever", "edma5_sram_prefetch=off"}};
    const auto r_off = lv.apply_cli_args(args_off);
    CHECK(r_off.ok() && !lv.edma5_sram_prefetch, "edma5_sram_prefetch=off cleanly restores default");
}

} // namespace

int main() {
    test_edma_qm_addresses_and_256b_striping();
    test_qwen4_exact_sram_zero_aliasing();
    test_static_qman_5edma_ecb_and_sob_mon_40_layers();
    test_default_off_zero_regression();

    if (g_failures != 0) {
        std::fprintf(stderr, "[W16-EDMA-TEST] FAILED (%d assertion failures)\n", g_failures);
        return 1;
    }
    std::printf("[W16-EDMA-TEST] PASS (5-EDMA QMAN ECB 256B striping + Qwen4 zero-aliasing tail + 40L SOB/MON DAG + default-OFF)\n");
    return 0;
}
