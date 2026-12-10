// SPDX-License-Identifier: Apache-2.0
// Comprehensive CPU-Only Unit Test Suite for Banz F1 Silicon Tricks
// Items #18, #19, #20, #22, #24, and #25 (`tests/test_banz_silicon_tricks.cpp`).
//
// Zero /dev/accel* opens, zero Synapse calls, zero GPU/Gaudi device dependencies.
// Compiles cleanly with: -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror.

#include "banz/edma_sram_prefetch.hpp"
#include "banz/pinned_hugepage_cache.hpp"
#include "banz_dsa_cow_ecb_swap.hpp"
#include "banz_perslot_spec_ctrl.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks_run = 0;
int g_failures   = 0;

#define CHECK_TRUE(cond)                                                                       \
    do {                                                                                       \
        ++g_checks_run;                                                                        \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(a, b)                                                                         \
    do {                                                                                       \
        ++g_checks_run;                                                                        \
        const auto _va = (a);                                                                  \
        const auto _vb = (b);                                                                  \
        if (_va != _vb) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%lld) != %s (%lld)\n",                     \
                         __FILE__, __LINE__, #a, static_cast<long long>(_va),                  \
                         #b, static_cast<long long>(_vb));                                     \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

// Helper: builds a minimal valid BF16-output Gaudi 2 MME descriptor for Item #18 tests.
std::array<uint32_t, banz::silicon::kMmeDescDwords> make_bf16_mme_desc(
    uint64_t cout0_va,
    uint64_t a_va,
    uint64_t b_va,
    bool store_en0 = true,
    uint8_t dt_out_hw = banz::silicon::kMmeHwDtypeBf16) {
    std::array<uint32_t, banz::silicon::kMmeDescDwords> dw{};
    banz::silicon::write_mme_desc_u64(dw.data(), banz::silicon::kMmeDwCout0Lo, cout0_va);
    banz::silicon::write_mme_desc_u64(dw.data(), banz::silicon::kMmeDwALo, a_va);
    banz::silicon::write_mme_desc_u64(dw.data(), banz::silicon::kMmeDwBLo, b_va);
    uint32_t hdr = (static_cast<uint32_t>(dt_out_hw & 0xFu) << banz::silicon::kMmeHeaderDtOutShift) |
                   (static_cast<uint32_t>(12u) << 24u); // FP8_143 input -> BF16 output
    if (store_en0) hdr |= banz::silicon::kMmeHeaderStoreEn0Mask;
    dw[banz::silicon::kMmeDwHeaderLo] = hdr;
    return dw;
}

// ============================================================================
// TEST 1: Item #18 - MME Hardware RMW BF16 ADD Descriptor Helper & Wave Oracle
// ============================================================================
void test_item18_mme_rmw_bf16_add() {
    using namespace banz::silicon;
    constexpr uint64_t kOutVa = 0x1000FFFFFD100000ULL;

    // 1. Nullptr & non-storing & non-BF16 fail-closed checks.
    CHECK_TRUE(!configure_mme_rmw_bf16_add(static_cast<uint32_t*>(nullptr), true));
    auto no_store = make_bf16_mme_desc(kOutVa, 0x200000ULL, 0x300000ULL, false, kMmeHwDtypeBf16);
    CHECK_TRUE(!configure_mme_rmw_bf16_add(no_store.data(), true));
    CHECK_EQ(no_store[kMmeDwUserData], 0u);

    auto fp32_out = make_bf16_mme_desc(kOutVa, 0x200000ULL, 0x300000ULL, true, 10u /*FP32*/);
    CHECK_TRUE(!configure_mme_rmw_bf16_add(fp32_out.data(), true));
    CHECK_EQ(fp32_out[kMmeDwUserData], 0u);

    // P1-9: Strictly reject dt_out == 0 (unset output dtype) in configure & validate!
    auto zero_dt_out = make_bf16_mme_desc(kOutVa, 0x200000ULL, 0x300000ULL, true, 0u);
    CHECK_TRUE(!configure_mme_rmw_bf16_add(zero_dt_out.data(), true));
    CHECK_EQ(zero_dt_out[kMmeDwUserData], 0u);
    {
        std::vector<std::array<uint32_t, kMmeDescDwords>> bad_dt{zero_dt_out};
        CHECK_TRUE(!validate_mme_rmw_chain(bad_dt, kOutVa).valid);
    }

    // 2. Valid U=8 MoE wave accumulation chain (slot 0 overwrites, slots 1..7 RMW BF16 ADD).
    constexpr uint32_t kTopK = 8u;
    std::vector<std::array<uint32_t, kMmeDescDwords>> chain;
    chain.reserve(kTopK);
    for (uint32_t u = 0u; u < kTopK; ++u) {
        auto d = make_bf16_mme_desc(kOutVa, 0x2000000ULL + u * 0x10000ULL,
                                    0x5000000ULL + u * 0x40000ULL, true, kMmeHwDtypeBf16);
        CHECK_TRUE(configure_mme_rmw_bf16_add(d.data(), u > 0u));
        CHECK_EQ(mme_desc_is_rmw_bf16_add(d.data()), u > 0u);
        chain.push_back(d);
    }

    const auto ok_res = validate_mme_rmw_chain(chain, kOutVa);
    CHECK_TRUE(ok_res.valid);
    CHECK_EQ(ok_res.wave_len, kTopK);
    CHECK_EQ(ok_res.overwrite_slots, 1u);
    CHECK_EQ(ok_res.rmw_add_slots, 7u);
    CHECK_EQ(ok_res.common_cout0_va, kOutVa);
    CHECK_TRUE(std::abs(ok_res.hbm_reduce_reads_saved_x - 8.0) < 1e-9);

    // Single-slot (U=1) overwrite-only chain is also valid.
    std::vector<std::array<uint32_t, kMmeDescDwords>> single_chain{chain[0]};
    const auto single_res = validate_mme_rmw_chain(single_chain, kOutVa);
    CHECK_TRUE(single_res.valid);
    CHECK_EQ(single_res.overwrite_slots, 1u);
    CHECK_EQ(single_res.rmw_add_slots, 0u);

    // 3. Adversarial negative validation cases (must fail closed!).
    // Empty chain.
    CHECK_TRUE(!validate_mme_rmw_chain({}).valid);

    // Slot 0 with RMW enabled -> stale HBM hazard!
    {
        auto bad = chain;
        CHECK_TRUE(configure_mme_rmw_bf16_add(bad[0].data(), true));
        CHECK_TRUE(!validate_mme_rmw_chain(bad, kOutVa).valid);
    }
    // Slot 3 with RMW disabled -> clobbers slots 0..2!
    {
        auto bad = chain;
        CHECK_TRUE(configure_mme_rmw_bf16_add(bad[3].data(), false));
        CHECK_TRUE(!validate_mme_rmw_chain(bad, kOutVa).valid);
    }
    // Mismatched baseAddrCOut0 on slot 5.
    {
        auto bad = chain;
        write_mme_desc_u64(bad[5].data(), kMmeDwCout0Lo, kOutVa + 0x1000ULL);
        CHECK_TRUE(!validate_mme_rmw_chain(bad, kOutVa).valid);
    }
    // Dual-output storeEn1=1 with zero baseAddrCOut1 -> VA-0 fault guard!
    {
        auto bad = chain;
        bad[2][kMmeDwHeaderLo] |= kMmeHeaderStoreEn1Mask;
        CHECK_TRUE(!validate_mme_rmw_chain(bad, kOutVa).valid);
    }
    // P1-9: Dual-output storeEn1=1 consistency & baseAddrCOut1 consistency across slots!
    {
        constexpr uint64_t kOut1Va = 0x1000FFFFFD200000ULL;
        auto dual_ok = chain;
        for (auto& d : dual_ok) {
            d[kMmeDwHeaderLo] |= kMmeHeaderStoreEn1Mask;
            write_mme_desc_u64(d.data(), kMmeDwCout1Lo, kOut1Va);
        }
        CHECK_TRUE(validate_mme_rmw_chain(dual_ok, kOutVa).valid);

        // Mismatched baseAddrCOut1 on slot 4 must fail closed!
        auto dual_bad_va = dual_ok;
        write_mme_desc_u64(dual_bad_va[4].data(), kMmeDwCout1Lo, kOut1Va + 0x1000ULL);
        CHECK_TRUE(!validate_mme_rmw_chain(dual_bad_va, kOutVa).valid);

        // Slot 0 storeEn1=0 while slot 2 storeEn1=1 must fail closed!
        auto dual_bad_en1 = chain;
        dual_bad_en1[2][kMmeDwHeaderLo] |= kMmeHeaderStoreEn1Mask;
        write_mme_desc_u64(dual_bad_en1[2].data(), kMmeDwCout1Lo, kOut1Va);
        CHECK_TRUE(!validate_mme_rmw_chain(dual_bad_en1, kOutVa).valid);
    }

    // 4. Bit-exact BF16 RNE wave-accumulation numerical oracle across 8 experts x 512 elems.
    constexpr size_t kElems = 512u;
    std::vector<std::vector<uint16_t>> expert_outs(kTopK, std::vector<uint16_t>(kElems));
    for (uint32_t e = 0u; e < kTopK; ++e) {
        for (size_t j = 0u; j < kElems; ++j) {
            const float v = std::sin(static_cast<float>(e * 13u + j) * 0.17f) * (0.25f + 0.1f * e);
            expert_outs[e][j] = f32_to_bf16_rne(v);
        }
    }
    std::vector<uint16_t> rmw_out(kElems, 0x7FC0u); // Pre-filled with poison NaN to prove slot-0 overwrite
    CHECK_TRUE(emulate_mme_rmw_bf16_wave(expert_outs, rmw_out));

    // Compare against explicit sequential BF16 reduction pass.
    for (size_t j = 0u; j < kElems; ++j) {
        uint16_t ref = expert_outs[0][j];
        for (uint32_t e = 1u; e < kTopK; ++e) {
            ref = f32_to_bf16_rne(bf16_to_f32(ref) + bf16_to_f32(expert_outs[e][j]));
        }
        CHECK_EQ(rmw_out[j], ref);
    }

    std::printf("[PASS] Item #18: MME Hardware RMW BF16 ADD (U=8 wave, fail-closed guards, BF16 oracle)\n");
}

// ============================================================================
// TEST 2: Item #19 - 5-EDMA Double-Buffered 48 MiB SRAM Prefetch Ring Planner
// ============================================================================
void test_item19_edma_sram_prefetch() {
    using namespace banz::sram_prefetch;

    // 1. 48 MiB SRAM partition layout (64 KiB guard + 2x16 MiB ping-pong + persistent hot scratch).
    SramRingLayout layout{};
    std::string err;
    CHECK_TRUE(build_sram_ring_layout(layout, kDefaultSramBaseAddr, kDefaultSramUsableBytes,
                                      kDefaultPingPongBankBytes, kSramGuardBottomBytes, &err));
    CHECK_TRUE(layout.valid);
    CHECK_EQ(layout.bank_bytes, 16ULL * 1024ULL * 1024ULL);
    CHECK_TRUE(layout.bank_a_addr >= layout.sram_base_addr + kSramGuardBottomBytes);
    CHECK_EQ(layout.bank_b_addr, layout.bank_a_addr + layout.bank_bytes);
    CHECK_EQ(layout.hot_scratch_addr, layout.bank_b_addr + layout.bank_bytes);
    CHECK_TRUE(layout.hot_scratch_bytes > 15ULL * 1024ULL * 1024ULL);
    CHECK_TRUE(layout.hot_scratch_bytes <= kMaxPersistentScratchBytes);
    CHECK_TRUE(layout.hot_scratch_addr + layout.hot_scratch_bytes <= layout.usable_end_addr());
    CHECK_EQ(layout.bank_a_addr % kSramSliceAlignBytes, 0ULL);
    CHECK_EQ(layout.bank_b_addr % kSramSliceAlignBytes, 0ULL);
    CHECK_EQ(layout.hot_scratch_addr % kSramSliceAlignBytes, 0ULL);

    // Guard violation must fail closed.
    SramRingLayout bad_layout{};
    CHECK_TRUE(!build_sram_ring_layout(bad_layout, kDefaultSramBaseAddr, kDefaultSramUsableBytes,
                                       kDefaultPingPongBankBytes, 4096ULL, &err));

    // 2. 5-EDMA disjoint linear slicing across odd, tiny, and full-bank (16 MiB) transfers + QMAN words.
    const std::array<uint64_t, 4> test_sizes = {{96ULL, 512ULL, 6ULL * 1024ULL * 1024ULL + 37ULL,
                                                 16ULL * 1024ULL * 1024ULL}};
    for (uint64_t sz : test_sizes) {
        EdmaTransferSlices plan{};
        CHECK_TRUE(partition_5edma_linear_transfer(0x200000000ULL, layout.bank_a_addr, sz, 5u, plan, &err));
        CHECK_EQ(plan.total_bytes, sz);
        uint64_t sum = 0ULL;
        for (uint32_t e = 0u; e < plan.active_engines; ++e) {
            const auto& sl = plan.slices[e];
            CHECK_EQ(sl.byte_offset, sum);
            CHECK_EQ(sl.sram_dst_va, layout.bank_a_addr + sum);
            if (e + 1u < plan.active_engines) {
                CHECK_EQ(sl.bytes % kSramSliceAlignBytes, 0ULL);
            }
            CHECK_TRUE(layout.contains_range(0u, sl.sram_dst_va, sl.bytes));
            sum += sl.bytes;

            std::vector<uint32_t> qman_dw;
            CHECK_TRUE(emit_edma_linear_qman_words(sl, 0x1000FFFFF0001000ULL, kDefaultSobIncOne, qman_dw));
            // P0-6: 21 zeroed shadow-persistent DMA_CORE_CTX regs + 10 programmed regs = 31 WREG_32 = 62 dwords.
            CHECK_EQ(qman_dw.size(), 62u);
            // Verify CTRL (0xB874), dims 1..4 (0xB87C..0xB8B8), and offsets (0xB8C8..0xB8D4) are zeroed!
            CHECK_EQ(qman_dw[0], 0u);
            CHECK_EQ(qman_dw[1], (static_cast<uint32_t>(kEdmaRegCtrl) << 8u) | (kQmanOpcodeWreg32 << 24u));
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint16_t exp_reg = static_cast<uint16_t>(kEdmaRegDimsZeroFirst + r * 4u);
                CHECK_EQ(qman_dw[2u + r * 2u], 0u);
                CHECK_EQ(qman_dw[3u + r * 2u], (static_cast<uint32_t>(exp_reg) << 8u) | (kQmanOpcodeWreg32 << 24u));
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint16_t exp_reg = static_cast<uint16_t>(kEdmaRegSrcOffsetLo + r * 4u);
                CHECK_EQ(qman_dw[34u + r * 2u], 0u);
                CHECK_EQ(qman_dw[35u + r * 2u], (static_cast<uint32_t>(exp_reg) << 8u) | (kQmanOpcodeWreg32 << 24u));
            }
            // Verify final COMMIT word & header (reg offset in bits [23:8], opcode=0x01 in [28:24]).
            CHECK_EQ(qman_dw[60], kEdmaQmanCommitLinearWrComp);
            CHECK_EQ(qman_dw[61], (static_cast<uint32_t>(kEdmaRegCommit) << 8u) | (kQmanOpcodeWreg32 << 24u));
        }
        CHECK_EQ(sum, sz);
    }

    // P0-6: Reject zero or unaligned sob_completion_addr, and overflowed slice VA.
    {
        EdmaEngineSlice sl{0u, 0x200000000ULL, layout.bank_a_addr, 0ULL, 1024ULL};
        std::vector<uint32_t> bad_dw;
        CHECK_TRUE(!emit_edma_linear_qman_words(sl, 0ULL, kDefaultSobIncOne, bad_dw));
        CHECK_TRUE(!emit_edma_linear_qman_words(sl, 0x1000FFFFF0001002ULL, kDefaultSobIncOne, bad_dw));
        EdmaEngineSlice ovf_sl{0u, std::numeric_limits<uint64_t>::max() - 64ULL, layout.bank_a_addr, 0ULL, 128ULL};
        CHECK_TRUE(!emit_edma_linear_qman_words(ovf_sl, 0x1000FFFFF0001000ULL, kDefaultSobIncOne, bad_dw));
    }

    // 3. Full 45-layer GLM-5.3-Flash prefetch ring schedule & zero-bank-aliasing proof!
    const auto glm_specs = make_glm53_45layer_prefetch_specs();
    CHECK_EQ(glm_specs.size(), 45u);
    PrefetchRingSchedule glm_sched{};
    SobBankPoolConfig sob_cfg{};
    CHECK_TRUE(build_prefetch_ring_schedule(layout, glm_specs, sob_cfg, glm_sched, &err));
    CHECK_EQ(glm_sched.steps.size(), 45u);
    CHECK_TRUE(glm_sched.peak_bank_used_bytes <= layout.bank_bytes);
    // Check explicit SOB handoff on layer 0, 1, 2, 44:
    CHECK_TRUE(!glm_sched.steps[0].edma_wait_mme_release.enabled);
    CHECK_TRUE(!glm_sched.steps[1].edma_wait_mme_release.enabled);
    CHECK_TRUE(glm_sched.steps[2].edma_wait_mme_release.enabled);
    CHECK_EQ(glm_sched.steps[2].edma_wait_mme_release.sob_id, glm_sched.steps[0].mme_signal_release.sob_id);
    CHECK_EQ(glm_sched.steps[2].edma_wait_mme_release.target, glm_sched.steps[0].mme_signal_release.new_value);
    CHECK_EQ(glm_sched.steps[44].mme_wait_edma_done.sob_id, glm_sched.steps[44].edma_signal_done.sob_id);
    CHECK_EQ(glm_sched.steps[44].mme_wait_edma_done.target, glm_sched.steps[44].edma_signal_done.new_value);

    const auto glm_sim = simulate_overlap_schedule(glm_sched);
    CHECK_TRUE(glm_sim.ok);
    CHECK_TRUE(glm_sim.zero_bank_aliasing);
    CHECK_EQ(glm_sim.aliasing_violations, 0u);
    CHECK_EQ(glm_sim.sob_ordering_errors, 0u);
    CHECK_TRUE(glm_sim.overlap_efficiency > 0.85);
    CHECK_TRUE(glm_sim.speedup_vs_serial > 1.25);

    // 4. Full 40-layer Qwen4-35B-A3B prefetch ring schedule & zero-bank-aliasing proof!
    const auto qwen_specs = make_qwen4_40layer_prefetch_specs();
    CHECK_EQ(qwen_specs.size(), 40u);
    PrefetchRingSchedule qwen_sched{};
    CHECK_TRUE(build_prefetch_ring_schedule(layout, qwen_specs, sob_cfg, qwen_sched, &err));
    const auto qwen_sim = simulate_overlap_schedule(qwen_sched);
    CHECK_TRUE(qwen_sim.ok);
    CHECK_TRUE(qwen_sim.zero_bank_aliasing);
    CHECK_EQ(qwen_sim.aliasing_violations, 0u);
    CHECK_EQ(qwen_sim.sob_ordering_errors, 0u);
    CHECK_TRUE(qwen_sim.overlap_efficiency > 0.85);

    // 5. Fail-closed on bank overflow (>16 MiB), aliased/OOB SOB IDs, empty items, 15-bit SOB limit, VA overflow.
    {
        auto oversized = glm_specs;
        oversized[10].items[0].bytes = 17ULL * 1024ULL * 1024ULL;
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, oversized, sob_cfg, bad_sched, &err));
    }
    {
        auto bad_sob = sob_cfg;
        bad_sob.edma_done_sob_bank_b = bad_sob.edma_done_sob_bank_a;
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, glm_specs, bad_sob, bad_sched, &err));
    }
    {
        // P1-12: SOB ID >= 8192 rejected fail-closed!
        auto oob_sob = sob_cfg;
        oob_sob.mme_release_sob_bank_b = 8192u;
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, glm_specs, oob_sob, bad_sched, &err));
    }
    {
        // P1-12: Empty spec.items rejected fail-closed!
        auto empty_layer = glm_specs;
        empty_layer[3].items.clear();
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, empty_layer, sob_cfg, bad_sched, &err));
    }
    {
        // P1-12: 15-bit hardware SOB limit (0x7FFF = 32767) enforced fail-closed!
        auto huge_sob_cfg = sob_cfg;
        huge_sob_cfg.mme_completions_per_layer = 2000u; // 23 even layers * 2000 = 46000 > 32767!
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, glm_specs, huge_sob_cfg, bad_sched, &err));
    }
    {
        // P2: 64-bit HBM VA overflow rejected fail-closed!
        auto ovf_specs = glm_specs;
        ovf_specs[0].items[0].hbm_src_va = std::numeric_limits<uint64_t>::max() - 1024ULL;
        PrefetchRingSchedule bad_sched{};
        CHECK_TRUE(!build_prefetch_ring_schedule(layout, ovf_specs, sob_cfg, bad_sched, &err));
    }

    std::printf("[PASS] Item #19: 5-EDMA 48 MiB SRAM Prefetch Ring (45L GLM eff=%.1f%%, 40L Qwen4 eff=%.1f%%, 0 aliasing)\n",
                glm_sim.overlap_efficiency * 100.0, qwen_sim.overlap_efficiency * 100.0);
}

// ============================================================================
// TEST 3: Item #20 - On-Card DSA (>4K..256K) & CoW KDA/GDN ECB Pointer-Swap
// ============================================================================
void test_item20_dsa_cow_ecb_swap() {
    using namespace banz::silicon;

    constexpr uint64_t kOrigDsaTile0 = 0x1004000000ULL;
    constexpr uint64_t kOrigDsaTile1 = 0x1004200000ULL;
    constexpr uint64_t kOrigCowIn    = 0x1008000000ULL;
    constexpr uint64_t kOrigCowOut   = 0x1008080000ULL;
    constexpr uint64_t kOrigMmeA     = 0x100A000000ULL;

    // Build a realistic Gaudi 2 QMAN Static ECB containing:
    //   - NOP + FENCE control packets (must NEVER be mutated!)
    //   - TPC Tensor 0 (DSA sparse KV tile 0 via WREG_BULK)
    //   - TPC Tensor 1 (DSA sparse KV tile 1 via WREG_32 lo/hi)
    //   - TPC Tensor 2 (CoW KDA state_in via WREG_BULK)
    //   - TPC Tensor 3 (CoW KDA state_out via WREG_32 lo/hi)
    //   - Tricky SRF payload containing exact bit pattern of kOrigDsaTile0 (must NOT false-match!)
    //   - MME baseAddrA via WREG_BULK
    std::vector<uint8_t> ecb;
    append_qman_nop(ecb);
    append_qman_fence(ecb, 1u, 1u);

    // TPC Tensor 0 bulk (base_lo, base_hi, pad, config)
    const uint32_t t0_dw[4] = {
        static_cast<uint32_t>(kOrigDsaTile0 & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kOrigDsaTile0 >> 32u),
        0u, 0x00011F06u
    };
    append_qman_wreg_bulk(ecb, kTpcTensorBaseReg0 + 0u * kTpcTensorRegStride, t0_dw, 4u);

    // TPC Tensor 1 split WREG_32
    append_qman_wreg32(ecb, kTpcTensorBaseReg0 + 1u * kTpcTensorRegStride,
                       static_cast<uint32_t>(kOrigDsaTile1 & 0xFFFFFFFFULL));
    append_qman_wreg32(ecb, kTpcTensorBaseReg0 + 1u * kTpcTensorRegStride + 4u,
                       static_cast<uint32_t>(kOrigDsaTile1 >> 32u));

    // TPC Tensor 2 CoW KDA state_in (at sub-offset +0x400 inside tracked span)
    const uint64_t cow_in_sub = kOrigCowIn + 0x400ULL;
    const uint32_t t2_dw[4] = {
        static_cast<uint32_t>(cow_in_sub & 0xFFFFFFFFULL),
        static_cast<uint32_t>(cow_in_sub >> 32u),
        0u, 0x00011F06u
    };
    append_qman_wreg_bulk(ecb, kTpcTensorBaseReg0 + 2u * kTpcTensorRegStride, t2_dw, 4u);

    // TPC Tensor 3 CoW KDA state_out
    append_qman_wreg32(ecb, kTpcTensorBaseReg0 + 3u * kTpcTensorRegStride,
                       static_cast<uint32_t>(kOrigCowOut & 0xFFFFFFFFULL));
    append_qman_wreg32(ecb, kTpcTensorBaseReg0 + 3u * kTpcTensorRegStride + 4u,
                       static_cast<uint32_t>(kOrigCowOut >> 32u));

    // Decoy SRF write containing identical 64-bit bytes as kOrigDsaTile0 (non-base register 0xBAE4!)
    const uint32_t decoy_srf[2] = {
        static_cast<uint32_t>(kOrigDsaTile0 & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kOrigDsaTile0 >> 32u)
    };
    append_qman_wreg_bulk(ecb, ::ge::kRegTpcNonTensorBase, decoy_srf, 2u);

    // MME baseAddrA
    const uint32_t mme_a_dw[2] = {
        static_cast<uint32_t>(kOrigMmeA & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kOrigMmeA >> 32u)
    };
    append_qman_wreg_bulk(ecb, kMmeBaseALoReg, mme_a_dw, 2u);
    append_qman_fence(ecb, 2u, 1u);

    const std::vector<uint8_t> orig_ecb = ecb;

    const std::vector<TrackedPointerRange> tracked = {
        TrackedPointerRange{EcbPointerSwapKind::DsaSparseKvTile, 0u, 12u, kOrigDsaTile0, 0ULL},
        TrackedPointerRange{EcbPointerSwapKind::DsaSparseKvTile, 1u, 12u, kOrigDsaTile1, 0ULL},
        TrackedPointerRange{EcbPointerSwapKind::CowKdaStateIn,   3u, 12u, kOrigCowIn,    0x10000ULL},
        TrackedPointerRange{EcbPointerSwapKind::CowKdaStateOut,  4u, 12u, kOrigCowOut,   0ULL},
        TrackedPointerRange{EcbPointerSwapKind::MmeTensorBase,   7u, 12u, kOrigMmeA,     0ULL},
    };

    // Fail-closed: DSA sparse KV tile swap rejected at <= 4K ctx and > 256K ctx.
    CHECK_TRUE(!scan_ecb_for_pointer_swaps(ecb.data(), ecb.size(), tracked, 4096u).valid);
    CHECK_TRUE(!scan_ecb_for_pointer_swaps(ecb.data(), ecb.size(), tracked, 262145u).valid);

    // Valid long-context scans at 8K, 64K, and 256K!
    for (uint32_t ctx : {8192u, 65536u, 262144u}) {
        const auto plan = scan_ecb_for_pointer_swaps(ecb.data(), ecb.size(), tracked, ctx);
        CHECK_TRUE(plan.valid);
        CHECK_TRUE(plan.merge_mla_seg_intact);
        CHECK_EQ(plan.dsa_tile_entries, 2u); // Decoy SRF NOT matched!
        CHECK_EQ(plan.cow_slot_entries, 2u);
        CHECK_EQ(plan.mme_base_entries, 1u);
        CHECK_EQ(plan.entries.size(), 5u);
    }

    // Apply on-card pointer swap to new DSA sparse tiles & rotated CoW slots.
    const auto plan = scan_ecb_for_pointer_swaps(ecb.data(), ecb.size(), tracked, 131072u);
    CHECK_TRUE(plan.valid);

    const std::vector<PointerSwapBinding> step1_bindings = {
        PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, 0x100C000000ULL},
        PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 1u, 0x100C400000ULL},
        PointerSwapBinding{EcbPointerSwapKind::CowKdaStateIn,   3u, 0x1009000000ULL},
        PointerSwapBinding{EcbPointerSwapKind::CowKdaStateOut,  4u, 0x1009080000ULL},
        PointerSwapBinding{EcbPointerSwapKind::MmeTensorBase,   7u, 0x100B000000ULL},
    };
    const auto res1 = apply_oncard_ecb_swap_plan(ecb.data(), ecb.size(), plan, step1_bindings);
    CHECK_TRUE(res1.ok);
    CHECK_TRUE(res1.merge_mla_seg_intact);
    CHECK_EQ(res1.patched_entries, 5u);
    CHECK_EQ(ecb.size(), orig_ecb.size());

    // Verify every patched address equals exact expected value (including preserved +0x400 delta!),
    // AND verify EVERY non-address byte (headers, FENCE, NOP, decoy SRF) is bit-identical!
    std::vector<uint8_t> allowed_mask(ecb.size(), 0u);
    for (const auto& e : plan.entries) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            allowed_mask[e.ecb_byte_offset_lo + k] = 1u;
            allowed_mask[e.ecb_byte_offset_hi + k] = 1u;
        }
        const uint64_t got = static_cast<uint64_t>(detail::load_le32(ecb.data() + e.ecb_byte_offset_lo)) |
                             (static_cast<uint64_t>(detail::load_le32(ecb.data() + e.ecb_byte_offset_hi)) << 32u);
        if (e.kind == EcbPointerSwapKind::CowKdaStateIn) {
            CHECK_EQ(got, 0x1009000400ULL); // Base swapped + exact +0x400 delta preserved!
        } else if (e.kind == EcbPointerSwapKind::DsaSparseKvTile && e.logical_id == 0u) {
            CHECK_EQ(got, 0x100C000000ULL);
        }
    }
    for (size_t i = 0u; i < ecb.size(); ++i) {
        if (!allowed_mask[i]) {
            CHECK_EQ(ecb[i], orig_ecb[i]);
        }
    }

    // Round-trip swap back to original VAs -> bit-exact `memcmp == 0`!
    const std::vector<PointerSwapBinding> restore_bindings = {
        PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, kOrigDsaTile0},
        PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 1u, kOrigDsaTile1},
        PointerSwapBinding{EcbPointerSwapKind::CowKdaStateIn,   3u, kOrigCowIn},
        PointerSwapBinding{EcbPointerSwapKind::CowKdaStateOut,  4u, kOrigCowOut},
        PointerSwapBinding{EcbPointerSwapKind::MmeTensorBase,   7u, kOrigMmeA},
    };
    const auto res_back = apply_oncard_ecb_swap_plan(ecb.data(), ecb.size(), plan, restore_bindings);
    CHECK_TRUE(res_back.ok);
    CHECK_EQ(std::memcmp(ecb.data(), orig_ecb.data(), ecb.size()), 0);

    // Fail-closed on unaligned VA binding and corrupted QMAN opcode.
    CHECK_TRUE(!apply_oncard_ecb_swap_plan(
        ecb.data(), ecb.size(), plan,
        {PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, 0x100C000040ULL}}).ok);
    std::vector<uint8_t> corrupt_ecb = orig_ecb;
    corrupt_ecb[7] = 0x1Fu; // Unknown QMAN opcode 0x1F
    CHECK_TRUE(!scan_ecb_for_pointer_swaps(corrupt_ecb.data(), corrupt_ecb.size(), tracked, 16384u).valid);

    // P0-4: Verify append_qman_fence places dec_val in [3:0], target_val in [23:16], fence_id in [31:30]!
    {
        std::vector<uint8_t> fbuf;
        append_qman_fence(fbuf, 2u /*fence_id*/, 0x5Au /*target_val*/, 3u /*dec_val*/);
        CHECK_EQ(fbuf.size(), 8u);
        const uint32_t w0 = detail::load_le32(fbuf.data() + 0u);
        const uint32_t w1 = detail::load_le32(fbuf.data() + 4u);
        CHECK_EQ(w0 & 0xFu, 3u);
        CHECK_EQ((w0 >> 16u) & 0xFFu, 0x5Au);
        CHECK_EQ((w0 >> 30u) & 0x3u, 2u);
        CHECK_EQ((w1 >> 24u) & 0x1Fu, 0x08u);
    }

    // P0-3: Direct-SCAL TPC pattern `WREG_32(tbase, lo) + WREG_BULK(tbase+4, hi, pad, cfg, ...)`
    // AND `WREG_BULK` ending on a `lo` register followed by `WREG_32(r_lo+4, hi)`!
    {
        constexpr uint64_t kSplitBulkVa = 0x100D000000ULL;
        constexpr uint64_t kTailLoVa    = 0x100E000000ULL;
        std::vector<uint8_t> p03_ecb;

        // Pattern A: WREG_32(tbase0, lo) followed by WREG_BULK(tbase0+4, hi, 0, cfg, dim0)
        const uint16_t t0 = kTpcTensorBaseReg0;
        append_qman_wreg32(p03_ecb, t0, static_cast<uint32_t>(kSplitBulkVa & 0xFFFFFFFFULL));
        const uint32_t t0_rest[4] = {
            static_cast<uint32_t>(kSplitBulkVa >> 32u), 0u, 0x00011F06u, 1024u
        };
        append_qman_wreg_bulk(p03_ecb, static_cast<uint16_t>(t0 + 4u), t0_rest, 4u);

        // Pattern B: WREG_BULK ending on MME baseAddrA_lo (0xB018), followed by WREG_32(0xB01C, hi)
        const uint32_t tail_bulk[2] = {0u /*0xB014*/, static_cast<uint32_t>(kTailLoVa & 0xFFFFFFFFULL) /*0xB018*/};
        append_qman_wreg_bulk(p03_ecb, static_cast<uint16_t>(kMmeBaseALoReg - 4u), tail_bulk, 2u);
        append_qman_wreg32(p03_ecb, static_cast<uint16_t>(kMmeBaseALoReg + 4u),
                           static_cast<uint32_t>(kTailLoVa >> 32u));

        const std::vector<TrackedPointerRange> p03_tracked = {
            TrackedPointerRange{EcbPointerSwapKind::DsaSparseKvTile, 0u, 12u, kSplitBulkVa, 0ULL},
            TrackedPointerRange{EcbPointerSwapKind::MmeTensorBase,   0u, 13u, kTailLoVa,    0ULL},
        };
        const auto p03_plan = scan_ecb_for_pointer_swaps(p03_ecb.data(), p03_ecb.size(), p03_tracked, 16384u);
        CHECK_TRUE(p03_plan.valid);
        CHECK_EQ(p03_plan.entries.size(), 2u);
        CHECK_EQ(p03_plan.dsa_tile_entries, 1u);
        CHECK_EQ(p03_plan.mme_base_entries, 1u);

        // P1-10: Layer-scoped PointerSwapBinding (layer 12 vs layer 13 vs wildcard 0xFFFF)!
        const std::vector<PointerSwapBinding> layer_bindings = {
            PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, 0x1012000000ULL, 12u},
            PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, 0x1099000000ULL, 13u}, // wrong layer for DSA!
            PointerSwapBinding{EcbPointerSwapKind::MmeTensorBase,   0u, 0x1013000000ULL, kWildcardLayerId},
        };
        const auto lres = apply_oncard_ecb_swap_plan(p03_ecb.data(), p03_ecb.size(), p03_plan, layer_bindings);
        CHECK_TRUE(lres.ok);
        CHECK_EQ(lres.patched_entries, 2u);
        const auto& e0 = p03_plan.entries[0];
        const auto& e1 = p03_plan.entries[1];
        const uint64_t got0 = static_cast<uint64_t>(detail::load_le32(p03_ecb.data() + e0.ecb_byte_offset_lo)) |
                              (static_cast<uint64_t>(detail::load_le32(p03_ecb.data() + e0.ecb_byte_offset_hi)) << 32u);
        const uint64_t got1 = static_cast<uint64_t>(detail::load_le32(p03_ecb.data() + e1.ecb_byte_offset_lo)) |
                              (static_cast<uint64_t>(detail::load_le32(p03_ecb.data() + e1.ecb_byte_offset_hi)) << 32u);
        CHECK_EQ(got0, 0x1012000000ULL);
        CHECK_EQ(got1, 0x1013000000ULL);

        // P1-10: Pass-1 pre-validation prevents partial mutation on 64-bit wraparound!
        const std::vector<uint8_t> snap_before = ecb;
        const std::vector<PointerSwapBinding> wrap_bindings = {
            PointerSwapBinding{EcbPointerSwapKind::DsaSparseKvTile, 0u, 0x100C000000ULL, 12u},
            PointerSwapBinding{EcbPointerSwapKind::CowKdaStateIn,   3u, 0xFFFFFFFFFFFFFF80ULL, 12u}, // +0x400 wraps!
        };
        const auto wres = apply_oncard_ecb_swap_plan(ecb.data(), ecb.size(), plan, wrap_bindings);
        CHECK_TRUE(!wres.ok);
        CHECK_EQ(wres.patched_entries, 0u);
        CHECK_EQ(std::memcmp(ecb.data(), snap_before.data(), ecb.size()), 0);
    }

    std::printf("[PASS] Item #20: On-Card DSA (>4K..256K) & CoW ECB Pointer-Swap (0 false matches, memcmp=0 roundtrip)\n");
}

// ============================================================================
// TEST 4: Item #22 - Gaudi 2 MME Native FP8 Exponent-Bias Folding Helper
// ============================================================================
void test_item22_fp8_bias_folding() {
    using namespace banz::silicon;

    // 1. Fail-closed on non-positive / NaN / Inf scales.
    CHECK_TRUE(!fold_fp8_scales_to_mme_bias(0.0f, 1.0f).valid);
    CHECK_TRUE(!fold_fp8_scales_to_mme_bias(-1.5f, 2.0f).valid);
    CHECK_TRUE(!fold_fp8_scales_to_mme_bias(std::numeric_limits<float>::quiet_NaN(), 1.0f).valid);
    CHECK_TRUE(!fold_fp8_scales_to_mme_bias(1.0f, std::numeric_limits<float>::infinity()).valid);

    // 2. Exhaustive dynamic range sweep across 1e-6 .. 1e6 for BOTH default_bias=7 and 15,
    //    and BOTH full [0..31] and strict 4-bit dw[164] [0..15] bias ranges!
    const std::array<float, 13> scales = {{
        1e-6f, 3.7e-5f, 1.25e-4f, 0.00390625f, 0.073f, 0.5f, 1.0f,
        1.73205f, 13.5f, 256.0f, 4096.0f, 8.9e4f, 1e6f
    }};
    // Representative FP8 E4M3 bit patterns: positive/negative normal + subnormal.
    const std::array<uint8_t, 6> fp8_samples = {{
        0x38u, // normal 1.0 at bias 7
        0x4Bu, // normal +5.5 at bias 7
        0xB5u, // negative normal
        0x05u, // positive subnormal (e=0, m=5)
        0x83u, // negative subnormal (e=0, m=3)
        0x76u  // large normal (e=14, m=6)
    }};

    // P0-5: Verify default Fp8BiasFoldConfig enforces max_bias=15 & gaudi2_e4m3_4step=true,
    // and rejects out-of-range default_bias_{a,b}!
    {
        Fp8BiasFoldConfig def_cfg{};
        CHECK_EQ(def_cfg.max_bias, kFp8Dw164InBiasMax);
        CHECK_TRUE(def_cfg.gaudi2_e4m3_4step);
        Fp8BiasFoldConfig bad_def_a{16, 7, 0, 15, true, true};
        CHECK_TRUE(!fold_fp8_scales_to_mme_bias(1.0f, 1.0f, bad_def_a).valid);
        Fp8BiasFoldConfig bad_def_b{7, 2, 3, 15, true, true};
        CHECK_TRUE(!fold_fp8_scales_to_mme_bias(1.0f, 1.0f, bad_def_b).valid);
    }

    // P1-11: Verify decode_fp8_e4m3_with_bias defaults to Gaudi 2 IEEE FP8_143
    // (exp==0xF, man==0 -> +/-Inf; exp==0xF, man!=0 -> qNaN; max finite 0x77 == 240.0 at bias 7)
    // and supports optional ocp_e4m3fn=true (0x7E == 448.0, only 0x7F/0xFF NaN).
    {
        CHECK_TRUE(std::abs(decode_fp8_e4m3_with_bias(0x77u, 7) - 240.0) < 1e-12);
        CHECK_TRUE(std::isinf(decode_fp8_e4m3_with_bias(0x78u, 7)) && decode_fp8_e4m3_with_bias(0x78u, 7) > 0.0);
        CHECK_TRUE(std::isinf(decode_fp8_e4m3_with_bias(0xF8u, 7)) && decode_fp8_e4m3_with_bias(0xF8u, 7) < 0.0);
        CHECK_TRUE(std::isnan(decode_fp8_e4m3_with_bias(0x79u, 7)));
        CHECK_TRUE(std::isnan(decode_fp8_e4m3_with_bias(0x7Eu, 7)));
        CHECK_TRUE(std::isnan(decode_fp8_e4m3_with_bias(0x7Fu, 7)));
        CHECK_TRUE(std::isnan(decode_fp8_e4m3_with_bias(0xFFu, 7)));
        // OCP E4M3FN opt-in mode:
        CHECK_TRUE(std::abs(decode_fp8_e4m3_with_bias(0x7Eu, 7, true) - 448.0) < 1e-12);
        CHECK_TRUE(std::abs(decode_fp8_e4m3_with_bias(0x78u, 7, true) - 256.0) < 1e-12);
        CHECK_TRUE(std::isnan(decode_fp8_e4m3_with_bias(0x7Fu, 7, true)));
    }

    const std::array<Fp8BiasFoldConfig, 4> configs = {{
        Fp8BiasFoldConfig{kFp8E4M3DefaultBias7,  kFp8E4M3DefaultBias7,  0, 15, true, true},  // Default Gaudi 2 4-step!
        Fp8BiasFoldConfig{kFp8E4M3DefaultBias15, kFp8E4M3DefaultBias15, 0, 15, true, true},  // Bias-15 Gaudi 2 4-step!
        Fp8BiasFoldConfig{kFp8E4M3DefaultBias7,  kFp8E4M3DefaultBias7,  0, 15, true, false}, // Unconstrained 4-bit
        Fp8BiasFoldConfig{kFp8E4M3DefaultBias15, kFp8E4M3DefaultBias15, 0, 31, true, false}, // Full [0..31]
    }};

    auto is_gaudi2_4step = [](int b) noexcept -> bool {
        return b == 3 || b == 7 || b == 11 || b == 15;
    };

    double worst_rel_err = 0.0;
    uint32_t pairs_tested = 0u;
    for (const auto& cfg : configs) {
        for (float sa : scales) {
            for (float sb : scales) {
                const auto f = fold_fp8_scales_to_mme_bias(sa, sb, cfg);
                CHECK_TRUE(f.valid);
                CHECK_TRUE(f.bias_a >= cfg.min_bias && f.bias_a <= cfg.max_bias);
                CHECK_TRUE(f.bias_b >= cfg.min_bias && f.bias_b <= cfg.max_bias);
                if (cfg.gaudi2_e4m3_4step) {
                    CHECK_TRUE(is_gaudi2_4step(f.bias_a));
                    CHECK_TRUE(is_gaudi2_4step(f.bias_b));
                }
                CHECK_TRUE(std::isfinite(f.residual_mantissa) && f.residual_mantissa > 0.0f);
                if (cfg.max_bias <= 15) {
                    CHECK_TRUE(f.fits_dw164_4bit_ab);
                    uint32_t dw164 = 0u;
                    CHECK_TRUE(pack_mme_fp8_bias_dw164(f.bias_a, f.bias_b, 0, dw164));
                    int ra = -1, rb = -1, ro = -1;
                    unpack_mme_fp8_bias_dw164(dw164, ra, rb, ro);
                    CHECK_EQ(ra, f.bias_a);
                    CHECK_EQ(rb, f.bias_b);
                    CHECK_EQ(ro, 0);
                }

                // Prove exact numerical equivalence on actual FP8 E4M3 bit patterns!
                for (uint8_t ba : fp8_samples) {
                    for (uint8_t bb : fp8_samples) {
                        const double ref =
                            (decode_fp8_e4m3_with_bias(ba, cfg.default_bias_a) * static_cast<double>(sa)) *
                            (decode_fp8_e4m3_with_bias(bb, cfg.default_bias_b) * static_cast<double>(sb));
                        const double folded =
                            (decode_fp8_e4m3_with_bias(ba, f.bias_a) *
                             decode_fp8_e4m3_with_bias(bb, f.bias_b)) *
                            static_cast<double>(f.residual_mantissa);
                        CHECK_TRUE(std::isfinite(ref) && std::isfinite(folded));
                        const double rel = std::abs(folded - ref) / std::max(std::abs(ref), 1e-30);
                        worst_rel_err = std::max(worst_rel_err, rel);
                        CHECK_TRUE(rel < 1e-6);
                    }
                }
                ++pairs_tested;
            }
        }
    }

    // Verify unconstrained [0..31] keeps residual in [0.5, 2.0] for 1e-4*1e-4 and 1e4*1e4,
    // and Gaudi 2 4-step keeps residual in [0.25, 4.0] for in-range products!
    {
        Fp8BiasFoldConfig cfg15{15, 15, 0, 31, true, false};
        const auto f_lo = fold_fp8_scales_to_mme_bias(1e-4f, 1e-4f, cfg15);
        CHECK_TRUE(f_lo.valid && f_lo.residual_mantissa >= 0.5f && f_lo.residual_mantissa <= 2.0f);
        const auto f_hi = fold_fp8_scales_to_mme_bias(1e4f, 1e4f, cfg15);
        CHECK_TRUE(f_hi.valid && f_hi.residual_mantissa >= 0.5f && f_hi.residual_mantissa <= 2.0f);

        Fp8BiasFoldConfig cfg_g2{};
        const auto f_g2 = fold_fp8_scales_to_mme_bias(0.0625f, 0.25f, cfg_g2);
        CHECK_TRUE(f_g2.valid && is_gaudi2_4step(f_g2.bias_a) && is_gaudi2_4step(f_g2.bias_b));
        CHECK_TRUE(f_g2.residual_mantissa >= 0.25f && f_g2.residual_mantissa <= 4.0f);
    }

    // Fail-closed dw[164] packer on out-of-range inputs.
    uint32_t bad_dw = 0u;
    CHECK_TRUE(!pack_mme_fp8_bias_dw164(16, 7, 0, bad_dw));
    CHECK_TRUE(!pack_mme_fp8_bias_dw164(7, -1, 0, bad_dw));
    CHECK_TRUE(!pack_mme_fp8_bias_dw164(7, 7, 32, bad_dw));

    std::printf("[PASS] Item #22: MME Native FP8 Exponent-Bias Folding (%u scale pairs across 1e-6..1e6, max_rel=%.2e)\n",
                pairs_tested, worst_rel_err);
}

// ============================================================================
// TEST 5: Item #24 - Per-Slot EMA Dynamic Spec Depth Controller (K = 2..7)
// ============================================================================
void test_item24_perslot_spec_ctrl() {
    using namespace banz::perslot_spec;

    PerSlotSpecConfig cfg{};
    CHECK_EQ(cfg.min_k, 2u);
    CHECK_EQ(cfg.max_k, 7u);
    CHECK_EQ(cfg.warmup_steps, 3u);
    CHECK_TRUE(std::abs(cfg.ema_alpha - 0.25f) < 1e-6f);

    PerSlotSpecController ctrl(cfg);

    // 1. Warmup guard: first 2 steps hold initial_k (4) even under 0% or 100% acceptance.
    ctrl.activate_slot(1u);
    CHECK_EQ(ctrl.observe_step(1u, 4u, 0u), 4u); // step 1 < 3
    CHECK_EQ(ctrl.observe_step(1u, 4u, 0u), 4u); // step 2 < 3
    CHECK_EQ(ctrl.observe_step(1u, 4u, 0u), 2u); // step 3 == warmup -> adapts down to K=2!

    // 2. Code / repetitive slot stays at K = 7; high-entropy thinking slot shrinks to K = 2..3.
    ctrl.activate_slot(10u); // Code slot (95-100% accept)
    ctrl.activate_slot(20u); // Thinking slot (~15-20% accept)
    for (int step = 0; step < 12; ++step) {
        const uint32_t kc = ctrl.recommended_k(10u);
        (void)ctrl.observe_step(10u, kc, kc); // 100% accepted
        const uint32_t kt = ctrl.recommended_k(20u);
        const uint32_t acc_t = (step % 3 == 0) ? 1u : 0u; // ~15-20% accepted
        (void)ctrl.observe_step(20u, kt, acc_t);
    }
    CHECK_EQ(ctrl.recommended_k(10u), 7u);
    CHECK_TRUE(ctrl.recommended_k(20u) >= 2u && ctrl.recommended_k(20u) <= 3u);
    // Thinking slot saves >= 40% verify FLOPs vs static K=7!
    const double think_savings = ctrl.slot_verify_flop_savings_frac(20u);
    CHECK_TRUE(think_savings >= 0.40 && think_savings <= 0.65);

    // 3. High-batch stress test: B = 24 (> 12!) mixed batch (12 code slots + 12 thinking slots).
    //    MUST NEVER globally disable drafting under B > 12!
    PerSlotSpecController hi_ctrl(cfg);
    std::vector<ActiveSlotVerifyConstraint> batch24;
    batch24.reserve(24u);
    for (uint64_t sid = 0u; sid < 24u; ++sid) {
        hi_ctrl.activate_slot(sid);
        const bool is_code = (sid < 12u);
        for (int s = 0; s < 10; ++s) {
            const uint32_t k = hi_ctrl.recommended_k(sid);
            (void)hi_ctrl.observe_step(sid, k, is_code ? k : ((s % 4 == 0) ? 1u : 0u));
        }
        ActiveSlotVerifyConstraint c{};
        c.slot_id            = sid;
        c.rem_gen_tokens     = (sid == 23u) ? 2u : 128u; // One slot near finish to test uniform_tail_verify!
        c.cow_slots_per_seq  = 8u;
        c.needs_dsa          = (sid % 2u == 0u);
        c.cur_kv_len         = c.needs_dsa ? 16000ULL : 1024ULL;
        c.daemon_kv_cap      = 65536ULL;
        c.dsa_daemon_ctx_cap = 262144ULL;
        c.dense_max_deq_toks = 4096ULL;
        batch24.push_back(c);
    }

    const auto plan24 = hi_ctrl.plan_batch_verify(batch24, /*uniform_tail_verify=*/true);
    CHECK_EQ(plan24.active_batch_size, 24u);
    CHECK_TRUE(!plan24.global_draft_disabled); // NEVER disabled for B > 12!
    CHECK_TRUE(plan24.uniform_batch_k >= 2u);
    CHECK_EQ(plan24.high_tier_count, 12u);
    CHECK_EQ(plan24.low_tier_count, 12u);
    CHECK_EQ(plan24.high_tier_uniform_k, 7u);
    CHECK_TRUE(plan24.low_tier_uniform_k >= 2u && plan24.low_tier_uniform_k <= 3u);
    // Check slot 23 (rem=2) was NOT truncated to K=1 under uniform_tail_verify=true!
    CHECK_TRUE(plan24.slots[23].hard_cap_k == 7u);
    CHECK_TRUE(plan24.slots[23].effective_k >= 2u);
    // Verify significant FLOP savings (~30%+) on the mixed B=24 batch!
    CHECK_TRUE(plan24.twotier_flop_savings_frac >= 0.25);

    // 4. Verify strict KV-tail clamping when a DSA slot approaches daemon_kv_cap!
    {
        ActiveSlotVerifyConstraint near_cap{};
        near_cap.slot_id            = 99u;
        near_cap.rem_gen_tokens     = 64u;
        near_cap.cow_slots_per_seq  = 8u;
        near_cap.needs_dsa          = true;
        near_cap.cur_kv_len         = 16380ULL;
        near_cap.daemon_kv_cap      = 65536ULL;
        near_cap.dsa_daemon_ctx_cap = 16384ULL;
        // 16384 - 16380 - 1 = 3 -> hard cap MUST be strictly 3!
        CHECK_EQ(PerSlotSpecController::compute_slot_hard_cap_k(near_cap, 7u, 4u, true), 3u);

        // P1-13: UINT64_MAX cur_kv_len must NEVER wrap around cur_kv_len + 1!
        auto wrap_kv = near_cap;
        wrap_kv.cur_kv_len = std::numeric_limits<uint64_t>::max();
        CHECK_EQ(PerSlotSpecController::compute_slot_hard_cap_k(wrap_kv, 7u, 4u, true), 0u);
    }

    // 5. P1-13: Mixed batch containing a cap_k == 0 slot (at kv_lim - 1):
    //    uniform_batch_k MUST clamp to 0 (never write past kv_lim!) while two-tier
    //    splits the cap_k == 0 slot into non_spec_slot_ids and continues drafting others!
    {
        auto mixed_with_cap0 = batch24;
        mixed_with_cap0[5].cur_kv_len = 65535ULL; // == kv_lim - 1 -> cap_k == 0!
        const auto p_cap0 = hi_ctrl.plan_batch_verify(mixed_with_cap0, true);
        CHECK_EQ(p_cap0.uniform_batch_k, 0u);
        CHECK_TRUE(!p_cap0.global_draft_disabled);
        CHECK_EQ(p_cap0.non_spec_count, 1u);
        CHECK_EQ(p_cap0.non_spec_slot_ids.size(), 1u);
        CHECK_EQ(p_cap0.non_spec_slot_ids[0], 5ULL);
        CHECK_EQ(p_cap0.slots[5].verify_tier, 2u);
        CHECK_EQ(p_cap0.slots[5].effective_k, 0u);
        CHECK_EQ(p_cap0.high_tier_count, 11u);
        CHECK_EQ(p_cap0.low_tier_count, 12u);
        CHECK_EQ(p_cap0.high_tier_uniform_k, 7u);
    }

    // 6. P2 regressions: activate_slot resets cumulative counters, proposed_k==0 returns early,
    //    and non-finite ema_alpha falls back to default!
    {
        PerSlotSpecConfig nan_cfg{};
        nan_cfg.ema_alpha = std::numeric_limits<float>::quiet_NaN();
        PerSlotSpecController nan_ctrl(nan_cfg);
        CHECK_TRUE(std::isfinite(nan_ctrl.config().ema_alpha));
        CHECK_TRUE(std::abs(nan_ctrl.config().ema_alpha - kDefaultEmaAlpha) < 1e-6f);

        nan_ctrl.activate_slot(77u);
        (void)nan_ctrl.observe_step(77u, 4u, 4u);
        const auto* st1 = nan_ctrl.get_slot(77u);
        CHECK_TRUE(st1 != nullptr && st1->steps_observed == 1u && st1->total_proposed == 4ULL);

        // proposed_k == 0 returns early without incrementing steps_observed or poisoning EMA!
        (void)nan_ctrl.observe_step(77u, 0u, 0u);
        CHECK_EQ(st1->steps_observed, 1u);
        CHECK_EQ(st1->total_proposed, 4ULL);
        CHECK_TRUE(std::abs(st1->ema_accept_rate - 1.0f) < 1e-6f);

        // Re-activating slot 77 resets ALL cumulative counters!
        nan_ctrl.activate_slot(77u);
        CHECK_EQ(st1->steps_observed, 0u);
        CHECK_EQ(st1->total_proposed, 0ULL);
        CHECK_EQ(st1->total_accepted, 0ULL);
        CHECK_EQ(st1->total_verify_tokens_used, 0ULL);
        CHECK_EQ(st1->total_static_max_tokens, 0ULL);
    }

    std::printf("[PASS] Item #24: Per-Slot EMA Spec Controller (B=24 never-off, code K=%u, think K=%u, savings=%.1f%%)\n",
                plan24.high_tier_uniform_k, plan24.low_tier_uniform_k,
                plan24.twotier_flop_savings_frac * 100.0);
}

// ============================================================================
// TEST 6: Item #25 - 2 MiB HugePage / mlock Pinned DMA Host Buffer Pool
// ============================================================================
void test_item25_pinned_hugepage_cache() {
    using namespace banz::host_mem;

    // 1. Auto mode (MAP_HUGETLB -> THP MADV_HUGEPAGE -> 2 MiB aligned fallback) + RAII + reuse.
    {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes   = 4ULL * 1024ULL * 1024ULL; // 4 MiB slab
        cfg.policy       = HugePagePolicy::Auto;
        cfg.enable_mlock = true;

        PinnedHugePagePool pool(cfg);
        {
            auto g1 = pool.allocate_guard(512ULL * 1024ULL, kBasePage4KiB);
            auto g2 = pool.allocate_guard(1024ULL * 1024ULL, kHugePage2MiB);
            CHECK_TRUE(g1.valid());
            CHECK_TRUE(g2.valid());
            CHECK_EQ(reinterpret_cast<uintptr_t>(g1.data()) % kBasePage4KiB, 0u);
            CHECK_EQ(reinterpret_cast<uintptr_t>(g2.data()) % kHugePage2MiB, 0u);

            // Write/read pattern integrity across both buffers.
            std::memset(g1.bytes(), 0x5Au, g1.size());
            std::memset(g2.bytes(), 0xA5u, g2.size());
            CHECK_EQ(g1.bytes()[0], 0x5Au);
            CHECK_EQ(g1.bytes()[g1.size() - 1u], 0x5Au);
            CHECK_EQ(g2.bytes()[0], 0xA5u);
            CHECK_EQ(g2.bytes()[g2.size() - 1u], 0xA5u);

            // Move semantics check.
            PinnedBufferGuard g3 = std::move(g1);
            CHECK_TRUE(!g1.valid());
            CHECK_TRUE(g3.valid());
            CHECK_EQ(g3.bytes()[123], 0x5Au);

            const auto st_live = pool.stats();
            CHECK_EQ(st_live.live_alloc_count, 2u);
            CHECK_EQ(st_live.alloc_count, 2u);
            CHECK_TRUE((st_live.hugepage_bytes + st_live.fallback_bytes) >= cfg.slab_bytes);
            CHECK_TRUE(PinnedHugePagePool::estimate_pdma_speedup(g3.backing(), g3.mlocked()) >= 1.0);
        }

        // All guards destructed -> live_alloc_count == 0, bytes_in_use == 0.
        const auto st_after = pool.stats();
        CHECK_EQ(st_after.live_alloc_count, 0u);
        CHECK_EQ(st_after.bytes_in_use, 0u);

        // Next allocation must hit recycled free list (zero new OS slabs!).
        const uint64_t slabs_before = st_after.slab_count;
        auto g_reuse = pool.allocate_guard(512ULL * 1024ULL, kBasePage4KiB);
        CHECK_TRUE(g_reuse.valid());
        const auto st_reuse = pool.stats();
        CHECK_EQ(st_reuse.slab_count, slabs_before);
        CHECK_TRUE(st_reuse.free_list_hits >= 1u);
    }

    // 2. Deterministic fail-closed fallback tests: ForceFallback2M & ForceFallback4K.
    for (HugePagePolicy pol : {HugePagePolicy::ForceFallback2M, HugePagePolicy::ForceFallback4K}) {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes   = 2ULL * 1024ULL * 1024ULL;
        cfg.policy       = pol;
        cfg.enable_mlock = false;

        PinnedHugePagePool pool(cfg);
        auto b = pool.allocate_guard(64ULL * 1024ULL, kBasePage4KiB);
        CHECK_TRUE(b.valid());
        CHECK_EQ(reinterpret_cast<uintptr_t>(b.data()) % kBasePage4KiB, 0u);
        std::memset(b.bytes(), 0x3Cu, b.size());
        CHECK_EQ(b.bytes()[b.size() - 1u], 0x3Cu);

        const auto st = pool.stats();
        CHECK_EQ(st.hugepage_bytes, 0ULL);
        CHECK_TRUE(st.fallback_bytes >= cfg.slab_bytes);
        CHECK_EQ(st.mlocked_bytes, 0ULL);
        if (pol == HugePagePolicy::ForceFallback2M) {
            CHECK_TRUE(b.backing() == AllocBacking::FallbackAligned2MiB);
        } else {
            CHECK_TRUE(b.backing() == AllocBacking::FallbackAligned4KiB);
        }
    }

    // 3. RLIMIT_MEMLOCK cap enforcement (artificial tiny 64 KiB cap -> mlock skipped cleanly, zero crash!).
    {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes         = 2ULL * 1024ULL * 1024ULL;
        cfg.policy             = HugePagePolicy::PreferThpOnly;
        cfg.enable_mlock       = true;
        cfg.mlock_cap_override = 64ULL * 1024ULL;

        PinnedHugePagePool pool(cfg);
        auto b = pool.allocate_guard(256ULL * 1024ULL, kBasePage4KiB);
        CHECK_TRUE(b.valid());
        CHECK_TRUE(!b.mlocked());
        const auto st = pool.stats();
        CHECK_EQ(st.mlocked_bytes, 0ULL);
        CHECK_EQ(st.rlimit_memlock_bytes, 64ULL * 1024ULL);
    }

    // 4. Oversized allocation (> default slab size) + max_pool_bytes fail-closed cap.
    {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes     = 2ULL * 1024ULL * 1024ULL;
        cfg.max_pool_bytes = 8ULL * 1024ULL * 1024ULL;
        cfg.policy         = HugePagePolicy::ForceFallback2M;
        cfg.enable_mlock   = false;

        PinnedHugePagePool pool(cfg);
        auto big = pool.allocate_guard(5ULL * 1024ULL * 1024ULL, kBasePage4KiB);
        CHECK_TRUE(big.valid()); // 6 MiB slab allocated (<= 8 MiB cap)
        auto over = pool.allocate_guard(4ULL * 1024ULL * 1024ULL, kBasePage4KiB);
        CHECK_TRUE(!over.valid()); // Exceeds 8 MiB cap -> fails closed cleanly!
    }

    // 4b. P1-14 & P1-15: Double-free/overlap/tail-free rejection + 2 MiB-aligned max_pool_bytes enforcement!
    {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes     = 2ULL * 1024ULL * 1024ULL;
        cfg.max_pool_bytes = 3ULL * 1024ULL * 1024ULL; // 3 MiB cap (< 4 MiB aligned!)
        cfg.policy         = HugePagePolicy::ForceFallback2M;
        cfg.enable_mlock   = false;

        PinnedHugePagePool pool(cfg);
        // P1-15: 2.5 MiB rounds up to 4 MiB slab > 3 MiB max_pool_bytes -> MUST fail closed!
        auto too_big = pool.allocate(2621440ULL, kBasePage4KiB);
        CHECK_TRUE(!too_big.valid());

        // Allocate valid 64 KiB buffer inside a 2 MiB slab.
        auto b1 = pool.allocate(65536ULL, kBasePage4KiB);
        CHECK_TRUE(b1.valid());
        CHECK_EQ(pool.stats().live_alloc_count, 1ULL);

        // P1-14: Tail free past bump_offset MUST fail closed!
        PinnedBuffer bogus_tail = b1;
        bogus_tail.ptr = static_cast<uint8_t*>(b1.ptr) + b1.capacity;
        CHECK_TRUE(!pool.release(bogus_tail));
        CHECK_EQ(pool.stats().live_alloc_count, 1ULL);

        // First legitimate release succeeds.
        CHECK_TRUE(pool.release(b1));
        CHECK_EQ(pool.stats().live_alloc_count, 0ULL);
        CHECK_EQ(pool.stats().bytes_in_use, 0ULL);

        // P1-14: Double-free MUST return false!
        CHECK_TRUE(!pool.release(b1));
        CHECK_EQ(pool.stats().live_alloc_count, 0ULL);

        // P1-14: Partial overlapping free MUST return false!
        PinnedBuffer partial = b1;
        partial.ptr = static_cast<uint8_t*>(b1.ptr) + 4096u;
        partial.capacity = 4096u;
        partial.size = 4096u;
        CHECK_TRUE(!pool.release(partial));

        // P1-15: ForceFallback4K with large align retry respects max_pool_bytes strictly!
        PinnedPoolConfig cfg4k{};
        cfg4k.slab_bytes     = 2ULL * 1024ULL * 1024ULL;
        cfg4k.max_pool_bytes = 2ULL * 1024ULL * 1024ULL;
        cfg4k.policy         = HugePagePolicy::ForceFallback4K;
        cfg4k.enable_mlock   = false;
        PinnedHugePagePool pool4k(cfg4k);
        auto b4k = pool4k.allocate_guard(2ULL * 1024ULL * 1024ULL, kHugePage2MiB);
        const auto st4k = pool4k.stats();
        CHECK_TRUE((st4k.hugepage_bytes + st4k.fallback_bytes) <= cfg4k.max_pool_bytes);
    }

    // 5. Thread-safety stress test (4 threads x 100 alloc/write/free iterations).
    {
        PinnedPoolConfig cfg{};
        cfg.slab_bytes   = 4ULL * 1024ULL * 1024ULL;
        cfg.policy       = HugePagePolicy::Auto;
        cfg.enable_mlock = false;
        PinnedHugePagePool pool(cfg);

        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&pool, t]() {
                for (int i = 0; i < 100; ++i) {
                    const size_t sz = (static_cast<size_t>((i + t) % 8) + 1u) * 16384u;
                    auto g = pool.allocate_guard(sz, kBasePage4KiB);
                    if (g.valid()) {
                        g.bytes()[0] = static_cast<uint8_t>(t + i);
                        g.bytes()[sz - 1u] = static_cast<uint8_t>(t ^ i);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        const auto st = pool.stats();
        CHECK_EQ(st.alloc_count, 400ULL);
        CHECK_EQ(st.live_alloc_count, 0ULL);
        CHECK_EQ(st.bytes_in_use, 0ULL);
        CHECK_TRUE(st.free_list_hits > 300ULL);
    }

    std::printf("[PASS] Item #25: 2 MiB HugePage / mlock Pinned DMA Host Pool (Auto/THP/4K fallback, RLIMIT guard, 4-thread stress)\n");
}

} // namespace

int main() {
    test_item18_mme_rmw_bf16_add();
    test_item19_edma_sram_prefetch();
    test_item20_dsa_cow_ecb_swap();
    test_item22_fp8_bias_folding();
    test_item24_perslot_spec_ctrl();
    test_item25_pinned_hugepage_cache();

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[SUMMARY] FAILED: %d failures out of %d checks\n",
                     g_failures, g_checks_run);
        return 1;
    }
    std::printf("\n[SUMMARY] ALL 6 SILICON TRICK SUITES PASSED (%d/%d checks, 0 failures)\n",
                g_checks_run, g_checks_run);
    return 0;
}
