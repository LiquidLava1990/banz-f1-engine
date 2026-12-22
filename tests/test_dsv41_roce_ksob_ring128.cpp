// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for DeepSeek-V4.1 128-Bank Small-Message kSob Ring Class:
//   (1) Opt-in env parsing (`BANZ_DSV41_ROCE_KSOB_SMALL_RING128`, default 0) & HBM budget (32 MiB);
//   (2) Fail-closed SM1 SOB pool math (minimum 202 SOBs, low-16/top-24 guards, 2048-SOB group,
//       <= 8191 ID limit, forbidden LBW guard, disjointness from Large-16 RX/pre/AG SOBs);
//   (3) Lockstep class selection (`wire_bytes <= 65536 && !rs_ag && small_ring128_active`);
//   (4) `std::bitset<128>` hazard tracking across bank indices {0,15,16,31,32,63,64,95,96,127},
//       cross-class VA overlap hazards, and force-ordered causal retirement;
//   (5) 4-rank multithreaded `KsobMesh` stress test with 260 consecutive small-ring ops (2+ full
//       wraps of 128 banks) interleaved with 40 large-ring ops (2.5 wraps of 16 banks), verifying
//       zero intra-step ring-wrap stalls for 88 decode collectives and clean wrap telemetry;
//   (6) DB FIFO credit guard (wave cap <= 61, HW CI lag guard), WQ depth headroom (>= 256),
//       and `KsobCcbKey` class disambiguation across all 128 banks.

#include "banz_dsv41_roce_ksob.hpp"

#include <atomic>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_failed = 0;

#define REQUIRE(cond)                                                                             \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond);       \
            ++g_failed;                                                                           \
            return;                                                                               \
        }                                                                                         \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    if (value == nullptr) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, value);
    }
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void test_env_and_hbm_budget() {
    set_env_var("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", nullptr);
    REQUIRE(!banz::dsv41::roce_ksob_small_ring128_on());
    set_env_var("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", "0");
    REQUIRE(!banz::dsv41::roce_ksob_small_ring128_on());
    set_env_var("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", "2");
    REQUIRE(!banz::dsv41::roce_ksob_small_ring128_on());
    set_env_var("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", "1");
    REQUIRE(banz::dsv41::roce_ksob_small_ring128_on());
    set_env_var("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", nullptr);

    const auto budget = banz::dsv41::ksob_detail::compute_small_ring128_hbm_budget();
    REQUIRE(budget.rx_bytes == 24ULL * 1024ULL * 1024ULL);
    REQUIRE(budget.tx_bytes == 8ULL * 1024ULL * 1024ULL);
    REQUIRE(budget.total_bytes == 32ULL * 1024ULL * 1024ULL);
    REQUIRE(banz::dsv41::kKsobSmallNumBanks == 128u);
    REQUIRE(banz::dsv41::kKsobSmallSlotBytes == 65536u);
    REQUIRE(banz::dsv41::kKsobSmallMinSobPoolSize == 202u);
    REQUIRE(banz::dsv41::kKsobSmallMinWqDepth == 256u);
    REQUIRE(banz::dsv41::kKsobSmallMaxCachedCcbs >= 2048u);

    std::printf("[PASS] (1) Env parsing (default OFF) and 32 MiB (24 RX + 8 TX) HBM budget verified\n");
}

void test_sob_pool_bounds_and_fallback() {
    using namespace banz::dsv41;

    // 1. Reject every pool size strictly below 202 SOBs (fail-closed fallback).
    for (uint32_t sz : {0u, 16u, 57u, 73u, 169u, 200u, 201u}) {
        ksob_detail::KsobSmallRingSobLayout layout{};
        REQUIRE(!ksob_detail::validate_and_plan_small_ring128_sobs(1u, 0u, sz, layout));
        REQUIRE(!layout.valid);
        REQUIRE(layout.reject_reason != nullptr);
    }

    // 2. Exact minimum pool size (202 SOBs) succeeds across all 4 Gaudi 2 DCOREs.
    for (uint32_t dcore = 0u; dcore <= banz::inchain_roce::kG2MaxDcoreIndex; ++dcore) {
        const uint32_t base = 128u;
        ksob_detail::KsobSmallRingSobLayout layout{};
        REQUIRE(ksob_detail::validate_and_plan_small_ring128_sobs(dcore, base, 202u, layout));
        REQUIRE(layout.valid);
        REQUIRE(layout.small_sob_first == base + 49u);
        REQUIRE(layout.small_sob_last == base + 176u);
        REQUIRE(layout.small_pre_sob == base + 177u);
        // Top-24 PChain guard starts at base + 202 - 24 = base + 178 -> strictly > small_pre_sob.
        REQUIRE(layout.small_pre_sob < base + 202u - kKsobPchainTopSobs);
        // Large-16 occupies [base+16 .. base+48] (16 RX + 1 pre + 16 AG) -> strictly < small_sob_first.
        REQUIRE(layout.small_sob_first == base + 16u + 16u + 1u + 16u);

        const uint32_t expected_group = (base + 16u) >> banz::inchain_roce::kG2SobBankGroupShift;
        REQUIRE((layout.pre_sob_id >> banz::inchain_roce::kG2SobBankGroupShift) == expected_group);
        REQUIRE(layout.pre_sob_id <= banz::inchain_roce::kG2MaxSobId);
        REQUIRE(banz::inchain_roce::validate_remote_sob_lbw27(layout.pre_sob_lbw27));
        REQUIRE(layout.pre_sob_lbu32 != kKsobForbiddenSobLbw);

        for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
            REQUIRE(layout.sob_id[b] == static_cast<uint16_t>(base + 49u + b));
            REQUIRE((layout.sob_id[b] >> banz::inchain_roce::kG2SobBankGroupShift) == expected_group);
            REQUIRE(banz::inchain_roce::validate_remote_sob_lbw27(layout.sob_lbw27[b]));
            REQUIRE(layout.sob_lbu32[b] != kKsobForbiddenSobLbw);
            REQUIRE(layout.sob_id[b] != layout.pre_sob_id);
            REQUIRE(layout.sob_lbw27[b] != layout.pre_sob_lbw27);
            if (b > 0u) {
                REQUIRE(layout.sob_lbw27[b] == layout.sob_lbw27[b - 1u] + 4u);
            }
        }
    }

    // 3. Reject crossing 2048-SOB monitor group boundary (`small_pre_sob == 2048`).
    {
        ksob_detail::KsobSmallRingSobLayout layout{};
        const uint32_t cross_base = 2048u - 177u; // large_first=1887 (group 0), small_pre=2048 (group 1)
        REQUIRE(!ksob_detail::validate_and_plan_small_ring128_sobs(1u, cross_base, 256u, layout));
        REQUIRE(!layout.valid);
    }

    // 4. Reject exceeding Gaudi 2 8191 SOB ID limit.
    {
        ksob_detail::KsobSmallRingSobLayout layout{};
        const uint32_t hi_base = banz::inchain_roce::kG2MaxSobId + 1u - 177u; // small_pre == 8192
        REQUIRE(!ksob_detail::validate_and_plan_small_ring128_sobs(1u, hi_base, 256u, layout));
        REQUIRE(!layout.valid);
    }

    // 5. Reject invalid DCORE index (> 3).
    {
        ksob_detail::KsobSmallRingSobLayout layout{};
        REQUIRE(!ksob_detail::validate_and_plan_small_ring128_sobs(4u, 0u, 256u, layout));
        REQUIRE(!layout.valid);
    }

    // 6. Reject forbidden LBW address (`0xFC107FE0u` = DCORE0 SOB 8184).
    {
        ksob_detail::KsobSmallRingSobLayout layout{};
        // DCORE0 SOB 8184 -> group 3 [6144..8191]. Choose base = 8184 - 177 = 8007 so small_pre_sob == 8184.
        const uint32_t forb_base = 8184u - 177u;
        // Verify forb_base + 177 + 24 = 8208 > 8191, use base = 8184 - 100 = 8084 would exceed 8191;
        // pick base = 8184 - 176 = 8008 -> small_sob_last = 8184, small_pre_sob = 8185 <= 8191!
        const uint32_t hit_base = 8184u - 176u;
        REQUIRE(!ksob_detail::validate_and_plan_small_ring128_sobs(0u, hit_base, 202u, layout));
        REQUIRE(!layout.valid);
        (void)forb_base;
    }

    std::printf("[PASS] (2) SM1 SOB pool bounds (202 SOB floor, 2048 group, 8191 cap, forbidden LBW) verified\n");
}

void test_lockstep_class_selection() {
    using namespace banz::dsv41::ksob_detail;

    // Disabled -> always Large-16.
    REQUIRE(!select_ksob_small_ring128(4096ULL, false, false));
    REQUIRE(!select_ksob_small_ring128(61440ULL, false, false));
    REQUIRE(!select_ksob_small_ring128(65536ULL, false, false));

    // Active -> <= 65536 && !rs_ag selects Small-128; > 65536 or rs_ag selects Large-16.
    REQUIRE(!select_ksob_small_ring128(0ULL, false, true));
    REQUIRE(select_ksob_small_ring128(4096ULL, false, true));
    REQUIRE(select_ksob_small_ring128(12288ULL, false, true));
    REQUIRE(select_ksob_small_ring128(61440ULL, false, true)); // b=6 decode (6 * 5120 * 2)
    REQUIRE(select_ksob_small_ring128(65536ULL, false, true)); // exact 64 KiB boundary
    REQUIRE(!select_ksob_small_ring128(65538ULL, false, true)); // just above 64 KiB
    REQUIRE(!select_ksob_small_ring128(81920ULL, false, true)); // b=8 BF16
    REQUIRE(!select_ksob_small_ring128(122880ULL, false, true)); // b=6 FP32 wire
    REQUIRE(!select_ksob_small_ring128(262144ULL, false, true));
    REQUIRE(!select_ksob_small_ring128(61440ULL, true, true)); // RS+AG forced to Large-16

    std::printf("[PASS] (3) Lockstep class selection (<= 64 KiB DirectFullMesh vs > 64 KiB / RS+AG) verified\n");
}

void test_bitset128_hazard_tracking() {
    using namespace banz::dsv41;

    constexpr uint32_t kTestBanks[] = {0u, 15u, 16u, 31u, 32u, 63u, 64u, 95u, 96u, 127u};
    ksob_detail::KsobRingTracking<kKsobSmallNumBanks> small_ring{};
    ksob_detail::KsobRingTracking<kKsobNumBanks>      large_ring{};

    // Seed inflight unsynced TX slots across ALL critical bank indices including >= 32 (32..127).
    const uint64_t shared_va = 0x0000001000000000ULL;
    const uint64_t bytes     = 61440ULL;
    uint64_t seq = 100ULL;
    for (uint32_t b : kTestBanks) {
        small_ring.inflight_target[b]     = 1000ULL + b;
        small_ring.inflight_dst_lo[b]     = 0x0000002000000000ULL + static_cast<uint64_t>(b) * 0x10000ULL;
        small_ring.inflight_dst_hi[b]     = small_ring.inflight_dst_lo[b] + bytes;
        small_ring.inflight_src_lo[b]     = shared_va;
        small_ring.inflight_src_hi[b]     = shared_va + bytes;
        small_ring.inflight_tx_unsynced[b] = true;
        small_ring.inflight_call_seq[b]   = seq; // Same seq so causal retirement does NOT fire yet
        small_ring.bank_cycle[b]          = 1ULL;
    }

    // 1. Scan at global_call_seq = seq + 1 (not causally retired yet): ALL 10 banks must set their
    //    exact bits in std::bitset<128>, with zero 32-bit shift UB for 32, 63, 64, 95, 96, 127!
    {
        uint64_t self_tgt  = 0ULL;
        uint64_t alias_tgt = 0ULL;
        std::bitset<kKsobMaxBanks> mask{};
        ksob_detail::scan_ring_hazards(
            small_ring, KsobRingClass::kSmall128, KsobRingClass::kSmall128, /*target_bank=*/5u,
            0x0000003000000000ULL, 0x0000003000000000ULL + bytes,
            shared_va, shared_va + bytes,
            /*no_host_wait_active=*/true, /*compute_force_order=*/true,
            /*split_inflight_active=*/false, /*global_call_seq=*/seq + 1ULL,
            self_tgt, alias_tgt, mask);
        REQUIRE(mask.any());
        REQUIRE(mask.count() == 10u);
        REQUIRE(self_tgt == 0ULL);
        REQUIRE(alias_tgt == 1000ULL + 127u);
        for (uint32_t b : kTestBanks) {
            REQUIRE(mask.test(b));
            mask.reset(b);
            REQUIRE(!mask.test(b));
        }
        REQUIRE(!mask.any());
    }

    // 2. Non-overlapping destination VA must trigger ZERO bits and ZERO alias target.
    {
        uint64_t self_tgt  = 0ULL;
        uint64_t alias_tgt = 0ULL;
        std::bitset<kKsobMaxBanks> mask{};
        ksob_detail::scan_ring_hazards(
            small_ring, KsobRingClass::kSmall128, KsobRingClass::kSmall128, /*target_bank=*/5u,
            0x0000003000000000ULL, 0x0000003000000000ULL + bytes,
            0x0000004000000000ULL, 0x0000004000000000ULL + bytes,
            /*no_host_wait_active=*/true, /*compute_force_order=*/true,
            /*split_inflight_active=*/false, /*global_call_seq=*/seq + 1ULL,
            self_tgt, alias_tgt, mask);
        REQUIRE(!mask.any());
        REQUIRE(alias_tgt == 0ULL);
    }

    // 3. Cross-class VA overlap: Large-16 call on bank 3 overlapping Small-128 bank 96 & 127.
    {
        uint64_t self_tgt  = 0ULL;
        uint64_t alias_tgt = 0ULL;
        std::bitset<kKsobMaxBanks> small_mask{};
        ksob_detail::scan_ring_hazards(
            small_ring, KsobRingClass::kSmall128, KsobRingClass::kLarge16, /*target_bank=*/3u,
            0x0000003000000000ULL, 0x0000003000000000ULL + bytes,
            shared_va, shared_va + bytes,
            /*no_host_wait_active=*/false, /*compute_force_order=*/true,
            /*split_inflight_active=*/false, /*global_call_seq=*/seq + 1ULL,
            self_tgt, alias_tgt, small_mask);
        REQUIRE(small_mask.test(96u));
        REQUIRE(small_mask.test(127u));
        REQUIRE(alias_tgt == 1000ULL + 127u);
    }

    // 4. Causal retirement on force-ordered compute0 (`global_call_seq >= seq + 2`):
    //    other banks (`ob != target_bank`) retire cleanly, while `ob == target_bank` (bank 64)
    //    is NEVER causally retired and sets bit 64 + `self_tgt`!
    {
        uint64_t self_tgt  = 0ULL;
        uint64_t alias_tgt = 0ULL;
        std::bitset<kKsobMaxBanks> mask{};
        ksob_detail::scan_ring_hazards(
            small_ring, KsobRingClass::kSmall128, KsobRingClass::kSmall128, /*target_bank=*/64u,
            0x0000003000000000ULL, 0x0000003000000000ULL + bytes,
            shared_va, shared_va + bytes,
            /*no_host_wait_active=*/true, /*compute_force_order=*/true,
            /*split_inflight_active=*/false, /*global_call_seq=*/seq + 2ULL,
            self_tgt, alias_tgt, mask);
        REQUIRE(mask.count() == 1u);
        REQUIRE(mask.test(64u));
        REQUIRE(self_tgt == 1000ULL + 64u);
        REQUIRE(alias_tgt == 0ULL);
        for (uint32_t b : kTestBanks) {
            if (b != 64u) {
                REQUIRE(!small_ring.inflight_tx_unsynced[b]);
            } else {
                REQUIRE(small_ring.inflight_tx_unsynced[b]);
            }
        }
    }

    // 5. Large-16 ring hazard check works symmetrically in the same template.
    {
        large_ring.inflight_target[15]      = 777ULL;
        large_ring.inflight_src_lo[15]      = shared_va;
        large_ring.inflight_src_hi[15]      = shared_va + 131072ULL;
        large_ring.inflight_tx_unsynced[15] = true;
        large_ring.inflight_call_seq[15]    = seq;
        uint64_t self_tgt  = 0ULL;
        uint64_t alias_tgt = 0ULL;
        std::bitset<kKsobMaxBanks> lmask{};
        ksob_detail::scan_ring_hazards(
            large_ring, KsobRingClass::kLarge16, KsobRingClass::kSmall128, /*target_bank=*/0u,
            0x0000003000000000ULL, 0x0000003000000000ULL + bytes,
            shared_va, shared_va + bytes,
            /*no_host_wait_active=*/true, /*compute_force_order=*/true,
            /*split_inflight_active=*/false, /*global_call_seq=*/seq + 1ULL,
            self_tgt, alias_tgt, lmask);
        REQUIRE(lmask.count() == 1u);
        REQUIRE(lmask.test(15u));
        REQUIRE(alias_tgt == 777ULL);
    }

    std::printf("[PASS] (4) std::bitset<128> hazard tracking across banks {0,15,16,31,32,63,64,95,96,127} verified\n");
}

void test_multithreaded_mesh_wraps_and_interleaving() {
    using namespace banz::dsv41;

    constexpr uint32_t kSmallOps = 260u; // 2 full wraps of 128 banks (cycles 0, 1, 2) + 4 extra
    constexpr uint32_t kLargeOps = 40u;  // 2.5 wraps of 16 banks interleaved
    constexpr uint32_t kTotalOps = kSmallOps + kLargeOps;

    auto mesh = std::make_shared<ksob_detail::KsobMesh>();
    mesh->reset_runtime_sync();

    std::array<std::atomic<uint64_t>, kKsobWorldSize> sim_hw_cg{};
    for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
        sim_hw_cg[r].store(0ULL, std::memory_order_relaxed);
        mesh->attach_hw_cg_ctr(r, reinterpret_cast<const volatile uint64_t*>(&sim_hw_cg[r]));
    }

    std::array<bool, kKsobWorldSize>                   rank_ok{};
    std::array<uint64_t, kKsobWorldSize>               rank_small_calls{};
    std::array<uint64_t, kKsobWorldSize>               rank_large_calls{};
    std::array<uint64_t, kKsobWorldSize>               rank_first88_wrap_waits{};
    std::array<std::bitset<kKsobSmallNumBanks>, kKsobWorldSize> rank_small_banks_seen{};
    std::array<std::bitset<kKsobNumBanks>, kKsobWorldSize>      rank_large_banks_seen{};

    std::vector<std::thread> threads;
    threads.reserve(kKsobWorldSize);
    for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
        threads.emplace_back([&, r]() {
            ksob_detail::KsobRingTracking<kKsobNumBanks>      large_ring{};
            ksob_detail::KsobRingTracking<kKsobSmallNumBanks> small_ring{};
            uint64_t next_cg_tgt = 1ULL;
            uint32_t s_done      = 0u;
            uint32_t l_done      = 0u;
            bool ok              = true;

            for (uint32_t step = 0u; step < kTotalOps; ++step) {
                // Interleave: every 7th op while large ops remain -> 131072 B (Large-16);
                // otherwise -> 61440 B (Small-128). Identical lockstep schedule across all 4 ranks.
                const bool want_large = (l_done < kLargeOps) &&
                                        ((s_done >= kSmallOps) || ((step % 7u) == 6u));
                const uint64_t wire_bytes = want_large ? 131072ULL : 61440ULL;
                const bool is_small = ksob_detail::select_ksob_small_ring128(
                    wire_bytes, /*is_rs_ag=*/false, /*small_ring128_active=*/true);
                if (is_small == want_large) {
                    ok = false;
                    break;
                }
                const KsobRingClass rc = is_small ? KsobRingClass::kSmall128 : KsobRingClass::kLarge16;
                const uint32_t bank    = is_small ? small_ring.next_bank() : large_ring.next_bank();
                const uint64_t cyc     = is_small ? small_ring.bank_cycle[bank] : large_ring.bank_cycle[bank];

                // Wait cross-rank generation barrier on wrap (cyc >= 1).
                bool waited = false;
                std::string berr;
                if (!mesh->wait_bank_generation_barrier(
                        r, bank, cyc, kKsobWorldSize, 5000.0, &berr, rc, &waited)) {
                    ok = false;
                    break;
                }
                if (is_small && s_done < 88u && waited) {
                    ++rank_first88_wrap_waits[r];
                }

                // Publish simulated hardware completion target, advance simulated GPU CG counter
                // (proving peer lock-free HW CG observation works across banks 0..127), then retire.
                const uint64_t tgt = next_cg_tgt++;
                if (is_small) {
                    ++small_ring.bank_cycle[bank];
                    ++small_ring.ring_call_seq;
                    mesh->publish_bank_inflight(r, bank, small_ring.bank_cycle[bank], tgt, rc);
                    sim_hw_cg[r].store(tgt, std::memory_order_release);
                    mesh->mark_bank_done(r, bank, small_ring.bank_cycle[bank], rc);
                    rank_small_banks_seen[r].set(bank);
                    ++s_done;
                } else {
                    ++large_ring.bank_cycle[bank];
                    ++large_ring.ring_call_seq;
                    mesh->publish_bank_inflight(r, bank, large_ring.bank_cycle[bank], tgt, rc);
                    sim_hw_cg[r].store(tgt, std::memory_order_release);
                    mesh->mark_bank_done(r, bank, large_ring.bank_cycle[bank], rc);
                    rank_large_banks_seen[r].set(bank);
                    ++l_done;
                }
            }

            // Verify final bank_cycle counts after exactly 260 small ops (2*128 + 4) and 40 large ops (2*16 + 8).
            if (ok) {
                for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                    const uint64_t exp = (b < 4u) ? 3ULL : 2ULL;
                    if (small_ring.bank_cycle[b] != exp) ok = false;
                }
                for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                    const uint64_t exp = (b < 8u) ? 3ULL : 2ULL;
                    if (large_ring.bank_cycle[b] != exp) ok = false;
                }
            }
            rank_small_calls[r] = small_ring.ring_call_seq;
            rank_large_calls[r] = large_ring.ring_call_seq;
            rank_ok[r]          = ok;
        });
    }
    for (auto& t : threads) t.join();

    for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
        mesh->detach_hw_cg_ctr(r);
        REQUIRE(rank_ok[r]);
        REQUIRE(rank_small_calls[r] == kSmallOps);
        REQUIRE(rank_large_calls[r] == kLargeOps);
        REQUIRE(rank_first88_wrap_waits[r] == 0ULL);
        REQUIRE(rank_small_banks_seen[r].all());
        REQUIRE(rank_large_banks_seen[r].all());
    }

    // Verify barrier diagnostics formatting safely handles every small-ring bank index 0..127.
    for (uint32_t b : {0u, 15u, 16u, 31u, 32u, 63u, 64u, 95u, 96u, 127u}) {
        const std::string diag = mesh->format_barrier_diagnostics(
            0u, b, 2ULL, kKsobWorldSize, 1000.0, KsobRingClass::kSmall128);
        REQUIRE(diag.find("ring=small128") != std::string::npos);
        REQUIRE(diag.find("bank=" + std::to_string(b)) != std::string::npos);
    }

    // Verify peer HW CG observation works specifically on high bank indices (32..127) without mark_bank_done.
    {
        auto mesh2 = std::make_shared<ksob_detail::KsobMesh>();
        mesh2->reset_runtime_sync();
        std::atomic<uint64_t> cg1{500ULL};
        mesh2->attach_hw_cg_ctr(1u, reinterpret_cast<const volatile uint64_t*>(&cg1));
        mesh2->publish_bank_inflight(1u, 127u, 1ULL, 501ULL, KsobRingClass::kSmall128);
        REQUIRE(!mesh2->try_observe_peer_hw_bank_done(1u, 127u, 1ULL, KsobRingClass::kSmall128));
        cg1.store(501ULL, std::memory_order_release);
        REQUIRE(mesh2->try_observe_peer_hw_bank_done(1u, 127u, 1ULL, KsobRingClass::kSmall128));
        // Must NOT leak into Large-16 ring!
        REQUIRE(!mesh2->try_observe_peer_hw_bank_done(1u, 15u, 1ULL, KsobRingClass::kLarge16));
        mesh2->detach_hw_cg_ctr(1u);
    }

    std::printf("[PASS] (5) 4-rank KsobMesh 260 small-ring ops (2+ wraps) + 40 large-ring interleaved verified\n");
}

void test_db_fifo_credits_and_cache_keys() {
    using namespace banz::dsv41;

    // 1. DB FIFO credit guards: validated wave cap == 61, extra guard == 1 (total guard == 2).
    {
        uint32_t max_entries  = 0u;
        uint32_t free_credits = 0u;
        // 512-byte FIFO => 64 entries of 8 B => usable credits = 64 - 2 = 62 (capped at wave cap 61).
        REQUIRE(banz::inchain_roce::validate_db_fifo_credits(512u, 0u, 0u, 1u, max_entries, free_credits));
        REQUIRE(max_entries == 64u);
        REQUIRE(free_credits == 62u);
        REQUIRE(banz::inchain_roce::has_db_fifo_credit_fast(64u, 0u, 0u, 61u));
        REQUIRE(!banz::inchain_roce::has_db_fifo_credit_fast(64u, 0u, 0u, 62u)); // exceeds wave cap 61
        // 62 used entries out of 64 => avail == 2 <= kGuard(2) => must reject even 1 entry!
        REQUIRE(!banz::inchain_roce::has_db_fifo_credit_fast(64u, 62u, 0u, 1u));
        // 61 used entries out of 64 => avail == 3 > kGuard(2) => allows exactly 1 entry!
        REQUIRE(banz::inchain_roce::has_db_fifo_credit_fast(64u, 61u, 0u, 1u));
        REQUIRE(!banz::inchain_roce::has_db_fifo_credit_fast(64u, 61u, 0u, 2u));
    }

    // 2. Worst-case simultaneous inflight WQEs across 128 small + 16 large (2 WQE RS+AG) = 160 < 256.
    REQUIRE(kKsobSmallNumBanks + 2u * kKsobNumBanks < kKsobSmallMinWqDepth);

    // 3. KsobCcbKey disambiguates ring_class=0 (Large-16) vs ring_class=1 (Small-128) across all banks.
    {
        std::unordered_map<ksob_detail::KsobCcbKey, uint32_t, ksob_detail::KsobCcbKeyHash> map;
        for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
            ksob_detail::KsobCcbKey k0{0u, static_cast<uint8_t>(b), 1u, 0x42u, 0u, 0x1000ULL, 0x2000ULL, 30720u, 1ULL};
            map.emplace(k0, b);
        }
        for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
            ksob_detail::KsobCcbKey k1{0u, static_cast<uint8_t>(b), 1u, 0x42u, 1u, 0x1000ULL, 0x2000ULL, 30720u, 1ULL};
            map.emplace(k1, 1000u + b);
        }
        REQUIRE(map.size() == kKsobNumBanks + kKsobSmallNumBanks);
        for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
            ksob_detail::KsobCcbKey k0{0u, static_cast<uint8_t>(b), 1u, 0x42u, 0u, 0x1000ULL, 0x2000ULL, 30720u, 1ULL};
            REQUIRE(map.at(k0) == b);
        }
        for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
            ksob_detail::KsobCcbKey k1{0u, static_cast<uint8_t>(b), 1u, 0x42u, 1u, 0x1000ULL, 0x2000ULL, 30720u, 1ULL};
            REQUIRE(map.at(k1) == 1000u + b);
        }
    }

    // 4. Default-constructed Dsv41KsobAllReduce reports clean telemetry & inactive small ring.
    {
        Dsv41KsobAllReduce driver;
        REQUIRE(!driver.ready());
        REQUIRE(!driver.small_ring128_active());
        REQUIRE(driver.calls_completed() == 0ULL);
        REQUIRE(driver.small_calls_completed() == 0ULL);
        REQUIRE(driver.large_calls_completed() == 0ULL);
        const auto tel = driver.ring_telemetry();
        REQUIRE(tel.ring_wrap_waits == 0ULL);
        REQUIRE(tel.small_ring_calls == 0ULL);
        REQUIRE(tel.large_ring_calls == 0ULL);
        REQUIRE(tel.alias_waits == 0ULL);
        REQUIRE(tel.db_fifo_waits == 0ULL);
    }

    std::printf("[PASS] (6) DB FIFO credit guards (<= 61 wave cap), WQ depth >= 256, and CCB key isolation verified\n");
}

} // namespace

int main() {
    test_env_and_hbm_budget();
    test_sob_pool_bounds_and_fallback();
    test_lockstep_class_selection();
    test_bitset128_hazard_tracking();
    test_multithreaded_mesh_wraps_and_interleaving();
    test_db_fifo_credits_and_cache_keys();

    if (g_failed != 0) {
        std::fprintf(stderr, "FAILED %d assertions in test_dsv41_roce_ksob_ring128\n", g_failed);
        return 1;
    }
    std::printf("ALL 6 test_dsv41_roce_ksob_ring128 suites PASSED!\n");
    return 0;
}
