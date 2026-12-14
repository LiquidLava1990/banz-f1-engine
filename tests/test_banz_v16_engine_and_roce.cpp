// SPDX-License-Identifier: Apache-2.0
// CPU-only regression tests for fw_v1.6 engine cache, binning, and RoCE selection.

#include "banz/direct_roce_nic.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace {

int g_tests_passed = 0;

#define REQUIRE(cond)                                                                       \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

void set_threshold_env(const char* value) {
#if defined(_WIN32)
    REQUIRE(_putenv_s("BANZ_ROCE_RS_AG_MIN_BYTES", value) == 0);
#else
    REQUIRE(setenv("BANZ_ROCE_RS_AG_MIN_BYTES", value, 1) == 0);
#endif
}

void clear_threshold_env() {
#if defined(_WIN32)
    REQUIRE(_putenv_s("BANZ_ROCE_RS_AG_MIN_BYTES", "") == 0);
#else
    REQUIRE(unsetenv("BANZ_ROCE_RS_AG_MIN_BYTES") == 0);
#endif
}

void test_auto_allreduce_selection() {
    using banz::select_auto_allreduce_rs_ag;
    clear_threshold_env();

    REQUIRE(!select_auto_allreduce_rs_ag(128u * 1024u, 4u));
    REQUIRE(select_auto_allreduce_rs_ag(512u * 1024u, 4u));
    REQUIRE(select_auto_allreduce_rs_ag(128u * 1024u, 4u, 98304u));
    REQUIRE(select_auto_allreduce_rs_ag(256u * 1024u, 4u, 131072u));
    REQUIRE(!select_auto_allreduce_rs_ag(8u * 1024u, 4u, 98304u));
    REQUIRE(!select_auto_allreduce_rs_ag(128u * 1024u, 1u, 98304u));
    REQUIRE(!select_auto_allreduce_rs_ag(128u * 1024u + 2u, 4u, 98304u));
    REQUIRE(!select_auto_allreduce_rs_ag(128u * 1024u, 4u, 16383u));

    set_threshold_env("98304");
    REQUIRE(banz::resolve_deterministic_ar_algo(
                banz::DeterministicArAlgorithm::Auto, 4u, 128u * 1024u) ==
            banz::DeterministicArAlgorithm::FullMeshScatterGather);
    set_threshold_env("not-a-size");
    REQUIRE(banz::resolve_deterministic_ar_algo(
                banz::DeterministicArAlgorithm::Auto, 4u, 1024u * 1024u) ==
            banz::DeterministicArAlgorithm::DirectFullMesh);
    clear_threshold_env();
    ++g_tests_passed;
}

struct LifetimeProbe {
    explicit LifetimeProbe(std::atomic<bool>& destroyed_in) : destroyed(destroyed_in) {}
    ~LifetimeProbe() { destroyed.store(true, std::memory_order_release); }
    std::atomic<bool>& destroyed;
};

void test_cache_entry_shared_lifetime_and_unlocked_wait() {
    std::mutex cache_mutex;
    std::shared_ptr<LifetimeProbe> cached;
    std::atomic<bool> destroyed{false};
    std::atomic<bool> waiter_started{false};
    std::atomic<bool> waiter_finished{false};

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cached = std::make_shared<LifetimeProbe>(destroyed);
    }
    std::shared_ptr<LifetimeProbe> in_flight;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        in_flight = cached;
    }

    std::thread waiter([&] {
        waiter_started.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lock(cache_mutex);
        waiter_finished.store(true, std::memory_order_release);
        cached.reset();
    });
    while (!waiter_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!waiter_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    REQUIRE(waiter_finished.load(std::memory_order_acquire));
    REQUIRE(!destroyed.load(std::memory_order_acquire));
    in_flight.reset();
    waiter.join();
    REQUIRE(destroyed.load(std::memory_order_acquire));
    ++g_tests_passed;
}

void test_module3_row_balance() {
    const ge::TpcBinningInfo module3 = ge::decode_tpc_binning_mask(0x00200000ULL);
    REQUIRE(module3.has_dcore_asymmetry());
    REQUIRE(module3.binned_primary_tpc == 21);
    REQUIRE(module3.underloaded_dcore == 3);

    const ge::TpcRowBalance balance = ge::TpcRowBalance::dcore_balanced(
        static_cast<uint8_t>(module3.binned_primary_tpc));
    REQUIRE(balance.active());
    REQUIRE(balance.mode == 1u);
    std::array<uint32_t, 4> totals{};
    uint32_t spare_rows = 0u;
    uint32_t peer_rows = 0u;
    for (uint32_t box = 0u; box < 24u; ++box) {
        uint32_t offset = (box / 4u) * 43u;
        uint32_t count = (offset < 256u) ? std::min(43u, 256u - offset) : 0u;
        REQUIRE(balance.slice(4u, 256u, 43u, 24u, 0u, box, offset, count) ==
                ((box % 4u) == (21u % 4u)));
        totals[box % 4u] += count;
        if (box == 21u) {
            spare_rows = count;
        } else if ((box % 4u) == (21u % 4u)) {
            peer_rows = count;
        }
    }
    for (uint32_t total : totals) REQUIRE(total == 256u);
    REQUIRE(spare_rows > 0u && spare_rows < peer_rows);
    ++g_tests_passed;
}

} // namespace

int main() {
    test_auto_allreduce_selection();
    test_cache_entry_shared_lifetime_and_unlocked_wait();
    test_module3_row_balance();
    std::printf("[PASS] %d fw_v1.6 CPU-only test groups\n", g_tests_passed);
    return 0;
}
