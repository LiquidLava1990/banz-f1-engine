// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit test suite for the Model-Agnostic Unified HBM Paged KV Pool
// (`tools/banz_unified_kv_pool.hpp`, namespace `banz::kvpool`):
//   1. Opt-in env controls (`BANZ_UNIFIED_KV_POOL`, `BANZ_UNIFIED_KV_TAIL_BORROW`)
//      & config validation fail-closed behavior.
//   2. Exact O(1) low-first frame allocation & flat 2D `page_table_i32()` layout.
//   3. Mixed 1M-context session + 23 concurrent 4K-32K sessions sharing one pool
//      (both full HBM resident and tight HBM + 2.25 MiB OS-reclaimable HostSlabTracker
//      spillover with byte-exact HBM <-> Host round-trip and zero leaks).
//   4. CoW prefix sharing across 16 sessions + divergent trailing partial-page CoW
//      materialization + explicit CoW materialization + MTP `rollback_slot` invariants.
//   5. Contiguous high-frame tail-borrowing (`424 MiB` CP4 workspace): fast path,
//      fragmented low-frame evacuation (including CoW-shared high frames & workspace
//      poison overwrite verification), mid-evacuation failure rollback, and dual leases.
//   6. Double-return (including stale lease copy), forged lease, OOM, out-of-bounds
//      fail-closed safety, and multithreaded concurrency stress.

#include "../../tools/banz_unified_kv_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace banz::kvpool;

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn();                                                                                      \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr || value[0] == '\0') {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvGuard {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    explicit ScopedEnvGuard(const char* n) : name(n) {
        const char* cur = std::getenv(n);
        if (cur != nullptr) {
            had_prev = true;
            prev_val = cur;
        }
    }
    ~ScopedEnvGuard() {
        set_env_var(name.c_str(), had_prev ? prev_val.c_str() : "");
    }
};

// Deterministic byte pattern for simulated HBM / host page contents.
uint8_t page_byte_pattern(uint32_t tag, uint32_t byte_idx) noexcept {
    const uint32_t mix = (tag * 2654435761u) ^ (byte_idx * 40503u);
    return static_cast<uint8_t>((mix >> 8u) ^ (mix & 0xFFu));
}

void fill_pattern(uint8_t* dst, uint64_t bytes, uint32_t tag) noexcept {
    for (uint64_t i = 0ULL; i < bytes; ++i) {
        dst[i] = page_byte_pattern(tag, static_cast<uint32_t>(i));
    }
}

bool verify_pattern(const uint8_t* src, uint64_t bytes, uint32_t tag) noexcept {
    for (uint64_t i = 0ULL; i < bytes; ++i) {
        if (src[i] != page_byte_pattern(tag, static_cast<uint32_t>(i))) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Test 1: Env Defaults, Strict Parsing & Fail-Closed Config Checks
// ============================================================================

void test_env_and_fail_closed() {
    // Pure value-based parsing checks.
    {
        const auto c = UnifiedKvPoolEnvConfig::from_values(nullptr, nullptr);
        CHECK(c.valid, "unset env vars are valid");
        CHECK(!c.enabled, "BANZ_UNIFIED_KV_POOL defaults to 0");
        CHECK(!c.tail_borrow_enabled, "BANZ_UNIFIED_KV_TAIL_BORROW defaults to 0");
        CHECK(!c.effective_tail_borrow(), "effective_tail_borrow is false by default");
    }
    {
        // Tail borrow enabled without master pool -> fail-closed!
        const auto c = UnifiedKvPoolEnvConfig::from_values("0", "1");
        CHECK(c.valid, "0 + 1 are valid booleans");
        CHECK(!c.enabled, "master pool is disabled");
        CHECK(c.tail_borrow_enabled, "raw tail flag parsed as true");
        CHECK(!c.effective_tail_borrow(), "effective_tail_borrow fails closed when master pool=0");
    }
    {
        const auto c = UnifiedKvPoolEnvConfig::from_values("1", "1");
        CHECK(c.valid && c.enabled && c.tail_borrow_enabled && c.effective_tail_borrow(),
              "1 + 1 enables pool and tail borrow");
    }
    {
        const auto c = UnifiedKvPoolEnvConfig::from_values("yes", "1");
        CHECK(!c.valid && !c.enabled && !c.tail_borrow_enabled && !c.effective_tail_borrow(),
              "invalid BANZ_UNIFIED_KV_POOL fails closed");
        CHECK(!c.error.empty(), "error message populated on invalid env");
    }
    {
        const auto c = UnifiedKvPoolEnvConfig::from_values("1", "2");
        CHECK(!c.valid && !c.enabled && !c.tail_borrow_enabled && !c.effective_tail_borrow(),
              "invalid BANZ_UNIFIED_KV_TAIL_BORROW fails closed");
    }

    // Process env round-trip via from_env().
    {
        ScopedEnvGuard g1(kEnvUnifiedKvPool);
        ScopedEnvGuard g2(kEnvUnifiedKvTailBorrow);
        set_env_var(kEnvUnifiedKvPool, "");
        set_env_var(kEnvUnifiedKvTailBorrow, "");
        auto c0 = UnifiedKvPoolEnvConfig::from_env();
        CHECK(c0.valid && !c0.enabled && !c0.effective_tail_borrow(), "from_env unset defaults off");

        set_env_var(kEnvUnifiedKvPool, "1");
        set_env_var(kEnvUnifiedKvTailBorrow, "1");
        auto c1 = UnifiedKvPoolEnvConfig::from_env();
        CHECK(c1.valid && c1.enabled && c1.effective_tail_borrow(), "from_env picks up 1 + 1");

        set_env_var(kEnvUnifiedKvTailBorrow, "bogus");
        auto c2 = UnifiedKvPoolEnvConfig::from_env();
        CHECK(!c2.valid && !c2.enabled && !c2.effective_tail_borrow(), "from_env fails closed on bogus value");
    }

    // Pool config validation fail-closed checks.
    {
        UnifiedKvPagePool pool;
        std::string err;

        UnifiedKvPoolConfig bad{};
        bad.total_frames       = 0u;
        bad.page_tokens        = 64u;
        bad.page_bytes         = kDefaultPageBytes;
        bad.max_slots          = 4u;
        bad.max_pages_per_slot = 16u;
        CHECK(!pool.init(bad, &err), "total_frames=0 rejected");

        bad.total_frames = 128u;
        bad.base_va      = 0x1001ULL; // not 4 KiB aligned
        CHECK(!pool.init(bad, &err), "unaligned base_va rejected");

        bad.base_va    = 0x100000ULL;
        bad.page_bytes = 5000ULL; // not 4 KiB multiple
        CHECK(!pool.init(bad, &err), "unaligned page_bytes rejected");

        bad.page_bytes          = kDefaultPageBytes;
        bad.tail_borrow_enabled = false;
        CHECK(pool.init(bad, &err), "valid config initializes cleanly");

        TailLease lease{};
        CHECK(!pool.borrow_tail_contiguous(kDefaultPageBytes, &lease, {}, &err),
              "tail borrow refused when BANZ_UNIFIED_KV_TAIL_BORROW is disabled");
        CHECK(!lease.active, "failed tail borrow leaves lease inactive");
        CHECK(pool.audit_invariants_full(&err), "invariants intact after refused tail borrow");
    }
}

// ============================================================================
// Test 2: Exact O(1) Low-First Allocation & Flat 2D Page Table Layout
// ============================================================================

void test_low_first_allocator_and_page_table() {
    UnifiedKvPoolConfig cfg{};
    cfg.base_va            = 0x10000000ULL;
    cfg.total_frames       = 256u;
    cfg.page_tokens        = 64u;
    cfg.page_bytes         = kDefaultPageBytes;
    cfg.max_slots          = 8u;
    cfg.max_pages_per_slot = 32u;

    UnifiedKvPagePool pool;
    std::string err;
    CHECK(pool.init(cfg, &err), "pool init succeeds");

    // Verify all page table entries start at -1.
    const int32_t* pt = pool.page_table_i32();
    CHECK(pt != nullptr, "page_table_i32() non-null");
    CHECK(pool.page_table_elements() == 8u * 32u, "page_table_elements == 256");
    CHECK(pool.page_table_bytes() == 8u * 32u * sizeof(int32_t), "page_table_bytes exact");
    for (size_t i = 0u; i < pool.page_table_elements(); ++i) {
        CHECK(pt[i] == kInvalidFrame, "unallocated page_table entry == -1");
    }

    // Allocate 3 pages for slot 0 -> must receive frames 0, 1, 2 in exact order.
    const uint64_t gen0 = pool.page_table_generation();
    auto r0 = pool.allocate_slot_pages(0u, 192u);
    CHECK(r0.ok && r0.newly_allocated_frames == 3u && r0.new_pages == 3u, "slot 0 allocated 3 pages");
    CHECK(pool.page_table_generation() > gen0, "page_table_generation incremented");
    CHECK(pt[0u * 32u + 0u] == 0 && pt[0u * 32u + 1u] == 1 && pt[0u * 32u + 2u] == 2,
          "slot 0 received lowest frames 0, 1, 2");
    CHECK(pool.frame_va(2) == cfg.base_va + 2ULL * cfg.page_bytes, "frame_va exact");

    // Allocate 3 pages for slot 1 -> frames 3, 4, 5.
    auto r1 = pool.allocate_slot_pages(1u, 192u);
    CHECK(r1.ok && pt[1u * 32u + 0u] == 3 && pt[1u * 32u + 1u] == 4 && pt[1u * 32u + 2u] == 5,
          "slot 1 received frames 3, 4, 5");

    // Free slot 0 (releases 0, 1, 2) -> next allocation on slot 2 MUST reuse 0, 1, 2, then 6!
    auto f0 = pool.free_slot(0u);
    CHECK(f0.ok && f0.freed_physical_frames == 3u, "slot 0 freed 3 frames");
    auto r2 = pool.allocate_slot_pages(2u, 256u);
    CHECK(r2.ok && r2.newly_allocated_frames == 4u, "slot 2 allocated 4 pages");
    CHECK(pt[2u * 32u + 0u] == 0 && pt[2u * 32u + 1u] == 1 &&
          pt[2u * 32u + 2u] == 2 && pt[2u * 32u + 3u] == 6,
          "low-first allocator reused 0, 1, 2 before touching 6 (keeping high frames idle)");

    // Verify snapshot_page_table_i32 matches flat view identically.
    const std::vector<int32_t> snap = pool.snapshot_page_table_i32();
    CHECK(snap.size() == pool.page_table_elements(), "snapshot size matches");
    CHECK(std::memcmp(snap.data(), pt, pool.page_table_bytes()) == 0, "snapshot bit-identical to page_table_i32");

    CHECK(pool.audit_invariants_full(&err), "full invariant audit passes");
}

// ============================================================================
// Test 3: Mixed 1M-Context Session + 23 Concurrent 4K-32K Sessions
//         (Full HBM Resident + Tight HBM w/ 2.25 MiB HostSlabTracker Spillover)
// ============================================================================

void test_mixed_1m_and_23_sessions_hbm_and_host_spill() {
    // Part A: Full HBM resident mixed workload (1x 1M + 16x 4K + 7x 32K = 24 concurrent slots).
    {
        constexpr uint32_t kPageTokens    = 256u;
        constexpr uint32_t kMaxPages1M    = 4096u; // 4096 * 256 = 1,048,576 tokens
        constexpr uint32_t kTotalFrames   = 6144u; // ~3.19 GiB at 544 KiB/frame
        constexpr uint32_t kNumSlots      = 24u;

        UnifiedKvPoolConfig cfg{};
        cfg.base_va             = 0x20000000ULL;
        cfg.total_frames        = kTotalFrames;
        cfg.page_tokens         = kPageTokens;
        cfg.page_bytes          = kDefaultPageBytes;
        cfg.max_slots           = kNumSlots;
        cfg.max_pages_per_slot  = kMaxPages1M;
        cfg.tail_borrow_enabled = true;

        UnifiedKvPagePool pool;
        std::string err;
        CHECK(pool.init(cfg, &err), "mixed 1M+23 pool init succeeds");

        // Slot 0: 1M context session (1,048,576 tokens = 4,096 frames).
        auto r1m = pool.allocate_slot_pages(0u, 1048576u);
        CHECK(r1m.ok && r1m.new_pages == 4096u && r1m.newly_allocated_frames == 4096u,
              "slot 0 allocated full 1M context (4096 frames)");

        // Slots 1..16: 16 concurrent 4K sessions (4,096 tokens = 16 frames each -> 256 frames).
        for (uint32_t s = 1u; s <= 16u; ++s) {
            auto r = pool.allocate_slot_pages(s, 4096u);
            CHECK(r.ok && r.new_pages == 16u, "4K session allocated");
        }

        // Slots 17..23: 7 concurrent 32K sessions (32,768 tokens = 128 frames each -> 896 frames).
        for (uint32_t s = 17u; s <= 23u; ++s) {
            auto r = pool.allocate_slot_pages(s, 32768u);
            CHECK(r.ok && r.new_pages == 128u, "32K session allocated");
        }

        const auto st_mid = pool.stats();
        const uint32_t expected_alloc = 4096u + 16u * 16u + 7u * 128u; // 5248 frames
        CHECK(st_mid.allocated_frames == expected_alloc, "allocated_frames == 5248");
        CHECK(st_mid.free_frames == kTotalFrames - expected_alloc, "free_frames == 896");
        CHECK(st_mid.total_refcounts + st_mid.free_frames + st_mid.borrowed_frames == kTotalFrames,
              "sum(refcounts) + free + borrowed == total_frames");
        CHECK(pool.audit_invariants_full(&err), "mixed 1M+23 full invariant audit passes");

        // Free all 24 sessions in mixed order -> zero leaks.
        for (uint32_t s = 1u; s < kNumSlots; s += 2u) {
            CHECK(pool.free_slot(s).ok, "free odd slot");
        }
        CHECK(pool.free_slot(0u).ok, "free 1M slot 0");
        for (uint32_t s = 2u; s < kNumSlots; s += 2u) {
            CHECK(pool.free_slot(s).ok, "free even slot");
        }

        const auto st_end = pool.stats();
        CHECK(st_end.free_frames == kTotalFrames && st_end.allocated_frames == 0u &&
              st_end.total_refcounts == 0ULL,
              "zero leaks after freeing 1M + 23 concurrent sessions");
        CHECK(pool.audit_invariants_full(&err), "post-free invariant audit passes");
    }

    // Part B: Tight HBM pool where 1M session spills cold pages into OS-reclaimable
    //         2.25 MiB HostSlabTracker slabs while 23 concurrent 4K-32K sessions +
    //         CP4 tail-borrow share the same HBM pool (with real byte-exact data copy!).
    {
        // Scale page size to 8 KiB (4 KiB aligned) with 32 KiB slabs (4 pages/slab) in real
        // HostMemory mode to verify true byte-for-byte HBM <-> Host slab transfers and OS
        // slab allocation/return counts, PLUS check default 2.25 MiB slab math!
        CHECK(kDefaultHostSlabBytes == 2359296ULL, "default host slab is exactly 2.25 MiB");
        CHECK(kDefaultHostSlabBytes / kDefaultPageBytes == 4ULL, "2.25 MiB slab holds 4x 544 KiB pages");

        constexpr uint64_t kSimPageBytes  = 8192ULL;   // 8 KiB aligned simulated page
        constexpr uint64_t kSimSlabBytes  = 32768ULL;  // 4 pages per host slab
        constexpr uint32_t kPageTokens    = 256u;
        constexpr uint32_t kMaxPages1M    = 4096u;     // 1M tokens
        constexpr uint32_t kTotalFrames   = 2400u;     // Tighter than 5,248 logical pages!
        constexpr uint32_t kNumSlots      = 24u;

        std::atomic<uint64_t> os_slab_allocs{0ULL};
        std::atomic<uint64_t> os_slab_frees{0ULL};

        UnifiedKvPoolConfig cfg{};
        cfg.base_va             = 0x40000000ULL;
        cfg.total_frames        = kTotalFrames;
        cfg.page_tokens         = kPageTokens;
        cfg.page_bytes          = kSimPageBytes;
        cfg.max_slots           = kNumSlots;
        cfg.max_pages_per_slot  = kMaxPages1M;
        cfg.tail_borrow_enabled = true;
        cfg.host_slab_bytes     = kSimSlabBytes;
        cfg.host_backing_mode   = HostSlabBackingMode::CustomHooks;
        cfg.host_alloc_slab_fn  = [&](uint64_t bytes) -> void* {
            ++os_slab_allocs;
            return ::operator new(static_cast<size_t>(bytes),
                                  std::align_val_t(static_cast<size_t>(kHbmPageAlignBytes)),
                                  std::nothrow);
        };
        cfg.host_free_slab_fn = [&](void* ptr, uint64_t /*bytes*/) {
            ++os_slab_frees;
            ::operator delete(ptr, std::align_val_t(static_cast<size_t>(kHbmPageAlignBytes)));
        };

        UnifiedKvPagePool pool;
        std::string err;
        CHECK(pool.init(cfg, &err), "tight HBM + host spillover pool init succeeds");

        // Simulated HBM memory backing the 2400 frames.
        std::vector<uint8_t> sim_hbm(static_cast<size_t>(kTotalFrames) * static_cast<size_t>(kSimPageBytes), 0u);
        auto hbm_ptr = [&](int32_t frame) -> uint8_t* {
            return sim_hbm.data() + static_cast<size_t>(frame) * static_cast<size_t>(kSimPageBytes);
        };

        auto d2h_copy = [&](int32_t frame, uint64_t /*va*/, const HostSpillLocation& loc) -> bool {
            if (loc.host_ptr == nullptr || loc.bytes != kSimPageBytes) {
                return false;
            }
            std::memcpy(loc.host_ptr, hbm_ptr(frame), static_cast<size_t>(kSimPageBytes));
            // Poison freed HBM frame to prove data really lives in host slab!
            std::memset(hbm_ptr(frame), 0xA5, static_cast<size_t>(kSimPageBytes));
            return true;
        };
        auto h2d_copy = [&](int32_t frame, uint64_t /*va*/, const HostSpillLocation& loc) -> bool {
            if (loc.host_ptr == nullptr || loc.bytes != kSimPageBytes) {
                return false;
            }
            std::memcpy(hbm_ptr(frame), loc.host_ptr, static_cast<size_t>(kSimPageBytes));
            return true;
        };

        // Grow slot 0 up to 1M tokens (4,096 pages) in 512-page chunks, spilling older cold pages
        // to host slabs so HBM residency stays <= 512 pages for slot 0!
        constexpr uint32_t kHotWindowPages = 512u;
        for (uint32_t chunk = 0u; chunk < 8u; ++chunk) {
            const uint32_t start_p = chunk * 512u;
            auto r = pool.allocate_slot_pages(0u, 512u * kPageTokens);
            CHECK(r.ok, "1M chunk allocation succeeds");
            for (uint32_t p = start_p; p < start_p + 512u; ++p) {
                const int32_t f = pool.slot_page_frame(0u, p);
                CHECK(f >= 0, "newly allocated chunk page resident in HBM");
                fill_pattern(hbm_ptr(f), kSimPageBytes, 100000u + p);
            }
            // Spill previous chunk's 512 pages to host slabs once we exceed hot window.
            if (chunk > 0u) {
                const uint32_t spill_start = (chunk - 1u) * 512u;
                for (uint32_t p = spill_start; p < spill_start + 512u; ++p) {
                    auto sp = pool.spill_page_to_host(0u, p, d2h_copy);
                    CHECK(sp.ok && sp.hbm_frame_released, "cold 1M page spilled to host slab");
                    CHECK(pool.slot_page_frame(0u, p) == kInvalidFrame, "spilled page marked -1 in HBM page table");
                }
            }
        }

        CHECK(pool.slot_tokens(0u) == 1048576u, "slot 0 holds full 1M logical tokens");
        const auto st_spilled = pool.stats();
        CHECK(st_spilled.allocated_frames == kHotWindowPages, "slot 0 uses only 512 HBM frames");
        CHECK(st_spilled.host_slabs.active_spilled_pages == 3584ULL, "3584 cold pages offloaded to host slabs");
        CHECK(st_spilled.host_slabs.active_slabs == 3584ULL / 4ULL, "896 active host slabs");
        CHECK(os_slab_allocs.load() == 896ULL, "OS allocator called 896 times");

        // Now concurrently serve 23 active 4K-32K sessions (16x 4K + 7x 32K = 1,152 frames) in the SAME pool!
        for (uint32_t s = 1u; s <= 16u; ++s) {
            CHECK(pool.allocate_slot_pages(s, 4096u).ok, "concurrent 4K session fits alongside 1M session");
        }
        for (uint32_t s = 17u; s <= 23u; ++s) {
            CHECK(pool.allocate_slot_pages(s, 32768u).ok, "concurrent 32K session fits alongside 1M session");
        }

        // Still have 2400 - 512 - 1152 = 736 free high frames -> borrow 512 frames contiguously!
        TailLease prefill_lease{};
        CHECK(pool.borrow_tail_contiguous(512ULL * kSimPageBytes, &prefill_lease, {}, &err),
              "tail borrow succeeds alongside 1M + 23 concurrent sessions");
        CHECK(prefill_lease.evacuated_frames == 0u, "zero evacuations needed thanks to low-first allocation");
        CHECK(pool.return_tail_contiguous(prefill_lease, &err), "tail lease returned cleanly");

        // Restore 4 spilled cold pages from slot 0 (one full slab's worth) and verify 100% byte-exact data
        // AND verify that emptied host slab is IMMEDIATELY returned to the OS!
        const uint64_t slabs_before_restore = pool.stats().host_slabs.active_slabs;
        for (uint32_t p = 0u; p < 4u; ++p) {
            auto rst = pool.restore_page_from_host(0u, p, h2d_copy);
            CHECK(rst.ok && rst.restored_frame >= 0, "cold page restored to HBM");
            CHECK(verify_pattern(hbm_ptr(rst.restored_frame), kSimPageBytes, 100000u + p),
                  "restored cold page is 100% byte-identical after HBM -> Host -> HBM round-trip");
        }
        CHECK(pool.stats().host_slabs.active_slabs == slabs_before_restore - 1ULL,
              "emptied host slab immediately returned to OS on restore");
        CHECK(os_slab_frees.load() == 1ULL, "OS free hook invoked immediately for emptied slab");

        // Free all 24 slots -> ALL remaining host slabs must be returned to OS with 0 leaks!
        for (uint32_t s = 0u; s < kNumSlots; ++s) {
            CHECK(pool.free_slot(s).ok, "free slot succeeds");
        }
        const auto st_final = pool.stats();
        CHECK(st_final.free_frames == kTotalFrames && st_final.allocated_frames == 0u &&
              st_final.borrowed_frames == 0u && st_final.total_refcounts == 0ULL,
              "zero HBM leaks");
        CHECK(st_final.host_slabs.active_slabs == 0ULL && st_final.host_slabs.active_spilled_pages == 0ULL &&
              st_final.host_slabs.total_slabs_returned == st_final.host_slabs.total_slabs_allocated,
              "100% of host slabs returned to OS on free");
        CHECK(os_slab_frees.load() == os_slab_allocs.load(), "OS alloc/free hooks balanced 1:1");
        CHECK(pool.audit_invariants_full(&err), "tight HBM + spillover final invariant audit passes");
    }
}

// ============================================================================
// Test 4: CoW Prefix Sharing Across 16 Sessions + Divergent Write CoW + Rollback
// ============================================================================

void test_cow_16_sessions_and_mtp_rollback() {
    constexpr uint64_t kSimPageBytes  = 4096ULL;
    constexpr uint32_t kPageTokens    = 64u;
    constexpr uint32_t kPrefixTokens  = 4120u; // 64 full pages + 1 partial trailing page (24 tokens)
    constexpr uint32_t kPrefixPages   = 65u;
    constexpr uint32_t kNumSessions   = 16u;
    constexpr uint32_t kTotalFrames   = 256u;  // Far smaller than 16 * 65 = 1,040 naive frames!

    UnifiedKvPoolConfig cfg{};
    cfg.base_va            = 0x60000000ULL;
    cfg.total_frames       = kTotalFrames;
    cfg.page_tokens        = kPageTokens;
    cfg.page_bytes         = kSimPageBytes;
    cfg.max_slots          = kNumSessions;
    cfg.max_pages_per_slot = 128u;

    UnifiedKvPagePool pool;
    std::string err;
    CHECK(pool.init(cfg, &err), "CoW pool init succeeds");

    std::vector<uint8_t> sim_hbm(static_cast<size_t>(kTotalFrames) * static_cast<size_t>(kSimPageBytes), 0u);
    auto hbm_ptr = [&](int32_t f) -> uint8_t* {
        return sim_hbm.data() + static_cast<size_t>(f) * static_cast<size_t>(kSimPageBytes);
    };
    uint64_t copy_calls = 0ULL;
    auto copy_fn = [&](int32_t src_f, int32_t dst_f, uint64_t src_va, uint64_t dst_va, uint64_t bytes) -> bool {
        if (bytes != kSimPageBytes || src_va != pool.frame_va(src_f) || dst_va != pool.frame_va(dst_f)) {
            return false;
        }
        std::memcpy(hbm_ptr(dst_f), hbm_ptr(src_f), static_cast<size_t>(bytes));
        ++copy_calls;
        return true;
    };

    // Slot 0 populates the 4,120-token shared prefix (65 physical frames).
    auto r0 = pool.allocate_slot_pages(0u, kPrefixTokens);
    CHECK(r0.ok && r0.new_pages == kPrefixPages && r0.newly_allocated_frames == kPrefixPages,
          "slot 0 populated 65 prefix frames");
    for (uint32_t p = 0u; p < kPrefixPages; ++p) {
        const int32_t f = pool.slot_page_frame(0u, p);
        fill_pattern(hbm_ptr(f), kSimPageBytes, 5000u + p);
    }

    // Slots 1..15 share the exact 4,120-token prefix zero-copy.
    for (uint32_t s = 1u; s < kNumSessions; ++s) {
        auto sh = pool.share_prefix_cow(0u, s, kPrefixTokens);
        CHECK(sh.ok && sh.shared_pages == kPrefixPages && sh.partial_tail_shared,
              "slot shared 65 prefix pages zero-copy with partial tail flagged");
        for (uint32_t p = 0u; p < kPrefixPages; ++p) {
            CHECK(pool.slot_page_frame(s, p) == pool.slot_page_frame(0u, p),
                  "all 16 slots map identical physical HBM frame for prefix");
        }
    }

    {
        const auto st = pool.stats();
        CHECK(st.allocated_frames == kPrefixPages, "1x physical HBM footprint (65 frames)");
        CHECK(st.shared_frames == kPrefixPages, "all 65 prefix frames are shared");
        CHECK(st.total_refcounts == uint64_t(kNumSessions) * kPrefixPages, "sum(refcounts) == 1040");
        CHECK(st.cow_saved_frames == uint64_t(kNumSessions - 1u) * kPrefixPages, "975 HBM frames saved via CoW");
        CHECK(st.allocated_frames + st.free_frames + st.borrowed_frames == kTotalFrames, "frame conservation holds");
        CHECK(pool.frame_refcount(pool.slot_page_frame(0u, 64u)) == kNumSessions, "tail frame refcount == 16");
        CHECK(pool.audit_invariants_full(&err), "16-slot CoW sharing invariant audit passes");
    }

    // Diverge slots 1..15 by appending 10 unique tokens each:
    // ONLY trailing partial page 64 must CoW-materialize; pages 0..63 remain refcount == 16!
    for (uint32_t s = 1u; s < kNumSessions; ++s) {
        const int32_t old_tail = pool.slot_page_frame(s, 64u);
        auto app = pool.allocate_slot_pages(s, 10u, copy_fn);
        CHECK(app.ok && app.cow_materialized_trailing, "divergent append triggered trailing partial-page CoW");
        CHECK(app.cow_src_frame == old_tail && app.cow_dst_frame != old_tail, "new private tail frame allocated");
        CHECK(app.newly_allocated_frames == 1u, "only 1 frame allocated for trailing CoW");
        CHECK(pool.frame_refcount(app.cow_dst_frame) == 1u, "diverged tail frame is private (refcount=1)");
        CHECK(verify_pattern(hbm_ptr(app.cow_dst_frame), kSimPageBytes, 5000u + 64u),
              "CoW copied original partial-page prefix bytes intact");
        // Mutate the private tail frame with session-specific bytes -> must not affect slot 0!
        hbm_ptr(app.cow_dst_frame)[0] = static_cast<uint8_t>(0x80u + s);
    }

    CHECK(copy_calls == 15ULL, "exactly 15 CoW copies performed for slots 1..15");
    CHECK(pool.frame_refcount(pool.slot_page_frame(0u, 64u)) == 1u,
          "slot 0 tail frame dropped cleanly to private refcount=1");
    CHECK(verify_pattern(hbm_ptr(pool.slot_page_frame(0u, 64u)), kSimPageBytes, 5000u + 64u),
          "slot 0 original tail frame untouched by divergent sessions");
    for (uint32_t p = 0u; p < 64u; ++p) {
        CHECK(pool.frame_refcount(pool.slot_page_frame(0u, p)) == kNumSessions,
              "full prefix pages 0..63 remain 16x shared");
    }

    // Explicit materialize_cow_page on shared page 10 for slot 2 + failing copy_fn check.
    {
        auto fail_mat = pool.materialize_cow_page(
            2u, 10u, [](int32_t, int32_t, uint64_t, uint64_t, uint64_t) { return false; });
        CHECK(!fail_mat.ok, "materialize_cow_page fails closed if copy_fn returns false");
        CHECK(pool.frame_refcount(pool.slot_page_frame(2u, 10u)) == kNumSessions,
              "refcount unchanged after failed materialize_cow_page");

        auto ok_mat = pool.materialize_cow_page(2u, 10u, copy_fn);
        CHECK(ok_mat.ok && ok_mat.materialized && ok_mat.src_frame != ok_mat.dst_frame,
              "explicit materialize_cow_page succeeded");
        CHECK(pool.frame_refcount(ok_mat.src_frame) == kNumSessions - 1u, "shared refcount decremented to 15");
        CHECK(pool.frame_refcount(ok_mat.dst_frame) == 1u, "new materialized frame refcount == 1");

        // Second call on now-private page must be a zero-copy no-op!
        auto noop_mat = pool.materialize_cow_page(2u, 10u, copy_fn);
        CHECK(noop_mat.ok && !noop_mat.materialized && noop_mat.dst_frame == ok_mat.dst_frame,
              "materialize_cow_page on private page is a no-op");
    }

    // MTP speculative rollback test on slot 3:
    // Currently at 4,130 tokens (65 pages). Speculatively append 128 tokens (2 more private pages -> 67 pages),
    // then reject back to 4,130 tokens, then roll back into the shared prefix (2,048 tokens = 32 pages)!
    {
        auto spec = pool.allocate_slot_pages(3u, 128u);
        CHECK(spec.ok && spec.new_pages == 67u && spec.newly_allocated_frames == 2u,
              "speculative append added 2 pages");
        auto rb1 = pool.rollback_slot(3u, 4130u);
        CHECK(rb1.ok && rb1.freed_physical_frames == 2u && rb1.detached_shared_pages == 0u,
              "MTP rejection freed exactly the 2 speculative physical frames");
        CHECK(pool.slot_tokens(3u) == 4130u && pool.slot_pages(3u) == 65u, "slot 3 rolled back to 4130 tokens");

        auto rb2 = pool.rollback_slot(3u, 2048u); // drops page 64 (private) + pages 32..63 (shared!)
        CHECK(rb2.ok && rb2.freed_physical_frames == 1u && rb2.detached_shared_pages == 32u,
              "rollback across shared prefix freed 1 private frame and detached 32 shared pages");
        CHECK(pool.frame_refcount(pool.slot_page_frame(0u, 40u)) == kNumSessions - 1u,
              "detached shared prefix page refcount decremented cleanly");
        CHECK(pool.audit_invariants_full(&err), "post-rollback invariant audit passes");
    }

    // Free slots 0..14 -> shared prefix pages 0..31 still alive with refcount 1 on slot 15!
    for (uint32_t s = 0u; s < kNumSessions - 1u; ++s) {
        CHECK(pool.free_slot(s).ok, "free slot succeeds");
    }
    CHECK(pool.frame_refcount(pool.slot_page_frame(15u, 0u)) == 1u,
          "last remaining slot holds refcount=1 on shared prefix");
    CHECK(pool.free_slot(15u).ok, "free final slot");

    const auto st_end = pool.stats();
    CHECK(st_end.free_frames == kTotalFrames && st_end.allocated_frames == 0u &&
          st_end.shared_frames == 0u && st_end.total_refcounts == 0ULL,
          "zero leaks after freeing all 16 CoW sessions");
    CHECK(pool.audit_invariants_full(&err), "CoW final invariant audit passes");
}

// ============================================================================
// Test 5: Contiguous High-Frame Tail-Borrowing (`424 MiB` CP4 Workspace)
//         Fast Path + Fragmented Evacuation Path (incl. CoW-Shared High Frames!)
// ============================================================================

void test_tail_borrow_424mib_fast_and_evacuated() {
    constexpr uint64_t kCp4WorkspaceBytes = 424ULL * 1024ULL * 1024ULL; // 444,596,224 B
    constexpr uint32_t kTotalFrames       = 2048u;                      // 2048 * 544 KiB = 1,088 MiB
    constexpr uint32_t kExpectedTailK     = frames_for_bytes(kCp4WorkspaceBytes, kDefaultPageBytes); // 799 frames
    CHECK(kExpectedTailK == 799u, "424 MiB requires exactly 799 x 544 KiB frames");

    // Part A: Fast Path (high frames already idle due to low-first allocation).
    {
        UnifiedKvPoolConfig cfg{};
        cfg.base_va             = 0x80000000ULL;
        cfg.total_frames        = kTotalFrames;
        cfg.page_tokens         = 64u;
        cfg.page_bytes          = kDefaultPageBytes;
        cfg.max_slots           = 16u;
        cfg.max_pages_per_slot  = 512u;
        cfg.tail_borrow_enabled = true;

        UnifiedKvPagePool pool;
        std::string err;
        CHECK(pool.init(cfg, &err), "424 MiB tail-borrow pool init succeeds");

        // Allocate 600 frames across active slots -> all occupy [0..599], leaving [600..2047] free!
        for (uint32_t s = 0u; s < 6u; ++s) {
            CHECK(pool.allocate_slot_pages(s, 100u * 64u).ok, "slot allocated 100 pages");
        }

        TailLease lease{};
        CHECK(pool.borrow_tail_contiguous(kCp4WorkspaceBytes, &lease, {}, &err),
              "424 MiB CP4 fast-path tail borrow succeeds with zero evacuations");
        CHECK(lease.active && lease.lease_id != kInvalidLeaseId, "lease active");
        CHECK(lease.start_frame == kTotalFrames - kExpectedTailK, "borrowed top-most contiguous frames [1249..2047]");
        CHECK(lease.frame_count == kExpectedTailK, "frame_count == 799");
        CHECK(lease.bytes_granted >= kCp4WorkspaceBytes, "bytes_granted >= 424 MiB");
        CHECK(lease.base_va == cfg.base_va + uint64_t(lease.start_frame) * cfg.page_bytes, "base_va exact");
        CHECK(lease.evacuated_frames == 0u, "fast path required 0 evacuations");

        const auto st_bor = pool.stats();
        CHECK(st_bor.allocated_frames == 600u && st_bor.borrowed_frames == 799u &&
              st_bor.free_frames == kTotalFrames - 600u - 799u,
              "exact frame accounting during 424 MiB lease");
        CHECK(pool.audit_invariants_full(&err), "invariant audit during fast-path borrow passes");

        // Return lease -> all 799 frames immediately free again.
        CHECK(pool.return_tail_contiguous(lease, &err), "424 MiB lease returned cleanly");
        CHECK(!lease.active, "lease marked inactive after return");
        CHECK(pool.stats().borrowed_frames == 0u && pool.stats().free_frames == kTotalFrames - 600u,
              "all 799 frames returned to free pool");
        CHECK(pool.audit_invariants_full(&err), "post-return invariant audit passes");
    }

    // Part B: Fragmented Evacuation Path (including CoW-shared frames inside top 799 frames!)
    //         using real simulated HBM bytes + CP4 workspace poison overwrite verification!
    {
        // Scale down per-frame byte buffer (4 KiB/frame) while keeping identical 2048-frame / 799-frame
        // geometry (representing the exact 424 MiB / 544 KiB frame ratio) so we can allocate real HBM
        // bytes and poison-overwrite the entire borrowed workspace to prove zero data corruption!
        constexpr uint64_t kSimFrameBytes = 4096ULL;
        constexpr uint64_t kBorrowBytes   = static_cast<uint64_t>(kExpectedTailK) * kSimFrameBytes;

        UnifiedKvPoolConfig cfg{};
        cfg.base_va             = 0xA0000000ULL;
        cfg.total_frames        = kTotalFrames;
        cfg.page_tokens         = 64u;
        cfg.page_bytes          = kSimFrameBytes;
        cfg.max_slots           = 16u;
        cfg.max_pages_per_slot  = 512u;
        cfg.tail_borrow_enabled = true;

        UnifiedKvPagePool pool;
        std::string err;
        CHECK(pool.init(cfg, &err), "fragmented evacuation pool init succeeds");

        std::vector<uint8_t> sim_hbm(static_cast<size_t>(kTotalFrames) * static_cast<size_t>(kSimFrameBytes), 0u);
        auto hbm_ptr = [&](int32_t f) -> uint8_t* {
            return sim_hbm.data() + static_cast<size_t>(f) * static_cast<size_t>(kSimFrameBytes);
        };

        // Fill slots 0..3 with 300 frames each (frames [0..1199]), then slot 4 with 200 frames
        // (frames [1200..1399], extending 151 frames deep into the top 799 window [1249..2047]!).
        for (uint32_t s = 0u; s < 4u; ++s) {
            CHECK(pool.allocate_slot_pages(s, 300u * 64u).ok, "low slot allocated");
        }
        CHECK(pool.allocate_slot_pages(4u, 200u * 64u).ok, "high slot 4 allocated across [1200..1399]");
        for (uint32_t p = 0u; p < 200u; ++p) {
            const int32_t f = pool.slot_page_frame(4u, p);
            fill_pattern(hbm_ptr(f), kSimFrameBytes, 70000u + p);
        }

        // Share slot 4's pages (including frames [1249..1399] inside the tail window!) via CoW with slots 5, 6, 7!
        for (uint32_t s = 5u; s <= 7u; ++s) {
            CHECK(pool.share_prefix_cow(4u, s, 200u * 64u).ok, "CoW share of high frames succeeds");
        }
        CHECK(pool.frame_refcount(1300) == 4u, "high frame 1300 is CoW-shared by 4 slots");

        // Free low slots 0..2 (frees 900 low frames [0..899]) -> now free_frames = 900 + 648 = 1548 >= 799,
        // while 151 CoW-shared frames [1249..1399] still occupy the top tail window!
        CHECK(pool.free_slot(0u).ok && pool.free_slot(1u).ok && pool.free_slot(2u).ok,
              "freed 900 low frames to create fragmentation");

        // 1) Without relocate_frame_fn -> must fail closed with zero state mutation!
        TailLease bad_lease{};
        CHECK(!pool.borrow_tail_contiguous(kBorrowBytes, &bad_lease, {}, &err),
              "borrow without relocate_frame_fn fails closed when high frames are occupied");
        CHECK(pool.slot_page_frame(4u, 100u) == 1300, "high frame untouched after refused borrow");

        // 2) With a failing relocate_frame_fn (fails on 3rd frame) -> must roll back atomically!
        uint32_t fail_after = 0u;
        auto failing_reloc = [&](int32_t, int32_t, uint64_t, uint64_t, uint64_t) -> bool {
            return (++fail_after) < 3u;
        };
        CHECK(!pool.borrow_tail_contiguous(kBorrowBytes, &bad_lease, failing_reloc, &err),
              "mid-evacuation callback failure rolls back cleanly");
        CHECK(pool.slot_page_frame(4u, 100u) == 1300 && pool.frame_refcount(1300) == 4u,
              "page table and refcounts 100% intact after mid-evacuation rollback");
        CHECK(pool.audit_invariants_full(&err), "invariants intact after mid-evacuation rollback");

        // 3) With real relocate_frame_fn -> evacuates all 151 high CoW frames down to [0..150]!
        auto real_reloc = [&](int32_t src_f, int32_t dst_f, uint64_t src_va, uint64_t dst_va, uint64_t bytes) -> bool {
            if (bytes != kSimFrameBytes || src_va != pool.frame_va(src_f) || dst_va != pool.frame_va(dst_f)) {
                return false;
            }
            std::memcpy(hbm_ptr(dst_f), hbm_ptr(src_f), static_cast<size_t>(bytes));
            return true;
        };

        TailLease lease{};
        CHECK(pool.borrow_tail_contiguous(kBorrowBytes, &lease, real_reloc, &err),
              "fragmented 799-frame tail borrow with CoW evacuation succeeded");
        CHECK(lease.start_frame == 1249u && lease.frame_count == 799u && lease.evacuated_frames == 151u,
              "exact 151 high frames evacuated for [1249..2047] contiguous lease");

        // Overwrite the ENTIRE borrowed [1249..2047] CP4 workspace with 0xCC poison bytes!
        for (uint32_t f = lease.start_frame; f < lease.start_frame + lease.frame_count; ++f) {
            std::memset(hbm_ptr(static_cast<int32_t>(f)), 0xCC, static_cast<size_t>(kSimFrameBytes));
        }

        // Verify ALL 200 pages of slots 4, 5, 6, 7 lie strictly < 1249, share identical frames with refcount=4,
        // and retain 100% bit-identical KV bytes!
        for (uint32_t p = 0u; p < 200u; ++p) {
            const int32_t f4 = pool.slot_page_frame(4u, p);
            CHECK(f4 >= 0 && f4 < 1249, "evacuated frame strictly below borrowed window");
            CHECK(pool.frame_refcount(f4) == 4u, "CoW refcount=4 preserved across evacuation");
            for (uint32_t s = 5u; s <= 7u; ++s) {
                CHECK(pool.slot_page_frame(s, p) == f4, "all CoW owners updated atomically to relocated frame");
            }
            CHECK(verify_pattern(hbm_ptr(f4), kSimFrameBytes, 70000u + p),
                  "evacuated KV frame bytes 100% intact after CP4 workspace poison overwrite");
        }
        CHECK(pool.audit_invariants_full(&err), "post-evacuation invariant audit passes");

        // Also test a second concurrent tail lease (stacking below [1249..2047]) and out-of-order return!
        TailLease lease2{};
        CHECK(pool.borrow_tail_contiguous(100ULL * kSimFrameBytes, &lease2, real_reloc, &err),
              "second concurrent tail lease succeeded");
        CHECK(lease2.start_frame + lease2.frame_count == lease.start_frame,
              "second lease occupies strictly contiguous non-overlapping range directly below first");
        CHECK(pool.stats().active_tail_leases == 2ULL, "2 active tail leases");

        // Out-of-order return: return lease1 first, then lease2.
        CHECK(pool.return_tail_contiguous(lease, &err), "out-of-order return of first lease");
        CHECK(pool.return_tail_contiguous(lease2, &err), "return of second lease");
        CHECK(pool.stats().borrowed_frames == 0u && pool.stats().active_tail_leases == 0ULL,
              "all borrowed frames returned");
        CHECK(pool.audit_invariants_full(&err), "dual-lease invariant audit passes");
    }
}

// ============================================================================
// Test 6: Double-Return, Forged Lease, OOM, Out-of-Bounds & Multithreaded Stress
// ============================================================================

void test_safety_and_multithreaded_stress() {
    UnifiedKvPoolConfig cfg{};
    cfg.base_va             = 0xC0000000ULL;
    cfg.total_frames        = 128u;
    cfg.page_tokens         = 64u;
    cfg.page_bytes          = kDefaultPageBytes;
    cfg.max_slots           = 8u;
    cfg.max_pages_per_slot  = 64u;
    cfg.tail_borrow_enabled = true;

    UnifiedKvPagePool pool;
    std::string err;
    CHECK(pool.init(cfg, &err), "safety pool init succeeds");

    // Out-of-bounds & invalid argument checks.
    CHECK(!pool.allocate_slot_pages(8u, 64u).ok, "OOB slot rejected on allocate");
    CHECK(!pool.free_slot(8u).ok, "OOB slot rejected on free");
    CHECK(!pool.rollback_slot(8u, 0u).ok, "OOB slot rejected on rollback");
    CHECK(!pool.share_prefix_cow(0u, 0u, 0u).ok, "same src/dst slot rejected on share_prefix_cow");
    CHECK(!pool.share_prefix_cow(0u, 8u, 0u).ok, "OOB dst slot rejected on share_prefix_cow");
    CHECK(!pool.materialize_cow_page(0u, 0u).ok, "unallocated page rejected on materialize_cow_page");
    CHECK(!pool.spill_page_to_host(0u, 0u).ok, "unallocated page rejected on spill");
    CHECK(!pool.restore_page_from_host(0u, 0u).ok, "non-spilled page rejected on restore");

    // Share into non-empty dst_slot & rollback past current tokens -> fail closed.
    CHECK(pool.allocate_slot_pages(0u, 128u).ok, "slot 0 allocated 2 pages");
    CHECK(pool.allocate_slot_pages(1u, 64u).ok, "slot 1 allocated 1 page");
    CHECK(!pool.share_prefix_cow(0u, 1u, 64u).ok, "share_prefix_cow into non-empty dst_slot rejected");
    CHECK(!pool.rollback_slot(0u, 256u).ok, "rollback past current tokens rejected");

    // OOM fail-closed on allocate (pool has 125 free frames; requesting 126 pages fails without mutation).
    CHECK(!pool.allocate_slot_pages(2u, 126u * 64u).ok, "OOM allocate fails closed");
    CHECK(pool.slot_tokens(2u) == 0u && pool.stats().free_frames == 125u,
          "zero mutation after OOM allocate");

    // OOM fail-closed on tail borrow (requesting 126 frames when 125 free).
    TailLease oom_lease{};
    CHECK(!pool.borrow_tail_contiguous(126ULL * kDefaultPageBytes, &oom_lease, {}, &err),
          "OOM tail borrow fails closed");
    CHECK(pool.stats().borrowed_frames == 0u, "zero borrowed frames after OOM borrow");

    // Double-return (both direct and via saved copy!) + forged lease checks.
    TailLease lease{};
    CHECK(pool.borrow_tail_contiguous(16ULL * kDefaultPageBytes, &lease, {}, &err), "16-frame tail borrow ok");
    TailLease saved_copy = lease; // Simulate caller accidentally retaining a copy!
    CHECK(pool.return_tail_contiguous(lease, &err), "first return succeeds");
    CHECK(!pool.return_tail_contiguous(lease, &err), "direct double-return fails closed");
    CHECK(!pool.return_tail_contiguous(saved_copy, &err), "stale-copy double-return fails closed");

    TailLease forged{};
    forged.lease_id    = 999999ULL;
    forged.start_frame = 112u;
    forged.frame_count = 16u;
    forged.base_va     = pool.frame_va(112);
    forged.active      = true;
    CHECK(!pool.return_tail_contiguous(forged, &err), "forged lease rejected");

    CHECK(pool.free_slot(0u).ok && pool.free_slot(1u).ok, "cleanup slots");
    CHECK(pool.stats().free_frames == 128u, "all 128 frames free before MT stress");

    // Multithreaded stress: 8 threads operating concurrently on disjoint slots + shared tail borrowing.
    UnifiedKvPoolConfig mt_cfg{};
    mt_cfg.base_va             = 0xE0000000ULL;
    mt_cfg.total_frames        = 512u;
    mt_cfg.page_tokens         = 64u;
    mt_cfg.page_bytes          = kDefaultPageBytes;
    mt_cfg.max_slots           = 16u;
    mt_cfg.max_pages_per_slot  = 64u;
    mt_cfg.tail_borrow_enabled = true;

    UnifiedKvPagePool mt_pool;
    CHECK(mt_pool.init(mt_cfg, &err), "MT pool init succeeds");

    std::atomic<bool> mt_ok{true};
    auto noop_copy = [](int32_t, int32_t, uint64_t, uint64_t, uint64_t) { return true; };

    std::vector<std::thread> workers;
    workers.reserve(8u);
    for (uint32_t t = 0u; t < 8u; ++t) {
        workers.emplace_back([&, t]() {
            const uint32_t primary = t * 2u;
            const uint32_t child   = t * 2u + 1u;
            for (uint32_t iter = 0u; iter < 40u; ++iter) {
                auto a = mt_pool.allocate_slot_pages(primary, 300u, noop_copy);
                if (!a.ok) {
                    mt_ok.store(false);
                    return;
                }
                auto sh = mt_pool.share_prefix_cow(primary, child, 220u);
                if (!sh.ok) {
                    mt_ok.store(false);
                    return;
                }
                auto div = mt_pool.allocate_slot_pages(child, 90u, noop_copy);
                if (!div.ok) {
                    mt_ok.store(false);
                    return;
                }
                if ((iter & 3u) == 0u) {
                    auto sp = mt_pool.spill_page_to_host(primary, 0u);
                    if (sp.ok) {
                        auto rst = mt_pool.restore_page_from_host(primary, 0u);
                        if (!rst.ok) {
                            mt_ok.store(false);
                            return;
                        }
                    }
                }
                if ((iter & 7u) == 0u) {
                    TailLease tl{};
                    if (mt_pool.borrow_tail_contiguous(8ULL * kDefaultPageBytes, &tl, noop_copy)) {
                        if (!mt_pool.return_tail_contiguous(tl)) {
                            mt_ok.store(false);
                            return;
                        }
                    }
                }
                auto rb = mt_pool.rollback_slot(child, 128u);
                if (!rb.ok) {
                    mt_ok.store(false);
                    return;
                }
                if (!mt_pool.free_slot(child).ok || !mt_pool.free_slot(primary).ok) {
                    mt_ok.store(false);
                    return;
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    CHECK(mt_ok.load(), "all 8 concurrent worker threads succeeded without errors");
    const auto st_mt = mt_pool.stats();
    CHECK(st_mt.free_frames == 512u && st_mt.allocated_frames == 0u &&
          st_mt.borrowed_frames == 0u && st_mt.total_refcounts == 0ULL &&
          st_mt.host_slabs.active_slabs == 0ULL,
          "zero HBM or host-slab leaks after 8-thread stress");
    CHECK(mt_pool.audit_invariants_full(&err), "post-stress full invariant audit passes");
}

} // namespace

int main() {
    RUN_TEST(test_env_and_fail_closed);
    RUN_TEST(test_low_first_allocator_and_page_table);
    RUN_TEST(test_mixed_1m_and_23_sessions_hbm_and_host_spill);
    RUN_TEST(test_cow_16_sessions_and_mtp_rollback);
    RUN_TEST(test_tail_borrow_424mib_fast_and_evacuated);
    RUN_TEST(test_safety_and_multithreaded_stress);

    std::printf("\nUnified KV Pool Test Summary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
