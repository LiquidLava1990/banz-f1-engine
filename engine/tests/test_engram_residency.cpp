// Standalone C++20 unit test suite for banz_engram_residency.hpp:
//   1. Env parsing (BANZ_ENGRAM_RESIDENCY, BANZ_ENGRAM_RESERVE_GIB) & Reserve-GiB budget math
//   2. 2 MiB chunked mlock planner + live partial-lock graceful cap (MemAvailable drop & RLIMIT)
//   3. mincore() residency percentage + targeted 2 MiB evicted span auto-rewarm logic
//   4. /proc/<pid>/maps keeper detection (comm truncation, deleted filter, multi-shard, 0s attach)
//   5. Background ResidencyWatchdog start/stop lifecycle & lock-free atomic telemetry snapshots
//
// Usage: test_engram_residency [SCRATCH_DIR]

#include "banz_engram_residency.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace banz::engram;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    TempDirGuard(const TempDirGuard&)            = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

void write_text_file(const std::filesystem::path& p, const std::string& content) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
}

// Deterministic virtual-memory mock backing files in memory with per-page residency bits.
struct MockVmState {
    struct Region {
        std::string          path;
        std::vector<uint8_t> storage;
        std::vector<uint8_t> resident;  // 1 byte per 4 KiB page
    };

    std::mutex                               mu;
    size_t                                   page_size = kDefaultPageBytes;
    std::map<std::string, size_t>            file_sizes;
    std::vector<std::unique_ptr<Region>>     regions;
    std::atomic<uint64_t>                    mem_available_bytes{64ull * kGiB};
    uint64_t                                 mem_drop_per_lock_chunk = kChunkBytes;
    uint64_t                                 external_drop_after_n   = 0ull;
    uint64_t                                 external_drop_bytes     = 0ull;
    int                                      fail_lock_at_call       = -1;  // 1-based call index
    std::atomic<int>                         lock_calls{0};
    std::atomic<int>                         unlock_calls{0};
    std::atomic<int>                         touch_calls{0};
    std::atomic<int>                         advise_hugepage_calls{0};
    std::atomic<int>                         advise_willneed_calls{0};
    std::atomic<int>                         advise_sequential_calls{0};
    std::vector<std::pair<size_t, size_t>>   touched_spans;  // (offset, len)

    Region* find_region_locked(const void* addr, size_t& out_offset) {
        const auto p = reinterpret_cast<uintptr_t>(addr);
        for (auto& r : regions) {
            if (r->storage.empty()) continue;
            const auto base = reinterpret_cast<uintptr_t>(r->storage.data());
            const auto end  = base + r->storage.size();
            if (p >= base && p < end) {
                out_offset = static_cast<size_t>(p - base);
                return r.get();
            }
        }
        return nullptr;
    }

    void evict_pages(size_t region_idx, size_t start_page, size_t count) {
        std::lock_guard<std::mutex> lk(mu);
        if (region_idx >= regions.size()) return;
        auto& res = regions[region_idx]->resident;
        for (size_t i = start_page; i < res.size() && i < start_page + count; ++i) {
            res[i] = 0u;
        }
    }

    SystemOps make_ops() {
        SystemOps ops{};
        ops.page_size = page_size;

        ops.query_mem_available = [this](uint64_t& out_bytes, std::string* /*err*/) -> bool {
            out_bytes = mem_available_bytes.load(std::memory_order_acquire);
            return true;
        };

        ops.map_file = [this](const std::string& path, void*& base, size_t& bytes, int& fd,
                              std::string* err) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            auto                        it = file_sizes.find(path);
            if (it == file_sizes.end()) {
                if (err != nullptr) *err = "mock file not registered: " + path;
                return false;
            }
            auto r     = std::make_unique<Region>();
            r->path    = path;
            r->storage.assign(it->second, 0x5Au);
            const size_t pages = (it->second + page_size - 1u) / page_size;
            r->resident.assign(pages, 1u);
            base  = r->storage.empty() ? nullptr : r->storage.data();
            bytes = it->second;
            fd    = static_cast<int>(regions.size() + 10u);
            regions.push_back(std::move(r));
            return true;
        };

        ops.unmap_file = [](void* /*base*/, size_t /*bytes*/, int /*fd*/) {};

        ops.advise_range = [this](void* /*addr*/, size_t /*len*/, Advice adv, std::string* /*err*/) -> bool {
            if (adv == Advice::Hugepage) advise_hugepage_calls.fetch_add(1, std::memory_order_relaxed);
            if (adv == Advice::WillNeed) advise_willneed_calls.fetch_add(1, std::memory_order_relaxed);
            if (adv == Advice::Sequential) advise_sequential_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        };

        ops.lock_range = [this](const void* addr, size_t len, std::string* err) -> bool {
            const int call_idx = lock_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (fail_lock_at_call > 0 && call_idx == fail_lock_at_call) {
                if (err != nullptr) *err = "mlock failed: Cannot allocate memory (RLIMIT_MEMLOCK)";
                return false;
            }
            std::lock_guard<std::mutex> lk(mu);
            size_t                      off = 0u;
            if (Region* r = find_region_locked(addr, off)) {
                const size_t p0 = off / page_size;
                const size_t p1 = (off + len + page_size - 1u) / page_size;
                for (size_t p = p0; p < p1 && p < r->resident.size(); ++p) r->resident[p] = 1u;
            }
            uint64_t avail = mem_available_bytes.load(std::memory_order_acquire);
            avail          = (avail > mem_drop_per_lock_chunk) ? (avail - mem_drop_per_lock_chunk) : 0ull;
            if (external_drop_after_n > 0ull && static_cast<uint64_t>(call_idx) == external_drop_after_n) {
                avail = (avail > external_drop_bytes) ? (avail - external_drop_bytes) : 0ull;
            }
            mem_available_bytes.store(avail, std::memory_order_release);
            return true;
        };

        ops.unlock_range = [this](const void* /*addr*/, size_t /*len*/) {
            unlock_calls.fetch_add(1, std::memory_order_relaxed);
        };

        ops.query_mincore = [this](const void* addr, size_t len, std::vector<uint8_t>& vec,
                                   std::string* err) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            size_t                      off = 0u;
            Region*                     r   = find_region_locked(addr, off);
            if (r == nullptr) {
                if (err != nullptr) *err = "mock mincore unknown address";
                return false;
            }
            const size_t p0    = off / page_size;
            const size_t pages = (len + page_size - 1u) / page_size;
            vec.assign(pages, 0u);
            for (size_t i = 0u; i < pages && (p0 + i) < r->resident.size(); ++i) {
                vec[i] = r->resident[p0 + i];
            }
            return true;
        };

        ops.touch_range = [this](const void* addr, size_t len, std::string* /*err*/) -> bool {
            touch_calls.fetch_add(1, std::memory_order_acq_rel);
            std::lock_guard<std::mutex> lk(mu);
            size_t                      off = 0u;
            if (Region* r = find_region_locked(addr, off)) {
                touched_spans.emplace_back(off, len);
                const size_t p0 = off / page_size;
                const size_t p1 = (off + len + page_size - 1u) / page_size;
                for (size_t p = p0; p < p1 && p < r->resident.size(); ++p) r->resident[p] = 1u;
            }
            return true;
        };

        return ops;
    }
};

void test_env_and_budget_math() {
    // 1. Default env parsing (unset -> off, reserve=32 GiB).
    {
        std::string     warn;
        const auto      cfg = config_from_env([](const char*) -> const char* { return nullptr; }, &warn);
        check(cfg.mode == ResidencyMode::Off, "default residency mode is off");
        check(cfg.reserve_gib == 32ull, "default reserve_gib is 32");
        check(warn.empty(), "default env emits no warning");
    }

    // 2. Explicit env modes & reserve GiB.
    {
        const auto run_case = [](const char* mode_str, const char* res_str, ResidencyMode exp_mode, uint64_t exp_res) {
            std::string warn;
            const auto  cfg = config_from_env(
                [&](const char* k) -> const char* {
                    if (std::string_view(k) == kEnvResidencyMode) return mode_str;
                    if (std::string_view(k) == kEnvReserveGiB) return res_str;
                    return nullptr;
                },
                &warn);
            check(cfg.mode == exp_mode, std::string("parse mode ") + mode_str);
            check(cfg.reserve_gib == exp_res, std::string("parse reserve ") + res_str);
            check(warn.empty(), std::string("no warn for valid env ") + mode_str);
        };
        run_case("mlock", "48", ResidencyMode::Mlock, 48ull);
        run_case("PREWARM", "16", ResidencyMode::Prewarm, 16ull);
        run_case("  Keeper  ", "64", ResidencyMode::Keeper, 64ull);
        run_case("off", "0", ResidencyMode::Off, 0ull);
    }

    // 3. Invalid env values fail safe to defaults with warning.
    {
        std::string warn;
        const auto  cfg = config_from_env(
            [](const char* k) -> const char* {
                if (std::string_view(k) == kEnvResidencyMode) return "bogus_mode";
                if (std::string_view(k) == kEnvReserveGiB) return "-12";
                return nullptr;
            },
            &warn);
        check(cfg.mode == ResidencyMode::Off, "invalid mode falls back to off");
        check(cfg.reserve_gib == 32ull, "invalid reserve_gib falls back to 32");
        check(!warn.empty(), "invalid env emits diagnostic warning");
    }

    // 4. /proc/meminfo parsing.
    {
        const std::string sample =
            "MemTotal:       1056789120 kB\n"
            "MemFree:        400000000 kB\n"
            "MemAvailable:   67108864 kB\n"
            "Buffers:          123456 kB\n";
        uint64_t avail = 0ull;
        check(parse_mem_available_bytes(sample, avail), "parse realistic /proc/meminfo");
        check(avail == 64ull * kGiB, "MemAvailable 67108864 kB == 64 GiB");

        uint64_t bad = 123ull;
        check(!parse_mem_available_bytes("MemTotal: 1000 kB\nMemFree: 500 kB\n", bad),
              "missing MemAvailable fails closed");
    }

    // 5. Reserve-GiB budget math (never underflows or overflows).
    check(compute_lockable_bytes(64ull * kGiB, 32ull) == 32ull * kGiB, "64 GiB - 32 GiB = 32 GiB");
    check(compute_lockable_bytes(32ull * kGiB, 32ull) == 0ull, "32 GiB - 32 GiB = 0");
    check(compute_lockable_bytes(20ull * kGiB, 32ull) == 0ull, "20 GiB < 32 GiB clamps to 0");
    check(compute_lockable_bytes(100ull * kGiB, UINT64_MAX) == 0ull, "overflow reserve clamps to 0");
}

void test_chunked_lock_planner_and_partial_cap() {
    // 1. Static 2 MiB chunk planner: full lock with tail chunk.
    {
        const uint64_t sz   = 5ull * kMiB + 123ull;
        const LockPlan plan = plan_chunked_mlock(sz, 64ull * kGiB, 32ull, kChunkBytes);
        check(!plan.partial, "5 MiB + 123 B fits completely in 32 GiB budget");
        check(plan.planned_bytes == sz, "planned_bytes equals full file size");
        check(plan.chunks.size() == 3u, "3 chunks (2 MiB, 2 MiB, 1 MiB + 123 B)");
        if (plan.chunks.size() == 3u) {
            check(plan.chunks[0].offset == 0u && plan.chunks[0].length == kChunkBytes, "chunk 0 is 2 MiB");
            check(plan.chunks[1].offset == kChunkBytes && plan.chunks[1].length == kChunkBytes, "chunk 1 is 2 MiB");
            check(plan.chunks[2].offset == 2u * kChunkBytes && plan.chunks[2].length == kMiB + 123u,
                  "chunk 2 is 1 MiB + 123 B tail");
        }
    }

    // 2. Static planner partial-lock graceful cap (refuses to lock past MemAvailable - reserve_gib).
    {
        const uint64_t file_sz   = 10ull * kMiB;  // 5 chunks of 2 MiB
        const uint64_t mem_avail = 32ull * kGiB + 6ull * kMiB + 512ull * kKiB;  // only 3 full 2 MiB chunks lockable
        const LockPlan plan      = plan_chunked_mlock(file_sz, mem_avail, 32ull, kChunkBytes);
        check(plan.partial, "partial flag set when budget < file_bytes");
        check(plan.chunks.size() == 3u, "strictly 3 chunks fit inside 6.5 MiB lockable budget");
        check(plan.planned_bytes == 6ull * kMiB, "planned_bytes == 6 MiB, never exceeds reserve_gib");
    }

    // 3. Zero budget refuses every chunk.
    {
        const LockPlan plan = plan_chunked_mlock(4ull * kMiB, 30ull * kGiB, 32ull, kChunkBytes);
        check(plan.partial && plan.chunks.empty() && plan.planned_bytes == 0ull,
              "MemAvailable < reserve_gib locks 0 bytes");
    }

    // 4. Live dynamic mid-lock MemAvailable drop: checks MemAvailable BEFORE every 2 MiB chunk.
    {
        MockVmState vm;
        const std::string fpath       = "/mock/pack/engram_host_table.bin";
        vm.file_sizes[fpath]          = 10u * static_cast<size_t>(kMiB);  // 5 chunks
        vm.mem_available_bytes.store(32ull * kGiB + 20ull * kMiB);
        vm.mem_drop_per_lock_chunk    = kChunkBytes;
        vm.external_drop_after_n      = 2ull;        // After chunk #2, another process consumes 18 MiB
        vm.external_drop_bytes        = 18ull * kMiB;

        ResidencyConfig cfg{};
        cfg.mode             = ResidencyMode::Mlock;
        cfg.reserve_gib      = 32ull;
        cfg.force_local_lock = true;

        HostTableResidency res(cfg, vm.make_ops());
        std::string        err;
        check(res.open_file(fpath, &err), "open mock file for dynamic cap test");

        AttachReport rep{};
        check(res.apply_policy(rep, &err), "apply_policy succeeds gracefully on mid-lock cap");
        check(rep.budget_capped, "budget_capped is true after mid-lock MemAvailable drop");
        check(rep.locked_bytes == 4ull * kMiB, "stopped strictly after 2 chunks (4 MiB) before breaching reserve_gib");
        check(vm.lock_calls.load() == 2, "exactly 2 mlock() calls issued");
        check(vm.advise_hugepage_calls.load() >= 1, "MADV_HUGEPAGE issued");
        check(vm.advise_willneed_calls.load() >= 1, "MADV_WILLNEED issued");

        res.close();
        check(vm.unlock_calls.load() == 2, "close() cleanly unlocks both locked chunks");
    }

    // 5. Graceful cap on mlock() RLIMIT_MEMLOCK / ENOMEM failure mid-file.
    {
        MockVmState vm;
        const std::string fpath  = "/mock/pack/engram_host_table.bin";
        vm.file_sizes[fpath]     = 8u * static_cast<size_t>(kMiB);  // 4 chunks
        vm.mem_available_bytes.store(64ull * kGiB);
        vm.fail_lock_at_call     = 3;  // 3rd chunk fails mlock()

        ResidencyConfig cfg{};
        cfg.mode             = ResidencyMode::Mlock;
        cfg.reserve_gib      = 32ull;
        cfg.force_local_lock = true;

        HostTableResidency res(cfg, vm.make_ops());
        std::string        err;
        check(res.open_file(fpath, &err), "open mock file for RLIMIT cap test");
        AttachReport rep{};
        check(res.apply_policy(rep, &err), "RLIMIT mlock failure caps gracefully without fatal error");
        check(rep.budget_capped, "budget_capped set on RLIMIT failure");
        check(rep.locked_bytes == 4ull * kMiB, "retains first 2 locked chunks (4 MiB)");
        check(rep.note.find("RLIMIT_MEMLOCK") != std::string::npos, "diagnostic note captures mlock error");
    }
}

void test_mincore_and_auto_rewarm() {
    MockVmState       vm;
    const std::string fpath = "/mock/pack/engram_host_table.bin";
    vm.file_sizes[fpath]    = 8u * static_cast<size_t>(kMiB);  // 4 x 2 MiB chunks = 2048 x 4 KiB pages

    ResidencyConfig cfg{};
    cfg.mode = ResidencyMode::Off;

    HostTableResidency res(cfg, vm.make_ops());
    std::string        err;
    check(res.open_file(fpath, &err), "open mock file for mincore test");

    // All resident initially.
    MincoreAudit a0{};
    check(res.audit_mincore(a0, &err), "initial audit_mincore succeeds");
    check(a0.total_pages == 2048ull, "8 MiB / 4 KiB == 2048 pages");
    check(a0.resident_pages == 2048ull, "all 2048 pages initially resident");
    check(std::fabs(a0.resident_pct - 100.0) < 1e-6, "initial residency == 100.0%");
    check(a0.evicted_chunks.empty(), "no evicted chunks initially");

    // Evict 512 pages in chunk 1 (offset 2 MiB) and 100 pages in chunk 3 (offset 6 MiB).
    vm.evict_pages(0u, 512u, 512u);   // entire chunk 1
    vm.evict_pages(0u, 1536u, 100u);  // first 100 pages of chunk 3

    MincoreAudit a1{};
    check(res.audit_mincore(a1, &err), "post-eviction audit_mincore succeeds");
    check(a1.resident_pages == 1436ull, "2048 - 612 == 1436 resident pages");
    const double expected_pct = 100.0 * 1436.0 / 2048.0;
    check(std::fabs(a1.resident_pct - expected_pct) < 1e-4, "exact resident_pct matches 1436/2048");
    check(a1.evicted_chunks.size() == 2u, "identifies exactly 2 evicted 2 MiB chunks");
    if (a1.evicted_chunks.size() == 2u) {
        check(a1.evicted_chunks[0].offset == 2u * kMiB && a1.evicted_chunks[0].length == kChunkBytes,
              "evicted chunk 0 is offset 2 MiB");
        check(a1.evicted_chunks[1].offset == 6u * kMiB && a1.evicted_chunks[1].length == kChunkBytes,
              "evicted chunk 1 is offset 6 MiB");
    }

    // Targeted sequential rewarm touches ONLY the 2 evicted chunks.
    const uint64_t rewarmed = res.rewarm_evicted(a1, &err);
    check(rewarmed == 2ull, "rewarm_evicted rewarms exactly 2 spans");
    check(vm.touch_calls.load() == 2, "touch_range called strictly twice (never whole file)");
    check(vm.advise_sequential_calls.load() >= 2, "MADV_SEQUENTIAL issued for rewarm");

    MincoreAudit a2{};
    check(res.audit_mincore(a2, &err), "post-rewarm audit_mincore succeeds");
    check(a2.resident_pages == 2048ull && a2.evicted_chunks.empty(), "post-rewarm restored to 100.0% residency");
}

void test_proc_keeper_detection_and_zero_sec_attach(const std::filesystem::path& scratch_root) {
    TempDirGuard guard(scratch_root / "proc_keeper_case");
    const auto   proc_dir = guard.dir / "proc";

    const std::string shard0 = "/mnt/data/dsv41/engram_host_table.bin";
    const std::string shard1 = "/mnt/data/dsv41/engram_hash_tables.bin";

    // PID 1001: unrelated python3 process mapping shard0 -> must NOT match.
    write_text_file(proc_dir / "1001" / "comm", "python3\n");
    write_text_file(proc_dir / "1001" / "maps",
                    "7f0000000000-7f0500000000 r--s 00000000 103:01 12345 /mnt/data/dsv41/engram_host_table.bin\n");

    // PID 2002: keeper holding a (deleted) mapping -> must NOT match.
    write_text_file(proc_dir / "2002" / "comm", "banz_engram_kee\n");
    write_text_file(proc_dir / "2002" / "maps",
                    "7f0000000000-7f0500000000 r--s 00000000 103:01 12345 "
                    "/mnt/data/dsv41/engram_host_table.bin (deleted)\n");

    // PID 3003: keeper with Linux 15-char truncated comm ("banz_engram_kee") holding shard0 only.
    write_text_file(proc_dir / "3003" / "comm", "banz_engram_kee\n");
    write_text_file(proc_dir / "3003" / "maps",
                    "55a000000000-55a000010000 r-xp 00000000 103:01 111 /usr/local/bin/banz_engram_keeper\n"
                    "7f1000000000-7f1500000000 r--s 00000000 103:01 222 /mnt/data/dsv41/engram_host_table.bin\n"
                    "7fff00000000-7fff00021000 rw-p 00000000 00:00 0 [stack]\n");

    // PID 4004: keeper holding BOTH shard0 and shard1.
    write_text_file(proc_dir / "4004" / "comm", "banz_engram_keeper\n");
    write_text_file(proc_dir / "4004" / "maps",
                    "7f2000000000-7f2500000000 r--s 00000000 103:01 222 /mnt/data/dsv41/engram_host_table.bin\n"
                    "7f2500000000-7f2501000000 r--s 00000000 103:01 223 /mnt/data/dsv41/engram_hash_tables.bin\n");

    // Single-file detection matches lowest valid keeper PID (3003, testing 15-char comm truncation!).
    {
        const KeeperMatch km = detect_running_keeper(shard0, proc_dir.string(), kKeeperProcessName, /*self_pid=*/9999);
        check(km.found, "detects running keeper via 15-char truncated comm");
        check(km.pid == 3003, "matched PID 3003 (ignoring python3 1001 and deleted 2002)");
        check(km.matched_path == shard0, "matched exact engram table path");
    }

    // Self-PID exclusion skips 3003 and finds 4004.
    {
        const KeeperMatch km = detect_running_keeper(shard0, proc_dir.string(), kKeeperProcessName, /*self_pid=*/3003);
        check(km.found && km.pid == 4004, "self_pid exclusion skips 3003 and matches 4004");
    }

    // Multi-shard detection requires ALL target shards -> skips 3003 and matches 4004!
    {
        const KeeperMatch km = detect_running_keeper(std::vector<std::string>{shard0, shard1}, proc_dir.string(),
                                                     kKeeperProcessName, /*self_pid=*/9999);
        check(km.found && km.pid == 4004, "multi-shard detection requires all shards (matches 4004)");
    }

    // Missing file returns found=false.
    {
        const KeeperMatch km = detect_running_keeper("/mnt/data/other/engram_host_table.bin", proc_dir.string(),
                                                     kKeeperProcessName, /*self_pid=*/9999);
        check(!km.found, "returns found=false when no keeper maps the requested path");
    }

    // Worker 0-second warm attach integration: skips mlock() and touch_range() completely!
    {
        MockVmState vm;
        vm.file_sizes[shard0] = 4u * static_cast<size_t>(kMiB);

        ResidencyConfig cfg{};
        cfg.mode      = ResidencyMode::Keeper;
        cfg.proc_root = proc_dir.string();

        HostTableResidency worker(cfg, vm.make_ops());
        std::string        err;
        check(worker.open_file(shard0, &err), "worker opens engram shard");
        AttachReport rep{};
        check(worker.apply_policy(rep, &err), "worker apply_policy in keeper mode succeeds");
        check(rep.keeper_attached && rep.keeper_pid == 3003, "worker attaches to running keeper pid=3003");
        check(vm.lock_calls.load() == 0, "worker skips redundant mlock() when keeper attached");
        check(vm.touch_calls.load() == 0, "worker skips redundant prewarm touch when keeper attached");
    }

    // Worker fallback when keeper is NOT running: falls back cleanly to prewarm.
    {
        MockVmState       vm;
        const std::string unkept = "/mnt/data/cold/engram_host_table.bin";
        vm.file_sizes[unkept]    = 4u * static_cast<size_t>(kMiB);

        ResidencyConfig cfg{};
        cfg.mode      = ResidencyMode::Keeper;
        cfg.proc_root = proc_dir.string();

        HostTableResidency worker(cfg, vm.make_ops());
        std::string        err;
        check(worker.open_file(unkept, &err), "worker opens unkept shard");
        AttachReport rep{};
        check(worker.apply_policy(rep, &err), "worker falls back cleanly when keeper absent");
        check(!rep.keeper_attached, "keeper_attached is false when no keeper holds file");
        check(rep.effective_mode == ResidencyMode::Prewarm, "falls back to Prewarm mode");
        check(rep.prewarmed_bytes == 4ull * kMiB, "prewarmed full 4 MiB shard");
        check(vm.touch_calls.load() == 2, "prewarm touched both 2 MiB chunks");
    }

    // Directory discovery prefers engram*.bin files and sorts deterministically.
    {
        const auto engram_dir = guard.dir / "engram_pack";
        write_text_file(engram_dir / "engram_host_table.bin", "abcd");
        write_text_file(engram_dir / "engram_hash_tables.bin", "efgh");
        write_text_file(engram_dir / "README.txt", "ignore me");
        write_text_file(engram_dir / "unrelated.bin", "ignore when engram*.bin present");

        std::vector<std::string> discovered;
        std::string              err;
        check(discover_engram_files(engram_dir.string(), discovered, &err), "discover_engram_files succeeds");
        check(discovered.size() == 2u, "discovers strictly the 2 engram*.bin files");
    }
}

void test_watchdog_lifecycle_and_telemetry() {
    MockVmState       vm;
    const std::string fpath = "/mock/pack/engram_host_table.bin";
    vm.file_sizes[fpath]    = 6u * static_cast<size_t>(kMiB);  // 3 x 2 MiB chunks = 1536 pages

    ResidencyConfig cfg{};
    cfg.mode             = ResidencyMode::Mlock;
    cfg.reserve_gib      = 32ull;
    cfg.force_local_lock = true;

    HostTableResidency res(cfg, vm.make_ops());
    std::string        err;
    check(res.open_file(fpath, &err), "open mock file for watchdog test");
    AttachReport rep{};
    check(res.apply_policy(rep, &err), "lock mock file before starting watchdog");

    ResidencyWatchdog wd(res, /*keeper_attached=*/true);
    check(wd.start(std::chrono::milliseconds(15)), "watchdog starts cleanly");
    check(wd.running(), "watchdog reports running=true");
    check(!wd.start(std::chrono::milliseconds(15)), "double start rejected cleanly");

    // Wait for initial audit cycle.
    const auto wait_until = [](auto pred, int max_ms) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pred()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return pred();
    };

    check(wait_until([&]() { return wd.snapshot().audit_cycles >= 1ull; }, 1500),
          "watchdog executes initial audit cycle");

    // Evict pages in chunk 0 and chunk 2 while watchdog is running.
    vm.evict_pages(0u, 10u, 32u);    // inside chunk 0
    vm.evict_pages(0u, 1100u, 16u);  // inside chunk 2

    check(wait_until([&]() { return wd.snapshot().rewarm_events >= 1ull; }, 2000),
          "watchdog detects eviction and triggers auto-rewarm");

    const ResidencyTelemetry snap = wd.snapshot();
    check(snap.total_bytes == 6ull * kMiB, "telemetry total_bytes == 6 MiB");
    check(snap.locked_bytes == 6ull * kMiB, "telemetry locked_bytes == 6 MiB");
    check(snap.resident_bytes == 6ull * kMiB, "telemetry resident_bytes restored to 6 MiB");
    check(std::fabs(snap.resident_pct() - 100.0) < 1e-6, "telemetry resident_pct == 100.0%");
    check(snap.rewarm_events >= 1ull, "telemetry records rewarm_events >= 1");
    check(snap.rewarmed_chunks >= 2ull, "telemetry records rewarmed_chunks >= 2");
    check(snap.keeper_attached, "telemetry exposes keeper_attached=true");

    const std::string json = snap.format_json();
    check(json.find("\"resident_bytes\":6291456") != std::string::npos, "JSON exposes resident_bytes");
    check(json.find("\"keeper_attached\":true") != std::string::npos, "JSON exposes keeper_attached");

    const std::string prom = snap.format_prometheus();
    check(prom.find("banz_engram_resident_bytes 6291456") != std::string::npos, "Prometheus exposes resident_bytes");
    check(prom.find("banz_engram_rewarm_events_total ") != std::string::npos, "Prometheus exposes rewarm_events_total");

    const auto t0 = std::chrono::steady_clock::now();
    wd.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    check(!wd.running(), "watchdog reports running=false after stop()");
    check(stop_ms < 500, "watchdog stops promptly via condition_variable (<500 ms)");
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path scratch_root;
    if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
        scratch_root = std::filesystem::path(argv[1]);
    } else if (const char* env_scratch = std::getenv("BANZ_TEST_SCRATCH_DIR");
               env_scratch != nullptr && env_scratch[0] != '\0') {
        scratch_root = std::filesystem::path(env_scratch);
    } else {
        scratch_root = std::filesystem::current_path() / "banz_engram_residency_scratch";
    }

    test_env_and_budget_math();
    test_chunked_lock_planner_and_partial_cap();
    test_mincore_and_auto_rewarm();
    test_proc_keeper_detection_and_zero_sec_attach(scratch_root);
    test_watchdog_lifecycle_and_telemetry();

    std::printf("[INFO] test_engram_residency: %d/%d checks passed\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
