// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Banz F1 Engine Contributors.
//
// Cross-rank POSIX SHM AbortCoordinator, SCAL background hang detector
// (`scal_bg_workV2`), and Linux NUMA thread/memory pinning helpers (Win #21).

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ge {

// 4 KiB page-aligned POSIX SHM region for cross-rank fault propagation.
inline constexpr size_t   kAbortShmSizeBytes = 4096u;
inline constexpr uint32_t kAbortShmMagic     = 0x424E5A41u; // "BNZA"
inline constexpr uint32_t kAbortShmVersion   = 1u;
inline constexpr size_t   kAbortMsgCapacity  = 256u;
inline constexpr uint32_t kNoFaultRank       = 0xFFFFFFFFu;

// Standard Intel SCAL return codes (mirrors scal.h ABI without header coupling).
inline constexpr int32_t kScalSuccess       = 0;
inline constexpr int32_t kScalFailure       = -1;
inline constexpr int32_t kScalTimedOut      = -2;
inline constexpr int32_t kScalNotReady      = -6;
inline constexpr int32_t kScalResetRequired = -7;

// Clean-room ABI typedefs matching `scal_bg_workV2` in Intel's libscal.so.
using ScalLogFn = void (*)(int, const char*);
using ScalBgWorkV2Fn = int (*)(void* scal_handle,
                               ScalLogFn log_fn,
                               char* err_msg,
                               int err_msg_size);

// Shared-memory control block placed at offset 0 of the 4 KiB POSIX SHM region.
// All atomics are guaranteed lock-free so peer processes can poll wait-free.
struct alignas(64) AbortShmRegion {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint64_t> abort_epoch;
    std::atomic<uint32_t> fault_rank;
    std::atomic<int32_t>  fault_code;
    std::atomic<uint32_t> writer_lock;
    uint32_t reserved_;
    char fault_msg[kAbortMsgCapacity];
};

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "abort_epoch must be lock-free for cross-process SHM");
static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "fault_rank must be lock-free for cross-process SHM");
static_assert(std::atomic<int32_t>::is_always_lock_free,
              "fault_code must be lock-free for cross-process SHM");
static_assert(sizeof(AbortShmRegion) <= kAbortShmSizeBytes,
              "AbortShmRegion must fit inside a single 4 KiB page");

struct AbortFaultSnapshot {
    uint64_t    abort_epoch = 0u;
    uint32_t    fault_rank  = kNoFaultRank;
    int32_t     fault_code  = 0;
    std::string fault_msg;
};

// Cross-rank abort coordinator backed by a 4 KiB POSIX SHM region (`shm_open` + `mmap`)
// or an in-process region for TP1 / unit tests.
//
// When any rank observes a device hang (`SCAL_RESET_REQUIRED == -7`), timeout, or
// fatal runtime error, `trigger_abort()` atomically bumps `abort_epoch` so peer ranks
// spinning on Fast-AR SHM or SCAL completion groups exit immediately instead of deadlocking.
class AbortCoordinator {
public:
    AbortCoordinator() = default;
    ~AbortCoordinator();

    AbortCoordinator(const AbortCoordinator&) = delete;
    AbortCoordinator& operator=(const AbortCoordinator&) = delete;

    AbortCoordinator(AbortCoordinator&& other) noexcept;
    AbortCoordinator& operator=(AbortCoordinator&& other) noexcept;

    // Attaches to (or creates and resets) a 4 KiB POSIX SHM abort region.
    //   - Creator (`create_and_reset == true`): opens with `O_CREAT | O_EXCL` (unlinks stale
    //     segment on explicit creator reset only), initializes, and release-publishes `magic`.
    //   - Attacher (`create_and_reset == false`): opens strictly with `O_RDWR` and retries up
    //     to `attach_timeout_ms` until `magic` & `version` are release-published. Attachers
    //     NEVER `O_CREAT`, `memset`, or reset an existing region (internal A P1-10).
    // On non-POSIX platforms, falls back cleanly to an in-process region.
    bool init_shm(const std::string& shm_name,
                  bool create_and_reset,
                  uint32_t local_rank = 0u,
                  std::string* err_msg = nullptr,
                  uint32_t attach_timeout_ms = 2000u);

    // Initializes an in-process fallback region (zero /dev/shm footprint; ideal for TP1/tests).
    bool init_in_process(uint32_t local_rank = 0u);

    // Controls whether `close()` / destructor calls `shm_unlink(shm_name)`.
    // Defaults to `create_and_reset` from `init_shm()`.
    void set_unlink_on_destroy(bool unlink_on_destroy) noexcept {
        unlink_on_destroy_ = unlink_on_destroy;
    }

    void close() noexcept;

    bool is_initialized() const noexcept { return region_ != nullptr; }
    bool is_shm_backed() const noexcept { return shm_backed_; }
    uint32_t local_rank() const noexcept { return local_rank_; }
    const std::string& shm_name() const noexcept { return shm_name_; }

    // Wait-free acquire load of current abort epoch.
    uint64_t current_epoch() const noexcept;

    // Wait-free check: returns true if `abort_epoch != expected_epoch`.
    bool is_aborted(uint64_t expected_epoch) const noexcept;

    // Records fault metadata and atomically increments `abort_epoch`, returning the new epoch.
    uint64_t trigger_abort(uint32_t rank, int32_t code, const char* msg) noexcept;

    // Polls `scal_bg_workV2(scal_handle, log_fn, err_buf, sizeof(err_buf))`.
    // If `SCAL_RESET_REQUIRED (-7)` or another fatal/hang SCAL error is returned,
    // immediately trips `trigger_abort()` so peer ranks abort cleanly without deadlocking.
    // Returns the raw SCAL status code (or `kScalSuccess` if handle/fn is null).
    int32_t poll_scal_bg_work(void* scal_handle,
                              ScalBgWorkV2Fn fn_bg_work_v2,
                              ScalLogFn log_fn = nullptr) noexcept;

    // Captures a consistent snapshot of the last recorded fault.
    AbortFaultSnapshot snapshot() const;

private:
    static void reset_region(AbortShmRegion* region) noexcept;

    AbortShmRegion* region_ = nullptr;
    std::unique_ptr<AbortShmRegion> local_storage_;
    std::string shm_name_;
    uint32_t local_rank_ = 0u;
    bool shm_backed_ = false;
    bool unlink_on_destroy_ = false;
};

// Result of a Linux NUMA thread-affinity or memory-binding operation (Win #21).
struct NumaPinResult {
    bool        applied      = false;
    int         numa_node    = -1;
    int         assigned_cpu = -1;
    int         err_no       = 0;
    std::string detail;
};

// Parses a Linux sysfs cpulist string (e.g. "0-31,64-95") into sorted unique CPU IDs.
std::vector<int> parse_linux_cpulist(const std::string& cpulist);

// Reads `/sys/devices/system/node/node<numa_node>/cpulist` on Linux.
std::vector<int> read_numa_node_cpus(int numa_node);

// Pins the calling thread to a deterministic CPU on `numa_node` selected by
// `(rank_offset + role_offset)` via `sched_setaffinity`, allowing distinct roles
// (reducer, poller, bg-work) on the same rank to land on distinct cores.
// Falls back gracefully with `applied = false` on permission or platform restrictions.
NumaPinResult pin_thread_to_numa_node(int numa_node,
                                      uint32_t rank_offset,
                                      uint32_t role_offset = 0u);

// Binds `[ptr, ptr + len)` to `numa_node` via Linux `SYS_mbind` (`MPOL_BIND`).
// IMPORTANT (internal A P1-10): Call BEFORE `hlthunk_host_memory_map()` and BEFORE first page
// touch, because DMA-pinned pages cannot be migrated by `MPOL_MF_MOVE`.
// Falls back gracefully as a no-op with `applied = false` if permissions/seccomp/platform
// restrict `mbind`.
NumaPinResult bind_memory_to_numa_node(void* ptr, size_t len, int numa_node);

} // namespace ge
