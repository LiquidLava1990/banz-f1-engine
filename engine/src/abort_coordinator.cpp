// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Banz F1 Engine Contributors.
//
// Cross-rank POSIX SHM AbortCoordinator, SCAL background hang detector
// (`scal_bg_workV2`), and Linux NUMA thread/memory pinning helpers (Win #21).

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "banz/abort_coordinator.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <thread>

#if defined(__unix__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace ge {

namespace {

inline constexpr unsigned long kMpolBind   = 2UL; // Linux MPOL_BIND
inline constexpr unsigned long kMpolMfMove = 2UL; // Linux MPOL_MF_MOVE (migrate already-faulted pages)
inline constexpr uint32_t      kWriterLockMaxSpins = 100000u;

// Bounded spinlock so a peer rank killed with SIGKILL while holding writer_lock
// never deadlocks cross-rank abort propagation or fault snapshots.
bool try_acquire_writer_lock(std::atomic<uint32_t>& lock) noexcept {
    for (uint32_t i = 0u; i < kWriterLockMaxSpins; ++i) {
        if (lock.exchange(1u, std::memory_order_acquire) == 0u) {
            return true;
        }
        std::this_thread::yield();
    }
    return false;
}

void release_writer_lock(std::atomic<uint32_t>& lock) noexcept {
    lock.store(0u, std::memory_order_release);
}

size_t bounded_strlen(const char* src, size_t max_len) noexcept {
    if (!src) {
        return 0u;
    }
    const void* nul = std::memchr(src, '\0', max_len);
    if (!nul) {
        return max_len;
    }
    return static_cast<size_t>(static_cast<const char*>(nul) - src);
}

void copy_fault_message(char (&dst)[kAbortMsgCapacity], const char* src) noexcept {
    if (!src) {
        dst[0] = '\0';
        return;
    }
    const size_t n = bounded_strlen(src, kAbortMsgCapacity - 1u);
    if (n > 0u) {
        std::memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

bool is_fatal_scal_status(int32_t rc) noexcept {
    // SCAL_SUCCESS (0) and transient SCAL_NOT_READY (-6) are non-fatal.
    // SCAL_RESET_REQUIRED (-7), SCAL_TIMED_OUT (-2), SCAL_FAILURE (-1), etc. are fatal.
    return rc != kScalSuccess && rc != kScalNotReady;
}

const char* default_scal_error_text(int32_t rc) noexcept {
    switch (rc) {
        case kScalResetRequired:
            return "SCAL_RESET_REQUIRED (-7): Gaudi 2 device reset or hang detected";
        case kScalTimedOut:
            return "SCAL_TIMED_OUT (-2): SCAL background work timed out";
        case kScalFailure:
            return "SCAL_FAILURE (-1): SCAL background work failed";
        default:
            return "SCAL fatal error detected in scal_bg_workV2";
    }
}

} // namespace

AbortCoordinator::~AbortCoordinator() {
    close();
}

AbortCoordinator::AbortCoordinator(AbortCoordinator&& other) noexcept
    : region_(other.region_),
      local_storage_(std::move(other.local_storage_)),
      shm_name_(std::move(other.shm_name_)),
      local_rank_(other.local_rank_),
      shm_backed_(other.shm_backed_),
      unlink_on_destroy_(other.unlink_on_destroy_) {
    other.region_ = nullptr;
    other.shm_backed_ = false;
    other.unlink_on_destroy_ = false;
}

AbortCoordinator& AbortCoordinator::operator=(AbortCoordinator&& other) noexcept {
    if (this != &other) {
        close();
        region_ = other.region_;
        local_storage_ = std::move(other.local_storage_);
        shm_name_ = std::move(other.shm_name_);
        local_rank_ = other.local_rank_;
        shm_backed_ = other.shm_backed_;
        unlink_on_destroy_ = other.unlink_on_destroy_;
        other.region_ = nullptr;
        other.shm_backed_ = false;
        other.unlink_on_destroy_ = false;
    }
    return *this;
}

void AbortCoordinator::reset_region(AbortShmRegion* region) noexcept {
    if (!region) {
        return;
    }
    region->version = kAbortShmVersion;
    region->abort_epoch.store(0u, std::memory_order_relaxed);
    region->fault_rank.store(kNoFaultRank, std::memory_order_relaxed);
    region->fault_code.store(0, std::memory_order_relaxed);
    region->writer_lock.store(0u, std::memory_order_relaxed);
    region->reserved_ = 0u;
    std::memset(region->fault_msg, 0, sizeof(region->fault_msg));
    // Publish magic LAST with release semantics so attaching peers never observe
    // valid magic over partially initialized fields.
    std::atomic_ref<uint32_t>(region->magic).store(kAbortShmMagic, std::memory_order_release);
}

bool AbortCoordinator::init_in_process(uint32_t local_rank) {
    close();
    local_storage_ = std::make_unique<AbortShmRegion>();
    region_ = local_storage_.get();
    reset_region(region_);
    local_rank_ = local_rank;
    shm_backed_ = false;
    unlink_on_destroy_ = false;
    shm_name_.clear();
    return true;
}

bool AbortCoordinator::init_shm(const std::string& shm_name,
                                bool create_and_reset,
                                uint32_t local_rank,
                                std::string* err_msg,
                                uint32_t attach_timeout_ms) {
    close();

    if (shm_name.empty()) {
        return init_in_process(local_rank);
    }

#if defined(__unix__) || defined(__linux__)
    std::string normalized = (shm_name.front() == '/') ? shm_name : ("/" + shm_name);
    int fd = -1;

    if (create_and_reset) {
        // Creator path (internal A P1-10): open strictly with O_CREAT | O_EXCL.
        // Only unlink a stale segment on explicit creator reset (`create_and_reset == true`).
        fd = ::shm_open(normalized.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0 && errno == EEXIST) {
            (void)::shm_unlink(normalized.c_str());
            fd = ::shm_open(normalized.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        }
        if (fd < 0) {
            if (err_msg) {
                *err_msg = "shm_open(creator, " + normalized + ") failed: " + std::strerror(errno);
            }
            return false;
        }
        if (::ftruncate(fd, static_cast<off_t>(kAbortShmSizeBytes)) != 0) {
            const int saved = errno;
            ::close(fd);
            (void)::shm_unlink(normalized.c_str());
            if (err_msg) {
                *err_msg = "ftruncate(" + normalized + ") failed: " + std::strerror(saved);
            }
            return false;
        }
    } else {
        // Attacher path (internal A P1-10): NEVER pass O_CREAT, NEVER ftruncate, NEVER reset!
        // Retry O_RDWR briefly until rank 0 creates and sizes the segment.
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(attach_timeout_ms);
        for (;;) {
            fd = ::shm_open(normalized.c_str(), O_RDWR, 0600);
            if (fd >= 0) {
                struct stat st {};
                if (::fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= kAbortShmSizeBytes) {
                    break;
                }
                ::close(fd);
                fd = -1;
            } else if (errno != ENOENT) {
                if (err_msg) {
                    *err_msg = "shm_open(attach, " + normalized + ") failed: " + std::strerror(errno);
                }
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                if (err_msg) {
                    *err_msg = "shm_open(attach, " + normalized + ") timed out waiting for creator";
                }
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    void* mapped = ::mmap(nullptr,
                          kAbortShmSizeBytes,
                          PROT_READ | PROT_WRITE,
                          MAP_SHARED,
                          fd,
                          0);
    const int mmap_err = errno;
    ::close(fd);

    if (mapped == MAP_FAILED) {
        if (create_and_reset) {
            (void)::shm_unlink(normalized.c_str());
        }
        if (err_msg) {
            *err_msg = "mmap(" + normalized + ") failed: " + std::strerror(mmap_err);
        }
        return false;
    }

    if (create_and_reset) {
        std::memset(mapped, 0, kAbortShmSizeBytes);
        region_ = new (mapped) AbortShmRegion();
        reset_region(region_);
    } else {
        auto* candidate = reinterpret_cast<AbortShmRegion*>(mapped);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(attach_timeout_ms);
        bool ready = false;
        for (;;) {
            const uint32_t seen_magic =
                std::atomic_ref<uint32_t>(candidate->magic).load(std::memory_order_acquire);
            if (seen_magic == kAbortShmMagic) {
                if (candidate->version != kAbortShmVersion) {
                    ::munmap(mapped, kAbortShmSizeBytes);
                    if (err_msg) {
                        *err_msg = "SHM abort region version mismatch: got " +
                                   std::to_string(candidate->version) + ", expected " +
                                   std::to_string(kAbortShmVersion);
                    }
                    return false;
                }
                ready = true;
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!ready) {
            ::munmap(mapped, kAbortShmSizeBytes);
            if (err_msg) {
                *err_msg = "Timed out waiting for creator to publish magic in " + normalized;
            }
            return false;
        }
        region_ = candidate;
    }

    shm_name_ = std::move(normalized);
    local_rank_ = local_rank;
    shm_backed_ = true;
    unlink_on_destroy_ = create_and_reset;
    return true;
#else
    (void)create_and_reset;
    (void)err_msg;
    (void)attach_timeout_ms;
    shm_name_ = shm_name;
    return init_in_process(local_rank);
#endif
}

void AbortCoordinator::close() noexcept {
    if (shm_backed_ && region_ != nullptr) {
#if defined(__unix__) || defined(__linux__)
        ::munmap(static_cast<void*>(region_), kAbortShmSizeBytes);
        if (unlink_on_destroy_ && !shm_name_.empty()) {
            ::shm_unlink(shm_name_.c_str());
        }
#endif
    }
    region_ = nullptr;
    local_storage_.reset();
    shm_name_.clear();
    shm_backed_ = false;
    unlink_on_destroy_ = false;
}

uint64_t AbortCoordinator::current_epoch() const noexcept {
    if (!region_) {
        return 0u;
    }
    return region_->abort_epoch.load(std::memory_order_acquire);
}

bool AbortCoordinator::is_aborted(uint64_t expected_epoch) const noexcept {
    if (!region_) {
        return false;
    }
    return region_->abort_epoch.load(std::memory_order_acquire) != expected_epoch;
}

uint64_t AbortCoordinator::trigger_abort(uint32_t rank,
                                         int32_t code,
                                         const char* msg) noexcept {
    if (!region_) {
        return 0u;
    }
    const bool locked = try_acquire_writer_lock(region_->writer_lock);
    region_->fault_rank.store(rank, std::memory_order_relaxed);
    region_->fault_code.store(code, std::memory_order_relaxed);
    copy_fault_message(region_->fault_msg, msg);
    const uint64_t next_epoch =
        region_->abort_epoch.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    if (locked) {
        release_writer_lock(region_->writer_lock);
    }
    return next_epoch;
}

int32_t AbortCoordinator::poll_scal_bg_work(void* scal_handle,
                                            ScalBgWorkV2Fn fn_bg_work_v2,
                                            ScalLogFn log_fn) noexcept {
    if (!scal_handle || !fn_bg_work_v2) {
        return kScalSuccess;
    }
    char err_buf[kAbortMsgCapacity];
    std::memset(err_buf, 0, sizeof(err_buf));

    const int32_t rc = static_cast<int32_t>(
        fn_bg_work_v2(scal_handle, log_fn, err_buf, static_cast<int>(sizeof(err_buf))));

    if (is_fatal_scal_status(rc)) {
        err_buf[kAbortMsgCapacity - 1u] = '\0';
        const char* msg = (err_buf[0] != '\0') ? err_buf : default_scal_error_text(rc);
        trigger_abort(local_rank_, rc, msg);
    }
    return rc;
}

AbortFaultSnapshot AbortCoordinator::snapshot() const {
    AbortFaultSnapshot snap;
    if (!region_) {
        return snap;
    }
    const bool locked = try_acquire_writer_lock(region_->writer_lock);
    snap.abort_epoch = region_->abort_epoch.load(std::memory_order_acquire);
    snap.fault_rank  = region_->fault_rank.load(std::memory_order_relaxed);
    snap.fault_code  = region_->fault_code.load(std::memory_order_relaxed);
    const size_t n   = bounded_strlen(region_->fault_msg, kAbortMsgCapacity - 1u);
    snap.fault_msg.assign(region_->fault_msg, n);
    if (locked) {
        release_writer_lock(region_->writer_lock);
    }
    return snap;
}

// ---------------------------------------------------------------------------
// Win #21: Linux NUMA CPU & Memory Pinning Helpers
// ---------------------------------------------------------------------------

std::vector<int> parse_linux_cpulist(const std::string& cpulist) {
    std::vector<int> cpus;
    size_t pos = 0;
    while (pos < cpulist.size()) {
        while (pos < cpulist.size() &&
               (cpulist[pos] == ',' || cpulist[pos] == ' ' ||
                cpulist[pos] == '\n' || cpulist[pos] == '\r' || cpulist[pos] == '\t')) {
            ++pos;
        }
        if (pos >= cpulist.size()) {
            break;
        }
        size_t end = cpulist.find(',', pos);
        if (end == std::string::npos) {
            end = cpulist.size();
        }
        std::string token = cpulist.substr(pos, end - pos);
        pos = end + 1u;

        // Trim trailing whitespace from token.
        while (!token.empty() &&
               (token.back() == ' ' || token.back() == '\n' ||
                token.back() == '\r' || token.back() == '\t')) {
            token.pop_back();
        }
        if (token.empty()) {
            continue;
        }

        const size_t dash = token.find('-');
        if (dash == std::string::npos) {
            char* parse_end = nullptr;
            const long val = std::strtol(token.c_str(), &parse_end, 10);
            if (parse_end != token.c_str() && *parse_end == '\0' && val >= 0 && val < 4096) {
                cpus.push_back(static_cast<int>(val));
            }
        } else {
            const std::string lo_str = token.substr(0, dash);
            const std::string hi_str = token.substr(dash + 1u);
            char* lo_end = nullptr;
            char* hi_end = nullptr;
            const long lo = std::strtol(lo_str.c_str(), &lo_end, 10);
            const long hi = std::strtol(hi_str.c_str(), &hi_end, 10);
            if (lo_end != lo_str.c_str() && *lo_end == '\0' &&
                hi_end != hi_str.c_str() && *hi_end == '\0' &&
                lo >= 0 && hi >= lo && hi < 4096) {
                for (long c = lo; c <= hi; ++c) {
                    cpus.push_back(static_cast<int>(c));
                }
            }
        }
    }

    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return cpus;
}

std::vector<int> read_numa_node_cpus(int numa_node) {
    if (numa_node < 0) {
        return {};
    }
#if defined(__linux__)
    const std::string path =
        "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream in(path);
    if (!in.is_open()) {
        return {};
    }
    std::string line;
    std::getline(in, line);
    return parse_linux_cpulist(line);
#else
    return {};
#endif
}

NumaPinResult pin_thread_to_numa_node(int numa_node, uint32_t rank_offset, uint32_t role_offset) {
    NumaPinResult res;
    res.numa_node = numa_node;
    if (numa_node < 0) {
        res.detail = "invalid negative numa_node";
        return res;
    }

#if defined(__linux__)
    const uint32_t slot_offset = rank_offset + role_offset;
    std::vector<int> cpus = read_numa_node_cpus(numa_node);
    if (cpus.empty()) {
        // Fallback: query online processors if sysfs NUMA topology is unavailable.
        const long nproc = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (nproc <= 0) {
            res.detail = "no online CPUs discovered for NUMA pinning";
            return res;
        }
        const int fallback_cpu = static_cast<int>(slot_offset % static_cast<uint32_t>(nproc));
        cpus.push_back(fallback_cpu);
    }

    const int target_cpu = cpus[slot_offset % cpus.size()];
    if (target_cpu < 0 || target_cpu >= CPU_SETSIZE) {
        res.detail = "target CPU index exceeds CPU_SETSIZE";
        return res;
    }

    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(target_cpu, &mask);

    if (::sched_setaffinity(0, sizeof(cpu_set_t), &mask) != 0) {
        res.err_no = errno;
        res.assigned_cpu = target_cpu;
        res.detail = std::string("sched_setaffinity failed (non-fatal fallback): ") +
                     std::strerror(res.err_no);
        return res;
    }

    res.applied = true;
    res.assigned_cpu = target_cpu;
    res.detail = "pinned calling thread to CPU " + std::to_string(target_cpu) +
                 " on NUMA node " + std::to_string(numa_node);
    return res;
#else
    (void)rank_offset;
    (void)role_offset;
    res.detail = "NUMA thread pinning is a no-op on non-Linux platforms";
    return res;
#endif
}

NumaPinResult bind_memory_to_numa_node(void* ptr, size_t len, int numa_node) {
    NumaPinResult res;
    res.numa_node = numa_node;
    if (!ptr || len == 0u) {
        res.detail = "null or zero-length memory buffer";
        return res;
    }
    if (numa_node < 0 || numa_node >= 64) {
        res.detail = "numa_node out of supported range [0, 63]";
        return res;
    }

#if defined(__linux__) && defined(SYS_mbind)
    const long page_sz_raw = ::sysconf(_SC_PAGESIZE);
    const size_t page_sz = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 4096u;
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned_addr = raw_addr & ~(page_sz - 1u);
    const size_t offset = static_cast<size_t>(raw_addr - aligned_addr);
    const size_t aligned_len = ((len + offset + page_sz - 1u) / page_sz) * page_sz;

    unsigned long nodemask = (1UL << static_cast<unsigned>(numa_node));
    // Linux mbind checks `maxnode - 1` bits of nodemask.
    const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2UL;

    const long rc = ::syscall(SYS_mbind,
                              reinterpret_cast<void*>(aligned_addr),
                              aligned_len,
                              kMpolBind,
                              &nodemask,
                              maxnode,
                              kMpolMfMove);
    if (rc != 0) {
        res.err_no = errno;
        res.detail = std::string("SYS_mbind(MPOL_BIND) skipped (non-fatal fallback): ") +
                     std::strerror(res.err_no);
        return res;
    }

    res.applied = true;
    res.detail = "bound " + std::to_string(aligned_len) + " bytes to NUMA node " +
                 std::to_string(numa_node) + " via MPOL_BIND";
    return res;
#else
    res.detail = "SYS_mbind is unavailable on this platform (no-op fallback)";
    return res;
#endif
}

} // namespace ge
