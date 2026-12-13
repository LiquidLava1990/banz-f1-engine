#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>

namespace ge {
// Oldest live packet's starting PI makes admission constant time, even
// across uint32 wrap. One alignment unit always stays unoccupied.
inline bool native_ring_fits(uint32_t pi, uint32_t oldest, uint32_t capacity,
                             uint32_t alignment, uint32_t length) noexcept {
    return alignment && capacity > alignment && length && !(length % alignment) &&
           length <= capacity - alignment && pi - oldest <= capacity - alignment - length;
}
// Single producer. Admission (completion credits) belongs to the caller.
// The only platform operation is publishing the byte index to the scheduler.
template<class Publish>
int submit_native_ring(uint8_t* ring, uint32_t bytes, uint32_t alignment,
                       uint32_t& pi, const uint8_t* packet, uint32_t length,
                       Publish publish) {
    if (!ring || !packet || !length || !alignment || bytes <= alignment ||
        bytes % alignment || pi % alignment || length % alignment ||
        length > bytes - alignment || (bytes & (bytes - 1u))) return -1;
    const uint32_t offset = pi & (bytes - 1u);
    const uint32_t first = std::min(length, bytes - offset);
    std::memcpy(ring + offset, packet, first);
    if (length > first) std::memcpy(ring, packet + first, length - first);
    std::atomic_thread_fence(std::memory_order_release);
    const uint32_t next = pi + length;
    const int rc = publish(next);
    if (!rc) pi = next;
    return rc;
}

// Two complete, independently signalled DMA packets on one idle ring.
// Publish once. The caller may wait on the first completion while the
// second half continues, including when the combined write wraps.
template<class Publish>
int submit_native_pair(uint8_t* ring, uint32_t bytes, uint32_t alignment,
                       uint32_t& pi, uint64_t& submitted,
                       const uint8_t* first, uint32_t n0,
                       const uint8_t* second, uint32_t n1, Publish publish) {
    if (!first || !second || submitted > UINT64_MAX-2 ||
        uint64_t(n0)+n1+alignment > bytes || !n1 || !alignment || n1%alignment)
        return -1;
    uint32_t staged = pi;
    const int rc = submit_native_ring(ring,bytes,alignment,staged,first,n0,
                                      [](uint32_t){ return 0; });
    if (rc) return rc;
    const int status = submit_native_ring(ring,bytes,alignment,staged,second,n1,publish);
    if (!status) {
        pi = staged;
        submitted += 2;
    }
    return status;
}

// Trust mapped DMA counters only after observing two distinct completions
// verified by the scheduler. Reject stale or impossible values and fall back.
struct NativeCompletion {
    const volatile uint64_t* counter = nullptr;
    uint64_t confirmed = 0;
    uint32_t checks = 0;
    uint64_t hits = 0;
    template<class Read>
    bool poll(uint64_t target, uint64_t submitted, uint64_t& value, Read read) noexcept {
        if (!counter) return read(value);
        const uint64_t seen = __atomic_load_n(counter, __ATOMIC_ACQUIRE);
        if (seen < confirmed || seen > submitted) {
            counter = nullptr;
            return read(value);
        }
        if (checks < 2) {
            if (!read(value)) return false;
            if (value < seen) counter = nullptr;
            else if (seen == value && seen >= target && seen > confirmed) {
                confirmed = seen;
                ++checks;
            }
            return true;
        }
        value = seen;
        if (seen >= target) {
            confirmed = seen;
            ++hits;
        }
        return true;
    }
};

// One producer owns the compute stream. Never retire credits beyond its
// submitted barrier count. A stale mapping falls back to the scheduler.
enum class WaitResult { Complete, Fallback, Failed };
template<class Read, class Relax>
WaitResult wait_native_compute(NativeCompletion& state, uint64_t target,
                               uint64_t submitted, uint64_t& completed,
                               std::chrono::steady_clock::time_point deadline,
                               Read read, Relax relax) noexcept {
    if (target > submitted || completed > submitted) return WaitResult::Failed;
    if (completed >= target) return WaitResult::Complete;
    uint64_t value = 0;
    auto checked = [&](uint64_t& v) {
        return read(v) && v >= completed && v <= submitted;
    };
    for (unsigned spins = 0; state.counter; ++spins) {
        if (!state.poll(target, submitted, value, checked)) return WaitResult::Failed;
        if (value >= target) {
            completed = value;
            return WaitResult::Complete;
        }
        if ((spins & 4095u) == 4095u && std::chrono::steady_clock::now() >= deadline) {
            state.counter = nullptr;
            if (!checked(value) || value < target) return WaitResult::Failed;
            completed = value;
            return WaitResult::Complete;
        }
        relax();
    }
    return WaitResult::Fallback;
}
} // namespace ge
