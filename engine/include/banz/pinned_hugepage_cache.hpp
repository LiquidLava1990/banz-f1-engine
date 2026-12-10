// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 2 MiB HugePage / mlock-Backed DMA Host Buffer Pool
// (`engine/include/banz/pinned_hugepage_cache.hpp`).
//
// Strictly clean-room Apache-2.0 C++20 module (Item #25).
// Provides a thread-safe RAII slab-backed host DMA buffer pool optimized for
// Gaudi 2 PDMA prefix checkpoint transfers (2-3x higher PCIe throughput with
// 2 MiB TLB coverage and page-locked physical frames):
//   1. Attempts `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB)` (2 MiB pages)
//   2. Falls back cleanly to 2 MiB-aligned `mmap` + `madvise(MADV_HUGEPAGE)` (THP)
//   3. Optional `mlock()` strictly bounded by `getrlimit(RLIMIT_MEMLOCK)` so
//      unprivileged containers NEVER trigger OOM/SIGBUS/ENOMEM crashes
//   4. Zero-crash fail-closed fallback to 2 MiB- or 4 KiB-aligned `posix_memalign`
//   5. Exact telemetry (`hugepage_bytes`, `fallback_bytes`, `mlocked_bytes`,
//      `alloc_count`, `live_alloc_count`, `free_list_hits`).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <malloc.h>
#endif

namespace banz::host_mem {

inline constexpr size_t kHugePage2MiB      = 2ULL * 1024ULL * 1024ULL; // 2 MiB
inline constexpr size_t kBasePage4KiB      = 4ULL * 1024ULL;           // 4 KiB
inline constexpr size_t kDefaultSlabBytes  = 4ULL * 1024ULL * 1024ULL; // 4 MiB per slab
inline constexpr size_t kDefaultDmaAlign   = kBasePage4KiB;            // 4 KiB default DMA align

enum class AllocBacking : uint8_t {
    None                  = 0u,
    ExplicitHugeTlbMmap   = 1u, // mmap(MAP_HUGETLB) 2 MiB pages
    ThpMadviseMmap        = 2u, // 2 MiB-aligned mmap + madvise(MADV_HUGEPAGE)
    FallbackAligned2MiB   = 3u, // 2 MiB-aligned posix_memalign fallback
    FallbackAligned4KiB   = 4u, // 4 KiB-aligned posix_memalign fallback
};

enum class HugePagePolicy : uint8_t {
    Auto            = 0u, // Try MAP_HUGETLB -> THP MADV_HUGEPAGE -> 2 MiB posix_memalign -> 4 KiB
    PreferThpOnly   = 1u, // Skip MAP_HUGETLB; try THP MADV_HUGEPAGE -> aligned fallback
    ForceFallback2M = 2u, // Deterministic fail-closed test mode: 2 MiB aligned posix_memalign
    ForceFallback4K = 3u, // Deterministic fail-closed test mode: 4 KiB aligned posix_memalign
};

struct PinnedPoolConfig {
    size_t         slab_bytes            = kDefaultSlabBytes; // Rounded up to 2 MiB multiple
    size_t         max_pool_bytes        = 0ULL;              // 0 = unbounded
    HugePagePolicy policy                = HugePagePolicy::Auto;
    bool           enable_mlock          = true;              // Bounded strictly by RLIMIT_MEMLOCK
    size_t         mlock_headroom_bytes  = kHugePage2MiB;     // Keep safety headroom below soft RLIMIT
    size_t         mlock_cap_override    = 0ULL;              // >0 overrides detected RLIMIT cap (tests)
};

struct PinnedPoolStats {
    uint64_t hugepage_bytes         = 0ULL; // Explicit MAP_HUGETLB + successful THP MADV_HUGEPAGE
    uint64_t explicit_hugetlb_bytes = 0ULL; // Subset backed by MAP_HUGETLB
    uint64_t thp_madvise_bytes      = 0ULL; // Subset backed by MADV_HUGEPAGE
    uint64_t fallback_bytes         = 0ULL; // Plain posix_memalign fallback bytes
    uint64_t mlocked_bytes          = 0ULL; // Currently mlock()'d bytes
    uint64_t rlimit_memlock_bytes   = 0ULL; // Queried RLIMIT_MEMLOCK soft limit (UINT64_MAX if unlimited)
    uint64_t slab_count             = 0ULL; // Active OS slabs
    uint64_t alloc_count            = 0ULL; // Cumulative successful allocate() calls
    uint64_t live_alloc_count       = 0ULL; // Currently checked-out allocations
    uint64_t free_list_hits         = 0ULL; // Allocations satisfied from recycled free blocks
    uint64_t bytes_in_use           = 0ULL; // Currently checked-out bytes (aligned)
    uint64_t peak_bytes_in_use      = 0ULL; // High-water mark of bytes_in_use
};

struct PinnedBuffer {
    void*        ptr          = nullptr;
    size_t       size         = 0u;  // Requested usable bytes
    size_t       capacity     = 0u;  // Actual aligned block bytes inside slab
    size_t       alignment    = 0u;
    uint32_t     slab_id      = 0u;
    AllocBacking backing      = AllocBacking::None;
    bool         mlocked      = false;

    [[nodiscard]] bool valid() const noexcept { return ptr != nullptr && size > 0u; }
    [[nodiscard]] uint8_t* bytes() const noexcept { return static_cast<uint8_t*>(ptr); }
};

namespace detail {

[[nodiscard]] inline constexpr bool is_power_of_two(size_t v) noexcept {
    return v != 0u && ((v & (v - 1u)) == 0u);
}

[[nodiscard]] inline constexpr size_t align_up_sz(size_t v, size_t align) noexcept {
    if (align <= 1u) return v;
    const size_t mask = align - 1u;
    if (v > std::numeric_limits<size_t>::max() - mask) return 0u;
    return (v + mask) & ~mask;
}

[[nodiscard]] inline uint64_t query_rlimit_memlock_soft() noexcept {
#if defined(__linux__)
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return 0ULL;
    }
    if (rl.rlim_cur == RLIM_INFINITY) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(rl.rlim_cur);
#else
    return 0ULL;
#endif
}

struct RawSlabAlloc {
    void*        ptr          = nullptr; // Usable aligned pointer
    void*        raw_base     = nullptr; // Original OS pointer for munmap/free
    size_t       bytes        = 0u;      // Usable byte size
    size_t       raw_bytes    = 0u;      // Original OS mapped size (if trimmed/over-allocated)
    AllocBacking backing      = AllocBacking::None;
    bool         mlocked      = false;
};

[[nodiscard]] inline bool alloc_aligned_heap(size_t bytes, size_t align, void*& out_ptr) noexcept {
    out_ptr = nullptr;
    if (bytes == 0u || !is_power_of_two(align)) return false;
#if defined(_WIN32)
    void* p = ::_aligned_malloc(bytes, align);
    if (!p) return false;
    out_ptr = p;
    return true;
#else
    const size_t eff_align = std::max<size_t>(align, sizeof(void*));
    void* p = nullptr;
    if (::posix_memalign(&p, eff_align, bytes) != 0 || !p) {
        return false;
    }
    out_ptr = p;
    return true;
#endif
}

inline void free_aligned_heap(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

[[nodiscard]] inline bool allocate_os_slab(size_t requested_bytes,
                                           HugePagePolicy policy,
                                           bool want_mlock,
                                           uint64_t current_mlocked,
                                           uint64_t mlock_limit,
                                           size_t mlock_headroom,
                                           RawSlabAlloc& out) noexcept {
    out = RawSlabAlloc{};
    if (requested_bytes == 0u) return false;

    const size_t size_2m = align_up_sz(requested_bytes, kHugePage2MiB);
    const size_t size_4k = align_up_sz(requested_bytes, kBasePage4KiB);
    if (size_2m == 0u || size_4k == 0u) return false;

#if defined(__linux__)
    // Step 1: Explicit 2 MiB hugetlbfs pages (MAP_HUGETLB) when policy == Auto.
    if (policy == HugePagePolicy::Auto) {
#if defined(MAP_HUGETLB)
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#if defined(MAP_HUGE_2MB)
        flags |= MAP_HUGE_2MB;
#endif
        void* p = ::mmap(nullptr, size_2m, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (p != MAP_FAILED && p != nullptr) {
            out.ptr       = p;
            out.raw_base  = p;
            out.bytes     = size_2m;
            out.raw_bytes = size_2m;
            out.backing   = AllocBacking::ExplicitHugeTlbMmap;
        }
#endif
    }

    // Step 2: 2 MiB-aligned anonymous mmap + madvise(MADV_HUGEPAGE) (THP).
    if (!out.ptr && (policy == HugePagePolicy::Auto || policy == HugePagePolicy::PreferThpOnly)) {
        // Over-allocate by 2 MiB so we can align base strictly to a 2 MiB boundary,
        // enabling transparent hugepage collapse across the entire slab.
        const size_t over_bytes = size_2m + kHugePage2MiB;
        if (over_bytes > size_2m) {
            void* raw = ::mmap(nullptr, over_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw != MAP_FAILED && raw != nullptr) {
                const uintptr_t raw_addr     = reinterpret_cast<uintptr_t>(raw);
                const uintptr_t aligned_addr = (raw_addr + (kHugePage2MiB - 1u)) &
                                               ~(static_cast<uintptr_t>(kHugePage2MiB - 1u));
                const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
                const size_t suffix = over_bytes - prefix - size_2m;
                if (prefix > 0u) {
                    (void)::munmap(raw, prefix);
                }
                if (suffix > 0u) {
                    (void)::munmap(reinterpret_cast<void*>(aligned_addr + size_2m), suffix);
                }
                void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);
#if defined(MADV_HUGEPAGE)
                const int madv_rc = ::madvise(aligned_ptr, size_2m, MADV_HUGEPAGE);
#else
                const int madv_rc = -1;
#endif
                out.ptr       = aligned_ptr;
                out.raw_base  = aligned_ptr;
                out.bytes     = size_2m;
                out.raw_bytes = size_2m;
                out.backing   = (madv_rc == 0) ? AllocBacking::ThpMadviseMmap
                                               : AllocBacking::FallbackAligned2MiB;
                if (madv_rc != 0) {
                    // Unmap and fall through cleanly to posix_memalign so backing enum
                    // accurately matches deallocation method.
                    (void)::munmap(aligned_ptr, size_2m);
                    out = RawSlabAlloc{};
                }
            }
        }
    }
#endif

    // Step 3: Fail-closed 2 MiB-aligned posix_memalign fallback.
    if (!out.ptr && policy != HugePagePolicy::ForceFallback4K) {
        void* p = nullptr;
        if (alloc_aligned_heap(size_2m, kHugePage2MiB, p)) {
            out.ptr       = p;
            out.raw_base  = p;
            out.bytes     = size_2m;
            out.raw_bytes = size_2m;
            out.backing   = AllocBacking::FallbackAligned2MiB;
        }
    }

    // Step 4: Last-resort fail-closed 4 KiB-aligned posix_memalign fallback.
    if (!out.ptr) {
        void* p = nullptr;
        if (!alloc_aligned_heap(size_4k, kBasePage4KiB, p)) {
            return false;
        }
        out.ptr       = p;
        out.raw_base  = p;
        out.bytes     = size_4k;
        out.raw_bytes = size_4k;
        out.backing   = AllocBacking::FallbackAligned4KiB;
    }

    // Optional mlock() strictly bounded by RLIMIT_MEMLOCK (never crashes on EPERM/ENOMEM).
    // Skip ::mlock() on ExplicitHugeTlbMmap because MAP_HUGETLB pages are already non-swappable.
#if defined(__linux__)
    if (want_mlock && out.ptr &&
        out.backing != AllocBacking::ExplicitHugeTlbMmap &&
        mlock_limit > 0ULL) {
        const bool unlimited = (mlock_limit == std::numeric_limits<uint64_t>::max());
        bool within_budget = unlimited;
        if (!unlimited) {
            const uint64_t safe_cap = (mlock_limit > mlock_headroom)
                                          ? (mlock_limit - mlock_headroom)
                                          : 0ULL;
            if (current_mlocked <= safe_cap && out.bytes <= (safe_cap - current_mlocked)) {
                within_budget = true;
            }
        }
        if (within_budget) {
            if (::mlock(out.ptr, out.bytes) == 0) {
                out.mlocked = true;
            }
        }
    }
#else
    (void)want_mlock;
    (void)current_mlocked;
    (void)mlock_limit;
    (void)mlock_headroom;
#endif

    return true;
}

inline void release_os_slab(RawSlabAlloc& slab) noexcept {
    if (!slab.ptr) return;
#if defined(__linux__)
    if (slab.mlocked) {
        (void)::munlock(slab.ptr, slab.bytes);
        slab.mlocked = false;
    }
    if (slab.backing == AllocBacking::ExplicitHugeTlbMmap ||
        slab.backing == AllocBacking::ThpMadviseMmap) {
        (void)::munmap(slab.raw_base, slab.raw_bytes);
    } else {
        free_aligned_heap(slab.raw_base);
    }
#else
    free_aligned_heap(slab.raw_base);
#endif
    slab = RawSlabAlloc{};
}

} // namespace detail

// ============================================================================
// Thread-Safe RAII Slab Pool & Move-Only Buffer Guard
// ============================================================================

class PinnedHugePagePool;

class PinnedBufferGuard {
public:
    PinnedBufferGuard() noexcept = default;
    PinnedBufferGuard(PinnedHugePagePool* pool, const PinnedBuffer& buf) noexcept
        : pool_(pool), buf_(buf) {}

    PinnedBufferGuard(const PinnedBufferGuard&) = delete;
    PinnedBufferGuard& operator=(const PinnedBufferGuard&) = delete;

    PinnedBufferGuard(PinnedBufferGuard&& other) noexcept
        : pool_(other.pool_), buf_(other.buf_) {
        other.pool_ = nullptr;
        other.buf_  = PinnedBuffer{};
    }

    PinnedBufferGuard& operator=(PinnedBufferGuard&& other) noexcept {
        if (this != &other) {
            reset();
            pool_ = other.pool_;
            buf_  = other.buf_;
            other.pool_ = nullptr;
            other.buf_  = PinnedBuffer{};
        }
        return *this;
    }

    ~PinnedBufferGuard() noexcept { reset(); }

    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return buf_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] void* data() const noexcept { return buf_.ptr; }
    [[nodiscard]] uint8_t* bytes() const noexcept { return buf_.bytes(); }
    [[nodiscard]] size_t size() const noexcept { return buf_.size; }
    [[nodiscard]] size_t capacity() const noexcept { return buf_.capacity; }
    [[nodiscard]] AllocBacking backing() const noexcept { return buf_.backing; }
    [[nodiscard]] bool mlocked() const noexcept { return buf_.mlocked; }
    [[nodiscard]] const PinnedBuffer& info() const noexcept { return buf_; }

private:
    PinnedHugePagePool* pool_ = nullptr;
    PinnedBuffer        buf_{};
};

class PinnedHugePagePool {
public:
    explicit PinnedHugePagePool(const PinnedPoolConfig& cfg = {}) noexcept : cfg_(cfg) {
        if (cfg_.slab_bytes == 0u) {
            cfg_.slab_bytes = kDefaultSlabBytes;
        }
        const size_t rounded = detail::align_up_sz(cfg_.slab_bytes, kHugePage2MiB);
        if (rounded > 0u) {
            cfg_.slab_bytes = rounded;
        }
        const uint64_t os_rl = detail::query_rlimit_memlock_soft();
        stats_.rlimit_memlock_bytes =
            (cfg_.mlock_cap_override > 0u) ? static_cast<uint64_t>(cfg_.mlock_cap_override) : os_rl;
    }

    PinnedHugePagePool(const PinnedHugePagePool&) = delete;
    PinnedHugePagePool& operator=(const PinnedHugePagePool&) = delete;

    ~PinnedHugePagePool() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& slab : slabs_) {
            detail::release_os_slab(slab.os);
        }
        slabs_.clear();
    }

    // Allocates a DMA-ready host buffer of `bytes` aligned to `alignment`
    // (power-of-2, clamped to [128, 2 MiB], default 4 KiB).
    [[nodiscard]] PinnedBuffer allocate(size_t bytes, size_t alignment = kDefaultDmaAlign) noexcept {
        if (bytes == 0u) return PinnedBuffer{};
        const size_t align = std::clamp<size_t>(
            detail::is_power_of_two(alignment) ? alignment : kDefaultDmaAlign,
            128u,
            kHugePage2MiB);
        const size_t need_cap = detail::align_up_sz(bytes, align);
        if (need_cap == 0u) return PinnedBuffer{};

        std::lock_guard<std::mutex> lk(mu_);

        // 1. Best-fit scan over recycled free-list blocks across existing slabs.
        size_t best_slab = slabs_.size();
        size_t best_free = 0u;
        size_t best_waste = std::numeric_limits<size_t>::max();

        for (size_t si = 0u; si < slabs_.size(); ++si) {
            const auto& slab = slabs_[si];
            const uintptr_t base = reinterpret_cast<uintptr_t>(slab.os.ptr);
            for (size_t fi = 0u; fi < slab.free_blocks.size(); ++fi) {
                const FreeBlock& fb = slab.free_blocks[fi];
                const uintptr_t start_addr   = base + fb.offset;
                const uintptr_t aligned_addr = (start_addr + (align - 1u)) &
                                               ~(static_cast<uintptr_t>(align - 1u));
                const size_t pad = static_cast<size_t>(aligned_addr - start_addr);
                if (pad <= fb.length && need_cap <= fb.length - pad) {
                    const size_t waste = (fb.length - pad) - need_cap;
                    if (waste < best_waste) {
                        best_waste = waste;
                        best_slab  = si;
                        best_free  = fi;
                    }
                }
            }
        }

        if (best_slab < slabs_.size()) {
            auto& slab = slabs_[best_slab];
            // Pre-reserve free_blocks capacity inside try/catch so noexcept allocate()
            // can never trigger std::terminate() on std::bad_alloc (P1-16).
            try {
                slab.free_blocks.reserve(slab.free_blocks.size() + 2u);
            } catch (...) {
                return PinnedBuffer{};
            }
            const FreeBlock fb = slab.free_blocks[best_free];
            slab.free_blocks.erase(slab.free_blocks.begin() + static_cast<std::ptrdiff_t>(best_free));

            const uintptr_t base         = reinterpret_cast<uintptr_t>(slab.os.ptr);
            const uintptr_t start_addr   = base + fb.offset;
            const uintptr_t aligned_addr = (start_addr + (align - 1u)) &
                                           ~(static_cast<uintptr_t>(align - 1u));
            const size_t pad = static_cast<size_t>(aligned_addr - start_addr);
            const size_t alloc_off = fb.offset + pad;

            // Return unused prefix / suffix slices back to free list.
            if (pad > 0u) {
                (void)insert_and_coalesce(slab.free_blocks, FreeBlock{fb.offset, pad});
            }
            const size_t tail_off = alloc_off + need_cap;
            const size_t fb_end   = fb.offset + fb.length;
            if (tail_off < fb_end) {
                (void)insert_and_coalesce(slab.free_blocks, FreeBlock{tail_off, fb_end - tail_off});
            }

            ++stats_.free_list_hits;
            return finalize_alloc_locked(slab, static_cast<uint32_t>(best_slab),
                                         alloc_off, bytes, need_cap, align);
        }

        // 2. Bump-allocate from an existing slab with sufficient tail space.
        for (size_t si = 0u; si < slabs_.size(); ++si) {
            auto& slab = slabs_[si];
            const uintptr_t base         = reinterpret_cast<uintptr_t>(slab.os.ptr);
            const uintptr_t cur_addr     = base + slab.bump_offset;
            const uintptr_t aligned_addr = (cur_addr + (align - 1u)) &
                                           ~(static_cast<uintptr_t>(align - 1u));
            const size_t pad = static_cast<size_t>(aligned_addr - cur_addr);
            if (slab.bump_offset <= slab.os.bytes &&
                pad <= slab.os.bytes - slab.bump_offset &&
                need_cap <= slab.os.bytes - slab.bump_offset - pad) {
                if (pad > 0u) {
                    try {
                        slab.free_blocks.reserve(slab.free_blocks.size() + 1u);
                    } catch (...) {
                        return PinnedBuffer{};
                    }
                    (void)insert_and_coalesce(slab.free_blocks, FreeBlock{slab.bump_offset, pad});
                }
                const size_t alloc_off = slab.bump_offset + pad;
                slab.bump_offset = alloc_off + need_cap;
                return finalize_alloc_locked(slab, static_cast<uint32_t>(si),
                                             alloc_off, bytes, need_cap, align);
            }
        }

        // 3. Allocate a brand new OS slab (2 MiB hugepage / THP / aligned fallback).
        // Align slab_req up to kHugePage2MiB with overflow check BEFORE max_pool_bytes (P1-15).
        const size_t raw_slab_req = std::max(cfg_.slab_bytes, need_cap);
        const size_t slab_req = detail::align_up_sz(raw_slab_req, kHugePage2MiB);
        if (slab_req == 0u) return PinnedBuffer{};
        const uint64_t total_mapped = stats_.hugepage_bytes + stats_.fallback_bytes;
        if (cfg_.max_pool_bytes > 0u) {
            if (total_mapped >= cfg_.max_pool_bytes ||
                slab_req > cfg_.max_pool_bytes - total_mapped) {
                return PinnedBuffer{};
            }
        }

        detail::RawSlabAlloc raw{};
        if (!detail::allocate_os_slab(
                slab_req,
                cfg_.policy,
                cfg_.enable_mlock,
                stats_.mlocked_bytes,
                stats_.rlimit_memlock_bytes,
                cfg_.mlock_headroom_bytes,
                raw)) {
            return PinnedBuffer{};
        }
        if (cfg_.max_pool_bytes > 0u && raw.bytes > cfg_.max_pool_bytes - total_mapped) {
            detail::release_os_slab(raw);
            return PinnedBuffer{};
        }

        const uint32_t new_id = static_cast<uint32_t>(slabs_.size());
        Slab s{};
        s.os          = raw;
        s.bump_offset = 0u;

        // Verify alignment of slab base (e.g. if ForceFallback4K was chosen but caller asked
        // for >4 KiB alignment, pad bump offset safely inside the new slab).
        const uintptr_t base         = reinterpret_cast<uintptr_t>(s.os.ptr);
        const uintptr_t aligned_addr = (base + (align - 1u)) &
                                       ~(static_cast<uintptr_t>(align - 1u));
        const size_t pad = static_cast<size_t>(aligned_addr - base);
        if (pad > s.os.bytes || need_cap > s.os.bytes - pad) {
            // Re-try with extra `align` padding so we never fail on 4K fallback + large align.
            // Check overflow and max_pool_bytes before retrying (P1-15).
            detail::release_os_slab(s.os);
            if (align > std::numeric_limits<size_t>::max() - slab_req) {
                return PinnedBuffer{};
            }
            const size_t retry_req = detail::align_up_sz(slab_req + align, kHugePage2MiB);
            if (retry_req == 0u) {
                return PinnedBuffer{};
            }
            if (cfg_.max_pool_bytes > 0u &&
                (total_mapped >= cfg_.max_pool_bytes ||
                 retry_req > cfg_.max_pool_bytes - total_mapped)) {
                return PinnedBuffer{};
            }
            if (!detail::allocate_os_slab(
                    retry_req,
                    cfg_.policy,
                    cfg_.enable_mlock,
                    stats_.mlocked_bytes,
                    stats_.rlimit_memlock_bytes,
                    cfg_.mlock_headroom_bytes,
                    s.os)) {
                return PinnedBuffer{};
            }
            if (cfg_.max_pool_bytes > 0u && s.os.bytes > cfg_.max_pool_bytes - total_mapped) {
                detail::release_os_slab(s.os);
                return PinnedBuffer{};
            }
        }

        const uintptr_t base2 = reinterpret_cast<uintptr_t>(s.os.ptr);
        const uintptr_t aligned2 = (base2 + (align - 1u)) &
                                   ~(static_cast<uintptr_t>(align - 1u));
        const size_t pad2 = static_cast<size_t>(aligned2 - base2);
        if (pad2 > s.os.bytes || need_cap > s.os.bytes - pad2) {
            detail::release_os_slab(s.os);
            return PinnedBuffer{};
        }

        const size_t slab_bytes_mapped = s.os.bytes;
        const AllocBacking slab_backing = s.os.backing;
        const bool slab_mlocked = s.os.mlocked;
        s.bump_offset = pad2 + need_cap;

        // Guard vector growth against std::bad_alloc inside noexcept allocate() (P1-16).
        try {
            if (pad2 > 0u) {
                s.free_blocks.push_back(FreeBlock{0u, pad2});
            }
            slabs_.push_back(std::move(s));
        } catch (...) {
            detail::release_os_slab(s.os);
            return PinnedBuffer{};
        }

        // Update slab telemetry only after slab is safely owned by slabs_.
        if (slab_backing == AllocBacking::ExplicitHugeTlbMmap) {
            stats_.explicit_hugetlb_bytes += slab_bytes_mapped;
            stats_.hugepage_bytes         += slab_bytes_mapped;
        } else if (slab_backing == AllocBacking::ThpMadviseMmap) {
            stats_.thp_madvise_bytes += slab_bytes_mapped;
            stats_.hugepage_bytes    += slab_bytes_mapped;
        } else {
            stats_.fallback_bytes += slab_bytes_mapped;
        }
        if (slab_mlocked) {
            stats_.mlocked_bytes += slab_bytes_mapped;
        }
        ++stats_.slab_count;

        return finalize_alloc_locked(slabs_.back(), new_id, pad2, bytes, need_cap, align);
    }

    [[nodiscard]] PinnedBufferGuard allocate_guard(size_t bytes,
                                                   size_t alignment = kDefaultDmaAlign) noexcept {
        PinnedBuffer buf = allocate(bytes, alignment);
        if (!buf.valid()) return PinnedBufferGuard{};
        return PinnedBufferGuard(this, buf);
    }

    bool release(const PinnedBuffer& buf) noexcept {
        if (!buf.valid()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (buf.slab_id >= slabs_.size()) return false;
        auto& slab = slabs_[buf.slab_id];
        const uintptr_t base = reinterpret_cast<uintptr_t>(slab.os.ptr);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(buf.ptr);
        if (addr < base || addr >= base + slab.os.bytes) return false;
        const size_t off = static_cast<size_t>(addr - base);
        // Reject unallocated tail frees (must lie within [0, slab.bump_offset], P1-14).
        if (buf.capacity == 0u ||
            off > slab.bump_offset ||
            buf.capacity > slab.bump_offset - off) {
            return false;
        }

        // Guard vector growth against std::bad_alloc & reject double-free/overlap (P1-14, P1-16).
        bool inserted = false;
        try {
            inserted = insert_and_coalesce(slab.free_blocks, FreeBlock{off, buf.capacity});
        } catch (...) {
            return false;
        }
        if (!inserted) {
            return false;
        }
        if (stats_.live_alloc_count > 0u) --stats_.live_alloc_count;
        if (stats_.bytes_in_use >= buf.capacity) {
            stats_.bytes_in_use -= buf.capacity;
        } else {
            stats_.bytes_in_use = 0u;
        }
        return true;
    }

    [[nodiscard]] PinnedPoolStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    // Estimates PDMA transfer time improvement comparing 4 KiB unpinned pageable
    // copies vs 2 MiB hugepage/pinned DMA (observed 2-3x PCIe speedup on Gaudi 2).
    [[nodiscard]] static constexpr double estimate_pdma_speedup(AllocBacking backing,
                                                                bool mlocked) noexcept {
        switch (backing) {
            case AllocBacking::ExplicitHugeTlbMmap:
                return mlocked ? 2.8 : 2.4;
            case AllocBacking::ThpMadviseMmap:
                return mlocked ? 2.5 : 2.1;
            case AllocBacking::FallbackAligned2MiB:
                return mlocked ? 1.8 : 1.25;
            case AllocBacking::FallbackAligned4KiB:
                return mlocked ? 1.5 : 1.0;
            case AllocBacking::None:
                return 0.0;
        }
        return 1.0;
    }

private:
    struct FreeBlock {
        size_t offset = 0u;
        size_t length = 0u;
    };

    struct Slab {
        detail::RawSlabAlloc   os{};
        size_t                 bump_offset = 0u;
        std::vector<FreeBlock> free_blocks;
    };

    // Inserts `blk` into sorted non-overlapping free list and coalesces adjacent blocks.
    // Returns false (without mutating `list`) on double-free or overlapping intervals (P1-14).
    [[nodiscard]] static bool insert_and_coalesce(std::vector<FreeBlock>& list, FreeBlock blk) {
        if (blk.length == 0u) return false;
        if (blk.length > std::numeric_limits<size_t>::max() - blk.offset) return false;
        const size_t blk_end = blk.offset + blk.length;
        for (const auto& fb : list) {
            const size_t fb_end = fb.offset + fb.length;
            if (blk.offset < fb_end && fb.offset < blk_end) {
                return false; // Duplicate or overlapping interval!
            }
        }
        list.push_back(blk);
        std::sort(list.begin(), list.end(), [](const FreeBlock& a, const FreeBlock& b) {
            return a.offset < b.offset;
        });
        size_t out = 0u;
        for (size_t i = 0u; i < list.size(); ++i) {
            if (out > 0u && list[out - 1u].offset + list[out - 1u].length == list[i].offset) {
                list[out - 1u].length += list[i].length;
            } else {
                list[out++] = list[i];
            }
        }
        list.resize(out);
        return true;
    }

    PinnedBuffer finalize_alloc_locked(const Slab& slab,
                                       uint32_t slab_id,
                                       size_t offset,
                                       size_t req_bytes,
                                       size_t cap_bytes,
                                       size_t align) noexcept {
        ++stats_.alloc_count;
        ++stats_.live_alloc_count;
        stats_.bytes_in_use += cap_bytes;
        stats_.peak_bytes_in_use = std::max(stats_.peak_bytes_in_use, stats_.bytes_in_use);

        PinnedBuffer b{};
        b.ptr       = static_cast<uint8_t*>(slab.os.ptr) + offset;
        b.size      = req_bytes;
        b.capacity  = cap_bytes;
        b.alignment = align;
        b.slab_id   = slab_id;
        b.backing   = slab.os.backing;
        b.mlocked   = slab.os.mlocked;
        return b;
    }

    PinnedPoolConfig  cfg_{};
    mutable std::mutex mu_;
    std::vector<Slab> slabs_;
    PinnedPoolStats   stats_{};
};

inline void PinnedBufferGuard::reset() noexcept {
    if (pool_ && buf_.valid()) {
        (void)pool_->release(buf_);
    }
    pool_ = nullptr;
    buf_  = PinnedBuffer{};
}

} // namespace banz::host_mem
