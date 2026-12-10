#pragma once

#include "banz/contracts.hpp"
#include <cstdint>
#include <optional>

namespace ge {

// Persistent 48 MiB Gaudi 2 on-die SRAM allocator.
// Invariant: strictly reserves bottom 64 KiB (kSramReservedBottom) for SCAL/ARC metadata,
// aligns every allocation to 128 bytes, and supports zero-cost checkpoint/rewind across layers.
class SramArena {
public:
    explicit SramArena(uint64_t base_addr,
                       uint64_t total_bytes = kSramTotalBytes,
                       uint64_t reserved_bottom = kSramReservedBottom);

    std::optional<uint64_t> alloc(uint64_t bytes, uint64_t align = kSramAlignBytes);

    uint64_t checkpoint() const noexcept { return cursor_; }
    void     rewind(uint64_t mark) noexcept;
    void     reset() noexcept { cursor_ = usable_base_; }

    uint64_t usable_base() const noexcept { return usable_base_; }
    uint64_t end_addr() const noexcept { return end_addr_; }
    uint64_t used_bytes() const noexcept { return cursor_ - usable_base_; }
    uint64_t free_bytes() const noexcept { return end_addr_ - cursor_; }
    uint64_t peak_bytes() const noexcept { return peak_ - usable_base_; }

private:
    uint64_t base_addr_;
    uint64_t usable_base_;
    uint64_t end_addr_;
    uint64_t cursor_;
    uint64_t peak_;
};

} // namespace ge
