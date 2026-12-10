#include "banz/sram_arena.hpp"
#include <algorithm>
#include <limits>

namespace ge {

namespace {
constexpr bool is_pow2(uint64_t a) noexcept {
    return a != 0u && (a & (a - 1u)) == 0u;
}

constexpr uint64_t align_up_checked(uint64_t v, uint64_t a, bool& overflow) noexcept {
    if (a <= 1u) return v;
    const uint64_t mask = a - 1u;
    if (v > std::numeric_limits<uint64_t>::max() - mask) {
        overflow = true;
        return 0u;
    }
    return (v + mask) & ~mask;
}
} // namespace

SramArena::SramArena(uint64_t base_addr, uint64_t total_bytes, uint64_t reserved_bottom)
    : base_addr_(base_addr),
      usable_base_(base_addr),
      end_addr_(base_addr),
      cursor_(base_addr),
      peak_(base_addr) {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    end_addr_ = (total_bytes > kMaxU64 - base_addr) ? kMaxU64 : (base_addr + total_bytes);
    if (reserved_bottom >= total_bytes) {
        usable_base_ = end_addr_;
    } else {
        bool ovf = false;
        const uint64_t aligned = align_up_checked(base_addr + reserved_bottom, kSramAlignBytes, ovf);
        usable_base_ = ovf ? end_addr_ : std::min(aligned, end_addr_);
    }
    cursor_ = usable_base_;
    peak_   = usable_base_;
}

std::optional<uint64_t> SramArena::alloc(uint64_t bytes, uint64_t align) {
    if (align != 0u && !is_pow2(align)) {
        return std::nullopt;
    }
    const uint64_t eff_align = std::max(align, kSramAlignBytes);
    bool ovf = false;
    const uint64_t start = align_up_checked(cursor_, eff_align, ovf);
    if (ovf || start < cursor_ || start > end_addr_ || bytes > end_addr_ - start) {
        return std::nullopt;
    }
    cursor_ = start + bytes;
    if (cursor_ > peak_) {
        peak_ = cursor_;
    }
    return start;
}

void SramArena::rewind(uint64_t mark) noexcept {
    if (mark >= usable_base_ && mark <= cursor_) {
        cursor_ = mark;
    }
}

} // namespace ge
