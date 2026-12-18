// Internal helpers shared by the weight upload sources (not part of the public API).
#pragma once

#include "banz/bnzw_loader.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace banz::weights::detail {

inline bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = "weight_upload: " + msg;
    return false;
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

// Checked 64-bit math: false (out untouched or partial) when the exact result does not fit.
inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checked_align_up(uint64_t v, uint64_t a, uint64_t& out) {
    uint64_t bumped = 0u;
    if (a == 0u || !checked_add(v, a - 1u, bumped)) return false;
    out = bumped / a * a;
    return true;
}

inline uint64_t saturating_add(uint64_t a, uint64_t b) {
    uint64_t s = 0u;
    return checked_add(a, b, s) ? s : UINT64_MAX;
}

// True when [off, off + len) lies inside [0, limit), checked by subtraction so nothing can wrap.
inline bool range_within(uint64_t off, uint64_t len, uint64_t limit) {
    return off <= limit && len <= limit - off;
}

// CRC32 (zlib convention, as banz_pack.py writes it) of n bytes continuing `crc`; big buffers use the
// loader's threaded CRC.
inline uint32_t crc_update(uint32_t crc, const uint8_t* p, uint64_t n) {
    const auto len = static_cast<size_t>(n);
    return n >= (1ull << 20) ? ge::bnzw_crc32_parallel(crc, p, len) : ge::bnzw_crc32_update(crc, p, len);
}

inline std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

} // namespace banz::weights::detail
