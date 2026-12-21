// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek-V4.1 CompactMoE Persistent Template ECB Wave-Loop (Path A) & ARC v17 Wave-Loop Bridge (Path B).
//
// Eliminates per-layer host chain compilation overhead (`chain=5.6-7.1 ms` on b=96, `9.4-11.8 ms` on b=2048):
//   - Path A (works immediately on stock SCAL firmware):
//       Pre-compiles per-topology reusable Static ECB wave templates (`CompactMoeWaveTemplate`) via
//       `ge::compile_chain_images`, structurally scans every Static ECB + QMAN packet to build a compact
//       byte-offset Patch Table (`tpc_slots`, `mme_slots`, `m_diff_table`), and on each layer/step copies
//       the L2-resident template via AVX-512/AVX2 streaming into a `host_shared` `TempEcbRing` while
//       applying ONLY the changed 32-bit/64-bit VAs, M-bucket geometry diffs, and active/NULL_DESC flags.
//       Optionally emits ABI-exact `banz_patch_mme_ecb.c` TPC patch records (`BANZ_DSV41_COMPACT_MOE_ONCHIP_PATCH=1`).
//   - Path B (ARC Firmware v17 ABI v5 Wave-Loop Bridge):
//       Detects whether `fw_v1.7` (`ge::kFwV17Sha256`) is mounted on the active SCAL runtime, builds
//       validated 128B-aligned ABI v5 wave-loop control blocks + packed slot metadata + 4-tier QMAN blobs
//       (`BanzMoeCtrlBlockV5`, `BanzV5DynBase`, `BanzV5TierEntry`) for 40 layers x 96 local experts/rank,
//       and falls back seamlessly to Path A on stock SCAL firmware.
//
// Controlled by:
//   BANZ_DSV41_COMPACT_MOE_ARC_WAVE      ("0"=off, "1"=enabled, "auto"=enabled when supported)
//   BANZ_DSV41_COMPACT_MOE_ONCHIP_PATCH  ("0"=host patch [default], "1"=on-chip TPC banz_patch_mme_ecb pass)

#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__unix__)
#include <dlfcn.h>
#endif

namespace ge {
void set_next_temp_chain_pdma_wait(DirectScalCard* card, uint64_t* io_h2d_target, double timeout_ms) noexcept;
} // namespace ge

namespace banz::dsv41 {

// ============================================================================
// 1. Environment Configuration
// ============================================================================

enum class CompactMoeArcWaveMode : uint8_t {
    kOff     = 0u,
    kEnabled = 1u,
    kAuto    = 2u,
};

inline CompactMoeArcWaveMode parse_compact_moe_arc_wave_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) {
        return CompactMoeArcWaveMode::kOff;
    }
    if (std::strcmp(v, "1") == 0) {
        return CompactMoeArcWaveMode::kEnabled;
    }
    if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
        return CompactMoeArcWaveMode::kAuto;
    }
    return CompactMoeArcWaveMode::kOff;
}

inline CompactMoeArcWaveMode compact_moe_arc_wave_mode() noexcept {
    static const CompactMoeArcWaveMode mode = []() noexcept {
        return parse_compact_moe_arc_wave_mode(std::getenv("BANZ_DSV41_COMPACT_MOE_ARC_WAVE"));
    }();
    return mode;
}

inline bool compact_moe_arc_wave_on() noexcept {
    return compact_moe_arc_wave_mode() != CompactMoeArcWaveMode::kOff;
}

inline bool compact_moe_onchip_patch_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_ONCHIP_PATCH");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// ============================================================================
// 2. Fast AVX-512 / AVX2 Template Copy & Non-Temporal Streaming
// ============================================================================

namespace arc_wave_detail {

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

inline uint64_t fnv1a_mix(uint64_t h, uint64_t x) noexcept {
    h ^= x;
    h *= 1099511628211ULL;
    return h;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline void copy_ecb_avx512(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    size_t i = 0u;
    if (non_temporal) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 63u;
        if (mis != 0u) {
            const size_t lead = std::min<size_t>(64u - mis, bytes);
            std::memcpy(dst, src, lead);
            i += lead;
        }
        for (; i + 256u <= bytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192u));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64u), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192u), v3);
        }
        for (; i + 64u <= bytes; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        _mm_sfence();
    } else {
        for (; i + 256u <= bytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192u));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v0);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64u), v1);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128u), v2);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192u), v3);
        }
        for (; i + 64u <= bytes; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
    }
}

__attribute__((target("avx2")))
inline void copy_ecb_avx2(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    size_t i = 0u;
    if (non_temporal) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
        if (mis != 0u) {
            const size_t lead = std::min<size_t>(32u - mis, bytes);
            std::memcpy(dst, src, lead);
            i += lead;
        }
        for (; i + 128u <= bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        _mm_sfence();
    } else {
        for (; i + 128u <= bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
    }
}
#endif

// Runtime-dispatched AVX-512 / AVX2 ECB blob copy with optional non-temporal streaming stores.
inline void copy_ecb_template_fast(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    if (bytes == 0u || dst == nullptr || src == nullptr) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int isa = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (isa >= 2 && bytes >= 128u) {
        copy_ecb_avx512(dst, src, bytes, non_temporal);
        return;
    }
    if (isa >= 1 && bytes >= 64u) {
        copy_ecb_avx2(dst, src, bytes, non_temporal);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
    if (non_temporal) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
}

// ============================================================================
// Minimal Zero-Dependency SHA-256 for ARC v17 Firmware Verification
// ============================================================================

inline uint32_t sha256_rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto process_block = [&](const uint8_t* blk) noexcept {
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4u * i + 0u]) << 24) |
                   (static_cast<uint32_t>(blk[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(blk[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(blk[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15u], 7u) ^ sha256_rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = sha256_rotr(w[i - 2u], 17u) ^ sha256_rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t s1  = sha256_rotr(e, 6u) ^ sha256_rotr(e, 11u) ^ sha256_rotr(e, 25u);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = hh + s1 + ch + kK[i] + w[i];
            const uint32_t s0  = sha256_rotr(a, 2u) ^ sha256_rotr(a, 13u) ^ sha256_rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t pos = 0u;
    while (pos + 64u <= len) {
        process_block(data + pos);
        pos += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0u) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        tail[len_off + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    process_block(tail);
    if (pad_blocks == 2u) process_block(tail + 64u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (uint32_t i = 0u; i < 8u; ++i) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            out[i * 8u + j] = kHex[(h[i] >> (28u - 4u * j)) & 0xFu];
        }
    }
    return out;
}

// ============================================================================
// Structural Gaudi 2 Static ECB + QMAN Packet Decoder
// ============================================================================

inline constexpr uint16_t kRegTpcTensor0Base   = ::ge::kRegTpcTensor0Base;   // 0xB5DC
inline constexpr uint16_t kRegTpcNonTensorBase = ::ge::kRegTpcNonTensorBase; // 0xBAE4
inline constexpr uint16_t kRegTpcBoxCoordBase  = 0xBAECu;
inline constexpr uint16_t kRegTpcSrfBase       = static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u); // 0xBB20
inline constexpr uint16_t kRegTpcExecute       = ::ge::kRegTpcExecute;       // 0xBC10
inline constexpr uint16_t kRegMmeCtrlLoCmd     = ::ge::kRegMmeCtrlLoCmd;     // 0xB004
inline constexpr uint16_t kRegMmeDescBase      = ::ge::kRegMmeBaseAddrCout1Lo; // 0xB008
inline constexpr uint32_t kTpcTrackedRegDwords = (::ge::kRegTpcNonTensorLast - ::ge::kRegTpcTensor0Base) / 4u + 1u; // 375
inline constexpr uint32_t kMmeCommitNullBit    = 1u << 15; // 0x8000 (hardware NULL_DESC)

inline bool decode_qman_pkt_len(const uint8_t* p, size_t rem, uint32_t& out_op, uint32_t& out_bytes) noexcept {
    if (rem < 8u) return false;
    const uint32_t w0 = read_u32_le(p + 0u);
    const uint32_t w1 = read_u32_le(p + 4u);
    const uint32_t op = (w1 >> 24) & 0x1Fu;
    out_op = op;
    switch (op) {
        case ::ge::kQmanWreg32:
        case ::ge::kQmanMsgShort:
        case ::ge::kQmanFence:
        case ::ge::kQmanNop:
            out_bytes = 8u;
            return true;
        case ::ge::kQmanMsgLong:
            out_bytes = 16u;
            return rem >= 16u;
        case ::ge::kQmanWregBulk: {
            const uint32_t size64 = w0 & 0xFFFFu;
            const uint64_t total  = 8ULL + static_cast<uint64_t>(size64) * 8ULL;
            if (total > rem || total > 0xFFFFFFFFULL) return false;
            out_bytes = static_cast<uint32_t>(total);
            return true;
        }
        default:
            return false;
    }
}

struct ScannedStaticSpan {
    uint32_t payload_off = 0u;
    uint32_t payload_len = 0u;
};

// Walks Static ECB chunks for engine `eng_id` inside a compiled ECB image (`img`).
inline bool extract_engine_static_spans(const std::vector<uint8_t>& img,
                                        uint16_t stat_chunks,
                                        uint16_t eng_off_chunks,
                                        uint32_t eng_id,
                                        std::vector<ScannedStaticSpan>& out_spans,
                                        std::string* err = nullptr) {
    out_spans.clear();
    if (stat_chunks == 0u || eng_off_chunks == 0u) {
        if (err) *err = "extract_engine_static_spans: invalid chunk counts";
        return false;
    }
    const size_t base = static_cast<size_t>(stat_chunks) * ::ge::kEcbChunkBytes +
                        static_cast<size_t>(eng_id) * static_cast<size_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
    const size_t max_bytes = static_cast<size_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
    if (base + max_bytes > img.size()) {
        if (err) *err = "extract_engine_static_spans: engine static ECB exceeds image size";
        return false;
    }
    const uint32_t hdr = read_u32_le(img.data() + base);
    if ((hdr & 0xFu) != ::ge::kEcbListSize) {
        if (err) *err = "extract_engine_static_spans: missing LIST_SIZE header";
        return false;
    }
    const uint32_t list_bytes = hdr >> 8;
    if (list_bytes < 4u || list_bytes > max_bytes || (list_bytes & 3u) != 0u) {
        if (err) *err = "extract_engine_static_spans: invalid LIST_SIZE byte count";
        return false;
    }
    size_t pos = 4u;
    while (pos < list_bytes) {
        const uint32_t w0 = read_u32_le(img.data() + base + pos);
        const uint32_t ct = w0 & 0xFu;
        if (ct == ::ge::kEcbNop) {
            const uint32_t pad_dw = w0 >> 9;
            const size_t adv = 4u + static_cast<size_t>(pad_dw) * 4u;
            if (pos + adv > list_bytes) {
                if (err) *err = "extract_engine_static_spans: NOP padding overruns LIST_SIZE";
                return false;
            }
            pos += adv;
        } else if (ct == ::ge::kEcbStaticDescV2) {
            if (pos + 8u > list_bytes) {
                if (err) *err = "extract_engine_static_spans: truncated STATIC_DESC_V2";
                return false;
            }
            const uint32_t sz  = (w0 >> 16) & 0x1FFFu;
            const uint32_t off = read_u32_le(img.data() + base + pos + 4u);
            if (static_cast<size_t>(off) + static_cast<size_t>(sz) > img.size()) {
                if (err) *err = "extract_engine_static_spans: STATIC_DESC_V2 payload OOB";
                return false;
            }
            out_spans.push_back(ScannedStaticSpan{off, sz});
            pos += 8u;
        } else if (ct == ::ge::kEcbCmdBanzMoeExec) {
            if (pos + 8u > list_bytes) return false;
            pos += 8u;
        } else {
            if (err) *err = "extract_engine_static_spans: unexpected Static ECB cmd_type=" + std::to_string(ct);
            return false;
        }
    }
    return true;
}

} // namespace arc_wave_detail

// ============================================================================
// 3. Path A — On-Chip TPC `banz_patch_mme_ecb.c` ABI-Exact Patch Record
// ============================================================================

// Matches `tpc_kernels/banz_patch_mme_ecb.c` Tensor 2 (`UINT32 [8, num_patches]`).
struct CompactMoeOnChipPatchRecord {
    uint32_t slot_idx       = 0u;
    uint32_t off_b_lo_dw    = 0xFFFFFFFFu;
    uint32_t off_b_hi_dw    = 0xFFFFFFFFu;
    uint32_t off_ctrl_dw    = 0xFFFFFFFFu;
    uint32_t active_ctrl_dw = ::ge::kMmeCommitAllMask;
    uint32_t null_ctrl_dw   = ::ge::kMmeCommitAllMask | arc_wave_detail::kMmeCommitNullBit;
    uint32_t delta_b_lo     = 0u;
    uint32_t delta_b_hi     = 0u;
};
static_assert(sizeof(CompactMoeOnChipPatchRecord) == 32u,
              "CompactMoeOnChipPatchRecord must match 8-dword banz_patch_mme_ecb.c Tensor 2 ABI");

// Builds `TpcLaunchParams` for `tpc_kernels/banz_patch_mme_ecb.o` (4 tensors, 4 SRFs).
inline ::ge::TpcLaunchParams make_onchip_patch_mme_ecb_params(uint64_t patch_kernel_va,
                                                              uint64_t patch_kernel_hash,
                                                              bool     patch_small_vlm,
                                                              uint64_t expert_ids_va,
                                                              uint64_t expert_addr_tbl_va,
                                                              uint64_t patch_records_va,
                                                              uint64_t ecb_buf_va,
                                                              uint32_t num_patches,
                                                              uint32_t num_slots,
                                                              uint32_t num_experts,
                                                              uint32_t ecb_num_dwords,
                                                              uint32_t alloc_tpcs = 4u) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va      = patch_kernel_va;
    p.code_hash               = patch_kernel_hash;
    p.small_vlm               = patch_small_vlm;
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    const uint32_t eff_p      = std::max(1u, num_patches);
    const uint32_t tpcs       = std::min(eff_p, std::max(1u, alloc_tpcs));
    const uint32_t box0       = std::max(1u, (eff_p + tpcs - 1u) / tpcs);
    p.grid_size[0]            = eff_p;
    p.box_size[0]             = box0;
    p.tensors.resize(4u);
    p.tensors[0] = ::ge::make_tpc_tensor_2d(expert_ids_va,      ::ge::kTpcDtInt32,  std::max(1u, num_slots), 1u);
    p.tensors[1] = ::ge::make_tpc_tensor_2d(expert_addr_tbl_va, ::ge::kTpcDtUint32, 2u, std::max(1u, num_experts));
    p.tensors[2] = ::ge::make_tpc_tensor_2d(patch_records_va,   ::ge::kTpcDtUint32, 8u, eff_p);
    p.tensors[3] = ::ge::make_tpc_tensor_2d(ecb_buf_va,         ::ge::kTpcDtUint32, std::max(1u, ecb_num_dwords), 1u);
    p.srfs = {num_patches, num_slots, num_experts, ecb_num_dwords};
    return p;
}

// ============================================================================
// 4. Path A — Persistent Template ECB Wave-Loop & Exact Patch Table
// ============================================================================

struct CompactMoeMmePatchSlot {
    uint8_t  engine_id     = 0u;
    uint32_t op_index      = 0u; // Index into source `ops` vector
    uint32_t act_index     = 0u; // Activation index within `op_index` on `engine_id`
    uint32_t off_cmd_val   = UINT32_MAX;
    uint32_t active_cmd_dw = ::ge::kMmeCommitAllMask;
    uint32_t null_cmd_dw   = ::ge::kMmeCommitAllMask | arc_wave_detail::kMmeCommitNullBit;
    // Exact byte offset inside `mme_img` for each descriptor dword `d in [0..181]` (`UINT32_MAX` if elided).
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> dw_byte_off{};
    // Template-baked descriptor dwords (excluding dw[80..82] which hold SOB auto-signal).
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> tmpl_dw{};
    // Non-elided M-geometry / descriptor indices tracked for fast sparse diff patching.
    bool     has_all_addrs = false;
    bool     has_full_desc = false;
    uint32_t desc_bulk_off = UINT32_MAX; // Non-MAX iff dw[0..181] are contiguous in one 91-QW WREG_BULK

    CompactMoeMmePatchSlot() {
        dw_byte_off.fill(UINT32_MAX);
        tmpl_dw.fill(0u);
    }
};

struct CompactMoeTpcPatchSlot {
    static constexpr uint32_t kMaxTensors = 16u;
    static constexpr uint32_t kMaxSrfs    = 32u;

    uint32_t op_index      = 0u; // Index into source `ops` vector
    uint32_t n_tensors     = 0u;
    uint32_t n_srfs        = 0u;
    uint32_t start_engine  = 0u;
    uint32_t active_tpcs   = 0u;
    uint32_t active_mask   = 0u;

    // Deduplicated byte-offset sets for every tracked TPC register in `[0xB5DC .. 0xBBB4]`.
    // For shared broadcast descriptors (`fast_broadcast` / `delta_compaction`), each register has 1 offset!
    struct RegOffEntry {
        uint16_t reg_idx  = 0u; // (reg_offset - kRegTpcTensor0Base) / 4
        uint32_t byte_off = UINT32_MAX;
    };
    // Flat direct-lookup table for the first occurrence (shared broadcast = only occurrence),
    // plus optional overflow list if an unshared/plain op wrote the same register on multiple TPCs.
    std::array<uint32_t, arc_wave_detail::kTpcTrackedRegDwords> primary_off{};
    std::vector<RegOffEntry>                                   extra_offs;

    // Per-engine box coordinate byte offsets (`0xBAEC + 4*c`, `c in [0..9]`).
    struct EngBoxOffs {
        uint8_t                   eng_id = 0u;
        std::array<uint32_t, 10u> coord_off{};
        std::array<uint32_t, 10u> tmpl_coords{};
        EngBoxOffs() {
            coord_off.fill(UINT32_MAX);
            tmpl_coords.fill(0u);
        }
    };
    std::vector<EngBoxOffs> eng_boxes;

    // Template-baked tensor & SRF snapshot for fast changed-dword detection + fail-closed checks.
    std::vector<::ge::BlockTpcTensor> tmpl_tensors;
    std::vector<uint32_t>             tmpl_srfs;
    uint64_t                          tmpl_isa_va = 0ULL;

    CompactMoeTpcPatchSlot() {
        primary_off.fill(UINT32_MAX);
    }

    inline bool write_reg_all(uint8_t* tpc_dst, uint32_t reg_idx, uint32_t val) const noexcept {
        if (reg_idx >= arc_wave_detail::kTpcTrackedRegDwords) return false;
        const uint32_t p = primary_off[reg_idx];
        if (p == UINT32_MAX) return false;
        arc_wave_detail::write_u32_le(tpc_dst + p, val);
        if (!extra_offs.empty()) {
            for (const auto& eo : extra_offs) {
                if (eo.reg_idx == reg_idx) {
                    arc_wave_detail::write_u32_le(tpc_dst + eo.byte_off, val);
                }
            }
        }
        return true;
    }
};

// Key identifying a reusable compiled ECB topology across layers and steps.
// Deliberately EXCLUDES per-expert VAs, per-row offsets, and M-bucket heights (`M=4/8/16/32/64/128/256`)
// so ONE template serves all 40 MoE layers and arbitrary heterogeneous Tight-M bucket assignments!
struct CompactMoeWaveKey {
    uint32_t n_ops        = 0u;
    uint32_t n_tpc_ops    = 0u;
    uint32_t n_mme_ops    = 0u;
    uint32_t opts_bits    = 0u;
    uint64_t topo_hash    = 0ULL;

    bool operator==(const CompactMoeWaveKey& o) const noexcept {
        return n_ops == o.n_ops && n_tpc_ops == o.n_tpc_ops && n_mme_ops == o.n_mme_ops &&
               opts_bits == o.opts_bits && topo_hash == o.topo_hash;
    }
};

struct CompactMoeWaveKeyHash {
    size_t operator()(const CompactMoeWaveKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = arc_wave_detail::fnv1a_mix(h, k.topo_hash);
        h = arc_wave_detail::fnv1a_mix(h, (static_cast<uint64_t>(k.n_ops) << 32) | k.opts_bits);
        h = arc_wave_detail::fnv1a_mix(h, (static_cast<uint64_t>(k.n_tpc_ops) << 32) | k.n_mme_ops);
        return static_cast<size_t>(h);
    }
};

inline uint32_t pack_chain_opts_bits(const ::ge::ChainBuildOptions& opts) noexcept {
    return (opts.use_tpc_auto_signal           ? (1u << 0) : 0u) |
           (opts.enable_shadow_preload         ? (1u << 1) : 0u) |
           (opts.omit_mme_qman_delay           ? (1u << 2) : 0u) |
           (opts.in_chain_sob_reset            ? (1u << 3) : 0u) |
           (opts.initial_cold_icache           ? (1u << 4) : 0u) |
           (opts.rotate_single_box_tpc         ? (1u << 5) : 0u) |
           (opts.enable_tpc_shadow_preload_fix ? (1u << 6) : 0u) |
           (opts.enable_mme_hw_autosignal      ? (1u << 7) : 0u) |
           (opts.enable_qman_compaction        ? (1u << 8) : 0u) |
           (opts.enable_qman_delta_compaction  ? (1u << 9) : 0u) |
           (opts.enable_mme_b2b_no_eb          ? (1u << 10) : 0u) |
           (opts.enable_tpc_icache_prefetch    ? (1u << 11) : 0u);
}

// Computes exact single-box 2D/5D TPC box coordinates matching `hw_direct_scal.cpp`.
inline bool compute_tpc_single_box_coords(const ::ge::ChainOpSpec& op,
                                          uint32_t n_tpc,
                                          bool rotate_single_box_tpc,
                                          uint32_t& io_group_cursor,
                                          std::array<std::array<uint32_t, 10u>, 24u>& out_coords,
                                          uint32_t& out_active_mask,
                                          uint32_t& out_start_engine,
                                          uint32_t& out_active_tpcs) noexcept {
    out_active_mask  = 0u;
    out_active_tpcs  = 0u;
    out_start_engine = 0u;
    if (n_tpc == 0u || n_tpc > 24u) return false;

    const auto assign = ::ge::assign_chain_tpc_engines(op, n_tpc, rotate_single_box_tpc, io_group_cursor);
    if (assign.out_of_range || assign.total_boxes == 0u || assign.total_boxes > n_tpc) {
        return false; // Multi-box per TPC falls back cleanly
    }
    const auto& tp = op.tpc;
    uint32_t g_sz[5], b_sz[5];
    for (int d = 0; d < 5; ++d) {
        g_sz[d] = std::max(1u, tp.grid_size[d]);
        b_sz[d] = std::max(1u, tp.box_size[d]);
    }
    out_start_engine = assign.start_engine;
    uint32_t t_cur   = assign.start_engine;
    uint32_t box_idx = 0u;
    const bool rb_act = op.row_balance.active() && g_sz[2] == 1u && g_sz[3] == 1u && g_sz[4] == 1u;
    const uint32_t n_boxes_d0 = (g_sz[0] - 1u) / b_sz[0] + 1u;

    for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
    for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
    for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
    for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
        auto& bx = out_coords[t_cur];
        bx[0] = tp.base_cord[0] + c0; bx[1] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
        bx[2] = tp.base_cord[1] + c1; bx[3] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
        bx[4] = tp.base_cord[2] + c2; bx[5] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
        bx[6] = tp.base_cord[3] + c3; bx[7] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
        bx[8] = tp.base_cord[4] + c4; bx[9] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
        if (rb_act) {
            if (op.row_balance.mode == 2u && g_sz[1] == 1u) {
                uint32_t offset = 0u, elems = 0u;
                if (op.row_balance.slice_dim0(g_sz[0], n_boxes_d0, n_tpc, assign.start_engine, box_idx, offset, elems)) {
                    bx[0] = tp.base_cord[0] + offset;
                    bx[1] = elems;
                }
            } else {
                uint32_t offset = 0u, rows = 0u;
                if (op.row_balance.slice(n_boxes_d0, g_sz[1], b_sz[1], n_tpc, assign.start_engine, box_idx, offset, rows)) {
                    bx[2] = tp.base_cord[1] + offset;
                    bx[3] = rows;
                }
            }
        }
        out_active_mask |= (1u << t_cur);
        if (++t_cur == n_tpc) t_cur = 0u;
        ++box_idx;
    }
    out_active_tpcs = assign.active_engines;
    return true;
}

// Computes the structural topology key for a CompactMoE `ChainOpSpec` sequence.
// Returns `false` if any op is ineligible (e.g. `kWaveMmeOp9`, multi-box TPC, or > 24 TPCs).
inline bool build_compact_moe_wave_key(const std::vector<::ge::ChainOpSpec>& ops,
                                       uint32_t n_tpc,
                                       const ::ge::ChainBuildOptions& opts,
                                       CompactMoeWaveKey& out_key) noexcept {
    out_key = CompactMoeWaveKey{};
    if (ops.empty() || n_tpc == 0u || n_tpc > 24u) return false;
    uint64_t h = 14695981039346656037ULL;
    uint32_t tpc_cnt = 0u;
    uint32_t mme_cnt = 0u;
    uint32_t grp_cur = 0u;
    for (const auto& op : ops) {
        if (op.kind != ::ge::ChainOpKind::kNormal) return false;
        const uint64_t hdr = (static_cast<uint64_t>(op.engine_group) << 56) |
                             (static_cast<uint64_t>(static_cast<uint8_t>(op.wait_before)) << 48) |
                             (static_cast<uint64_t>(op.signal_after ? 1u : 0u) << 40) |
                             (static_cast<uint64_t>(op.flags) << 32) |
                             (static_cast<uint64_t>(op.signal_sob_slot) << 24) |
                             (static_cast<uint64_t>(op.tpc_start_engine) << 16);
        h = arc_wave_detail::fnv1a_mix(h, hdr);
        h = arc_wave_detail::fnv1a_mix(h, static_cast<uint64_t>(op.wait_sob_mask));
        if (op.engine_group == ::ge::kScalGroupTpc) {
            const auto assign = ::ge::assign_chain_tpc_engines(op, n_tpc, opts.rotate_single_box_tpc, grp_cur);
            if (assign.out_of_range || assign.total_boxes == 0u || assign.total_boxes > n_tpc) {
                return false;
            }
            if (op.tpc.tensors.size() > CompactMoeTpcPatchSlot::kMaxTensors ||
                op.tpc.srfs.size() > CompactMoeTpcPatchSlot::kMaxSrfs) {
                return false;
            }
            h = arc_wave_detail::fnv1a_mix(h, op.tpc.kernel_text_hbm_va);
            const uint64_t tmeta = (static_cast<uint64_t>(op.tpc.tensors.size()) << 48) |
                                   (static_cast<uint64_t>(op.tpc.srfs.size()) << 40) |
                                   (static_cast<uint64_t>(op.tpc.small_vlm ? 1u : 0u) << 39) |
                                   (static_cast<uint64_t>(assign.start_engine) << 32) |
                                   static_cast<uint64_t>(assign.engine_mask);
            h = arc_wave_detail::fnv1a_mix(h, tmeta);
            ++tpc_cnt;
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            if (op.mme_tmpl == nullptr) return false;
            uint32_t e0_acts = 0u, e1_acts = 0u;
            if (!op.mme_tmpl->descs.empty()) {
                for (const auto& ed : op.mme_tmpl->descs) {
                    if (ed.engine_id == 0u) ++e0_acts;
                    else if (ed.engine_id == 1u) ++e1_acts;
                    else return false;
                }
            } else {
                e0_acts = 1u;
                e1_acts = 1u;
            }
            if (e0_acts == 0u && e1_acts == 0u) return false;
            const uint64_t mmeta = (static_cast<uint64_t>(e0_acts) << 32) |
                                   (static_cast<uint64_t>(e1_acts) << 16) |
                                   (op.mme_addr_cout1 != 0ULL ? 1ULL : 0ULL) |
                                   (op.mme_b2b_footprint_valid ? 2ULL : 0ULL);
            h = arc_wave_detail::fnv1a_mix(h, mmeta);
            ++mme_cnt;
        } else {
            return false;
        }
    }
    out_key.n_ops     = static_cast<uint32_t>(ops.size());
    out_key.n_tpc_ops = tpc_cnt;
    out_key.n_mme_ops = mme_cnt;
    out_key.opts_bits = pack_chain_opts_bits(opts);
    out_key.topo_hash = h;
    return true;
}

// Reusable pre-compiled Static+Dynamic ECB wave template with exact byte-offset Patch Table.
struct CompactMoeWaveTemplate {
    CompactMoeWaveKey         key{};
    ::ge::ChainBuildOptions   opts{};
    uint32_t                  num_tpc            = 24u;
    uint32_t                  num_mme            = 2u;
    bool                      valid              = false;

    // Pre-compiled Static+Dynamic ECB images and launch metadata.
    std::vector<uint8_t>      tpc_img;
    uint16_t                  tpc_stat_chunks    = 0u;
    uint16_t                  tpc_eng_off_chunks = 0u;
    bool                      tpc_single_static  = true;

    std::vector<uint8_t>      mme_img;
    uint16_t                  mme_stat_chunks    = 0u;
    uint16_t                  mme_eng_off_chunks = 0u;
    bool                      mme_single_static  = true;

    uint32_t                  op_count           = 0u;
    uint32_t                  tpc_op_count       = 0u;
    uint32_t                  mme_op_count       = 0u;
    uint32_t                  barrier_count      = 0u;
    uint32_t                  mme_eb_emitted     = 0u;
    uint32_t                  mme_eb_elided      = 0u;
    uint32_t                  mme_eb_deferred    = 0u;
    bool                      in_chain_sob_reset = true;

    // Exact Patch Table extracted structurally from `tpc_img` and `mme_img`.
    std::vector<CompactMoeTpcPatchSlot>            tpc_slots;
    std::array<std::vector<CompactMoeMmePatchSlot>, 2u> mme_slots;
    // Fast op_index -> slot lookup (size == op_count).
    std::vector<uint32_t>                          op_to_tpc_slot;
    std::vector<std::array<uint32_t, 2u>>          op_to_mme_slot_beg;
    std::vector<std::array<uint32_t, 2u>>          op_to_mme_slot_cnt;

    // Optional on-chip TPC `banz_patch_mme_ecb` patch records built from `mme_slots`.
    std::vector<CompactMoeOnChipPatchRecord>       onchip_mme_records;

    // Compiles a reusable template from a representative `ops` sequence, scans every QMAN packet,
    // and validates that all dynamic fields are patchable with zero stale-register leakage.
    // When `force_all_mme_dwords_patchable` is true and `opts.enable_qman_delta_compaction` is true,
    // alternates synthetic MME descriptor perturbations so every M-varying dword (`[8..79],[83..181]`)
    // AND every VA (`[0..7]`) is explicitly emitted on every MME op; when `enable_qman_delta_compaction`
    // is false, compiles directly without perturbation for 100% byte-for-byte identity with
    // `ge::compile_chain_images`.
    bool compile_from_ops(const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainSyncConfig& sync_cfg,
                          const ::ge::ChainBuildOptions& in_opts,
                          std::string* err = nullptr,
                          const std::vector<uint16_t>* forced_mme_m_dwords = nullptr) {
        *this = CompactMoeWaveTemplate{};
        if (ops.empty() || sync_cfg.num_tpc == 0u || sync_cfg.num_tpc > 24u ||
            sync_cfg.num_mme == 0u || sync_cfg.num_mme > 2u) {
            if (err) *err = "CompactMoeWaveTemplate: invalid ops or sync_cfg";
            return false;
        }
        opts = in_opts;
        opts.in_chain_sob_reset = true;
        num_tpc = sync_cfg.num_tpc;
        num_mme = sync_cfg.num_mme;
        if (!build_compact_moe_wave_key(ops, num_tpc, opts, key)) {
            if (err) *err = "CompactMoeWaveTemplate: ops sequence not eligible for template wave-loop";
            return false;
        }

        // Prepare canonical ops (with sentinel perturbations only when delta compaction is enabled
        // so delta compaction never elides dynamic VAs / M-dims / row-dependent TPC dims, SRFs, or box coords).
        std::vector<::ge::ChainOpSpec> canon_ops = ops;
        std::vector<::ge::MmeDescriptorTemplate> canon_mme_tmpls;
        if (opts.enable_qman_delta_compaction) {
            canon_mme_tmpls.reserve(ops.size());
            uint32_t tpc_ord = 0u;
            uint32_t mme_ord = 0u;
            uint32_t mme_eng_ord[2] = {0u, 0u};
            uint64_t prev_tpc_isa = 0ULL;
            for (size_t oi = 0u; oi < canon_ops.size(); ++oi) {
                auto& cop = canon_ops[oi];
                if (cop.engine_group == ::ge::kScalGroupTpc) {
                    const bool isa_switch = (tpc_ord == 0u || cop.tpc.kernel_text_hbm_va != prev_tpc_isa);
                    const uint64_t hi_tag = 0x100ULL + static_cast<uint64_t>(tpc_ord) * 19ULL;
                    const uint32_t lo_tag = 0x00100000u + tpc_ord * 0x1000u;
                    for (size_t ti = 0u; ti < cop.tpc.tensors.size(); ++ti) {
                        const uint64_t va = ((hi_tag + ti) << 32) | (lo_tag + static_cast<uint32_t>(ti) * 0x40u);
                        cop.tpc.tensors[ti].base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                        cop.tpc.tensors[ti].base_addr_high = static_cast<uint32_t>(va >> 32);
                        if (isa_switch) {
                            const uint32_t dtag = 0x00800000u + tpc_ord * 0x100u + static_cast<uint32_t>(ti) * 16u;
                            cop.tpc.tensors[ti].dim_0_size   = dtag + 1u;
                            cop.tpc.tensors[ti].dim_1_size   = dtag + 2u;
                            cop.tpc.tensors[ti].dim_1_stride = dtag + 3u;
                            cop.tpc.tensors[ti].dim_2_stride = dtag + 4u;
                            cop.tpc.tensors[ti].dim_3_stride = dtag + 5u;
                            cop.tpc.tensors[ti].dim_4_stride = dtag + 6u;
                        }
                    }
                    if (isa_switch) {
                        for (size_t si = 0u; si < cop.tpc.srfs.size(); ++si) {
                            cop.tpc.srfs[si] = 0x00A00000u + tpc_ord * 0x100u + static_cast<uint32_t>(si);
                        }
                        // Perturb active 2D box dims while preserving exact box count & engine assignment.
                        const uint32_t g0 = std::max(1u, cop.tpc.grid_size[0]);
                        const uint32_t b0 = std::max(1u, cop.tpc.box_size[0]);
                        const uint32_t g1 = std::max(1u, cop.tpc.grid_size[1]);
                        const uint32_t b1 = std::max(1u, cop.tpc.box_size[1]);
                        const uint32_t n0 = (g0 + b0 - 1u) / b0;
                        const uint32_t n1 = (g1 + b1 - 1u) / b1;
                        if (n0 * n1 <= num_tpc && cop.tpc.grid_size[2] <= 1u &&
                            cop.tpc.grid_size[3] <= 1u && cop.tpc.grid_size[4] <= 1u &&
                            !cop.row_balance.active()) {
                            const uint32_t stride_c = 10001u + tpc_ord * 2u;
                            cop.tpc.base_cord[0] = 0x10000u + tpc_ord * 0x100u;
                            cop.tpc.box_size[0]  = stride_c;
                            cop.tpc.grid_size[0] = n0 * stride_c;
                            if (n1 > 1u || g1 > 1u) {
                                cop.tpc.base_cord[1] = 0x20000u + tpc_ord * 0x100u;
                                cop.tpc.box_size[1]  = stride_c + 1u;
                                cop.tpc.grid_size[1] = n1 * (stride_c + 1u);
                            }
                        }
                    }
                    prev_tpc_isa = cop.tpc.kernel_text_hbm_va;
                    ++tpc_ord;
                } else if (cop.engine_group == ::ge::kScalGroupMme) {
                    const uint64_t tag = static_cast<uint64_t>(mme_ord + 1u);
                    cop.mme_addr_a = ((0x200ULL + tag * 3ULL + 0ULL) << 32) | (0x00200000u + mme_ord * 0x2000u);
                    cop.mme_addr_b = ((0x200ULL + tag * 3ULL + 1ULL) << 32) | (0x00200400u + mme_ord * 0x2000u);
                    cop.mme_addr_c = ((0x200ULL + tag * 3ULL + 2ULL) << 32) | (0x00200800u + mme_ord * 0x2000u);
                    if (cop.mme_addr_cout1 != 0ULL) {
                        cop.mme_addr_cout1 = ((0x300ULL + tag) << 32) | (0x00300000u + mme_ord * 0x2000u);
                    }
                    // Keep B2B VA footprints disjoint matching runtime Tight-M disjointness.
                    if (cop.mme_b2b_footprint_valid) {
                        const uint64_t base_r = 0x400000000ULL + static_cast<uint64_t>(mme_ord) * 0x100000ULL;
                        for (uint8_t ri = 0u; ri < cop.mme_b2b_read_count; ++ri) {
                            const uint64_t sz = std::max<uint64_t>(64ULL, cop.mme_b2b_reads[ri].hi - cop.mme_b2b_reads[ri].lo);
                            cop.mme_b2b_reads[ri].lo = base_r + static_cast<uint64_t>(ri) * 0x20000ULL;
                            cop.mme_b2b_reads[ri].hi = cop.mme_b2b_reads[ri].lo + sz;
                        }
                        for (uint8_t wi = 0u; wi < cop.mme_b2b_write_count; ++wi) {
                            const uint64_t sz = std::max<uint64_t>(64ULL, cop.mme_b2b_writes[wi].hi - cop.mme_b2b_writes[wi].lo);
                            cop.mme_b2b_writes[wi].lo = base_r + 0x80000ULL + static_cast<uint64_t>(wi) * 0x20000ULL;
                            cop.mme_b2b_writes[wi].hi = cop.mme_b2b_writes[wi].lo + sz;
                        }
                    }
                    if (forced_mme_m_dwords != nullptr && !forced_mme_m_dwords->empty() &&
                        cop.mme_tmpl != nullptr) {
                        canon_mme_tmpls.push_back(*cop.mme_tmpl);
                        auto& mt = canon_mme_tmpls.back();
                        auto perturb_dw = [&](std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& dw, uint32_t eng_seq) {
                            const uint32_t xor_mask = ((eng_seq & 1u) != 0u) ? 0x00010001u : 0x00020002u;
                            for (uint16_t d : *forced_mme_m_dwords) {
                                if (d >= 8u && d < ::ge::kGaudi2MmeDescDwords && (d < 80u || d > 82u)) {
                                    dw[d] ^= xor_mask;
                                }
                            }
                        };
                        if (!mt.descs.empty()) {
                            for (auto& ed : mt.descs) {
                                const uint32_t eid = (ed.engine_id < 2u) ? ed.engine_id : 0u;
                                perturb_dw(ed.dwords, mme_eng_ord[eid]++);
                            }
                        } else {
                            perturb_dw(mt.dwords, mme_eng_ord[0]++);
                            ++mme_eng_ord[1];
                        }
                        cop.mme_tmpl = &mt;
                    }
                    ++mme_ord;
                }
            }
        }

        ::ge::CompiledChainImages compiled{};
        if (!::ge::compile_chain_images(canon_ops, sync_cfg, opts, compiled, err)) {
            return false;
        }
        tpc_img            = std::move(compiled.tpc_img);
        tpc_stat_chunks    = compiled.tpc_stat_chunks;
        tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        tpc_single_static  = compiled.tpc_single_static;
        mme_img            = std::move(compiled.mme_img);
        mme_stat_chunks    = compiled.mme_stat_chunks;
        mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        mme_single_static  = compiled.mme_single_static;
        op_count           = compiled.op_count;
        tpc_op_count       = compiled.tpc_op_count;
        mme_op_count       = compiled.mme_op_count;
        barrier_count      = compiled.barrier_count;
        mme_eb_emitted     = compiled.mme_eb_emitted;
        mme_eb_elided      = compiled.mme_eb_elided;
        mme_eb_deferred    = compiled.mme_eb_deferred;
        in_chain_sob_reset = compiled.in_chain_sob_reset;

        op_to_tpc_slot.assign(ops.size(), UINT32_MAX);
        op_to_mme_slot_beg.assign(ops.size(), {UINT32_MAX, UINT32_MAX});
        op_to_mme_slot_cnt.assign(ops.size(), {0u, 0u});

        if (tpc_op_count > 0u && !scan_tpc_image(canon_ops, err)) {
            return false;
        }
        if (mme_op_count > 0u && !scan_mme_image(canon_ops, err)) {
            return false;
        }

        // If we perturbed canonical ops for delta-compaction safety, immediately stamp the real `ops`
        // values back into the stored template images so the baseline template itself is clean & valid.
        if (opts.enable_qman_delta_compaction) {
            if (!patch_in_place(tpc_img.data(), mme_img.data(), ops, nullptr, err)) {
                return false;
            }
            refresh_snapshots_from_ops(ops);
        }

        build_onchip_mme_patch_records();
        valid = true;
        return true;
    }

    // Copies the pre-compiled template images into `tpc_dst` / `mme_dst` and applies ONLY the changed
    // registers/VAs/M-diffs/box-coords in-place! Returns `false` fail-closed if any mutated register
    // was elided by delta compaction so the caller can fall back to full compilation cleanly.
    bool instantiate_and_patch(uint8_t* tpc_dst,
                               uint8_t* mme_dst,
                               const std::vector<::ge::ChainOpSpec>& ops,
                               const std::vector<uint8_t>* active_mme_slot_mask = nullptr,
                               std::string* err = nullptr) const noexcept {
        if (!valid || ops.size() != op_count) return false;
        if (!tpc_img.empty()) {
            if (tpc_dst == nullptr) return false;
            arc_wave_detail::copy_ecb_template_fast(tpc_dst, tpc_img.data(), tpc_img.size(), /*non_temporal=*/false);
        }
        if (!mme_img.empty()) {
            if (mme_dst == nullptr) return false;
            arc_wave_detail::copy_ecb_template_fast(mme_dst, mme_img.data(), mme_img.size(), /*non_temporal=*/false);
        }
        return patch_in_place(tpc_dst, mme_dst, ops, active_mme_slot_mask, err);
    }

    // Patches already-copied `tpc_dst` / `mme_dst` images in-place from `ops`.
    bool patch_in_place(uint8_t* tpc_dst,
                        uint8_t* mme_dst,
                        const std::vector<::ge::ChainOpSpec>& ops,
                        const std::vector<uint8_t>* active_mme_slot_mask = nullptr,
                        std::string* err = nullptr) const noexcept {
        if (ops.size() != op_count) {
            if (err) *err = "CompactMoeWaveTemplate::patch_in_place: op count mismatch";
            return false;
        }
        uint32_t grp_cur = 0u;
        std::array<std::array<uint32_t, 10u>, 24u> cur_coords{};

        // 1. Patch TPC ops (fast changed-dword diff against template snapshot).
        if (!tpc_slots.empty()) {
            if (tpc_dst == nullptr) return false;
            for (size_t si = 0u; si < tpc_slots.size(); ++si) {
                const auto& slot = tpc_slots[si];
                const auto& op   = ops[slot.op_index];
                if (op.engine_group != ::ge::kScalGroupTpc ||
                    op.tpc.kernel_text_hbm_va != slot.tmpl_isa_va ||
                    op.tpc.tensors.size() != slot.n_tensors ||
                    op.tpc.srfs.size() != slot.n_srfs) {
                    if (err) *err = "CompactMoeWaveTemplate::patch_in_place: TPC op shape mismatch";
                    return false;
                }
                // Patch tensor descriptors (for unpack ops, ONLY base_addr_lo/hi differ!).
                for (uint32_t ti = 0u; ti < slot.n_tensors; ++ti) {
                    const auto* nw = reinterpret_cast<const uint32_t*>(&op.tpc.tensors[ti]);
                    const auto* tw = reinterpret_cast<const uint32_t*>(&slot.tmpl_tensors[ti]);
                    if (std::memcmp(nw, tw, sizeof(::ge::BlockTpcTensor)) == 0) continue;
                    const uint32_t base_ridx = ti * 20u;
                    for (uint32_t d = 0u; d < 20u; ++d) {
                        if (nw[d] != tw[d]) {
                            if (!slot.write_reg_all(tpc_dst, base_ridx + d, nw[d])) {
                                if (err) *err = "CompactMoeWaveTemplate: elided TPC tensor reg mutated";
                                return false;
                            }
                        }
                    }
                }
                // Patch SRFs (only if any SRF changed, e.g. `m_rows` on gather_f8 / fused_mid / down_rescale).
                if (slot.n_srfs > 0u &&
                    std::memcmp(op.tpc.srfs.data(), slot.tmpl_srfs.data(), slot.n_srfs * sizeof(uint32_t)) != 0) {
                    constexpr uint32_t kSrfRegIdxBase =
                        (arc_wave_detail::kRegTpcSrfBase - arc_wave_detail::kRegTpcTensor0Base) / 4u;
                    for (uint32_t s = 0u; s < slot.n_srfs; ++s) {
                        if (op.tpc.srfs[s] != slot.tmpl_srfs[s]) {
                            if (!slot.write_reg_all(tpc_dst, kSrfRegIdxBase + s, op.tpc.srfs[s])) {
                                if (err) *err = "CompactMoeWaveTemplate: elided TPC SRF mutated";
                                return false;
                            }
                        }
                    }
                }
                // Patch per-TPC box coordinates if any grid/box dim changed.
                uint32_t act_mask = 0u, start_e = 0u, act_tpcs = 0u;
                if (!compute_tpc_single_box_coords(op, num_tpc, opts.rotate_single_box_tpc, grp_cur,
                                                   cur_coords, act_mask, start_e, act_tpcs) ||
                    act_mask != slot.active_mask || start_e != slot.start_engine) {
                    if (err) *err = "CompactMoeWaveTemplate: TPC box mask changed";
                    return false;
                }
                for (const auto& eb : slot.eng_boxes) {
                    const auto& nc = cur_coords[eb.eng_id];
                    if (nc == eb.tmpl_coords) continue;
                    for (uint32_t c = 0u; c < 10u; ++c) {
                        if (nc[c] != eb.tmpl_coords[c]) {
                            if (eb.coord_off[c] == UINT32_MAX) {
                                if (err) *err = "CompactMoeWaveTemplate: elided TPC box coord mutated";
                                return false;
                            }
                            arc_wave_detail::write_u32_le(tpc_dst + eb.coord_off[c], nc[c]);
                        }
                    }
                }
            }
        }

        // 2. Patch MME ops (baseAddr Cout0/A/B + sparse M-bucket geometry diffs + active/NULL_DESC).
        if (mme_op_count > 0u) {
            if (mme_dst == nullptr) return false;
            std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> patched_dw{};
            for (uint32_t e = 0u; e < num_mme; ++e) {
                for (size_t si = 0u; si < mme_slots[e].size(); ++si) {
                    const auto& slot = mme_slots[e][si];
                    const auto& op   = ops[slot.op_index];
                    if (op.engine_group != ::ge::kScalGroupMme || op.mme_tmpl == nullptr) return false;

                    // Optional NULL_DESC masking for unused trailing wave slots.
                    if (active_mme_slot_mask != nullptr && slot.op_index < active_mme_slot_mask->size() &&
                        (*active_mme_slot_mask)[slot.op_index] == 0u) {
                        if (slot.off_cmd_val == UINT32_MAX) return false;
                        arc_wave_detail::write_u32_le(mme_dst + slot.off_cmd_val, slot.null_cmd_dw);
                        continue;
                    }
                    if (slot.off_cmd_val != UINT32_MAX) {
                        arc_wave_detail::write_u32_le(mme_dst + slot.off_cmd_val, slot.active_cmd_dw);
                    }

                    const ::ge::MmeDescriptorTemplate& tmpl = *op.mme_tmpl;
                    const ::ge::MmeEngineDesc* ed = nullptr;
                    ::ge::MmeEngineDesc fallback_ed{};
                    if (!tmpl.descs.empty()) {
                        uint32_t seen = 0u;
                        for (const auto& d : tmpl.descs) {
                            if (d.engine_id == e) {
                                if (seen == slot.act_index) {
                                    ed = &d;
                                    break;
                                }
                                ++seen;
                            }
                        }
                    } else if (slot.act_index == 0u) {
                        fallback_ed.engine_id   = e;
                        fallback_ed.dwords      = tmpl.dwords;
                        fallback_ed.delta_a     = tmpl.delta_a;
                        fallback_ed.delta_b     = tmpl.delta_b;
                        fallback_ed.delta_c     = tmpl.delta_c;
                        fallback_ed.delta_cout1 = tmpl.delta_cout1;
                        ed = &fallback_ed;
                    }
                    if (ed == nullptr) {
                        if (err) *err = "CompactMoeWaveTemplate: missing MME engine desc for slot";
                        return false;
                    }

                    // Patch base addresses (dw[0..7]: cout1, cout0/C, A, B) with signed per-desc deltas.
                    const uint64_t eff_a     = static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + ed->delta_a);
                    const uint64_t eff_b     = static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_b) + ed->delta_b);
                    const uint64_t eff_c     = static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_c) + ed->delta_c);
                    const bool     has_c1    = ::ge::MmeDescriptorTemplate::has_store_en1(ed->dwords);
                    const uint64_t eff_cout1 = has_c1
                                                   ? static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_cout1) + ed->delta_cout1)
                                                   : 0ULL;
                    if (has_c1 && op.mme_addr_cout1 == 0ULL) return false;

                    patched_dw = ed->dwords;
                    patched_dw[0] = static_cast<uint32_t>(eff_cout1 & 0xFFFFFFFFULL);
                    patched_dw[1] = static_cast<uint32_t>(eff_cout1 >> 32);
                    patched_dw[2] = static_cast<uint32_t>(eff_c & 0xFFFFFFFFULL);
                    patched_dw[3] = static_cast<uint32_t>(eff_c >> 32);
                    patched_dw[4] = static_cast<uint32_t>(eff_a & 0xFFFFFFFFULL);
                    patched_dw[5] = static_cast<uint32_t>(eff_a >> 32);
                    patched_dw[6] = static_cast<uint32_t>(eff_b & 0xFFFFFFFFULL);
                    patched_dw[7] = static_cast<uint32_t>(eff_b >> 32);

                    if (slot.has_full_desc && slot.desc_bulk_off != UINT32_MAX) {
                        // Fast contiguous 91-QW bulk patch: preserve dw[80..82] (SOB auto-signal baked in template).
                        uint8_t* dst_base = mme_dst + slot.desc_bulk_off;
                        std::memcpy(dst_base, patched_dw.data(), 80u * sizeof(uint32_t));
                        std::memcpy(dst_base + 83u * sizeof(uint32_t), patched_dw.data() + 83u,
                                    (::ge::kGaudi2MmeDescDwords - 83u) * sizeof(uint32_t));
                    } else {
                        // Sparse delta-safe patch: write every changed dword in [0..79] and [83..181];
                        // fail closed if any changed dword was elided by delta compaction!
                        for (uint32_t d = 0u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
                            if (d >= 80u && d <= 82u) continue; // Preserve SOB auto-signal dwords
                            if (patched_dw[d] != slot.tmpl_dw[d]) {
                                const uint32_t boff = slot.dw_byte_off[d];
                                if (boff == UINT32_MAX) {
                                    if (err) {
                                        *err = "CompactMoeWaveTemplate: elided MME dw[" + std::to_string(d) + "] mutated";
                                    }
                                    return false;
                                }
                                arc_wave_detail::write_u32_le(mme_dst + boff, patched_dw[d]);
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

private:
    bool scan_tpc_image(const std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
        // First collect expected TPC ops and their active TPC engine masks.
        tpc_slots.clear();
        tpc_slots.reserve(tpc_op_count);
        std::array<std::vector<uint32_t>, 24u> eng_op_slots;
        uint32_t grp_cur = 0u;
        std::array<std::array<uint32_t, 10u>, 24u> coords{};

        for (size_t oi = 0u; oi < ops.size(); ++oi) {
            const auto& op = ops[oi];
            if (op.engine_group != ::ge::kScalGroupTpc) continue;
            uint32_t act_mask = 0u, start_e = 0u, act_tpcs = 0u;
            if (!compute_tpc_single_box_coords(op, num_tpc, opts.rotate_single_box_tpc, grp_cur,
                                               coords, act_mask, start_e, act_tpcs)) {
                if (err) *err = "CompactMoeWaveTemplate::scan_tpc_image: multi-box TPC unsupported";
                return false;
            }
            const uint32_t slot_idx = static_cast<uint32_t>(tpc_slots.size());
            op_to_tpc_slot[oi]      = slot_idx;
            tpc_slots.emplace_back();
            auto& sl         = tpc_slots.back();
            sl.op_index      = static_cast<uint32_t>(oi);
            sl.n_tensors     = static_cast<uint32_t>(op.tpc.tensors.size());
            sl.n_srfs        = static_cast<uint32_t>(op.tpc.srfs.size());
            sl.start_engine  = start_e;
            sl.active_tpcs   = act_tpcs;
            sl.active_mask   = act_mask;
            sl.tmpl_tensors  = op.tpc.tensors;
            sl.tmpl_srfs     = op.tpc.srfs;
            sl.tmpl_isa_va   = op.tpc.kernel_text_hbm_va;
            for (uint32_t e = 0u; e < num_tpc; ++e) {
                if ((act_mask & (1u << e)) != 0u) {
                    eng_op_slots[e].push_back(slot_idx);
                    CompactMoeTpcPatchSlot::EngBoxOffs eb{};
                    eb.eng_id      = static_cast<uint8_t>(e);
                    eb.tmpl_coords = coords[e];
                    sl.eng_boxes.push_back(eb);
                }
            }
        }

        // Scan each TPC engine's Static ECB stream and associate QMAN register writes with each op slot.
        std::vector<arc_wave_detail::ScannedStaticSpan> spans;
        for (uint32_t e = 0u; e < num_tpc; ++e) {
            if (eng_op_slots[e].empty()) continue;
            if (!arc_wave_detail::extract_engine_static_spans(tpc_img, tpc_stat_chunks, tpc_eng_off_chunks, e, spans, err)) {
                return false;
            }
            size_t cur_ord = 0u;
            const auto record_reg = [&](CompactMoeTpcPatchSlot& sl, uint16_t reg, uint32_t byte_off) {
                if (reg >= arc_wave_detail::kRegTpcBoxCoordBase &&
                    reg < arc_wave_detail::kRegTpcBoxCoordBase + 40u &&
                    ((reg - arc_wave_detail::kRegTpcBoxCoordBase) & 3u) == 0u) {
                    const uint32_t ci = (reg - arc_wave_detail::kRegTpcBoxCoordBase) / 4u;
                    for (auto& eb : sl.eng_boxes) {
                        if (eb.eng_id == e) {
                            eb.coord_off[ci] = byte_off;
                            break;
                        }
                    }
                    return;
                }
                if (reg < arc_wave_detail::kRegTpcTensor0Base || reg > ::ge::kRegTpcNonTensorLast ||
                    ((reg - arc_wave_detail::kRegTpcTensor0Base) & 3u) != 0u) {
                    return;
                }
                const uint32_t ridx = (reg - arc_wave_detail::kRegTpcTensor0Base) / 4u;
                if (ridx >= arc_wave_detail::kTpcTrackedRegDwords) return;
                if (sl.primary_off[ridx] == UINT32_MAX) {
                    sl.primary_off[ridx] = byte_off;
                } else if (sl.primary_off[ridx] != byte_off) {
                    bool dup = false;
                    for (const auto& eo : sl.extra_offs) {
                        if (eo.reg_idx == ridx && eo.byte_off == byte_off) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        sl.extra_offs.push_back(CompactMoeTpcPatchSlot::RegOffEntry{
                            static_cast<uint16_t>(ridx), byte_off});
                    }
                }
            };

            for (const auto& sp : spans) {
                size_t p = 0u;
                while (p < sp.payload_len) {
                    uint32_t qop = 0u, qlen = 0u;
                    if (!arc_wave_detail::decode_qman_pkt_len(tpc_img.data() + sp.payload_off + p,
                                                              sp.payload_len - p, qop, qlen)) {
                        if (err) *err = "CompactMoeWaveTemplate::scan_tpc_image: invalid QMAN packet";
                        return false;
                    }
                    if (cur_ord < eng_op_slots[e].size()) {
                        auto& sl = tpc_slots[eng_op_slots[e][cur_ord]];
                        const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                        const uint32_t w1      = arc_wave_detail::read_u32_le(tpc_img.data() + pkt_off + 4u);
                        const uint16_t reg     = static_cast<uint16_t>((w1 >> 8) & 0xFFFFu);
                        if (qop == ::ge::kQmanWreg32) {
                            if (reg == arc_wave_detail::kRegTpcExecute) {
                                ++cur_ord;
                            } else {
                                record_reg(sl, reg, pkt_off);
                            }
                        } else if (qop == ::ge::kQmanWregBulk) {
                            const uint32_t w0  = arc_wave_detail::read_u32_le(tpc_img.data() + pkt_off);
                            const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
                            for (uint32_t d = 0u; d < ndw; ++d) {
                                record_reg(sl, static_cast<uint16_t>(reg + d * 4u), pkt_off + 8u + d * 4u);
                            }
                        }
                    }
                    p += qlen;
                }
            }
            if (cur_ord != eng_op_slots[e].size()) {
                if (err) {
                    *err = "CompactMoeWaveTemplate::scan_tpc_image: TPC " + std::to_string(e) +
                           " execute count mismatch (" + std::to_string(cur_ord) + " vs " +
                           std::to_string(eng_op_slots[e].size()) + ")";
                }
                return false;
            }
        }
        return true;
    }

    bool scan_mme_image(const std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
        for (uint32_t e = 0u; e < 2u; ++e) mme_slots[e].clear();

        // Build expected MME slot list per engine in exact execution order.
        for (size_t oi = 0u; oi < ops.size(); ++oi) {
            const auto& op = ops[oi];
            if (op.engine_group != ::ge::kScalGroupMme || op.mme_tmpl == nullptr) continue;
            const auto& tmpl = *op.mme_tmpl;
            for (uint32_t e = 0u; e < num_mme; ++e) {
                op_to_mme_slot_beg[oi][e] = static_cast<uint32_t>(mme_slots[e].size());
                uint32_t cnt = 0u;
                if (!tmpl.descs.empty()) {
                    for (const auto& ed : tmpl.descs) {
                        if (ed.engine_id != e) continue;
                        CompactMoeMmePatchSlot sl{};
                        sl.engine_id = static_cast<uint8_t>(e);
                        sl.op_index  = static_cast<uint32_t>(oi);
                        sl.act_index = cnt++;
                        sl.tmpl_dw   = ed.dwords;
                        mme_slots[e].push_back(sl);
                    }
                } else {
                    CompactMoeMmePatchSlot sl{};
                    sl.engine_id = static_cast<uint8_t>(e);
                    sl.op_index  = static_cast<uint32_t>(oi);
                    sl.act_index = 0u;
                    sl.tmpl_dw   = tmpl.dwords;
                    mme_slots[e].push_back(sl);
                    cnt = 1u;
                }
                op_to_mme_slot_cnt[oi][e] = cnt;
            }
        }

        // Scan each MME engine's Static ECB chunks and extract exact dword + CMD offsets.
        std::vector<arc_wave_detail::ScannedStaticSpan> spans;
        for (uint32_t e = 0u; e < num_mme; ++e) {
            if (mme_slots[e].empty()) continue;
            if (!arc_wave_detail::extract_engine_static_spans(mme_img, mme_stat_chunks, mme_eng_off_chunks, e, spans, err)) {
                return false;
            }
            size_t cur_ord = 0u;
            for (const auto& sp : spans) {
                size_t p = 0u;
                while (p < sp.payload_len) {
                    uint32_t qop = 0u, qlen = 0u;
                    if (!arc_wave_detail::decode_qman_pkt_len(mme_img.data() + sp.payload_off + p,
                                                              sp.payload_len - p, qop, qlen)) {
                        if (err) *err = "CompactMoeWaveTemplate::scan_mme_image: invalid QMAN packet";
                        return false;
                    }
                    if (cur_ord < mme_slots[e].size()) {
                        auto& sl = mme_slots[e][cur_ord];
                        const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                        const uint32_t w0      = arc_wave_detail::read_u32_le(mme_img.data() + pkt_off);
                        const uint32_t w1      = arc_wave_detail::read_u32_le(mme_img.data() + pkt_off + 4u);
                        const uint16_t reg     = static_cast<uint16_t>((w1 >> 8) & 0xFFFFu);
                        if (qop == ::ge::kQmanWreg32) {
                            if (reg == arc_wave_detail::kRegMmeCtrlLoCmd) {
                                sl.off_cmd_val   = pkt_off;
                                sl.active_cmd_dw = w0 & ~arc_wave_detail::kMmeCommitNullBit;
                                sl.null_cmd_dw   = sl.active_cmd_dw | arc_wave_detail::kMmeCommitNullBit;
                                // Check whether all 6 primary addr dwords and full 182-dw bulk were seen.
                                sl.has_all_addrs = (sl.dw_byte_off[2] != UINT32_MAX && sl.dw_byte_off[3] != UINT32_MAX &&
                                                    sl.dw_byte_off[4] != UINT32_MAX && sl.dw_byte_off[5] != UINT32_MAX &&
                                                    sl.dw_byte_off[6] != UINT32_MAX && sl.dw_byte_off[7] != UINT32_MAX);
                                if (sl.desc_bulk_off != UINT32_MAX) {
                                    sl.has_full_desc = true;
                                }
                                ++cur_ord;
                            } else if (reg >= arc_wave_detail::kRegMmeDescBase &&
                                       reg < arc_wave_detail::kRegMmeDescBase + ::ge::kGaudi2MmeDescDwords * 4u &&
                                       ((reg - arc_wave_detail::kRegMmeDescBase) & 3u) == 0u) {
                                const uint32_t d = (reg - arc_wave_detail::kRegMmeDescBase) / 4u;
                                sl.dw_byte_off[d] = pkt_off;
                                sl.tmpl_dw[d]     = w0;
                            }
                        } else if (qop == ::ge::kQmanWregBulk) {
                            const uint32_t nqw = w0 & 0xFFFFu;
                            const uint32_t ndw = nqw * 2u;
                            if (reg == arc_wave_detail::kRegMmeDescBase && ndw == ::ge::kGaudi2MmeDescDwords) {
                                sl.desc_bulk_off = pkt_off + 8u;
                            }
                            for (uint32_t d = 0u; d < ndw; ++d) {
                                const uint16_t r = static_cast<uint16_t>(reg + d * 4u);
                                if (r >= arc_wave_detail::kRegMmeDescBase &&
                                    r < arc_wave_detail::kRegMmeDescBase + ::ge::kGaudi2MmeDescDwords * 4u &&
                                    ((r - arc_wave_detail::kRegMmeDescBase) & 3u) == 0u) {
                                    const uint32_t idx = (r - arc_wave_detail::kRegMmeDescBase) / 4u;
                                    const uint32_t off = pkt_off + 8u + d * 4u;
                                    sl.dw_byte_off[idx] = off;
                                    sl.tmpl_dw[idx]     = arc_wave_detail::read_u32_le(mme_img.data() + off);
                                }
                            }
                        }
                    }
                    p += qlen;
                }
            }
            if (cur_ord != mme_slots[e].size()) {
                if (err) {
                    *err = "CompactMoeWaveTemplate::scan_mme_image: MME " + std::to_string(e) +
                           " commit count mismatch (" + std::to_string(cur_ord) + " vs " +
                           std::to_string(mme_slots[e].size()) + ")";
                }
                return false;
            }
        }
        return true;
    }

    void refresh_snapshots_from_ops(const std::vector<::ge::ChainOpSpec>& ops) noexcept {
        uint32_t grp_cur = 0u;
        std::array<std::array<uint32_t, 10u>, 24u> cur_coords{};
        for (auto& sl : tpc_slots) {
            const auto& op = ops[sl.op_index];
            sl.tmpl_tensors = op.tpc.tensors;
            sl.tmpl_srfs    = op.tpc.srfs;
            uint32_t act_mask = 0u, start_e = 0u, act_tpcs = 0u;
            if (compute_tpc_single_box_coords(op, num_tpc, opts.rotate_single_box_tpc, grp_cur,
                                              cur_coords, act_mask, start_e, act_tpcs)) {
                for (auto& eb : sl.eng_boxes) {
                    eb.tmpl_coords = cur_coords[eb.eng_id];
                }
            }
        }
        for (uint32_t e = 0u; e < num_mme; ++e) {
            for (auto& sl : mme_slots[e]) {
                for (uint32_t d = 0u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
                    if (sl.dw_byte_off[d] != UINT32_MAX && sl.dw_byte_off[d] + 4u <= mme_img.size()) {
                        sl.tmpl_dw[d] = arc_wave_detail::read_u32_le(mme_img.data() + sl.dw_byte_off[d]);
                    }
                }
            }
        }
    }

    void build_onchip_mme_patch_records() {
        onchip_mme_records.clear();
        const uint32_t n_dw = static_cast<uint32_t>(mme_img.size() / 4u);
        if (n_dw == 0u) return;
        for (uint32_t e = 0u; e < num_mme; ++e) {
            for (size_t si = 0u; si < mme_slots[e].size(); ++si) {
                const auto& sl = mme_slots[e][si];
                CompactMoeOnChipPatchRecord rec{};
                rec.slot_idx       = sl.op_index;
                rec.off_b_lo_dw    = (sl.dw_byte_off[6] != UINT32_MAX) ? (sl.dw_byte_off[6] / 4u) : 0xFFFFFFFFu;
                rec.off_b_hi_dw    = (sl.dw_byte_off[7] != UINT32_MAX) ? (sl.dw_byte_off[7] / 4u) : 0xFFFFFFFFu;
                rec.off_ctrl_dw    = (sl.off_cmd_val != UINT32_MAX) ? (sl.off_cmd_val / 4u) : 0xFFFFFFFFu;
                rec.active_ctrl_dw = sl.active_cmd_dw;
                rec.null_ctrl_dw   = sl.null_cmd_dw;
                onchip_mme_records.push_back(rec);
            }
        }
    }
};

// ============================================================================
// 5. Path A — Self-Contained Host-Shared Async Template Ring Dispatcher
// ============================================================================

struct CompactMoeWaveStats {
    uint64_t template_hits    = 0ULL;
    uint64_t template_misses  = 0ULL;
    uint64_t fallback_calls   = 0ULL;
    uint64_t onchip_patches   = 0ULL;
    double   patch_ms_accum   = 0.0;
};

class CompactMoeWaveCache {
public:
    static constexpr size_t   kMaxCachedTemplates = 96u;
    static constexpr uint32_t kDefaultRingMiB     = 32u;

    CompactMoeWaveCache() = default;
    ~CompactMoeWaveCache() noexcept {
        // Explicit clear(dev) should be called before DirectScalCard closes; destructor frees CPU state only.
        templates_.clear();
    }

    CompactMoeWaveCache(const CompactMoeWaveCache&) = delete;
    CompactMoeWaveCache& operator=(const CompactMoeWaveCache&) = delete;

    const CompactMoeWaveStats& stats() const noexcept { return stats_; }
    size_t cached_template_count() const noexcept { return templates_.size(); }
    bool ring_ready() const noexcept { return ring_ready_; }
    uint32_t ring_bytes() const noexcept { return ring_bytes_; }

    // Precomputes union of M-varying MME descriptor dwords across all available Tight-M buckets
    // so delta-compacted templates ALWAYS emit every M-varying dword on every MME op!
    void register_tight_m_templates(const ::ge::MmeDescriptorTemplate* const* tmpls, size_t count) {
        if (tmpls == nullptr || count < 2u) return;
        std::array<bool, ::ge::kGaudi2MmeDescDwords> varies{};
        const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>* ref_dw = nullptr;
        for (size_t i = 0u; i < count; ++i) {
            if (tmpls[i] == nullptr) continue;
            auto check_dw = [&](const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& dw) {
                if (ref_dw == nullptr) {
                    ref_dw = &dw;
                } else {
                    for (uint32_t d = 8u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
                        if (d >= 80u && d <= 82u) continue;
                        if (dw[d] != (*ref_dw)[d]) varies[d] = true;
                    }
                }
            };
            if (!tmpls[i]->descs.empty()) {
                for (const auto& ed : tmpls[i]->descs) check_dw(ed.dwords);
            } else {
                check_dw(tmpls[i]->dwords);
            }
        }
        for (uint16_t d = 8u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
            if (varies[d] && std::find(m_varying_dwords_.begin(), m_varying_dwords_.end(), d) == m_varying_dwords_.end()) {
                m_varying_dwords_.push_back(d);
            }
        }
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open() && !ring_.empty()) {
            (void)dev.wait_chain(nullptr, 5000.0);
        }
        ring_.clear();
        free_scal_ring();
        templates_.clear();
        sync_cfg_ready_ = false;
        owner_scal_     = nullptr;
        owner_inst_id_  = 0ULL;
        kernel_epoch_   = 0ULL;
    }

    // Attempts to dispatch `ops` via the Persistent Template ECB Wave-Loop (Path A).
    // Returns `true` if dispatched asynchronously; returns `false` (leaving `dev` clean) to fall back
    // to `dev.launch_temp_chain_async` on any ineligible op pattern or ring unavailability.
    bool try_dispatch_ops(::ge::DirectScalCard& dev,
                          const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainBuildOptions& opts,
                          uint64_t* pending_h2d_target,
                          std::string* err,
                          double timeout_ms = 5000.0) {
        if (!dev.is_open() || dev.poisoned() || !dev.has_async_chain() || ops.empty()) {
            ++stats_.fallback_calls;
            return false;
        }
        if (owner_scal_ != dev.scal_handle() || owner_inst_id_ != dev.scal_instance_id() ||
            kernel_epoch_ != dev.kernel_epoch()) {
            clear(dev);
        }
        if (!ensure_ring_and_sync_ready(dev, err)) {
            ++stats_.fallback_calls;
            return false;
        }

        // Prefer compact shared-broadcast delta templates (~60-80 KiB L2-resident!) over 24x plain copies.
        ::ge::ChainBuildOptions tmpl_opts = opts;
        tmpl_opts.in_chain_sob_reset           = true;
        tmpl_opts.enable_qman_compaction       = true;
        tmpl_opts.enable_qman_delta_compaction = true;

        CompactMoeWaveKey key{};
        if (!build_compact_moe_wave_key(ops, sync_cfg_.num_tpc, tmpl_opts, key)) {
            ++stats_.fallback_calls;
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        CompactMoeWaveTemplate* tmpl = nullptr;
        auto it = templates_.find(key);
        if (it != templates_.end()) {
            tmpl = it->second.get();
            ++stats_.template_hits;
        } else {
            if (templates_.size() >= kMaxCachedTemplates) {
                templates_.clear();
            }
            auto nt = std::make_unique<CompactMoeWaveTemplate>();
            std::string cerr;
            if (!nt->compile_from_ops(ops, sync_cfg_, tmpl_opts, &cerr, &m_varying_dwords_)) {
                ++stats_.fallback_calls;
                return false;
            }
            tmpl = nt.get();
            templates_.emplace(key, std::move(nt));
            ++stats_.template_misses;
        }

        const size_t tpc_sz      = tmpl->tpc_img.size();
        const size_t mme_sz      = tmpl->mme_img.size();
        const size_t tpc_aligned = static_cast<size_t>(arc_wave_detail::align_up_256(tpc_sz));
        const size_t total_bytes = tpc_aligned + mme_sz;
        const uint32_t alloc_bytes = static_cast<uint32_t>(arc_wave_detail::align_up_256(total_bytes));
        if (alloc_bytes == 0u || alloc_bytes > ring_bytes_ / 2u) {
            ++stats_.fallback_calls;
            return false;
        }

        // Stage & patch in L1/L2-cached scratch RAM (zero WC read-modify-write stalls!).
        if (stage_tpc_.size() < tpc_sz) stage_tpc_.resize(tpc_sz);
        if (stage_mme_.size() < mme_sz) stage_mme_.resize(mme_sz);
        std::string perr;
        if (!tmpl->instantiate_and_patch(tpc_sz > 0u ? stage_tpc_.data() : nullptr,
                                         mme_sz > 0u ? stage_mme_.data() : nullptr,
                                         ops, nullptr, &perr)) {
            ++stats_.fallback_calls;
            return false;
        }

        // Reserve contiguous 256B-aligned span in `host_shared` TempEcbRing.
        const auto res = ring_.reserve(ring_bytes_, alloc_bytes);
        if (res.wait_tgt != 0ULL) {
            if (!dev.wait_compute_cg(res.wait_tgt, timeout_ms, err)) {
                return false;
            }
            ring_.retire_up_to(res.wait_tgt);
        }

        // Stream patched images into write-combining `host_shared` ring via AVX-512/AVX2 NT stores.
        const size_t slot_off = static_cast<size_t>(res.beg);
        if (tpc_sz > 0u) {
            arc_wave_detail::copy_ecb_template_fast(ring_host_ + slot_off, stage_tpc_.data(), tpc_sz, /*non_temporal=*/true);
        }
        if (mme_sz > 0u) {
            arc_wave_detail::copy_ecb_template_fast(ring_host_ + slot_off + tpc_aligned, stage_mme_.data(), mme_sz, /*non_temporal=*/true);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);

        // Wait any caller-overlapped H2D PDMA right before compute0 doorbell submission.
        if (pending_h2d_target != nullptr && *pending_h2d_target != 0ULL) {
            const uint64_t tgt = *pending_h2d_target;
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, tgt, timeout_ms, err)) {
                return false;
            }
            *pending_h2d_target = 0ULL;
        }

        ::ge::PreparedChain ch{};
        ch.owner_scal         = dev.scal_handle();
        ch.owner_instance_id  = dev.scal_instance_id();
        ch.kernel_epoch       = dev.kernel_epoch();
        ch.op_count           = tmpl->op_count;
        ch.tpc_op_count       = tmpl->tpc_op_count;
        ch.mme_op_count       = tmpl->mme_op_count;
        ch.barrier_count      = tmpl->barrier_count;
        ch.mme_eb_emitted     = tmpl->mme_eb_emitted;
        ch.mme_eb_elided      = tmpl->mme_eb_elided;
        ch.mme_eb_deferred    = tmpl->mme_eb_deferred;
        ch.in_chain_sob_reset = true;
        if (tpc_sz > 0u) {
            ch.tpc_exec_dev_va    = ring_dev_va_ + slot_off;
            ch.tpc_dyn_core_addr  = ring_core_addr_ + static_cast<uint32_t>(slot_off);
            ch.tpc_stat_chunks    = tmpl->tpc_stat_chunks;
            ch.tpc_eng_off_chunks = tmpl->tpc_eng_off_chunks;
            ch.tpc_single_static  = tmpl->tpc_single_static;
            ch.tpc_image_bytes    = static_cast<uint32_t>(tpc_sz);
        }
        if (mme_sz > 0u) {
            ch.mme_exec_dev_va    = ring_dev_va_ + slot_off + tpc_aligned;
            ch.mme_dyn_core_addr  = ring_core_addr_ + static_cast<uint32_t>(slot_off + tpc_aligned);
            ch.mme_stat_chunks    = tmpl->mme_stat_chunks;
            ch.mme_eng_off_chunks = tmpl->mme_eng_off_chunks;
            ch.mme_single_static  = tmpl->mme_single_static;
            ch.mme_image_bytes    = static_cast<uint32_t>(mme_sz);
        }

        dev.reset_recipe_base_trackers();
        const bool ok = dev.launch_chain_async(ch, err);
        dev.reset_recipe_base_trackers();
        if (ok) {
            ring_.commit(ring_bytes_, res.beg, res.end, dev.last_async_chain_target());
            const auto t1 = std::chrono::steady_clock::now();
            stats_.patch_ms_accum += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return ok;
    }

private:
    bool ensure_ring_and_sync_ready(::ge::DirectScalCard& dev, std::string* err) {
        if (ring_ready_ && sync_cfg_ready_) return true;
#if !defined(__unix__)
        (void)dev;
        if (err) *err = "CompactMoeWaveCache: Linux libscal.so required for live ring dispatch";
        return false;
#else
        void* scal = dev.scal_handle();
        if (scal == nullptr) return false;

        // Resolve libscal.so symbols already loaded in-process.
        struct ScalPoolBufInfoAbi {
            void*    pool;
            uint64_t size;
            void*    host_address;
            uint64_t device_address;
            uint32_t core_address;
            uint32_t reserved;
        };
        struct ScalSoPoolInfoAbi {
            uint64_t smBaseAddr;
            uint32_t smIndex;
            uint32_t baseIdx;
            uint32_t size;
            uint32_t reserved;
        };
        using FnGetByName = int (*)(void*, const char*, void**);
        using FnAllocBuf  = int (*)(void*, uint64_t, void**);
        using FnFreeBuf   = int (*)(void*);
        using FnBufInfo   = int (*)(void*, ScalPoolBufInfoAbi*);
        using FnPoolInfo  = int (*)(void*, ScalSoPoolInfoAbi*);

        auto fn_pool     = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_pool_handle_by_name"));
        auto fn_alloc    = reinterpret_cast<FnAllocBuf>(dlsym(RTLD_DEFAULT, "scal_allocate_buffer"));
        auto fn_free     = reinterpret_cast<FnFreeBuf>(dlsym(RTLD_DEFAULT, "scal_free_buffer"));
        auto fn_binfo    = reinterpret_cast<FnBufInfo>(dlsym(RTLD_DEFAULT, "scal_buffer_get_info"));
        auto fn_so_pool  = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_so_pool_handle_by_name"));
        auto fn_so_info  = reinterpret_cast<FnPoolInfo>(dlsym(RTLD_DEFAULT, "scal_so_pool_get_info"));
        auto fn_mon_pool = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_so_monitor_handle_by_name"));
        auto fn_mon_info = reinterpret_cast<FnPoolInfo>(dlsym(RTLD_DEFAULT, "scal_monitor_pool_get_info"));
        if (!fn_pool || !fn_alloc || !fn_free || !fn_binfo ||
            !fn_so_pool || !fn_so_info || !fn_mon_pool || !fn_mon_info) {
            if (err) *err = "CompactMoeWaveCache: libscal.so symbols unavailable";
            return false;
        }
        fn_scal_free_buf_ = reinterpret_cast<void*>(fn_free);

        if (!sync_cfg_ready_) {
            void* sp = nullptr;
            void* mp = nullptr;
            ScalSoPoolInfoAbi spi{}, mpi{};
            const uint32_t nt = dev.chain_num_tpc();
            const uint32_t nm = dev.chain_num_mme();
            const uint32_t need_sobs = ::ge::ChainSyncConfig::kTotalSobs;
            const uint32_t need_mons = nt + nm;
            if (nt == 0u || nt > 24u || nm == 0u || nm > 2u ||
                fn_so_pool(scal, "network_gp_sos_2", &sp) != 0 || sp == nullptr ||
                fn_mon_pool(scal, "network_gp_monitors_2", &mp) != 0 || mp == nullptr ||
                fn_so_info(sp, &spi) != 0 || fn_mon_info(mp, &mpi) != 0 ||
                spi.smIndex != mpi.smIndex || spi.size < need_sobs || mpi.size < need_mons) {
                return false;
            }
            sync_cfg_                  = ::ge::ChainSyncConfig{};
            sync_cfg_.sm_index         = spi.smIndex;
            sync_cfg_.sm_base_addr     = (spi.smBaseAddr != 0ULL)
                                             ? spi.smBaseAddr
                                             : (0x1000007FFC100000ULL + static_cast<uint64_t>(spi.smIndex) * 0x200000ULL);
            sync_cfg_.num_tpc          = nt;
            sync_cfg_.num_mme          = nm;
            sync_cfg_.tpc_sink_sob_lbw = dev.tpc_sink_sob_lbw();
            const uint32_t sob_end     = spi.baseIdx + spi.size;
            for (uint32_t k = 0u; k < 4u; ++k) sync_cfg_.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 6u + k);
            for (uint32_t k = 4u; k < ::ge::ChainSyncConfig::kNumTpcSobs; ++k) {
                sync_cfg_.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 18u + (k - 4u));
            }
            for (uint32_t k = 0u; k < 2u; ++k) sync_cfg_.mme_sobs[k] = static_cast<uint16_t>(sob_end - 2u + k);
            for (uint32_t k = 2u; k < ::ge::ChainSyncConfig::kNumMmeSobs; ++k) {
                sync_cfg_.mme_sobs[k] = static_cast<uint16_t>(sob_end - 24u + (k - 2u));
            }
            const uint32_t mon_start = mpi.baseIdx + mpi.size - need_mons;
            for (uint32_t i = 0u; i < nt; ++i) sync_cfg_.mon_tpc[i] = static_cast<uint16_t>(mon_start + i);
            for (uint32_t j = 0u; j < nm; ++j) sync_cfg_.mon_mme[j] = static_cast<uint16_t>(mon_start + nt + j);
            sync_cfg_ready_ = true;
        }

        if (!ring_ready_) {
            void* host_pool = nullptr;
            if (fn_pool(scal, "host_shared", &host_pool) != 0 || host_pool == nullptr) {
                return false;
            }
            static constexpr uint32_t kTryMiB[4] = {kDefaultRingMiB, 16u, 8u, 4u};
            for (uint32_t mib : kTryMiB) {
                void* buf = nullptr;
                const uint64_t bytes = static_cast<uint64_t>(mib) * 1024ULL * 1024ULL;
                if (fn_alloc(host_pool, bytes, &buf) == 0 && buf != nullptr) {
                    ScalPoolBufInfoAbi bi{};
                    if (fn_binfo(buf, &bi) == 0 && bi.host_address != nullptr &&
                        bi.device_address != 0ULL && bi.core_address != 0u &&
                        (static_cast<uint64_t>(bi.core_address) + bytes) <= 0xFFFFFFFFULL) {
                        ring_scal_buf_  = buf;
                        ring_host_      = static_cast<uint8_t*>(bi.host_address);
                        ring_dev_va_    = bi.device_address;
                        ring_core_addr_ = bi.core_address;
                        ring_bytes_     = static_cast<uint32_t>(bytes);
                        ring_ready_     = true;
                        break;
                    }
                    (void)fn_free(buf);
                }
            }
        }
        if (ring_ready_ && sync_cfg_ready_) {
            owner_scal_    = scal;
            owner_inst_id_ = dev.scal_instance_id();
            kernel_epoch_  = dev.kernel_epoch();
            return true;
        }
        return false;
#endif
    }

    void free_scal_ring() noexcept {
#if defined(__unix__)
        if (ring_scal_buf_ != nullptr && fn_scal_free_buf_ != nullptr) {
            using FnFreeBuf = int (*)(void*);
            (void)reinterpret_cast<FnFreeBuf>(fn_scal_free_buf_)(ring_scal_buf_);
        }
#endif
        ring_scal_buf_  = nullptr;
        ring_host_      = nullptr;
        ring_dev_va_    = 0ULL;
        ring_core_addr_ = 0u;
        ring_bytes_     = 0u;
        ring_ready_     = false;
    }

    void*     owner_scal_       = nullptr;
    uint64_t  owner_inst_id_    = 0ULL;
    uint64_t  kernel_epoch_     = 0ULL;
    void*     fn_scal_free_buf_ = nullptr;
    void*     ring_scal_buf_    = nullptr;
    uint8_t*  ring_host_        = nullptr;
    uint64_t  ring_dev_va_      = 0ULL;
    uint32_t  ring_core_addr_   = 0u;
    uint32_t  ring_bytes_       = 0u;
    bool      ring_ready_       = false;
    bool      sync_cfg_ready_   = false;

    ::ge::ChainSyncConfig     sync_cfg_{};
    ::ge::detail::TempEcbRing ring_{};
    std::vector<uint8_t>      stage_tpc_;
    std::vector<uint8_t>      stage_mme_;
    std::vector<uint16_t>     m_varying_dwords_;

    std::unordered_map<CompactMoeWaveKey, std::unique_ptr<CompactMoeWaveTemplate>, CompactMoeWaveKeyHash> templates_;
    CompactMoeWaveStats stats_{};
};

// ============================================================================
// 6. Path B — ARC Firmware v17 Wave-Loop ABI v5 Bridge (`banz_arc_abi_v5.h`)
// ============================================================================

// Exact ABI v5 wire structs mirroring `arc_fw/fw_v17/banz_arc_abi_v5.h`.
struct alignas(8) ArcV17DynBaseRaw {
    uint64_t a_base_va          = 0ULL; // +0x00
    uint64_t c_base_va          = 0ULL; // +0x08
    uint32_t a_row_stride       = 0u;   // +0x10 (<= 16 MiB, 8B-aligned)
    uint32_t c_row_stride       = 0u;   // +0x14 (<= 16 MiB, 8B-aligned)
    uint32_t tier_tbl_core_addr = 0u;   // +0x18 (8B-aligned core_addr of ArcV17TierEntryRaw[4])
    uint32_t tier_va_hi         = 0u;   // +0x1c (high 32b of pre-baked HBM tier QMAN blobs)
};
static_assert(sizeof(ArcV17DynBaseRaw) == 32u, "ArcV17DynBaseRaw must be 32 B (BanzV5DynBase)");

struct alignas(8) ArcV17TierEntryRaw {
    uint32_t qman_va_lo = 0u; // +0x00 (8B-aligned low 32b)
    uint32_t qman_bytes = 0u; // +0x04 (8B-aligned in [8..2048])
};
static_assert(sizeof(ArcV17TierEntryRaw) == 8u, "ArcV17TierEntryRaw must be 8 B (BanzV5TierEntry)");

inline constexpr uint32_t kArcV17PackedNullEid     = 0x000003FFu;
inline constexpr uint32_t kArcV17PackedMaxExperts  = 1022u;
inline constexpr uint32_t kArcV17PackedForceBit    = 1u << 12;
inline constexpr uint32_t kArcV17PackedMaxRowOff   = 0x7FFFu;
inline constexpr uint32_t kArcV17MaxTiers          = 4u;
inline constexpr uint32_t kArcV17MaxRowStride      = 0x01000000u; // 16 MiB
inline constexpr uint32_t kArcV17MaxTierQmanBytes  = 2048u;
inline constexpr uint32_t kArcV17CtrlFlagDynPacked = 1u << 3; // BANZ_MOE_CTRL_FLAG_V5_DYN_PACKED

// Packs one 32-bit `fw_v1.3+ / fw_v1.7` dynamic wave-loop slot entry:
//   [9:0]=eid (0..1021, 0x3FF=NULL_DESC), [11:10]=m_tier (0..3), [12]=force_tmpl, [27:13]=row_off, [31:28]=0.
inline constexpr uint32_t pack_arc_v17_slot_entry(uint32_t eid,
                                                  uint32_t m_tier,
                                                  uint32_t row_off,
                                                  bool     force_tmpl = false) noexcept {
    const uint32_t eff_eid = (eid < kArcV17PackedMaxExperts) ? eid : kArcV17PackedNullEid;
    return (eff_eid & 0x3FFu) |
           ((m_tier & 3u) << 10) |
           (force_tmpl ? kArcV17PackedForceBit : 0u) |
           ((row_off & kArcV17PackedMaxRowOff) << 13);
}

struct ArcV17DetectResult {
    bool        active          = false;
    uint32_t    abi_version     = 0u;
    std::string fw_path;
    std::string observed_sha256;
    std::string reason;
};

struct ArcV17CompactMoeConfig {
    uint32_t num_layers           = 40u;     // DeepSeek-V4.1 MoE layers
    uint32_t n_local_experts      = 96u;     // 96 local experts/rank
    uint32_t max_wave_slots       = 96u;     // <= 256 (BANZ_ARC_MAX_SLOTS)
    uint32_t hidden               = 5120u;   // FP8_143 row stride for A_up / BF16 for C_down
    uint32_t inter                = 2304u;   // FP8_143 row stride for A_down / 2*inter BF16 for C_up
    uint64_t up_weight_base_va    = 0ULL;    // SRAM bank or contiguous Hot-FP8 HBM base
    uint64_t up_weight_stride     = 0ULL;    // Expert byte stride (pow2 preferred for fw_v1.7 T2 fast path)
    uint64_t dn_weight_base_va    = 0ULL;
    uint64_t dn_weight_stride     = 0ULL;
    uint64_t x_f8_base_va         = 0ULL;
    uint64_t moe_gu_base_va       = 0ULL;
    uint64_t act_f8_base_va       = 0ULL;
    uint64_t moe_rout_base_va     = 0ULL;
    uint32_t hbm_shared_core_base = 0x41000000u; // 128B-aligned ARC core window base in [0x40000000..0x7FFFFFFF]
    uint64_t hbm_shared_dev_base  = 0x240000000ULL;
    uint32_t hbm_shared_bytes     = 4u * 1024u * 1024u;
    uint8_t  sob_dcore            = 1u;
    uint16_t sob_id               = 2554u;
    uint16_t mid_wave_sob_id      = 0u;
    uint8_t  mid_wave_split_slot  = 0u;
    bool     even_odd_2mme        = true;
    bool     enable_telem         = false;
    std::array<uint32_t, kArcV17MaxTiers> tier_m_rows = {8u, 16u, 32u, 64u};
};

struct ArcV17LayerDesc {
    uint32_t layer_idx              = 0u;
    // Per-engine 128B-aligned ABI v5 control block core addresses (Up & Down waves).
    std::array<uint32_t, 2u> up_ctrl_core_addr{};
    std::array<uint32_t, 2u> dn_ctrl_core_addr{};
    uint32_t up_slots_core_addr     = 0u; // Packed uint32_t[max_wave_slots]
    uint32_t dn_slots_core_addr     = 0u;
    uint32_t active_slots_core_addr = 0u; // uint32_t active_slots (8B aligned)
    std::array<uint32_t, 2u> up_dyn_cfg_core_addr{};
    std::array<uint32_t, 2u> dn_dyn_cfg_core_addr{};
    // Pre-encoded 128 B ABI v5 control blocks for engines 0 and 1.
    std::array<std::vector<uint8_t>, 2u> up_ctrl_bytes;
    std::array<std::vector<uint8_t>, 2u> dn_ctrl_bytes;
    std::array<ArcV17DynBaseRaw, 2u>     up_dyn_cfg{};
    std::array<ArcV17DynBaseRaw, 2u>     dn_dyn_cfg{};
};

// ARC Firmware v17 Wave-Loop ABI v5 descriptor table builder & stock-SCAL fallback bridge.
class ArcV17WaveBridge {
public:
    static constexpr uint32_t kArenaAlignBytes = 128u;

    // Auto-detects whether ARC v17 firmware (`ge::kFwV17Sha256`) is mounted on the active SCAL runtime.
    // Strictly fail-closed: returns `active = false` on stock SCAL so caller runs Path A seamlessly!
    static ArcV17DetectResult detect_arc_v17(const ::ge::DirectScalCard* dev = nullptr,
                                             const char* bin_dir_override = nullptr) {
        ArcV17DetectResult res{};
        const char* bin_dir = bin_dir_override;
        if (bin_dir == nullptr || bin_dir[0] == '\0') {
            bin_dir = std::getenv("HABANA_SCAL_BIN_PATH");
        }
        if (bin_dir == nullptr || bin_dir[0] == '\0') {
            res.reason = "stock SCAL (HABANA_SCAL_BIN_PATH unset); using Path A template wave-loop";
            return res;
        }
        const std::string base(bin_dir);
        const std::array<std::string, 2u> candidates = {
            base + "/gaudi2/mme-gaudi2-arc.bin",
            base + "/mme-gaudi2-arc.bin",
        };
        std::vector<uint8_t> bin_bytes;
        for (const auto& cand : candidates) {
            std::ifstream ifs(cand, std::ios::binary | std::ios::ate);
            if (!ifs.is_open()) continue;
            const std::streamsize sz = ifs.tellg();
            if (sz <= 0 || sz > (16 * 1024 * 1024)) continue;
            bin_bytes.resize(static_cast<size_t>(sz));
            ifs.seekg(0, std::ios::beg);
            if (ifs.read(reinterpret_cast<char*>(bin_bytes.data()), sz)) {
                res.fw_path = cand;
                break;
            }
            bin_bytes.clear();
        }
        if (bin_bytes.empty()) {
            res.reason = "mme-gaudi2-arc.bin not found in " + base + "; falling back to Path A";
            return res;
        }
        res.observed_sha256 = arc_wave_detail::sha256_hex_bytes(bin_bytes.data(), bin_bytes.size());
        if (res.observed_sha256 != ::ge::kFwV17Sha256) {
            res.reason = "ARC firmware SHA-256 does not match fw_v1.7; falling back to Path A";
            return res;
        }
        if (dev != nullptr && (!dev->is_open() || dev->scal_handle() == nullptr || !dev->has_qman_chain_sync())) {
            res.reason = "DirectScalCard not ready for ARC v17 op9; falling back to Path A";
            return res;
        }
        res.active      = true;
        res.abi_version = 5u;
        res.reason      = "fw_v1.7 ARC Turbo ABI v5 verified (" + res.fw_path + ")";
        return res;
    }

    // Builds the full 40-layer x 96-local-expert ABI v5 wave-loop descriptor table and pre-baked
    // 4-tier QMAN blobs (Up & Down, Engines 0 & 1). Pure CPU, fail-closed bounds-checked.
    bool build_descriptor_table(const ArcV17CompactMoeConfig& cfg,
                                const std::array<const ::ge::MmeDescriptorTemplate*, kArcV17MaxTiers>& up_tier_tmpls,
                                const std::array<const ::ge::MmeDescriptorTemplate*, kArcV17MaxTiers>& dn_tier_tmpls,
                                std::string* err = nullptr) {
        clear();
        auto fail = [&](const std::string& msg) -> bool {
            if (err) *err = "ArcV17WaveBridge: " + msg;
            clear();
            return false;
        };
        if (cfg.num_layers == 0u || cfg.num_layers > 128u) {
            return fail("num_layers out of range [1..128]");
        }
        if (cfg.n_local_experts == 0u || cfg.n_local_experts > kArcV17PackedMaxExperts) {
            return fail("n_local_experts out of packed ABI v5 range [1..1022]");
        }
        if (cfg.max_wave_slots == 0u || cfg.max_wave_slots > ::ge::kBanzArcMaxSlots) {
            return fail("max_wave_slots out of range [1..256]");
        }
        if (cfg.sob_dcore > ::ge::kBanzArcMaxSobDcore || cfg.sob_id > ::ge::kBanzArcMaxSobIdV3) {
            return fail("SOB dcore/id out of ABI v5 bounds");
        }
        if (cfg.hbm_shared_core_base < ::ge::kBanzArcCoreAddrMinGlobal ||
            (cfg.hbm_shared_core_base & 7u) != 0u ||
            cfg.hbm_shared_bytes < 4096u ||
            static_cast<uint64_t>(cfg.hbm_shared_core_base) + cfg.hbm_shared_bytes - 1ULL >
                ::ge::kBanzArcCoreAddrMaxGlobal) {
            return fail("hbm_shared core window out of [0x40000000..0x7FFFFFFF]");
        }
        if (cfg.up_weight_base_va == 0ULL || cfg.up_weight_stride == 0ULL || (cfg.up_weight_stride & 7ULL) != 0ULL ||
            cfg.dn_weight_base_va == 0ULL || cfg.dn_weight_stride == 0ULL || (cfg.dn_weight_stride & 7ULL) != 0ULL) {
            return fail("weight base VA and stride must be non-zero and 8B-aligned (fw_v1.7 requires stride mode)");
        }
        const uint32_t a_up_stride = cfg.hidden;               // FP8_143 1B/elem
        const uint32_t c_up_stride = cfg.inter * 4u;           // 2 * inter * 2B (BF16)
        const uint32_t a_dn_stride = cfg.inter;                // FP8_143 1B/elem
        const uint32_t c_dn_stride = cfg.hidden * 2u;          // hidden * 2B (BF16)
        if (a_up_stride == 0u || (a_up_stride & 7u) != 0u || a_up_stride > kArcV17MaxRowStride ||
            c_up_stride == 0u || (c_up_stride & 7u) != 0u || c_up_stride > kArcV17MaxRowStride ||
            a_dn_stride == 0u || (a_dn_stride & 7u) != 0u || a_dn_stride > kArcV17MaxRowStride ||
            c_dn_stride == 0u || (c_dn_stride & 7u) != 0u || c_dn_stride > kArcV17MaxRowStride) {
            return fail("activation/output row strides must be 8B-aligned and <= 16 MiB");
        }
        if (cfg.x_f8_base_va == 0ULL || (cfg.x_f8_base_va & 7ULL) != 0ULL ||
            cfg.moe_gu_base_va == 0ULL || (cfg.moe_gu_base_va & 7ULL) != 0ULL ||
            cfg.act_f8_base_va == 0ULL || (cfg.act_f8_base_va & 7ULL) != 0ULL ||
            cfg.moe_rout_base_va == 0ULL || (cfg.moe_rout_base_va & 7ULL) != 0ULL) {
            return fail("activation/output base VAs must be non-zero and 8B-aligned");
        }

        cfg_ = cfg;
        uint32_t cursor = 0u;
        auto alloc_arena = [&](uint32_t bytes, uint32_t align) -> uint32_t {
            const uint32_t mask = align - 1u;
            cursor = (cursor + mask) & ~mask;
            if (static_cast<uint64_t>(cursor) + bytes > cfg_.hbm_shared_bytes) return 0u;
            const uint32_t ca = cfg_.hbm_shared_core_base + cursor;
            cursor += bytes;
            return ca;
        };

        // 1. Pre-bake Up & Down 4-tier QMAN blobs for Engines 0 and 1.
        auto build_tiers = [&](const std::array<const ::ge::MmeDescriptorTemplate*, kArcV17MaxTiers>& tmpls,
                               std::array<std::array<std::vector<uint8_t>, kArcV17MaxTiers>, 2u>& out_blobs,
                               std::array<std::array<ArcV17TierEntryRaw, kArcV17MaxTiers>, 2u>& out_tbls,
                               std::array<uint32_t, 2u>& out_tbl_core_addrs,
                               uint32_t& out_tier_va_hi) -> bool {
            out_tier_va_hi = static_cast<uint32_t>(cfg_.hbm_shared_dev_base >> 32);
            for (uint32_t e = 0u; e < 2u; ++e) {
                out_tbl_core_addrs[e] = alloc_arena(sizeof(ArcV17TierEntryRaw) * kArcV17MaxTiers, 64u);
                if (out_tbl_core_addrs[e] == 0u) return false;
                for (uint32_t t = 0u; t < kArcV17MaxTiers; ++t) {
                    if (tmpls[t] == nullptr) return false;
                    int64_t da = 0, dc = 0;
                    std::string berr;
                    if (!::ge::build_v5_tier_qman_blob(*tmpls[t], e, out_blobs[e][t], da, dc, &berr)) {
                        if (err) *err = "ArcV17WaveBridge: " + berr;
                        return false;
                    }
                    const uint32_t qbytes = static_cast<uint32_t>(out_blobs[e][t].size());
                    if (qbytes < 8u || qbytes > kArcV17MaxTierQmanBytes || (qbytes & 7u) != 0u) {
                        return false;
                    }
                    const uint32_t blob_ca = alloc_arena(qbytes, 64u);
                    if (blob_ca == 0u) return false;
                    const uint64_t blob_dev_va =
                        cfg_.hbm_shared_dev_base + static_cast<uint64_t>(blob_ca - cfg_.hbm_shared_core_base);
                    if (static_cast<uint32_t>(blob_dev_va >> 32) != out_tier_va_hi) {
                        return false; // Tier blobs must share a single 4 GiB high-VA window
                    }
                    out_tbls[e][t].qman_va_lo = static_cast<uint32_t>(blob_dev_va & 0xFFFFFFFFULL);
                    out_tbls[e][t].qman_bytes = qbytes;
                }
            }
            return true;
        };

        if (!build_tiers(up_tier_tmpls, up_tier_blobs_, up_tier_tbls_, up_tier_tbl_ca_, up_tier_va_hi_)) {
            return fail("failed to build Up tier QMAN blobs (check arena size / template validity)");
        }
        if (!build_tiers(dn_tier_tmpls, dn_tier_blobs_, dn_tier_tbls_, dn_tier_tbl_ca_, dn_tier_va_hi_)) {
            return fail("failed to build Down tier QMAN blobs (check arena size / template validity)");
        }

        const uint32_t mid_cfg = (cfg_.mid_wave_split_slot > 0u)
                                     ? ::ge::pack_v5_mid_wave_cfg(cfg_.mid_wave_sob_id, cfg_.mid_wave_split_slot, true, true)
                                     : 0u;
        if (mid_cfg == ::ge::kBanzV5MidCfgInvalid) {
            return fail("invalid mid_wave_cfg parameters");
        }
        const uint32_t v5_flags =
            (cfg_.enable_telem ? ::ge::kBanzMoeCtrlFlagTelem : 0u) |
            ::ge::kBanzMoeCtrlFlagV5EarlyNoop |
            ::ge::kBanzMoeCtrlFlagV5DynPatch |
            ::ge::kBanzMoeCtrlFlagV5WaveLoop |
            (cfg_.even_odd_2mme ? ::ge::kBanzMoeCtrlFlagV5EvenOdd : 0u);

        const uint32_t hbm_max_ca = cfg_.hbm_shared_core_base + cfg_.hbm_shared_bytes - 1u;
        const uint32_t slots_bytes = cfg_.max_wave_slots * sizeof(uint32_t);

        // 2. Allocate & encode per-layer ABI v5 control blocks and dyn_cfg structs for all layers.
        layers_.resize(cfg_.num_layers);
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            auto& ld = layers_[l];
            ld.layer_idx              = l;
            ld.up_ctrl_core_addr[0]   = alloc_arena(::ge::kBanzArcCtrlBlockStrideV5, kArenaAlignBytes);
            ld.up_ctrl_core_addr[1]   = alloc_arena(::ge::kBanzArcCtrlBlockStrideV5, kArenaAlignBytes);
            ld.dn_ctrl_core_addr[0]   = alloc_arena(::ge::kBanzArcCtrlBlockStrideV5, kArenaAlignBytes);
            ld.dn_ctrl_core_addr[1]   = alloc_arena(::ge::kBanzArcCtrlBlockStrideV5, kArenaAlignBytes);
            ld.up_slots_core_addr     = alloc_arena(slots_bytes, 64u);
            ld.dn_slots_core_addr     = alloc_arena(slots_bytes, 64u);
            ld.active_slots_core_addr = alloc_arena(8u, 8u);
            ld.up_dyn_cfg_core_addr[0] = alloc_arena(sizeof(ArcV17DynBaseRaw), 32u);
            ld.up_dyn_cfg_core_addr[1] = alloc_arena(sizeof(ArcV17DynBaseRaw), 32u);
            ld.dn_dyn_cfg_core_addr[0] = alloc_arena(sizeof(ArcV17DynBaseRaw), 32u);
            ld.dn_dyn_cfg_core_addr[1] = alloc_arena(sizeof(ArcV17DynBaseRaw), 32u);
            if (ld.dn_dyn_cfg_core_addr[1] == 0u) {
                return fail("hbm_shared arena exhausted at layer " + std::to_string(l));
            }

            auto encode_pair = [&](bool is_up) -> bool {
                auto& ctrl_cas  = is_up ? ld.up_ctrl_core_addr    : ld.dn_ctrl_core_addr;
                auto& dyn_cas   = is_up ? ld.up_dyn_cfg_core_addr : ld.dn_dyn_cfg_core_addr;
                auto& dyn_cfgs  = is_up ? ld.up_dyn_cfg           : ld.dn_dyn_cfg;
                auto& ctrl_vecs = is_up ? ld.up_ctrl_bytes        : ld.dn_ctrl_bytes;
                const uint32_t slots_ca = is_up ? ld.up_slots_core_addr : ld.dn_slots_core_addr;
                const auto& tbl_cas     = is_up ? up_tier_tbl_ca_ : dn_tier_tbl_ca_;
                const uint32_t va_hi    = is_up ? up_tier_va_hi_  : dn_tier_va_hi_;

                for (uint32_t e = 0u; e < 2u; ++e) {
                    dyn_cfgs[e].a_base_va          = is_up ? cfg_.x_f8_base_va : cfg_.act_f8_base_va;
                    dyn_cfgs[e].c_base_va          = is_up
                                                         ? (cfg_.moe_gu_base_va + (e == 1u ? static_cast<uint64_t>(cfg_.inter) * 2ULL : 0ULL))
                                                         : cfg_.moe_rout_base_va;
                    dyn_cfgs[e].a_row_stride       = is_up ? a_up_stride : a_dn_stride;
                    dyn_cfgs[e].c_row_stride       = is_up ? c_up_stride : c_dn_stride;
                    dyn_cfgs[e].tier_tbl_core_addr = tbl_cas[e];
                    dyn_cfgs[e].tier_va_hi         = va_hi;

                    ::ge::WaveOp9CtrlBlockV4Raw base_v4{};
                    base_v4.abi_version          = 5u;
                    base_v4.struct_size          = ::ge::kBanzArcCtrlBlockBytesV5;
                    base_v4.expert_ids_core_addr = slots_ca;
                    base_v4.expert_tbl_core_addr = 0u;
                    base_v4.num_experts          = cfg_.n_local_experts;
                    base_v4.num_slots            = cfg_.max_wave_slots;
                    base_v4.hbm_min_core_addr    = cfg_.hbm_shared_core_base;
                    base_v4.hbm_max_core_addr    = hbm_max_ca;
                    base_v4.sob_dcore            = cfg_.sob_dcore;
                    base_v4.wait_sob             = 1u;
                    base_v4.sob_id               = cfg_.sob_id;
                    base_v4.sob_target           = 1u;
                    base_v4.flags                = static_cast<uint16_t>(cfg_.enable_telem ? ::ge::kBanzMoeCtrlFlagTelem : 0u);
                    base_v4.wave_nonce           = (l << 8) | (is_up ? 0x10u : 0x20u) | e;
                    base_v4.b_base_va            = is_up ? cfg_.up_weight_base_va : cfg_.dn_weight_base_va;
                    base_v4.expert_stride        = is_up ? cfg_.up_weight_stride  : cfg_.dn_weight_stride;
                    base_v4.b_min_va             = base_v4.b_base_va;
                    base_v4.b_max_va             = base_v4.b_base_va +
                                                   static_cast<uint64_t>(cfg_.n_local_experts) * base_v4.expert_stride;

                    ::ge::WaveMmeOp9ChainSpec spec{};
                    spec.abi_version                 = 5u;
                    spec.use_abi_v5                  = true;
                    spec.ctrl_core_addr              = ctrl_cas[e];
                    spec.eng_ctrl_core_addrs         = ctrl_cas;
                    spec.wave_epoch                  = static_cast<uint8_t>((l * 2u + (is_up ? 0u : 1u)) & 0xFFu);
                    spec.active_slots_hbm_va         = ld.active_slots_core_addr;
                    spec.tier_tmpl_table_va          = tbl_cas[e];
                    spec.v5_flags                    = v5_flags;
                    spec.skip_static_desc_for_v5_dyn = true;
                    spec.even_odd_2mme               = cfg_.even_odd_2mme;
                    spec.wave_loop_single_op9        = true;
                    spec.v5_mid_wave_cfg             = mid_cfg;

                    std::string eerr;
                    if (!::ge::encode_wave_op9_ctrl_block(base_v4, spec, ctrl_vecs[e],
                                                          cfg_.hbm_shared_dev_base, cfg_.hbm_shared_core_base,
                                                          /*slot_meta_core_addr=*/0u, dyn_cas[e], &eerr)) {
                        if (err) *err = "ArcV17WaveBridge: " + eerr;
                        return false;
                    }
                    // Verify exact 128 B ABI v5 layout and wave-loop validator agreement.
                    if (ctrl_vecs[e].size() != ::ge::kBanzArcCtrlBlockStrideV5) return false;
                    uint16_t encoded_flags = 0u;
                    std::memcpy(&encoded_flags, ctrl_vecs[e].data() + 0x26u, sizeof(encoded_flags));
                    if (!::ge::validate_wave_loop_single_op9(spec, encoded_flags, &eerr)) {
                        if (err) *err = "ArcV17WaveBridge: " + eerr;
                        return false;
                    }
                }
                return true;
            };
            if (!encode_pair(/*is_up=*/true) || !encode_pair(/*is_up=*/false)) {
                clear();
                return false;
            }
        }

        arena_bytes_used_ = cursor;
        table_ready_      = true;
        return true;
    }

    // Builds a `WaveMmeOp9ChainSpec` for layer `lid` (Up or Down) ready for `compile_chain_images`
    // when ARC v17 firmware is active; returns `false` if table not built or `lid` out of range.
    bool make_layer_op9_spec(uint32_t lid,
                             bool is_up,
                             const ::ge::MmeDescriptorTemplate* fallback_tmpl,
                             ::ge::WaveMmeOp9ChainSpec& out_spec) const noexcept {
        if (!table_ready_ || lid >= layers_.size()) return false;
        const auto& ld = layers_[lid];
        const auto& ctrl_cas = is_up ? ld.up_ctrl_core_addr : ld.dn_ctrl_core_addr;
        const auto& tbl_cas  = is_up ? up_tier_tbl_ca_      : dn_tier_tbl_ca_;
        out_spec = ::ge::WaveMmeOp9ChainSpec{};
        out_spec.mme_tmpl                    = fallback_tmpl;
        out_spec.abi_version                 = 5u;
        out_spec.use_abi_v5                  = true;
        out_spec.ctrl_core_addr              = ctrl_cas[0];
        out_spec.eng_ctrl_core_addrs         = ctrl_cas;
        out_spec.wave_epoch                  = static_cast<uint8_t>((lid * 2u + (is_up ? 0u : 1u)) & 0xFFu);
        out_spec.active_slots_hbm_va         = ld.active_slots_core_addr;
        out_spec.tier_tmpl_table_va          = tbl_cas[0];
        out_spec.v5_flags                    = (cfg_.enable_telem ? ::ge::kBanzMoeCtrlFlagTelem : 0u) |
                                               ::ge::kBanzMoeCtrlFlagV5EarlyNoop |
                                               ::ge::kBanzMoeCtrlFlagV5DynPatch |
                                               ::ge::kBanzMoeCtrlFlagV5WaveLoop |
                                               (cfg_.even_odd_2mme ? ::ge::kBanzMoeCtrlFlagV5EvenOdd : 0u);
        out_spec.skip_static_desc_for_v5_dyn = true;
        out_spec.even_odd_2mme               = cfg_.even_odd_2mme;
        out_spec.wave_loop_single_op9        = true;
        out_spec.v5_mid_wave_cfg             = (cfg_.mid_wave_split_slot > 0u)
                                                   ? ::ge::pack_v5_mid_wave_cfg(cfg_.mid_wave_sob_id,
                                                                                cfg_.mid_wave_split_slot, true, true)
                                                   : 0u;
        return true;
    }

    // Maps an expert's Tight-M row height to its 2-bit ABI v5 tier index `0..3`.
    uint32_t tier_index_for_m(uint32_t m_rows) const noexcept {
        for (uint32_t t = 0u; t < kArcV17MaxTiers; ++t) {
            if (m_rows <= cfg_.tier_m_rows[t]) return t;
        }
        return kArcV17MaxTiers - 1u;
    }

    bool     table_ready()      const noexcept { return table_ready_; }
    uint32_t arena_bytes_used() const noexcept { return arena_bytes_used_; }
    const ArcV17CompactMoeConfig&     config() const noexcept { return cfg_; }
    const std::vector<ArcV17LayerDesc>& layers() const noexcept { return layers_; }
    const ArcV17DetectResult&         detect_result() const noexcept { return detect_res_; }

    const ArcV17DetectResult& probe_once(const ::ge::DirectScalCard* dev = nullptr,
                                         const char* bin_dir_override = nullptr) {
        if (!probed_) {
            detect_res_ = detect_arc_v17(dev, bin_dir_override);
            probed_     = true;
        }
        return detect_res_;
    }

    void clear() noexcept {
        table_ready_      = false;
        arena_bytes_used_ = 0u;
        layers_.clear();
        for (uint32_t e = 0u; e < 2u; ++e) {
            for (uint32_t t = 0u; t < kArcV17MaxTiers; ++t) {
                up_tier_blobs_[e][t].clear();
                dn_tier_blobs_[e][t].clear();
            }
        }
    }

private:
    ArcV17CompactMoeConfig cfg_{};
    ArcV17DetectResult     detect_res_{};
    bool                   probed_           = false;
    bool                   table_ready_      = false;
    uint32_t               arena_bytes_used_ = 0u;

    std::array<std::array<std::vector<uint8_t>, kArcV17MaxTiers>, 2u> up_tier_blobs_;
    std::array<std::array<std::vector<uint8_t>, kArcV17MaxTiers>, 2u> dn_tier_blobs_;
    std::array<std::array<ArcV17TierEntryRaw, kArcV17MaxTiers>, 2u>   up_tier_tbls_{};
    std::array<std::array<ArcV17TierEntryRaw, kArcV17MaxTiers>, 2u>   dn_tier_tbls_{};
    std::array<uint32_t, 2u> up_tier_tbl_ca_{};
    std::array<uint32_t, 2u> dn_tier_tbl_ca_{};
    uint32_t up_tier_va_hi_ = 0u;
    uint32_t dn_tier_va_hi_ = 0u;
    std::vector<ArcV17LayerDesc> layers_;
};

} // namespace banz::dsv41
