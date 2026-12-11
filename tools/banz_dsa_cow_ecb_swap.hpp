// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Silicon Helpers for Items #18, #20, and #22
// (`tools/banz_dsa_cow_ecb_swap.hpp`).
//
// Strictly clean-room Apache-2.0 C++20 header unifying three Gaudi 2 hardware primitives:
//   - Item #18: MME Hardware RMW BF16 ADD Descriptor Helper (`configure_mme_rmw_bf16_add`,
//               `validate_mme_rmw_chain`, BF16 RNE wave-accumulation oracle).
//               Slot 0 overwrites (`rmw=false`), slots 1..U-1 hardware-accumulate BF16 ADD
//               (`dw[166] = 0x03F0340Du`) directly into Cout0, eliminating separate TPC
//               MoE reduction passes and 8x HBM re-reads.
//   - Item #20: On-Card DSA (>4K..256K ctx) & CoW KDA/GDN ECB Pointer-Swap Planner.
//               Packet-aware Gaudi 2 QMAN scanner locating exact `lo`/`hi` base-address
//               offsets inside MME/TPC Static ECBs so an on-card TPC patcher updates
//               sparse KV tile & CoW slot VAs in HBM without breaking `merge_mla_seg`
//               or forcing per-layer host flushes.
//   - Item #22: Gaudi 2 MME Native FP8 Exponent-Bias Folding Helper.
//               Decomposes arbitrary positive FP32 scales `(s_a, s_b)` into
//               `(bias_a, bias_b, residual_mantissa)` within Gaudi 2 E4M3 bias range
//               (`0..31`, default `7` or `15`), proving exact numerical equivalence
//               across `1e-6 .. 1e6` dynamic range with zero underflow/overflow.

#pragma once

#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::silicon {

// ============================================================================
// ITEM #18: Gaudi 2 MME Hardware RMW BF16 ADD Descriptor Helper
//   Verified against `engine/include/banz/mme_cache.hpp` &
//   `engine/src/native_mme_desc.cpp`:
//     - dw[0..1]  (reg 0xB008/0xB00C): baseAddrCOut1
//     - dw[2..3]  (reg 0xB010/0xB014): baseAddrCOut0
//     - dw[4..5]  (reg 0xB018/0xB01C): baseAddrA
//     - dw[6..7]  (reg 0xB020/0xB024): baseAddrB
//     - dw[10]    (reg 0xB030):        _MmeHeader low word
//         bit 22     : storeEn0 (`kGaudi2MmeHeaderStoreEn0Mask`)
//         bit 23     : storeEn1 (`kGaudi2MmeHeaderStoreEn1Mask`)
//         bits 27:24 : dtype_in_hw  (9 = BF16, 12 = FP8_143, 13 = FP8_152)
//         bits 31:28 : dtype_out_hw (9 = BF16, 10 = FP32)
//     - dw[164]   (reg 0xB298):        ARCH_NON_TENSOR_END_FP8_BIAS
//     - dw[166]   (reg 0xB2A0):        ARCH_NON_TENSOR_END_USER_DATA
//         0x03F0340Du = BF16 ADD RNE (first=0xD, steady=0xD, mask=0x3F)
//         0x00000000u = overwrite (RMW disabled)
// ============================================================================

inline constexpr size_t   kMmeDescDwords           = ::ge::kGaudi2MmeDescDwords;          // 182
inline constexpr uint32_t kMmeDwCout1Lo            = 0u;
inline constexpr uint32_t kMmeDwCout0Lo            = 2u;
inline constexpr uint32_t kMmeDwALo                = 4u;
inline constexpr uint32_t kMmeDwBLo                = 6u;
inline constexpr uint32_t kMmeDwHeaderLo           = ::ge::kGaudi2MmeHeaderLowDwordIdx;   // 10
inline constexpr uint32_t kMmeDwFp8Bias            = ::ge::kGaudi2MmeFp8BiasDwordIdx;     // 164
inline constexpr uint32_t kMmeDwUserData           = ::ge::kGaudi2MmeUserDataDwordIdx;    // 166
inline constexpr uint32_t kMmeHeaderStoreEn0Mask   = ::ge::kGaudi2MmeHeaderStoreEn0Mask;  // 1u << 22
inline constexpr uint32_t kMmeHeaderStoreEn1Mask   = ::ge::kGaudi2MmeHeaderStoreEn1Mask;  // 1u << 23
inline constexpr uint32_t kMmeHeaderDtOutShift     = 28u;
inline constexpr uint32_t kMmeHeaderDtOutMask      = 0xFu << 28;
inline constexpr uint8_t  kMmeHwDtypeBf16          = 9u;
inline constexpr uint32_t kMmeUserDataRmwBf16Add   = ::ge::kGaudi2MmeUserDataRmwBf16Add;  // 0x03F0340Du
inline constexpr uint32_t kMmeUserDataOverwrite    = 0u;

[[nodiscard]] inline uint64_t read_mme_desc_u64(const uint32_t desc[kMmeDescDwords],
                                                uint32_t lo_dw_idx) noexcept {
    if (!desc || lo_dw_idx + 1u >= kMmeDescDwords) return 0ULL;
    return static_cast<uint64_t>(desc[lo_dw_idx]) |
           (static_cast<uint64_t>(desc[lo_dw_idx + 1u]) << 32);
}

inline void write_mme_desc_u64(uint32_t desc[kMmeDescDwords],
                               uint32_t lo_dw_idx,
                               uint64_t val) noexcept {
    if (!desc || lo_dw_idx + 1u >= kMmeDescDwords) return;
    desc[lo_dw_idx]      = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    desc[lo_dw_idx + 1u] = static_cast<uint32_t>(val >> 32);
}

[[nodiscard]] inline bool mme_desc_has_store_en0(const uint32_t desc[kMmeDescDwords]) noexcept {
    return desc != nullptr && ((desc[kMmeDwHeaderLo] & kMmeHeaderStoreEn0Mask) != 0u);
}

[[nodiscard]] inline bool mme_desc_has_store_en1(const uint32_t desc[kMmeDescDwords]) noexcept {
    return desc != nullptr && ((desc[kMmeDwHeaderLo] & kMmeHeaderStoreEn1Mask) != 0u);
}

[[nodiscard]] inline uint8_t mme_desc_dtype_out_hw(const uint32_t desc[kMmeDescDwords]) noexcept {
    if (!desc) return 0u;
    return static_cast<uint8_t>((desc[kMmeDwHeaderLo] & kMmeHeaderDtOutMask) >> kMmeHeaderDtOutShift);
}

[[nodiscard]] inline bool mme_desc_is_rmw_bf16_add(const uint32_t desc[kMmeDescDwords]) noexcept {
    return desc != nullptr && (desc[kMmeDwUserData] == kMmeUserDataRmwBf16Add);
}

// Configures Gaudi 2 MME hardware AXI RMW BF16 ADD on a 182-dword descriptor.
// Fail-closed guarantees when `enable_rmw == true`:
//   - `desc` must be non-null
//   - `storeEn0` (dw[10] bit 22) must be enabled (cannot RMW-accumulate a non-storing K-split slice)
//   - `dtype_out_hw` in dw[10][31:28] MUST strictly be BF16 (9) (rejects unset 0 and FP32/etc.)
// When `enable_rmw == false`, clears `dw[166]` to 0 (overwrite mode for slot 0).
[[nodiscard]] inline bool configure_mme_rmw_bf16_add(uint32_t desc[kMmeDescDwords],
                                                     bool enable_rmw) noexcept {
    if (!desc) return false;
    if (!enable_rmw) {
        desc[kMmeDwUserData] = kMmeUserDataOverwrite;
        return true;
    }
    if (!mme_desc_has_store_en0(desc)) {
        return false;
    }
    const uint8_t dt_out = mme_desc_dtype_out_hw(desc);
    if (dt_out != kMmeHwDtypeBf16) {
        return false;
    }
    desc[kMmeDwUserData] = kMmeUserDataRmwBf16Add;
    return true;
}

[[nodiscard]] inline bool configure_mme_rmw_bf16_add(
    std::array<uint32_t, kMmeDescDwords>& desc,
    bool enable_rmw) noexcept {
    return configure_mme_rmw_bf16_add(desc.data(), enable_rmw);
}

struct MmeRmwChainValidation {
    bool     valid                    = false;
    uint32_t wave_len                 = 0u;
    uint64_t common_cout0_va          = 0ULL;
    uint32_t overwrite_slots          = 0u;
    uint32_t rmw_add_slots            = 0u;
    double   hbm_reduce_reads_saved_x = 1.0; // U experts -> eliminates separate U-way TPC reduce read!
    std::string error;
};

// Validates a MoE expert wave-accumulation MME descriptor chain of length U >= 1:
//   - Slot 0:     MUST overwrite (`rmw == false`, `dw[166] == 0u`) to initialize Cout0 cleanly
//   - Slots 1..U-1: MUST hardware-accumulate (`rmw == true`, `dw[166] == 0x03F0340Du`)
//   - All slots:  MUST have `storeEn0 == 1`, strictly BF16 output dtype (`dt_out == 9`),
//                 identical non-zero `baseAddrCOut0` (matching `expected_cout0_va` if non-zero),
//                 and consistent `storeEn1` + identical non-zero `baseAddrCOut1` when `storeEn1 == 1`.
[[nodiscard]] inline MmeRmwChainValidation validate_mme_rmw_chain(
    const std::vector<std::array<uint32_t, kMmeDescDwords>>& chain,
    uint64_t expected_cout0_va = 0ULL) {
    MmeRmwChainValidation out{};
    auto fail = [&](std::string msg) -> MmeRmwChainValidation {
        out.valid = false;
        out.error = std::move(msg);
        return out;
    };

    if (chain.empty()) {
        return fail("MME RMW chain is empty");
    }

    uint64_t ref_cout0 = expected_cout0_va;
    const bool ref_store_en1 = mme_desc_has_store_en1(chain[0].data());
    uint64_t ref_cout1 = 0ULL;
    for (size_t i = 0u; i < chain.size(); ++i) {
        const uint32_t* d = chain[i].data();
        if (!mme_desc_has_store_en0(d)) {
            return fail("slot " + std::to_string(i) + " missing storeEn0 (dw[10] bit 22)");
        }
        const uint8_t dt_out = mme_desc_dtype_out_hw(d);
        if (dt_out != kMmeHwDtypeBf16) {
            return fail("slot " + std::to_string(i) + " dtype_out_hw is not strictly BF16 (expected 9)");
        }
        const uint64_t cout0 = read_mme_desc_u64(d, kMmeDwCout0Lo);
        if (cout0 == 0ULL) {
            return fail("slot " + std::to_string(i) + " has zero baseAddrCOut0");
        }
        if (ref_cout0 == 0ULL) {
            ref_cout0 = cout0;
        } else if (cout0 != ref_cout0) {
            return fail("slot " + std::to_string(i) + " baseAddrCOut0 mismatches chain target");
        }
        const bool store_en1 = mme_desc_has_store_en1(d);
        if (store_en1 != ref_store_en1) {
            return fail("slot " + std::to_string(i) + " storeEn1 disagrees with slot 0");
        }
        if (store_en1) {
            const uint64_t cout1 = read_mme_desc_u64(d, kMmeDwCout1Lo);
            if (cout1 == 0ULL) {
                return fail("slot " + std::to_string(i) + " has storeEn1=1 with zero baseAddrCOut1");
            }
            if (ref_cout1 == 0ULL) {
                ref_cout1 = cout1;
            } else if (cout1 != ref_cout1) {
                return fail("slot " + std::to_string(i) + " baseAddrCOut1 mismatches chain target");
            }
        }

        const uint32_t ud = d[kMmeDwUserData];
        if (i == 0u) {
            if (ud != kMmeUserDataOverwrite) {
                return fail("slot 0 must overwrite (rmw=false, dw[166]==0) to avoid stale HBM data");
            }
            ++out.overwrite_slots;
        } else {
            if (ud != kMmeUserDataRmwBf16Add) {
                return fail("slot " + std::to_string(i) +
                            " must enable RMW BF16 ADD (dw[166]==0x03F0340D)");
            }
            ++out.rmw_add_slots;
        }
    }

    out.valid                    = true;
    out.wave_len                 = static_cast<uint32_t>(chain.size());
    out.common_cout0_va          = ref_cout0;
    out.hbm_reduce_reads_saved_x = static_cast<double>(chain.size());
    return out;
}

// Software BF16 RNE conversion helpers for exact Item #18 wave-accumulation oracle.
[[nodiscard]] inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

[[nodiscard]] inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Emulates Gaudi 2 MME hardware RMW BF16 ADD RNE across `expert_outputs[0..U-1]`:
//   - Slot 0 overwrites `out` (ignores any pre-existing garbage in `out`)
//   - Slots 1..U-1 perform `out[j] = bf16_rne(bf16_to_f32(out[j]) + bf16_to_f32(expert[i][j]))`.
inline bool emulate_mme_rmw_bf16_wave(
    const std::vector<std::vector<uint16_t>>& expert_outputs,
    std::vector<uint16_t>& out_bf16) {
    if (expert_outputs.empty() || expert_outputs[0].empty()) return false;
    const size_t n = expert_outputs[0].size();
    for (const auto& e : expert_outputs) {
        if (e.size() != n) return false;
    }
    out_bf16 = expert_outputs[0]; // Slot 0 overwrite
    for (size_t s = 1u; s < expert_outputs.size(); ++s) {
        for (size_t j = 0u; j < n; ++j) {
            const float sum = bf16_to_f32(out_bf16[j]) + bf16_to_f32(expert_outputs[s][j]);
            out_bf16[j] = f32_to_bf16_rne(sum);
        }
    }
    return true;
}

// ============================================================================
// ITEM #20: On-Card DSA (>4K..256K ctx) & CoW KDA/GDN ECB Pointer-Swap Planner
// ============================================================================

inline constexpr uint32_t kDsaSparseCtxMinTokens = 4096u;   // Strictly > 4K uses DSA sparse KV
inline constexpr uint32_t kDsaSparseCtxMaxTokens = 262144u; // Up to 256K context

inline constexpr uint16_t kTpcTensorBaseReg0     = ::ge::kRegTpcTensor0Base; // 0xB5DC
inline constexpr uint16_t kTpcTensorRegStride    = 0x50u;                    // 80 bytes per tensor
inline constexpr uint32_t kTpcMaxTensors         = 16u;
inline constexpr uint16_t kMmeBaseCout1LoReg     = ::ge::kRegMmeBaseAddrCout1Lo; // 0xB008
inline constexpr uint16_t kMmeBaseCout0LoReg     = 0xB010u;
inline constexpr uint16_t kMmeBaseALoReg         = 0xB018u;
inline constexpr uint16_t kMmeBaseBLoReg         = 0xB020u;

enum class EcbPointerSwapKind : uint8_t {
    DsaSparseKvTile = 0u, // Sparse KV tile VA for long-ctx DSA (>4K..256K)
    CowKdaStateIn   = 1u, // CoW recurrent KDA state input base VA
    CowKdaStateOut  = 2u, // CoW recurrent KDA state output base VA
    CowGdnConvState = 3u, // CoW GDN conv/state slot base VA
    MmeTensorBase   = 4u, // MME baseAddrA / B / Cout0 / Cout1 VA
};

// Descriptor registered by the host when compiling a Static ECB so the scanner
// matches exact placeholder/initial 64-bit VAs inside QMAN register writes.
struct TrackedPointerRange {
    EcbPointerSwapKind kind           = EcbPointerSwapKind::DsaSparseKvTile;
    uint16_t           logical_id     = 0u;    // Tile index or CoW slot / seq ID
    uint32_t           layer_id       = 0u;
    uint64_t           initial_va     = 0ULL;  // Exact 64-bit VA baked into template ECB
    uint64_t           va_span_bytes  = 0ULL;  // 0 = exact match; >0 = [initial_va, initial_va+span)
};

// Compact 24-byte HBM-resident patch table entry consumed by an on-card TPC
// ECB patcher kernel (writes ONLY `lo` and `hi` payload dwords inside the ECB).
struct OnCardEcbPatchEntry {
    uint32_t           ecb_byte_offset_lo = 0u; // Byte offset of 32-bit VA low dword in ECB
    uint32_t           ecb_byte_offset_hi = 0u; // Byte offset of 32-bit VA high dword in ECB
    uint16_t           logical_id         = 0u; // DSA tile ID or CoW slot ID
    uint16_t           reg_offset_lo      = 0u; // Verified Gaudi 2 QMAN register offset
    uint32_t           layer_id           = 0u;
    EcbPointerSwapKind kind               = EcbPointerSwapKind::DsaSparseKvTile;
    uint8_t            engine_is_mme      = 0u; // 0 = TPC, 1 = MME
    uint16_t           reserved           = 0u;
    uint64_t           delta_from_base    = 0ULL; // Preserved sub-range offset when va_span_bytes > 0
};

struct OnCardEcbSwapPlan {
    bool                             valid                 = false;
    bool                             merge_mla_seg_intact  = false; // True when zero control packets altered
    uint32_t                         context_tokens        = 0u;
    uint32_t                         scanned_packets       = 0u;
    uint32_t                         dsa_tile_entries      = 0u;
    uint32_t                         cow_slot_entries      = 0u;
    uint32_t                         mme_base_entries      = 0u;
    size_t                           ecb_total_bytes       = 0u;
    std::vector<OnCardEcbPatchEntry> entries;
    std::string                      error;
};

namespace detail {

[[nodiscard]] inline uint32_t load_le32(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

// Packet-length decoder matching Gaudi 2 `gaudi2_packets.h` & `chained_step_ecb.cpp:940`.
[[nodiscard]] inline std::optional<uint32_t> qman_packet_bytes(const uint8_t* p,
                                                               size_t rem) noexcept {
    if (!p || rem < 8u) return std::nullopt;
    const uint32_t w0 = load_le32(p + 0u);
    const uint32_t w1 = load_le32(p + 4u);
    const uint32_t op = (w1 >> 24u) & 0x1Fu;
    uint64_t bytes = 0ULL;
    switch (op) {
        case 0x01u: // PACKET_WREG_32
        case 0x04u: // PACKET_MSG_SHORT
        case 0x06u: // PACKET_REPEAT
        case 0x08u: // PACKET_FENCE
        case 0x0Au: // PACKET_NOP
        case 0x0Bu: // PACKET_STOP
        case 0x0Cu: // PACKET_ARB_POINT
        case 0x0Du: // PACKET_WAIT
        case 0x12u: // PACKET_WREG_64_SHORT
            bytes = 8ULL;
            break;
        case 0x03u: // PACKET_MSG_LONG
        case 0x05u: // PACKET_CP_DMA
        case 0x07u: // PACKET_MSG_PROT
        case 0x0Fu: // PACKET_LOAD_AND_EXE
        case 0x13u: // PACKET_WREG_64_LONG
            bytes = 16ULL;
            break;
        case 0x09u: // PACKET_LIN_DMA
        case 0x0Eu: // PACKET_CB_LIST
            bytes = 24ULL;
            break;
        case 0x02u: // PACKET_WREG_BULK (8 + 8 * size64)
        case 0x10u: // PACKET_WRITE_ARC_STREAM
            bytes = 8ULL + static_cast<uint64_t>(w0 & 0xFFFFu) * 8ULL;
            break;
        default:
            return std::nullopt;
    }
    if (bytes > rem || bytes > std::numeric_limits<uint32_t>::max()) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(bytes);
}

// Maps a verified Gaudi 2 TPC tensor `base_addr_low` (0xB5DC + t*0x50, slots 0..15) or
// MME tensor `baseAddr{Cout1,Cout0,A,B}_lo` (0xB008/0xB010/0xB018/0xB020, slots 16..19)
// to a compact fixed slot index in [0..19], or -1 for any other register.
[[nodiscard]] inline int base_addr_lo_slot(uint16_t reg, bool& out_is_mme) noexcept {
    if (reg == kMmeBaseCout1LoReg) { out_is_mme = true; return 16; }
    if (reg == kMmeBaseCout0LoReg) { out_is_mme = true; return 17; }
    if (reg == kMmeBaseALoReg)     { out_is_mme = true; return 18; }
    if (reg == kMmeBaseBLoReg)     { out_is_mme = true; return 19; }
    if (reg >= kTpcTensorBaseReg0) {
        const uint32_t diff = static_cast<uint32_t>(reg - kTpcTensorBaseReg0);
        if ((diff % kTpcTensorRegStride) == 0u) {
            const uint32_t slot = diff / kTpcTensorRegStride;
            if (slot < kTpcMaxTensors) {
                out_is_mme = false;
                return static_cast<int>(slot);
            }
        }
    }
    out_is_mme = false;
    return -1;
}

// Returns true if `reg` is a verified Gaudi 2 TPC tensor `base_addr_low` (0xB5DC + t*0x50)
// or MME tensor `baseAddr{Cout1,Cout0,A,B}_lo` (0xB008/0xB010/0xB018/0xB020).
[[nodiscard]] inline bool is_base_addr_lo_reg(uint16_t reg, bool& out_is_mme) noexcept {
    return base_addr_lo_slot(reg, out_is_mme) >= 0;
}

} // namespace detail

// Convenience Gaudi 2 QMAN builders for constructing/testing Static ECB payloads.
inline void append_qman_wreg32(std::vector<uint8_t>& buf, uint16_t reg, uint32_t val) {
    const size_t off = buf.size();
    buf.resize(off + 8u);
    detail::store_le32(buf.data() + off + 0u, val);
    detail::store_le32(buf.data() + off + 4u,
                       (static_cast<uint32_t>(reg) << 8u) | (0x01u << 24u));
}

inline void append_qman_wreg_bulk(std::vector<uint8_t>& buf,
                                  uint16_t start_reg,
                                  const uint32_t* dwords,
                                  size_t num_dwords) {
    // Gaudi 2 WREG_BULK encodes size in 64-bit qwords; pad odd dword with 0 if needed.
    const size_t qwords = (num_dwords + 1u) / 2u;
    const size_t off = buf.size();
    buf.resize(off + 8u + qwords * 8u, 0u);
    detail::store_le32(buf.data() + off + 0u, static_cast<uint32_t>(qwords & 0xFFFFu));
    detail::store_le32(buf.data() + off + 4u,
                       (static_cast<uint32_t>(start_reg) << 8u) | (0x02u << 24u));
    for (size_t i = 0u; i < num_dwords; ++i) {
        detail::store_le32(buf.data() + off + 8u + i * 4u, dwords[i]);
    }
}

inline void append_qman_nop(std::vector<uint8_t>& buf) {
    const size_t off = buf.size();
    buf.resize(off + 8u, 0u);
    detail::store_le32(buf.data() + off + 4u, (0x0Au << 24u));
}

// Matches Gaudi 2 `QmanPacketFence` (`scal_packets.hpp:369-382`):
//   w0[3:0]   = dec_val
//   w0[23:16] = target_val
//   w0[31:30] = fence_id (0..3)
//   w1[28:24] = opcode 0x08 (PACKET_FENCE)
inline void append_qman_fence(std::vector<uint8_t>& buf,
                              uint8_t fence_id,
                              uint8_t target_val,
                              uint8_t dec_val = 1u) {
    const size_t off = buf.size();
    buf.resize(off + 8u, 0u);
    const uint32_t w0 = (static_cast<uint32_t>(dec_val) & 0xFu) |
                        ((static_cast<uint32_t>(target_val) & 0xFFu) << 16u) |
                        ((static_cast<uint32_t>(fence_id) & 0x3u) << 30u);
    detail::store_le32(buf.data() + off + 0u, w0);
    detail::store_le32(buf.data() + off + 4u, (0x08u << 24u));
}

// Scans a Gaudi 2 MME/TPC Static ECB packet-by-packet to locate every 64-bit
// `(lo, hi)` base-address descriptor matching `tracked` DSA sparse KV tiles
// (`>4K..256K` ctx) and CoW KDA/GDN slot base VAs.
// Never false-matches inside SRF payloads, opcodes, or FENCE/NOP packets.
// Preserves `merge_mla_seg` because zero control packets are modified or split.
[[nodiscard]] inline OnCardEcbSwapPlan scan_ecb_for_pointer_swaps(
    const uint8_t* ecb_bytes,
    size_t ecb_len,
    const std::vector<TrackedPointerRange>& tracked,
    uint32_t context_tokens) {
    OnCardEcbSwapPlan plan{};
    plan.context_tokens  = context_tokens;
    plan.ecb_total_bytes = ecb_len;

    auto fail = [&](std::string msg) -> OnCardEcbSwapPlan {
        plan.valid = false;
        plan.error = std::move(msg);
        return plan;
    };

    if (!ecb_bytes || ecb_len == 0u || (ecb_len % 8u) != 0u) {
        return fail("ECB buffer must be non-empty and 8-byte aligned");
    }
    if (ecb_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("ECB buffer length exceeds UINT32_MAX bytes");
    }
    if (context_tokens > kDsaSparseCtxMaxTokens) {
        return fail("context_tokens exceeds 256K DSA ceiling");
    }

    // Check if any tracked entry requests DSA sparse KV tiles while ctx <= 4K.
    bool has_dsa_tracked = false;
    for (const auto& t : tracked) {
        if (t.initial_va == 0ULL) {
            return fail("tracked pointer range has zero initial_va");
        }
        if (t.kind == EcbPointerSwapKind::DsaSparseKvTile) {
            has_dsa_tracked = true;
        }
    }
    if (has_dsa_tracked && context_tokens <= kDsaSparseCtxMinTokens) {
        return fail("DSA sparse KV tile swap applies strictly to >4K..256K context");
    }

    struct PendingLo {
        bool     valid   = false;
        bool     is_mme  = false;
        uint32_t lo_val  = 0u;
        uint32_t lo_off  = 0u;
    };
    // Stack-allocated pending `lo` table (16 TPC tensors + 4 MME bases = 20 slots; zero heap churn).
    std::array<PendingLo, 20u> pending_lo{};

    auto try_match_pair = [&](uint16_t lo_reg,
                              uint32_t lo_off,
                              uint32_t hi_off,
                              uint32_t lo_val,
                              uint32_t hi_val,
                              bool is_mme) {
        const uint64_t va = static_cast<uint64_t>(lo_val) | (static_cast<uint64_t>(hi_val) << 32);
        if (va == 0ULL) return;
        for (const auto& t : tracked) {
            bool matched = false;
            uint64_t delta = 0ULL;
            if (t.va_span_bytes == 0ULL) {
                matched = (va == t.initial_va);
            } else if (va >= t.initial_va && (va - t.initial_va) < t.va_span_bytes) {
                matched = true;
                delta = va - t.initial_va;
            }
            if (matched) {
                OnCardEcbPatchEntry e{};
                e.ecb_byte_offset_lo = lo_off;
                e.ecb_byte_offset_hi = hi_off;
                e.logical_id         = t.logical_id;
                e.reg_offset_lo      = lo_reg;
                e.layer_id           = t.layer_id;
                e.kind               = t.kind;
                e.engine_is_mme      = is_mme ? 1u : 0u;
                e.delta_from_base    = delta;
                plan.entries.push_back(e);

                switch (t.kind) {
                    case EcbPointerSwapKind::DsaSparseKvTile: ++plan.dsa_tile_entries; break;
                    case EcbPointerSwapKind::CowKdaStateIn:
                    case EcbPointerSwapKind::CowKdaStateOut:
                    case EcbPointerSwapKind::CowGdnConvState: ++plan.cow_slot_entries; break;
                    case EcbPointerSwapKind::MmeTensorBase:   ++plan.mme_base_entries; break;
                }
                break; // Match first registered rule per descriptor pair
            }
        }
    };

    size_t pos = 0u;
    while (pos < ecb_len) {
        const auto sz_opt = detail::qman_packet_bytes(ecb_bytes + pos, ecb_len - pos);
        if (!sz_opt.has_value() || *sz_opt == 0u) {
            return fail("malformed or truncated QMAN packet at byte offset " + std::to_string(pos));
        }
        const uint32_t pkt_sz = *sz_opt;
        const uint32_t w0     = detail::load_le32(ecb_bytes + pos + 0u);
        const uint32_t w1     = detail::load_le32(ecb_bytes + pos + 4u);
        const uint32_t op     = (w1 >> 24u) & 0x1Fu;
        const uint16_t reg    = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);

        if (op == 0x01u) { // PACKET_WREG_32
            bool is_mme = false;
            const int slot = detail::base_addr_lo_slot(reg, is_mme);
            if (slot >= 0) {
                pending_lo[static_cast<size_t>(slot)] = PendingLo{true, is_mme, w0, static_cast<uint32_t>(pos)};
            } else if (reg >= 4u) {
                const uint16_t lo_reg = static_cast<uint16_t>(reg - 4u);
                bool lo_is_mme = false;
                const int lo_slot = detail::base_addr_lo_slot(lo_reg, lo_is_mme);
                if (lo_slot >= 0) {
                    auto& pl = pending_lo[static_cast<size_t>(lo_slot)];
                    if (pl.valid) {
                        try_match_pair(lo_reg, pl.lo_off, static_cast<uint32_t>(pos),
                                       pl.lo_val, w0, pl.is_mme);
                        pl.valid = false;
                    }
                }
            }
        } else if (op == 0x02u) { // PACKET_WREG_BULK
            const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
            for (uint32_t j = 0u; j < ndw; ++j) {
                const uint32_t r32 = static_cast<uint32_t>(reg) + j * 4u;
                if (r32 > 0xFFFFu) break;
                const uint32_t off_j = static_cast<uint32_t>(pos + 8u + static_cast<size_t>(j) * 4u);
                const uint32_t val_j = detail::load_le32(ecb_bytes + off_j);

                // P0-3: Check pending `lo` FIRST (matches Direct-SCAL's `WREG_32(tbase, lo)` +
                // `WREG_BULK(tbase+4, hi, padding, config, ...)` TPC tensor pattern!).
                if (r32 >= 4u) {
                    const uint16_t prev_lo_reg = static_cast<uint16_t>(r32 - 4u);
                    bool prev_is_mme = false;
                    const int prev_slot = detail::base_addr_lo_slot(prev_lo_reg, prev_is_mme);
                    if (prev_slot >= 0) {
                        auto& pl = pending_lo[static_cast<size_t>(prev_slot)];
                        if (pl.valid) {
                            try_match_pair(prev_lo_reg, pl.lo_off, off_j,
                                           pl.lo_val, val_j, pl.is_mme);
                            pl.valid = false;
                            continue;
                        }
                    }
                }

                const uint16_t r_lo = static_cast<uint16_t>(r32);
                bool is_mme = false;
                const int lo_slot = detail::base_addr_lo_slot(r_lo, is_mme);
                if (lo_slot >= 0) {
                    if (j + 1u < ndw && r32 <= 0xFFFBu) {
                        const uint32_t off_hi = off_j + 4u;
                        const uint32_t v_hi   = detail::load_le32(ecb_bytes + off_hi);
                        try_match_pair(r_lo, off_j, off_hi, val_j, v_hi, is_mme);
                        pending_lo[static_cast<size_t>(lo_slot)].valid = false;
                        ++j; // Consumed (lo, hi) pair inside this WREG_BULK
                    } else {
                        // WREG_BULK ends on a `lo` register: save for next packet's `hi`!
                        pending_lo[static_cast<size_t>(lo_slot)] = PendingLo{true, is_mme, val_j, off_j};
                    }
                }
            }
        }

        ++plan.scanned_packets;
        pos += pkt_sz;
    }

    plan.valid                = true;
    plan.merge_mla_seg_intact = true;
    return plan;
}

inline constexpr uint32_t kWildcardLayerId = 0xFFFFu;

// Dynamic per-step pointer swap request for one `(layer_id, kind, logical_id)` target.
// `layer_id == kWildcardLayerId` matches any layer that does not have a more specific binding.
struct PointerSwapBinding {
    EcbPointerSwapKind kind        = EcbPointerSwapKind::DsaSparseKvTile;
    uint16_t           logical_id  = 0u;
    uint64_t           new_base_va = 0ULL;
    uint32_t           layer_id    = kWildcardLayerId;
};

struct EcbSwapApplyResult {
    bool     ok                   = false;
    bool     merge_mla_seg_intact = false;
    uint32_t patched_entries      = 0u;
    std::string error;
};

// Coalesced 8-byte aligned dirty byte range inside a Static ECB image for minimal H2D uploads.
struct DirtyByteSpan {
    uint32_t offset = 0u;
    uint32_t bytes  = 0u;
};

// Computes sorted, non-overlapping, 8-byte aligned dirty spans covering EVERY patched `(lo, hi)`
// dword in `plan`, coalescing gaps `<= gap_threshold_bytes` and collapsing to a single tight
// bounding span if more than `max_spans` spans remain (bounding PDMA round-trip overhead).
[[nodiscard]] inline std::vector<DirtyByteSpan> compute_ecb_dirty_spans(
    const OnCardEcbSwapPlan& plan,
    uint32_t gap_threshold_bytes = (256u << 10),
    size_t max_spans = 8u) {
    std::vector<DirtyByteSpan> out;
    if (!plan.valid || plan.entries.empty() || plan.ecb_total_bytes == 0u ||
        plan.ecb_total_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return out;
    }
    const uint32_t ecb_lim = static_cast<uint32_t>(plan.ecb_total_bytes);
    std::vector<std::pair<uint32_t, uint32_t>> raw;
    raw.reserve(plan.entries.size() * 2u);
    auto push_dw = [&](uint32_t off) {
        if ((off & 3u) != 0u || off > ecb_lim || ecb_lim - off < 4u) return;
        const uint32_t s = off & ~7u;
        uint32_t e = (off + 4u + 7u) & ~7u;
        if (e > ecb_lim) e = ecb_lim;
        if (e > s) raw.emplace_back(s, e);
    };
    for (const auto& e : plan.entries) {
        push_dw(e.ecb_byte_offset_lo);
        push_dw(e.ecb_byte_offset_hi);
    }
    if (raw.empty()) return out;
    std::sort(raw.begin(), raw.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    merged.reserve(std::min<size_t>(raw.size(), max_spans + 2u));
    merged.push_back(raw[0]);
    for (size_t i = 1u; i < raw.size(); ++i) {
        auto& cur = merged.back();
        if (raw[i].first <= cur.second ||
            (raw[i].first - cur.second) <= gap_threshold_bytes) {
            if (raw[i].second > cur.second) cur.second = raw[i].second;
        } else {
            merged.push_back(raw[i]);
        }
    }
    if (max_spans > 0u && merged.size() > max_spans) {
        const uint32_t s = merged.front().first;
        const uint32_t e = merged.back().second;
        out.push_back(DirtyByteSpan{s, e - s});
        return out;
    }
    out.reserve(merged.size());
    for (const auto& m : merged) {
        out.push_back(DirtyByteSpan{m.first, m.second - m.first});
    }
    return out;
}

namespace detail {

[[nodiscard]] inline uint64_t swap_binding_key(uint32_t layer_id,
                                               EcbPointerSwapKind kind,
                                               uint16_t logical_id) noexcept {
    return (static_cast<uint64_t>(layer_id) << 32u) |
           (static_cast<uint64_t>(kind) << 16u) |
           static_cast<uint64_t>(logical_id);
}

[[nodiscard]] inline bool lookup_swap_binding_small(
    const std::vector<PointerSwapBinding>& bindings,
    uint32_t layer_id,
    EcbPointerSwapKind kind,
    uint16_t logical_id,
    uint64_t& out_base_va) noexcept {
    for (size_t i = bindings.size(); i-- > 0u; ) {
        const auto& b = bindings[i];
        if (b.layer_id == layer_id && b.kind == kind && b.logical_id == logical_id) {
            out_base_va = b.new_base_va;
            return true;
        }
    }
    if (layer_id != kWildcardLayerId) {
        for (size_t i = bindings.size(); i-- > 0u; ) {
            const auto& b = bindings[i];
            if (b.layer_id == kWildcardLayerId && b.kind == kind && b.logical_id == logical_id) {
                out_base_va = b.new_base_va;
                return true;
            }
        }
    }
    return false;
}

} // namespace detail

// Pure read-only Pass-1 validator for `apply_oncard_ecb_swap_plan`: verifies plan validity,
// ECB bounds, alignment, and 64-bit VA wraparound across ALL entries without mutating any bytes
// or heap-allocating on small binding lists (<= 8 bindings).
[[nodiscard]] inline EcbSwapApplyResult validate_oncard_ecb_swap_plan(
    size_t ecb_len,
    const OnCardEcbSwapPlan& plan,
    const std::vector<PointerSwapBinding>& bindings) {
    EcbSwapApplyResult res{};
    auto fail = [&](std::string msg) -> EcbSwapApplyResult {
        res.ok = false;
        res.error = std::move(msg);
        return res;
    };

    if (!plan.valid || ecb_len != plan.ecb_total_bytes ||
        ecb_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("invalid plan or mismatched ECB buffer length");
    }

    const bool use_map = (bindings.size() > 8u);
    std::unordered_map<uint64_t, uint64_t> bind_map;
    if (use_map) bind_map.reserve(bindings.size() * 2u + 1u);
    for (const auto& b : bindings) {
        if (b.new_base_va == 0ULL) {
            return fail("PointerSwapBinding has zero new_base_va");
        }
        if ((b.new_base_va & 0x7Fu) != 0ULL) {
            return fail("PointerSwapBinding new_base_va must be 128B aligned");
        }
        if (use_map) {
            bind_map[detail::swap_binding_key(b.layer_id, b.kind, b.logical_id)] = b.new_base_va;
        }
    }

    for (const auto& e : plan.entries) {
        if ((e.ecb_byte_offset_lo & 3u) != 0u || (e.ecb_byte_offset_hi & 3u) != 0u ||
            static_cast<size_t>(e.ecb_byte_offset_lo) + 4u > ecb_len ||
            static_cast<size_t>(e.ecb_byte_offset_hi) + 4u > ecb_len) {
            return fail("patch entry byte offset out of ECB bounds or unaligned");
        }
        uint64_t base_va = 0ULL;
        bool matched = false;
        if (!use_map) {
            matched = detail::lookup_swap_binding_small(bindings, e.layer_id, e.kind, e.logical_id, base_va);
        } else {
            auto it = bind_map.find(detail::swap_binding_key(e.layer_id, e.kind, e.logical_id));
            if (it == bind_map.end() && e.layer_id != kWildcardLayerId) {
                it = bind_map.find(detail::swap_binding_key(kWildcardLayerId, e.kind, e.logical_id));
            }
            if (it != bind_map.end()) {
                base_va = it->second;
                matched = true;
            }
        }
        if (!matched) continue;
        if (e.delta_from_base > std::numeric_limits<uint64_t>::max() - base_va) {
            return fail("64-bit VA wraparound when adding delta_from_base");
        }
        ++res.patched_entries;
    }

    res.ok                   = true;
    res.merge_mla_seg_intact = plan.merge_mla_seg_intact;
    return res;
}

// CPU mirror of the on-card TPC ECB pointer-swap patcher:
// Two-pass atomic application: Pass 1 validates ALL entry offsets and 64-bit VA wraparound
// before Pass 2 writes a single byte into `ecb_bytes`, guaranteeing zero partial mutation and
// preserving `merge_mla_seg` with zero per-layer host flushes (zero heap churn for <= 8 bindings).
[[nodiscard]] inline EcbSwapApplyResult apply_oncard_ecb_swap_plan(
    uint8_t* ecb_bytes,
    size_t ecb_len,
    const OnCardEcbSwapPlan& plan,
    const std::vector<PointerSwapBinding>& bindings) {
    EcbSwapApplyResult res{};
    auto fail = [&](std::string msg) -> EcbSwapApplyResult {
        res.ok = false;
        res.error = std::move(msg);
        return res;
    };

    if (!plan.valid || !ecb_bytes || ecb_len != plan.ecb_total_bytes ||
        ecb_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("invalid plan or mismatched ECB buffer length");
    }

    const bool use_map = (bindings.size() > 8u);
    std::unordered_map<uint64_t, uint64_t> bind_map;
    if (use_map) bind_map.reserve(bindings.size() * 2u + 1u);
    for (const auto& b : bindings) {
        if (b.new_base_va == 0ULL) {
            return fail("PointerSwapBinding has zero new_base_va");
        }
        if ((b.new_base_va & 0x7Fu) != 0ULL) {
            return fail("PointerSwapBinding new_base_va must be 128B aligned");
        }
        if (use_map) {
            bind_map[detail::swap_binding_key(b.layer_id, b.kind, b.logical_id)] = b.new_base_va;
        }
    }

    auto resolve_base = [&](const OnCardEcbPatchEntry& e, uint64_t& base_va) noexcept -> bool {
        if (!use_map) {
            return detail::lookup_swap_binding_small(bindings, e.layer_id, e.kind, e.logical_id, base_va);
        }
        auto it = bind_map.find(detail::swap_binding_key(e.layer_id, e.kind, e.logical_id));
        if (it == bind_map.end() && e.layer_id != kWildcardLayerId) {
            it = bind_map.find(detail::swap_binding_key(kWildcardLayerId, e.kind, e.logical_id));
        }
        if (it == bind_map.end()) return false;
        base_va = it->second;
        return true;
    };

    // Pass 1: Pre-validate ALL offsets and 64-bit address wraparound before mutating ecb_bytes!
    for (const auto& e : plan.entries) {
        if ((e.ecb_byte_offset_lo & 3u) != 0u || (e.ecb_byte_offset_hi & 3u) != 0u ||
            static_cast<size_t>(e.ecb_byte_offset_lo) + 4u > ecb_len ||
            static_cast<size_t>(e.ecb_byte_offset_hi) + 4u > ecb_len) {
            return fail("patch entry byte offset out of ECB bounds or unaligned");
        }
        uint64_t base_va = 0ULL;
        if (!resolve_base(e, base_va)) continue;
        if (e.delta_from_base > std::numeric_limits<uint64_t>::max() - base_va) {
            return fail("64-bit VA wraparound when adding delta_from_base");
        }
    }

    // Pass 2: Apply all validated writes atomically (no error exit possible).
    for (const auto& e : plan.entries) {
        uint64_t base_va = 0ULL;
        if (!resolve_base(e, base_va)) continue;
        const uint64_t eff_va = base_va + e.delta_from_base;
        detail::store_le32(ecb_bytes + e.ecb_byte_offset_lo,
                           static_cast<uint32_t>(eff_va & 0xFFFFFFFFULL));
        detail::store_le32(ecb_bytes + e.ecb_byte_offset_hi,
                           static_cast<uint32_t>(eff_va >> 32u));
        ++res.patched_entries;
    }

    res.ok                   = true;
    res.merge_mla_seg_intact = plan.merge_mla_seg_intact;
    return res;
}

// ============================================================================
// ITEM #22: Gaudi 2 MME Hardware FP8 Exponent-Bias Folding Helper
//   In IEEE/Gaudi 2 FP8 E4M3 (`FP8_143`), shifting the hardware exponent bias
//   from default `B0` (7 or 15) to `B` scales EVERY normal AND subnormal value
//   identically by `2^(B0 - B)` with ZERO mantissa loss:
//     decode_fp8(bits, B) == decode_fp8(bits, B0) * 2^(B0 - B)
//   Therefore for any positive FP32 GEMM operand scales (s_a, s_b):
//     (A_B0 * s_a) * (B_B0 * s_b) == (A_biasA * B_biasB) * residual_mantissa
//   where:
//     residual_mantissa = (s_a * s_b) / 2^((B0_a - bias_a) + (B0_b - bias_b))
//   computed in double via `std::ldexp` for zero intermediate underflow/overflow
//   across the entire 1e-6 .. 1e6 dynamic range and beyond!
// ============================================================================

inline constexpr int kFp8BiasRangeMin      = 0;
inline constexpr int kFp8BiasRangeMax      = 31; // Full 5-bit output bias domain [0..31]
inline constexpr int kFp8Dw164InBiasMax    = 15; // Strict 4-bit dw[164] a=[3:0], b=[7:4]
inline constexpr int kFp8E4M3DefaultBias7  = 7;
inline constexpr int kFp8E4M3DefaultBias15 = 15;
// Verified Gaudi 2 MME FP8_143 (E4M3) hardware input bias set (4-step: {3, 7, 11, 15}).
inline constexpr std::array<int, 4> kGaudi2E4M3ValidInputBiases = {{3, 7, 11, 15}};

struct Fp8BiasFoldConfig {
    int  default_bias_a    = kFp8E4M3DefaultBias7; // 7 or 15 (must lie in [min_bias, max_bias])
    int  default_bias_b    = kFp8E4M3DefaultBias7; // 7 or 15 (must lie in [min_bias, max_bias])
    int  min_bias          = kFp8BiasRangeMin;     // 0
    int  max_bias          = kFp8Dw164InBiasMax;   // 15 (strict 4-bit dw[164] a=[3:0], b=[7:4])
    bool rebalance_pair    = true;                 // Transfer overflowed exponent shift to peer operand
    bool gaudi2_e4m3_4step = true;                 // Snap input biases to Gaudi 2 verified {3, 7, 11, 15}
};

struct Fp8BiasFoldResult {
    bool  valid              = false;
    int   bias_a             = kFp8E4M3DefaultBias7;
    int   bias_b             = kFp8E4M3DefaultBias7;
    int   exp_shift_a        = 0; // default_bias_a - bias_a (power of 2 applied by HW to A)
    int   exp_shift_b        = 0; // default_bias_b - bias_b (power of 2 applied by HW to B)
    float residual_mantissa  = 1.0f;
    bool  fits_dw164_4bit_ab = false; // True iff bias_a in [0..15] && bias_b in [0..15]
};

// Decomposes arbitrary positive finite FP32 scales `(s_a, s_b)` into
// `(bias_a, bias_b, residual_mantissa)` inside `[cfg.min_bias, cfg.max_bias]`.
// When `cfg.gaudi2_e4m3_4step == true` (default), snaps `(bias_a, bias_b)` strictly to
// Gaudi 2's verified `{3, 7, 11, 15}` E4M3 input bias set.
[[nodiscard]] inline Fp8BiasFoldResult fold_fp8_scales_to_mme_bias(
    float s_a,
    float s_b,
    const Fp8BiasFoldConfig& cfg = {}) noexcept {
    Fp8BiasFoldResult out{};
    if (!std::isfinite(s_a) || !std::isfinite(s_b) || s_a <= 0.0f || s_b <= 0.0f) {
        return out;
    }
    if (cfg.min_bias < 0 || cfg.max_bias < cfg.min_bias || cfg.max_bias > kFp8BiasRangeMax) {
        return out;
    }
    if (cfg.default_bias_a < cfg.min_bias || cfg.default_bias_a > cfg.max_bias ||
        cfg.default_bias_b < cfg.min_bias || cfg.default_bias_b > cfg.max_bias) {
        return out;
    }

    // Write s = m * 2^e with m in [1.0, 2.0):
    // std::frexp returns f in [0.5, 1.0) and p such that s = f * 2^p => e = p - 1.
    int pa = 0, pb = 0;
    const double fa = std::frexp(static_cast<double>(s_a), &pa);
    const double fb = std::frexp(static_cast<double>(s_b), &pb);
    const double ma = fa * 2.0; // [1.0, 2.0)
    const double mb = fb * 2.0; // [1.0, 2.0)
    const int ea = pa - 1;
    const int eb = pb - 1;

    // Choose nearest integer exponent shift per operand:
    // If m >= sqrt(2), round exponent up by 1 so residual stays closest to 1.0 (in [1/sqrt(2), sqrt(2)]).
    constexpr double kSqrt2 = 1.4142135623730950488;
    const int want_shift_a = ea + (ma >= kSqrt2 ? 1 : 0);
    const int want_shift_b = eb + (mb >= kSqrt2 ? 1 : 0);

    int bias_a = cfg.default_bias_a;
    int bias_b = cfg.default_bias_b;

    if (cfg.gaudi2_e4m3_4step) {
        std::array<int, 4> allowed{};
        size_t n_allowed = 0u;
        for (int b : kGaudi2E4M3ValidInputBiases) {
            if (b >= cfg.min_bias && b <= cfg.max_bias) {
                allowed[n_allowed++] = b;
            }
        }
        if (n_allowed == 0u) {
            return out;
        }
        const int target_a = cfg.default_bias_a - want_shift_a;
        const int target_b = cfg.default_bias_b - want_shift_b;

        auto snap_nearest = [&](int target) noexcept -> int {
            int best = allowed[0];
            int best_d = std::abs(allowed[0] - target);
            for (size_t i = 1u; i < n_allowed; ++i) {
                const int d = std::abs(allowed[i] - target);
                if (d < best_d) {
                    best_d = d;
                    best = allowed[i];
                }
            }
            return best;
        };

        if (!cfg.rebalance_pair) {
            bias_a = snap_nearest(target_a);
            bias_b = snap_nearest(target_b);
        } else {
            // Pick optimal (ba, bb) in allowed x allowed minimizing |log2(residual)|,
            // breaking ties by proximity to per-operand targets.
            const double exact_total_exp =
                static_cast<double>(ea + eb) + std::log2(ma * mb);
            double best_err = std::numeric_limits<double>::infinity();
            int best_ind_err = std::numeric_limits<int>::max();
            bias_a = allowed[0];
            bias_b = allowed[0];
            for (size_t ia = 0u; ia < n_allowed; ++ia) {
                for (size_t ib = 0u; ib < n_allowed; ++ib) {
                    const int ba = allowed[ia];
                    const int bb = allowed[ib];
                    const int tot_shift = (cfg.default_bias_a - ba) + (cfg.default_bias_b - bb);
                    const double err = std::abs(exact_total_exp - static_cast<double>(tot_shift));
                    const int ind_err = std::abs(ba - target_a) + std::abs(bb - target_b);
                    if (err + 1e-12 < best_err ||
                        (std::abs(err - best_err) <= 1e-12 && ind_err < best_ind_err)) {
                        best_err = err;
                        best_ind_err = ind_err;
                        bias_a = ba;
                        bias_b = bb;
                    }
                }
            }
        }
    } else {
        bias_a = std::clamp(cfg.default_bias_a - want_shift_a, cfg.min_bias, cfg.max_bias);
        bias_b = std::clamp(cfg.default_bias_b - want_shift_b, cfg.min_bias, cfg.max_bias);

        // Optional pair rebalancing: if one operand saturated its bias clamp while the
        // other operand still has headroom, absorb remaining integer power-of-2 shift
        // into the peer bias because GEMM depends on `(shift_a + shift_b)`!
        if (cfg.rebalance_pair) {
            const int want_total_shift = want_shift_a + want_shift_b;
            int cur_total_shift = (cfg.default_bias_a - bias_a) + (cfg.default_bias_b - bias_b);
            int rem_shift = want_total_shift - cur_total_shift;
            if (rem_shift != 0) {
                // Try absorbing into bias_a first, then bias_b.
                const int new_ba = std::clamp(bias_a - rem_shift, cfg.min_bias, cfg.max_bias);
                rem_shift -= (bias_a - new_ba);
                bias_a = new_ba;
                if (rem_shift != 0) {
                    const int new_bb = std::clamp(bias_b - rem_shift, cfg.min_bias, cfg.max_bias);
                    bias_b = new_bb;
                }
            }
        }
    }

    const int shift_a = cfg.default_bias_a - bias_a;
    const int shift_b = cfg.default_bias_b - bias_b;

    // Exact residual mantissa computed in double via ldexp -> zero intermediate underflow/overflow:
    //   s_a * s_b = (ma * mb) * 2^(ea + eb)
    //   residual  = (ma * mb) * 2^(ea + eb - shift_a - shift_b)
    const double res_d = std::ldexp(ma * mb, (ea + eb) - (shift_a + shift_b));
    if (!std::isfinite(res_d) || res_d <= 0.0 ||
        res_d > static_cast<double>(std::numeric_limits<float>::max()) ||
        res_d < static_cast<double>(std::numeric_limits<float>::min())) {
        return out;
    }

    out.valid              = true;
    out.bias_a             = bias_a;
    out.bias_b             = bias_b;
    out.exp_shift_a        = shift_a;
    out.exp_shift_b        = shift_b;
    out.residual_mantissa  = static_cast<float>(res_d);
    out.fits_dw164_4bit_ab = (bias_a >= 0 && bias_a <= kFp8Dw164InBiasMax &&
                              bias_b >= 0 && bias_b <= kFp8Dw164InBiasMax);
    return out;
}

// Packs Gaudi 2 MME `dw[164]` (`ARCH_NON_TENSOR_END_FP8_BIAS`):
//   bits [3:0]  = bias_a (4-bit, 0..15)
//   bits [7:4]  = bias_b (4-bit, 0..15)
//   bits [12:8] = bias_out (5-bit, 0..31)
// Matches `engine/src/mme_cache.cpp:145` & `engine/src/native_mme_desc.cpp:486`.
[[nodiscard]] inline bool pack_mme_fp8_bias_dw164(int bias_a,
                                                  int bias_b,
                                                  int bias_out,
                                                  uint32_t& out_dw164) noexcept {
    if (bias_a < 0 || bias_a > kFp8Dw164InBiasMax ||
        bias_b < 0 || bias_b > kFp8Dw164InBiasMax ||
        bias_out < 0 || bias_out > kFp8BiasRangeMax) {
        return false;
    }
    out_dw164 = (static_cast<uint32_t>(bias_a) & 0xFu) |
                ((static_cast<uint32_t>(bias_b) & 0xFu) << 4u) |
                ((static_cast<uint32_t>(bias_out) & 0x1Fu) << 8u);
    return true;
}

inline void unpack_mme_fp8_bias_dw164(uint32_t dw164,
                                      int& bias_a,
                                      int& bias_b,
                                      int& bias_out) noexcept {
    bias_a   = static_cast<int>(dw164 & 0xFu);
    bias_b   = static_cast<int>((dw164 >> 4u) & 0xFu);
    bias_out = static_cast<int>((dw164 >> 8u) & 0x1Fu);
}

// Decodes an 8-bit FP8 E4M3 bit pattern under an arbitrary hardware exponent bias `bias`.
// Defaults to Gaudi 2 IEEE `FP8_143` (`ocp_e4m3fn == false`):
//   - `exp == 0xF, man == 0` -> +/-Inf
//   - `exp == 0xF, man != 0` -> qNaN
//   - Max finite at bias 7: `0x77` = (1 + 7/8) * 2^(14-7) = 240.0
// When `ocp_e4m3fn == true` (OCP E4M3FN):
//   - Only `exp == 0xF, man == 0x7` (`0x7F`/`0xFF`) is qNaN; no Inf; max finite = 448.0 at bias 7.
[[nodiscard]] inline double decode_fp8_e4m3_with_bias(
    uint8_t bits,
    int bias,
    bool ocp_e4m3fn = false) noexcept {
    const bool neg = (bits & 0x80u) != 0u;
    const int  exp = static_cast<int>((bits >> 3u) & 0x0Fu);
    const int  man = static_cast<int>(bits & 0x07u);
    if (ocp_e4m3fn) {
        if (exp == 0x0F && man == 0x07) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    } else {
        if (exp == 0x0F) {
            if (man == 0) {
                return neg ? -std::numeric_limits<double>::infinity()
                           :  std::numeric_limits<double>::infinity();
            }
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
    double val = 0.0;
    if (exp == 0) {
        if (man == 0) return neg ? -0.0 : 0.0;
        // Subnormal: (man / 8) * 2^(1 - bias)
        val = std::ldexp(static_cast<double>(man) / 8.0, 1 - bias);
    } else {
        // Normal: (1 + man / 8) * 2^(exp - bias)
        val = std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - bias);
    }
    return neg ? -val : val;
}

} // namespace banz::silicon
