// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Whole-Step Single-Doorbell Chained ARC ECB, 2-Stream Dual-Step A/B,
// 8-EDMA Reclaim Planner, Unified Streaming Prefill Chunker, and MME Dual-Output /
// TPC Hardware Descriptor Helpers - Implementation.
//
// Strictly clean-room Apache-2.0 C++20 (`namespace banz`).

#include "banz/chained_step_ecb.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <unordered_map>

namespace banz {

namespace {

static_assert(offsetof(::ge::BlockTpcNonTensorDesc, power_loop) == 56u,
              "BlockTpcNonTensorDesc::power_loop expected at byte 56 (7 QW)");
static_assert(offsetof(::ge::BlockTpcNonTensorDesc, srf) == 60u,
              "BlockTpcNonTensorDesc::srf expected at byte 60 (reg 0xBB20, 8B aligned)");
static_assert(offsetof(::ge::BlockTpcNonTensorDesc, kernel_id_inc) == 188u,
              "BlockTpcNonTensorDesc::kernel_id_inc expected at byte 188 (reg 0xBBA0)");
static_assert(sizeof(::ge::BlockTpcNonTensorDesc) == 212u,
              "BlockTpcNonTensorDesc must be exactly 212 bytes");
static_assert(offsetof(::ge::EdmaWdCtxt, dst_tensor) + offsetof(::ge::EdmaTensor, addr_offset) == 48u,
              "EdmaWdCtxt::dst_tensor.addr_offset expected at byte 48 (0 mod 8)");
static_assert(offsetof(::ge::EdmaWdCtxt, src_tensor) + offsetof(::ge::EdmaTensor, addr_offset) == 116u,
              "EdmaWdCtxt::src_tensor.addr_offset expected at byte 116 (4 mod 8)");
static_assert(sizeof(::ge::TpcWdCtxt) <= kMaxSchedDmaBytes,
              "TpcWdCtxt exceeds EngCmdSchedDma 10-bit size limit");
static_assert(sizeof(::ge::MmeWdCtxt) <= kMaxSchedDmaBytes,
              "MmeWdCtxt exceeds EngCmdSchedDma 10-bit size limit");
static_assert(sizeof(::ge::EdmaWdCtxt) <= kMaxSchedDmaBytes,
              "EdmaWdCtxt exceeds EngCmdSchedDma 10-bit size limit");

constexpr bool is_valid_ccb_alignment(uint32_t a) noexcept {
    return a >= 4u && a <= kCcbAlignBytes && (a & (a - 1u)) == 0u;
}

constexpr size_t align_up_sz(size_t v, size_t a) noexcept {
    return (a <= 1u) ? v : ((v + a - 1u) & ~(a - 1u));
}

constexpr uint64_t to_le64(uint64_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        return v;
    } else {
        return ((v & 0x00000000000000FFull) << 56u) |
               ((v & 0x000000000000FF00ull) << 40u) |
               ((v & 0x0000000000FF0000ull) << 24u) |
               ((v & 0x00000000FF000000ull) << 8u)  |
               ((v & 0x000000FF00000000ull) >> 8u)  |
               ((v & 0x0000FF0000000000ull) >> 24u) |
               ((v & 0x00FF000000000000ull) >> 40u) |
               ((v & 0xFF00000000000000ull) >> 56u);
    }
}

// Single aligned 64-bit little-endian store (P1-T1-1: avoids 8 split byte writes on WC BAR).
// Caller MUST verify `(reinterpret_cast<uintptr_t>(dst) % 8u) == 0u`.
inline void store_le64_aligned(uint8_t* dst, uint64_t val) noexcept {
    const uint64_t le = to_le64(val);
    std::memcpy(std::assume_aligned<8>(dst), &le, sizeof(le));
}

inline uint64_t load_le64_unaligned(const uint8_t* src) noexcept {
    uint64_t le = 0ull;
    std::memcpy(&le, src, sizeof(le));
    return to_le64(le);
}

inline uint32_t load_le32(const uint8_t* src) noexcept {
    uint32_t raw = 0u;
    std::memcpy(&raw, src, sizeof(raw));
    if constexpr (std::endian::native == std::endian::little) {
        return raw;
    } else {
        return ((raw & 0x000000FFu) << 24u) |
               ((raw & 0x0000FF00u) << 8u)  |
               ((raw & 0x00FF0000u) >> 8u)  |
               ((raw & 0xFF000000u) >> 24u);
    }
}

void set_err_noexcept(std::string* out, const char* msg) noexcept {
    if (!out || !msg) return;
    try {
        *out = msg;
    } catch (...) {
    }
}

void set_err_str_noexcept(std::string* out, const std::string& msg) noexcept {
    if (!out) return;
    try {
        *out = msg;
    } catch (...) {
    }
}

void append_bytes(std::vector<uint8_t>& buf, const void* data, size_t len) {
    if (len == 0u) return;
    const auto* p = static_cast<const uint8_t*>(data);
    buf.insert(buf.end(), p, p + len);
}

// P2-2: Strictly validate `pad_bytes % 4 == 0` before emitting `EngCmdNop`.
bool emit_eng_nop_bytes(std::vector<uint8_t>& buf,
                        size_t pad_bytes,
                        bool switch_cq = false,
                        bool yield = false) {
    if (pad_bytes == 0u) return true;
    if ((pad_bytes % sizeof(uint32_t)) != 0u) return false;
    const uint64_t total_dwords = pad_bytes / sizeof(uint32_t);
    if (total_dwords == 0ull || (total_dwords - 1ull) > 0x007FFFFFull) return false;

    ::ge::EngCmdNop nop{};
    nop.cmd_type  = ::ge::kEcbNop;
    nop.yield     = yield ? 1u : 0u;
    nop.switch_cq = switch_cq ? 1u : 0u;
    nop.padding   = static_cast<uint32_t>(total_dwords - 1ull);
    append_bytes(buf, &nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
        buf.insert(buf.end(), pad_bytes - sizeof(nop), 0u);
    }
    return true;
}

bool ensure_ecb_chunk_fit(std::vector<uint8_t>& buf, size_t cmd_bytes) {
    if ((buf.size() % 4u) != 0u || (cmd_bytes % 4u) != 0u || cmd_bytes > kEcbAlignBytes) {
        return false;
    }
    const size_t off_in_chunk = buf.size() % kEcbAlignBytes;
    if (off_in_chunk == 0u) return true;
    const size_t rem = kEcbAlignBytes - off_in_chunk;
    if (cmd_bytes > rem) {
        return emit_eng_nop_bytes(buf, rem, false, false);
    }
    return true;
}

void begin_group_ecb(std::vector<uint8_t>& buf, bool topology_start = true) {
    buf.clear();
    ::ge::EngCmdListSize hdr{};
    hdr.cmd_type       = ::ge::kEcbListSize;
    hdr.topology_start = topology_start ? 1u : 0u;
    hdr.list_size      = 0u;
    append_bytes(buf, &hdr, sizeof(hdr));
}

bool finish_group_ecb(std::vector<uint8_t>& buf, std::string* out_error) {
    if (buf.size() < sizeof(::ge::EngCmdListSize) || (buf.size() % 4u) != 0u) {
        if (out_error) *out_error = "Malformed engine ECB list length (not 4B-aligned)";
        return false;
    }
    const size_t rem = buf.size() % kEcbAlignBytes;
    if (rem != 0u) {
        if (!emit_eng_nop_bytes(buf, kEcbAlignBytes - rem, false, false)) {
            if (out_error) *out_error = "Failed to emit 4B-aligned tail EngCmdNop padding";
            return false;
        }
    }
    if (buf.size() > kMaxEcbListBytes) {
        if (out_error) *out_error = "Engine ECB list exceeds 24-bit EngCmdListSize::list_size limit";
        return false;
    }
    ::ge::EngCmdListSize hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    hdr.list_size = static_cast<uint32_t>(buf.size()) & 0x00FFFFFFu;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return true;
}

constexpr uint8_t group_slot_index(uint8_t engine_group_type) noexcept {
    switch (engine_group_type) {
        case ::ge::kScalGroupMme:  return 0u;
        case ::ge::kScalGroupTpc:  return 1u;
        case ::ge::kScalGroupEdma: return 2u;
        default:                   return 0xFFu;
    }
}

constexpr uint8_t vsob_bit_for_engine_group(uint8_t engine_group_type) noexcept {
    switch (engine_group_type) {
        case ::ge::kScalGroupTpc:  return ::ge::kVirtSobBitTpc;
        case ::ge::kScalGroupMme:  return ::ge::kVirtSobBitMme;
        case ::ge::kScalGroupEdma: return ::ge::kVirtSobBitEdma;
        default:                   return 0u;
    }
}

constexpr uint8_t engine_group_for_dag_class(DagEngineClass eng) noexcept {
    switch (eng) {
        case DagEngineClass::MME:        return ::ge::kScalGroupMme;
        case DagEngineClass::TPC:
        case DagEngineClass::MTP_VERIFY: return ::ge::kScalGroupTpc;
        case DagEngineClass::EDMA:       return ::ge::kScalGroupEdma;
        default:                         return 0xFFu; // PDMA / ALLREDUCE use external sync, not engine vSOB
    }
}

constexpr uint32_t max_vsob_thresh_for_group_slot(uint8_t slot) noexcept {
    switch (slot) {
        case 0u: return kMaxMmeVirtSobThreshold;       // MME: 8191
        case 1u: return kMaxTpcVirtSobThresholdDiv32;  // TPC: 1023 (units of 32 signals)
        case 2u: return kMaxEdmaVirtSobThreshold;      // EDMA: 32767
        default: return 1u;
    }
}

constexpr uint16_t max_vsob_slot_for_group_slot(uint8_t slot) noexcept {
    switch (slot) {
        case 0u: return 1u;  // MME: 2 pairs per parity ({0,2} or {1,3})
        case 1u: return 15u; // TPC: 16 offsets per parity
        case 2u: return 0u;  // EDMA: 1 sub_soset per parity
        default: return 0u;
    }
}

constexpr bool extract_vsob_wait(uint8_t bitmap,
                                 const ::ge::VirtSobIds& ids,
                                 uint8_t req_bit,
                                 uint32_t& out_slot_idx,
                                 uint32_t& out_thresh) noexcept {
    out_slot_idx = 0u;
    out_thresh   = 0u;
    if (req_bit == 0u || (bitmap & req_bit) != req_bit) return false;
    if (req_bit == ::ge::kVirtSobBitTpc) {
        out_slot_idx = (static_cast<uint32_t>(ids.tpc_raw) & 0x1Fu) >> 1u;
        out_thresh   = (static_cast<uint32_t>(ids.tpc_raw) >> 5u) & 0x3FFu;
        return out_thresh > 0u;
    }
    if (req_bit == ::ge::kVirtSobBitMme) {
        out_thresh   = static_cast<uint32_t>(ids.mme_raw) & 0x1FFFu;
        out_slot_idx = ((static_cast<uint32_t>(ids.mme_raw) >> 13u) & 0x03u) >> 1u;
        return out_thresh > 0u;
    }
    if (req_bit == ::ge::kVirtSobBitEdma) {
        out_thresh   = static_cast<uint32_t>(ids.edma_raw) & 0x7FFFu;
        out_slot_idx = 0u;
        return out_thresh > 0u;
    }
    return false;
}

// internal Delta Re-Vet N-2: Require cross-engine wait threshold >= producer's cumulative ordinal
// (accounting for hardware virtual-SOB slot rollover when threshold exceeds per-slot bit width).
constexpr bool vsob_wait_satisfies_ordinal(uint8_t bitmap,
                                           const ::ge::VirtSobIds& ids,
                                           uint8_t req_bit,
                                           uint32_t req_slot_idx,
                                           uint32_t req_thresh,
                                           bool* out_had_active_bit = nullptr) noexcept {
    uint32_t wait_slot = 0u;
    uint32_t wait_thr  = 0u;
    const bool active = extract_vsob_wait(bitmap, ids, req_bit, wait_slot, wait_thr);
    if (out_had_active_bit) *out_had_active_bit = active;
    if (!active) return false;
    const uint32_t min_thr = (req_thresh > 0u) ? req_thresh : 1u;
    return (wait_slot > req_slot_idx) || (wait_slot == req_slot_idx && wait_thr >= min_thr);
}

constexpr void step_ordinal_pair(uint8_t group_slot,
                                 uint32_t inc,
                                 uint32_t& total,
                                 uint16_t& slot_idx,
                                 uint16_t& thresh) noexcept {
    const uint32_t step = (inc > 0u) ? inc : 1u;
    const uint32_t max_thr = max_vsob_thresh_for_group_slot(group_slot);
    const uint16_t max_sl  = max_vsob_slot_for_group_slot(group_slot);
    const uint32_t clamped_step = (step > max_thr) ? max_thr : step;
    if (total <= std::numeric_limits<uint32_t>::max() - step) {
        total += step;
    } else {
        total = std::numeric_limits<uint32_t>::max();
    }
    if (static_cast<uint32_t>(thresh) + clamped_step > max_thr) {
        if (slot_idx < max_sl) {
            ++slot_idx;
            thresh = static_cast<uint16_t>(clamped_step);
        } else {
            thresh = static_cast<uint16_t>(max_thr);
        }
    } else {
        thresh = static_cast<uint16_t>(thresh + clamped_step);
    }
}

constexpr void max_slot_thresh(uint32_t a_slot, uint32_t a_thr,
                               uint32_t b_slot, uint32_t b_thr,
                               uint32_t& out_slot, uint32_t& out_thr) noexcept {
    if (b_slot > a_slot || (b_slot == a_slot && b_thr > a_thr)) {
        out_slot = b_slot;
        out_thr  = b_thr;
    } else {
        out_slot = a_slot;
        out_thr  = a_thr;
    }
}

constexpr void decompose_explicit_ordinal(uint8_t group_slot,
                                          uint32_t explicit_ord,
                                          uint16_t explicit_slot,
                                          uint16_t explicit_thr,
                                          uint32_t& out_slot,
                                          uint32_t& out_thr) noexcept {
    if (explicit_thr > 0u) {
        out_slot = explicit_slot;
        out_thr  = explicit_thr;
        return;
    }
    if (explicit_ord == 0u) {
        out_slot = 0u;
        out_thr  = 0u;
        return;
    }
    const uint32_t max_thr = max_vsob_thresh_for_group_slot(group_slot);
    const uint32_t max_sl  = max_vsob_slot_for_group_slot(group_slot);
    const uint32_t zero_based = explicit_ord - 1u;
    const uint32_t sl = zero_based / max_thr;
    if (sl > max_sl) {
        out_slot = max_sl;
        out_thr  = max_thr;
    } else {
        out_slot = sl;
        out_thr  = (zero_based % max_thr) + 1u;
    }
}

bool validate_vsob_for_lane(uint8_t bitmap,
                            const ::ge::VirtSobIds& ids,
                            uint8_t lane_id) noexcept {
    if ((bitmap & ::ge::kVirtSobBitTpc) != 0u) {
        if (!DualStreamSobAllocator::is_valid_tpc_vsob_for_lane(ids.tpc_raw, lane_id)) {
            return false;
        }
    }
    if ((bitmap & ::ge::kVirtSobBitMme) != 0u) {
        if (!DualStreamSobAllocator::is_valid_mme_vsob_for_lane(ids.mme_raw, lane_id)) {
            return false;
        }
    }
    if ((bitmap & ::ge::kVirtSobBitEdma) != 0u) {
        if (!DualStreamSobAllocator::is_valid_edma_vsob_for_lane(ids.edma_raw, lane_id)) {
            return false;
        }
    }
    return true;
}

constexpr bool is_non_mme_engine(DagEngineClass eng) noexcept {
    return eng == DagEngineClass::TPC ||
           eng == DagEngineClass::EDMA ||
           eng == DagEngineClass::PDMA ||
           eng == DagEngineClass::ALLREDUCE ||
           eng == DagEngineClass::MTP_VERIFY;
}

bool ranges_overlap_u64(uint64_t a_start, uint64_t a_len,
                        uint64_t b_start, uint64_t b_len) noexcept {
    if (a_len == 0ull || b_len == 0ull) return false;
    if (a_start > std::numeric_limits<uint64_t>::max() - a_len) return true;
    if (b_start > std::numeric_limits<uint64_t>::max() - b_len) return true;
    const uint64_t a_end = a_start + a_len;
    const uint64_t b_end = b_start + b_len;
    return a_start < b_end && b_start < a_end;
}

// Extracts Gaudi 2 MME descriptor dwords and optional WREG_32/WREG_BULK commit command from
// a QMAN static payload stream so Gate D2 (`is_mme_dual_output_valid`) can be enforced
// uniformly in `add_mme_op`, `finalize`, and `verify_ecb_image_integrity`.
bool extract_mme_desc_from_qman(const uint8_t* pkt,
                                size_t pkt_len,
                                std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& out_dw,
                                bool& out_has_qman_cmd,
                                uint32_t& out_qman_cmd) noexcept {
    out_dw.fill(0u);
    out_has_qman_cmd = false;
    out_qman_cmd     = 0u;
    if (!pkt || pkt_len == 0u || (pkt_len % 8u) != 0u) {
        return false;
    }
    constexpr uint32_t kDescBase = static_cast<uint32_t>(::ge::kRegMmeBaseAddrCout1Lo);
    constexpr uint32_t kDescEnd  = kDescBase + static_cast<uint32_t>(::ge::kGaudi2MmeDescDwords) * 4u;
    constexpr uint32_t kCmdReg   = static_cast<uint32_t>(::ge::kRegMmeCtrlLoCmd);

    size_t pos = 0u;
    while (pos < pkt_len) {
        const auto sz_opt = decode_qman_packet_bytes(pkt + pos, pkt_len - pos);
        if (!sz_opt.has_value() || *sz_opt == 0u) {
            return false;
        }
        const uint32_t w0     = load_le32(pkt + pos + 0u);
        const uint32_t w1     = load_le32(pkt + pos + 4u);
        const uint32_t opcode = (w1 >> 24u) & 0x1Fu;
        const uint32_t reg    = (w1 >> 8u) & 0xFFFFu;
        if (opcode == 0x01u) { // PACKET_WREG_32
            if (reg == kCmdReg) {
                out_has_qman_cmd = true;
                out_qman_cmd     = w0;
            } else if (reg >= kDescBase && reg < kDescEnd && ((reg - kDescBase) & 3u) == 0u) {
                out_dw[(reg - kDescBase) / 4u] = w0;
            }
        } else if (opcode == 0x02u) { // PACKET_WREG_BULK
            const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
            for (uint32_t j = 0u; j < ndw; ++j) {
                const uint32_t r = reg + j * 4u;
                const uint32_t v = load_le32(pkt + pos + 8u + static_cast<size_t>(j) * 4u);
                if (r == kCmdReg) {
                    out_has_qman_cmd = true;
                    out_qman_cmd     = v;
                } else if (r >= kDescBase && r < kDescEnd && ((r - kDescBase) & 3u) == 0u) {
                    out_dw[(r - kDescBase) / 4u] = v;
                }
            }
        }
        pos += *sz_opt;
    }
    return true;
}

bool verify_mme_dual_out_payload(const uint8_t* wd_bytes,
                                 size_t wd_len,
                                 const uint8_t* pkt,
                                 size_t pkt_len,
                                 bool flagged_dual_out,
                                 uint32_t op_index,
                                 std::string* out_error) {
    if (!wd_bytes || wd_len != sizeof(::ge::MmeWdCtxt)) {
        if (!flagged_dual_out) return true;
        if (out_error) {
            *out_error = "MME dual-output op " + std::to_string(op_index) +
                         " has invalid MmeWdCtxt size";
        }
        return false;
    }
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> dw{};
    bool has_qman_cmd = false;
    uint32_t qman_cmd = 0u;
    if (!extract_mme_desc_from_qman(pkt, pkt_len, dw, has_qman_cmd, qman_cmd)) {
        if (!flagged_dual_out) return true;
        if (out_error) {
            *out_error = "MME dual-output op " + std::to_string(op_index) +
                         " has malformed QMAN static payload";
        }
        return false;
    }
    const bool payload_dual = (dw[kMmeDescHeaderLowIdx] & kMmeHeaderStoreEn1Bit) != 0u;
    if (!flagged_dual_out && !payload_dual) {
        return true;
    }
    ::ge::MmeWdCtxt wd{};
    std::memcpy(&wd, wd_bytes, sizeof(wd));
    if (!is_mme_dual_output_valid(dw, wd.mme_commit_reg)) {
        if (out_error) {
            *out_error = "MME dual-output op " + std::to_string(op_index) +
                         " failed Gate D2 validation on MmeWdCtxt::mme_commit_reg (use 0x03FF, no 0x6000 alias bits)";
        }
        return false;
    }
    if (has_qman_cmd && !is_mme_dual_output_valid(dw, qman_cmd)) {
        if (out_error) {
            *out_error = "MME dual-output op " + std::to_string(op_index) +
                         " failed Gate D2 validation on static QMAN MME cmd register (use 0x03FF, no 0x6000 alias bits)";
        }
        return false;
    }
    return true;
}

bool encode_ccb_stream(uint64_t recipe_base_dev_va,
                       uint8_t comp_group_index,
                       uint8_t cmpt_stream_index,
                       uint16_t barrier_target_value,
                       uint16_t watch_dog_sig_value,
                       uint32_t cmd_alignment,
                       bool b2b_no_fence,
                       bool include_recipe_base,
                       bool alloc_so_set,
                       bool rel_so_set,
                       const std::vector<uint8_t>& active_groups,
                       const std::array<ChainGroupSlice, 3>& groups,
                       std::vector<uint8_t>& out_ccb,
                       std::string* out_error) {
    if (active_groups.empty() || active_groups.size() > 3u) {
        if (out_error) *out_error = "CCB requires 1..3 active compute engine groups";
        return false;
    }
    if (comp_group_index > 15u || cmpt_stream_index > 3u) {
        if (out_error) *out_error = "CCB comp_group_index (0..15) or cmpt_stream_index (0..3) out of range";
        return false;
    }
    if (barrier_target_value == 0u || barrier_target_value > 0x3FFFu) {
        if (out_error) *out_error = "ALLOC_BARRIER_V2 target_value must be in [1, 16383]";
        return false;
    }
    if (watch_dog_sig_value > 0x7FFFu) {
        if (out_error) *out_error = "ALLOC_BARRIER_V2 watch_dog_sig_value exceeds 15-bit max (32767)";
        return false;
    }
    if (!is_valid_ccb_alignment(cmd_alignment)) {
        if (out_error) *out_error = "CCB command_alignment must be a power of two in [4, 256]";
        return false;
    }

    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_alignment);

    if (include_recipe_base) {
        ccb.emit_update_recipe_base0(recipe_base_dev_va,
                                     active_groups.data(),
                                     static_cast<uint8_t>(active_groups.size()));
    }

    ccb.emit_alloc_barrier_v2(comp_group_index,
                              barrier_target_value,
                              active_groups.data(),
                              static_cast<uint8_t>(active_groups.size()),
                              alloc_so_set,
                              rel_so_set,
                              watch_dog_sig_value,
                              b2b_no_fence);

    std::vector<size_t> dispatch_offsets;
    dispatch_offsets.reserve(active_groups.size());
    for (uint8_t gtype : active_groups) {
        const uint8_t slot = group_slot_index(gtype);
        if (slot >= 3u || !groups[slot].active) {
            if (out_error) *out_error = "Internal error: inactive engine group in active_groups";
            return false;
        }
        const ChainGroupSlice& gs = groups[slot];
        ccb.emit_dispatch_ecb_v3(gs.engine_group_type,
                                 gs.dyn_core_addr,
                                 gs.static_offset_chunks,
                                 gs.single_static_chunk,
                                 gs.single_dynamic_chunk,
                                 gs.static_eng_offset_chunks);
        if (ccb.size() >= sizeof(::ge::SchedCmdDispatchComputeEcbV3)) {
            dispatch_offsets.push_back(ccb.size() - sizeof(::ge::SchedCmdDispatchComputeEcbV3));
        }
    }

    ccb.emit_dispatch_barrier(active_groups.data(),
                              static_cast<uint8_t>(active_groups.size()));
    ccb.pad_to_256();

    if (ccb.has_error() || ccb.bytes().empty() || (ccb.size() % kCcbAlignBytes) != 0u) {
        if (out_error) *out_error = "CommandStreamBuilder failed to emit 256B-aligned CCB";
        return false;
    }

    out_ccb = ccb.bytes();
    if (cmpt_stream_index != 0u) {
        for (size_t off : dispatch_offsets) {
            if (off + sizeof(::ge::SchedCmdDispatchComputeEcbV3) > out_ccb.size()) {
                if (out_error) *out_error = "Internal error: dispatch_offsets out of bounds";
                return false;
            }
            ::ge::SchedCmdDispatchComputeEcbV3 cmd{};
            std::memcpy(&cmd, out_ccb.data() + off, sizeof(cmd));
            cmd.cmpt_stream_index = cmpt_stream_index & 0x03u;
            std::memcpy(out_ccb.data() + off, &cmd, sizeof(cmd));
        }
    }
    return true;
}

bool verify_single_group_ecb_binary(const uint8_t* img_base,
                                    uint64_t total_image_bytes,
                                    uint64_t slice_offset,
                                    uint64_t byte_len,
                                    uint64_t payload_offset,
                                    bool is_static,
                                    uint32_t& out_static_descs,
                                    uint32_t& out_max_static_sz,
                                    uint32_t& out_sched_dmas,
                                    uint32_t& out_wd_execs,
                                    std::string* out_error) {
    if (!img_base || byte_len == 0ull || (byte_len % kEcbAlignBytes) != 0ull) {
        if (out_error) *out_error = "Group ECB slice is empty or not 256B-aligned";
        return false;
    }
    if (slice_offset > total_image_bytes || byte_len > total_image_bytes - slice_offset) {
        if (out_error) *out_error = "Group ECB slice escapes hbm_image bounds";
        return false;
    }
    if (byte_len > kMaxEcbListBytes) {
        if (out_error) *out_error = "Group ECB slice exceeds 24-bit list_size limit";
        return false;
    }

    const uint8_t* data = img_base + slice_offset;
    if (byte_len < sizeof(::ge::EngCmdListSize)) {
        if (out_error) *out_error = "Group ECB slice smaller than EngCmdListSize";
        return false;
    }
    ::ge::EngCmdListSize hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.cmd_type != ::ge::kEcbListSize) {
        if (out_error) *out_error = "Group ECB does not begin with EngCmdListSize";
        return false;
    }
    if (static_cast<uint64_t>(hdr.list_size) != byte_len) {
        if (out_error) {
            *out_error = "EngCmdListSize::list_size mismatch (" +
                         std::to_string(hdr.list_size) + " != " +
                         std::to_string(byte_len) + ")";
        }
        return false;
    }

    std::vector<QmanStaticChunk> qman_check;
    uint64_t pos = sizeof(hdr);
    while (pos < byte_len) {
        if (byte_len - pos < sizeof(uint32_t)) {
            if (out_error) *out_error = "Truncated engine ECB command header";
            return false;
        }
        const uint64_t off_in_chunk = pos % kEcbAlignBytes;
        const uint64_t rem_in_chunk = kEcbAlignBytes - off_in_chunk;
        const uint64_t rem_in_slice = byte_len - pos;

        const uint32_t word0 = load_le32(data + pos);
        const uint32_t cmd_type = word0 & 0x0Fu;

        uint64_t cmd_bytes = 0ull;
        switch (cmd_type) {
            case ::ge::kEcbNop: {
                if (rem_in_slice < sizeof(::ge::EngCmdNop)) {
                    if (out_error) *out_error = "Truncated EngCmdNop";
                    return false;
                }
                ::ge::EngCmdNop nop{};
                std::memcpy(&nop, data + pos, sizeof(nop));
                const uint64_t len64 = 4ull + static_cast<uint64_t>(nop.padding) * 4ull;
                if (len64 > rem_in_chunk || len64 > rem_in_slice) {
                    if (out_error) *out_error = "EngCmdNop crosses 256B ECB chunk boundary or EOF";
                    return false;
                }
                cmd_bytes = len64;
                break;
            }
            case ::ge::kEcbStaticDescV2: {
                if (!is_static) {
                    if (out_error) *out_error = "EngCmdStaticDescV2 found inside dynamic ECB";
                    return false;
                }
                cmd_bytes = sizeof(::ge::EngCmdStaticDescV2);
                if (cmd_bytes > rem_in_chunk || cmd_bytes > rem_in_slice) {
                    if (out_error) *out_error = "EngCmdStaticDescV2 crosses 256B chunk boundary or EOF";
                    return false;
                }
                ::ge::EngCmdStaticDescV2 cmd{};
                std::memcpy(&cmd, data + pos, sizeof(cmd));
                if (cmd.size == 0u || cmd.size > kMaxStaticDescBytes) {
                    if (out_error) *out_error = "EngCmdStaticDescV2 size outside [1, 8191]";
                    return false;
                }
                if (cmd.addr_index != ::ge::kRecipeBaseIndex0) {
                    if (out_error) *out_error = "EngCmdStaticDescV2 addr_index != 0 (PMMU hazard)";
                    return false;
                }
                const uint64_t off64 = cmd.addr_offset;
                const uint64_t sz64  = cmd.size;
                if (off64 < payload_offset || off64 > total_image_bytes ||
                    sz64 > total_image_bytes - off64) {
                    if (out_error) {
                        *out_error = "EngCmdStaticDescV2 addr_offset outside payload region";
                    }
                    return false;
                }
                // P0-2: Confirm every static descriptor chunk contains whole valid QMAN packets.
                std::string qerr;
                if (!split_qman_static_payload(img_base + off64,
                                               static_cast<size_t>(sz64),
                                               qman_check,
                                               &qerr,
                                               kMaxStaticDescBytes) ||
                    qman_check.size() != 1u) {
                    if (out_error) {
                        *out_error = "EngCmdStaticDescV2 contains invalid/split QMAN packet: " + qerr;
                    }
                    return false;
                }
                ++out_static_descs;
                out_max_static_sz = std::max<uint32_t>(out_max_static_sz, cmd.size);
                break;
            }
            case ::ge::kEcbSchedDma: {
                if (is_static) {
                    if (out_error) *out_error = "EngCmdSchedDma found inside static ECB";
                    return false;
                }
                cmd_bytes = sizeof(::ge::EngCmdSchedDma);
                if (cmd_bytes > rem_in_chunk || cmd_bytes > rem_in_slice) {
                    if (out_error) *out_error = "EngCmdSchedDma crosses 256B chunk boundary or EOF";
                    return false;
                }
                ::ge::EngCmdSchedDma cmd{};
                std::memcpy(&cmd, data + pos, sizeof(cmd));
                if (cmd.size == 0u || cmd.size > kMaxSchedDmaBytes) {
                    if (out_error) *out_error = "EngCmdSchedDma size outside [1, 1023]";
                    return false;
                }
                if (cmd.addr_index != ::ge::kRecipeBaseIndex0) {
                    if (out_error) *out_error = "EngCmdSchedDma addr_index != 0 (PMMU hazard)";
                    return false;
                }
                const uint64_t off64 = cmd.addr_offset;
                const uint64_t sz64  = cmd.size;
                if (off64 < payload_offset || off64 > total_image_bytes ||
                    sz64 > total_image_bytes - off64) {
                    if (out_error) *out_error = "EngCmdSchedDma WD offset outside payload region";
                    return false;
                }
                ++out_sched_dmas;
                break;
            }
            case ::ge::kEcbSchedDmaV2: {
                // P2-3: Fully validate EngCmdSchedDmaV2 size, addr_index==0, and payload bounds.
                if (is_static) {
                    if (out_error) *out_error = "EngCmdSchedDmaV2 found inside static ECB";
                    return false;
                }
                cmd_bytes = sizeof(::ge::EngCmdSchedDmaV2);
                if (cmd_bytes > rem_in_chunk || cmd_bytes > rem_in_slice) {
                    if (out_error) *out_error = "EngCmdSchedDmaV2 crosses 256B chunk boundary or EOF";
                    return false;
                }
                ::ge::EngCmdSchedDmaV2 cmd{};
                std::memcpy(&cmd, data + pos, sizeof(cmd));
                if (cmd.size == 0u) {
                    if (out_error) *out_error = "EngCmdSchedDmaV2 size == 0";
                    return false;
                }
                if (cmd.addr_index != ::ge::kRecipeBaseIndex0) {
                    if (out_error) *out_error = "EngCmdSchedDmaV2 addr_index != 0 (PMMU hazard)";
                    return false;
                }
                const uint64_t off64 = cmd.addr_offset;
                const uint64_t sz64  = cmd.size;
                if (off64 < payload_offset || off64 > total_image_bytes ||
                    sz64 > total_image_bytes - off64) {
                    if (out_error) *out_error = "EngCmdSchedDmaV2 addr_offset outside payload region";
                    return false;
                }
                break;
            }
            case ::ge::kEcbWdFenceAndExec: {
                if (is_static) {
                    if (out_error) *out_error = "EngCmdWdFenceAndExec found inside static ECB";
                    return false;
                }
                cmd_bytes = sizeof(::ge::EngCmdWdFenceAndExec);
                if (cmd_bytes > rem_in_chunk || cmd_bytes > rem_in_slice) {
                    if (out_error) *out_error = "EngCmdWdFenceAndExec crosses 256B chunk boundary or EOF";
                    return false;
                }
                ++out_wd_execs;
                break;
            }
            case ::ge::kEcbSfg:
            case ::ge::kEcbResetSoset: {
                cmd_bytes = 4ull;
                break;
            }
            default: {
                if (out_error) {
                    *out_error = "Unexpected engine ECB cmd_type=" + std::to_string(cmd_type) +
                                 " at offset " + std::to_string(pos);
                }
                return false;
            }
        }
        pos += cmd_bytes;
    }
    return pos == byte_len;
}

} // namespace

// ============================================================================
// 1. Unified Extended Dynamic Prefill Chunk Buckets (P1-T1-6, P1-T1-7, P1-X1)
// ============================================================================

AdaptivePrefillChunk select_adaptive_chunk(uint32_t remaining_tokens,
                                           uint32_t active_decode_rows,
                                           uint32_t max_chunk_with_decode,
                                           uint32_t max_chunk_idle,
                                           uint32_t max_mixed_step_tokens) noexcept {
    AdaptivePrefillChunk res{};

    uint32_t cap = prefill_decode_tier_cap(active_decode_rows, max_chunk_idle);
    if (active_decode_rows > 0u && max_chunk_with_decode > 0u) {
        cap = std::min<uint32_t>(cap, max_chunk_with_decode);
    }
    if (max_mixed_step_tokens > 0u) {
        if (active_decode_rows >= max_mixed_step_tokens) {
            cap = 0u;
        } else {
            cap = std::min<uint32_t>(cap, max_mixed_step_tokens - active_decode_rows);
        }
    }
    cap = std::min<uint32_t>(cap, kMaxExtendedPrefillBucket);
    res.effective_cap = cap;

    if (remaining_tokens == 0u) {
        return res;
    }

    // Largest pre-baked bucket <= effective_cap.
    uint32_t cap_bucket = 0u;
    for (auto it = kExtendedPrefillRidgeBuckets.rbegin();
         it != kExtendedPrefillRidgeBuckets.rend();
         ++it) {
        if (*it <= cap) {
            cap_bucket = *it;
            break;
        }
    }

    if (cap_bucket < kMinExtendedPrefillBucket) {
        res.deferred = true; // Defer prefill rather than emit unbucketed <64 shape or exceed cap
        return res;
    }

    if (remaining_tokens >= cap_bucket) {
        res.actual_tokens = cap_bucket;
        res.bucket_tokens = cap_bucket;
        res.pad_tokens    = 0u;
        return res;
    }

    // Final remainder < cap_bucket: pad UP to smallest bucket >= remaining_tokens
    // (guaranteed <= cap_bucket, ZERO unbucketed 1..63 shapes!).
    const uint32_t bucket = snap_extended_prefill_bucket(remaining_tokens);
    res.actual_tokens = remaining_tokens;
    res.bucket_tokens = bucket;
    res.pad_tokens    = bucket - remaining_tokens;
    return res;
}

uint32_t select_adaptive_chunk_size(uint32_t remaining_tokens,
                                    uint32_t active_decode_rows,
                                    uint32_t max_chunk_with_decode,
                                    uint32_t max_chunk_idle,
                                    uint32_t max_mixed_step_tokens) noexcept {
    return select_adaptive_chunk(remaining_tokens,
                                 active_decode_rows,
                                 max_chunk_with_decode,
                                 max_chunk_idle,
                                 max_mixed_step_tokens)
        .actual_tokens;
}

uint32_t snap_extended_prefill_bucket(uint32_t tokens) noexcept {
    // P1-T1-7: Never clamp down! Return 0 for 0 or anything above 16,384.
    if (tokens == 0u || tokens > kMaxExtendedPrefillBucket) return 0u;
    for (uint32_t b : kExtendedPrefillRidgeBuckets) {
        if (tokens <= b) return b;
    }
    return 0u;
}

std::vector<AdaptivePrefillChunk> plan_streaming_prefill_chunks(
    uint32_t total_tokens,
    uint32_t active_decode_rows,
    uint32_t max_chunk_with_decode,
    uint32_t max_chunk_idle,
    uint32_t max_mixed_step_tokens) {
    std::vector<AdaptivePrefillChunk> chunks;
    uint32_t rem = total_tokens;
    while (rem > 0u) {
        const AdaptivePrefillChunk c = select_adaptive_chunk(rem,
                                                             active_decode_rows,
                                                             max_chunk_with_decode,
                                                             max_chunk_idle,
                                                             max_mixed_step_tokens);
        if (c.deferred || c.actual_tokens == 0u || c.actual_tokens > rem) {
            chunks.clear();
            return chunks;
        }
        chunks.push_back(c);
        rem -= c.actual_tokens;
    }
    return chunks;
}

// ============================================================================
// 2. Anti-Stale FNV-1a-64 Kernel Hash Helpers
// ============================================================================

uint64_t fnv1a_64(const uint8_t* data, size_t len, uint64_t seed) noexcept {
    uint64_t h = seed;
    if (!data || len == 0u) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnv1a64Prime;
    }
    return h;
}

uint64_t combine_kernel_code_hashes(const uint64_t* hashes, size_t count) noexcept {
    if (!hashes || count == 0u) return 0ull;
    const uint64_t count_le = to_le64(static_cast<uint64_t>(count));
    uint64_t h = fnv1a_64(reinterpret_cast<const uint8_t*>(&count_le),
                          sizeof(count_le),
                          kFnv1a64OffsetBasis);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t word_le = to_le64(hashes[i]);
        h = fnv1a_64(reinterpret_cast<const uint8_t*>(&word_le), sizeof(word_le), h);
    }
    return (h == 0ull) ? 1ull : h;
}

// ============================================================================
// 3. Gaudi 2 QMAN Packet-Aware Static Payload Walker (P0-2)
// ============================================================================

std::optional<uint32_t> decode_qman_packet_bytes(const uint8_t* data,
                                                 size_t remaining) noexcept {
    if (!data || remaining < 8u) return std::nullopt;
    const uint32_t word0  = load_le32(data + 0u);
    const uint32_t word1  = load_le32(data + 4u);
    // Intel MIT `gaudi2_packets.h:13`: PACKET_HEADER_PACKET_ID_SHIFT = 56 (bit 24 of word1), 5 bits.
    const uint32_t opcode = (word1 >> 24u) & 0x1Fu;

    uint64_t pkt_bytes = 0ull;
    switch (opcode) {
        case 0x01u: // PACKET_WREG_32
        case 0x04u: // PACKET_MSG_SHORT
        case 0x06u: // PACKET_REPEAT
        case 0x08u: // PACKET_FENCE
        case 0x0Au: // PACKET_NOP
        case 0x0Bu: // PACKET_STOP
        case 0x0Cu: // PACKET_ARB_POINT
        case 0x0Du: // PACKET_WAIT
        case 0x12u: // PACKET_WREG_64_SHORT
            pkt_bytes = 8ull;
            break;
        case 0x03u: // PACKET_MSG_LONG
        case 0x05u: // PACKET_CP_DMA
        case 0x07u: // PACKET_MSG_PROT
        case 0x0Fu: // PACKET_LOAD_AND_EXE
        case 0x13u: // PACKET_WREG_64_LONG
            pkt_bytes = 16ull;
            break;
        case 0x09u: // PACKET_LIN_DMA
        case 0x0Eu: // PACKET_CB_LIST
            pkt_bytes = 24ull;
            break;
        case 0x02u: // PACKET_WREG_BULK (8 + 8 * size64)
        case 0x10u: // PACKET_WRITE_ARC_STREAM (8 + 8 * size64)
            pkt_bytes = 8ull + static_cast<uint64_t>(word0 & 0xFFFFu) * 8ull;
            break;
        default:
            return std::nullopt; // Unknown opcode: fail closed
    }

    if (pkt_bytes > remaining || pkt_bytes > std::numeric_limits<uint32_t>::max()) {
        return std::nullopt; // Truncated packet body
    }
    return static_cast<uint32_t>(pkt_bytes);
}

bool split_qman_static_payload(const uint8_t* data,
                               size_t len,
                               std::vector<QmanStaticChunk>& out_chunks,
                               std::string* out_error,
                               uint32_t max_chunk_bytes) {
    out_chunks.clear();
    if (!data || len == 0u) {
        if (out_error) *out_error = "Static QMAN payload is empty";
        return false;
    }
    if ((len % 8u) != 0u) {
        if (out_error) *out_error = "Static QMAN payload length is not 8-byte aligned";
        return false;
    }
    if (len > std::numeric_limits<uint32_t>::max()) {
        if (out_error) *out_error = "Static QMAN payload exceeds 32-bit size limit";
        return false;
    }
    if (max_chunk_bytes < 8u || max_chunk_bytes > kMaxStaticDescBytes) {
        if (out_error) *out_error = "max_chunk_bytes outside [8, 8191]";
        return false;
    }

    size_t pos = 0u;
    uint32_t chunk_start = 0u;
    uint32_t chunk_size  = 0u;
    uint32_t chunk_pkts  = 0u;

    while (pos < len) {
        const auto pkt_opt = decode_qman_packet_bytes(data + pos, len - pos);
        if (!pkt_opt.has_value()) {
            const uint32_t op = (len - pos >= 8u) ? ((load_le32(data + pos + 4u) >> 24u) & 0x1Fu) : 0xFFu;
            if (out_error) {
                char hex_buf[16];
                std::snprintf(hex_buf, sizeof(hex_buf), "0x%02X", op);
                *out_error = "Invalid or truncated QMAN packet at byte offset " +
                             std::to_string(pos) + " (opcode=" + hex_buf + ")";
            }
            out_chunks.clear();
            return false;
        }
        const uint32_t pkt_len = *pkt_opt;
        if (pkt_len > max_chunk_bytes) {
            if (out_error) {
                *out_error = "Single QMAN packet at byte offset " + std::to_string(pos) +
                             " has size " + std::to_string(pkt_len) + " B > " +
                             std::to_string(max_chunk_bytes) + " B 13-bit static desc limit";
            }
            out_chunks.clear();
            return false;
        }

        if (chunk_size > 0u && static_cast<uint64_t>(chunk_size) + pkt_len > max_chunk_bytes) {
            out_chunks.push_back(QmanStaticChunk{chunk_start, chunk_size, chunk_pkts});
            chunk_start = static_cast<uint32_t>(pos);
            chunk_size  = 0u;
            chunk_pkts  = 0u;
        }
        chunk_size += pkt_len;
        ++chunk_pkts;
        pos += pkt_len;
    }

    if (chunk_size > 0u) {
        out_chunks.push_back(QmanStaticChunk{chunk_start, chunk_size, chunk_pkts});
    }
    return !out_chunks.empty();
}

// ============================================================================
// 4. MME Dual-Output (`Cout0 + Cout1`) & TPC Hardware Descriptor Helpers
// ============================================================================

bool enable_mme_dual_output(std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& desc_dwords,
                            uint32_t& cmd_reg_io,
                            uint64_t addr_cout0,
                            uint64_t addr_cout1,
                            bool alias_agu_out1_from_agu0,
                            bool patch_cout0_base) noexcept {
    if (addr_cout0 == 0ull || addr_cout1 == 0ull) {
        return false;
    }
    desc_dwords[kMmeDescHeaderLowIdx] |= (kMmeHeaderStoreEn0Bit | kMmeHeaderStoreEn1Bit);
    desc_dwords[kMmeDescCout1AddrLoIdx]      = static_cast<uint32_t>(addr_cout1 & 0xFFFFFFFFull);
    desc_dwords[kMmeDescCout1AddrLoIdx + 1u] = static_cast<uint32_t>(addr_cout1 >> 32u);
    if (patch_cout0_base) {
        desc_dwords[kMmeDescCout0AddrLoIdx]      = static_cast<uint32_t>(addr_cout0 & 0xFFFFFFFFull);
        desc_dwords[kMmeDescCout0AddrLoIdx + 1u] = static_cast<uint32_t>(addr_cout0 >> 32u);
    }
    uint32_t cmd = (cmd_reg_io == 0u) ? ::ge::kMmeCommitAllMask : cmd_reg_io;
    if (alias_agu_out1_from_agu0) {
        cmd |= kMmeCmdDualOutAliasMask;
    } else {
        cmd &= ~kMmeCmdDualOutAliasMask;
    }
    cmd_reg_io = cmd;
    return true;
}

bool is_mme_dual_output_valid(const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& desc_dwords,
                              uint32_t cmd_reg,
                              bool allow_agu_alias) noexcept {
    const uint32_t hdr = desc_dwords[kMmeDescHeaderLowIdx];
    const bool both_stores = (hdr & (kMmeHeaderStoreEn0Bit | kMmeHeaderStoreEn1Bit)) ==
                             (kMmeHeaderStoreEn0Bit | kMmeHeaderStoreEn1Bit);
    const uint64_t cout1 = static_cast<uint64_t>(desc_dwords[kMmeDescCout1AddrLoIdx]) |
                           (static_cast<uint64_t>(desc_dwords[kMmeDescCout1AddrLoIdx + 1u]) << 32u);
    const uint64_t cout0 = static_cast<uint64_t>(desc_dwords[kMmeDescCout0AddrLoIdx]) |
                           (static_cast<uint64_t>(desc_dwords[kMmeDescCout0AddrLoIdx + 1u]) << 32u);
    const bool agu_cout_enabled = (cmd_reg & 0x00000180u) == 0x00000180u;
    // Gate D2 live silicon proof: 0x6000 (aguOut1 aliased from aguOut0) clobbers WBC port 1
    // offset 128 -> 0 on 256-wide Gaudi 2 MME descriptors, leaving half the output poison.
    const bool alias_ok = allow_agu_alias || ((cmd_reg & kMmeCmdDualOutAliasMask) == 0u);
    return both_stores && cout0 != 0ull && cout1 != 0ull && agu_cout_enabled && alias_ok;
}

void set_tpc_tensor_dup_oob(::ge::BlockTpcTensor& tensor, bool enable) noexcept {
    if (enable) tensor.tensor_config |= kTpcTensorCfgDupOobBit;
    else        tensor.tensor_config &= ~kTpcTensorCfgDupOobBit;
}

void set_tpc_tensor_prefetch_disable(::ge::BlockTpcTensor& tensor, bool disable) noexcept {
    if (disable) tensor.tensor_config |= kTpcTensorCfgTPrefDisBit;
    else         tensor.tensor_config &= ~kTpcTensorCfgTPrefDisBit;
}

void set_tpc_tensor_l0_bypass(::ge::BlockTpcTensor& tensor, bool bypass) noexcept {
    if (bypass) tensor.tensor_config |= kTpcTensorCfgL0cdBit;
    else        tensor.tensor_config &= ~kTpcTensorCfgL0cdBit;
}

bool set_tpc_tensor_rmw(::ge::BlockTpcTensor& tensor, TpcRmwOp op, bool enable) noexcept {
    const uint32_t op_val = static_cast<uint32_t>(op);
    if (op_val > kTpcRmwOpMax0Add) return false;
    tensor.tensor_config &= ~(kTpcTensorCfgRmwSetMask | kTpcTensorCfgRmwOpMask);
    if (enable) {
        tensor.tensor_config |= kTpcTensorCfgRmwSetMask | (op_val << kTpcTensorCfgRmwOpShift);
    }
    return true;
}

bool set_tpc_two_boxes(::ge::TpcWdCtxt& ctxt,
                       uint8_t dim_index,
                       uint8_t split_tpc_index) noexcept {
    if (dim_index >= 5u) return false;
    if (ctxt.shuffle_index >= ::ge::kTpcComputeEngines) return false;
    if (split_tpc_index == 0u || split_tpc_index >= ::ge::kTpcComputeEngines) return false;
    if (ctxt.box_size[dim_index] < 2u) return false; // Decremented engines must keep box_size >= 1
    ctxt.enable_two_boxes  = 1u;
    ctxt.two_box_dim_index = dim_index & 0x07u;
    ctxt.two_box_tpc_index = split_tpc_index;
    return true;
}

bool configure_tpc_two_boxes(::ge::TpcWdCtxt& ctxt,
                             uint8_t dim_index,
                             uint32_t total_work_units,
                             uint32_t num_engines) noexcept {
    // P1-T1-11: Strictly require 24 Gaudi 2 TPCs, valid shuffle_index, and q >= 1 (zero 0-size boxes!).
    if (dim_index >= 5u || num_engines != ::ge::kTpcComputeEngines) return false;
    if (ctxt.shuffle_index >= ::ge::kTpcComputeEngines) return false;
    if (total_work_units < num_engines) return false; // q must be >= 1

    const uint32_t q   = total_work_units / num_engines;
    const uint32_t rem = total_work_units % num_engines;
    ctxt.grid_size[dim_index] = total_work_units;
    if (rem == 0u) {
        ctxt.box_size[dim_index] = q;
        ctxt.enable_two_boxes    = 0u;
        ctxt.two_box_dim_index   = 0u;
        ctxt.two_box_tpc_index   = 0u;
    } else {
        // Intel `gaudi2_arc_eng_packets.h:941-945`: split is counted from `ctxt.shuffle_index`.
        ctxt.box_size[dim_index] = q + 1u;
        ctxt.enable_two_boxes    = 1u;
        ctxt.two_box_dim_index   = dim_index & 0x07u;
        ctxt.two_box_tpc_index   = static_cast<uint8_t>(rem);
    }
    return true;
}

// ============================================================================
// 5. 8-EDMA Full Reclaim Planner (P1-T1-9, P1-T1-10)
// ============================================================================

bool encode_nic_edma_lin_ops_v3(uint64_t src_va,
                                uint64_t dst_va,
                                uint64_t transfer_bytes,
                                uint32_t sob_addr_lsb,
                                ArcCmdNicEdmaLinOpsV3& out_cmd,
                                uint8_t input_datasize,
                                uint8_t output_datasize,
                                uint8_t dtype) noexcept {
    if (src_va == 0ull || dst_va == 0ull || transfer_bytes == 0ull ||
        transfer_bytes > 0xFFFFFFFFull) {
        return false;
    }
    // P1-T1-10: Reject SOB address 0 (0xF8000000).
    if ((sob_addr_lsb & 0x07FFFFFFu) == 0u) {
        return false;
    }
    if (input_datasize > 2u || output_datasize > 2u || dtype > 3u) {
        return false;
    }
    if ((src_va >> 56u) != (dst_va >> 56u)) {
        return false;
    }
    out_cmd = ArcCmdNicEdmaLinOpsV3{};
    out_cmd.opcode             = kNicEdmaCmdLinOpsV3Opcode;
    out_cmd.sob_address        = sob_addr_lsb & 0x07FFFFFFu;
    out_cmd.input_datasize     = input_datasize & 0x03u;
    out_cmd.output_datasize    = output_datasize & 0x03u;
    out_cmd.dtype              = dtype & 0x03u;
    out_cmd.transfer_size      = static_cast<uint32_t>(transfer_bytes);
    out_cmd.dst_addr_lo        = static_cast<uint32_t>(dst_va & 0xFFFFFFFFull);
    out_cmd.dst_addr_hi        = static_cast<uint32_t>(dst_va >> 32u);
    out_cmd.src_addr_lo        = static_cast<uint32_t>(src_va & 0xFFFFFFFFull);
    out_cmd.src_addr_hi        = static_cast<uint32_t>((src_va >> 32u) & 0x00FFFFFFull);
    return true;
}

bool EightEdmaTransferPlan::build(const EightEdmaConfig& cfg,
                                  EightEdmaTransferPlan& out_plan) noexcept {
    out_plan = EightEdmaTransferPlan{};
    out_plan.silicon_validated = kEightEdmaSiliconValidated;
    out_plan.dma_commit_reg    = kEdmaCommitLinearWrCompEn;

    if (cfg.src_va == 0ull || cfg.dst_va == 0ull || cfg.total_bytes == 0ull) return false;
    if ((cfg.src_va % ::ge::kSramAlignBytes) != 0ull) return false;
    if ((cfg.dst_va % ::ge::kSramAlignBytes) != 0ull) return false;
    if ((cfg.total_bytes % ::ge::kSramAlignBytes) != 0ull) return false;
    if (cfg.total_bytes > 0xFFFFFFFFull) return false;
    if (cfg.dst_bank_capacity_bytes != 0ull && cfg.total_bytes > cfg.dst_bank_capacity_bytes) {
        return false;
    }
    if (!::ge::is_valid_world_size(cfg.world_size)) return false;
    if (cfg.shuffle_index >= kComputeEdmaCount) return false;
    if (cfg.wait_mme_sob_pair > 3u || cfg.edma_sub_soset_id > 1u) return false;
    if (cfg.src_va > std::numeric_limits<uint64_t>::max() - cfg.total_bytes) return false;
    if (cfg.dst_va > std::numeric_limits<uint64_t>::max() - cfg.total_bytes) return false;

    const bool reclaim_eligible = !cfg.hcl_scaleup_nic_active &&
                                  (cfg.world_size == 1u || cfg.using_fast_ar_shm);
    const bool use_eight = reclaim_eligible &&
                           (kEightEdmaSiliconValidated || cfg.allow_unvalidated_dry_run);

    // P1-T1-10: Reject `nic_sob_addr_lsb == 0` whenever 8-EDMA reclaim is active!
    if (use_eight && (cfg.nic_sob_addr_lsb & 0x07FFFFFFu) == 0u) {
        return false;
    }

    out_plan.reclaim_eligible      = reclaim_eligible;
    out_plan.gated_by_silicon_flag = reclaim_eligible && !use_eight;
    out_plan.dry_run_only          = use_eight && !kEightEdmaSiliconValidated;
    out_plan.live_dispatchable     = use_eight ? kEightEdmaSiliconValidated
                                               : ::ge::kEdmaPingPongSiliconValidated;
    out_plan.active_engines        = use_eight ? kTotalReclaimEdmaCount : kComputeEdmaCount;
    out_plan.total_bytes           = cfg.total_bytes;

    const uint64_t total_chunks = cfg.total_bytes / ::ge::kSramAlignBytes;
    const uint64_t base_chunks  = total_chunks / out_plan.active_engines;
    const uint64_t rem_chunks   = total_chunks % out_plan.active_engines;

    uint64_t cursor = 0ull;
    for (uint32_t e = 0u; e < kTotalReclaimEdmaCount; ++e) {
        uint64_t slice_bytes = 0ull;
        if (e < out_plan.active_engines) {
            const uint64_t c = base_chunks + ((e < rem_chunks) ? 1ull : 0ull);
            slice_bytes = c * ::ge::kSramAlignBytes;
        }
        out_plan.offset[e] = cursor;
        out_plan.size[e]   = slice_bytes;

        EightEdmaEngineSlice& s = out_plan.slices[e];
        s.engine_idx      = e;
        s.engine_name     = kGaudi2EdmaEngineNames[e];
        s.is_network_edma = (e >= kComputeEdmaCount);
        s.offset          = cursor;
        s.size            = slice_bytes;
        s.src_va          = cfg.src_va + cursor;
        s.dst_va          = cfg.dst_va + cursor;
        s.dma_commit_reg  = kEdmaCommitLinearWrCompEn;

        if (e < kComputeEdmaCount) {
            out_plan.compute_subrange_bytes += slice_bytes;
            if (slice_bytes > 0ull) ++out_plan.compute_engines_used;
        } else {
            out_plan.network_subrange_bytes += slice_bytes;
            if (slice_bytes > 0ull) ++out_plan.network_engines_used;
        }
        cursor += slice_bytes;
    }

    if (cursor != cfg.total_bytes ||
        out_plan.offset[kTotalReclaimEdmaCount - 1u] + out_plan.size[kTotalReclaimEdmaCount - 1u] !=
            cfg.total_bytes) {
        out_plan = EightEdmaTransferPlan{};
        return false;
    }

    // Check if all 5 compute engines have strictly EQUAL non-zero box sizes (0 overlap!).
    bool equal_compute_boxes = (out_plan.compute_engines_used == kComputeEdmaCount) &&
                               (out_plan.size[0] > 0ull);
    for (uint32_t e = 1u; equal_compute_boxes && e < kComputeEdmaCount; ++e) {
        if (out_plan.size[e] != out_plan.size[0]) equal_compute_boxes = false;
    }
    if (cfg.require_equal_compute_boxes && !equal_compute_boxes) {
        out_plan = EightEdmaTransferPlan{};
        return false;
    }

    auto init_common_wd = [&](::ge::EdmaWdCtxt& w, uint8_t shuf) noexcept {
        w = ::ge::EdmaWdCtxt{};
        w.dma_commit_reg     = kEdmaCommitLinearWrCompEn; // 0x80000001u
        w.dma_op             = ::ge::kEdmaOpMemcpyLinear;
        w.switch_bit         = cfg.switch_bit ? 1u : 0u;
        w.shuffle_index      = shuf & 0x07u;
        w.use_alternate_addr = 0u;
        w.dma_operand        = ::ge::kEdmaOperandSrc;
        w.sig_inc_value      = cfg.sig_inc_value;
        if (cfg.wait_mme_threshold > 0u) {
            w.virtual_sob_bitmap   = ::ge::kVirtSobBitMme;
            w.virt_sob_ids.mme_raw = ::ge::pack_mme_virt_sob(cfg.wait_mme_threshold,
                                                             cfg.wait_mme_sob_pair);
        }
        w.virt_sob_ids.edma_raw = ::ge::pack_edma_virt_sob(0u, cfg.edma_sub_soset_id);
    };

    // P1-T1-9: Always populate exact, strictly DISJOINT per-engine WD contexts (`box_size == size[e]`).
    for (uint32_t e = 0u; e < kComputeEdmaCount; ++e) {
        const uint64_t sz = out_plan.size[e];
        if (sz == 0ull) {
            out_plan.per_engine_wd_ctxts[e] = ::ge::EdmaWdCtxt{};
            continue;
        }
        ::ge::EdmaWdCtxt& pw = out_plan.per_engine_wd_ctxts[e];
        init_common_wd(pw, static_cast<uint8_t>((cfg.shuffle_index + e) % kComputeEdmaCount));
        auto fill_single = [&](::ge::EdmaTensor& t, uint64_t va) noexcept {
            t.grid_size[0]  = static_cast<uint32_t>(sz);
            t.grid_size[1]  = 1u; t.grid_size[2] = 1u; t.grid_size[3] = 1u; t.grid_size[4] = 1u;
            t.box_size[0]   = static_cast<uint32_t>(sz);
            t.box_size[1]   = 1u; t.box_size[2]  = 1u; t.box_size[3]  = 1u; t.box_size[4]  = 1u;
            t.addr_offset   = va;
            t.box_offset[0] = 0u;
        };
        fill_single(pw.src_tensor, out_plan.slices[e].src_va);
        fill_single(pw.dst_tensor, out_plan.slices[e].dst_va);
    }

    // Populate shared `compute_wd_ctxt` ONLY when all 5 compute boxes are identical (0 overlap!).
    // When boxes differ (e.g. 768 B = 256/128/128/128/128), `compute_wd_ctxt` stays zeroed so
    // no caller can ever dispatch overlapping clamped boxes.
    if (equal_compute_boxes) {
        out_plan.uses_shared_compute_wd_ctxt      = true;
        out_plan.uses_per_engine_compute_wd_ctxts = false;
        ::ge::EdmaWdCtxt& sw = out_plan.compute_wd_ctxt;
        init_common_wd(sw, cfg.shuffle_index);
        const uint32_t box_u32 = static_cast<uint32_t>(out_plan.size[0]);
        const uint32_t tot_u32 = static_cast<uint32_t>(out_plan.compute_subrange_bytes);
        auto fill_shared = [&](::ge::EdmaTensor& t, uint64_t base_va) noexcept {
            t.grid_size[0] = tot_u32;
            t.grid_size[1] = 1u; t.grid_size[2] = 1u; t.grid_size[3] = 1u; t.grid_size[4] = 1u;
            t.box_size[0]  = box_u32;
            t.box_size[1]  = 1u; t.box_size[2]  = 1u; t.box_size[3]  = 1u; t.box_size[4]  = 1u;
            t.addr_offset  = base_va;
            for (uint32_t e = 0u; e < kComputeEdmaCount; ++e) {
                t.box_offset[e] = static_cast<uint32_t>(out_plan.offset[e]);
            }
        };
        fill_shared(sw.src_tensor, cfg.src_va);
        fill_shared(sw.dst_tensor, cfg.dst_va);
    } else {
        out_plan.uses_shared_compute_wd_ctxt      = false;
        out_plan.uses_per_engine_compute_wd_ctxts = true;
        out_plan.compute_wd_ctxt                  = ::ge::EdmaWdCtxt{};
    }

    bool all_nic_ok = (out_plan.network_engines_used > 0u);
    for (uint32_t i = 0u; i < kNetworkEdmaCount; ++i) {
        const EightEdmaEngineSlice& ns = out_plan.slices[kComputeEdmaCount + i];
        if (ns.size == 0ull) continue;
        if (!encode_nic_edma_lin_ops_v3(ns.src_va,
                                        ns.dst_va,
                                        ns.size,
                                        cfg.nic_sob_addr_lsb,
                                        out_plan.nic_lin_ops[i])) {
            all_nic_ok = false;
        }
    }
    out_plan.nic_lin_ops_encoded = all_nic_ok;
    out_plan.valid = true;
    return true;
}

// ============================================================================
// 6. True 2-Stream Dual-Step MicroBatch A/B SOB Allocator & DAG Verifier
// ============================================================================

DualStreamSobAllocator::DualStreamSobAllocator(uint32_t phys_sob_base,
                                               uint32_t phys_sob_count) noexcept
    : phys_base_(phys_sob_base), phys_count_(phys_sob_count) {}

bool DualStreamSobAllocator::reset(bool so_set_released) noexcept {
    // P1-T1-8: Refuse to zero software threshold cursors while hardware SO set holds prior counts.
    if (!so_set_released) return false;
    state_[0] = LaneState{};
    state_[1] = LaneState{};
    masks_[0] = StreamSobMasks{};
    masks_[1] = StreamSobMasks{};
    return true;
}

std::optional<StreamSobToken> DualStreamSobAllocator::alloc_tpc_signal(
    uint8_t lane_id, uint16_t inc_div32) noexcept {
    if (inc_div32 == 0u || inc_div32 > kMaxTpcVirtSobThresholdDiv32) return std::nullopt;
    const uint8_t p = lane_id & 1u;
    LaneState& st = state_[p];

    if (static_cast<uint32_t>(st.tpc_thresh) + inc_div32 > kMaxTpcVirtSobThresholdDiv32) {
        if (st.tpc_slot_idx >= 15u) return std::nullopt;
        ++st.tpc_slot_idx;
        st.tpc_thresh = inc_div32;
    } else {
        st.tpc_thresh = static_cast<uint16_t>(st.tpc_thresh + inc_div32);
    }

    const uint8_t sob_offset = static_cast<uint8_t>(st.tpc_slot_idx * 2u + p);
    masks_[p].tpc_sob_mask |= (1u << sob_offset);

    StreamSobToken tok{};
    tok.lane_id   = lane_id;
    tok.vsob_bit  = ::ge::kVirtSobBitTpc;
    tok.raw_vsob  = ::ge::pack_tpc_virt_sob(sob_offset, st.tpc_thresh);
    tok.sob_slot  = sob_offset;
    tok.threshold = st.tpc_thresh;
    return tok;
}

std::optional<StreamSobToken> DualStreamSobAllocator::alloc_tpc_signal_for_engines(
    uint8_t lane_id, uint32_t num_tpc_engines, uint16_t sig_inc_value) noexcept {
    const auto units = compute_tpc_vsob_threshold_units(num_tpc_engines, sig_inc_value);
    if (!units.has_value()) return std::nullopt;
    return alloc_tpc_signal(lane_id, *units);
}

std::optional<StreamSobToken> DualStreamSobAllocator::alloc_mme_signal(
    uint8_t lane_id, uint16_t inc) noexcept {
    if (inc == 0u || inc > kMaxMmeVirtSobThreshold) return std::nullopt;
    const uint8_t p = lane_id & 1u;
    LaneState& st = state_[p];

    if (static_cast<uint32_t>(st.mme_thresh) + inc > kMaxMmeVirtSobThreshold) {
        if (st.mme_pair_idx >= 1u) return std::nullopt;
        ++st.mme_pair_idx;
        st.mme_thresh = inc;
    } else {
        st.mme_thresh = static_cast<uint16_t>(st.mme_thresh + inc);
    }

    const uint8_t pair_id = static_cast<uint8_t>(st.mme_pair_idx * 2u + p);
    masks_[p].mme_pair_mask     = static_cast<uint8_t>(masks_[p].mme_pair_mask | (1u << pair_id));
    masks_[p].mme_phys_sob_mask = static_cast<uint8_t>(masks_[p].mme_phys_sob_mask |
                                                       (0x03u << (pair_id * 2u)));

    StreamSobToken tok{};
    tok.lane_id   = lane_id;
    tok.vsob_bit  = ::ge::kVirtSobBitMme;
    tok.raw_vsob  = ::ge::pack_mme_virt_sob(st.mme_thresh, pair_id);
    tok.sob_slot  = pair_id;
    tok.threshold = st.mme_thresh;
    return tok;
}

std::optional<StreamSobToken> DualStreamSobAllocator::alloc_edma_signal(
    uint8_t lane_id, uint16_t inc) noexcept {
    if (inc == 0u || inc > kMaxEdmaVirtSobThreshold) return std::nullopt;
    const uint8_t p = lane_id & 1u;
    LaneState& st = state_[p];

    if (static_cast<uint32_t>(st.edma_thresh) + inc > kMaxEdmaVirtSobThreshold) {
        return std::nullopt;
    }
    st.edma_thresh = static_cast<uint16_t>(st.edma_thresh + inc);

    const uint8_t sub_soset = p;
    masks_[p].edma_sub_mask  = static_cast<uint8_t>(masks_[p].edma_sub_mask | (1u << sub_soset));
    masks_[p].edma_phys_mask = static_cast<uint16_t>(masks_[p].edma_phys_mask |
                                                     ((sub_soset == 0u) ? kStreamAEdmaPhysAllowedMask
                                                                        : kStreamBEdmaPhysAllowedMask));

    StreamSobToken tok{};
    tok.lane_id   = lane_id;
    tok.vsob_bit  = ::ge::kVirtSobBitEdma;
    tok.raw_vsob  = ::ge::pack_edma_virt_sob(st.edma_thresh, sub_soset);
    tok.sob_slot  = sub_soset;
    tok.threshold = st.edma_thresh;
    return tok;
}

std::optional<StreamSobToken> DualStreamSobAllocator::alloc_phys_sob(uint8_t lane_id) noexcept {
    const uint8_t p = lane_id & 1u;
    LaneState& st = state_[p];
    const uint64_t rel_off = static_cast<uint64_t>(st.phys_next_idx) * 2ull + p;
    if (rel_off >= phys_count_) return std::nullopt;
    ++st.phys_next_idx;
    if (rel_off < 64ull) {
        masks_[p].phys_sob_mask |= (1ull << rel_off);
    }

    StreamSobToken tok{};
    tok.lane_id   = lane_id;
    tok.vsob_bit  = 0u;
    tok.raw_vsob  = 0u;
    tok.sob_slot  = static_cast<uint16_t>(phys_base_ + rel_off);
    tok.threshold = 1u;
    return tok;
}

bool DualStreamSobAllocator::are_streams_strictly_disjoint() const noexcept {
    const StreamSobMasks& a = masks_[0];
    const StreamSobMasks& b = masks_[1];
    const bool tpc_ok  = (a.tpc_sob_mask & b.tpc_sob_mask) == 0u &&
                         (a.tpc_sob_mask & ~kStreamATpcSobAllowedMask) == 0u &&
                         (b.tpc_sob_mask & ~kStreamBTpcSobAllowedMask) == 0u;
    const bool mme_ok  = (a.mme_pair_mask & b.mme_pair_mask) == 0u &&
                         (a.mme_phys_sob_mask & b.mme_phys_sob_mask) == 0u &&
                         (a.mme_pair_mask & ~kStreamAMmePairAllowedMask) == 0u &&
                         (b.mme_pair_mask & ~kStreamBMmePairAllowedMask) == 0u;
    const bool edma_ok = (a.edma_sub_mask & b.edma_sub_mask) == 0u &&
                         (a.edma_phys_mask & b.edma_phys_mask) == 0u &&
                         (a.edma_sub_mask & ~kStreamAEdmaSubAllowedMask) == 0u &&
                         (b.edma_sub_mask & ~kStreamBEdmaSubAllowedMask) == 0u;
    const bool phys_ok = (a.phys_sob_mask & b.phys_sob_mask) == 0ull;
    return tpc_ok && mme_ok && edma_ok && phys_ok;
}

DualStreamDagReport verify_dual_stream_dag(const std::vector<DualStreamDagNode>& nodes) {
    DualStreamDagReport rpt{};
    rpt.node_count = static_cast<uint32_t>(nodes.size());
    if (nodes.empty()) {
        rpt.valid = true;
        rpt.acyclic = true;
        rpt.sobs_strictly_disjoint = true;
        return rpt;
    }

    const size_t n = nodes.size();
    std::unordered_map<uint32_t, size_t> id_to_idx;
    id_to_idx.reserve(n * 2u);
    for (size_t i = 0; i < n; ++i) {
        if (!id_to_idx.emplace(nodes[i].node_id, i).second) {
            rpt.error = "Duplicate node_id " + std::to_string(nodes[i].node_id) + " in dual-stream DAG";
            return rpt;
        }
        if (DualStreamSobAllocator::is_stream_a(nodes[i].lane_id)) ++rpt.stream_a_nodes;
        else                                                        ++rpt.stream_b_nodes;

        if (!validate_vsob_for_lane(nodes[i].wait_vsob_bitmap,
                                    nodes[i].wait_vsob_ids,
                                    nodes[i].lane_id)) {
            ++rpt.invalid_vsob_parity_nodes;
        }
    }

    std::vector<uint32_t> eff_slot(n, 0u);
    std::vector<uint32_t> eff_thresh(n, 0u);
    uint32_t auto_total[3][2]  = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint16_t auto_slot[3][2]   = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint16_t auto_thresh[3][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    for (size_t i = 0; i < n; ++i) {
        const uint8_t grp = engine_group_for_dag_class(nodes[i].engine);
        const uint8_t gs  = group_slot_index(grp);
        if (gs >= 3u) continue;
        const uint8_t p = nodes[i].lane_id & 1u;
        step_ordinal_pair(gs, 1u, auto_total[gs][p], auto_slot[gs][p], auto_thresh[gs][p]);
        uint32_t exp_slot = 0u;
        uint32_t exp_thr  = 0u;
        decompose_explicit_ordinal(gs,
                                   nodes[i].prod_signal_ordinal,
                                   nodes[i].prod_sob_slot_idx,
                                   nodes[i].prod_sob_threshold,
                                   exp_slot,
                                   exp_thr);
        max_slot_thresh(auto_slot[gs][p], auto_thresh[gs][p],
                        exp_slot, exp_thr,
                        eff_slot[i], eff_thresh[i]);
    }

    std::vector<std::vector<size_t>> adj(n);
    std::vector<uint32_t> indeg(n, 0u);

    for (size_t v = 0; v < n; ++v) {
        const DualStreamDagNode& dst = nodes[v];
        const uint8_t dst_grp = engine_group_for_dag_class(dst.engine);
        for (uint32_t dep_id : dst.deps) {
            const auto it = id_to_idx.find(dep_id);
            if (it == id_to_idx.end()) {
                ++rpt.invalid_dep_edges;
                continue;
            }
            const size_t u = it->second;
            adj[u].push_back(v);
            ++indeg[v];
            ++rpt.edge_count;

            const bool same_stream =
                DualStreamSobAllocator::is_stream_a(nodes[u].lane_id) ==
                DualStreamSobAllocator::is_stream_a(dst.lane_id);
            if (!same_stream && !dst.explicit_sync_barrier) {
                ++rpt.false_cross_stream_edges;
            }

            // P0-1 + N-2: Every compute cross-engine dependency MUST have a matching hardware
            // virtual-SOB wait whose threshold is >= the producer's cumulative signal ordinal!
            const uint8_t src_grp = engine_group_for_dag_class(nodes[u].engine);
            if (src_grp != 0xFFu && dst_grp != 0xFFu && src_grp != dst_grp) {
                const uint8_t req_bit = vsob_bit_for_engine_group(src_grp);
                bool had_active = false;
                if (!vsob_wait_satisfies_ordinal(dst.wait_vsob_bitmap,
                                                 dst.wait_vsob_ids,
                                                 req_bit,
                                                 eff_slot[u],
                                                 eff_thresh[u],
                                                 &had_active)) {
                    ++rpt.unsynced_cross_engine_edges;
                    if (had_active) {
                        ++rpt.under_threshold_cross_engine_edges;
                    }
                }
            }
        }
    }

    std::queue<size_t> q;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0u) q.push(i);
    }
    std::vector<size_t> topo;
    topo.reserve(n);
    while (!q.empty()) {
        const size_t u = q.front();
        q.pop();
        topo.push_back(u);
        for (size_t v : adj[u]) {
            if (--indeg[v] == 0u) q.push(v);
        }
    }

    rpt.acyclic = (topo.size() == n);
    rpt.sobs_strictly_disjoint =
        (rpt.invalid_vsob_parity_nodes == 0u) && (rpt.false_cross_stream_edges == 0u);

    if (rpt.acyclic && rpt.invalid_dep_edges == 0u) {
        const size_t words = (n + 63u) / 64u;
        std::vector<uint64_t> anc(n * words, 0ull);
        auto has_anc = [&](size_t node, size_t cand) noexcept -> bool {
            return (anc[node * words + (cand / 64u)] & (1ull << (cand % 64u))) != 0ull;
        };

        for (size_t u : topo) {
            const size_t u_word  = u / 64u;
            const uint64_t u_bit = 1ull << (u % 64u);
            const uint64_t* u_row = anc.data() + u * words;
            for (size_t v : adj[u]) {
                uint64_t* v_row = anc.data() + v * words;
                v_row[u_word] |= u_bit;
                for (size_t w = 0; w < words; ++w) v_row[w] |= u_row[w];
            }
        }

        std::vector<size_t> other_a;
        std::vector<size_t> other_b;
        for (size_t i = 0; i < n; ++i) {
            if (!is_non_mme_engine(nodes[i].engine)) continue;
            if (DualStreamSobAllocator::is_stream_a(nodes[i].lane_id)) other_a.push_back(i);
            else                                                        other_b.push_back(i);
        }

        for (size_t i = 0; i < n; ++i) {
            if (nodes[i].engine != DagEngineClass::MME) continue;
            if (DualStreamSobAllocator::is_stream_a(nodes[i].lane_id)) {
                for (size_t j : other_b) {
                    if (!has_anc(i, j) && !has_anc(j, i)) { ++rpt.concurrent_mme_a_vs_other_b; break; }
                }
            } else {
                for (size_t j : other_a) {
                    if (!has_anc(i, j) && !has_anc(j, i)) { ++rpt.concurrent_mme_b_vs_other_a; break; }
                }
            }
        }
    }

    if (rpt.invalid_dep_edges > 0u) {
        rpt.error = "DAG contains " + std::to_string(rpt.invalid_dep_edges) +
                    " dangling dependency reference(s)";
    } else if (!rpt.acyclic) {
        rpt.error = "DAG contains a dependency cycle (" + std::to_string(topo.size()) +
                    "/" + std::to_string(n) + " nodes ordered)";
    } else if (rpt.unsynced_cross_engine_edges > 0u) {
        rpt.error = "DAG contains " + std::to_string(rpt.unsynced_cross_engine_edges) +
                    " cross-engine dependency edge(s) missing or under-threshold hardware virtual-SOB wait (" +
                    std::to_string(rpt.under_threshold_cross_engine_edges) + " under producer ordinal)";
    } else if (rpt.invalid_vsob_parity_nodes > 0u) {
        rpt.error = "DAG contains " + std::to_string(rpt.invalid_vsob_parity_nodes) +
                    " node(s) violating even/odd Stream A/B virtual-SOB parity";
    } else if (rpt.false_cross_stream_edges > 0u) {
        rpt.error = "DAG contains " + std::to_string(rpt.false_cross_stream_edges) +
                    " unintended cross-stream dependency edge(s)";
    } else {
        rpt.valid = true;
    }
    return rpt;
}

// ============================================================================
// 7. SCAL ARC Address Window (P1-T1-2)
// ============================================================================

bool ScalArcAddressWindow::valid() const noexcept {
    if (hbm_base_va == 0ull || arc_core_base == 0u || window_bytes == 0ull) return false;
    if ((hbm_base_va % kEcbAlignBytes) != 0ull) return false;
    if ((arc_core_base % kEcbAlignBytes) != 0u) return false;
    if ((window_bytes % kEcbAlignBytes) != 0ull) return false;
    if (hbm_base_va > std::numeric_limits<uint64_t>::max() - window_bytes) return false;
    if (static_cast<uint64_t>(arc_core_base) + window_bytes > 0x100000000ull) return false;
    return true;
}

std::optional<uint32_t> ScalArcAddressWindow::translate_to_core_addr(
    uint64_t dev_va, uint64_t span_bytes) const noexcept {
    if (!valid() || span_bytes == 0ull || (dev_va % kEcbAlignBytes) != 0ull) return std::nullopt;
    if (dev_va < hbm_base_va) return std::nullopt;
    const uint64_t rel = dev_va - hbm_base_va;
    if (rel > window_bytes || span_bytes > window_bytes - rel) return std::nullopt;
    const uint64_t core = static_cast<uint64_t>(arc_core_base) + rel;
    if (core > 0xFFFFFF00ull) return std::nullopt;
    return static_cast<uint32_t>(core);
}

bool ScalArcAddressWindow::contains_mapping(
    uint64_t dev_va, uint32_t core_addr, uint64_t span_bytes) const noexcept {
    if (core_addr == 0u || (core_addr % kEcbAlignBytes) != 0u) return false;
    const auto expected = translate_to_core_addr(dev_va, span_bytes);
    return expected.has_value() && *expected == core_addr;
}

// ============================================================================
// 8. Whole-Step Single-Doorbell Chained ARC ECB Builder & Persistent Image
// ============================================================================

const char* chain_op_kind_name(ChainOpKind kind) noexcept {
    switch (kind) {
        case ChainOpKind::TPC:        return "TPC";
        case ChainOpKind::MME:        return "MME";
        case ChainOpKind::EDMA:       return "EDMA";
        case ChainOpKind::MTP_VERIFY: return "MTP_VERIFY";
        default:                      return "UNKNOWN";
    }
}

const char* patch_kind_name(PatchKind kind) noexcept {
    switch (kind) {
        case PatchKind::TokenIds:     return "TokenIds";
        case PatchKind::Positions:    return "Positions";
        case PatchKind::KvCursor:     return "KvCursor";
        case PatchKind::KvBlockTable: return "KvBlockTable";
        case PatchKind::EngramRow:    return "EngramRow";
        case PatchKind::OutputLogits: return "OutputLogits";
        case PatchKind::CustomTensor: return "CustomTensor";
        default:                      return "UNKNOWN";
    }
}

bool ChainedStepImage::validate_epoch_and_hashes(uint64_t current_epoch,
                                                 uint64_t current_hash,
                                                 std::string* out_reason) const noexcept {
    if (!valid_flag) {
        set_err_noexcept(out_reason, "ChainedStepImage is invalid");
        return false;
    }
    // P1-T1-4: Epoch 0 is strictly rejected (fail-closed).
    if (kernel_epoch == 0ull || current_epoch == 0ull) {
        set_err_noexcept(out_reason, "Invalid kernel_epoch == 0 (fail-closed)");
        return false;
    }
    if (kernel_epoch != current_epoch) {
        try {
            if (out_reason) {
                *out_reason = "Stale kernel_epoch: image=" + std::to_string(kernel_epoch) +
                              " vs current=" + std::to_string(current_epoch);
            }
        } catch (...) {
        }
        return false;
    }
    const uint64_t required_kernels = static_cast<uint64_t>(tpc_ops) + mtp_verify_ops;
    if (referenced_kernel_count < required_kernels) {
        set_err_noexcept(out_reason, "Image missing kernel code hashes for TPC/MTP_VERIFY ops");
        return false;
    }
    if (referenced_kernel_count > 0u && current_hash == 0ull) {
        set_err_noexcept(out_reason, "Current combined_code_hash is 0 for stamped image");
        return false;
    }
    if (combined_code_hash != current_hash) {
        try {
            if (out_reason) {
                *out_reason = "Stale combined_code_hash: image=" +
                              std::to_string(combined_code_hash) +
                              " vs current=" + std::to_string(current_hash);
            }
        } catch (...) {
        }
        return false;
    }
    return true;
}

bool ChainedStepImage::validate_epoch_and_hashes(uint64_t current_epoch,
                                                 const uint64_t* current_kernel_hashes,
                                                 size_t kernel_count,
                                                 std::string* out_reason) const noexcept {
    if (kernel_count != referenced_kernel_count) {
        try {
            if (out_reason) {
                *out_reason = "Kernel count mismatch: image=" +
                              std::to_string(referenced_kernel_count) +
                              " vs current=" + std::to_string(kernel_count);
            }
        } catch (...) {
        }
        return false;
    }
    const uint64_t recomputed = combine_kernel_code_hashes(current_kernel_hashes, kernel_count);
    return validate_epoch_and_hashes(current_epoch, recomputed, out_reason);
}

bool ChainedStepImage::build_steady_state_ccb(std::vector<uint8_t>& out_ccb,
                                              uint64_t expected_recipe_base_gen,
                                              uint64_t active_recipe_base_gen,
                                              bool include_recipe_base,
                                              std::string* out_error) const {
    if (!valid_flag) {
        if (out_error) *out_error = "Cannot emit steady-state CCB from invalid ChainedStepImage";
        return false;
    }
    // P1-T1-5: Require matching non-zero ownership generation when omitting UPDATE_RECIPE_BASE_V2.
    if (!include_recipe_base) {
        if (recipe_base_gen == 0ull || expected_recipe_base_gen == 0ull ||
            expected_recipe_base_gen != recipe_base_gen ||
            active_recipe_base_gen != expected_recipe_base_gen) {
            if (out_error) {
                *out_error = "recipe_base[0] ownership mismatch (image_gen=" +
                             std::to_string(recipe_base_gen) +
                             ", expected=" + std::to_string(expected_recipe_base_gen) +
                             ", active=" + std::to_string(active_recipe_base_gen) +
                             "); re-latch with include_recipe_base=true";
            }
            return false;
        }
    }
    return encode_ccb_stream(recipe_base_dev_va,
                             comp_group_index,
                             cmpt_stream_index,
                             barrier_target_value,
                             watch_dog_sig_value,
                             ccb_command_alignment,
                             b2b_exec_with_no_fence,
                             include_recipe_base,
                             allocate_so_set, // Preserved from build config!
                             release_so_set,  // Preserved from build config!
                             active_engine_groups,
                             groups,
                             out_ccb,
                             out_error);
}

bool ChainedStepImage::build_ccb_with_tracker(std::vector<uint8_t>& out_ccb,
                                              RecipeBaseTracker& tracker,
                                              bool* out_emitted_recipe_base,
                                              std::string* out_error) const {
    const bool owns = tracker.matches(recipe_base_gen, recipe_base_dev_va);
    const bool emit_base = !owns;
    if (!build_steady_state_ccb(out_ccb,
                                recipe_base_gen,
                                owns ? tracker.active_recipe_base_gen : 0ull,
                                emit_base,
                                out_error)) {
        return false;
    }
    if (emit_base) {
        tracker.latch(recipe_base_gen, recipe_base_dev_va);
    }
    if (out_emitted_recipe_base) *out_emitted_recipe_base = emit_base;
    return true;
}

ChainedStepBuilder::ChainedStepBuilder(const ChainedStepBuildConfig& cfg) : cfg_(cfg) {}

void ChainedStepBuilder::reset(const ChainedStepBuildConfig& cfg) {
    cfg_ = cfg;
    staged_.clear();
    kernel_hashes_.clear();
    auto_wd_cursor_[0]  = 0u;    auto_wd_cursor_[1]  = 0u;    auto_wd_cursor_[2]  = 0u;
    last_wd_ctxt_id_[0] = 0xFFu; last_wd_ctxt_id_[1] = 0xFFu; last_wd_ctxt_id_[2] = 0xFFu;
    for (uint8_t g = 0u; g < 3u; ++g) {
        signal_cursors_[g][0] = SignalOrdinalCursor{};
        signal_cursors_[g][1] = SignalOrdinalCursor{};
    }
    last_error_.clear();
}

void ChainedStepBuilder::advance_signal_ordinal(uint8_t group_idx,
                                                uint8_t lane_id,
                                                uint32_t sig_units,
                                                uint32_t& out_ordinal,
                                                uint16_t& out_slot_idx,
                                                uint16_t& out_thresh) noexcept {
    const uint8_t p = lane_id & 1u;
    SignalOrdinalCursor& cur = signal_cursors_[group_idx][p];
    step_ordinal_pair(group_idx, sig_units, cur.total, cur.slot_idx, cur.thresh);
    out_ordinal  = cur.total;
    out_slot_idx = cur.slot_idx;
    out_thresh   = cur.thresh;
}

void ChainedStepBuilder::register_kernel_text(const uint8_t* text_bytes, size_t len) {
    if (!text_bytes || len == 0u) return;
    kernel_hashes_.push_back(fnv1a_64(text_bytes, len));
}

void ChainedStepBuilder::register_kernel_hash(uint64_t code_hash) {
    if (code_hash == 0ull) return;
    kernel_hashes_.push_back(code_hash);
}

std::optional<uint8_t> ChainedStepBuilder::alloc_wd_ctxt_id(uint8_t group_idx,
                                                            uint8_t requested) noexcept {
    // P2-4: Never reuse the immediately preceding slot back-to-back, whether explicit or auto.
    if (requested != kAutoWdCtxtId) {
        if (requested >= ::ge::kWdCtxtCount) return std::nullopt;
        if (requested == last_wd_ctxt_id_[group_idx]) return std::nullopt;
        last_wd_ctxt_id_[group_idx] = requested;
        auto_wd_cursor_[group_idx]  = static_cast<uint8_t>((requested + 1u) % ::ge::kWdCtxtCount);
        return requested;
    }
    uint8_t id = auto_wd_cursor_[group_idx];
    if (id == last_wd_ctxt_id_[group_idx]) {
        id = static_cast<uint8_t>((id + 1u) % ::ge::kWdCtxtCount);
    }
    last_wd_ctxt_id_[group_idx] = id;
    auto_wd_cursor_[group_idx]  = static_cast<uint8_t>((id + 1u) % ::ge::kWdCtxtCount);
    return id;
}

std::optional<uint32_t> ChainedStepBuilder::add_tpc_op(const ChainedTpcOpSpec& spec) {
    if (spec.kind != ChainOpKind::TPC && spec.kind != ChainOpKind::MTP_VERIFY) {
        last_error_ = "add_tpc_op requires ChainOpKind::TPC or ChainOpKind::MTP_VERIFY";
        return std::nullopt;
    }
    // P1-T1-4: Every TPC / MTP_VERIFY op MUST stamp a non-zero kernel `.text` FNV-1a hash.
    if (spec.kernel_code_hash == 0ull) {
        last_error_ = "TPC/MTP_VERIFY op requires non-zero kernel_code_hash (anti-stale guard)";
        return std::nullopt;
    }
    if (spec.tensors.size() > 16u) {
        last_error_ = "Gaudi 2 TPC supports at most 16 tensor descriptors";
        return std::nullopt;
    }
    if (spec.srfs.size() > 32u) {
        last_error_ = "Gaudi 2 TPC supports at most 32 SRF dwords";
        return std::nullopt;
    }
    if (spec.shuffle_index >= ::ge::kTpcComputeEngines) {
        last_error_ = "TPC shuffle_index must be < 24";
        return std::nullopt;
    }
    if (spec.enable_two_boxes &&
        (spec.two_box_dim_index >= 5u || spec.two_box_tpc_index == 0u ||
         spec.two_box_tpc_index >= ::ge::kTpcComputeEngines ||
         spec.box_size[spec.two_box_dim_index] < 2u)) {
        last_error_ = "Invalid TPC two_boxes parameters";
        return std::nullopt;
    }
    if (spec.raw_qman_override.empty() && spec.kernel_text_va == 0ull) {
        last_error_ = "TPC op requires non-zero kernel_text_va (or raw_qman_override)";
        return std::nullopt;
    }

    const auto wd_opt = alloc_wd_ctxt_id(/*TPC=*/1u, spec.wd_ctxt_id);
    if (!wd_opt.has_value()) {
        last_error_ = "TPC wd_ctxt_id out of range [0, 7] or back-to-back slot reuse hazard";
        return std::nullopt;
    }
    const uint8_t wd_id = *wd_opt;

    ::ge::TpcWdCtxt wd{};
    for (uint32_t d = 0u; d < 5u; ++d) {
        wd.base_cord[d] = 0u;
        wd.grid_size[d] = spec.grid_size[d];
        wd.box_size[d]  = spec.box_size[d];
    }
    wd.shuffle_index      = spec.shuffle_index;
    wd.switch_bit         = spec.switch_bit ? 1u : 0u;
    wd.enable_two_boxes   = spec.enable_two_boxes ? 1u : 0u;
    wd.two_box_dim_index  = spec.two_box_dim_index & 0x07u;
    wd.two_box_tpc_index  = spec.two_box_tpc_index;
    wd.virtual_sob_bitmap = spec.wait_vsob_bitmap;
    wd.sig_inc_value      = spec.sig_inc_value;
    wd.virt_sob_ids       = spec.wait_vsob_ids;

    StagedOp op{};
    op.op_index              = static_cast<uint32_t>(staged_.size());
    op.layer_idx             = spec.layer_idx;
    op.kind                  = spec.kind;
    op.engine_group_type     = ::ge::kScalGroupTpc;
    op.lane_id               = spec.lane_id;
    op.cpu_index             = spec.cpu_index;
    op.wd_ctxt_id            = wd_id;
    op.wd_dccm_offset        = static_cast<uint16_t>(wd_id * sizeof(::ge::TpcWdCtxt));
    op.wait_vsob_bitmap      = spec.wait_vsob_bitmap;
    op.wait_vsob_ids         = spec.wait_vsob_ids;
    op.deps                  = spec.deps;
    op.explicit_sync_barrier = spec.explicit_sync_barrier;
    append_bytes(op.wd_ctxt_bytes, &wd, sizeof(wd));

    if (!spec.raw_qman_override.empty()) {
        for (const PendingPatch& pp : spec.raw_patches) {
            if ((pp.local_byte_offset % kPatchSlotAlignBytes) != 0u) {
                last_error_ = "TPC raw patch local_byte_offset must be 8-byte aligned";
                return std::nullopt;
            }
            if (static_cast<uint64_t>(pp.local_byte_offset) + sizeof(uint64_t) >
                spec.raw_qman_override.size()) {
                last_error_ = "TPC raw patch offset exceeds raw_qman_override size";
                return std::nullopt;
            }
        }
        op.static_payload  = spec.raw_qman_override;
        op.payload_patches = spec.raw_patches;
    } else {
        std::vector<uint8_t>& pkt = op.static_payload;
        pkt.reserve(spec.tensors.size() * 88u + 264u);

        for (size_t ti = 0; ti < spec.tensors.size(); ++ti) {
            const uint16_t reg = static_cast<uint16_t>(
                ::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
            const uint32_t data_off =
                static_cast<uint32_t>(pkt.size() + sizeof(::ge::QmanPacketWregBulkHdr));
            ::ge::append_qman_wreg_bulk(pkt, reg, &spec.tensors[ti], 10u, false);
            if (ti < spec.tensor_patch_kinds.size() && spec.tensor_patch_kinds[ti].has_value()) {
                const uint32_t tag = (ti < spec.tensor_patch_tags.size())
                                         ? spec.tensor_patch_tags[ti]
                                         : static_cast<uint32_t>(ti);
                op.payload_patches.push_back(
                    PendingPatch{data_off, *spec.tensor_patch_kinds[ti], tag});
            }
        }

        const ::ge::BlockTpcNonTensorDesc ntd = ::ge::make_tpc_non_tensor_desc(
            spec.kernel_text_va,
            spec.srfs.empty() ? nullptr : spec.srfs.data(),
            static_cast<uint32_t>(spec.srfs.size()),
            spec.small_vlm);

        // Split non-tensor QMAN write around `power_loop` (0xBB1C) so `srf[0..31]` (0xBB20, 16 QW)
        // starts at an EXACT 8-byte-aligned payload offset (enables single 64-bit aligned patch!).
        ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegTpcNonTensorBase, &ntd, 7u, false);
        ::ge::append_qman_wreg32(pkt,
                                 static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 56u),
                                 ntd.power_loop,
                                 false);
        const uint32_t srf_data_off =
            static_cast<uint32_t>(pkt.size() + sizeof(::ge::QmanPacketWregBulkHdr));
        ::ge::append_qman_wreg_bulk(pkt,
                                    static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u),
                                    ntd.srf,
                                    16u,
                                    false);
        ::ge::append_qman_wreg_bulk(pkt,
                                    static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 188u),
                                    &ntd.kernel_id_inc,
                                    3u,
                                    false);

        for (const auto& sp : spec.srf64_patches) {
            // P2-7 + P1-T1-1: Reject odd SRF indices so every 64-bit SRF patch is 8B aligned!
            if (sp.first > 30u || (sp.first & 1u) != 0u) {
                last_error_ = "TPC srf64_patches index must be even and <= 30 (8B alignment)";
                return std::nullopt;
            }
            const uint32_t off = srf_data_off + static_cast<uint32_t>(sp.first) * 4u;
            op.payload_patches.push_back(PendingPatch{off, sp.second, sp.first});
        }

        if (spec.icache_cmd_flags != 0u) {
            ::ge::append_qman_wreg32(pkt, ::ge::kRegTpcCmd, spec.icache_cmd_flags, false);
        }
        const uint32_t nop_swtc[2] = {0x00000000u, 0xEA000000u}; // PACKET_NOP (EB=1, SWTC=1, MB=1)
        append_bytes(pkt, nop_swtc, sizeof(nop_swtc));
    }

    const auto tpc_units = compute_tpc_vsob_threshold_units(cfg_.tpc_completions, spec.sig_inc_value);
    const uint32_t sig_units = tpc_units.has_value() ? *tpc_units : 1u;
    advance_signal_ordinal(/*TPC=*/1u,
                           op.lane_id,
                           sig_units,
                           op.prod_signal_ordinal,
                           op.prod_sob_slot_idx,
                           op.prod_sob_threshold);

    kernel_hashes_.push_back(spec.kernel_code_hash);
    const uint32_t idx = op.op_index;
    staged_.push_back(std::move(op));
    return idx;
}

std::optional<uint32_t> ChainedStepBuilder::add_mtp_verify_op(ChainedTpcOpSpec spec) {
    spec.kind = ChainOpKind::MTP_VERIFY;
    return add_tpc_op(spec);
}

std::optional<uint32_t> ChainedStepBuilder::add_mme_op(const ChainedMmeOpSpec& spec) {
    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> dw = spec.desc_dwords;
    uint32_t commit_reg = (spec.mme_commit_reg == 0u) ? ::ge::kMmeCommitAllMask : spec.mme_commit_reg;
    bool dual_out = false;

    if (spec.raw_qman_override.empty()) {
        if (spec.addr_a == 0ull || spec.addr_b == 0ull || spec.addr_cout0 == 0ull) {
            last_error_ = "MME op requires non-zero addr_a, addr_b, and addr_cout0";
            return std::nullopt;
        }
        dw[kMmeDescCout0AddrLoIdx]      = static_cast<uint32_t>(spec.addr_cout0 & 0xFFFFFFFFull);
        dw[kMmeDescCout0AddrLoIdx + 1u] = static_cast<uint32_t>(spec.addr_cout0 >> 32u);
        dw[kMmeDescAAddrLoIdx]          = static_cast<uint32_t>(spec.addr_a & 0xFFFFFFFFull);
        dw[kMmeDescAAddrLoIdx + 1u]     = static_cast<uint32_t>(spec.addr_a >> 32u);
        dw[kMmeDescBAddrLoIdx]          = static_cast<uint32_t>(spec.addr_b & 0xFFFFFFFFull);
        dw[kMmeDescBAddrLoIdx + 1u]     = static_cast<uint32_t>(spec.addr_b >> 32u);

        if (spec.enable_dual_output) {
            if (!spec.alias_agu_out1 && (commit_reg & kMmeCmdDualOutAliasMask) != 0u) {
                last_error_ = "MME dual output rejects forbidden 0x6000 AGU alias bits (Gate D2: use 0x03FF)";
                return std::nullopt;
            }
            if (!enable_mme_dual_output(dw, commit_reg, spec.addr_cout0, spec.addr_cout1,
                                        spec.alias_agu_out1, true)) {
                last_error_ = "MME dual output requires non-zero addr_cout0 and addr_cout1";
                return std::nullopt;
            }
            if (!is_mme_dual_output_valid(dw, commit_reg, spec.alias_agu_out1)) {
                last_error_ = "MME dual output commit_reg failed Gate D2 validation";
                return std::nullopt;
            }
            dual_out = true;
        } else if ((dw[kMmeDescHeaderLowIdx] & kMmeHeaderStoreEn1Bit) != 0u) {
            if (spec.addr_cout1 == 0ull) {
                last_error_ = "MME descriptor has storeEn1=1 but addr_cout1 == 0";
                return std::nullopt;
            }
            if (!spec.alias_agu_out1 && (commit_reg & kMmeCmdDualOutAliasMask) != 0u) {
                last_error_ = "Pre-set MME dual-output descriptor rejects forbidden 0x6000 AGU alias bits (Gate D2: use 0x03FF)";
                return std::nullopt;
            }
            dw[kMmeDescHeaderLowIdx]       |= kMmeHeaderStoreEn0Bit;
            dw[kMmeDescCout1AddrLoIdx]      = static_cast<uint32_t>(spec.addr_cout1 & 0xFFFFFFFFull);
            dw[kMmeDescCout1AddrLoIdx + 1u] = static_cast<uint32_t>(spec.addr_cout1 >> 32u);
            if (!is_mme_dual_output_valid(dw, commit_reg, spec.alias_agu_out1)) {
                last_error_ = "Pre-set MME dual-output descriptor failed Gate D2 validation";
                return std::nullopt;
            }
            dual_out = true;
        } else {
            dw[kMmeDescHeaderLowIdx]       |= kMmeHeaderStoreEn0Bit;
            dw[kMmeDescCout1AddrLoIdx]      = 0u;
            dw[kMmeDescCout1AddrLoIdx + 1u] = 0u;
        }

        if (spec.enable_rmw_bf16_add) {
            dw[::ge::kGaudi2MmeUserDataDwordIdx] = ::ge::kGaudi2MmeUserDataRmwBf16Add;
        }
        dw[kMmeDescSyncObjDw0Idx] &= ~(kMmeSyncObjSignalEn0Bit |
                                       kMmeSyncObjSignalEn1Bit |
                                       kMmeSyncObjSlaveSignalEnBit);
    } else {
        std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> raw_dw{};
        bool has_raw_cmd = false;
        uint32_t raw_cmd = 0u;
        if (extract_mme_desc_from_qman(spec.raw_qman_override.data(),
                                       spec.raw_qman_override.size(),
                                       raw_dw,
                                       has_raw_cmd,
                                       raw_cmd) &&
            (spec.enable_dual_output || (raw_dw[kMmeDescHeaderLowIdx] & kMmeHeaderStoreEn1Bit) != 0u)) {
            if (!is_mme_dual_output_valid(raw_dw, commit_reg, spec.alias_agu_out1) ||
                (has_raw_cmd && !is_mme_dual_output_valid(raw_dw, raw_cmd, spec.alias_agu_out1))) {
                last_error_ = "MME raw_qman_override dual-output descriptor failed Gate D2 validation";
                return std::nullopt;
            }
            dual_out = true;
        } else if (spec.enable_dual_output) {
            last_error_ = "MME dual-output raw_qman_override contains invalid QMAN packets";
            return std::nullopt;
        }
    }

    const auto wd_opt = alloc_wd_ctxt_id(/*MME=*/0u, spec.wd_ctxt_id);
    if (!wd_opt.has_value()) {
        last_error_ = "MME wd_ctxt_id out of range [0, 7] or back-to-back slot reuse hazard";
        return std::nullopt;
    }
    const uint8_t wd_id = *wd_opt;

    ::ge::MmeWdCtxt wd{};
    wd.mme_commit_reg     = commit_reg;
    wd.switch_bit         = spec.switch_bit ? 1u : 0u;
    wd.sig_inc_value      = spec.sig_inc_value;
    wd.virtual_sob_bitmap = spec.wait_vsob_bitmap;
    wd.virt_sob_ids       = spec.wait_vsob_ids;

    StagedOp op{};
    op.op_index              = static_cast<uint32_t>(staged_.size());
    op.layer_idx             = spec.layer_idx;
    op.kind                  = ChainOpKind::MME;
    op.engine_group_type     = ::ge::kScalGroupMme;
    op.lane_id               = spec.lane_id;
    op.cpu_index             = spec.cpu_index;
    op.wd_ctxt_id            = wd_id;
    op.wd_dccm_offset        = static_cast<uint16_t>(wd_id * sizeof(::ge::MmeWdCtxt));
    op.wait_vsob_bitmap      = spec.wait_vsob_bitmap;
    op.wait_vsob_ids         = spec.wait_vsob_ids;
    op.deps                  = spec.deps;
    op.explicit_sync_barrier = spec.explicit_sync_barrier;
    op.dual_output_mme       = dual_out;
    append_bytes(op.wd_ctxt_bytes, &wd, sizeof(wd));

    if (!spec.raw_qman_override.empty()) {
        for (const PendingPatch& pp : spec.raw_patches) {
            if ((pp.local_byte_offset % kPatchSlotAlignBytes) != 0u) {
                last_error_ = "MME raw patch local_byte_offset must be 8-byte aligned";
                return std::nullopt;
            }
            if (static_cast<uint64_t>(pp.local_byte_offset) + sizeof(uint64_t) >
                spec.raw_qman_override.size()) {
                last_error_ = "MME raw patch offset exceeds raw_qman_override size";
                return std::nullopt;
            }
        }
        op.static_payload  = spec.raw_qman_override;
        op.payload_patches = spec.raw_patches;
    } else {
        std::vector<uint8_t>& pkt = op.static_payload;
        pkt.reserve(768u);

        const uint32_t cout1_off =
            static_cast<uint32_t>(pkt.size() + sizeof(::ge::QmanPacketWregBulkHdr));
        ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo, dw.data() + 0u, 1u, false);

        const uint32_t c0ab_off =
            static_cast<uint32_t>(pkt.size() + sizeof(::ge::QmanPacketWregBulkHdr));
        ::ge::append_qman_wreg_bulk(pkt,
                                    static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u),
                                    dw.data() + 2u,
                                    3u,
                                    false);
        ::ge::append_qman_wreg_bulk(pkt,
                                    static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x20u),
                                    dw.data() + 8u,
                                    87u,
                                    false);
        ::ge::append_qman_wreg32(pkt, ::ge::kRegMmeCtrlLoCmd, commit_reg, false);
        const uint32_t nop_swtc[2] = {0x00000000u, 0xEA000000u};
        append_bytes(pkt, nop_swtc, sizeof(nop_swtc));

        if (spec.patch_cout1.has_value()) {
            op.payload_patches.push_back(PendingPatch{cout1_off, *spec.patch_cout1, spec.patch_tag});
        }
        if (spec.patch_cout0.has_value()) {
            op.payload_patches.push_back(PendingPatch{c0ab_off + 0u, *spec.patch_cout0, spec.patch_tag});
        }
        if (spec.patch_a.has_value()) {
            op.payload_patches.push_back(PendingPatch{c0ab_off + 8u, *spec.patch_a, spec.patch_tag});
        }
        if (spec.patch_b.has_value()) {
            op.payload_patches.push_back(PendingPatch{c0ab_off + 16u, *spec.patch_b, spec.patch_tag});
        }
    }

    advance_signal_ordinal(/*MME=*/0u,
                           op.lane_id,
                           std::max<uint32_t>(1u, spec.sig_inc_value),
                           op.prod_signal_ordinal,
                           op.prod_sob_slot_idx,
                           op.prod_sob_threshold);

    const uint32_t idx = op.op_index;
    staged_.push_back(std::move(op));
    return idx;
}

std::optional<uint32_t> ChainedStepBuilder::add_edma_op(const ChainedEdmaOpSpec& spec) {
    ::ge::EdmaWdCtxt wd = spec.wd_ctxt;
    if (wd.dma_commit_reg == 0u) {
        last_error_ = "EDMA op requires non-zero dma_commit_reg";
        return std::nullopt;
    }
    // P2-5: Reject Gaudi 1 reserved bit 3 (0x8) on ALL EDMA ops (linear AND non-linear!).
    if ((wd.dma_commit_reg & kEdmaCommitForbiddenGaudi1LinBit) != 0u) {
        last_error_ = "EDMA dma_commit_reg has forbidden Gaudi-1 bit 3 (0x8) set";
        return std::nullopt;
    }
    if (wd.dma_op == ::ge::kEdmaOpMemcpyLinear && wd.dma_commit_reg != kEdmaCommitLinearWrCompEn) {
        last_error_ = "Linear EDMA op must set dma_commit_reg == 0x80000001u (bit 31 lin!)";
        return std::nullopt;
    }
    if (spec.patch_src_va.has_value() && spec.patch_dst_va.has_value()) {
        last_error_ = "Cannot 8B-align both src_tensor (off 116) and dst_tensor (off 48) in one EdmaWdCtxt";
        return std::nullopt;
    }

    const auto wd_opt = alloc_wd_ctxt_id(/*EDMA=*/2u, spec.wd_ctxt_id);
    if (!wd_opt.has_value()) {
        last_error_ = "EDMA wd_ctxt_id out of range [0, 7] or back-to-back slot reuse hazard";
        return std::nullopt;
    }
    const uint8_t wd_id = *wd_opt;

    wd.switch_bit         = spec.switch_bit ? 1u : 0u;
    wd.sig_inc_value      = spec.sig_inc_value;
    wd.virtual_sob_bitmap = spec.wait_vsob_bitmap & 0x7Fu;
    wd.virt_sob_ids       = spec.wait_vsob_ids;

    StagedOp op{};
    op.op_index              = static_cast<uint32_t>(staged_.size());
    op.layer_idx             = spec.layer_idx;
    op.kind                  = ChainOpKind::EDMA;
    op.engine_group_type     = ::ge::kScalGroupEdma;
    op.lane_id               = spec.lane_id;
    op.cpu_index             = spec.cpu_index;
    op.wd_ctxt_id            = wd_id;
    op.wd_dccm_offset        = static_cast<uint16_t>(wd_id * sizeof(::ge::EdmaWdCtxt));
    op.wd_align_4_mod_8      = spec.patch_src_va.has_value();
    op.wait_vsob_bitmap      = spec.wait_vsob_bitmap;
    op.wait_vsob_ids         = spec.wait_vsob_ids;
    op.deps                  = spec.deps;
    op.explicit_sync_barrier = spec.explicit_sync_barrier;
    append_bytes(op.wd_ctxt_bytes, &wd, sizeof(wd));

    if (spec.patch_src_va.has_value()) {
        const uint32_t off = static_cast<uint32_t>(
            offsetof(::ge::EdmaWdCtxt, src_tensor) + offsetof(::ge::EdmaTensor, addr_offset));
        op.wd_patches.push_back(PendingPatch{off, *spec.patch_src_va, spec.patch_tag});
    }
    if (spec.patch_dst_va.has_value()) {
        const uint32_t off = static_cast<uint32_t>(
            offsetof(::ge::EdmaWdCtxt, dst_tensor) + offsetof(::ge::EdmaTensor, addr_offset));
        op.wd_patches.push_back(PendingPatch{off, *spec.patch_dst_va, spec.patch_tag});
    }

    if (!spec.static_qman_payload.empty()) {
        for (const PendingPatch& pp : spec.raw_patches) {
            if ((pp.local_byte_offset % kPatchSlotAlignBytes) != 0u) {
                last_error_ = "EDMA raw patch local_byte_offset must be 8-byte aligned";
                return std::nullopt;
            }
            if (static_cast<uint64_t>(pp.local_byte_offset) + sizeof(uint64_t) >
                spec.static_qman_payload.size()) {
                last_error_ = "EDMA raw patch offset exceeds static_qman_payload size";
                return std::nullopt;
            }
        }
        op.static_payload  = spec.static_qman_payload;
        op.payload_patches = spec.raw_patches;
    } else {
        const uint32_t nop_swtc[2] = {0x00000000u, 0xEA000000u};
        append_bytes(op.static_payload, nop_swtc, sizeof(nop_swtc));
    }

    advance_signal_ordinal(/*EDMA=*/2u,
                           op.lane_id,
                           std::max<uint32_t>(1u, spec.sig_inc_value),
                           op.prod_signal_ordinal,
                           op.prod_sob_slot_idx,
                           op.prod_sob_threshold);

    const uint32_t idx = op.op_index;
    staged_.push_back(std::move(op));
    return idx;
}

bool ChainedStepBuilder::finalize(ChainedStepImage& out_image,
                                  std::string* out_error) const {
    out_image = ChainedStepImage{};

    if (!last_error_.empty()) {
        if (out_error) *out_error = "Builder has prior error: " + last_error_;
        return false;
    }
    if (staged_.empty()) {
        if (out_error) *out_error = "Cannot finalize empty ChainedStepBuilder";
        return false;
    }
    // P1-T1-4: Require non-zero kernel_epoch.
    if (cfg_.kernel_epoch == 0ull) {
        if (out_error) *out_error = "kernel_epoch must be non-zero (anti-stale guard)";
        return false;
    }
    // P1-T1-5: Require non-zero recipe_base_gen ownership token.
    if (cfg_.recipe_base_gen == 0ull) {
        if (out_error) *out_error = "recipe_base_gen must be non-zero";
        return false;
    }
    // P1-T1-1: b2b_exec_with_no_fence requires double-buffered flight slots (>= 2).
    if (cfg_.flight_slot_count == 0u || cfg_.flight_slot_count > 2u ||
        cfg_.flight_slot_index >= cfg_.flight_slot_count) {
        if (out_error) *out_error = "Invalid flight_slot_count (1..2) or flight_slot_index";
        return false;
    }
    if (cfg_.b2b_exec_with_no_fence && cfg_.flight_slot_count < 2u) {
        if (out_error) {
            *out_error = "b2b_exec_with_no_fence=true requires flight_slot_count==2 (double-buffered)";
        }
        return false;
    }
    // P1-T1-2: Require explicit non-zero mapped SCAL ARC address window (no blind fallback!).
    if (cfg_.recipe_base_dev_va == 0ull || (cfg_.recipe_base_dev_va % kEcbAlignBytes) != 0ull) {
        if (out_error) *out_error = "recipe_base_dev_va must be explicitly set (non-zero, 256B-aligned)";
        return false;
    }
    if (cfg_.dynamic_ecb_core_base == 0u || (cfg_.dynamic_ecb_core_base % kEcbAlignBytes) != 0u) {
        if (out_error) *out_error = "dynamic_ecb_core_base must be explicitly set (non-zero, 256B-aligned)";
        return false;
    }
    if (!cfg_.arc_window.valid()) {
        if (out_error) *out_error = "arc_window must be explicitly bound via SCAL buffer mapping";
        return false;
    }
    if (!is_valid_ccb_alignment(cfg_.ccb_command_alignment)) {
        if (out_error) *out_error = "ccb_command_alignment must be a power of two in [4, 256]";
        return false;
    }

    // P0-1 + Gate D2 (internal W7 P1-1): Enforce virtual-SOB waits AND dual-output MME validity!
    uint64_t tpc_family_ops = 0ull;
    for (const StagedOp& op : staged_) {
        if (op.kind == ChainOpKind::TPC || op.kind == ChainOpKind::MTP_VERIFY) {
            ++tpc_family_ops;
        }
        if (op.kind == ChainOpKind::MME || op.dual_output_mme) {
            if (op.kind != ChainOpKind::MME) {
                if (out_error) *out_error = "Non-MME op has dual_output_mme flag set";
                return false;
            }
            if (!verify_mme_dual_out_payload(op.wd_ctxt_bytes.data(),
                                             op.wd_ctxt_bytes.size(),
                                             op.static_payload.data(),
                                             op.static_payload.size(),
                                             op.dual_output_mme,
                                             op.op_index,
                                             out_error)) {
                return false;
            }
        }
        for (uint32_t dep_idx : op.deps) {
            if (dep_idx >= staged_.size() || dep_idx == op.op_index) {
                if (out_error) {
                    *out_error = "Op " + std::to_string(op.op_index) +
                                 " references invalid/self dependency " + std::to_string(dep_idx);
                }
                return false;
            }
            const StagedOp& prod = staged_[dep_idx];
            if (prod.engine_group_type != op.engine_group_type) {
                const uint8_t req_bit = vsob_bit_for_engine_group(prod.engine_group_type);
                bool had_active = false;
                if (!vsob_wait_satisfies_ordinal(op.wait_vsob_bitmap,
                                                 op.wait_vsob_ids,
                                                 req_bit,
                                                 prod.prod_sob_slot_idx,
                                                 prod.prod_sob_threshold,
                                                 &had_active)) {
                    if (out_error) {
                        uint32_t w_slot = 0u, w_thr = 0u;
                        (void)extract_vsob_wait(op.wait_vsob_bitmap, op.wait_vsob_ids, req_bit, w_slot, w_thr);
                        if (had_active) {
                            *out_error = "Under-threshold cross-engine dependency (N-2): op " +
                                         std::to_string(prod.op_index) + " (" +
                                         chain_op_kind_name(prod.kind) +
                                         ", ordinal=" + std::to_string(prod.prod_signal_ordinal) +
                                         ", slot=" + std::to_string(prod.prod_sob_slot_idx) +
                                         ", req_thresh=" + std::to_string(prod.prod_sob_threshold) +
                                         ") -> op " + std::to_string(op.op_index) + " (" +
                                         chain_op_kind_name(op.kind) +
                                         ") waits on slot=" + std::to_string(w_slot) +
                                         " thresh=" + std::to_string(w_thr);
                        } else {
                            *out_error = "Unsynced cross-engine dependency: op " +
                                         std::to_string(prod.op_index) + " (" +
                                         chain_op_kind_name(prod.kind) + ") -> op " +
                                         std::to_string(op.op_index) + " (" +
                                         chain_op_kind_name(op.kind) +
                                         ") missing virtual-SOB wait bit 0x" +
                                         std::to_string(req_bit) + " with threshold >= " +
                                         std::to_string(prod.prod_sob_threshold);
                        }
                    }
                    return false;
                }
            }
        }
    }

    // P1-T1-4: Every TPC / MTP_VERIFY op must have a stamped kernel hash.
    if (kernel_hashes_.size() < tpc_family_ops) {
        if (out_error) {
            *out_error = "referenced_kernel_count (" + std::to_string(kernel_hashes_.size()) +
                         ") < tpc_ops + mtp_verify_ops (" + std::to_string(tpc_family_ops) + ")";
        }
        return false;
    }

    // Pass 1: Assemble relative payload blob and pre-split QMAN payloads on packet boundaries (P0-2).
    std::vector<uint8_t> payload_buf;
    std::vector<uint32_t> wd_rel_off(staged_.size(), 0u);
    std::vector<uint32_t> qman_rel_off(staged_.size(), 0u);
    std::vector<std::vector<QmanStaticChunk>> qman_splits(staged_.size());
    std::array<std::vector<size_t>, 3> group_op_indices;
    std::set<int32_t> distinct_layers;

    for (size_t i = 0; i < staged_.size(); ++i) {
        const StagedOp& op = staged_[i];
        const uint8_t slot = group_slot_index(op.engine_group_type);
        if (slot >= 3u) {
            if (out_error) *out_error = "Unsupported engine_group_type in staged op";
            return false;
        }
        if (op.wd_ctxt_bytes.empty() || op.wd_ctxt_bytes.size() > kMaxSchedDmaBytes) {
            if (out_error) *out_error = "WD context size outside [1, 1023]";
            return false;
        }
        // P0-2: QMAN-packet-aware 13-bit splitting.
        if (!split_qman_static_payload(op.static_payload.data(),
                                       op.static_payload.size(),
                                       qman_splits[i],
                                       out_error,
                                       kMaxStaticDescBytes)) {
            return false;
        }

        group_op_indices[slot].push_back(i);
        if (op.layer_idx >= 0) distinct_layers.insert(op.layer_idx);

        // Place WD context at 0 mod 8 (or 4 mod 8 when patching EDMA src_tensor at off 116).
        size_t wd_pos = align_up_sz(payload_buf.size(), 8u);
        if (op.wd_align_4_mod_8) wd_pos += 4u;
        payload_buf.resize(wd_pos, 0u);
        if (payload_buf.size() > std::numeric_limits<uint32_t>::max()) {
            if (out_error) *out_error = "Payload buffer exceeds 32-bit offset range";
            return false;
        }
        wd_rel_off[i] = static_cast<uint32_t>(payload_buf.size());
        append_bytes(payload_buf, op.wd_ctxt_bytes.data(), op.wd_ctxt_bytes.size());

        payload_buf.resize(align_up_sz(payload_buf.size(), 8u), 0u);
        if (payload_buf.size() > std::numeric_limits<uint32_t>::max()) {
            if (out_error) *out_error = "Payload buffer exceeds 32-bit offset range";
            return false;
        }
        qman_rel_off[i] = static_cast<uint32_t>(payload_buf.size());
        append_bytes(payload_buf, op.static_payload.data(), op.static_payload.size());
    }
    payload_buf.resize(align_up_sz(payload_buf.size(), kEcbAlignBytes), 0u);

    const std::array<uint8_t, 3> kOrder = {{
        ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma
    }};
    std::array<std::vector<uint8_t>, 3> dyn_lists;
    std::array<std::vector<uint8_t>, 3> stat_lists;

    struct PatchAddrRef {
        uint8_t  slot;
        bool     is_static;
        uint32_t cmd_byte_off;
        uint32_t rel_payload_off;
    };
    std::vector<PatchAddrRef> addr_fixups;

    uint32_t total_static_cmds  = 0u;
    uint32_t total_split_ops    = 0u;
    uint32_t max_static_sz_seen = 0u;

    // Pass 2: Emit per-group Dynamic & Static ECB lists with strict 256B chunk guards.
    for (uint8_t gtype : kOrder) {
        const uint8_t slot = group_slot_index(gtype);
        const auto& indices = group_op_indices[slot];
        if (indices.empty()) continue;

        std::vector<uint8_t>& d = dyn_lists[slot];
        std::vector<uint8_t>& s = stat_lists[slot];
        begin_group_ecb(d, true);
        begin_group_ecb(s, true);

        for (size_t oi : indices) {
            const StagedOp& op = staged_[oi];
            const auto& chunks = qman_splits[oi];
            if (chunks.size() > 1u) ++total_split_ops;

            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                const QmanStaticChunk& qc = chunks[ci];
                const bool is_last = (ci + 1u == chunks.size());

                if (!ensure_ecb_chunk_fit(s, sizeof(::ge::EngCmdStaticDescV2))) {
                    if (out_error) *out_error = "Failed to align static ECB chunk boundary";
                    return false;
                }
                const uint32_t cmd_off = static_cast<uint32_t>(s.size());

                ::ge::EngCmdStaticDescV2 cmd{};
                cmd.cmd_type    = ::ge::kEcbStaticDescV2;
                cmd.yield       = is_last ? 1u : 0u;
                // P2-1: Intel MIT `gaudi2_arc_eng_packets.h:1080-1082` marks `reserved` unused (0);
                // optional opt-in matches legacy `scal_packets.cpp:266` (0x35 on yield=1).
                cmd.reserved    = (is_last && cfg_.emit_synapse_1242_static_reserved_bit) ? 1u : 0u;
                cmd.cpu_index   = op.cpu_index;
                cmd.size        = qc.size & 0x1FFFu;
                cmd.addr_index  = ::ge::kRecipeBaseIndex0;
                cmd.addr_offset = 0u;
                append_bytes(s, &cmd, sizeof(cmd));

                addr_fixups.push_back(PatchAddrRef{slot, true, cmd_off, qman_rel_off[oi] + qc.offset});
                ++total_static_cmds;
                max_static_sz_seen = std::max<uint32_t>(max_static_sz_seen, qc.size);
            }

            if (!ensure_ecb_chunk_fit(d, sizeof(::ge::EngCmdSchedDma))) {
                if (out_error) *out_error = "Failed to align dynamic ECB chunk boundary";
                return false;
            }
            const uint32_t dma_cmd_off = static_cast<uint32_t>(d.size());

            ::ge::EngCmdSchedDma dma{};
            dma.cmd_type       = ::ge::kEcbSchedDma;
            dma.yield          = 0u;
            dma.addr_index     = ::ge::kRecipeBaseIndex0;
            dma.size           = static_cast<uint32_t>(op.wd_ctxt_bytes.size()) & 0x03FFu;
            dma.gc_ctxt_offset = op.wd_dccm_offset & 0x3FFFu;
            dma.addr_offset    = 0u;
            append_bytes(d, &dma, sizeof(dma));
            addr_fixups.push_back(PatchAddrRef{slot, false, dma_cmd_off, wd_rel_off[oi]});

            if (!ensure_ecb_chunk_fit(d, sizeof(::ge::EngCmdWdFenceAndExec))) {
                if (out_error) *out_error = "Failed to align dynamic ECB chunk boundary";
                return false;
            }
            ::ge::EngCmdWdFenceAndExec exe{};
            exe.cmd_type       = ::ge::kEcbWdFenceAndExec;
            exe.yield          = 1u;
            exe.dma_completion = 1u;
            exe.wd_ctxt_id     = op.wd_ctxt_id & 0x07u;
            append_bytes(d, &exe, sizeof(exe));
        }

        if (!finish_group_ecb(d, out_error) || !finish_group_ecb(s, out_error)) {
            return false;
        }
    }

    // Pass 3: Compute contiguous 256B-aligned offsets inside ONE persistent `hbm_image`.
    uint64_t img_cursor = 0ull;
    out_image.dynamic_ecb_offset = 0u;
    for (uint8_t gtype : kOrder) {
        const uint8_t slot = group_slot_index(gtype);
        out_image.groups[slot].engine_group_type = gtype;
        if (group_op_indices[slot].empty()) continue;

        out_image.groups[slot].active               = true;
        out_image.groups[slot].op_count             = static_cast<uint32_t>(group_op_indices[slot].size());
        out_image.groups[slot].dyn_offset           = static_cast<uint32_t>(img_cursor);
        out_image.groups[slot].dyn_bytes            = static_cast<uint32_t>(dyn_lists[slot].size());
        out_image.groups[slot].single_dynamic_chunk = (dyn_lists[slot].size() <= kEcbAlignBytes);
        img_cursor += dyn_lists[slot].size();
    }
    out_image.dynamic_ecb_size  = static_cast<uint32_t>(img_cursor);
    out_image.static_ecb_offset = static_cast<uint32_t>(img_cursor);

    for (uint8_t gtype : kOrder) {
        const uint8_t slot = group_slot_index(gtype);
        if (!out_image.groups[slot].active) continue;

        out_image.groups[slot].static_offset       = static_cast<uint32_t>(img_cursor);
        out_image.groups[slot].static_bytes        = static_cast<uint32_t>(stat_lists[slot].size());
        out_image.groups[slot].single_static_chunk = (stat_lists[slot].size() <= kEcbAlignBytes);

        const uint64_t delta_chunks = (img_cursor - out_image.groups[slot].dyn_offset) / kEcbAlignBytes;
        if (delta_chunks > kMaxStaticEcbOffsetChunks) {
            if (out_error) *out_error = "static_ecb_list_offset exceeds 16-bit chunk field (>16 MiB)";
            return false;
        }
        out_image.groups[slot].static_offset_chunks = static_cast<uint16_t>(delta_chunks);

        const uint64_t core_addr =
            static_cast<uint64_t>(cfg_.dynamic_ecb_core_base) + out_image.groups[slot].dyn_offset;
        if (core_addr > 0xFFFFFF00ull) {
            if (out_error) *out_error = "dynamic_ecb_core_addr overflows 32-bit ARC core address";
            return false;
        }
        out_image.groups[slot].dyn_core_addr = static_cast<uint32_t>(core_addr);
        out_image.active_engine_groups.push_back(gtype);
        img_cursor += stat_lists[slot].size();
    }
    out_image.static_ecb_size = static_cast<uint32_t>(img_cursor - out_image.static_ecb_offset);
    out_image.payload_offset  = static_cast<uint32_t>(img_cursor);
    out_image.payload_size    = static_cast<uint32_t>(payload_buf.size());

    const uint64_t total_image_bytes = img_cursor + payload_buf.size();
    if (total_image_bytes > std::numeric_limits<uint32_t>::max()) {
        if (out_error) *out_error = "Total persistent HBM ECB image exceeds 4 GiB 32-bit recipe offset";
        return false;
    }

    // P1-T1-2: Prove `dynamic_ecb_core_base` maps exactly to `recipe_base_dev_va` for entire image!
    if (!cfg_.arc_window.contains_mapping(cfg_.recipe_base_dev_va,
                                          cfg_.dynamic_ecb_core_base,
                                          total_image_bytes)) {
        if (out_error) {
            *out_error = "recipe_base_dev_va / dynamic_ecb_core_base mismatch or image overflows arc_window";
        }
        return false;
    }

    for (const PatchAddrRef& fx : addr_fixups) {
        const uint32_t abs_off = out_image.payload_offset + fx.rel_payload_off;
        if (fx.is_static) {
            ::ge::EngCmdStaticDescV2 cmd{};
            std::memcpy(&cmd, stat_lists[fx.slot].data() + fx.cmd_byte_off, sizeof(cmd));
            cmd.addr_offset = abs_off;
            std::memcpy(stat_lists[fx.slot].data() + fx.cmd_byte_off, &cmd, sizeof(cmd));
        } else {
            ::ge::EngCmdSchedDma cmd{};
            std::memcpy(&cmd, dyn_lists[fx.slot].data() + fx.cmd_byte_off, sizeof(cmd));
            cmd.addr_offset = abs_off;
            std::memcpy(dyn_lists[fx.slot].data() + fx.cmd_byte_off, &cmd, sizeof(cmd));
        }
    }

    out_image.hbm_image.reserve(static_cast<size_t>(total_image_bytes));
    for (uint8_t gtype : kOrder) {
        const uint8_t slot = group_slot_index(gtype);
        if (out_image.groups[slot].active) {
            append_bytes(out_image.hbm_image, dyn_lists[slot].data(), dyn_lists[slot].size());
        }
    }
    for (uint8_t gtype : kOrder) {
        const uint8_t slot = group_slot_index(gtype);
        if (out_image.groups[slot].active) {
            append_bytes(out_image.hbm_image, stat_lists[slot].data(), stat_lists[slot].size());
        }
    }
    append_bytes(out_image.hbm_image, payload_buf.data(), payload_buf.size());

    out_image.op_records.reserve(staged_.size());
    for (size_t i = 0; i < staged_.size(); ++i) {
        const StagedOp& op      = staged_[i];
        const uint32_t wd_abs   = out_image.payload_offset + wd_rel_off[i];
        const uint32_t qman_abs = out_image.payload_offset + qman_rel_off[i];

        ChainedOpRecord rec{};
        rec.op_index              = op.op_index;
        rec.layer_idx             = op.layer_idx;
        rec.kind                  = op.kind;
        rec.engine_group_type     = op.engine_group_type;
        rec.lane_id               = op.lane_id;
        rec.wd_ctxt_id            = op.wd_ctxt_id;
        rec.cpu_index             = op.cpu_index;
        rec.wait_vsob_bitmap      = op.wait_vsob_bitmap;
        rec.wait_vsob_ids         = op.wait_vsob_ids;
        rec.wd_ctxt_image_offset  = wd_abs;
        rec.wd_ctxt_bytes         = static_cast<uint16_t>(op.wd_ctxt_bytes.size());
        rec.payload_image_offset  = qman_abs;
        rec.payload_bytes         = static_cast<uint32_t>(op.static_payload.size());
        rec.static_desc_chunks    = static_cast<uint32_t>(qman_splits[i].size());
        rec.deps                  = op.deps;
        rec.explicit_sync_barrier = op.explicit_sync_barrier;
        rec.dual_output_mme       = op.dual_output_mme;
        rec.prod_signal_ordinal   = op.prod_signal_ordinal;
        rec.prod_sob_slot_idx     = op.prod_sob_slot_idx;
        rec.prod_sob_threshold    = op.prod_sob_threshold;
        out_image.op_records.push_back(std::move(rec));

        switch (op.kind) {
            case ChainOpKind::TPC:        ++out_image.tpc_ops; break;
            case ChainOpKind::MME:        ++out_image.mme_ops; break;
            case ChainOpKind::EDMA:       ++out_image.edma_ops; break;
            case ChainOpKind::MTP_VERIFY: ++out_image.mtp_verify_ops; break;
        }

        auto push_patch = [&](uint32_t base_abs, const PendingPatch& pp) -> bool {
            const uint32_t boff = base_abs + pp.local_byte_offset;
            if ((boff % kPatchSlotAlignBytes) != 0u ||
                static_cast<uint64_t>(boff) + sizeof(uint64_t) > out_image.hbm_image.size()) {
                if (out_error) *out_error = "Computed patch slot is not 8-byte aligned or out of bounds";
                return false;
            }
            StepPatchSlot slot{};
            slot.byte_offset = boff;
            slot.kind        = pp.kind;
            slot.lane_id     = op.lane_id;
            slot.layer_idx   = op.layer_idx;
            slot.op_index    = op.op_index;
            slot.tag         = pp.tag;
            slot.initial_val = load_le64_unaligned(out_image.hbm_image.data() + boff);
            out_image.patch_slots.push_back(slot);
            return true;
        };
        for (const PendingPatch& pp : op.wd_patches) {
            if (!push_patch(wd_abs, pp)) { out_image = ChainedStepImage{}; return false; }
        }
        for (const PendingPatch& pp : op.payload_patches) {
            if (!push_patch(qman_abs, pp)) { out_image = ChainedStepImage{}; return false; }
        }
    }

    uint32_t target_sum = 0u;
    if (out_image.groups[0].active) target_sum += cfg_.mme_completions;
    if (out_image.groups[1].active) target_sum += cfg_.tpc_completions;
    if (out_image.groups[2].active) target_sum += cfg_.edma_completions;
    if (target_sum == 0u || target_sum > 0x3FFFu) {
        if (out_error) *out_error = "Sum of active engine completions must be in [1, 16383]";
        return false;
    }

    if (!encode_ccb_stream(cfg_.recipe_base_dev_va,
                           cfg_.comp_group_index,
                           cfg_.cmpt_stream_index,
                           static_cast<uint16_t>(target_sum),
                           cfg_.watch_dog_sig_value,
                           cfg_.ccb_command_alignment,
                           cfg_.b2b_exec_with_no_fence,
                           cfg_.emit_update_recipe_base,
                           cfg_.allocate_so_set,
                           cfg_.release_so_set,
                           out_image.active_engine_groups,
                           out_image.groups,
                           out_image.ccb_bytes,
                           out_error)) {
        out_image = ChainedStepImage{};
        return false;
    }

    out_image.model_tag                  = cfg_.model_tag;
    out_image.layer_count                = static_cast<uint32_t>(distinct_layers.size());
    out_image.total_ops                  = static_cast<uint32_t>(staged_.size());
    out_image.ccb_submission_count       = 1u;
    out_image.barrier_target_value       = static_cast<uint16_t>(target_sum);
    out_image.b2b_exec_with_no_fence     = cfg_.b2b_exec_with_no_fence;
    out_image.flight_slot_count          = cfg_.flight_slot_count;
    out_image.flight_slot_index          = cfg_.flight_slot_index;
    out_image.emits_update_recipe_base   = cfg_.emit_update_recipe_base;
    out_image.allocate_so_set            = cfg_.allocate_so_set;
    out_image.release_so_set             = cfg_.release_so_set;
    out_image.comp_group_index           = cfg_.comp_group_index;
    out_image.cmpt_stream_index          = cfg_.cmpt_stream_index;
    out_image.watch_dog_sig_value        = cfg_.watch_dog_sig_value;
    out_image.ccb_command_alignment      = cfg_.ccb_command_alignment;
    out_image.recipe_base_dev_va         = cfg_.recipe_base_dev_va;
    out_image.dynamic_ecb_core_base      = cfg_.dynamic_ecb_core_base;
    out_image.arc_window                 = cfg_.arc_window;
    out_image.recipe_base_gen            = cfg_.recipe_base_gen;
    out_image.kernel_epoch               = cfg_.kernel_epoch;
    out_image.referenced_kernel_count    = static_cast<uint32_t>(kernel_hashes_.size());
    out_image.combined_code_hash         = combine_kernel_code_hashes(kernel_hashes_.data(),
                                                                      kernel_hashes_.size());
    out_image.static_desc_cmd_count      = total_static_cmds;
    out_image.static_desc_split_count    = total_split_ops;
    out_image.max_static_desc_bytes_seen = max_static_sz_seen;
    out_image.valid_flag                 = true;

    if ((out_image.hbm_image.size() % kEcbAlignBytes) != 0u) {
        out_image = ChainedStepImage{};
        if (out_error) *out_error = "Internal alignment failure on persistent HBM image";
        return false;
    }
    return true;
}

// ============================================================================
// 9. Double-Buffered Flight-Slot Wrapper (P1-T1-1)
// ============================================================================

bool DoubleBufferedStepImage::init(ChainedStepImage slot0,
                                   ChainedStepImage slot1,
                                   std::string* out_error) {
    valid_ = false;
    in_flight_[0] = false; in_flight_[1] = false;
    step_id_[0]   = 0ull;  step_id_[1]   = 0ull;

    if (!slot0.valid() || !slot1.valid()) {
        if (out_error) *out_error = "Both flight-slot images must be valid";
        return false;
    }
    if (slot0.flight_slot_count != kSlots || slot1.flight_slot_count != kSlots ||
        slot0.flight_slot_index != 0u || slot1.flight_slot_index != 1u) {
        if (out_error) *out_error = "Images must be built with flight_slot_count==2 and indices 0, 1";
        return false;
    }
    if (slot0.layer_count != slot1.layer_count ||
        slot0.kernel_epoch != slot1.kernel_epoch ||
        slot0.combined_code_hash != slot1.combined_code_hash) {
        if (out_error) *out_error = "Flight-slot images disagree on layer_count / epoch / kernel hash";
        return false;
    }
    if (ranges_overlap_u64(slot0.recipe_base_dev_va, slot0.hbm_image.size(),
                           slot1.recipe_base_dev_va, slot1.hbm_image.size())) {
        if (out_error) *out_error = "Flight-slot HBM VA ranges overlap (race hazard!)";
        return false;
    }
    if (ranges_overlap_u64(slot0.dynamic_ecb_core_base, slot0.hbm_image.size(),
                           slot1.dynamic_ecb_core_base, slot1.hbm_image.size())) {
        if (out_error) *out_error = "Flight-slot ARC core address ranges overlap (race hazard!)";
        return false;
    }

    slots_[0] = std::move(slot0);
    slots_[1] = std::move(slot1);
    valid_ = true;
    return true;
}

bool DoubleBufferedStepImage::patch_idle_slot(uint8_t flight_slot,
                                              std::span<const StepPatchUpdate> updates,
                                              uint32_t* out_words_patched,
                                              std::string* out_error) noexcept {
    if (out_words_patched) *out_words_patched = 0u;
    if (!valid_ || flight_slot >= kSlots) {
        set_err_noexcept(out_error, "Invalid DoubleBufferedStepImage or flight_slot >= 2");
        return false;
    }
    if (in_flight_[flight_slot]) {
        set_err_noexcept(out_error, "Refusing to patch flight_slot currently in flight on device");
        return false;
    }
    return apply_step_patches(slots_[flight_slot], updates, out_words_patched, out_error);
}

bool DoubleBufferedStepImage::mark_submitted(uint8_t flight_slot, uint64_t step_id) noexcept {
    if (!valid_ || flight_slot >= kSlots || in_flight_[flight_slot]) return false;
    in_flight_[flight_slot] = true;
    step_id_[flight_slot]   = step_id;
    return true;
}

bool DoubleBufferedStepImage::mark_completed(uint8_t flight_slot) noexcept {
    if (!valid_ || flight_slot >= kSlots || !in_flight_[flight_slot]) return false;
    in_flight_[flight_slot] = false;
    return true;
}

// ============================================================================
// 10. Minimal Per-Step Delta Patching & Hardened Raw Binary Verifier
// ============================================================================

bool apply_step_patches_to_buffer(const ChainedStepImage& image,
                                  uint8_t* mapped_hbm_base,
                                  size_t mapped_hbm_bytes,
                                  const StepPatchUpdate* updates,
                                  size_t num_updates,
                                  uint32_t* out_words_patched,
                                  std::string* out_error) noexcept {
    if (out_words_patched) *out_words_patched = 0u;
    if (!image.valid()) {
        set_err_noexcept(out_error, "Cannot patch invalid ChainedStepImage");
        return false;
    }
    if (!mapped_hbm_base || mapped_hbm_bytes < image.hbm_image.size()) {
        set_err_noexcept(out_error, "Target mapped HBM buffer is null or smaller than image");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(mapped_hbm_base) % kPatchSlotAlignBytes) != 0u) {
        set_err_noexcept(out_error, "Target mapped HBM buffer base is not 8-byte aligned");
        return false;
    }
    if (num_updates == 0u) return true;
    if (!updates) {
        set_err_noexcept(out_error, "updates pointer is null with num_updates > 0");
        return false;
    }

    const size_t nslots = image.patch_slots.size();
    std::array<uint64_t, 4> stack_seen = {0ull, 0ull, 0ull, 0ull}; // Zero-alloc fast path <= 256 slots
    std::vector<uint8_t> heap_seen;
    if (nslots > 256u) {
        try {
            heap_seen.assign(nslots, 0u);
        } catch (...) {
            set_err_noexcept(out_error, "Out of memory tracking duplicate patch slots");
            return false;
        }
    }
    auto mark_seen = [&](size_t si) noexcept -> bool {
        if (nslots <= 256u) {
            const uint64_t bit = 1ull << (si % 64u);
            uint64_t& w = stack_seen[si / 64u];
            if ((w & bit) != 0ull) return false;
            w |= bit;
            return true;
        }
        if (heap_seen[si] != 0u) return false;
        heap_seen[si] = 1u;
        return true;
    };

    auto matches = [](const StepPatchSlot& s, const StepPatchUpdate& u) noexcept -> bool {
        return s.kind == u.kind &&
               (u.match_all_lanes || s.lane_id == u.lane_id) &&
               (u.layer_idx == kPatchAnyLayer || s.layer_idx == u.layer_idx) &&
               (u.tag == kPatchAnyTag || s.tag == u.tag);
    };

    // Pass 1: Atomic fail-closed validation (alignment, bounds, non-zero, non-empty, no duplicates!).
    for (size_t ui = 0; ui < num_updates; ++ui) {
        const StepPatchUpdate& u = updates[ui];
        if (u.value == 0ull && !u.allow_zero) {
            try {
                if (out_error) {
                    set_err_str_noexcept(
                        out_error,
                        std::string("Refusing null 64-bit patch value for PatchKind::") +
                            patch_kind_name(u.kind) + " without allow_zero=true");
                }
            } catch (...) {
            }
            return false;
        }
        uint32_t hit = 0u;
        for (size_t si = 0; si < nslots; ++si) {
            const StepPatchSlot& s = image.patch_slots[si];
            if (!matches(s, u)) continue;
            if ((s.byte_offset % kPatchSlotAlignBytes) != 0u) {
                set_err_noexcept(out_error, "Patch slot byte_offset is not 8-byte aligned");
                return false;
            }
            if (s.byte_offset < image.payload_offset ||
                static_cast<uint64_t>(s.byte_offset) + sizeof(uint64_t) > mapped_hbm_bytes) {
                set_err_noexcept(out_error, "Patch slot byte_offset outside writable payload region");
                return false;
            }
            // P2-6: Reject duplicate updates targeting the same patch slot in one batch.
            if (!mark_seen(si)) {
                try {
                    if (out_error) {
                        set_err_str_noexcept(
                            out_error,
                            "Duplicate patch update targeting slot " + std::to_string(si) +
                                " (PatchKind::" + patch_kind_name(s.kind) + ")");
                    }
                } catch (...) {
                }
                return false;
            }
            ++hit;
        }
        if (hit == 0u) {
            try {
                if (out_error) {
                    set_err_str_noexcept(
                        out_error,
                        std::string("Patch update matched 0 slots for PatchKind::") +
                            patch_kind_name(u.kind) + " (lane=" +
                            std::to_string(u.lane_id) + ")");
                }
            } catch (...) {
            }
            return false;
        }
    }

    // Pass 2: Minimal single aligned 64-bit LE stores + release fence before doorbell.
    uint32_t total_patched = 0u;
    for (size_t ui = 0; ui < num_updates; ++ui) {
        const StepPatchUpdate& u = updates[ui];
        for (const StepPatchSlot& s : image.patch_slots) {
            if (!matches(s, u)) continue;
            store_le64_aligned(mapped_hbm_base + s.byte_offset, u.value);
            ++total_patched;
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    if (out_words_patched) *out_words_patched = total_patched;
    return true;
}

bool apply_step_patches(ChainedStepImage& image,
                        const StepPatchUpdate* updates,
                        size_t num_updates,
                        uint32_t* out_words_patched,
                        std::string* out_error) noexcept {
    return apply_step_patches_to_buffer(image,
                                        image.hbm_image.data(),
                                        image.hbm_image.size(),
                                        updates,
                                        num_updates,
                                        out_words_patched,
                                        out_error);
}

bool apply_step_patches(ChainedStepImage& image,
                        std::span<const StepPatchUpdate> updates,
                        uint32_t* out_words_patched,
                        std::string* out_error) noexcept {
    return apply_step_patches(image, updates.data(), updates.size(), out_words_patched, out_error);
}

std::optional<uint64_t> read_patch_slot_u64(const ChainedStepImage& image,
                                            size_t slot_index) noexcept {
    if (!image.valid() || slot_index >= image.patch_slots.size()) return std::nullopt;
    const uint64_t off = image.patch_slots[slot_index].byte_offset;
    if ((off % kPatchSlotAlignBytes) != 0ull || off + sizeof(uint64_t) > image.hbm_image.size()) {
        return std::nullopt;
    }
    return load_le64_unaligned(image.hbm_image.data() + off);
}

bool verify_ecb_image_integrity(const ChainedStepImage& image, std::string* out_error) {
    if (!image.valid()) {
        if (out_error) *out_error = "ChainedStepImage::valid() is false";
        return false;
    }
    // P1-T1-3: Validate alignment FIRST (prevents any div-by-zero!).
    if (!is_valid_ccb_alignment(image.ccb_command_alignment)) {
        if (out_error) *out_error = "ccb_command_alignment must be a power of two in [4, 256]";
        return false;
    }
    if (image.ccb_submission_count != 1u) {
        if (out_error) *out_error = "Expected single-doorbell ccb_submission_count == 1";
        return false;
    }
    if (image.b2b_exec_with_no_fence && image.flight_slot_count < 2u) {
        if (out_error) *out_error = "b2b_exec_with_no_fence requires flight_slot_count >= 2";
        return false;
    }
    if (image.kernel_epoch == 0ull || image.recipe_base_gen == 0ull) {
        if (out_error) *out_error = "kernel_epoch and recipe_base_gen must be non-zero";
        return false;
    }
    if (image.referenced_kernel_count <
        static_cast<uint64_t>(image.tpc_ops) + static_cast<uint64_t>(image.mtp_verify_ops)) {
        if (out_error) *out_error = "referenced_kernel_count < tpc_ops + mtp_verify_ops";
        return false;
    }

    const uint64_t img_bytes = image.hbm_image.size();
    if (img_bytes == 0ull || (img_bytes % kEcbAlignBytes) != 0ull ||
        img_bytes > std::numeric_limits<uint32_t>::max()) {
        if (out_error) *out_error = "hbm_image is empty, not 256B-aligned, or > 4 GiB";
        return false;
    }
    if (!image.arc_window.contains_mapping(image.recipe_base_dev_va,
                                           image.dynamic_ecb_core_base,
                                           img_bytes)) {
        if (out_error) *out_error = "SCAL ARC address window does not match image mapping";
        return false;
    }

    // All region bounds math strictly in uint64_t (P1-T1-3: zero 32-bit wrap!).
    const uint64_t dyn_off = image.dynamic_ecb_offset;
    const uint64_t dyn_sz  = image.dynamic_ecb_size;
    const uint64_t sta_off = image.static_ecb_offset;
    const uint64_t sta_sz  = image.static_ecb_size;
    const uint64_t pay_off = image.payload_offset;
    const uint64_t pay_sz  = image.payload_size;
    if (dyn_off != 0ull ||
        (dyn_sz % kEcbAlignBytes) != 0ull ||
        sta_off != dyn_sz ||
        (sta_sz % kEcbAlignBytes) != 0ull ||
        pay_off != sta_off + sta_sz ||
        (pay_sz % kEcbAlignBytes) != 0ull ||
        pay_off + pay_sz != img_bytes) {
        if (out_error) *out_error = "Contiguous 256B region layout mismatch inside hbm_image";
        return false;
    }

    uint32_t decoded_static_descs = 0u;
    uint32_t decoded_max_static   = 0u;
    uint32_t decoded_sched_dmas   = 0u;
    uint32_t decoded_wd_execs     = 0u;
    uint32_t active_group_count   = 0u;

    for (const ChainGroupSlice& gs : image.groups) {
        if (!gs.active) continue;
        ++active_group_count;
        const uint64_t gd_off = gs.dyn_offset;
        const uint64_t gd_sz  = gs.dyn_bytes;
        const uint64_t gs_off = gs.static_offset;
        const uint64_t gs_sz  = gs.static_bytes;

        if (gd_off > dyn_sz || gd_sz > dyn_sz - gd_off ||
            gs_off < sta_off || gs_off > pay_off || gs_sz > pay_off - gs_off ||
            gs_off < gd_off) {
            if (out_error) *out_error = "Group ECB slice escapes its designated region";
            return false;
        }
        if ((gs_off - gd_off) / kEcbAlignBytes != gs.static_offset_chunks) {
            if (out_error) *out_error = "Group static_offset_chunks mismatch";
            return false;
        }
        if (gs.single_dynamic_chunk != (gd_sz <= kEcbAlignBytes) ||
            gs.single_static_chunk != (gs_sz <= kEcbAlignBytes)) {
            if (out_error) *out_error = "Group single_{static,dynamic}_chunk flag mismatch";
            return false;
        }
        if (static_cast<uint64_t>(image.dynamic_ecb_core_base) + gd_off != gs.dyn_core_addr) {
            if (out_error) *out_error = "Group dyn_core_addr does not match window mapping";
            return false;
        }

        uint32_t gd = 0u, gm = 0u, gsd = 0u, gwe = 0u;
        if (!verify_single_group_ecb_binary(image.hbm_image.data(), img_bytes,
                                            gd_off, gd_sz, pay_off, false,
                                            gd, gm, gsd, gwe, out_error)) {
            return false;
        }
        if (gsd != gs.op_count || gwe != gs.op_count) {
            if (out_error) *out_error = "Dynamic ECB SCHED_DMA / WD_FENCE_AND_EXE count mismatch";
            return false;
        }
        decoded_sched_dmas += gsd;
        decoded_wd_execs   += gwe;

        uint32_t sd = 0u, sm = 0u, ssd = 0u, swe = 0u;
        if (!verify_single_group_ecb_binary(image.hbm_image.data(), img_bytes,
                                            gs_off, gs_sz, pay_off, true,
                                            sd, sm, ssd, swe, out_error)) {
            return false;
        }
        decoded_static_descs += sd;
        decoded_max_static = std::max<uint32_t>(decoded_max_static, sm);
    }

    if (active_group_count != image.active_engine_groups.size() || active_group_count == 0u) {
        if (out_error) *out_error = "Active engine group count mismatch";
        return false;
    }
    if (decoded_sched_dmas != image.total_ops || decoded_wd_execs != image.total_ops) {
        if (out_error) *out_error = "Total decoded dynamic ops != image.total_ops";
        return false;
    }
    if (decoded_static_descs != image.static_desc_cmd_count ||
        decoded_max_static != image.max_static_desc_bytes_seen ||
        decoded_max_static > kMaxStaticDescBytes) {
        if (out_error) *out_error = "Decoded EngCmdStaticDescV2 stats mismatch or > 8191 B";
        return false;
    }

    for (const StepPatchSlot& ps : image.patch_slots) {
        const uint64_t poff = ps.byte_offset;
        if ((poff % kPatchSlotAlignBytes) != 0ull) {
            if (out_error) *out_error = "StepPatchSlot byte_offset is not 8-byte aligned";
            return false;
        }
        if (poff < pay_off || poff > img_bytes || sizeof(uint64_t) > img_bytes - poff) {
            if (out_error) *out_error = "StepPatchSlot offset lies outside payload region";
            return false;
        }
    }

    // P0-1 + N-2: Check cross-engine DAG synchronization & producer ordinal wait thresholds.
    const size_t nrecs = image.op_records.size();
    std::vector<uint32_t> rec_eff_slot(nrecs, 0u);
    std::vector<uint32_t> rec_eff_thresh(nrecs, 0u);
    uint32_t rec_auto_total[3][2]  = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint16_t rec_auto_slot[3][2]   = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint16_t rec_auto_thresh[3][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}};
    for (size_t i = 0; i < nrecs; ++i) {
        const ChainedOpRecord& rec = image.op_records[i];
        const uint8_t gs = group_slot_index(rec.engine_group_type);
        if (gs >= 3u) {
            if (out_error) *out_error = "ChainedOpRecord has invalid engine_group_type";
            return false;
        }
        const uint8_t p = rec.lane_id & 1u;
        step_ordinal_pair(gs, 1u, rec_auto_total[gs][p], rec_auto_slot[gs][p], rec_auto_thresh[gs][p]);
        if (rec.prod_signal_ordinal < rec_auto_total[gs][p]) {
            if (out_error) {
                *out_error = "ChainedOpRecord prod_signal_ordinal is below cumulative op ordinal";
            }
            return false;
        }
        uint32_t exp_slot = 0u;
        uint32_t exp_thr  = 0u;
        decompose_explicit_ordinal(gs,
                                   rec.prod_signal_ordinal,
                                   rec.prod_sob_slot_idx,
                                   rec.prod_sob_threshold,
                                   exp_slot,
                                   exp_thr);
        max_slot_thresh(rec_auto_slot[gs][p], rec_auto_thresh[gs][p],
                        exp_slot, exp_thr,
                        rec_eff_slot[i], rec_eff_thresh[i]);
    }
    for (const ChainedOpRecord& rec : image.op_records) {
        // Gate D2 (internal W7 P1-1): Re-validate every dual-output MME op inside the binary HBM image.
        if (rec.kind == ChainOpKind::MME || rec.dual_output_mme) {
            if (rec.kind != ChainOpKind::MME) {
                if (out_error) *out_error = "Non-MME ChainedOpRecord has dual_output_mme flag set";
                return false;
            }
            const uint64_t woff = rec.wd_ctxt_image_offset;
            const uint64_t wsz  = rec.wd_ctxt_bytes;
            const uint64_t poff = rec.payload_image_offset;
            const uint64_t psz  = rec.payload_bytes;
            const bool wd_in_bounds =
                (woff >= pay_off && woff <= img_bytes && wsz <= img_bytes - woff);
            const bool pay_in_bounds =
                (poff >= pay_off && poff <= img_bytes && psz <= img_bytes - poff);
            if (!wd_in_bounds || !pay_in_bounds) {
                if (rec.dual_output_mme) {
                    if (out_error) {
                        *out_error = "MME dual-output ChainedOpRecord offsets lie outside payload region";
                    }
                    return false;
                }
            } else if (!verify_mme_dual_out_payload(image.hbm_image.data() + woff,
                                                    static_cast<size_t>(wsz),
                                                    image.hbm_image.data() + poff,
                                                    static_cast<size_t>(psz),
                                                    rec.dual_output_mme,
                                                    rec.op_index,
                                                    out_error)) {
                return false;
            }
        }
        for (uint32_t dep_idx : rec.deps) {
            if (dep_idx >= nrecs || dep_idx == rec.op_index) {
                if (out_error) *out_error = "ChainedOpRecord contains invalid/self dep";
                return false;
            }
            const ChainedOpRecord& prod = image.op_records[dep_idx];
            if (prod.engine_group_type != rec.engine_group_type) {
                const uint8_t req_bit = vsob_bit_for_engine_group(prod.engine_group_type);
                bool had_active = false;
                if (!vsob_wait_satisfies_ordinal(rec.wait_vsob_bitmap,
                                                 rec.wait_vsob_ids,
                                                 req_bit,
                                                 rec_eff_slot[dep_idx],
                                                 rec_eff_thresh[dep_idx],
                                                 &had_active)) {
                    if (out_error) {
                        *out_error = had_active
                                         ? "ChainedOpRecord cross-engine wait threshold < prod_signal_ordinal"
                                         : "ChainedOpRecord has unsynced cross-engine dep";
                    }
                    return false;
                }
            }
        }
    }

    // Hardened CCB decoder (P1-T1-3: bounds-check BEFORE every single memcpy!).
    const uint64_t ccb_size = image.ccb_bytes.size();
    if (ccb_size == 0ull || (ccb_size % kCcbAlignBytes) != 0ull) {
        if (out_error) *out_error = "ccb_bytes is empty or not 256B-aligned";
        return false;
    }
    const uint64_t ccb_align = image.ccb_command_alignment;
    uint32_t n_recipe_base = 0u;
    uint32_t n_alloc_bar   = 0u;
    uint32_t n_dispatch    = 0u;
    uint32_t n_disp_bar    = 0u;

    uint64_t pos = 0ull;
    while (pos < ccb_size) {
        const uint64_t rem_ccb   = ccb_size - pos;
        const uint64_t rem_align = ccb_align - (pos % ccb_align);
        if (rem_ccb < sizeof(uint32_t)) {
            if (out_error) *out_error = "Truncated CCB command header";
            return false;
        }
        const uint32_t w0 = load_le32(image.ccb_bytes.data() + pos);
        const uint32_t opcode = w0 & 0x1Fu;

        uint64_t len = 0ull;
        switch (opcode) {
            case ::ge::kOpNop: {
                if (rem_ccb < sizeof(::ge::SchedCmdNop)) {
                    if (out_error) *out_error = "Truncated CCB NOP";
                    return false;
                }
                ::ge::SchedCmdNop nop{};
                std::memcpy(&nop, image.ccb_bytes.data() + pos, sizeof(nop));
                len = 4ull + static_cast<uint64_t>(nop.padding_count) * 4ull;
                if (len > rem_align || len > rem_ccb) {
                    if (out_error) *out_error = "CCB NOP crosses command_alignment boundary or EOF";
                    return false;
                }
                break;
            }
            case ::ge::kOpUpdateRecipeBaseV2: {
                if (rem_ccb < sizeof(::ge::SchedCmdUpdateRecipeBaseV2Hdr)) {
                    if (out_error) *out_error = "Truncated UPDATE_RECIPE_BASE_V2 header";
                    return false;
                }
                ::ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
                std::memcpy(&hdr, image.ccb_bytes.data() + pos, sizeof(hdr));
                if (hdr.num_recipe_addrs == 0u || hdr.num_recipe_addrs > 4u) {
                    if (out_error) *out_error = "UPDATE_RECIPE_BASE_V2 invalid num_recipe_addrs";
                    return false;
                }
                len = sizeof(hdr) + static_cast<uint64_t>(hdr.num_recipe_addrs) * sizeof(uint64_t);
                if (len > rem_align || len > rem_ccb) {
                    if (out_error) *out_error = "UPDATE_RECIPE_BASE_V2 crosses alignment or EOF";
                    return false;
                }
                if (hdr.recipe_base_index0 != 0u) {
                    if (out_error) *out_error = "UPDATE_RECIPE_BASE_V2 recipe_base_index0 != 0";
                    return false;
                }
                ++n_recipe_base;
                break;
            }
            case ::ge::kOpAllocBarrierV2: {
                len = sizeof(::ge::SchedCmdAllocBarrierV2);
                if (len > rem_align || len > rem_ccb) {
                    if (out_error) *out_error = "ALLOC_BARRIER_V2 crosses command_alignment or EOF";
                    return false;
                }
                ::ge::SchedCmdAllocBarrierV2 cmd{};
                std::memcpy(&cmd, image.ccb_bytes.data() + pos, sizeof(cmd));
                if (cmd.target_value != image.barrier_target_value ||
                    (cmd.b2b_exec_with_no_fence != 0u) != image.b2b_exec_with_no_fence ||
                    (cmd.allocate_so_set != 0u) != image.allocate_so_set ||
                    (cmd.rel_so_set != 0u) != image.release_so_set ||
                    cmd.num_engine_group_type != image.active_engine_groups.size()) {
                    if (out_error) *out_error = "ALLOC_BARRIER_V2 fields mismatch image metadata";
                    return false;
                }
                ++n_alloc_bar;
                break;
            }
            case ::ge::kOpDispatchComputeEcbListV3: {
                len = sizeof(::ge::SchedCmdDispatchComputeEcbV3);
                if (len > rem_align || len > rem_ccb) {
                    if (out_error) *out_error = "DISPATCH_COMPUTE_ECB_LIST_V3 crosses alignment or EOF";
                    return false;
                }
                ::ge::SchedCmdDispatchComputeEcbV3 cmd{};
                std::memcpy(&cmd, image.ccb_bytes.data() + pos, sizeof(cmd));
                const uint8_t slot = group_slot_index(static_cast<uint8_t>(cmd.engine_group_type));
                if (slot >= 3u || !image.groups[slot].active) {
                    if (out_error) *out_error = "DISPATCH_COMPUTE_ECB_LIST_V3 targets inactive group";
                    return false;
                }
                const ChainGroupSlice& gs = image.groups[slot];
                if (cmd.static_ecb_list_offset != gs.static_offset_chunks ||
                    cmd.dynamic_ecb_list_addr_256 != ((gs.dyn_core_addr >> 8u) & 0x00FFFFFFu) ||
                    (cmd.single_static_chunk != 0u) != gs.single_static_chunk ||
                    (cmd.single_dynamic_chunk != 0u) != gs.single_dynamic_chunk ||
                    cmd.cmpt_stream_index != image.cmpt_stream_index) {
                    if (out_error) *out_error = "DISPATCH_COMPUTE_ECB_LIST_V3 payload mismatch";
                    return false;
                }
                ++n_dispatch;
                break;
            }
            case ::ge::kOpDispatchBarrier: {
                len = sizeof(::ge::SchedCmdDispatchBarrier);
                if (len > rem_align || len > rem_ccb) {
                    if (out_error) *out_error = "DISPATCH_BARRIER crosses command_alignment or EOF";
                    return false;
                }
                ::ge::SchedCmdDispatchBarrier cmd{};
                std::memcpy(&cmd, image.ccb_bytes.data() + pos, sizeof(cmd));
                if (cmd.num_engine_group_type != image.active_engine_groups.size()) {
                    if (out_error) *out_error = "DISPATCH_BARRIER group count mismatch";
                    return false;
                }
                ++n_disp_bar;
                break;
            }
            default: {
                if (out_error) {
                    *out_error = "Unexpected CCB opcode " + std::to_string(opcode) +
                                 " at offset " + std::to_string(pos);
                }
                return false;
            }
        }
        pos += len;
    }

    if (n_recipe_base != (image.emits_update_recipe_base ? 1u : 0u) ||
        n_alloc_bar != 1u ||
        n_dispatch != active_group_count ||
        n_disp_bar != 1u) {
        if (out_error) *out_error = "CCB does not match exact single-doorbell command sequence";
        return false;
    }
    return true;
}

DualStreamDagReport verify_dual_stream_dag(const ChainedStepImage& image) {
    std::vector<DualStreamDagNode> nodes;
    nodes.reserve(image.op_records.size());
    for (const ChainedOpRecord& rec : image.op_records) {
        DualStreamDagNode n{};
        n.node_id               = rec.op_index;
        n.layer_idx             = rec.layer_idx;
        n.lane_id               = rec.lane_id;
        n.wait_vsob_bitmap      = rec.wait_vsob_bitmap;
        n.wait_vsob_ids         = rec.wait_vsob_ids;
        n.deps                  = rec.deps;
        n.explicit_sync_barrier = rec.explicit_sync_barrier;
        n.prod_signal_ordinal   = rec.prod_signal_ordinal;
        n.prod_sob_slot_idx     = rec.prod_sob_slot_idx;
        n.prod_sob_threshold    = rec.prod_sob_threshold;
        switch (rec.kind) {
            case ChainOpKind::TPC:        n.engine = DagEngineClass::TPC; break;
            case ChainOpKind::MME:        n.engine = DagEngineClass::MME; break;
            case ChainOpKind::EDMA:       n.engine = DagEngineClass::EDMA; break;
            case ChainOpKind::MTP_VERIFY: n.engine = DagEngineClass::MTP_VERIFY; break;
        }
        nodes.push_back(std::move(n));
    }
    return verify_dual_stream_dag(nodes);
}

} // namespace banz
