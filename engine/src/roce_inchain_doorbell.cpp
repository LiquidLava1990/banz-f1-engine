// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Zero-FW Single-Chain RoCEv2 Doorbell via kSob + QMAN MSG_LONG
// In-Chain Signaling for Deterministic TP2/TP4 AllReduce (W20 Option B / W22 Item #3).

#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace banz::inchain_roce {

namespace {

constexpr bool is_power_of_two_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

constexpr bool is_node_a_module(uint32_t module_id) noexcept {
    return module_id >= 4u && module_id <= 7u;
}

constexpr bool is_node_b_module(uint32_t module_id) noexcept {
    return module_id <= 3u;
}

constexpr bool is_scale_out_nic(uint32_t hw_nic) noexcept {
    return hw_nic == 8u || hw_nic == 22u || hw_nic == 23u;
}

void write_u32_le(uint8_t* dst, uint32_t val) noexcept {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
}

uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

void append_raw_bytes(std::vector<uint8_t>& out, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + len);
}

bool set_plan_fail(InChainAllReduceStepPlan& plan,
                   InChainFallbackReason reason,
                   const std::string& msg) {
    plan = InChainAllReduceStepPlan{};
    plan.valid           = false;
    plan.fallback_reason = reason;
    plan.error_detail    = msg;
    return false;
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

inline uint16_t fp32_to_bf16_rne(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    // Preserve NaN as quiet NaN rather than wrapping to Inf.
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

} // namespace

// ============================================================================
// Fail-Closed Fallback Classification & Lever Parsing
// ============================================================================

const char* fallback_reason_name(InChainFallbackReason reason) noexcept {
    switch (reason) {
        case InChainFallbackReason::kNone:                      return "none";
        case InChainFallbackReason::kLeverDisabled:             return "lever_disabled";
        case InChainFallbackReason::kUnsupportedWorldSize:      return "unsupported_world_size";
        case InChainFallbackReason::kModuleDisallowed:          return "module_disallowed";
        case InChainFallbackReason::kInvalidDbFifoAddr:         return "invalid_db_fifo_addr";
        case InChainFallbackReason::kInvalidQpHandle:           return "invalid_qp_handle";
        case InChainFallbackReason::kInvalidSobMapping:         return "invalid_sob_mapping";
        case InChainFallbackReason::kFifoCreditExhausted:       return "fifo_credit_exhausted";
        case InChainFallbackReason::kSobOverflowOrMonotonicity: return "sob_overflow_or_monotonicity";
        case InChainFallbackReason::kInvalidPayloadSpec:        return "invalid_payload_spec";
        case InChainFallbackReason::kPlanBuildFailed:           return "plan_build_failed";
    }
    return "unknown";
}

bool parse_roce_inchain_doorbell_lever(const char* value, bool& out_enabled) noexcept {
    out_enabled = false;
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    std::string lower;
    lower.reserve(8u);
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value); *p != '\0'; ++p) {
        if (lower.size() >= 16u) return false;
        lower.push_back(static_cast<char>(std::tolower(*p)));
    }
    if (lower == "0" || lower == "off" || lower == "false" || lower == "no") {
        out_enabled = false;
        return true;
    }
    if (lower == "1" || lower == "on" || lower == "true" || lower == "yes") {
        out_enabled = true;
        return true;
    }
    out_enabled = false;
    return false;
}

bool read_roce_inchain_doorbell_env(const char* env_override) noexcept {
    const char* raw = env_override ? env_override : std::getenv(kLeverEnvVar);
    if (raw == nullptr || raw[0] == '\0') {
        return kDefaultLeverEnabled;
    }
    bool parsed = false;
    if (!parse_roce_inchain_doorbell_lever(raw, parsed)) {
        return false; // Fail closed on garbage env value
    }
    return parsed;
}

uint32_t select_adaptive_links_per_peer(uint32_t payload_bytes, uint32_t max_links) noexcept {
    const uint32_t capped = std::clamp(max_links, 1u, kG2LinksPerPeer);
    if (payload_bytes < kAdaptive3LinkMinBytes) {
        return 1u;
    }
    return capped;
}

// ============================================================================
// BAR/LBW Address & Credit Validation
// ============================================================================

bool validate_db_fifo_lbw_range(uint64_t lbw_addr) noexcept {
    if (lbw_addr < kG2Nic0Umr0Doorbell0Base || lbw_addr >= kG2NicUmrWindowEnd) {
        return false;
    }
    if ((lbw_addr & 7ULL) != 0ULL) {
        return false; // Must be 8-byte aligned for 2x32b doorbell entry
    }
    const uint64_t rel = lbw_addr - kG2Nic0Umr0Doorbell0Base;
    const uint64_t macro_off = rel % kG2NicMacroCfgStride;
    // Port 0 lives at macro_off in [0x00000, 0x0F000); Port 1 lives at [0x20000, 0x2F000).
    uint64_t port_off = macro_off;
    if (port_off >= kG2NicPortCfgStride) {
        port_off -= kG2NicPortCfgStride;
    }
    if (port_off >= static_cast<uint64_t>(kG2NicUmrMaxPages) * kG2NicUmrPageStride) {
        return false;
    }
    const uint64_t sub_off = port_off % kG2NicUmrPageStride;
    if (sub_off != kG2NicDoorbell0SubOffset && sub_off != kG2NicDoorbell1SubOffset) {
        return false;
    }
    if (lbw_addr < kG2CfgBase || (lbw_addr - kG2CfgBase) + kG2NicDbEntryBytes > kG2LbuWindowSize) {
        return false;
    }
    return true;
}

bool derive_and_validate_db_fifo_lbw(uint32_t local_module,
                                     uint32_t hw_nic,
                                     uint32_t usr_fifo_num,
                                     uint32_t regs_offset,
                                     uint8_t allowed_peer_mask,
                                     bool allow_node_b,
                                     uint64_t expected_lbw_addr,
                                     uint64_t& out_lbw64,
                                     uint32_t& out_lbu32,
                                     uint8_t& out_remote_module,
                                     InChainFallbackReason* out_reason,
                                     std::string* err_msg,
                                     bool allow_cross_node) {
    out_lbw64         = 0ULL;
    out_lbu32         = 0u;
    out_remote_module = 0xFFu;

    auto fail = [&](InChainFallbackReason r, const std::string& m) {
        if (out_reason) *out_reason = r;
        if (err_msg) *err_msg = m;
        return false;
    };

    const bool use_node_b = allow_node_b && is_node_b_module(local_module);
    if (!use_node_b && !is_node_a_module(local_module)) {
        return fail(InChainFallbackReason::kModuleDisallowed,
                    "Disallowed local_module " + std::to_string(local_module) +
                        " (Node B requires explicit allow_node_b=true; >=8 forbidden)");
    }
    if (hw_nic >= kG2MaxNics || is_scale_out_nic(hw_nic)) {
        return fail(InChainFallbackReason::kInvalidDbFifoAddr,
                    "Invalid or scale-out hw_nic " + std::to_string(hw_nic));
    }

    const uint8_t peer_mod = hls2_peer_module_for_nic(local_module, hw_nic);
    const uint8_t domain_mask = (allow_cross_node && allow_node_b)
                                    ? kAllNodesModuleMask
                                    : (use_node_b ? kNodeBModuleMask : kNodeAModuleMask);
    const uint8_t eff_mask = static_cast<uint8_t>(allowed_peer_mask & domain_mask);
    if (peer_mod >= 8u || peer_mod == local_module ||
        (eff_mask & static_cast<uint8_t>(1u << peer_mod)) == 0u) {
        return fail(InChainFallbackReason::kModuleDisallowed,
                    "hw_nic " + std::to_string(hw_nic) + " on module " +
                        std::to_string(local_module) + " connects to disallowed peer module " +
                        std::to_string(static_cast<uint32_t>(peer_mod)));
    }

    if (usr_fifo_num == 0u || usr_fifo_num > kG2NicMaxUsrFifos) {
        return fail(InChainFallbackReason::kInvalidDbFifoAddr,
                    "usr_fifo_num " + std::to_string(usr_fifo_num) + " out of [1..30]");
    }
    const uint32_t hw_id    = usr_fifo_num - 1u;
    const uint32_t umr_page = hw_id >> 1u;
    const uint32_t expected_sub =
        ((hw_id & 1u) == 0u) ? kG2NicDoorbell0SubOffset : kG2NicDoorbell1SubOffset;
    if (regs_offset != expected_sub) {
        return fail(InChainFallbackReason::kInvalidDbFifoAddr,
                    "regs_offset " + std::to_string(regs_offset) +
                        " mismatches usr_fifo_num parity (expected " +
                        std::to_string(expected_sub) + ")");
    }

    const uint64_t macro    = static_cast<uint64_t>(hw_nic >> 1u);
    const uint64_t sub_port = static_cast<uint64_t>(hw_nic & 1u);
    const uint64_t lbw = kG2Nic0Umr0Doorbell0Base +
                         macro * kG2NicMacroCfgStride +
                         sub_port * kG2NicPortCfgStride +
                         static_cast<uint64_t>(umr_page) * kG2NicUmrPageStride +
                         static_cast<uint64_t>(regs_offset);

    if (!validate_db_fifo_lbw_range(lbw)) {
        return fail(InChainFallbackReason::kInvalidDbFifoAddr,
                    "Derived DB_FIFO LBW address outside validated Gaudi 2 NIC UMR window");
    }
    if (expected_lbw_addr != 0ULL && expected_lbw_addr != lbw) {
        return fail(InChainFallbackReason::kInvalidDbFifoAddr,
                    "Explicit DB_FIFO LBW address does not match derived Gaudi 2 UMR slot");
    }

    out_lbw64         = lbw;
    out_lbu32         = kG2LbuWindowBase + static_cast<uint32_t>(lbw - kG2CfgBase);
    out_remote_module = peer_mod;
    if (out_reason) *out_reason = InChainFallbackReason::kNone;
    return true;
}

bool validate_db_fifo_credits(uint32_t fifo_size_bytes,
                              uint32_t fifo_pi,
                              uint32_t fifo_ci,
                              uint32_t needed_entries,
                              uint32_t& out_max_entries,
                              uint32_t& out_free_credits) noexcept {
    out_max_entries  = 0u;
    out_free_credits = 0u;
    if (fifo_size_bytes < 4u * kG2NicDbEntryBytes || (fifo_size_bytes % kG2NicDbEntryBytes) != 0u) {
        return false;
    }
    const uint32_t entries = fifo_size_bytes / kG2NicDbEntryBytes;
    if (!is_power_of_two_u32(entries)) {
        return false;
    }
    const uint32_t guard = 1u + kG2DbFifoValidatedExtraGuard; // 1 sentinel + 1 HW CI lag
    if (entries <= guard) {
        return false;
    }
    const uint32_t mask = entries - 1u;
    const uint32_t used = (entries + (fifo_pi & mask) - (fifo_ci & mask)) & mask;
    const uint32_t avail = entries - used;
    const uint32_t free_c = (avail > guard) ? (avail - guard) : 0u;

    out_max_entries  = entries;
    out_free_credits = free_c;
    if (needed_entries == 0u || needed_entries > kG2DbFifoValidatedWaveCap) {
        return false;
    }
    return needed_entries <= free_c;
}

bool compute_sm_sob_addrs(uint32_t sm_dcore,
                          uint16_t sob_id,
                          uint64_t& out_lbw64,
                          uint32_t& out_lbw27,
                          uint32_t& out_lbu32) noexcept {
    out_lbw64 = 0ULL;
    out_lbw27 = 0u;
    out_lbu32 = 0u;
    if (sm_dcore > kG2MaxDcoreIndex || sob_id > kG2MaxSobId) {
        return false;
    }
    const uint64_t addr = kG2Dcore0SmObjsBase +
                          static_cast<uint64_t>(sm_dcore) * kG2DcoreStride +
                          4ULL * static_cast<uint64_t>(sob_id);
    if (addr < kG2CfgBase || (addr - kG2CfgBase) + 4ULL > kG2LbuWindowSize) {
        return false;
    }
    out_lbw64 = addr;
    out_lbw27 = static_cast<uint32_t>(addr & kG2Sob27Mask);
    out_lbu32 = kG2LbuWindowBase + static_cast<uint32_t>(addr - kG2CfgBase);
    return true;
}

bool compute_sm_mon_addrs(uint32_t sm_dcore,
                          uint16_t mon_id,
                          SmMonitorRegAddrs& out) noexcept {
    out = SmMonitorRegAddrs{};
    if (sm_dcore > kG2MaxDcoreIndex || mon_id > kG2MaxMonId) {
        return false;
    }
    const uint64_t sm_base = kG2Dcore0SmObjsBase +
                             static_cast<uint64_t>(sm_dcore) * kG2DcoreStride;
    const uint64_t off4 = 4ULL * static_cast<uint64_t>(mon_id);
    out.pay_addrl = sm_base + kG2SmMonPayAddrLOff + off4;
    out.pay_addrh = sm_base + kG2SmMonPayAddrHOff + off4;
    out.pay_data  = sm_base + kG2SmMonPayDataOff + off4;
    out.arm       = sm_base + kG2SmMonArmOff + off4;
    out.config    = sm_base + kG2SmMonConfigOff + off4;
    return true;
}

bool validate_remote_sob_lbw27(uint32_t remote_sob_lbw27) noexcept {
    if (remote_sob_lbw27 == 0u || (remote_sob_lbw27 & 3u) != 0u ||
        (remote_sob_lbw27 & ~kG2Sob27Mask) != 0u) {
        return false;
    }
    for (uint32_t d = 0u; d <= kG2MaxDcoreIndex; ++d) {
        const uint32_t base27 = static_cast<uint32_t>(
            (kG2Dcore0SmObjsBase + static_cast<uint64_t>(d) * kG2DcoreStride) & kG2Sob27Mask);
        const uint32_t end27 = base27 + 4u * (static_cast<uint32_t>(kG2MaxSobId) + 1u);
        if (remote_sob_lbw27 >= base27 && remote_sob_lbw27 < end27) {
            return true;
        }
    }
    return false;
}

bool validate_engine_fence_lbw_addr(uint64_t fence_lbw_addr) noexcept {
    if (fence_lbw_addr < kG2CfgBase || (fence_lbw_addr & 3ULL) != 0ULL) {
        return false;
    }
    return (fence_lbw_addr - kG2CfgBase) + 4ULL <= kG2LbuWindowSize;
}

uint64_t gaudi2_tpc_fence3_rdata_lbw(uint32_t tpc_idx) noexcept {
    if (tpc_idx >= kG2DefaultTpcCores) {
        return 0ULL;
    }
    const uint32_t dcore = tpc_idx / 6u;
    const uint32_t local = tpc_idx % 6u;
    return kG2Dcore0Tpc0QmBase +
           static_cast<uint64_t>(dcore) * kG2DcoreStride +
           static_cast<uint64_t>(local) * kG2TpcQmStride +
           kG2QmCpFence3Rdata4;
}

// ============================================================================
// Low-Level QMAN Packet Encoders
// ============================================================================

bool encode_doorbell_dwords(uint32_t wqe_pi,
                            uint32_t qp_num,
                            uint32_t hw_nic,
                            uint32_t wq_depth,
                            DoorbellDwords& out_dw,
                            std::string* err_msg) {
    out_dw = DoorbellDwords{};
    if (hw_nic >= kG2MaxNics || is_scale_out_nic(hw_nic)) {
        if (err_msg) *err_msg = "encode_doorbell_dwords: invalid or scale-out hw_nic";
        return false;
    }
    if (!is_power_of_two_u32(wq_depth) || wq_depth < 4u || wq_depth > (kG2MaxWqePi + 1u)) {
        if (err_msg) *err_msg = "encode_doorbell_dwords: wq_depth must be power of 2 in [4..2^22]";
        return false;
    }
    if (wqe_pi >= wq_depth || wqe_pi > kG2MaxWqePi) {
        if (err_msg) *err_msg = "encode_doorbell_dwords: wqe_pi out of range";
        return false;
    }
    if (qp_num == 0u || qp_num > kG2MaxQpNum) {
        if (err_msg) *err_msg = "encode_doorbell_dwords: qp_num must be non-zero 24-bit QPN";
        return false;
    }

    G2NicUserDb db{};
    db.wqe_pi   = wqe_pi & kG2MaxWqePi;
    db.reserved = 0u;
    db.qpn      = qp_num & kG2MaxQpNum;
    db.port     = static_cast<uint8_t>(hw_nic);

    uint32_t raw[2]{};
    std::memcpy(raw, &db, sizeof(raw));
    out_dw.dw0 = raw[0];
    out_dw.dw1 = raw[1];
    return true;
}

std::array<ge::QmanPacketMsgLong, 2> encode_doorbell_msg_long_pair(
    uint64_t db_fifo_lbw_addr,
    const DoorbellDwords& dw,
    bool eng_barrier_before) noexcept {
    std::array<ge::QmanPacketMsgLong, 2> pkts{};

    pkts[0].value          = dw.dw0;
    pkts[0].pred           = 0u;
    pkts[0].weakly_ordered = 0u; // Strict ordering mandatory for 2x32-bit UMR doorbell
    pkts[0].no_snoop       = 0u;
    pkts[0].op             = 0u; // Write immediate 32-bit value
    pkts[0].opcode         = ge::kQmanMsgLong;
    pkts[0].eng_barrier    = eng_barrier_before ? 1u : 0u;
    pkts[0].swtc           = 0u;
    pkts[0].msg_barrier    = 1u;
    pkts[0].addr           = db_fifo_lbw_addr;

    pkts[1].value          = dw.dw1;
    pkts[1].pred           = 0u;
    pkts[1].weakly_ordered = 0u;
    pkts[1].no_snoop       = 0u;
    pkts[1].op             = 0u;
    pkts[1].opcode         = ge::kQmanMsgLong;
    pkts[1].eng_barrier    = 0u;
    pkts[1].swtc           = 0u;
    pkts[1].msg_barrier    = 1u;
    pkts[1].addr           = db_fifo_lbw_addr + 4ULL;
    return pkts;
}

bool append_monitor_init_qman(std::vector<uint8_t>& out,
                              uint32_t sm_dcore,
                              uint16_t mon_id,
                              uint16_t sob_rx0,
                              uint16_t sob_rx1,
                              uint64_t engine_fence_rdata_addr,
                              std::string* err_msg) {
    if (sob_rx0 == sob_rx1) {
        if (err_msg) *err_msg = "Ping-pong sob_rx[0] and sob_rx[1] must be distinct";
        return false;
    }
    if ((sob_rx0 >> kG2SobBankGroupShift) != (sob_rx1 >> kG2SobBankGroupShift)) {
        if (err_msg) *err_msg = "Ping-pong sob_rx[0/1] must share the same 2048-SOB monitor group";
        return false;
    }
    if (!validate_engine_fence_lbw_addr(engine_fence_rdata_addr)) {
        if (err_msg) *err_msg = "Invalid engine CP_FENCE3_RDATA_4 LBW address";
        return false;
    }
    SmMonitorRegAddrs mon{};
    uint64_t sob0_lbw = 0ULL, sob1_lbw = 0ULL;
    uint32_t sob0_27 = 0u, sob1_27 = 0u, sob0_lbu = 0u, sob1_lbu = 0u;
    if (!compute_sm_mon_addrs(sm_dcore, mon_id, mon) ||
        !compute_sm_sob_addrs(sm_dcore, sob_rx0, sob0_lbw, sob0_27, sob0_lbu) ||
        !compute_sm_sob_addrs(sm_dcore, sob_rx1, sob1_lbw, sob1_27, sob1_lbu)) {
        if (err_msg) *err_msg = "Invalid SM dcore, monitor ID, or SOB ID";
        return false;
    }

    const uint32_t cfg_val = ge::make_g2_mon_config(
        sob_rx0, /*wr_num=*/0u, /*cq_en=*/false, /*lbw_en=*/false, /*long_sob=*/false);

    // Zero both ping-pong RX SOBs, then bind monitor payload -> engine CP_FENCE3_RDATA_4 (+1).
    ge::append_qman_msg_long(out, sob0_lbw, 0u, /*eng_barrier=*/false, /*msg_barrier=*/true, false);
    ge::append_qman_msg_long(out, sob1_lbw, 0u, /*eng_barrier=*/false, /*msg_barrier=*/true, false);
    ge::append_qman_msg_long(out, mon.pay_addrl,
                             static_cast<uint32_t>(engine_fence_rdata_addr & 0xFFFFFFFFULL),
                             false, true, false);
    ge::append_qman_msg_long(out, mon.pay_addrh,
                             static_cast<uint32_t>(engine_fence_rdata_addr >> 32),
                             false, true, false);
    ge::append_qman_msg_long(out, mon.pay_data, 1u, false, true, false);
    ge::append_qman_msg_long(out, mon.config, cfg_val, false, true, false);
    return true;
}

bool append_sob_monitor_wait_qman(std::vector<uint8_t>& out,
                                  uint32_t sm_dcore,
                                  uint16_t mon_id,
                                  uint16_t sob_id,
                                  uint16_t target_val,
                                  uint8_t fence_id,
                                  bool eng_barrier_before,
                                  std::string* err_msg) {
    if (fence_id > 3u) {
        if (err_msg) *err_msg = "QMAN fence_id must be in [0..3]";
        return false;
    }
    if (target_val == 0u || target_val > kG2SafeMaxSobValue) {
        if (err_msg) *err_msg = "SOB wait target_val out of safe range [1..28000]";
        return false;
    }
    SmMonitorRegAddrs mon{};
    uint64_t sob_lbw = 0ULL;
    uint32_t sob_27 = 0u, sob_lbu = 0u;
    if (!compute_sm_mon_addrs(sm_dcore, mon_id, mon) ||
        !compute_sm_sob_addrs(sm_dcore, sob_id, sob_lbw, sob_27, sob_lbu)) {
        if (err_msg) *err_msg = "Invalid SM dcore, monitor ID, or SOB ID";
        return false;
    }

    const uint32_t arm_val = ge::make_g2_mon_arm(sob_id, target_val, /*equal_mode=*/false);
    ge::append_qman_msg_long(out, mon.arm, arm_val, eng_barrier_before, /*msg_barrier=*/true, false);
    ge::append_qman_fence(out, fence_id, /*target_val=*/1u, /*dec_val=*/1u,
                          /*eng_barrier=*/false, /*msg_barrier=*/true, false);
    return true;
}

bool append_sob_write_qman(std::vector<uint8_t>& out,
                           uint32_t sm_dcore,
                           uint16_t sob_id,
                           uint32_t sob_reg_value,
                           bool eng_barrier_before,
                           bool msg_barrier,
                           std::string* err_msg) {
    uint64_t sob_lbw = 0ULL;
    uint32_t sob_27 = 0u, sob_lbu = 0u;
    if (!compute_sm_sob_addrs(sm_dcore, sob_id, sob_lbw, sob_27, sob_lbu)) {
        if (err_msg) *err_msg = "Invalid SM dcore or SOB ID for SOB write";
        return false;
    }
    ge::append_qman_msg_long(out, sob_lbw, sob_reg_value, eng_barrier_before, msg_barrier, false);
    return true;
}

// ============================================================================
// Pre-Staged Circular kSob WQE Ring & Single-Chain AllReduce Step Plan Builder
// ============================================================================

bool prestage_pingpong_ksob_wqe_ring(G2NicSqWqe* swq_ring,
                                     G2NicRqWqe* rwq_ring,
                                     uint32_t wq_depth,
                                     uint64_t local_src_va,
                                     uint32_t stripe_offset,
                                     uint32_t stripe_bytes,
                                     const uint64_t peer_rx_scratch_va[kNumPingPongBanks],
                                     const uint32_t peer_sob_rx_lbw27[kNumPingPongBanks],
                                     const uint32_t local_sob_tx_lbw27[kNumPingPongBanks],
                                     bool track_tx_sob,
                                     std::string* err_msg) {
    if (swq_ring == nullptr) {
        if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: null swq_ring";
        return false;
    }
    if (!is_power_of_two_u32(wq_depth) || wq_depth < 4u || wq_depth > (kG2MaxWqePi + 1u)) {
        if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: invalid wq_depth";
        return false;
    }
    if (local_src_va == 0ULL || stripe_bytes == 0u) {
        if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: invalid local_src_va or stripe_bytes";
        return false;
    }
    for (uint32_t b = 0u; b < kNumPingPongBanks; ++b) {
        if (peer_rx_scratch_va[b] == 0ULL || !validate_remote_sob_lbw27(peer_sob_rx_lbw27[b])) {
            if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: invalid peer RX VA or remote SOB LBW";
            return false;
        }
        if (track_tx_sob && !validate_remote_sob_lbw27(local_sob_tx_lbw27[b])) {
            if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: invalid local TX SOB LBW";
            return false;
        }
    }
    if (peer_sob_rx_lbw27[0] == peer_sob_rx_lbw27[1] ||
        peer_rx_scratch_va[0] == peer_rx_scratch_va[1]) {
        if (err_msg) *err_msg = "prestage_pingpong_ksob_wqe_ring: ping-pong bank 0 and 1 must be disjoint";
        return false;
    }

    // Power-of-2 wq_depth is always even: slot parity `slot & 1` permanently maps to bank 0 / bank 1.
    for (uint32_t slot = 0u; slot < wq_depth; ++slot) {
        const uint32_t bank = slot & 1u;
        // Mandatory `reduction_cfg = 0`: plain RDMA WRITE into disjoint per-sender slot so
        // canonical rank-order FP32 RNE reduction is preserved bit-exact across TP2 / TP4!
        swq_ring[slot].fill_linear_write(
            slot,
            local_src_va + static_cast<uint64_t>(stripe_offset),
            peer_rx_scratch_va[bank] + static_cast<uint64_t>(stripe_offset),
            stripe_bytes,
            /*reduction_cfg=*/0u,
            G2NicCmplMode::kSob,
            peer_sob_rx_lbw27[bank],
            /*cqe_tag=*/0u,
            /*ack_req=*/true);

        if (rwq_ring != nullptr) {
            const G2NicCmplMode rq_cmpl = track_tx_sob ? G2NicCmplMode::kSob : G2NicCmplMode::kNone;
            const uint32_t rq_sob = track_tx_sob ? local_sob_tx_lbw27[bank] : 0u;
            rwq_ring[slot].fill_linear_cmpl(slot, stripe_bytes, rq_cmpl, rq_sob, /*cqe_tag=*/0u);
        }
    }
    return true;
}

bool build_inchain_allreduce_step_plan(const InChainDoorbellConfig& cfg,
                                       InChainAllReduceStepPlan& out_plan) {
    out_plan = InChainAllReduceStepPlan{};

    // 1. Explicit opt-in lever check (`roce_inchain_doorbell=off` by default -> clean fallback!).
    if (!cfg.enabled) {
        return set_plan_fail(out_plan, InChainFallbackReason::kLeverDisabled,
                             "roce_inchain_doorbell=off (opt-in lever disabled; using host Direct RoCEv2)");
    }

    // 2. Supported TP world size check (TP2, TP4, and TP8 with explicit cross-node opt-in).
    if (cfg.world_size != 2u && cfg.world_size != 4u && cfg.world_size != 8u) {
        return set_plan_fail(out_plan, InChainFallbackReason::kUnsupportedWorldSize,
                             "Unsupported TP world_size " + std::to_string(cfg.world_size) +
                                 " (only TP2, TP4, and TP8 are supported)");
    }
    const bool allow_cross_node = (cfg.world_size == 8u && cfg.allow_cross_node_tp8 && cfg.allow_node_b);
    if (cfg.world_size == 8u && !allow_cross_node) {
        return set_plan_fail(out_plan, InChainFallbackReason::kModuleDisallowed,
                             "TP8 in-chain RoCE requires explicit allow_cross_node_tp8=true and allow_node_b=true");
    }
    if (cfg.self_rank >= cfg.world_size) {
        return set_plan_fail(out_plan, InChainFallbackReason::kUnsupportedWorldSize,
                             "self_rank " + std::to_string(cfg.self_rank) +
                                 " >= world_size " + std::to_string(cfg.world_size));
    }

    // 3. Step call count & payload validation.
    if (cfg.calls_per_step == 0u) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                             "calls_per_step must be >= 1");
    }
    // internal W22 P1-2: Sender bank comes from circular WQE slot parity (`slot & 1`) while receiver
    // bank comes from `call_idx & 1` restarting at 0 each step. Both `calls_per_step` and
    // `initial_wqe_pi` MUST be even under EVERY policy so sender and receiver banks stay locked.
    if ((cfg.calls_per_step & 1u) != 0u) {
        return set_plan_fail(out_plan, InChainFallbackReason::kSobOverflowOrMonotonicity,
                             "calls_per_step must be even to preserve ping-pong WQE bank parity across steps");
    }
    if (cfg.payload_bytes == 0u || (cfg.payload_bytes & 1u) != 0u) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                             "payload_bytes must be a positive even BF16 byte count");
    }
    if (cfg.rx_slot_bytes < cfg.payload_bytes) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                             "rx_slot_bytes is smaller than payload_bytes");
    }
    if (cfg.local_src_va == 0ULL) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                             "local_src_va is zero");
    }
    for (uint32_t b = 0u; b < kNumPingPongBanks; ++b) {
        for (uint32_t r = 0u; r < cfg.world_size; ++r) {
            if (r == cfg.self_rank) continue;
            if (cfg.local_rx_scratch_va[b][r] == 0ULL) {
                return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                                     "Missing local_rx_scratch_va for bank " + std::to_string(b) +
                                         " rank " + std::to_string(r));
            }
        }
    }

    // 4. Sync Manager SOB & Monitor mapping validation.
    if (cfg.sync.sm_dcore > kG2MaxDcoreIndex || cfg.sync.mon_id > kG2MaxMonId ||
        cfg.sync.fence_id > 3u || !validate_engine_fence_lbw_addr(cfg.sync.engine_fence_rdata_addr)) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                             "Invalid SM dcore, monitor ID, fence ID, or engine CP_FENCE3_RDATA_4 LBW");
    }
    if (cfg.sync.sob_rx[0] > kG2MaxSobId || cfg.sync.sob_rx[1] > kG2MaxSobId ||
        cfg.sync.sob_rx[0] == cfg.sync.sob_rx[1]) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                             "Invalid or colliding ping-pong sob_rx[0/1]");
    }
    if ((cfg.sync.sob_rx[0] >> kG2SobBankGroupShift) !=
        (cfg.sync.sob_rx[1] >> kG2SobBankGroupShift)) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                             "sob_rx[0] and sob_rx[1] must reside in the same 2048-SOB monitor group");
    }

    uint32_t local_tx_sob_lbw27[kNumPingPongBanks] = {0u, 0u};
    if (cfg.sync.track_tx_sob) {
        // internal W22 P1-3: Fail closed until TX SOB init zeroing, causal wait, reset, and 15-bit peak
        // bounding are wired into the step plan (otherwise requester kSob increments leak/overflow).
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                             "track_tx_sob=true is rejected fail-closed until TX SOB init/wait/reset is implemented");
    }
    for (uint16_t reserved_sob : cfg.sync.reserved_compute_sobs) {
        if (reserved_sob == cfg.sync.sob_rx[0] || reserved_sob == cfg.sync.sob_rx[1] ||
            (cfg.sync.track_tx_sob &&
             (reserved_sob == cfg.sync.sob_tx[0] || reserved_sob == cfg.sync.sob_tx[1]))) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                                 "RoCE in-chain SOB collides with reserved compute PreparedChain SOB " +
                                     std::to_string(reserved_sob));
        }
    }

    // 5. Adaptive link count & stripe layout.
    uint32_t active_links = 1u;
    if (cfg.links_per_peer_override != 0u) {
        if (cfg.links_per_peer_override > kG2LinksPerPeer) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                                 "links_per_peer_override exceeds Gaudi 2 max 3 links/peer");
        }
        active_links = cfg.links_per_peer_override;
    } else {
        active_links = select_adaptive_links_per_peer(cfg.payload_bytes, kG2LinksPerPeer);
    }

    std::array<uint32_t, kG2LinksPerPeer> stripe_off{};
    std::array<uint32_t, kG2LinksPerPeer> stripe_len{};
    if (active_links == 1u) {
        stripe_off[0] = 0u;
        stripe_len[0] = cfg.payload_bytes;
    } else {
        uint32_t base_stripe = (cfg.payload_bytes / active_links) & ~(kStripeAlignBytes - 1u);
        if (base_stripe == 0u) {
            base_stripe = (cfg.payload_bytes / active_links) & ~1u;
        }
        if (base_stripe == 0u) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                                 "Payload too small to stripe across " +
                                     std::to_string(active_links) + " links");
        }
        for (uint32_t li = 0u; li < active_links; ++li) {
            stripe_off[li] = li * base_stripe;
            stripe_len[li] = (li + 1u == active_links)
                                 ? (cfg.payload_bytes - stripe_off[li])
                                 : base_stripe;
            if (stripe_len[li] == 0u || (stripe_len[li] & 1u) != 0u) {
                return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                                     "Invalid non-even or empty RDMA stripe length");
            }
        }
    }

    // 6. Validate expected endpoint count, uniqueness, QP handles, DB_FIFO LBW & credits.
    // Wave 24 Bug #1 fix: Accept BOTH exact active count `(W - 1) * active_links` (e.g. 3 for 1L)
    // AND full provisioned multi-link topology `(W - 1) * links_per_peer` (e.g. 9 for TP4 3x100G),
    // validating ALL provisioned endpoints and deterministically selecting `link_idx < active_links`!
    const uint32_t num_peers = cfg.world_size - 1u;
    const uint32_t expected_eps = num_peers * active_links;
    if (expected_eps == 0u || expected_eps > kG2DbFifoValidatedWaveCap) {
        return set_plan_fail(out_plan, InChainFallbackReason::kFifoCreditExhausted,
                             "Doorbell wave size exceeds validated cap <= 61");
    }
    const size_t ep_cnt = cfg.endpoints.size();
    const bool divisible_by_peers = (ep_cnt > 0u) && ((ep_cnt % num_peers) == 0u);
    const uint32_t provisioned_links = divisible_by_peers ? static_cast<uint32_t>(ep_cnt / num_peers) : 0u;
    if (!divisible_by_peers || provisioned_links < active_links || provisioned_links > kG2LinksPerPeer) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidQpHandle,
                             "Expected " + std::to_string(expected_eps) +
                                 " active (or " + std::to_string(num_peers * kG2LinksPerPeer) +
                                 " provisioned) peer link endpoints, got " + std::to_string(ep_cnt));
    }

    // Canonical endpoint ordering: ascending (peer_rank, link_idx) so QMAN stream is deterministic.
    std::vector<size_t> order(ep_cnt);
    for (size_t i = 0u; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (cfg.endpoints[a].peer_rank != cfg.endpoints[b].peer_rank) {
            return cfg.endpoints[a].peer_rank < cfg.endpoints[b].peer_rank;
        }
        return cfg.endpoints[a].link_idx < cfg.endpoints[b].link_idx;
    });

    std::array<std::array<bool, kG2LinksPerPeer>, kMaxSupportedWorldSize> seen_peer_link{};
    uint32_t seen_nic_mask = 0u;
    std::vector<VerifiedEndpointMeta> verified_eps;
    verified_eps.reserve(expected_eps);

    for (size_t oi = 0u; oi < order.size(); ++oi) {
        const auto& ep = cfg.endpoints[order[oi]];
        if (ep.peer_rank >= cfg.world_size || ep.peer_rank == cfg.self_rank ||
            ep.link_idx >= provisioned_links) {
            return set_plan_fail(out_plan, InChainFallbackReason::kUnsupportedWorldSize,
                                 "Endpoint peer_rank or link_idx out of range");
        }
        if (seen_peer_link[ep.peer_rank][ep.link_idx]) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidQpHandle,
                                 "Duplicate (peer_rank, link_idx) endpoint in configuration");
        }
        seen_peer_link[ep.peer_rank][ep.link_idx] = true;

        if (ep.qp_handle == 0ULL || ep.qp_num == 0u || ep.qp_num > kG2MaxQpNum) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidQpHandle,
                                 "Zero QP handle or invalid 24-bit qp_num on peer " +
                                     std::to_string(ep.peer_rank));
        }
        if (!is_power_of_two_u32(ep.wq_depth) || ep.wq_depth < 4u ||
            ep.wq_depth > (kG2MaxWqePi + 1u) || ep.initial_wqe_pi >= ep.wq_depth ||
            (ep.initial_wqe_pi & 1u) != 0u) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidQpHandle,
                                 "Invalid wq_depth or non-even/out-of-range initial_wqe_pi on peer " +
                                     std::to_string(ep.peer_rank));
        }

        uint64_t lbw64 = 0ULL;
        uint32_t lbu32 = 0u;
        uint8_t remote_mod = 0xFFu;
        InChainFallbackReason lbw_reason = InChainFallbackReason::kNone;
        std::string lbw_err;
        if (!derive_and_validate_db_fifo_lbw(cfg.local_module, ep.hw_nic, ep.usr_fifo_num,
                                             ep.regs_offset, cfg.allowed_peer_mask,
                                             cfg.allow_node_b, ep.explicit_db_fifo_lbw,
                                             lbw64, lbu32, remote_mod, &lbw_reason, &lbw_err,
                                             allow_cross_node)) {
            return set_plan_fail(out_plan, lbw_reason, lbw_err);
        }
        if ((seen_nic_mask & (1u << ep.hw_nic)) != 0u) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidDbFifoAddr,
                                 "Duplicate hw_nic " + std::to_string(ep.hw_nic) +
                                     " across endpoints in single wave");
        }
        seen_nic_mask |= (1u << ep.hw_nic);

        uint32_t max_entries = 0u, free_credits = 0u;
        if (!validate_db_fifo_credits(ep.fifo_size_bytes, ep.fifo_pi, ep.fifo_ci,
                                      /*needed_entries=*/1u, max_entries, free_credits)) {
            return set_plan_fail(out_plan, InChainFallbackReason::kFifoCreditExhausted,
                                 "DB FIFO credit guard failed on hw_nic " +
                                     std::to_string(ep.hw_nic));
        }

        if (ep.peer_rx_scratch_va[0] == 0ULL || ep.peer_rx_scratch_va[1] == 0ULL ||
            ep.peer_rx_scratch_va[0] == ep.peer_rx_scratch_va[1]) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidPayloadSpec,
                                 "Invalid or aliased peer_rx_scratch_va[0/1]");
        }
        if (!validate_remote_sob_lbw27(ep.peer_sob_rx_lbw27[0]) ||
            !validate_remote_sob_lbw27(ep.peer_sob_rx_lbw27[1]) ||
            ep.peer_sob_rx_lbw27[0] == ep.peer_sob_rx_lbw27[1]) {
            return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping,
                                 "Invalid or colliding peer_sob_rx_lbw27[0/1]");
        }

        if (ep.link_idx >= active_links) {
            continue;
        }

        VerifiedEndpointMeta meta{};
        meta.peer_rank        = ep.peer_rank;
        meta.remote_module    = remote_mod;
        meta.link_idx         = ep.link_idx;
        meta.hw_nic           = ep.hw_nic;
        meta.usr_fifo_num     = ep.usr_fifo_num;
        meta.regs_offset      = ep.regs_offset;
        meta.fifo_max_entries = max_entries;
        meta.qp_num           = ep.qp_num;
        meta.wq_depth         = ep.wq_depth;
        meta.initial_wqe_pi   = ep.initial_wqe_pi;
        meta.initial_fifo_pi  = ep.fifo_pi;
        meta.initial_fifo_ci  = ep.fifo_ci;
        meta.stripe_offset    = stripe_off[ep.link_idx];
        meta.stripe_bytes     = stripe_len[ep.link_idx];
        meta.db_fifo_lbw_addr = lbw64;
        meta.db_fifo_lbu_addr = lbu32;
        verified_eps.push_back(meta);
    }
    if (verified_eps.size() != expected_eps) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidQpHandle,
                             "Active link subset size mismatch (" + std::to_string(verified_eps.size()) +
                                 " != " + std::to_string(expected_eps) + ")");
    }

    // 7. Check SOB peak headroom BEFORE emitting or pre-staging any WQEs.
    const uint32_t signals_per_call = expected_eps;
    uint32_t peak_sob = signals_per_call;
    if (cfg.sob_reset_policy == SobResetPolicy::kMonotonicStepTail) {
        const uint32_t calls_per_bank = (cfg.calls_per_step + 1u) / 2u;
        const uint64_t peak64 = static_cast<uint64_t>(calls_per_bank) *
                                static_cast<uint64_t>(signals_per_call);
        if (peak64 == 0ULL || peak64 > static_cast<uint64_t>(kG2SafeMaxSobValue)) {
            return set_plan_fail(out_plan, InChainFallbackReason::kSobOverflowOrMonotonicity,
                                 "MonotonicStepTail peak SOB value " + std::to_string(peak64) +
                                     " exceeds safe 15-bit ceiling " +
                                     std::to_string(kG2SafeMaxSobValue));
        }
        peak_sob = static_cast<uint32_t>(peak64);
    } else if (signals_per_call > kG2SafeMaxSobValue) {
        return set_plan_fail(out_plan, InChainFallbackReason::kSobOverflowOrMonotonicity,
                             "signals_per_call exceeds safe 15-bit SOB ceiling");
    }

    // 8. Pre-stage static circular kSob WQE rings (only after ALL validations pass).
    size_t active_vi = 0u;
    for (size_t oi = 0u; oi < order.size(); ++oi) {
        const auto& ep = cfg.endpoints[order[oi]];
        if (ep.link_idx >= active_links) {
            continue;
        }
        if (ep.swq_ring != nullptr) {
            std::string ring_err;
            if (!prestage_pingpong_ksob_wqe_ring(
                    ep.swq_ring, ep.rwq_ring, ep.wq_depth, cfg.local_src_va,
                    verified_eps[active_vi].stripe_offset, verified_eps[active_vi].stripe_bytes,
                    ep.peer_rx_scratch_va, ep.peer_sob_rx_lbw27, local_tx_sob_lbw27,
                    cfg.sync.track_tx_sob, &ring_err)) {
                return set_plan_fail(out_plan, InChainFallbackReason::kPlanBuildFailed, ring_err);
            }
        }
        ++active_vi;
    }

    // 9. Build one-time SM monitor initialization stream.
    std::vector<uint8_t> init_stream;
    std::string build_err;
    if (!append_monitor_init_qman(init_stream, cfg.sync.sm_dcore, cfg.sync.mon_id,
                                  cfg.sync.sob_rx[0], cfg.sync.sob_rx[1],
                                  cfg.sync.engine_fence_rdata_addr, &build_err)) {
        return set_plan_fail(out_plan, InChainFallbackReason::kInvalidSobMapping, build_err);
    }

    // 10. Build per-call QMAN doorbell + SOB wait + causal reset streams & patch table.
    out_plan.valid                     = true;
    out_plan.fallback_reason           = InChainFallbackReason::kNone;
    out_plan.world_size                = cfg.world_size;
    out_plan.self_rank                 = cfg.self_rank;
    out_plan.local_module              = cfg.local_module;
    out_plan.active_links_per_peer     = active_links;
    out_plan.calls_per_step            = cfg.calls_per_step;
    out_plan.expected_signals_per_call = signals_per_call;
    out_plan.payload_bytes             = cfg.payload_bytes;
    out_plan.max_sob_value_reached     = static_cast<uint16_t>(peak_sob);
    out_plan.sob_reset_policy          = cfg.sob_reset_policy;
    out_plan.sm_dcore                  = cfg.sync.sm_dcore;
    out_plan.sob_rx[0]                 = cfg.sync.sob_rx[0];
    out_plan.sob_rx[1]                 = cfg.sync.sob_rx[1];
    out_plan.mon_id                    = cfg.sync.mon_id;
    out_plan.engine_fence_rdata_addr   = cfg.sync.engine_fence_rdata_addr;
    out_plan.fence_id                  = cfg.sync.fence_id;
    out_plan.init_monitor_qman_stream  = std::move(init_stream);
    out_plan.endpoints                 = std::move(verified_eps);

    out_plan.per_call_doorbell_qman.resize(cfg.calls_per_step);
    out_plan.per_call_wait_qman.resize(cfg.calls_per_step);
    out_plan.per_call_reset_qman.resize(cfg.calls_per_step);
    out_plan.patch_sites.reserve(static_cast<size_t>(cfg.calls_per_step) * out_plan.endpoints.size());
    out_plan.reduction_bindings.reserve(cfg.calls_per_step);

    std::vector<uint32_t> sim_wqe_pi(out_plan.endpoints.size(), 0u);
    for (size_t ei = 0u; ei < out_plan.endpoints.size(); ++ei) {
        sim_wqe_pi[ei] = out_plan.endpoints[ei].initial_wqe_pi;
    }

    uint32_t last_call_for_bank[kNumPingPongBanks] = {0u, 0u};
    for (uint32_t c = 0u; c < cfg.calls_per_step; ++c) {
        last_call_for_bank[c & 1u] = c;
    }

    uint16_t bank_accum[kNumPingPongBanks] = {0u, 0u};

    for (uint32_t c = 0u; c < cfg.calls_per_step; ++c) {
        const uint32_t bank = c & 1u;
        const uint16_t sob_id = cfg.sync.sob_rx[bank];

        auto& db_vec = out_plan.per_call_doorbell_qman[c];
        db_vec.reserve(out_plan.endpoints.size() * 2u * sizeof(ge::QmanPacketMsgLong));

        for (size_t ei = 0u; ei < out_plan.endpoints.size(); ++ei) {
            const auto& ep = out_plan.endpoints[ei];
            const uint32_t next_pi = (sim_wqe_pi[ei] + 1u) & (ep.wq_depth - 1u);
            sim_wqe_pi[ei] = next_pi;

            DoorbellDwords dw{};
            if (!encode_doorbell_dwords(next_pi, ep.qp_num, ep.hw_nic, ep.wq_depth, dw, &build_err)) {
                return set_plan_fail(out_plan, InChainFallbackReason::kPlanBuildFailed, build_err);
            }

            const auto pair = encode_doorbell_msg_long_pair(
                ep.db_fifo_lbw_addr, dw, /*eng_barrier_before=*/(ei == 0u));

            DoorbellPatchSite site{};
            site.call_idx         = c;
            site.endpoint_idx     = static_cast<uint32_t>(ei);
            site.call_byte_offset = static_cast<uint32_t>(db_vec.size());
            site.step_byte_offset = static_cast<uint32_t>(out_plan.step_qman_stream.size());
            site.hw_nic           = ep.hw_nic;
            site.qp_num           = ep.qp_num;
            site.wq_depth         = ep.wq_depth;
            site.remote_module    = ep.remote_module;
            site.db_fifo_lbw_addr = ep.db_fifo_lbw_addr;
            site.db_fifo_lbu_addr = ep.db_fifo_lbu_addr;
            out_plan.patch_sites.push_back(site);

            append_raw_bytes(db_vec, pair.data(), sizeof(pair));
            append_raw_bytes(out_plan.step_qman_stream, pair.data(), sizeof(pair));
        }

        // Compute SOB wait target and reset trigger for this call.
        uint16_t target_val = 0u;
        bool reset_after = false;
        if (cfg.sob_reset_policy == SobResetPolicy::kCausalPerCall) {
            target_val  = static_cast<uint16_t>(signals_per_call);
            reset_after = true;
        } else {
            bank_accum[bank] = static_cast<uint16_t>(bank_accum[bank] + signals_per_call);
            target_val       = bank_accum[bank];
            reset_after      = (c == last_call_for_bank[bank]);
            if (reset_after) {
                bank_accum[bank] = 0u;
            }
        }

        auto& wait_vec = out_plan.per_call_wait_qman[c];
        if (!append_sob_monitor_wait_qman(wait_vec, cfg.sync.sm_dcore, cfg.sync.mon_id,
                                          sob_id, target_val, cfg.sync.fence_id,
                                          /*eng_barrier_before=*/false, &build_err)) {
            return set_plan_fail(out_plan, InChainFallbackReason::kSobOverflowOrMonotonicity, build_err);
        }
        append_raw_bytes(out_plan.step_qman_stream, wait_vec.data(), wait_vec.size());

        // Causal SOB reset emitted strictly AFTER deterministic TPC reduction completes.
        if (reset_after) {
            auto& rst_vec = out_plan.per_call_reset_qman[c];
            if (!append_sob_write_qman(rst_vec, cfg.sync.sm_dcore, sob_id, /*reset=*/0u,
                                       /*eng_barrier_before=*/true, /*msg_barrier=*/true,
                                       &build_err)) {
                return set_plan_fail(out_plan, InChainFallbackReason::kPlanBuildFailed, build_err);
            }
            append_raw_bytes(out_plan.step_qman_stream, rst_vec.data(), rst_vec.size());
        }

        // Deterministic canonical rank-order reduction binding (0, 1, ..., W-1; zero self-copy!).
        DeterministicReductionBinding bind{};
        bind.call_idx               = c;
        bind.bank                   = bank;
        bind.world_size             = cfg.world_size;
        bind.self_rank              = cfg.self_rank;
        bind.payload_bytes          = cfg.payload_bytes;
        bind.wait_sob_id            = sob_id;
        bind.wait_sob_target        = target_val;
        bind.reset_sob_after_reduce = reset_after;
        for (uint32_t r = 0u; r < cfg.world_size; ++r) {
            bind.canonical_rank_order[r] = static_cast<uint8_t>(r);
            bind.canonical_slot_va[r] =
                (r == cfg.self_rank) ? cfg.local_src_va : cfg.local_rx_scratch_va[bank][r];
        }
        out_plan.reduction_bindings.push_back(bind);
    }

    return true;
}

// ============================================================================
// Multi-Step Runtime Counter & Patch State
// ============================================================================

bool InChainStepCounterState::init(const InChainAllReduceStepPlan& plan, std::string* err_msg) {
    initialized_               = false;
    calls_per_step_            = 0u;
    expected_signals_per_call_ = 0u;
    global_call_index_         = 0ULL;
    last_armed_target_[0]      = 0u;
    last_armed_target_[1]      = 0u;
    endpoints_.clear();
    summary_                   = StepHygieneSummary{};

    if (!plan.valid || plan.endpoints.empty() || plan.calls_per_step == 0u ||
        plan.reduction_bindings.size() != plan.calls_per_step) {
        if (err_msg) *err_msg = "InChainStepCounterState::init: invalid step plan";
        return false;
    }

    calls_per_step_            = plan.calls_per_step;
    expected_signals_per_call_ = plan.expected_signals_per_call;
    sob_reset_policy_          = plan.sob_reset_policy;
    endpoints_.resize(plan.endpoints.size());
    for (size_t i = 0u; i < plan.endpoints.size(); ++i) {
        const auto& ep = plan.endpoints[i];
        endpoints_[i].wqe_pi           = ep.initial_wqe_pi;
        endpoints_[i].fifo_pi          = ep.initial_fifo_pi;
        endpoints_[i].fifo_ci          = ep.initial_fifo_ci;
        endpoints_[i].fifo_max_entries = ep.fifo_max_entries;
        endpoints_[i].wq_depth         = ep.wq_depth;
        endpoints_[i].total_doorbells  = 0ULL;
    }
    initialized_ = true;
    return true;
}

bool InChainStepCounterState::update_endpoint_fifo_ci(size_t endpoint_idx,
                                                      uint32_t observed_ci) noexcept {
    if (!initialized_ || endpoint_idx >= endpoints_.size()) {
        return false;
    }
    endpoints_[endpoint_idx].fifo_ci = observed_ci & (endpoints_[endpoint_idx].fifo_max_entries - 1u);
    return true;
}

InChainStepCounterState::Snapshot InChainStepCounterState::save_snapshot() const {
    Snapshot s{};
    if (!initialized_) return s;
    s.valid                = true;
    s.global_call_index    = global_call_index_;
    s.last_armed_target[0] = last_armed_target_[0];
    s.last_armed_target[1] = last_armed_target_[1];
    s.endpoints            = endpoints_;
    s.summary              = summary_;
    return s;
}

bool InChainStepCounterState::restore_snapshot(const Snapshot& snap) {
    if (!initialized_ || !snap.valid || snap.endpoints.size() != endpoints_.size()) {
        return false;
    }
    global_call_index_    = snap.global_call_index;
    last_armed_target_[0] = snap.last_armed_target[0];
    last_armed_target_[1] = snap.last_armed_target[1];
    endpoints_            = snap.endpoints;
    summary_              = snap.summary;
    return true;
}

bool InChainStepCounterState::prepare_and_patch_step(InChainAllReduceStepPlan& plan,
                                                     bool simulate_causal_drain,
                                                     InChainFallbackReason* out_reason,
                                                     std::string* err_msg) {
    auto fail = [&](InChainFallbackReason r, const std::string& m) {
        if (out_reason) *out_reason = r;
        if (err_msg) *err_msg = m;
        return false;
    };

    if (!initialized_ || !plan.valid || plan.endpoints.size() != endpoints_.size() ||
        plan.calls_per_step != calls_per_step_ ||
        plan.patch_sites.size() != static_cast<size_t>(calls_per_step_) * endpoints_.size() ||
        plan.reduction_bindings.size() != calls_per_step_) {
        return fail(InChainFallbackReason::kPlanBuildFailed,
                    "Step counter state uninitialized or mismatched with plan");
    }

    // Work on shadow copies first for strong fail-closed transactionality.
    std::vector<EndpointCounterState> next_eps = endpoints_;
    uint16_t next_sob[kNumPingPongBanks] = {
        summary_.current_sob_value[0], summary_.current_sob_value[1]
    };
    uint16_t next_last_target[kNumPingPongBanks] = {
        last_armed_target_[0], last_armed_target_[1]
    };
    uint16_t step_peak_sob  = summary_.peak_sob_value;
    uint32_t step_peak_fifo = summary_.peak_fifo_occupancy;
    uint64_t step_resets    = 0ULL;

    // Pre-validate every patch site offset and simulate step counters / SOB hygiene.
    std::vector<uint32_t> patched_dw0(plan.patch_sites.size(), 0u);
    const size_t n_eps = endpoints_.size();

    for (uint32_t c = 0u; c < calls_per_step_; ++c) {
        const auto& bind = plan.reduction_bindings[c];
        const uint32_t bank = bind.bank;
        if (bank >= kNumPingPongBanks) {
            return fail(InChainFallbackReason::kInvalidSobMapping, "Invalid bank index in binding");
        }

        for (size_t ei = 0u; ei < n_eps; ++ei) {
            const size_t ps_idx = static_cast<size_t>(c) * n_eps + ei;
            const auto& site = plan.patch_sites[ps_idx];
            if (site.call_idx != c || site.endpoint_idx != ei) {
                return fail(InChainFallbackReason::kPlanBuildFailed,
                            "Patch site table ordering mismatch");
            }
            if ((site.step_byte_offset & 3u) != 0u ||
                static_cast<size_t>(site.step_byte_offset) + sizeof(ge::QmanPacketMsgLong) >
                    plan.step_qman_stream.size() ||
                (site.call_byte_offset & 3u) != 0u ||
                static_cast<size_t>(site.call_byte_offset) + sizeof(ge::QmanPacketMsgLong) >
                    plan.per_call_doorbell_qman[c].size()) {
                return fail(InChainFallbackReason::kPlanBuildFailed,
                            "Patch site byte offset out of bounds or unaligned");
            }

            auto& ep_st = next_eps[ei];
            const uint32_t fifo_bytes = ep_st.fifo_max_entries * kG2NicDbEntryBytes;
            uint32_t max_ent = 0u, free_c = 0u;
            if (!validate_db_fifo_credits(fifo_bytes, ep_st.fifo_pi, ep_st.fifo_ci,
                                          /*needed_entries=*/1u, max_ent, free_c)) {
                return fail(InChainFallbackReason::kFifoCreditExhausted,
                            "DB FIFO credits exhausted during step patching on endpoint " +
                                std::to_string(ei));
            }

            ep_st.wqe_pi = (ep_st.wqe_pi + 1u) & (ep_st.wq_depth - 1u);
            ep_st.fifo_pi = (ep_st.fifo_pi + 1u) & (ep_st.fifo_max_entries - 1u);
            ++ep_st.total_doorbells;

            const uint32_t occ =
                (ep_st.fifo_max_entries + ep_st.fifo_pi - ep_st.fifo_ci) &
                (ep_st.fifo_max_entries - 1u);
            step_peak_fifo = std::max(step_peak_fifo, occ);
            patched_dw0[ps_idx] = ep_st.wqe_pi & kG2MaxWqePi;
        }

        // Verify SOB monotonicity & 15-bit ceiling for this call.
        const uint32_t next_sob32 =
            static_cast<uint32_t>(next_sob[bank]) + expected_signals_per_call_;
        if (next_sob32 > static_cast<uint32_t>(kG2SafeMaxSobValue)) {
            summary_.any_sob_overflow = true;
            return fail(InChainFallbackReason::kSobOverflowOrMonotonicity,
                        "SOB overflow detected: value " + std::to_string(next_sob32) +
                            " > safe max " + std::to_string(kG2SafeMaxSobValue));
        }
        if (bind.wait_sob_target != static_cast<uint16_t>(next_sob32) ||
            bind.wait_sob_target <= next_last_target[bank]) {
            summary_.any_monotonicity_violation = true;
            return fail(InChainFallbackReason::kSobOverflowOrMonotonicity,
                        "SOB target monotonicity or count mismatch at call " + std::to_string(c));
        }

        next_sob[bank]         = static_cast<uint16_t>(next_sob32);
        next_last_target[bank] = bind.wait_sob_target;
        step_peak_sob          = std::max(step_peak_sob, next_sob[bank]);

        // Causal drain after SOB_RX completion: NIC doorbells for call c completed, and any
        // causal SOB reset zeroes bank SOB cleanly before bank reuse!
        if (simulate_causal_drain) {
            for (size_t ei = 0u; ei < n_eps; ++ei) {
                auto& ep_st = next_eps[ei];
                ep_st.fifo_ci = (ep_st.fifo_ci + 1u) & (ep_st.fifo_max_entries - 1u);
            }
        }
        if (bind.reset_sob_after_reduce) {
            next_sob[bank]         = 0u;
            next_last_target[bank] = 0u;
            ++step_resets;
        }
    }

    // Commit patched `dw0` immediates in-place in BOTH flat and per-call QMAN buffers.
    for (size_t i = 0u; i < plan.patch_sites.size(); ++i) {
        const auto& site = plan.patch_sites[i];
        write_u32_le(plan.step_qman_stream.data() + site.step_byte_offset, patched_dw0[i]);
        write_u32_le(plan.per_call_doorbell_qman[site.call_idx].data() + site.call_byte_offset,
                     patched_dw0[i]);
    }

    endpoints_                     = std::move(next_eps);
    last_armed_target_[0]          = next_last_target[0];
    last_armed_target_[1]          = next_last_target[1];
    global_call_index_            += calls_per_step_;
    summary_.steps_completed      += 1ULL;
    summary_.total_ar_calls       += calls_per_step_;
    summary_.total_doorbells_patched += static_cast<uint64_t>(plan.patch_sites.size());
    summary_.total_sob_resets     += step_resets;
    summary_.peak_sob_value        = step_peak_sob;
    summary_.current_sob_value[0]  = next_sob[0];
    summary_.current_sob_value[1]  = next_sob[1];
    summary_.peak_fifo_occupancy   = step_peak_fifo;

    if (out_reason) *out_reason = InChainFallbackReason::kNone;
    return true;
}

// ============================================================================
// Packet Stream Structural Verifier & Deterministic FP32 RNE BF16 Reference
// ============================================================================

bool verify_inchain_doorbell_packets(const InChainAllReduceStepPlan& plan, std::string* err_msg) {
    auto fail = [&](const std::string& m) {
        if (err_msg) *err_msg = m;
        return false;
    };
    if (!plan.valid) {
        return fail("verify_inchain_doorbell_packets: plan is invalid");
    }
    if (plan.step_qman_stream.empty() || (plan.step_qman_stream.size() & 7u) != 0u) {
        return fail("verify_inchain_doorbell_packets: step_qman_stream empty or not 8B-aligned");
    }

    const size_t pair_bytes = 2u * sizeof(ge::QmanPacketMsgLong);
    for (size_t i = 0u; i < plan.patch_sites.size(); ++i) {
        const auto& site = plan.patch_sites[i];
        if ((site.step_byte_offset & 7u) != 0u ||
            static_cast<size_t>(site.step_byte_offset) + pair_bytes >
                plan.step_qman_stream.size()) {
            return fail("Patch site step_byte_offset unaligned or OOB at index " + std::to_string(i));
        }
        if (site.call_idx >= plan.per_call_doorbell_qman.size() ||
            (site.call_byte_offset & 7u) != 0u ||
            static_cast<size_t>(site.call_byte_offset) + pair_bytes >
                plan.per_call_doorbell_qman[site.call_idx].size()) {
            return fail("Patch site call_byte_offset unaligned or OOB at index " + std::to_string(i));
        }
        if (!validate_db_fifo_lbw_range(site.db_fifo_lbw_addr)) {
            return fail("Patch site LBW address outside validated NIC UMR window");
        }

        // Verify flat step stream and per-call stream match byte-for-byte.
        const uint8_t* flat_ptr = plan.step_qman_stream.data() + site.step_byte_offset;
        const uint8_t* call_ptr =
            plan.per_call_doorbell_qman[site.call_idx].data() + site.call_byte_offset;
        if (std::memcmp(flat_ptr, call_ptr, pair_bytes) != 0) {
            return fail("Flat and per-call doorbell MSG_LONG bytes diverged at site " +
                        std::to_string(i));
        }

        ge::QmanPacketMsgLong p0{}, p1{};
        std::memcpy(&p0, flat_ptr, sizeof(p0));
        std::memcpy(&p1, flat_ptr + sizeof(p0), sizeof(p1));

        // Check strict hardware MSG_LONG fields.
        if (p0.opcode != ge::kQmanMsgLong || p1.opcode != ge::kQmanMsgLong) {
            return fail("Doorbell packet opcode is not QmanPacketMsgLong");
        }
        if (p0.weakly_ordered != 0u || p1.weakly_ordered != 0u ||
            p0.no_snoop != 0u || p1.no_snoop != 0u ||
            p0.op != 0u || p1.op != 0u ||
            p0.msg_barrier != 1u || p1.msg_barrier != 1u ||
            p0.swtc != 0u || p1.swtc != 0u) {
            return fail("Doorbell MSG_LONG ordering/barrier/swtc flags violated");
        }
        const uint32_t expect_eb0 = (site.endpoint_idx == 0u) ? 1u : 0u;
        if (p0.eng_barrier != expect_eb0 || p1.eng_barrier != 0u) {
            return fail("Doorbell MSG_LONG eng_barrier placement mismatch");
        }
        if (p0.addr != site.db_fifo_lbw_addr || p1.addr != site.db_fifo_lbw_addr + 4ULL) {
            return fail("Doorbell MSG_LONG target address mismatch (+0 / +4)");
        }
        // Verify dw0 (`[21:0] wqe_pi`, `[31:22] == 0`, `< wq_depth`) & dw1 (`qpn | (hw_nic << 24)`).
        if ((p0.value & ~kG2MaxWqePi) != 0u || p0.value >= site.wq_depth) {
            return fail("Doorbell dw0 wqe_pi reserved bits set or >= wq_depth");
        }
        const uint32_t expect_dw1 = (site.qp_num & kG2MaxQpNum) | ((site.hw_nic & 0xFFu) << 24);
        if (p1.value != expect_dw1) {
            return fail("Doorbell dw1 (qpn, hw_nic) encoding mismatch");
        }

        // Cross-check raw LE dword at +0 equals `p0.value`.
        if (read_u32_le(flat_ptr) != p0.value) {
            return fail("Doorbell dw0 little-endian layout mismatch");
        }
    }
    return true;
}

void reduce_bf16_canonical_fp32_rne(const uint16_t* const* rank_slots,
                                    uint32_t world_size,
                                    size_t numel,
                                    uint16_t* out_bf16) noexcept {
    if (rank_slots == nullptr || out_bf16 == nullptr || world_size == 0u || numel == 0u) {
        return;
    }
    for (size_t i = 0u; i < numel; ++i) {
        float acc = bf16_to_fp32(rank_slots[0][i]);
        for (uint32_t r = 1u; r < world_size; ++r) {
            acc += bf16_to_fp32(rank_slots[r][i]);
        }
        out_bf16[i] = fp32_to_bf16_rne(acc);
    }
}

bool build_inchain_ep_alltoall_plan(const InChainEpAllToAllConfig& cfg,
                                    InChainEpAllToAllPlan& out_plan) {
    out_plan = InChainEpAllToAllPlan{};
    auto fail = [&](InChainFallbackReason reason, const std::string& msg) {
        out_plan = InChainEpAllToAllPlan{};
        out_plan.valid           = false;
        out_plan.fallback_reason = reason;
        out_plan.error_detail    = msg;
        return false;
    };

    if (!cfg.enabled) {
        return fail(InChainFallbackReason::kLeverDisabled, "in-chain EP All-to-All disabled");
    }
    if (cfg.world_size != 2u && cfg.world_size != 4u && cfg.world_size != 8u) {
        return fail(InChainFallbackReason::kUnsupportedWorldSize,
                    "Unsupported EP world_size (must be 2, 4, or 8)");
    }
    if (cfg.self_rank >= cfg.world_size) {
        return fail(InChainFallbackReason::kUnsupportedWorldSize, "self_rank >= world_size");
    }
    const bool allow_cross = (cfg.world_size == 8u && cfg.allow_cross_node_ep8 && cfg.allow_node_b);
    if (cfg.world_size == 8u && !allow_cross) {
        return fail(InChainFallbackReason::kModuleDisallowed,
                    "EP8 in-chain RoCE requires allow_cross_node_ep8=true and allow_node_b=true");
    }
    if (cfg.moe_layers_per_step == 0u || (cfg.moe_layers_per_step & 1u) != 0u) {
        return fail(InChainFallbackReason::kInvalidPayloadSpec,
                    "moe_layers_per_step must be positive and even for ping-pong bank parity");
    }
    if (cfg.dispatch_slot_bytes == 0u || cfg.combine_slot_bytes == 0u ||
        (cfg.combine_slot_bytes & 1u) != 0u) {
        return fail(InChainFallbackReason::kInvalidPayloadSpec,
                    "Invalid EP dispatch_slot_bytes or combine_slot_bytes");
    }

    // Validate disjointness of the 4 EP SOBs against each other and reserved compute SOBs.
    if (cfg.sm_dcore > kG2MaxDcoreIndex || cfg.mon_id > kG2MaxMonId ||
        !validate_engine_fence_lbw_addr(cfg.engine_fence_rdata_addr)) {
        return fail(InChainFallbackReason::kInvalidSobMapping, "Invalid EP SM dcore/mon/fence address");
    }
    const std::array<uint16_t, 4> ep_sobs = {
        cfg.sob_dispatch[0], cfg.sob_dispatch[1], cfg.sob_combine[0], cfg.sob_combine[1]
    };
    for (size_t i = 0u; i < ep_sobs.size(); ++i) {
        if (ep_sobs[i] > kG2MaxSobId) {
            return fail(InChainFallbackReason::kInvalidSobMapping, "EP SOB out of range");
        }
        for (size_t j = i + 1u; j < ep_sobs.size(); ++j) {
            if (ep_sobs[i] == ep_sobs[j]) {
                return fail(InChainFallbackReason::kInvalidSobMapping, "Duplicate EP SOB id");
            }
        }
        for (uint16_t res : cfg.reserved_compute_sobs) {
            if (ep_sobs[i] == res) {
                return fail(InChainFallbackReason::kInvalidSobMapping, "EP SOB collides with compute SOB");
            }
        }
    }

    const uint32_t disp_links = (cfg.links_per_peer_override != 0u)
                                    ? std::min(cfg.links_per_peer_override, kG2LinksPerPeer)
                                    : select_adaptive_links_per_peer(cfg.dispatch_slot_bytes);
    const uint32_t comb_links = (cfg.links_per_peer_override != 0u)
                                    ? std::min(cfg.links_per_peer_override, kG2LinksPerPeer)
                                    : select_adaptive_links_per_peer(cfg.combine_slot_bytes);
    const uint32_t num_peers = cfg.world_size - 1u;
    const uint32_t disp_sigs = num_peers * disp_links;
    const uint32_t comb_sigs = num_peers * comb_links;
    if (disp_sigs == 0u || disp_sigs > kG2DbFifoValidatedWaveCap ||
        comb_sigs == 0u || comb_sigs > kG2DbFifoValidatedWaveCap) {
        return fail(InChainFallbackReason::kFifoCreditExhausted, "EP wave doorbells exceed validated cap");
    }

    auto validate_phase_eps = [&](const std::vector<InChainPeerLinkEndpoint>& in_eps,
                                  uint32_t links,
                                  uint32_t slot_bytes,
                                  const uint64_t src_vas[kMaxSupportedWorldSize],
                                  std::vector<VerifiedEndpointMeta>& out_eps) -> bool {
        if (in_eps.size() != static_cast<size_t>(num_peers) * links) {
            return fail(InChainFallbackReason::kInvalidQpHandle,
                        "EP phase endpoint count mismatch with (world_size - 1) * links");
        }
        const RdmaStripedPlan stripe = compute_rdma_striped_plan(slot_bytes, links);
        if (stripe.used_links != links) {
            return fail(InChainFallbackReason::kInvalidPayloadSpec, "EP slot_bytes too small to stripe");
        }
        std::array<std::array<bool, kG2LinksPerPeer>, kMaxSupportedWorldSize> seen{};
        uint32_t seen_nic_mask = 0u;
        out_eps.clear();
        out_eps.reserve(in_eps.size());
        for (const auto& ep : in_eps) {
            if (ep.peer_rank >= cfg.world_size || ep.peer_rank == cfg.self_rank ||
                ep.link_idx >= links || seen[ep.peer_rank][ep.link_idx]) {
                return fail(InChainFallbackReason::kInvalidQpHandle, "Duplicate or out-of-range EP peer/link");
            }
            seen[ep.peer_rank][ep.link_idx] = true;
            if (ep.qp_handle == 0ULL || ep.qp_num == 0u || ep.qp_num > kG2MaxQpNum ||
                !is_power_of_two_u32(ep.wq_depth) || ep.wq_depth < 4u ||
                ep.initial_wqe_pi >= ep.wq_depth || (ep.initial_wqe_pi & 1u) != 0u) {
                return fail(InChainFallbackReason::kInvalidQpHandle, "Invalid EP QP handle/ring");
            }
            if (src_vas[ep.peer_rank] == 0ULL ||
                ep.peer_rx_scratch_va[0] == 0ULL || ep.peer_rx_scratch_va[1] == 0ULL ||
                !validate_remote_sob_lbw27(ep.peer_sob_rx_lbw27[0]) ||
                !validate_remote_sob_lbw27(ep.peer_sob_rx_lbw27[1])) {
                return fail(InChainFallbackReason::kInvalidPayloadSpec, "Invalid EP HBM VA or remote SOB LBW27");
            }
            uint64_t lbw64 = 0ULL;
            uint32_t lbu32 = 0u;
            uint8_t remote_mod = 0xFFu;
            InChainFallbackReason rsn = InChainFallbackReason::kNone;
            std::string err;
            if (!derive_and_validate_db_fifo_lbw(cfg.local_module, ep.hw_nic, ep.usr_fifo_num,
                                                 ep.regs_offset, cfg.allowed_peer_mask,
                                                 cfg.allow_node_b, ep.explicit_db_fifo_lbw,
                                                 lbw64, lbu32, remote_mod, &rsn, &err, allow_cross)) {
                return fail(rsn, err);
            }
            if ((seen_nic_mask & (1u << ep.hw_nic)) != 0u) {
                return fail(InChainFallbackReason::kInvalidDbFifoAddr, "Duplicate hw_nic in EP phase");
            }
            seen_nic_mask |= (1u << ep.hw_nic);
            uint32_t max_ent = 0u, free_cred = 0u;
            if (!validate_db_fifo_credits(ep.fifo_size_bytes, ep.fifo_pi, ep.fifo_ci, 1u, max_ent, free_cred)) {
                return fail(InChainFallbackReason::kFifoCreditExhausted, "EP DB FIFO credit check failed");
            }
            const uint32_t off = stripe.stripes[ep.link_idx].offset_bytes;
            const uint32_t len = stripe.stripes[ep.link_idx].length_bytes;
            if (ep.swq_ring != nullptr) {
                const uint32_t dummy_tx[kNumPingPongBanks] = {0u, 0u};
                if (!prestage_pingpong_ksob_wqe_ring(ep.swq_ring, ep.rwq_ring, ep.wq_depth,
                                                     src_vas[ep.peer_rank], off, len,
                                                     ep.peer_rx_scratch_va, ep.peer_sob_rx_lbw27,
                                                     dummy_tx, false, &err)) {
                    return fail(InChainFallbackReason::kPlanBuildFailed, err);
                }
            }
            VerifiedEndpointMeta vm{};
            vm.peer_rank        = ep.peer_rank;
            vm.remote_module    = remote_mod;
            vm.link_idx         = ep.link_idx;
            vm.hw_nic           = ep.hw_nic;
            vm.usr_fifo_num     = ep.usr_fifo_num;
            vm.regs_offset      = ep.regs_offset;
            vm.fifo_max_entries = max_ent;
            vm.qp_num           = ep.qp_num;
            vm.wq_depth         = ep.wq_depth;
            vm.initial_wqe_pi   = ep.initial_wqe_pi;
            vm.initial_fifo_pi  = ep.fifo_pi;
            vm.initial_fifo_ci  = ep.fifo_ci;
            vm.stripe_offset    = off;
            vm.stripe_bytes     = len;
            vm.db_fifo_lbw_addr = lbw64;
            vm.db_fifo_lbu_addr = lbu32;
            out_eps.push_back(vm);
        }
        return true;
    };

    if (!validate_phase_eps(cfg.dispatch_endpoints, disp_links, cfg.dispatch_slot_bytes,
                            cfg.local_dispatch_src_va, out_plan.dispatch_endpoints)) {
        return false;
    }
    if (!validate_phase_eps(cfg.combine_endpoints, comb_links, cfg.combine_slot_bytes,
                            cfg.local_combine_src_va, out_plan.combine_endpoints)) {
        return false;
    }

    // Initialize SM monitor + zero all 4 EP ping-pong SOBs.
    std::string berr;
    if (!append_monitor_init_qman(out_plan.init_monitor_qman_stream, cfg.sm_dcore, cfg.mon_id,
                                  cfg.sob_dispatch[0], cfg.sob_dispatch[1],
                                  cfg.engine_fence_rdata_addr, &berr) ||
        !append_sob_write_qman(out_plan.init_monitor_qman_stream, cfg.sm_dcore, cfg.sob_combine[0], 0u, false, true, &berr) ||
        !append_sob_write_qman(out_plan.init_monitor_qman_stream, cfg.sm_dcore, cfg.sob_combine[1], 0u, false, true, &berr)) {
        return fail(InChainFallbackReason::kPlanBuildFailed, berr);
    }

    out_plan.valid                   = true;
    out_plan.fallback_reason         = InChainFallbackReason::kNone;
    out_plan.world_size              = cfg.world_size;
    out_plan.self_rank               = cfg.self_rank;
    out_plan.local_module            = cfg.local_module;
    out_plan.moe_layers_per_step     = cfg.moe_layers_per_step;
    out_plan.dispatch_links_per_peer = disp_links;
    out_plan.combine_links_per_peer  = comb_links;
    out_plan.dispatch_signals        = disp_sigs;
    out_plan.combine_signals         = comb_sigs;
    out_plan.dispatch_slot_bytes     = cfg.dispatch_slot_bytes;
    out_plan.combine_slot_bytes      = cfg.combine_slot_bytes;

    const uint32_t L = cfg.moe_layers_per_step;
    out_plan.per_layer_dispatch_db_qman.resize(L);
    out_plan.per_layer_dispatch_wait_qman.resize(L);
    out_plan.per_layer_dispatch_reset_qman.resize(L);
    out_plan.per_layer_combine_db_qman.resize(L);
    out_plan.per_layer_combine_wait_qman.resize(L);
    out_plan.per_layer_combine_reset_qman.resize(L);

    auto emit_phase = [&](uint32_t layer, uint32_t bank,
                          const std::vector<VerifiedEndpointMeta>& eps,
                          uint16_t sob_id, uint16_t target_sigs,
                          std::vector<uint8_t>& db_out,
                          std::vector<uint8_t>& wait_out,
                          std::vector<uint8_t>& rst_out) -> bool {
        (void)bank;
        for (size_t ei = 0u; ei < eps.size(); ++ei) {
            const auto& vm = eps[ei];
            const uint32_t wqe_pi = (vm.initial_wqe_pi + layer) & (vm.wq_depth - 1u);
            DoorbellDwords dw{};
            if (!encode_doorbell_dwords(wqe_pi, vm.qp_num, vm.hw_nic, vm.wq_depth, dw, &berr)) {
                return fail(InChainFallbackReason::kPlanBuildFailed, berr);
            }
            const auto pair = encode_doorbell_msg_long_pair(vm.db_fifo_lbw_addr, dw, ei == 0u);
            append_raw_bytes(db_out, pair.data(), sizeof(pair));
        }
        if (!append_sob_monitor_wait_qman(wait_out, cfg.sm_dcore, cfg.mon_id, sob_id,
                                          target_sigs, cfg.fence_id, false, &berr) ||
            !append_sob_write_qman(rst_out, cfg.sm_dcore, sob_id, 0u, true, true, &berr)) {
            return fail(InChainFallbackReason::kPlanBuildFailed, berr);
        }
        return true;
    };

    for (uint32_t l = 0u; l < L; ++l) {
        const uint32_t bank = l & 1u;
        if (!emit_phase(l, bank, out_plan.dispatch_endpoints, cfg.sob_dispatch[bank],
                        static_cast<uint16_t>(disp_sigs),
                        out_plan.per_layer_dispatch_db_qman[l],
                        out_plan.per_layer_dispatch_wait_qman[l],
                        out_plan.per_layer_dispatch_reset_qman[l])) {
            return false;
        }
        if (!emit_phase(l, bank, out_plan.combine_endpoints, cfg.sob_combine[bank],
                        static_cast<uint16_t>(comb_sigs),
                        out_plan.per_layer_combine_db_qman[l],
                        out_plan.per_layer_combine_wait_qman[l],
                        out_plan.per_layer_combine_reset_qman[l])) {
            return false;
        }
    }
    return true;
}

} // namespace banz::inchain_roce
