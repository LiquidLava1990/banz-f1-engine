// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Zero-FW Single-Chain RoCEv2 Doorbell via kSob + QMAN MSG_LONG
// In-Chain Signaling for Deterministic TP2/TP4 AllReduce (W20 Option B / W22 Item #3).
//
// Clean-room Apache-2.0 C++20 module implementing:
//   1. Pre-staged circular Gaudi 2 SQ/RQ WQE descriptors using hardware `G2NicCmplMode::kSob`
//      with plain RDMA WRITE (`reduction_cfg == 0`, zero unordered HW BF16 ADD collisions)
//      targeting disjoint ping-pong `rx_scratch[bank][src_rank]` buffers so deterministic
//      canonical FP32 RNE reduction order `(((r0 + r1) + r2) + r3)` is preserved bit-exact.
//   2. Strictly ordered 2x32-bit Gaudi 2 QMAN `MSG_LONG` doorbell packet encoding
//      (`weakly_ordered=0`, `msg_barrier=1`, `dw0` at `lbw+0`, `dw1` commit at `lbw+4`)
//      targeting `NIC<m>_UMR<p>_<u>_UNSECURE_DOORBELL`, plus optional `SchedCmdLbwWrite` LBU.
//   3. Hardware Sync Manager (`SM_MON`) monitor setup, `MON_ARM`, QMAN `FENCE` (ID 3),
//      and causal ping-pong `SOB_RX[0/1]` reset sequences for single-chain `PreparedChain`
//      execution (eliminating 90 host `synStreamSynchronize` + `ibv_post_send` round-trips).
//   4. Lightweight per-step `wqe_pi` patching & multi-step counter hygiene tracking across
//      10,000+ steps with strict 15-bit SOB monotonicity/overflow guards and DB FIFO credit
//      guards (`kG2DbFifoExtraGuard = 1`, wave cap <= 61).
//
// Safety & Fail-Closed Contract:
//   - Explicit opt-in lever `roce_inchain_doorbell=off` by default (`BANZ_ROCE_INCHAIN_DOORBELL=0`).
//   - Never touches `network_edma_0`, `NIC_QM`, or custom ARC firmware.
//   - Hard Node A / Node B isolation (Node B requires explicit `allow_node_b = true`; zero
//     scale-out NICs `8, 22, 23`; zero cross-node links).
//   - Any missing/invalid QP handle, DB_FIFO LBW address, device SOB mapping, unsupported TP
//     world size (only TP2 and TP4 supported), or disabled lever fails closed with an explicit
//     `InChainFallbackReason` so the caller cleanly falls back to host-posted Direct RoCEv2.

#pragma once

#include "banz/direct_roce_nic.hpp"
#include "banz/scal_packets.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::inchain_roce {

// ============================================================================
// Constants & Hardware Register Map (Gaudi 2 MIT specs / W13-W20 silicon)
// ============================================================================

inline constexpr bool        kDefaultLeverEnabled         = false;
inline constexpr const char* kLeverName                   = "roce_inchain_doorbell";
inline constexpr const char* kLeverEnvVar                 = "BANZ_ROCE_INCHAIN_DOORBELL";

inline constexpr uint32_t kGlm53DefaultArCallsPerStep     = 90u;   // 45 layers x 2 ARs/layer
inline constexpr uint32_t kNumPingPongBanks               = 2u;
inline constexpr uint32_t kMaxSupportedWorldSize          = 8u;    // TP2, TP4, and TP8
inline constexpr uint32_t kAdaptive3LinkMinBytes          = 65536u;// <= 32 KiB -> 1L, >= 64 KiB -> 3L
inline constexpr uint32_t kStripeAlignBytes               = kG2RdmaStripeAlignBytes; // 128 B

// Gaudi 2 CFG_BASE / LBU / NIC UMR Doorbell LBW map (gaudi2_blocks.h:53957).
inline constexpr uint64_t kG2CfgBase                      = 0x1000007FF8000000ULL;
inline constexpr uint32_t kG2LbuWindowBase                = 0xF8000000u;
inline constexpr uint64_t kG2LbuWindowSize                = 0x08000000ULL; // 128 MiB
inline constexpr uint64_t kG2Nic0Umr0Doorbell0Base        = 0x1000007FFD400000ULL;
inline constexpr uint64_t kG2NicMacroCfgStride            = 0x00080000ULL; // 512 KiB (12 macros)
inline constexpr uint64_t kG2NicPortCfgStride             = 0x00020000ULL; // 128 KiB (2 ports/macro)
inline constexpr uint64_t kG2NicUmrPageStride             = 0x00001000ULL; // 4 KiB/UMR pair
// Exclusive upper bound of NIC11 port 1 UMR14 page (0x1000007FFD9A0000 + 15*0x1000).
inline constexpr uint64_t kG2NicUmrWindowEnd              = 0x1000007FFD9AF000ULL;
inline constexpr uint32_t kG2NicUmrMaxPages               = 15u;           // UMR*_0..14
inline constexpr uint32_t kG2NicMaxUsrFifos               = 30u;           // 15 pairs x 2 DBs
inline constexpr uint32_t kG2NicDoorbell0SubOffset        = 0x00u;
inline constexpr uint32_t kG2NicDoorbell1SubOffset        = 0x80u;
inline constexpr uint32_t kG2NicDbEntryBytes              = 8u;
inline constexpr uint32_t kG2DbFifoValidatedExtraGuard    = kG2DbFifoExtraGuard; // 1
inline constexpr uint32_t kG2DbFifoValidatedWaveCap       = 61u;
inline constexpr uint32_t kG2MaxWqePi                     = (1u << 22) - 1u;
inline constexpr uint32_t kG2MaxQpNum                     = (1u << 24) - 1u;

// Gaudi 2 Sync Manager (SOB + Monitor) and QMAN CP_FENCE3 register map.
inline constexpr uint64_t kG2Dcore0SmObjsBase             = 0x1000007FFC100000ULL;
inline constexpr uint64_t kG2DcoreStride                  = 0x0000000000200000ULL;
inline constexpr uint64_t kG2SmMonPayAddrLOff             = 0x08000ULL;
inline constexpr uint64_t kG2SmMonPayAddrHOff             = 0x0A000ULL;
inline constexpr uint64_t kG2SmMonPayDataOff              = 0x0C000ULL;
inline constexpr uint64_t kG2SmMonArmOff                  = 0x0E000ULL;
inline constexpr uint64_t kG2SmMonConfigOff               = 0x10000ULL;
inline constexpr uint64_t kG2Dcore0Tpc0QmBase             = 0x1000007FFC00A000ULL;
inline constexpr uint64_t kG2TpcQmStride                  = 0x0000000000010000ULL;
inline constexpr uint64_t kG2QmCpFence3Rdata4             = 0x02DCULL;
inline constexpr uint8_t  kG2ChainQmanFenceId             = 3u;
inline constexpr uint32_t kG2MaxDcoreIndex                = 3u;
inline constexpr uint16_t kG2MaxSobId                     = 8191u;
inline constexpr uint16_t kG2MaxMonId                     = 2047u;
inline constexpr uint16_t kG2HwMaxSobValue                = 32767u; // 15-bit HW SOB counter max
inline constexpr uint16_t kG2SafeMaxSobValue              = 28000u; // Safe headroom below 32767
inline constexpr uint32_t kG2Sob27Mask                    = 0x07FFFFFFu;
inline constexpr uint32_t kG2SobBankGroupShift            = 11u;    // 2048 SOBs per monitor group

// Node A / Node B / 8-card TP8 module masks.
inline constexpr uint8_t  kNodeBModuleMask                = 0x0Fu;  // modules 0..3
inline constexpr uint8_t  kNodeAModuleMask                = 0xF0u;  // modules 4..7
inline constexpr uint8_t  kAllNodesModuleMask             = 0xFFu;  // modules 0..7 (explicit TP8/EP8 opt-in)

static_assert(sizeof(G2NicUserDb) == kG2NicDbEntryBytes,
              "G2NicUserDb must be exactly 8 bytes");
static_assert(sizeof(ge::QmanPacketMsgLong) == 16u,
              "QmanPacketMsgLong must be exactly 16 bytes");
static_assert(sizeof(ge::QmanPacketFence) == 8u,
              "QmanPacketFence must be exactly 8 bytes");
static_assert(kG2Nic0Umr0Doorbell0Base + 11ULL * kG2NicMacroCfgStride +
                  1ULL * kG2NicPortCfgStride == 0x1000007FFD9A0000ULL,
              "Gaudi 2 NIC11 UMR1_0 DOORBELL0 base mismatch");
static_assert((kG2Dcore0SmObjsBase & kG2Sob27Mask) == 0x04100000u,
              "DCORE0 SM SOB 27-bit LBW offset mismatch");

// ============================================================================
// Fail-Closed Fallback Classification & Policies
// ============================================================================

enum class InChainFallbackReason : uint8_t {
    kNone                      = 0u, // Active; safe to execute in-chain doorbell path
    kLeverDisabled             = 1u, // roce_inchain_doorbell=off (default)
    kUnsupportedWorldSize      = 2u, // Only TP2 and TP4 are supported
    kModuleDisallowed          = 3u, // Invalid module, Node B without opt-in, or cross-node link
    kInvalidDbFifoAddr         = 4u, // LBW out of UMR BAR window, unaligned, or scale-out NIC
    kInvalidQpHandle           = 5u, // Zero QP handle/QPN or invalid WQE ring depth
    kInvalidSobMapping         = 6u, // Invalid SM dcore/SOB/monitor/fence or SOB collision
    kFifoCreditExhausted       = 7u, // DB FIFO invalid size, wave cap > 61, or credit shortage
    kSobOverflowOrMonotonicity = 8u, // Exceeds 15-bit safe SOB ceiling or non-monotonic target
    kInvalidPayloadSpec        = 9u, // Zero/odd BF16 payload, exceeds rx_slot_bytes, or zero VA
    kPlanBuildFailed           = 10u,
};

const char* fallback_reason_name(InChainFallbackReason reason) noexcept;

enum class SobResetPolicy : uint8_t {
    // Resets `SOB_RX[bank] = 0` immediately after each call's reduction (before next bank send).
    // Target is always `(world_size - 1) * links_per_peer` (<= 9 on TP4 3L); requires even
    // `calls_per_step` and even `initial_wqe_pi` so circular WQE slot parity (`slot & 1`) matches
    // receiver bank parity (`call_idx & 1`) across arbitrarily many steps.
    kCausalPerCall     = 0u,
    // Accumulates `SOB_RX[bank]` monotonically across calls within a step (`delta, 2*delta, ...`),
    // then emits causal bank reset `SOB_RX[bank] = 0` on each bank's final call in the step.
    // Requires even `calls_per_step` (e.g. 90 for GLM-5.3), even `initial_wqe_pi`, and peak target <= kG2SafeMaxSobValue.
    kMonotonicStepTail = 1u,
};

// ============================================================================
// Lever Parsing, Adaptive Link Selection & Address Validation Helpers
// ============================================================================

// Parses `roce_inchain_doorbell` lever string (`off/on/0/1/false/true/no/yes`, case-insensitive).
// Fails closed (returns false, sets `out_enabled = false`) on null or unrecognized input.
bool parse_roce_inchain_doorbell_lever(const char* value, bool& out_enabled) noexcept;

// Reads `BANZ_ROCE_INCHAIN_DOORBELL` environment variable (default `false`, fail-closed).
bool read_roce_inchain_doorbell_env(const char* env_override = nullptr) noexcept;

// W20 Option B adaptive link count: `1` link for `<= 32 KiB` (`B=1` 8 KiB saves `-10.36 us/AR`),
// `min(3, max_links)` links for `>= 64 KiB` (`DF2 q=8`, `C=8/12`, prefill).
uint32_t select_adaptive_links_per_peer(uint32_t payload_bytes,
                                        uint32_t max_links = kG2LinksPerPeer) noexcept;

// Adaptive link count with explicit single-link threshold: payloads strictly below
// `single_link_min_bytes` use 1 link/peer (when `single_link_min_bytes > 0`); payloads at or
// above the threshold use `clamp(max_links, 1, kG2LinksPerPeer)` links/peer.
constexpr uint32_t select_adaptive_links_per_peer(uint32_t payload_bytes,
                                                  uint32_t max_links,
                                                  uint32_t single_link_min_bytes) noexcept {
    const uint32_t capped = (max_links < 1u)
                                ? 1u
                                : ((max_links > kG2LinksPerPeer) ? kG2LinksPerPeer : max_links);
    if (single_link_min_bytes > 0u && payload_bytes < single_link_min_bytes) {
        return 1u;
    }
    return capped;
}

// Pure BAR/LBW window validation for a Gaudi 2 NIC UMR doorbell 64-bit address.
bool validate_db_fifo_lbw_range(uint64_t lbw_addr) noexcept;

// Derives and strictly validates `(lbw64, lbu32)` for a Gaudi 2 scale-up NIC user DB FIFO,
// enforcing HLS-2 module isolation, scale-out NIC rejection (`8, 22, 23`), sub-offset parity
// (`0x00` odd / `0x80` even), and optional exact match against `expected_lbw_addr`.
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
                                     InChainFallbackReason* out_reason = nullptr,
                                     std::string* err_msg = nullptr,
                                     bool allow_cross_node = false);

// Validates power-of-2 DB FIFO byte size (`>= 32 B`) and returns total entries & usable credits
// preserving 1 ring sentinel + `kG2DbFifoValidatedExtraGuard = 1` HW CI lag.
bool validate_db_fifo_credits(uint32_t fifo_size_bytes,
                              uint32_t fifo_pi,
                              uint32_t fifo_ci,
                              uint32_t needed_entries,
                              uint32_t& out_max_entries,
                              uint32_t& out_free_credits) noexcept;

// Inline hot-path DB FIFO credit check for pre-validated power-of-2 `max_entries >= 4`.
// Preserves the exact 1 ring sentinel + `kG2DbFifoValidatedExtraGuard = 1` HW CI lag guard
// and `<= kG2DbFifoValidatedWaveCap` bound with zero out-of-line call overhead.
constexpr bool has_db_fifo_credit_fast(uint32_t max_entries,
                                       uint32_t fifo_pi,
                                       uint32_t fifo_ci,
                                       uint32_t needed_entries = 1u) noexcept {
    constexpr uint32_t kGuard = 1u + kG2DbFifoValidatedExtraGuard;
    if (max_entries < 4u || (max_entries & (max_entries - 1u)) != 0u ||
        max_entries <= kGuard || needed_entries == 0u ||
        needed_entries > kG2DbFifoValidatedWaveCap) {
        return false;
    }
    const uint32_t mask  = max_entries - 1u;
    const uint32_t used  = (max_entries + (fifo_pi & mask) - (fifo_ci & mask)) & mask;
    const uint32_t avail = max_entries - used;
    return avail > kGuard && needed_entries <= (avail - kGuard);
}

struct SmMonitorRegAddrs {
    uint64_t pay_addrl = 0ULL;
    uint64_t pay_addrh = 0ULL;
    uint64_t pay_data  = 0ULL;
    uint64_t arm       = 0ULL;
    uint64_t config    = 0ULL;
};

// Computes 64-bit LBW, 27-bit NIC `kSob` LBW offset, and 32-bit LBU address for `(sm_dcore, sob_id)`.
bool compute_sm_sob_addrs(uint32_t sm_dcore,
                          uint16_t sob_id,
                          uint64_t& out_lbw64,
                          uint32_t& out_lbw27,
                          uint32_t& out_lbu32) noexcept;

// Computes 64-bit LBW register addresses for SM monitor `(sm_dcore, mon_id)`.
bool compute_sm_mon_addrs(uint32_t sm_dcore,
                          uint16_t mon_id,
                          SmMonitorRegAddrs& out) noexcept;

// Validates a 27-bit remote SOB LBW offset for `G2NicSqWqe::remote_sync_object` (`DCORE0..3` SM).
bool validate_remote_sob_lbw27(uint32_t remote_sob_lbw27) noexcept;

// Validates an engine `CP_FENCE3_RDATA_4` 64-bit LBW address (inside CFG_BASE, 4-byte aligned).
bool validate_engine_fence_lbw_addr(uint64_t fence_lbw_addr) noexcept;

// Helper computing default TPC `e` `CP_FENCE3_RDATA_4` LBW address on Gaudi 2 (`e` in `0..23`).
uint64_t gaudi2_tpc_fence3_rdata_lbw(uint32_t tpc_idx) noexcept;

// ============================================================================
// Low-Level QMAN Packet Encoders (Doorbell MSG_LONG + SM Monitor + SOB Reset)
// ============================================================================

struct DoorbellDwords {
    uint32_t dw0 = 0u; // [21:0] wqe_pi, [31:22] 0
    uint32_t dw1 = 0u; // [23:0] qpn,    [31:24] hw_nic
};

// Constructs a 32-byte plain RDMA WRITE `G2NicSqWqe` with `G2NicCmplMode::kSob` (`SOB_ADD +1`,
// `reduction_opcode == 0`) strictly in registers/stack so writing into WC/DMA WQE rings never
// triggers bitfield read-modify-write stalls. Bit-exact with `G2NicSqWqe::fill_linear_write`.
inline G2NicSqWqe make_ksob_linear_sq_wqe(uint32_t wqe_idx,
                                          uint64_t local_va,
                                          uint64_t remote_va,
                                          uint32_t bytes,
                                          uint32_t remote_sob_lbw27,
                                          bool ack_req = true) noexcept {
    G2NicSqWqe sq{};
    sq.opcode             = static_cast<uint64_t>(G2NicWqeOpcode::kLinear);
    sq.wqe_index          = static_cast<uint64_t>(wqe_idx & 0xFFu);
    sq.reduction_opcode   = 0ULL;
    sq.ackreq             = ack_req ? 1ULL : 0ULL;
    sq.size               = bytes;
    sq.local_address_lo   = static_cast<uint32_t>(local_va & 0xFFFFFFFFULL);
    sq.local_address_hi   = static_cast<uint32_t>(local_va >> 32u);
    sq.remote_address_lo  = static_cast<uint32_t>(remote_va & 0xFFFFFFFFULL);
    sq.remote_address_hi  = static_cast<uint32_t>(remote_va >> 32u);
    sq.tag                = (1u << 31u) | 1u; // SOB_ADD +1
    sq.remote_sync_object = remote_sob_lbw27 & kG2Sob27Mask;
    sq.completion_type    = static_cast<uint32_t>(G2NicCmplMode::kSob) & 0x3u;
    return sq;
}

// Constructs a 16-byte requester completion `G2NicRqWqe` (`kSob` when `tx_sync` is true, else
// `kNone`) strictly in registers/stack. Bit-exact with `G2NicRqWqe::fill_linear_cmpl`.
inline G2NicRqWqe make_ksob_linear_rq_wqe(uint32_t wqe_idx,
                                          uint32_t bytes,
                                          bool tx_sync,
                                          uint32_t local_sob_lbw27) noexcept {
    G2NicRqWqe rq{};
    rq.opcode    = static_cast<uint32_t>(G2NicWqeOpcode::kLinear);
    rq.wqe_index = wqe_idx & 0xFFu;
    rq.size      = bytes;
    if (tx_sync) {
        rq.completion_type       = static_cast<uint32_t>(G2NicCmplMode::kSob) & 0x3u;
        rq.local_sync_object     = local_sob_lbw27 & kG2Sob27Mask;
        rq.local_sync_object_val = 1u;
        rq.sob_command           = 1u; // SOB_ADD
    } else {
        rq.completion_type = static_cast<uint32_t>(G2NicCmplMode::kNone) & 0x3u;
    }
    return rq;
}

// Emits 4 pure sequential 64-bit stores (zero reads / zero RMWs) to copy a staged 32B SQ WQE
// into a potentially write-combining PCIe/DMA WQE ring slot.
inline void write_sq_wqe_burst(G2NicSqWqe* dst, const G2NicSqWqe& src) noexcept {
    static_assert(sizeof(G2NicSqWqe) == 32u, "G2NicSqWqe must be 32 bytes");
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        uint64_t qwords[4]{};
        std::memcpy(qwords, &src, sizeof(qwords));
        auto* out = reinterpret_cast<volatile uint64_t*>(dst);
        out[0] = qwords[0];
        out[1] = qwords[1];
        out[2] = qwords[2];
        out[3] = qwords[3];
    } else {
        std::memcpy(dst, &src, sizeof(src));
    }
}

// Emits 2 pure sequential 64-bit stores (zero reads / zero RMWs) to copy a staged 16B RQ WQE
// into a potentially write-combining PCIe/DMA WQE ring slot.
inline void write_rq_wqe_burst(G2NicRqWqe* dst, const G2NicRqWqe& src) noexcept {
    static_assert(sizeof(G2NicRqWqe) == 16u, "G2NicRqWqe must be 16 bytes");
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        uint64_t qwords[2]{};
        std::memcpy(qwords, &src, sizeof(qwords));
        auto* out = reinterpret_cast<volatile uint64_t*>(dst);
        out[0] = qwords[0];
        out[1] = qwords[1];
    } else {
        std::memcpy(dst, &src, sizeof(src));
    }
}

bool encode_doorbell_dwords(uint32_t wqe_pi,
                            uint32_t qp_num,
                            uint32_t hw_nic,
                            uint32_t wq_depth,
                            DoorbellDwords& out_dw,
                            std::string* err_msg = nullptr);

// Builds strictly ordered 2x16B `QmanPacketMsgLong` pair (`weakly_ordered=0`, `msg_barrier=1`).
// `pkts[0]` writes `dw0` to `db_fifo_lbw_addr + 0` (with optional `eng_barrier_before`),
// `pkts[1]` writes `dw1` to `db_fifo_lbw_addr + 4` to atomically commit the 8B DB FIFO entry.
std::array<ge::QmanPacketMsgLong, 2> encode_doorbell_msg_long_pair(
    uint64_t db_fifo_lbw_addr,
    const DoorbellDwords& dw,
    bool eng_barrier_before) noexcept;

// Appends one-time `SM_MON` payload/config setup + initial `SOB_RX[0/1] = 0` reset `MSG_LONG`s.
bool append_monitor_init_qman(std::vector<uint8_t>& out,
                              uint32_t sm_dcore,
                              uint16_t mon_id,
                              uint16_t sob_rx0,
                              uint16_t sob_rx1,
                              uint64_t engine_fence_rdata_addr,
                              std::string* err_msg = nullptr);

// Appends `MON_ARM(sob_id, target_val, GREQ)` + `QMAN FENCE(fence_id, target=1, dec=1)`.
bool append_sob_monitor_wait_qman(std::vector<uint8_t>& out,
                                  uint32_t sm_dcore,
                                  uint16_t mon_id,
                                  uint16_t sob_id,
                                  uint16_t target_val,
                                  uint8_t fence_id = kG2ChainQmanFenceId,
                                  bool eng_barrier_before = false,
                                  std::string* err_msg = nullptr);

// Appends `MSG_LONG` writing `0` (reset) or `0x80000000 | delta` (atomic add) to `(sm_dcore, sob_id)`.
bool append_sob_write_qman(std::vector<uint8_t>& out,
                           uint32_t sm_dcore,
                           uint16_t sob_id,
                           uint32_t sob_reg_value,
                           bool eng_barrier_before = true,
                           bool msg_barrier = true,
                           std::string* err_msg = nullptr);

// ============================================================================
// Configuration, Pre-Staged WQE Ring & Single-Chain AllReduce Step Plan
// ============================================================================

struct InChainPeerLinkEndpoint {
    uint32_t    peer_rank             = 0u;
    uint32_t    link_idx              = 0u;      // 0 .. active_links-1
    uint32_t    hw_nic                = kG2InvalidNic;
    uint32_t    usr_fifo_num          = 0u;      // 1..30
    uint32_t    regs_offset           = 0u;      // 0x00 or 0x80
    uint32_t    fifo_size_bytes       = 512u;    // power-of-2 bytes (>= 32)
    uint32_t    fifo_pi               = 0u;
    uint32_t    fifo_ci               = 0u;
    uint64_t    qp_handle             = 0ULL;    // non-zero opaque QP handle (0 -> fail-closed)
    uint32_t    qp_num                = 0u;      // non-zero 24-bit QPN
    uint32_t    wq_depth              = 1024u;   // power-of-2 depth (>= 4, <= 2^22)
    uint32_t    initial_wqe_pi        = 0u;      // < wq_depth
    uint64_t    explicit_db_fifo_lbw  = 0ULL;    // optional exact LBW cross-check (0 = derive)
    uint64_t    peer_rx_scratch_va[kNumPingPongBanks]  = {0ULL, 0ULL};
    uint32_t    peer_sob_rx_lbw27[kNumPingPongBanks]   = {0u, 0u};
    // Optional pre-staging ring buffers: if non-null, pre-filled with ping-pong kSob WQEs.
    G2NicSqWqe* swq_ring              = nullptr;
    G2NicRqWqe* rwq_ring              = nullptr;
};

struct InChainSobSyncConfig {
    uint32_t              sm_dcore                = 1u; // SM1 (dcore 1)
    uint16_t              sob_rx[kNumPingPongBanks] = {2560u, 2561u};
    uint16_t              sob_tx[kNumPingPongBanks] = {2562u, 2563u};
    bool                  track_tx_sob            = false; // Fail-closed rejected until TX SOB init/wait/reset is wired
    uint16_t              mon_id                  = 384u;
    uint64_t              engine_fence_rdata_addr = 0ULL; // Must be non-zero valid LBW
    uint8_t               fence_id                = kG2ChainQmanFenceId;
    std::vector<uint16_t> reserved_compute_sobs;  // Verified disjoint from sob_rx/sob_tx
};

struct InChainDoorbellConfig {
    bool                 enabled                 = kDefaultLeverEnabled; // OFF by default!
    bool                 allow_node_b            = false;                // Node A only by default
    bool                 allow_cross_node_tp8    = false;                // Explicit opt-in for 8-card TP8 (0..7)
    uint32_t             local_module            = 0xFFu;
    uint8_t              allowed_peer_mask       = kNodeAModuleMask;
    uint32_t             world_size              = 0u;                   // Must be 2, 4, or 8
    uint32_t             self_rank               = 0u;                   // < world_size
    uint32_t             calls_per_step          = kGlm53DefaultArCallsPerStep;
    uint32_t             payload_bytes           = 0u;                   // Even BF16 bytes > 0
    uint32_t             rx_slot_bytes           = 0u;                   // >= payload_bytes
    uint64_t             local_src_va            = 0ULL;
    uint64_t             local_rx_scratch_va[kNumPingPongBanks][kMaxSupportedWorldSize] = {};
    uint32_t             links_per_peer_override = 0u; // 0 = adaptive 1L/3L, else 1..3
    SobResetPolicy       sob_reset_policy        = SobResetPolicy::kCausalPerCall;
    InChainSobSyncConfig sync{};
    std::vector<InChainPeerLinkEndpoint> endpoints;
};

struct DoorbellPatchSite {
    uint32_t call_idx            = 0u;
    uint32_t endpoint_idx        = 0u;
    uint32_t step_byte_offset    = 0u; // Offset of dw0 inside `step_qman_stream`
    uint32_t call_byte_offset    = 0u; // Offset of dw0 inside `per_call_doorbell_qman[call_idx]`
    uint32_t hw_nic              = 0u;
    uint32_t qp_num              = 0u;
    uint32_t wq_depth            = 0u;
    uint32_t remote_module       = 0u;
    uint64_t db_fifo_lbw_addr    = 0ULL;
    uint32_t db_fifo_lbu_addr    = 0u;
};

struct DeterministicReductionBinding {
    uint32_t                call_idx               = 0u;
    uint32_t                bank                   = 0u;
    uint32_t                world_size             = 0u;
    uint32_t                self_rank              = 0u;
    uint32_t                payload_bytes          = 0u;
    std::array<uint64_t, kMaxSupportedWorldSize> canonical_slot_va    = {};
    std::array<uint8_t,  kMaxSupportedWorldSize> canonical_rank_order = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    uint16_t                wait_sob_id            = 0u;
    uint16_t                wait_sob_target        = 0u;
    bool                    reset_sob_after_reduce = false;
};

struct VerifiedEndpointMeta {
    uint32_t peer_rank         = 0u;
    uint32_t remote_module     = 0u;
    uint32_t link_idx          = 0u;
    uint32_t hw_nic            = 0u;
    uint32_t usr_fifo_num      = 0u;
    uint32_t regs_offset       = 0u;
    uint32_t fifo_max_entries  = 0u;
    uint32_t qp_num            = 0u;
    uint32_t wq_depth          = 0u;
    uint32_t initial_wqe_pi    = 0u;
    uint32_t initial_fifo_pi   = 0u;
    uint32_t initial_fifo_ci   = 0u;
    uint32_t stripe_offset     = 0u;
    uint32_t stripe_bytes      = 0u;
    uint64_t db_fifo_lbw_addr  = 0ULL;
    uint32_t db_fifo_lbu_addr  = 0u;
};

struct InChainAllReduceStepPlan {
    bool                  valid                     = false;
    InChainFallbackReason fallback_reason           = InChainFallbackReason::kLeverDisabled;
    std::string           error_detail;

    uint32_t              world_size                = 0u;
    uint32_t              self_rank                 = 0u;
    uint32_t              local_module              = 0u;
    uint32_t              active_links_per_peer     = 0u;
    uint32_t              calls_per_step            = 0u;
    uint32_t              expected_signals_per_call = 0u; // (world_size - 1) * active_links_per_peer
    uint32_t              payload_bytes             = 0u;
    uint16_t              max_sob_value_reached     = 0u;
    SobResetPolicy        sob_reset_policy          = SobResetPolicy::kCausalPerCall;

    uint32_t              sm_dcore                  = 1u;
    uint16_t              sob_rx[kNumPingPongBanks] = {0u, 0u};
    uint16_t              mon_id                    = 0u;
    uint64_t              engine_fence_rdata_addr   = 0ULL;
    uint8_t               fence_id                  = kG2ChainQmanFenceId;

    // One-time SM monitor setup + SOB zeroing QMAN stream.
    std::vector<uint8_t>                       init_monitor_qman_stream;
    // Full step concatenated QMAN stream (for standalone test / flat dispatch).
    std::vector<uint8_t>                       step_qman_stream;
    // Per-call split QMAN blocks so PreparedChain interleaves compute -> doorbell -> wait -> reduce -> reset.
    std::vector<std::vector<uint8_t>>          per_call_doorbell_qman;
    std::vector<std::vector<uint8_t>>          per_call_wait_qman;
    std::vector<std::vector<uint8_t>>          per_call_reset_qman;

    std::vector<VerifiedEndpointMeta>          endpoints;
    std::vector<DoorbellPatchSite>             patch_sites;
    std::vector<DeterministicReductionBinding> reduction_bindings;

    bool should_fallback_to_host_roce() const noexcept { return !valid; }
};

// Pre-fills a static circular SQ/RQ WQE ring with ping-pong `G2NicCmplMode::kSob` linear
// RDMA WRITE descriptors (`reduction_cfg == 0`). Even slots target bank 0, odd slots bank 1.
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
                                     std::string* err_msg = nullptr);

// Validates every safety invariant and builds a complete single-chain AllReduce step plan
// (pre-staging circular kSob WQE rings if `swq_ring != nullptr`). Fails closed with a clean
// `fallback_reason` whenever any precondition is unmet.
bool build_inchain_allreduce_step_plan(const InChainDoorbellConfig& cfg,
                                       InChainAllReduceStepPlan& out_plan);

// ============================================================================
// Multi-Step Runtime Counter & Patch State (Zero SOB Leak / Wrap-Around Guard)
// ============================================================================

struct EndpointCounterState {
    uint32_t wqe_pi            = 0u; // Current producer index (< wq_depth)
    uint32_t fifo_pi           = 0u; // Ring producer index (wraps mod fifo_max_entries)
    uint32_t fifo_ci           = 0u; // Last observed consumer index (wraps mod fifo_max_entries)
    uint32_t fifo_max_entries  = 0u;
    uint32_t wq_depth          = 0u;
    uint64_t total_doorbells   = 0ULL;
};

struct StepHygieneSummary {
    uint64_t steps_completed             = 0ULL;
    uint64_t total_ar_calls              = 0ULL;
    uint64_t total_doorbells_patched     = 0ULL;
    uint64_t total_sob_resets            = 0ULL;
    uint16_t peak_sob_value              = 0u;
    uint16_t current_sob_value[kNumPingPongBanks] = {0u, 0u};
    uint32_t peak_fifo_occupancy         = 0u;
    bool     any_sob_overflow            = false;
    bool     any_monotonicity_violation  = false;
};

class InChainStepCounterState {
public:
    bool init(const InChainAllReduceStepPlan& plan, std::string* err_msg = nullptr);
    bool is_initialized() const noexcept { return initialized_; }

    // Advances `wqe_pi` / `fifo_pi` for one full step (`plan.calls_per_step` calls), validates
    // DB FIFO credits & SOB monotonicity/bounds, and patches all `dw0` immediates in-place in
    // BOTH `plan.step_qman_stream` and `plan.per_call_doorbell_qman`.
    // When `simulate_causal_drain == true`, models per-call hardware `SOB_RX` completion draining
    // the NIC DB FIFO (`fifo_ci += 1` after each completed call) and hardware SOB reset so
    // offline tests can verify 10,000+ consecutive steps with zero SOB leak or credit exhaustion.
    bool prepare_and_patch_step(InChainAllReduceStepPlan& plan,
                                bool simulate_causal_drain,
                                InChainFallbackReason* out_reason = nullptr,
                                std::string* err_msg = nullptr);

    // Updates externally observed hardware `fifo_ci` for an endpoint (live silicon path).
    bool update_endpoint_fifo_ci(size_t endpoint_idx, uint32_t observed_ci) noexcept;

    // Transactional snapshot/rollback so a failed submit or collective abort never leaks WQE/FIFO indices.
    struct Snapshot {
        bool                              valid = false;
        uint64_t                          global_call_index = 0ULL;
        uint16_t                          last_armed_target[kNumPingPongBanks] = {0u, 0u};
        std::vector<EndpointCounterState> endpoints;
        StepHygieneSummary                summary{};
    };
    Snapshot save_snapshot() const;
    bool     restore_snapshot(const Snapshot& snap);

    const std::vector<EndpointCounterState>& endpoints() const noexcept { return endpoints_; }
    const StepHygieneSummary& summary() const noexcept { return summary_; }

private:
    bool                              initialized_               = false;
    uint32_t                          calls_per_step_            = 0u;
    uint32_t                          expected_signals_per_call_ = 0u;
    SobResetPolicy                    sob_reset_policy_          = SobResetPolicy::kCausalPerCall;
    uint64_t                          global_call_index_         = 0ULL;
    uint16_t                          last_armed_target_[kNumPingPongBanks] = {0u, 0u};
    std::vector<EndpointCounterState> endpoints_;
    StepHygieneSummary                summary_{};
};

// ============================================================================
// Packet Stream Structural Verifier & Deterministic FP32 RNE BF16 Reference
// ============================================================================

// Decodes and verifies every 16B `QmanPacketMsgLong` doorbell pair across `plan.patch_sites`,
// checking exact alignment, strict ordering (`weakly_ordered=0`, `msg_barrier=1`), LBW range,
// `dw1` `(qp_num, hw_nic)` encoding, and `dw0` `wqe_pi < wq_depth` with zero reserved bits.
bool verify_inchain_doorbell_packets(const InChainAllReduceStepPlan& plan,
                                     std::string* err_msg = nullptr);

// Bit-exact deterministic canonical rank-order FP32 RNE BF16 reduction:
//   `out[i] = bf16_rne((((fp32(rank_slots[0][i]) + fp32(rank_slots[1][i])) + ...) + fp32(rank_slots[W-1][i])))`
// Matches `banz_roce_reduce_bf16.o` and `FastArShm` canonical accumulation order.
void reduce_bf16_canonical_fp32_rne(const uint16_t* const* rank_slots,
                                    uint32_t world_size,
                                    size_t numel,
                                    uint16_t* out_bf16) noexcept;

// ============================================================================
// In-Chain Zero-FW kSob + QMAN MSG_LONG EP2/EP4/EP8 Two-Phase All-to-All Plan
// ============================================================================
// Enables zero-host-bounce MoE Expert Parallelism (EP2/EP4/EP8) inside an unbroken
// PreparedChain, splitting dispatch doorbells BEFORE shared-expert MME ops and
// SM_MON + FENCE wait AFTER shared-expert MME ops to overlap RoCE dispatch with compute.

struct InChainEpAllToAllConfig {
    bool                 enabled                  = false;
    bool                 allow_node_b             = false;
    bool                 allow_cross_node_ep8     = false; // Required for world_size == 8 (modules 0..7)
    uint32_t             local_module             = 0xFFu;
    uint8_t              allowed_peer_mask        = kNodeAModuleMask;
    uint32_t             world_size               = 0u;    // 2, 4, or 8
    uint32_t             self_rank                = 0u;
    uint32_t             moe_layers_per_step      = 42u;   // Even count for ping-pong parity
    uint32_t             dispatch_slot_bytes      = 0u;    // Per-peer FP8+scale dispatch payload
    uint32_t             combine_slot_bytes       = 0u;    // Per-peer BF16 combine payload
    uint32_t             links_per_peer_override  = 0u;    // 0 = adaptive, else 1..3
    uint64_t             local_dispatch_src_va[kMaxSupportedWorldSize] = {};
    uint64_t             local_combine_src_va[kMaxSupportedWorldSize]  = {};
    uint32_t             sm_dcore                 = 1u;
    uint16_t             sob_dispatch[kNumPingPongBanks] = {2564u, 2565u};
    uint16_t             sob_combine[kNumPingPongBanks]  = {2566u, 2567u};
    uint16_t             mon_id                   = 385u;
    uint64_t             engine_fence_rdata_addr  = 0ULL;
    uint8_t              fence_id                 = kG2ChainQmanFenceId;
    std::vector<uint16_t> reserved_compute_sobs;
    std::vector<InChainPeerLinkEndpoint> dispatch_endpoints;
    std::vector<InChainPeerLinkEndpoint> combine_endpoints;
};

struct InChainEpAllToAllPlan {
    bool                  valid                    = false;
    InChainFallbackReason fallback_reason          = InChainFallbackReason::kLeverDisabled;
    std::string           error_detail;

    uint32_t              world_size               = 0u;
    uint32_t              self_rank                = 0u;
    uint32_t              local_module             = 0u;
    uint32_t              moe_layers_per_step      = 0u;
    uint32_t              dispatch_links_per_peer  = 0u;
    uint32_t              combine_links_per_peer   = 0u;
    uint32_t              dispatch_signals         = 0u; // (W-1) * dispatch_links
    uint32_t              combine_signals          = 0u; // (W-1) * combine_links
    uint32_t              dispatch_slot_bytes      = 0u;
    uint32_t              combine_slot_bytes       = 0u;

    std::vector<uint8_t>              init_monitor_qman_stream;
    // Per-layer QMAN snippets for overlapped `dispatch_db -> shared_expert -> dispatch_wait -> local_experts -> combine_db -> combine_wait`.
    std::vector<std::vector<uint8_t>> per_layer_dispatch_db_qman;
    std::vector<std::vector<uint8_t>> per_layer_dispatch_wait_qman;
    std::vector<std::vector<uint8_t>> per_layer_dispatch_reset_qman;
    std::vector<std::vector<uint8_t>> per_layer_combine_db_qman;
    std::vector<std::vector<uint8_t>> per_layer_combine_wait_qman;
    std::vector<std::vector<uint8_t>> per_layer_combine_reset_qman;
    std::vector<VerifiedEndpointMeta> dispatch_endpoints;
    std::vector<VerifiedEndpointMeta> combine_endpoints;
};

bool build_inchain_ep_alltoall_plan(const InChainEpAllToAllConfig& cfg,
                                    InChainEpAllToAllPlan& out_plan);

// ============================================================================
// Scheduler-ARC Split & Fused kSob CCB Builders, Pre-Signal Fence & Verifier
// ============================================================================
// Pure header-only Scheduler-ARC CCB compilation & structural packet verification
// supporting:
//   - Fused kSob AllReduce CCB (ALLOC_BARRIER_V2 -> [optional pre_sig fence] ->
//     strictly ordered 2x32b NIC UMR doorbells -> MON_ARM + FENCE_WAIT ->
//     causal SOB=0 -> TPC reduction -> DISPATCH_BARRIER)
//   - Split Doorbell-only Kick CCB + Wait+Reduce Finish CCB so NIC RDMA transfers
//     overlap with independent compute (e.g. shared-expert MME/TPC) on compute0
//   - Hardware Engine-to-Scheduler pre_sig TPC ECB fence ordering NIC doorbells
//     strictly behind prior force-ordered compute0 work with zero host wait_chain()
//   - Safe per-call effective TX-sync resolution (mandatory for in-place/overlapping
//     src/dst; RX-only wait_target allowed for strictly disjoint out-of-place buffers).

inline constexpr uint32_t kKsobDw0PatchSentinel   = 0xA5A5A5A5u;
inline constexpr uint32_t kKsobMaxCcbDoorbells    = 21u; // Up to TP8 x 3L = 21 endpoints

struct KsobDoorbellTarget {
    uint32_t db_fifo_lbu_addr = 0u;
    uint32_t dw1              = 0u;
};

struct KsobPreSignalEcbSpec {
    bool     enabled          = false;
    uint64_t exec_dev_va      = 0ULL;
    uint32_t dyn_core_addr    = 0u;
    uint16_t pre_sob_id       = 0u;
    uint32_t pre_sob_lbu32    = 0u;
};

struct KsobReduceEcbSpec {
    uint64_t exec_dev_va       = 0ULL;
    uint32_t dyn_core_addr     = 0u;
    uint16_t static_chunks     = 0u;
    bool     single_static     = true;
    bool     single_dynamic    = true;
    uint16_t eng_offset_chunks = 0u;
};

struct KsobCcbBuildSpec {
    uint32_t             cmd_align      = ge::kCcbAlignBytes;
    uint8_t              cg_index       = 0u;
    uint16_t             bar_target     = 0u;
    const uint8_t*       bar_grps       = nullptr;
    uint8_t              bar_ngrps      = 0u;
    uint32_t             mon_arm_lbu32  = 0u;
    uint8_t              fence_id       = 60u;
    uint16_t             bank_sob_id    = 0u;
    uint32_t             bank_sob_lbu32 = 0u;
    uint16_t             wait_target    = 0u;
    const KsobDoorbellTarget* doorbells = nullptr;
    uint32_t             num_doorbells  = 0u;
    KsobPreSignalEcbSpec pre_sig{};
    KsobReduceEcbSpec    reduce{};
};

struct KsobCcbBuildResult {
    std::vector<uint8_t>                              ccb_bytes;
    std::array<uint32_t, kKsobMaxCcbDoorbells>        dw0_byte_offsets{};
    uint32_t                                          num_doorbells = 0u;
};

enum class KsobCcbMode : uint8_t {
    kFused       = 0u,
    kSplitKick   = 1u,
    kSplitFinish = 2u,
    kAgWaitOnly  = 3u, // AllGather phase: pre_sig fence + AG doorbells + MON_ARM/FENCE_WAIT/SOB=0 (no reduce ECB)
};

struct KsobCcbVerifySummary {
    uint32_t alloc_barriers     = 0u;
    uint32_t dispatch_barriers  = 0u;
    uint32_t update_recipe_cmds = 0u;
    uint32_t dispatch_ecb_cmds  = 0u;
    uint32_t doorbell_pairs     = 0u;
    uint32_t fence_waits        = 0u;
    uint32_t pre_sig_arms       = 0u;
    uint32_t pre_sig_resets     = 0u;
    uint32_t rx_arms            = 0u;
    uint32_t rx_resets          = 0u;
    uint16_t decoded_wait_target = 0u;
    bool     pre_sig_before_db  = false;
    bool     rx_wait_before_red = false;
    bool     rx_wait_after_db   = false;
};

inline bool ksob_va_ranges_overlap(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) noexcept {
    return a_lo < b_hi && b_lo < a_hi;
}

// Resolves per-call effective TX-sync policy with fail-closed hazard enforcement:
//   - Any overlap between [src_va, src_va + bytes) and [dst_va, dst_va + bytes) (including
//     in-place dst_va == src_va) ALWAYS requires TX ACK synchronization before pl_reduce writes
//     dst_va, because our own NIC DMA-reads src_va for outgoing RDMA WRITEs.
//   - Strictly disjoint out-of-place buffers may skip local TX ACK kSob (wait_target = n_active,
//     RQ completion = kNone) when `cfg_tx_sync == false`, eliminating RoCEv2 ACK RTT from
//     FENCE_WAIT while keeping SQ `ack_req = true` for RC QP PSN/retry-window liveness.
inline bool resolve_ksob_effective_tx_sync(bool cfg_tx_sync,
                                           bool has_rwq,
                                           uint64_t src_va,
                                           uint64_t dst_va,
                                           uint64_t bytes,
                                           bool& out_effective_tx_sync,
                                           std::string* err_msg = nullptr) {
    out_effective_tx_sync = true;
    if (bytes == 0ULL || src_va == 0ULL || dst_va == 0ULL ||
        bytes > (UINT64_MAX - src_va) || bytes > (UINT64_MAX - dst_va)) {
        if (err_msg) *err_msg = "resolve_ksob_effective_tx_sync: invalid VA or payload bytes";
        return false;
    }
    const bool disjoint_io = !ksob_va_ranges_overlap(src_va, src_va + bytes, dst_va, dst_va + bytes);
    const bool need_tx_sync = cfg_tx_sync || !disjoint_io;
    if (need_tx_sync && !has_rwq) {
        if (err_msg) {
            *err_msg = disjoint_io
                           ? "resolve_ksob_effective_tx_sync: TX ACK sync enabled but QP rwq_cpu is null"
                           : "resolve_ksob_effective_tx_sync: overlapping src_va/dst_va requires TX ACK sync (rwq_cpu is null)";
        }
        return false;
    }
    out_effective_tx_sync = need_tx_sync;
    return true;
}

// Builds a minimal 768B (3 x 256B) TPC static+dynamic ECB image that acts as a hardware
// Engine-to-Scheduler ordering fence on force-ordered `compute0`:
//   - TPC 0 executes QMAN MSG_LONG(pre_sob_lbw64, SOB_ADD +1, eng_barrier=1, msg_barrier=1)
//     followed by NOP(msg_barrier=1, swtc=1).
//   - TPC 1..(num_tpc-1) execute NOP(msg_barrier=1, swtc=1).
// Because `ALLOC_BARRIER_V2` on force-ordered `compute0` stalls TPC Engine ARCs until all prior
// MME+TPC barriers retire to HBM, TPC 0's SOB_ADD +1 proves producer HBM visibility before the
// Scheduler-ARC executes subsequent NIC UMR doorbell LBW writes.
inline bool build_ksob_pre_signal_tpc_ecb(uint32_t num_tpc,
                                          uint64_t pre_sob_lbw64,
                                          std::vector<uint8_t>& out_img,
                                          std::string* err_msg = nullptr) {
    out_img.clear();
    if (num_tpc == 0u || num_tpc > 24u) {
        if (err_msg) *err_msg = "build_ksob_pre_signal_tpc_ecb: num_tpc must be in [1..24]";
        return false;
    }
    if (pre_sob_lbw64 < kG2CfgBase || (pre_sob_lbw64 - kG2CfgBase) >= kG2LbuWindowSize ||
        (pre_sob_lbw64 & 3ULL) != 0ULL) {
        if (err_msg) *err_msg = "build_ksob_pre_signal_tpc_ecb: invalid pre_sob_lbw64 address";
        return false;
    }

    std::vector<uint8_t> tpc0_stream;
    tpc0_stream.reserve(24u);
    ge::append_qman_msg_long(tpc0_stream, pre_sob_lbw64, ge::make_g2_sob_inc(1u),
                             /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/false);
    ge::append_qman_nop(tpc0_stream, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/true);

    std::vector<uint8_t> idle_stream;
    idle_stream.reserve(8u);
    ge::append_qman_nop(idle_stream, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/true);

    constexpr uint32_t kDynOff    = 0x000u;
    constexpr uint32_t kStatOff   = 0x100u;
    constexpr uint32_t kTpc0Off   = 0x200u;
    constexpr uint32_t kIdleOff   = 0x240u;
    constexpr uint32_t kTotalSize = 0x300u;

    ge::EngineEcbBuilder dyn;
    dyn.begin(/*topology_start=*/true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    if (dyn.has_error() || dyn.size() != ge::kEcbChunkBytes) {
        if (err_msg) *err_msg = "build_ksob_pre_signal_tpc_ecb: dynamic ECB build failed";
        return false;
    }

    ge::EngineEcbBuilder sb;
    sb.begin(/*topology_start=*/true);
    sb.emit_static_desc(/*cpu_index=*/0u, /*addr_index=*/1u, kTpc0Off,
                        static_cast<uint16_t>(tpc0_stream.size()), /*yield=*/false);
    for (uint32_t tid = 1u; tid < num_tpc; ++tid) {
        sb.emit_static_desc(static_cast<uint8_t>(tid), /*addr_index=*/1u, kIdleOff,
                            static_cast<uint16_t>(idle_stream.size()), /*yield=*/false);
    }
    sb.finish_256();
    if (sb.has_error() || sb.size() != ge::kEcbChunkBytes) {
        if (err_msg) *err_msg = "build_ksob_pre_signal_tpc_ecb: static ECB build failed";
        return false;
    }

    out_img.assign(kTotalSize, 0u);
    std::memcpy(out_img.data() + kDynOff, dyn.bytes().data(), ge::kEcbChunkBytes);
    std::memcpy(out_img.data() + kStatOff, sb.bytes().data(), ge::kEcbChunkBytes);
    std::memcpy(out_img.data() + kTpc0Off, tpc0_stream.data(), tpc0_stream.size());
    std::memcpy(out_img.data() + kIdleOff, idle_stream.data(), idle_stream.size());
    return true;
}

inline bool build_ksob_ccb_impl(const KsobCcbBuildSpec& spec,
                                KsobCcbMode mode,
                                KsobCcbBuildResult& out,
                                std::string* err_msg = nullptr) {
    out = KsobCcbBuildResult{};
    auto fail = [&](const char* msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (spec.bar_grps == nullptr || spec.bar_ngrps == 0u || spec.bar_ngrps > 4u ||
        spec.bar_target == 0u || spec.bar_target > 0x3FFFu) {
        return fail("build_ksob_ccb: invalid barrier groups or target");
    }
    const bool has_doorbells = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitKick ||
                                mode == KsobCcbMode::kAgWaitOnly);
    const bool has_rx_wait   = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitFinish ||
                                mode == KsobCcbMode::kAgWaitOnly);
    const bool has_reduce    = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitFinish);
    if (has_doorbells) {
        if (spec.doorbells == nullptr || spec.num_doorbells == 0u ||
            spec.num_doorbells > kKsobMaxCcbDoorbells) {
            return fail("build_ksob_ccb: invalid doorbell list or count");
        }
        if (spec.pre_sig.enabled) {
            if (spec.pre_sig.exec_dev_va == 0ULL || spec.pre_sig.dyn_core_addr == 0u ||
                (spec.pre_sig.dyn_core_addr & 0xFFu) != 0u ||
                (spec.mon_arm_lbu32 & 0xF0000000u) != 0xF0000000u ||
                (spec.pre_sig.pre_sob_lbu32 & 0xF0000000u) != 0xF0000000u) {
                return fail("build_ksob_ccb: invalid pre_sig fence specification");
            }
        }
    }
    if (has_rx_wait) {
        if ((spec.mon_arm_lbu32 & 0xF0000000u) != 0xF0000000u ||
            (spec.bank_sob_lbu32 & 0xF0000000u) != 0xF0000000u ||
            spec.wait_target == 0u || spec.wait_target > kG2SafeMaxSobValue) {
            return fail("build_ksob_ccb: invalid wait specification");
        }
    }
    if (has_reduce) {
        if (spec.reduce.exec_dev_va == 0ULL || spec.reduce.dyn_core_addr == 0u ||
            (spec.reduce.dyn_core_addr & 0xFFu) != 0u) {
            return fail("build_ksob_ccb: invalid reduction ECB specification");
        }
    }

    const uint8_t tpc_only[1] = {ge::kScalGroupTpc};
    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(spec.cmd_align > 0u ? spec.cmd_align : ge::kCcbAlignBytes);
    ccb.emit_alloc_barrier_v2(spec.cg_index, spec.bar_target, spec.bar_grps, spec.bar_ngrps,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true, 1u,
                              /*b2b_exec_with_no_fence=*/false);

    if (has_doorbells) {
        if (spec.pre_sig.enabled) {
            ccb.emit_update_recipe_base0(spec.pre_sig.exec_dev_va, tpc_only, 1u);
            ccb.emit_dispatch_ecb_v3(ge::kScalGroupTpc,
                                     spec.pre_sig.dyn_core_addr,
                                     /*static_ecb_offset_chunks=*/1u,
                                     /*single_static=*/true,
                                     /*single_dynamic=*/true,
                                     /*static_ecb_eng_offset_chunks=*/0u);
            const uint32_t pre_arm = ge::make_g2_mon_arm(spec.pre_sig.pre_sob_id, 1u, /*equal_mode=*/false);
            ccb.emit_lbw_write(spec.mon_arm_lbu32, pre_arm, false, 0u, 0u);
            ccb.emit_fence_wait(spec.fence_id, 1u);
            ccb.emit_lbw_write(spec.pre_sig.pre_sob_lbu32, 0u, false, 0u, 0u);
        }

        for (uint32_t i = 0u; i < spec.num_doorbells; ++i) {
            const uint32_t lbu0 = spec.doorbells[i].db_fifo_lbu_addr;
            const uint32_t lbu1 = lbu0 + 4u;
            if ((lbu0 & 0xF0000000u) != 0xF0000000u || (lbu0 & 7u) != 0u) {
                return fail("build_ksob_ccb: invalid doorbell LBU address");
            }
            ccb.emit_lbw_write(lbu0, kKsobDw0PatchSentinel, false, 0u, 0u);
            const size_t dw0_off = ccb.bytes().size() - sizeof(uint32_t);
            ccb.emit_lbw_write(lbu1, spec.doorbells[i].dw1, false, 0u, 0u);
            out.dw0_byte_offsets[i] = static_cast<uint32_t>(dw0_off);
        }
        out.num_doorbells = spec.num_doorbells;
    }

    if (has_rx_wait) {
        const uint32_t arm_val = ge::make_g2_mon_arm(spec.bank_sob_id, spec.wait_target, /*equal_mode=*/false);
        ccb.emit_lbw_write(spec.mon_arm_lbu32, arm_val, false, 0u, 0u);
        ccb.emit_fence_wait(spec.fence_id, 1u);
        ccb.emit_lbw_write(spec.bank_sob_lbu32, 0u, false, 0u, 0u);
    }

    if (has_reduce) {
        ccb.emit_update_recipe_base0(spec.reduce.exec_dev_va, tpc_only, 1u);
        ccb.emit_dispatch_ecb_v3(ge::kScalGroupTpc,
                                 spec.reduce.dyn_core_addr,
                                 spec.reduce.static_chunks,
                                 spec.reduce.single_static,
                                 spec.reduce.single_dynamic,
                                 spec.reduce.eng_offset_chunks);
    }

    ccb.emit_dispatch_barrier(spec.bar_grps, spec.bar_ngrps);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.bytes().empty() || (ccb.bytes().size() % ge::kCcbAlignBytes) != 0u) {
        return fail("build_ksob_ccb: CCB compilation failed or misaligned");
    }

    out.ccb_bytes = ccb.bytes();
    if (has_doorbells) {
        for (uint32_t i = 0u; i < spec.num_doorbells; ++i) {
            const uint32_t off = out.dw0_byte_offsets[i];
            if (off < sizeof(uint32_t) || off + sizeof(uint32_t) > out.ccb_bytes.size()) {
                out = KsobCcbBuildResult{};
                return fail("build_ksob_ccb: dw0 patch offset out of bounds");
            }
            uint32_t dst_lbu  = 0u;
            uint32_t sentinel = 0u;
            std::memcpy(&dst_lbu, out.ccb_bytes.data() + off - sizeof(uint32_t), sizeof(uint32_t));
            std::memcpy(&sentinel, out.ccb_bytes.data() + off, sizeof(uint32_t));
            if (dst_lbu != spec.doorbells[i].db_fifo_lbu_addr || sentinel != kKsobDw0PatchSentinel) {
                out = KsobCcbBuildResult{};
                return fail("build_ksob_ccb: dw0 patch site verification mismatch");
            }
        }
    }
    return true;
}

inline bool build_ksob_fused_ccb(const KsobCcbBuildSpec& spec,
                                 KsobCcbBuildResult& out,
                                 std::string* err_msg = nullptr) {
    return build_ksob_ccb_impl(spec, KsobCcbMode::kFused, out, err_msg);
}

inline bool build_ksob_split_kick_ccb(const KsobCcbBuildSpec& spec,
                                      KsobCcbBuildResult& out,
                                      std::string* err_msg = nullptr) {
    return build_ksob_ccb_impl(spec, KsobCcbMode::kSplitKick, out, err_msg);
}

inline bool build_ksob_split_finish_ccb(const KsobCcbBuildSpec& spec,
                                        KsobCcbBuildResult& out,
                                        std::string* err_msg = nullptr) {
    return build_ksob_ccb_impl(spec, KsobCcbMode::kSplitFinish, out, err_msg);
}

inline bool build_ksob_ag_ccb(const KsobCcbBuildSpec& spec,
                              KsobCcbBuildResult& out,
                              std::string* err_msg = nullptr) {
    return build_ksob_ccb_impl(spec, KsobCcbMode::kAgWaitOnly, out, err_msg);
}

// Decodes and structurally validates a compiled Scheduler-ARC kSob CCB (fused, split-kick,
// split-finish, or AllGather wait-only), enforcing strict alignment, command boundaries, ordering
// invariants (pre_sig fence strictly before first doorbell; MON_ARM + FENCE_WAIT + SOB=0 strictly
// after all doorbells and strictly before reduction ECB), and exact doorbell / wait_target encoding.
inline bool verify_ksob_ccb_packets(const std::vector<uint8_t>& ccb_bytes,
                                    const KsobCcbBuildSpec& spec,
                                    KsobCcbMode mode,
                                    KsobCcbVerifySummary* out_summary = nullptr,
                                    std::string* err_msg = nullptr) {
    KsobCcbVerifySummary sum{};
    auto fail = [&](const char* msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (ccb_bytes.empty() || (ccb_bytes.size() % ge::kCcbAlignBytes) != 0u) {
        return fail("verify_ksob_ccb_packets: CCB empty or not 256B aligned");
    }
    const bool expect_db     = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitKick ||
                                mode == KsobCcbMode::kAgWaitOnly);
    const bool expect_presig = expect_db && spec.pre_sig.enabled;
    const bool expect_wait   = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitFinish ||
                                mode == KsobCcbMode::kAgWaitOnly);
    const bool expect_reduce = (mode == KsobCcbMode::kFused || mode == KsobCcbMode::kSplitFinish);

    const uint32_t exp_pre_arm = expect_presig
                                     ? ge::make_g2_mon_arm(spec.pre_sig.pre_sob_id, 1u, false)
                                     : 0u;
    const uint32_t exp_rx_arm  = expect_wait
                                     ? ge::make_g2_mon_arm(spec.bank_sob_id, spec.wait_target, false)
                                     : 0u;

    size_t   pos             = 0u;
    uint32_t db_idx          = 0u;
    bool     pending_db_dw1  = false;
    bool     seen_first_db   = false;
    bool     seen_presig_ecb = false;
    bool     seen_presig_rst = false;
    bool     seen_rx_fence   = false;
    bool     seen_rx_rst     = false;
    bool     seen_red_ecb    = false;

    while (pos < ccb_bytes.size()) {
        if (pos + 4u > ccb_bytes.size()) return fail("verify_ksob_ccb_packets: truncated command header");
        uint32_t w0 = 0u;
        std::memcpy(&w0, ccb_bytes.data() + pos, sizeof(w0));
        const uint32_t op = w0 & 0x1Fu;

        if (op == ge::kOpNop) {
            ge::SchedCmdNop nop{};
            std::memcpy(&nop, ccb_bytes.data() + pos, sizeof(nop));
            const size_t nbytes = static_cast<size_t>(nop.padding_count + 1u) * 4u;
            if (pos + nbytes > ccb_bytes.size()) return fail("verify_ksob_ccb_packets: NOP overruns CCB");
            pos += nbytes;
            continue;
        }
        if (op == ge::kOpAllocBarrierV2) {
            if (pos + sizeof(ge::SchedCmdAllocBarrierV2) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated ALLOC_BARRIER_V2");
            }
            ge::SchedCmdAllocBarrierV2 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.b2b_exec_with_no_fence != 0u || cmd.target_value != spec.bar_target ||
                cmd.comp_group_index != (spec.cg_index & 0x0Fu)) {
                return fail("verify_ksob_ccb_packets: ALLOC_BARRIER_V2 field mismatch");
            }
            ++sum.alloc_barriers;
            pos += sizeof(cmd);
            continue;
        }
        if (op == ge::kOpDispatchBarrier) {
            if (pos + sizeof(ge::SchedCmdDispatchBarrier) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated DISPATCH_BARRIER");
            }
            ++sum.dispatch_barriers;
            pos += sizeof(ge::SchedCmdDispatchBarrier);
            continue;
        }
        if (op == ge::kOpUpdateRecipeBaseV2) {
            if (pos + sizeof(ge::SchedCmdUpdateRecipeBaseV2Hdr) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated UPDATE_RECIPE_BASE_V2");
            }
            ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, ccb_bytes.data() + pos, sizeof(hdr));
            const size_t sz = sizeof(hdr) + static_cast<size_t>(hdr.num_recipe_addrs) * sizeof(uint64_t);
            if (pos + sz > ccb_bytes.size()) return fail("verify_ksob_ccb_packets: truncated recipe addrs");
            ++sum.update_recipe_cmds;
            pos += sz;
            continue;
        }
        if (op == ge::kOpDispatchComputeEcbListV3) {
            if (pos + sizeof(ge::SchedCmdDispatchComputeEcbV3) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated DISPATCH_ECB_V3");
            }
            ge::SchedCmdDispatchComputeEcbV3 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            ++sum.dispatch_ecb_cmds;
            if (expect_presig && !seen_presig_ecb &&
                cmd.dynamic_ecb_list_addr_256 == ((spec.pre_sig.dyn_core_addr >> 8) & 0x00FFFFFFu)) {
                seen_presig_ecb = true;
            } else if (expect_reduce &&
                       cmd.dynamic_ecb_list_addr_256 == ((spec.reduce.dyn_core_addr >> 8) & 0x00FFFFFFu)) {
                if (!seen_rx_fence || !seen_rx_rst) {
                    return fail("verify_ksob_ccb_packets: reduction ECB dispatched before receive fence/reset");
                }
                seen_red_ecb = true;
            } else {
                return fail("verify_ksob_ccb_packets: unexpected DISPATCH_ECB_V3 target");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ge::kOpFenceWait) {
            if (pos + sizeof(ge::SchedCmdFenceWait) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated FENCE_WAIT");
            }
            ge::SchedCmdFenceWait cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.fence_id != (spec.fence_id & 0x3Fu) || cmd.target != 1u) {
                return fail("verify_ksob_ccb_packets: FENCE_WAIT fence_id or target mismatch");
            }
            ++sum.fence_waits;
            if (sum.rx_arms > 0u && !seen_rx_fence) {
                seen_rx_fence = true;
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ge::kOpLbwWrite) {
            if (pos + sizeof(ge::SchedCmdLbwWrite) > ccb_bytes.size()) {
                return fail("verify_ksob_ccb_packets: truncated LBW_WRITE");
            }
            ge::SchedCmdLbwWrite cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.dst_addr == spec.mon_arm_lbu32) {
                if (expect_presig && !seen_first_db && cmd.src_data == exp_pre_arm && sum.pre_sig_arms == 0u) {
                    if (!seen_presig_ecb) {
                        return fail("verify_ksob_ccb_packets: pre_sig MON_ARM before pre_sig ECB");
                    }
                    ++sum.pre_sig_arms;
                } else if (expect_wait && cmd.src_data == exp_rx_arm) {
                    if (expect_db && (pending_db_dw1 || db_idx != spec.num_doorbells)) {
                        return fail("verify_ksob_ccb_packets: receive MON_ARM before all doorbells emitted");
                    }
                    ++sum.rx_arms;
                    sum.decoded_wait_target = static_cast<uint16_t>((cmd.src_data >> 17) & 0x7FFFu);
                    if (expect_db) sum.rx_wait_after_db = true;
                } else {
                    return fail("verify_ksob_ccb_packets: unexpected MON_ARM value");
                }
            } else if (expect_presig && cmd.dst_addr == spec.pre_sig.pre_sob_lbu32 && cmd.src_data == 0u) {
                if (sum.fence_waits == 0u || seen_first_db) {
                    return fail("verify_ksob_ccb_packets: pre_sig SOB reset out of order");
                }
                ++sum.pre_sig_resets;
                seen_presig_rst = true;
            } else if (expect_wait && cmd.dst_addr == spec.bank_sob_lbu32 && cmd.src_data == 0u) {
                if (!seen_rx_fence || seen_red_ecb) {
                    return fail("verify_ksob_ccb_packets: bank SOB reset out of order");
                }
                ++sum.rx_resets;
                seen_rx_rst = true;
            } else if (expect_db && db_idx < spec.num_doorbells) {
                const uint32_t lbu0 = spec.doorbells[db_idx].db_fifo_lbu_addr;
                if (!pending_db_dw1) {
                    if (cmd.dst_addr != lbu0) {
                        return fail("verify_ksob_ccb_packets: doorbell dw0 LBU address mismatch");
                    }
                    if (!seen_first_db) {
                        seen_first_db = true;
                        sum.pre_sig_before_db = (!expect_presig || (seen_presig_ecb && seen_presig_rst));
                    }
                    pending_db_dw1 = true;
                } else {
                    if (cmd.dst_addr != lbu0 + 4u || cmd.src_data != spec.doorbells[db_idx].dw1) {
                        return fail("verify_ksob_ccb_packets: doorbell dw1 LBU or value mismatch");
                    }
                    pending_db_dw1 = false;
                    ++db_idx;
                    ++sum.doorbell_pairs;
                }
            } else {
                return fail("verify_ksob_ccb_packets: unexpected LBW_WRITE target");
            }
            pos += sizeof(cmd);
            continue;
        }
        return fail("verify_ksob_ccb_packets: unexpected Scheduler-ARC opcode");
    }

    if (pending_db_dw1) return fail("verify_ksob_ccb_packets: unpaired doorbell dw0 without dw1");
    if (sum.alloc_barriers != 1u || sum.dispatch_barriers != 1u) {
        return fail("verify_ksob_ccb_packets: expected exactly 1 ALLOC_BARRIER_V2 and 1 DISPATCH_BARRIER");
    }
    if (expect_db && sum.doorbell_pairs != spec.num_doorbells) {
        return fail("verify_ksob_ccb_packets: doorbell pair count mismatch");
    }
    if (!expect_db && sum.doorbell_pairs != 0u) {
        return fail("verify_ksob_ccb_packets: split-finish CCB must not contain doorbells");
    }
    if (expect_presig && (!sum.pre_sig_before_db || sum.pre_sig_arms != 1u || sum.pre_sig_resets != 1u)) {
        return fail("verify_ksob_ccb_packets: pre_sig fence missing or out of order");
    }
    if (!expect_presig && (sum.pre_sig_arms != 0u || sum.pre_sig_resets != 0u)) {
        return fail("verify_ksob_ccb_packets: unexpected pre_sig fence when disabled");
    }
    if (expect_wait) {
        if (!seen_rx_fence || !seen_rx_rst || sum.rx_arms != 1u || sum.rx_resets != 1u ||
            sum.decoded_wait_target != spec.wait_target) {
            return fail("verify_ksob_ccb_packets: receive wait or bank SOB reset incomplete");
        }
        if (expect_db && !sum.rx_wait_after_db) {
            return fail("verify_ksob_ccb_packets: receive wait did not occur strictly after doorbells");
        }
        if (expect_reduce) {
            sum.rx_wait_before_red = (seen_rx_fence && seen_rx_rst && seen_red_ecb);
            if (!sum.rx_wait_before_red) {
                return fail("verify_ksob_ccb_packets: reduction ECB missing after receive wait");
            }
        } else if (seen_red_ecb) {
            return fail("verify_ksob_ccb_packets: AG wait-only CCB must not contain reduction ECB");
        }
    } else if (sum.rx_arms != 0u || sum.rx_resets != 0u || seen_red_ecb) {
        return fail("verify_ksob_ccb_packets: split-kick CCB must not contain receive wait or reduction");
    }

    if (out_summary) *out_summary = sum;
    return true;
}

} // namespace banz::inchain_roce
