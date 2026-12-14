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

} // namespace banz::inchain_roce
