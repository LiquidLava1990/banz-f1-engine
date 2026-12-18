// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Fail-Closed Gaudi 2 Compute-QMAN RoCEv2 Doorbell Plan
// & Cross-Layer MME || TPC Overlap Scheduler (`tools/banz_qman_roce_doorbell.hpp`).
//
// Honest Gaudi 2 Driver / Hardware LBW Address Availability Assessment:
//   1. `libhbl.so.1` (`hbldv_create_usr_fifo` -> `struct hbldv_usr_fifo`, 32 B,
//      `hbldv.h:370-377`, `direct_roce_nic.cpp:287-295`) does NOT expose the 64-bit
//      device-visible LBW address of the NIC user DB FIFO. It exposes only:
//        - `ci_cpu_addr`   (host VA of consumed 8-byte entry counter)
//        - `regs_cpu_addr` (host BAR mmap VA of the 4 KiB UMR doorbell page)
//        - `regs_offset`   (byte sub-offset inside that page: 0x00 or 0x80)
//        - `usr_fifo_num`  (1-based DB FIFO ID on Gaudi 2; range 1..30)
//        - `size`          (FIFO size in bytes, e.g. 512 B = 64 x 8 B entries)
//        - `bp_thresh`     (driver backpressure threshold)
//      Likewise, `hbldv_query_port` (`HbldvQueryPortAttrAbi`, 44 B) exposes only
//      `nic_macro_idx` (0..11) and `nic_phys_port_idx` (0..1), NOT any LBW base.
//   2. `libscal.so` (`1.24.2`): `scal_get_nics_db_fifos_params` and
//      `scal_nics_db_fifos_init_and_allocV2` are implemented only by `Scal_Gaudi3`,
//      NOT `Scal_Gaudi2` (base `Scal` stubs apply on Gaudi 2).
//   3. The Gaudi 2 ASIC register formula (derived from Intel MIT `hl-thunk-open`,
//      `gaudi2.h:20`, `gaudi2_blocks.h:34949-53957`, `hlthunk_tests_gaudi2.c:2303-2316`)
//      maps `(hw_nic, usr_fifo_num, regs_offset)` to an `UNSECURE_DOORBELL` LBW slot:
//        lbw = 0x1000007FFD400000ULL
//            + (hw_nic >> 1) * 0x80000ULL
//            + (hw_nic & 1u) * 0x20000ULL
//            + ((usr_fifo_num - 1u) >> 1) * 0x1000ULL
//            + regs_offset
//      and corresponding 32-bit `compute0` Scheduler ARC LBU address:
//        lbu = 0xF8000000u + uint32_t(lbw - 0x1000007FF8000000ULL)
//      Because this targets ONLY the port's `NIC<m>_UMR<p>_<u>_UNSECURE_DOORBELL`,
//      it NEVER touches `network_edma_0`, `network_garbage_collector_and_reduction0`,
//      `AllocNicBarrier`, or `NIC_QM`.
//   4. Silicon Validation Status (Wave 13 Node A 3/3 Silicon Gate on Cards 4-5):
//        - Node A 3/3 VALIDATED on Cards 4-5 (driver 1.24.2):
//          (a) Active LBW range-register permissions verified from BOTH `compute0` ARC
//              (`SchedCmdLbwWrite`, 8.65-17.8 us) and Compute QMAN (`MSG_LONG`, 8.52 us)
//              targeting NIC UMR pages: 0/8 ECC errors, 0 RAZWI/DECERR faults.
//          (b) Strict 2 x 32-bit write ordering (`dw0` at +0, `dw1` at +4,
//              `weakly_ordered=0`, `msg_barrier=1`) verified equivalent to host MMIO.
//          (c) Static credit invariant verified: mandatory `kG2DbFifoExtraGuard = 1`
//              and wave cap `<= 61` entries for a 64-entry (512 B) user DB FIFO
//              (NEVER interleave host `ring_doorbell()` on the same `usr_fifo_num`).
//        - Node B TP4 multi-link safety policy: W15-A proved Node B 4-card full-mesh
//          100% PASS with 0/8 ECC & 0 RAZWI (`kQmanDoorbellNodeBSiliconValidated = true`,
//          gated strictly behind explicit `BANZ_ALLOW_NODE_B=1`, `kG2DbFifoExtraGuard = 1`,
//          and wave cap `<= 61`), while `kQmanDoorbellSiliconValidated` remains `false`
//          by default so un-gated callers fail closed!
//
// Safety invariant:
//   By default (`allow_node_b = false`), hard-refuses ALL Node B modules (`0, 1, 2, 3`),
//   invalid modules (`>= 8`), scale-out NICs (`8, 22, 23`), and ANY Node A NIC wired to a
//   Node B module (always intersected with `kNodeAModuleMask = 0xF0u`). When explicitly
//   opted in via `allow_node_b = true` (guarded by `BANZ_ALLOW_NODE_B=1`), Node B modules
//   (`0, 1, 2, 3`) are strictly isolated to `kNodeBModuleMask = 0x0Fu` (zero cross-node traffic).

#pragma once

#include "banz/direct_roce_nic.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::qman_roce {

// ============================================================================
// Silicon Validation & Driver Availability Flags
// ============================================================================

// Node A Cards 4-5 passed 3/3 silicon validation (`arc_lbw_write` 8.65-17.8us,
// `qman_msg_long` 8.52us, 0/8 ECC, 0 RAZWI, mandatory `kG2DbFifoExtraGuard = 1` &
// wave cap <= 61). W15-A additionally proved Node B 4-card full-mesh 100% PASS
// (0/8 ECC, 0 RAZWI), gated behind explicit `BANZ_ALLOW_NODE_B=1` + `kG2DbFifoExtraGuard = 1`
// + wave cap <= 61 (`kQmanDoorbellNodeBSiliconValidated = true`). Keep default global
// `kQmanDoorbellSiliconValidated = false` fail-closed for un-gated callers!
inline constexpr bool     kQmanDoorbellSiliconValidated      = false;
inline constexpr bool     kQmanDoorbellNodeASiliconValidated = true;
inline constexpr bool     kQmanDoorbellNodeBSiliconValidated = true;
inline constexpr uint32_t kG2DbFifoValidatedExtraGuard       = kG2DbFifoExtraGuard; // 1
inline constexpr uint32_t kG2DbFifoValidatedWaveCap          = 61u;
inline constexpr bool     kLibhblExposesDeviceLbwAddr        = false;
inline constexpr bool     kLibscalGaudi2SupportsDbFifoApi    = false;
inline constexpr bool     kTouchesNetworkEdma0               = false;

static_assert(kG2DbFifoValidatedExtraGuard == 1u,
              "Gaudi 2 NIC user DB FIFO extra guard must be 1");
static_assert(kG2DbFifoValidatedWaveCap <= 61u,
              "Gaudi 2 NIC user DB FIFO validated wave cap must be <= 61");

// ============================================================================
// Gaudi 2 NIC User DB FIFO LBW / LBU Register Map (MIT hl-thunk-open specs)
// ============================================================================

inline constexpr uint64_t kG2CfgBase               = 0x1000007FF8000000ULL;
inline constexpr uint32_t kG2LbuWindowBase         = 0xF8000000u;
inline constexpr uint64_t kG2LbuWindowSize         = 0x08000000ULL; // 128 MiB
inline constexpr uint64_t kG2Nic0Umr0Doorbell0Base = 0x1000007FFD400000ULL;
inline constexpr uint64_t kG2NicMacroCfgStride     = 0x00080000ULL; // 512 KiB (12 macros)
inline constexpr uint64_t kG2NicPortCfgStride      = 0x00020000ULL; // 128 KiB (2 ports/macro)
inline constexpr uint64_t kG2NicUmrPageStride      = 0x00001000ULL; // 4 KiB/UMR pair
inline constexpr uint32_t kG2NicUmrMaxPages        = 15u;           // UMR*_0 .. UMR*_14
inline constexpr uint32_t kG2NicMaxUsrFifos        = 30u;           // 15 pairs x 2 DBs
inline constexpr uint32_t kG2NicDoorbell0SubOffset = 0x00u;
inline constexpr uint32_t kG2NicDoorbell1SubOffset = 0x80u;
inline constexpr uint32_t kG2NicDbEntryBytes       = 8u;
inline constexpr uint32_t kG2MaxWqePi              = (1u << 22) - 1u;
inline constexpr uint32_t kG2MaxQpNum              = (1u << 24) - 1u;

// Node A / Node B hard isolation masks (zero cross-node traffic ever permitted).
inline constexpr uint32_t kNodeBMinModule          = 0u;
inline constexpr uint32_t kNodeBMaxModule          = 3u;
inline constexpr uint8_t  kNodeBModuleMask         = 0x0Fu; // bits 0, 1, 2, 3
inline constexpr uint32_t kNodeAMinModule          = 4u;
inline constexpr uint32_t kNodeAMaxModule          = 7u;
inline constexpr uint8_t  kNodeAModuleMask         = 0xF0u; // bits 4, 5, 6, 7
inline constexpr uint8_t  kInvalidPeerModule       = 0xFFu;

// Gaudi 2 Sync Object (SOB) 15-bit hardware counter caps (PreparedChain contract).
inline constexpr uint32_t kG2HwMaxSobValue         = 32767u;
inline constexpr uint32_t kG2SafeMaxSobPerSeg      = 28000u;

// Verify exact formula match against gaudi2_blocks.h:53957 (NIC11 UMR1_0 DOORBELL0).
static_assert(kG2Nic0Umr0Doorbell0Base + 11ULL * kG2NicMacroCfgStride +
                  1ULL * kG2NicPortCfgStride == 0x1000007FFD9A0000ULL,
              "Gaudi 2 NIC11 UMR1_0 DOORBELL0 base mismatch");
static_assert((kG2Nic0Umr0Doorbell0Base - kG2CfgBase) == 0x05400000ULL,
              "NIC0 UMR0 offset from CFG_BASE mismatch");
static_assert(sizeof(G2NicUserDb) == kG2NicDbEntryBytes,
              "G2NicUserDb must be exactly 8 bytes");
static_assert(sizeof(ge::QmanPacketMsgLong) == 16u,
              "QmanPacketMsgLong must be 16 bytes");
static_assert(sizeof(ge::SchedCmdLbwWrite) == 12u,
              "SchedCmdLbwWrite must be 12 bytes");

struct LbwAvailabilityReport {
    bool        libhbl_exposes_lbw_addr         = kLibhblExposesDeviceLbwAddr;
    bool        libscal_g2_supports_db_fifo_api = kLibscalGaudi2SupportsDbFifoApi;
    bool        asic_formula_available          = true;
    bool        touches_network_edma0           = kTouchesNetworkEdma0;
    bool        silicon_validated               = kQmanDoorbellSiliconValidated;
    bool        node_a_silicon_validated        = kQmanDoorbellNodeASiliconValidated;
    bool        node_b_silicon_validated        = kQmanDoorbellNodeBSiliconValidated;
    const char* summary =
        "libhbl.so.1 returns only CPU BAR mmap + page sub-offset (no 64-bit LBW addr); "
        "libscal DB FIFO API is Gaudi 3 only; ASIC UMR LBW formula bypasses network_edma_0 "
        "and passed Node A Cards 4-5 3/3 + W15-A Node B 4-card full-mesh silicon validation "
        "(0/8 ECC, 0 RAZWI, kG2DbFifoExtraGuard=1, wave<=61), gated behind BANZ_ALLOW_NODE_B=1 "
        "on Node B while kQmanDoorbellSiliconValidated remains false by default.";
};

constexpr LbwAvailabilityReport query_lbw_availability_report() noexcept {
    return LbwAvailabilityReport{};
}

// ============================================================================
// Compile-Time HLS-2 Node A Peer Topology & Hard Node B Refusal
// ============================================================================

namespace detail {

// Embedded copy of Node B (modules 0..3) rows from `engine/src/direct_roce_nic.cpp`
// (`kHls2Map[0..3]`), storing ONLY remote module IDs (0xFF = scale-out NICs 8, 22, 23).
inline constexpr uint8_t kHls2NodeBPeerMod[4][kG2MaxNics] = {
    // Module 0 (Node B)
    {3,3,7,3,7,7,4,4,0xFF,4, 2,2,2,1,1,1,6,6,6,5,5,5,0xFF,0xFF},
    // Module 1 (Node B)
    {2,2,6,2,6,6,5,5,0xFF,5, 7,7,7,0,0,0,3,3,3,4,4,4,0xFF,0xFF},
    // Module 2 (Node B)
    {1,1,5,1,5,5,6,6,0xFF,6, 3,3,3,4,4,4,0,0,0,7,7,7,0xFF,0xFF},
    // Module 3 (Node B)
    {0,0,4,0,4,4,7,7,0xFF,7, 2,2,2,5,5,5,1,1,1,6,6,6,0xFF,0xFF},
};

// Embedded copy of Node A (modules 4..7) rows from `engine/src/direct_roce_nic.cpp`
// (`kHls2Map[4..7]`), storing ONLY remote module IDs (0xFF = scale-out NICs 8, 22, 23).
// Keeps this header strictly standalone (no link dependency on libscal / direct_roce_nic.o).
inline constexpr uint8_t kHls2NodeAPeerMod[4][kG2MaxNics] = {
    // Module 4 (Node A)
    {7,7,3,7,3,3,0,0,0xFF,0, 5,5,5,2,2,2,6,6,6,1,1,1,0xFF,0xFF},
    // Module 5 (Node A)
    {6,6,2,6,2,2,1,1,0xFF,1, 4,4,4,3,3,3,7,7,7,0,0,0,0xFF,0xFF},
    // Module 6 (Node A)
    {5,5,1,5,1,1,2,2,0xFF,2, 4,4,4,7,7,7,0,0,0,3,3,3,0xFF,0xFF},
    // Module 7 (Node A)
    {4,4,0,4,0,0,3,3,0xFF,3, 1,1,1,6,6,6,5,5,5,2,2,2,0xFF,0xFF},
};

constexpr bool is_power_of_two_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

constexpr uint64_t compute_node_a_nic_mask(uint32_t local_module,
                                           uint8_t allowed_peer_mask) noexcept {
    if (local_module < kNodeAMinModule || local_module > kNodeAMaxModule) return 0ULL;
    const uint8_t eff = static_cast<uint8_t>(allowed_peer_mask & kNodeAModuleMask);
    if ((eff & static_cast<uint8_t>(1u << local_module)) == 0u) return 0ULL;
    uint64_t mask = 0ULL;
    const uint32_t row = local_module - kNodeAMinModule;
    for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
        const uint8_t peer = kHls2NodeAPeerMod[row][nic];
        if (peer >= kNodeAMinModule && peer <= kNodeAMaxModule && peer != local_module) {
            if ((eff & static_cast<uint8_t>(1u << peer)) != 0u) {
                mask |= (1ULL << nic);
            }
        }
    }
    return mask;
}

constexpr bool verify_node_a_link_counts() noexcept {
    for (uint32_t a = kNodeAMinModule; a <= kNodeAMaxModule; ++a) {
        for (uint32_t b = kNodeAMinModule; b <= kNodeAMaxModule; ++b) {
            if (a == b) continue;
            uint32_t ab = 0u, ba = 0u;
            for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
                if (kHls2NodeAPeerMod[a - kNodeAMinModule][nic] == b) ++ab;
                if (kHls2NodeAPeerMod[b - kNodeAMinModule][nic] == a) ++ba;
            }
            if (ab != kG2LinksPerPeer || ba != kG2LinksPerPeer) return false;
        }
    }
    return true;
}

constexpr uint64_t compute_node_b_nic_mask(uint32_t local_module,
                                           uint8_t allowed_peer_mask) noexcept {
    if (local_module > kNodeBMaxModule) return 0ULL;
    const uint8_t eff = static_cast<uint8_t>(allowed_peer_mask & kNodeBModuleMask);
    if ((eff & static_cast<uint8_t>(1u << local_module)) == 0u) return 0ULL;
    uint64_t mask = 0ULL;
    for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
        const uint8_t peer = kHls2NodeBPeerMod[local_module][nic];
        if (peer <= kNodeBMaxModule && peer != local_module) {
            if ((eff & static_cast<uint8_t>(1u << peer)) != 0u) {
                mask |= (1ULL << nic);
            }
        }
    }
    return mask;
}

constexpr bool verify_node_b_link_counts() noexcept {
    for (uint32_t a = kNodeBMinModule; a <= kNodeBMaxModule; ++a) {
        for (uint32_t b = kNodeBMinModule; b <= kNodeBMaxModule; ++b) {
            if (a == b) continue;
            uint32_t ab = 0u, ba = 0u;
            for (uint32_t nic = 0u; nic < kG2MaxNics; ++nic) {
                if (kHls2NodeBPeerMod[a][nic] == b) ++ab;
                if (kHls2NodeBPeerMod[b][nic] == a) ++ba;
            }
            if (ab != kG2LinksPerPeer || ba != kG2LinksPerPeer) return false;
        }
    }
    return true;
}

} // namespace detail

static_assert(detail::verify_node_b_link_counts(),
              "Node B HLS-2 peer table must have symmetric 3 links per pair");
static_assert(detail::compute_node_b_nic_mask(0u, 0xFFu) ==
              detail::compute_node_b_nic_mask(0u, kNodeBModuleMask),
              "Node B mask must never include Node A peers");
static_assert(detail::compute_node_b_nic_mask(4u, 0xFFu) == 0ULL &&
              detail::compute_node_b_nic_mask(5u, 0xFFu) == 0ULL &&
              detail::compute_node_b_nic_mask(6u, 0xFFu) == 0ULL &&
              detail::compute_node_b_nic_mask(7u, 0xFFu) == 0ULL,
              "Node A local modules must always be refused by compute_node_b_nic_mask");

static_assert(detail::verify_node_a_link_counts(),
              "Node A HLS-2 peer table must have symmetric 3 links per pair");
static_assert(detail::compute_node_a_nic_mask(4u, kNodeAModuleMask) == 0x071C0BULL,
              "Module 4 Node A safe NIC mask mismatch");
static_assert(detail::compute_node_a_nic_mask(5u, kNodeAModuleMask) == 0x071C0BULL,
              "Module 5 Node A safe NIC mask mismatch");
static_assert(detail::compute_node_a_nic_mask(6u, kNodeAModuleMask) == 0x00FC0BULL,
              "Module 6 Node A safe NIC mask mismatch");
static_assert(detail::compute_node_a_nic_mask(7u, kNodeAModuleMask) == 0x07E00BULL,
              "Module 7 Node A safe NIC mask mismatch (live Card 7 receipt: 0x7e00b)");
// Even passing 0xFF (attempting to allow Node B bits 0..3) MUST leave masks identical!
static_assert(detail::compute_node_a_nic_mask(7u, 0xFFu) == 0x07E00BULL,
              "Node B hard-refusal failed on module 7");
static_assert(detail::compute_node_a_nic_mask(0u, 0xFFu) == 0ULL &&
              detail::compute_node_a_nic_mask(1u, 0xFFu) == 0ULL &&
              detail::compute_node_a_nic_mask(2u, 0xFFu) == 0ULL &&
              detail::compute_node_a_nic_mask(3u, 0xFFu) == 0ULL,
              "Node B local modules must always be refused");

constexpr bool is_node_a_module(uint32_t module_id) noexcept {
    return module_id >= kNodeAMinModule && module_id <= kNodeAMaxModule;
}

constexpr bool is_node_b_module(uint32_t module_id) noexcept {
    return module_id <= kNodeBMaxModule;
}

inline bool is_node_b_env_allowed(const char* env_override = nullptr) noexcept {
    const char* raw = env_override ? env_override : std::getenv("BANZ_ALLOW_NODE_B");
    return (raw != nullptr) && (std::strcmp(raw, "1") == 0);
}

constexpr bool is_scale_out_nic(uint32_t hw_nic) noexcept {
    return hw_nic == 8u || hw_nic == 22u || hw_nic == 23u;
}

// Returns remote peer module (0..7), or 0xFF for scale-out / invalid / Node B local module.
constexpr uint8_t node_a_peer_module(uint32_t local_module, uint32_t hw_nic) noexcept {
    if (!is_node_a_module(local_module) || hw_nic >= kG2MaxNics) return kInvalidPeerModule;
    return detail::kHls2NodeAPeerMod[local_module - kNodeAMinModule][hw_nic];
}

constexpr uint8_t node_b_peer_module(uint32_t local_module, uint32_t hw_nic) noexcept {
    if (!is_node_b_module(local_module) || hw_nic >= kG2MaxNics) return kInvalidPeerModule;
    return detail::kHls2NodeBPeerMod[local_module][hw_nic];
}

// Always intersects `allowed_peer_mask` with `kNodeAModuleMask` (0xF0): Node B is unreachable.
constexpr uint64_t safe_node_a_nic_mask(uint32_t local_module,
                                        uint8_t allowed_peer_mask = kNodeAModuleMask) noexcept {
    return detail::compute_node_a_nic_mask(local_module, allowed_peer_mask);
}

// Always intersects `allowed_peer_mask` with `kNodeBModuleMask` (0x0F): Node A is unreachable.
constexpr uint64_t safe_node_b_nic_mask(uint32_t local_module,
                                        uint8_t allowed_peer_mask = kNodeBModuleMask) noexcept {
    return detail::compute_node_b_nic_mask(local_module, allowed_peer_mask);
}

constexpr bool is_hw_nic_allowed_node_a(uint32_t local_module,
                                        uint32_t hw_nic,
                                        uint8_t allowed_peer_mask = kNodeAModuleMask) noexcept {
    if (hw_nic >= kG2MaxNics) return false;
    return (safe_node_a_nic_mask(local_module, allowed_peer_mask) & (1ULL << hw_nic)) != 0ULL;
}

constexpr bool is_hw_nic_allowed_node_b(uint32_t local_module,
                                        uint32_t hw_nic,
                                        uint8_t allowed_peer_mask = kNodeBModuleMask) noexcept {
    if (hw_nic >= kG2MaxNics) return false;
    return (safe_node_b_nic_mask(local_module, allowed_peer_mask) & (1ULL << hw_nic)) != 0ULL;
}

// ============================================================================
// Pure Encoding, FIFO Guard, and LBW/LBU Address Derivation Helpers
// ============================================================================

struct UserDbDwords {
    uint32_t dw0 = 0u; // [21:0] wqe_pi, [31:22] 0
    uint32_t dw1 = 0u; // [23:0] qpn,    [31:24] port (0-based hw_nic)
};

inline bool encode_user_db(uint32_t wqe_pi,
                           uint32_t qp_num,
                           uint32_t hw_nic,
                           uint32_t wq_depth,
                           G2NicUserDb& out_db,
                           UserDbDwords& out_dw,
                           std::string* err_msg = nullptr) {
    if (hw_nic >= kG2MaxNics) {
        if (err_msg) *err_msg = "hw_nic out of range [0..23]";
        return false;
    }
    if (!detail::is_power_of_two_u32(wq_depth) || wq_depth > (kG2MaxWqePi + 1u)) {
        if (err_msg) *err_msg = "wq_depth must be a power of 2 <= 2^22";
        return false;
    }
    if (wqe_pi >= wq_depth || wqe_pi > kG2MaxWqePi) {
        if (err_msg) *err_msg = "wqe_pi out of range for wq_depth / 22-bit field";
        return false;
    }
    if (qp_num > kG2MaxQpNum) {
        if (err_msg) *err_msg = "qp_num exceeds 24-bit field";
        return false;
    }
    out_db = G2NicUserDb{};
    out_db.wqe_pi   = wqe_pi & kG2MaxWqePi;
    out_db.reserved = 0u;
    out_db.qpn      = qp_num & kG2MaxQpNum;
    out_db.port     = static_cast<uint8_t>(hw_nic);

    uint32_t raw[2]{};
    std::memcpy(raw, &out_db, sizeof(raw));
    out_dw.dw0 = raw[0];
    out_dw.dw1 = raw[1];
    return true;
}

// Validates power-of-2 user DB FIFO byte size and returns max 8-byte entries & usable credits
// (accounting for 1 ring sentinel + `kG2DbFifoExtraGuard = 1` Gaudi 2 HW CI lag).
constexpr bool validate_db_fifo_size(uint32_t fifo_size_bytes,
                                     uint32_t& out_max_entries,
                                     uint32_t& out_usable_credits) noexcept {
    out_max_entries = 0u;
    out_usable_credits = 0u;
    if (fifo_size_bytes < 4u * kG2NicDbEntryBytes) return false;
    if ((fifo_size_bytes % kG2NicDbEntryBytes) != 0u) return false;
    const uint32_t entries = fifo_size_bytes / kG2NicDbEntryBytes;
    if (!detail::is_power_of_two_u32(entries)) return false;
    const uint32_t guard = 1u + kG2DbFifoExtraGuard; // 2 entries reserved
    if (entries <= guard) return false;
    out_max_entries = entries;
    out_usable_credits = entries - guard;
    return true;
}

// Exact wraparound occupancy & free credit computation (CI counts 8-byte entries consumed).
constexpr uint32_t db_fifo_used_entries(uint32_t max_entries,
                                        uint32_t fifo_pi,
                                        uint32_t fifo_ci) noexcept {
    if (!detail::is_power_of_two_u32(max_entries)) return max_entries;
    return (max_entries + (fifo_pi & (max_entries - 1u)) - (fifo_ci & (max_entries - 1u))) &
           (max_entries - 1u);
}

constexpr uint32_t db_fifo_free_credits(uint32_t max_entries,
                                        uint32_t fifo_pi,
                                        uint32_t fifo_ci) noexcept {
    const uint32_t guard = 1u + kG2DbFifoExtraGuard;
    if (!detail::is_power_of_two_u32(max_entries) || max_entries <= guard) return 0u;
    const uint32_t used = db_fifo_used_entries(max_entries, fifo_pi, fifo_ci);
    const uint32_t avail = max_entries - used;
    return (avail > guard) ? (avail - guard) : 0u;
}

// Derives unvalidated Gaudi 2 NIC UMR doorbell 64-bit LBW and 32-bit LBU addresses.
// Enforces Node A isolation (modules 4,5,6,7 ONLY; live GLM-5.3 production runs on Node B
// 0,1,2,3 which remains hard-refused until isolated Node A probes pass and owner explicitly
// authorizes a gated Node B roll-out; internal Deep Audit 2A P2-9), 1-based `usr_fifo_num` in
// [1..30], 8-byte alignment, and optional strict sub-offset parity (`0x00` odd, `0x80` even).
inline bool derive_nic_db_fifo_lbw_addr(uint32_t local_module,
                                        uint32_t hw_nic,
                                        uint32_t usr_fifo_num,
                                        uint32_t regs_offset,
                                        uint64_t& out_lbw_addr,
                                        uint32_t& out_lbu_addr,
                                        uint8_t allowed_peer_mask = kNodeAModuleMask,
                                        bool strict_suboffset = true,
                                        std::string* err_msg = nullptr,
                                        bool allow_node_b = false) {
    out_lbw_addr = 0ULL;
    out_lbu_addr = 0u;

    const bool use_node_b = allow_node_b && kQmanDoorbellNodeBSiliconValidated &&
                            is_node_b_module(local_module);
    if (!use_node_b && !is_node_a_module(local_module)) {
        if (err_msg) {
            *err_msg = "Refused local_module " + std::to_string(local_module) +
                       " (Node B 0..3 requires explicit BANZ_ALLOW_NODE_B=1 opt-in; >=8 forbidden)";
        }
        return false;
    }
    if (hw_nic >= kG2MaxNics || is_scale_out_nic(hw_nic)) {
        if (err_msg) {
            *err_msg = "Refused hw_nic " + std::to_string(hw_nic) +
                       " (invalid or scale-out NIC)";
        }
        return false;
    }
    const uint8_t peer = use_node_b ? node_b_peer_module(local_module, hw_nic)
                                    : node_a_peer_module(local_module, hw_nic);
    if (use_node_b ? !is_node_b_module(peer) : !is_node_a_module(peer)) {
        if (err_msg) {
            *err_msg = "Refused hw_nic " + std::to_string(hw_nic) + " on module " +
                       std::to_string(local_module) + ": wired to forbidden peer module " +
                       std::to_string(static_cast<uint32_t>(peer));
        }
        return false;
    }
    const bool nic_allowed = use_node_b
                                 ? is_hw_nic_allowed_node_b(local_module, hw_nic, allowed_peer_mask)
                                 : is_hw_nic_allowed_node_a(local_module, hw_nic, allowed_peer_mask);
    if (!nic_allowed) {
        if (err_msg) {
            *err_msg = "Refused hw_nic " + std::to_string(hw_nic) +
                       ": peer module " + std::to_string(static_cast<uint32_t>(peer)) +
                       " not enabled in allowed_peer_mask";
        }
        return false;
    }
    if (usr_fifo_num == 0u || usr_fifo_num > kG2NicMaxUsrFifos) {
        if (err_msg) {
            *err_msg = "usr_fifo_num " + std::to_string(usr_fifo_num) +
                       " out of Gaudi 2 1-based range [1..30]";
        }
        return false;
    }
    const uint32_t hw_id    = usr_fifo_num - 1u;
    const uint32_t umr_page = hw_id >> 1u;
    if (umr_page >= kG2NicUmrMaxPages) {
        if (err_msg) *err_msg = "Derived UMR page index out of range [0..14]";
        return false;
    }
    if ((regs_offset & 7u) != 0u || regs_offset + kG2NicDbEntryBytes > kG2NicUmrPageStride) {
        if (err_msg) *err_msg = "regs_offset must be 8-byte aligned and fit inside 4 KiB UMR page";
        return false;
    }
    const uint32_t expected_sub =
        ((hw_id & 1u) == 0u) ? kG2NicDoorbell0SubOffset : kG2NicDoorbell1SubOffset;
    if (strict_suboffset && regs_offset != expected_sub) {
        if (err_msg) {
            *err_msg = "regs_offset mismatch for usr_fifo_num " + std::to_string(usr_fifo_num) +
                       " (expected " + std::to_string(expected_sub) + ", got " +
                       std::to_string(regs_offset) + ")";
        }
        return false;
    }

    const uint64_t macro    = static_cast<uint64_t>(hw_nic >> 1u);
    const uint64_t sub_port = static_cast<uint64_t>(hw_nic & 1u);
    const uint64_t lbw = kG2Nic0Umr0Doorbell0Base +
                         macro * kG2NicMacroCfgStride +
                         sub_port * kG2NicPortCfgStride +
                         static_cast<uint64_t>(umr_page) * kG2NicUmrPageStride +
                         static_cast<uint64_t>(regs_offset);

    if (lbw < kG2CfgBase || (lbw - kG2CfgBase) + kG2NicDbEntryBytes > kG2LbuWindowSize) {
        if (err_msg) *err_msg = "Derived LBW address outside 128 MiB CFG_BASE/LBU window";
        return false;
    }
    out_lbw_addr = lbw;
    out_lbu_addr = kG2LbuWindowBase + static_cast<uint32_t>(lbw - kG2CfgBase);
    return true;
}

// ============================================================================
// Fail-Closed QMAN RoCEv2 Doorbell Plan Builder
// ============================================================================

struct DoorbellRequest {
    uint32_t local_module    = 0xFFu;
    uint32_t hw_nic          = 0xFFu;
    uint32_t usr_fifo_num    = 0u;    // 1-based [1..30]
    uint32_t regs_offset     = 0u;    // 0x00 or 0x80
    uint32_t fifo_size_bytes = 0u;    // e.g. 512 B (power-of-2 entries >= 4)
    uint32_t fifo_pi         = 0u;    // producer index snapshot (entries)
    uint32_t fifo_ci         = 0u;    // consumer index snapshot (entries)
    uint32_t qp_num          = 0u;    // 24-bit QPN
    uint32_t wq_depth        = 0u;    // power-of-2 depth
    uint32_t wqe_pi          = 0u;    // post-increment WQE PI (< wq_depth)
    // Optional cross-check from hbldv_query_port (-1 = skip).
    int32_t  queried_macro_idx     = -1;
    int32_t  queried_phys_port_idx = -1;
    bool     eng_barrier_before    = true;
    bool     strict_suboffset      = true;
};

struct DoorbellPlanEntry {
    uint32_t     local_module    = 0u;
    uint32_t     remote_module   = 0u;
    uint32_t     hw_nic          = 0u;
    uint32_t     usr_fifo_num    = 0u;
    uint32_t     regs_offset     = 0u;
    uint32_t     max_entries     = 0u;
    uint32_t     credits_after   = 0u;
    uint64_t     lbw_addr        = 0ULL; // 64-bit QMAN MSG_LONG target
    uint32_t     lbu_addr        = 0u;   // 32-bit compute0 ARC LBW_WRITE target
    G2NicUserDb  user_db{};
    UserDbDwords dwords{};
    bool         eng_barrier_before = true;
};

inline std::array<ge::QmanPacketMsgLong, 2> build_msg_long_pair(
    const DoorbellPlanEntry& e) noexcept {
    std::array<ge::QmanPacketMsgLong, 2> pkts{};

    pkts[0].value          = e.dwords.dw0;
    pkts[0].pred           = 0u;
    pkts[0].weakly_ordered = 0u; // Strict ordering required for 2x32B doorbell commit
    pkts[0].no_snoop       = 0u;
    pkts[0].op             = 0u; // Write immediate 32-bit value
    pkts[0].opcode         = ge::kQmanMsgLong;
    pkts[0].eng_barrier    = e.eng_barrier_before ? 1u : 0u;
    pkts[0].swtc           = 0u;
    pkts[0].msg_barrier    = 1u;
    pkts[0].addr           = e.lbw_addr;

    pkts[1].value          = e.dwords.dw1;
    pkts[1].pred           = 0u;
    pkts[1].weakly_ordered = 0u;
    pkts[1].no_snoop       = 0u;
    pkts[1].op             = 0u;
    pkts[1].opcode         = ge::kQmanMsgLong;
    pkts[1].eng_barrier    = 0u;
    pkts[1].swtc           = 0u;
    pkts[1].msg_barrier    = 1u;
    pkts[1].addr           = e.lbw_addr + 4ULL;
    return pkts;
}

inline std::array<ge::SchedCmdLbwWrite, 2> build_sched_lbw_pair(
    const DoorbellPlanEntry& e,
    bool wait_fence = false,
    uint8_t fence_id = 0u,
    uint8_t target = 0u) noexcept {
    std::array<ge::SchedCmdLbwWrite, 2> cmds{};

    cmds[0].opcode   = ge::kOpLbwWrite;
    cmds[0].fence    = wait_fence ? 1u : 0u;
    cmds[0].fence_id = wait_fence ? (fence_id & 0x3Fu) : 0u;
    cmds[0].target   = wait_fence ? (target & 0x3Fu) : 0u;
    cmds[0].dst_addr = e.lbu_addr;
    cmds[0].src_data = e.dwords.dw0;

    cmds[1].opcode   = ge::kOpLbwWrite;
    cmds[1].fence    = 0u;
    cmds[1].fence_id = 0u;
    cmds[1].target   = 0u;
    cmds[1].dst_addr = e.lbu_addr + 4u;
    cmds[1].src_data = e.dwords.dw1;
    return cmds;
}

// NEVER-CACHE / SINGLE-SHOT CONTRACT (internal Deep Audit 2A P2-9):
//   `QmanRoceDoorbellPlan` snapshots live per-QP `wqe_pi` and per-port `fifo_pi` / `fifo_ci`
//   at build time. Serialized `MSG_LONG` / `SchedCmdLbwWrite` bytes MUST NEVER be cached or
//   replayed across steps (replaying would ring a stale `wqe_pi` and desync `fifo_pi`).
//   Enforced at compile time (`kCacheableAcrossCalls == false`, non-copyable) AND at runtime
//   (`consumed_` flips true after the first successful `emit_*`, failing closed until `clear()`).
class QmanRoceDoorbellPlan {
public:
    static constexpr bool kCacheableAcrossCalls = false;

    explicit QmanRoceDoorbellPlan(uint8_t allowed_peer_mask = kNodeAModuleMask,
                                  bool allow_node_b = false) noexcept
        : allow_node_b_(allow_node_b && kQmanDoorbellNodeBSiliconValidated),
          allowed_peer_mask_(allow_node_b_
                                 ? static_cast<uint8_t>(allowed_peer_mask & kNodeBModuleMask)
                                 : static_cast<uint8_t>(allowed_peer_mask & kNodeAModuleMask)) {}

    QmanRoceDoorbellPlan(const QmanRoceDoorbellPlan&) = delete;
    QmanRoceDoorbellPlan& operator=(const QmanRoceDoorbellPlan&) = delete;
    QmanRoceDoorbellPlan(QmanRoceDoorbellPlan&& o) noexcept
        : allow_node_b_(o.allow_node_b_),
          allowed_peer_mask_(o.allowed_peer_mask_),
          entries_(std::move(o.entries_)),
          fifo_slots_(std::move(o.fifo_slots_)),
          consumed_(o.consumed_) {
        o.consumed_ = true;
    }
    QmanRoceDoorbellPlan& operator=(QmanRoceDoorbellPlan&& o) noexcept {
        if (this != &o) {
            allow_node_b_      = o.allow_node_b_;
            allowed_peer_mask_ = o.allowed_peer_mask_;
            entries_           = std::move(o.entries_);
            fifo_slots_        = std::move(o.fifo_slots_);
            consumed_          = o.consumed_;
            o.consumed_        = true;
        }
        return *this;
    }

    void clear() noexcept {
        entries_.clear();
        fifo_slots_.clear();
        consumed_ = false;
    }

    uint8_t allowed_peer_mask() const noexcept { return allowed_peer_mask_; }
    size_t  size() const noexcept { return entries_.size(); }
    bool    empty() const noexcept { return entries_.empty(); }
    bool    is_consumed() const noexcept { return consumed_; }
    const std::vector<DoorbellPlanEntry>& entries() const noexcept { return entries_; }

    static constexpr bool is_silicon_validated() noexcept {
        return kQmanDoorbellSiliconValidated;
    }

    bool add_doorbell(const DoorbellRequest& req, std::string* err_msg = nullptr) {
        if (consumed_) {
            if (err_msg) {
                *err_msg = "Refused add_doorbell on consumed single-shot plan "
                           "(NEVER cache/reuse across calls; call clear() first)";
            }
            return false;
        }
        if (req.queried_macro_idx >= 0 &&
            static_cast<uint32_t>(req.queried_macro_idx) != (req.hw_nic >> 1u)) {
            if (err_msg) *err_msg = "queried nic_macro_idx disagrees with hw_nic >> 1";
            return false;
        }
        if (req.queried_phys_port_idx >= 0 &&
            static_cast<uint32_t>(req.queried_phys_port_idx) != (req.hw_nic & 1u)) {
            if (err_msg) *err_msg = "queried nic_phys_port_idx disagrees with hw_nic & 1";
            return false;
        }

        uint64_t lbw = 0ULL;
        uint32_t lbu = 0u;
        if (!derive_nic_db_fifo_lbw_addr(req.local_module, req.hw_nic, req.usr_fifo_num,
                                         req.regs_offset, lbw, lbu, allowed_peer_mask_,
                                         req.strict_suboffset, err_msg, allow_node_b_)) {
            return false;
        }

        uint32_t max_entries = 0u;
        uint32_t usable_credits = 0u;
        if (!validate_db_fifo_size(req.fifo_size_bytes, max_entries, usable_credits)) {
            if (err_msg) {
                *err_msg = "Invalid NIC user DB FIFO size " +
                           std::to_string(req.fifo_size_bytes) +
                           " (must yield power-of-2 entries >= 4)";
            }
            return false;
        }
        (void)usable_credits;

        G2NicUserDb db{};
        UserDbDwords dw{};
        if (!encode_user_db(req.wqe_pi, req.qp_num, req.hw_nic, req.wq_depth, db, dw, err_msg)) {
            return false;
        }

        // Track cumulative credits per (local_module, hw_nic, usr_fifo_num) across the plan.
        const uint64_t key = make_fifo_key(req.local_module, req.hw_nic, req.usr_fifo_num);
        FifoCreditSlot* slot = find_slot(key);
        uint32_t remaining = 0u;
        if (slot != nullptr) {
            if (slot->max_entries != max_entries) {
                if (err_msg) *err_msg = "Conflicting fifo_size for same user DB FIFO in plan";
                return false;
            }
            if (slot->remaining_credits == 0u) {
                if (err_msg) {
                    *err_msg = "User DB FIFO credit exhausted (preserving +1 HW CI lag guard)";
                }
                return false;
            }
            remaining = slot->remaining_credits - 1u;
        } else {
            const uint32_t free_c = db_fifo_free_credits(max_entries, req.fifo_pi, req.fifo_ci);
            if (free_c == 0u) {
                if (err_msg) {
                    *err_msg = "User DB FIFO full at snapshot (preserving +1 HW CI lag guard)";
                }
                return false;
            }
            remaining = free_c - 1u;
        }

        // Commit state only after every validation check succeeds (strong exception safety).
        if (slot != nullptr) {
            slot->remaining_credits = remaining;
        } else {
            fifo_slots_.push_back(FifoCreditSlot{key, max_entries, remaining});
        }

        DoorbellPlanEntry e{};
        e.local_module       = req.local_module;
        e.remote_module      = allow_node_b_
                                   ? node_b_peer_module(req.local_module, req.hw_nic)
                                   : node_a_peer_module(req.local_module, req.hw_nic);
        e.hw_nic             = req.hw_nic;
        e.usr_fifo_num       = req.usr_fifo_num;
        e.regs_offset        = req.regs_offset;
        e.max_entries        = max_entries;
        e.credits_after      = remaining;
        e.lbw_addr           = lbw;
        e.lbu_addr           = lbu;
        e.user_db            = db;
        e.dwords             = dw;
        e.eng_barrier_before = req.eng_barrier_before;
        entries_.push_back(e);
        return true;
    }

    // Convenience helper consuming live `DirectRocePortState` and `DirectRoceQpState` directly.
    // WARNING (internal P2-9): Captures transient `ps.fifo_pi` and `qs.pi` (`wqe_pi`) at call time.
    // The emitted packets are strictly single-use and MUST NEVER be cached or replayed across calls!
    bool add_from_states(uint32_t local_module,
                         const DirectRocePortState& ps,
                         const DirectRoceQpState& qs,
                         bool eng_barrier_before = true,
                         std::string* err_msg = nullptr) {
        if (!ps.ready) {
            if (err_msg) *err_msg = "DirectRocePortState not ready";
            return false;
        }
        if (!qs.connected || qs.hw_nic != ps.hw_nic) {
            if (err_msg) *err_msg = "DirectRoceQpState not connected or hw_nic mismatch";
            return false;
        }
        uint32_t ci_snap = 0u;
        if (ps.fifo_ci_cpu != nullptr) {
            ci_snap = *reinterpret_cast<const volatile uint32_t*>(ps.fifo_ci_cpu);
        }
        DoorbellRequest req{};
        req.local_module       = local_module;
        req.hw_nic             = ps.hw_nic;
        req.usr_fifo_num       = ps.fifo_num;
        req.regs_offset        = ps.fifo_regs_offset;
        req.fifo_size_bytes    = ps.fifo_size;
        req.fifo_pi            = ps.fifo_pi;
        req.fifo_ci            = ci_snap;
        req.qp_num             = qs.qp_num;
        req.wq_depth           = qs.wq_depth;
        req.wqe_pi             = qs.pi;
        req.eng_barrier_before = eng_barrier_before;
        return add_doorbell(req, err_msg);
    }

    // Fail-closed Engine QMAN `MSG_LONG` serializer (32 bytes per doorbell entry).
    // Returns false unless `kQmanDoorbellSiliconValidated` is true or caller explicitly
    // sets `allow_unvalidated_silicon_probe = true` in an isolated Node A probe.
    bool emit_qman_msg_long(std::vector<uint8_t>& out,
                            bool allow_unvalidated_silicon_probe = false,
                            std::string* err_msg = nullptr) const {
        if (!kQmanDoorbellSiliconValidated && !allow_unvalidated_silicon_probe) {
            if (err_msg) {
                *err_msg = "Fail-closed: QMAN RoCE doorbell is not silicon-validated "
                           "(kQmanDoorbellSiliconValidated == false); use host ring_doorbell()";
            }
            return false;
        }
        if (consumed_) {
            if (err_msg) {
                *err_msg = "NEVER CACHE/REPLAY QmanRoceDoorbellPlan: plan captures live "
                           "wqe_pi/fifo_pi and was already emitted; call clear() and rebuild";
            }
            return false;
        }
        if (entries_.empty()) {
            if (err_msg) *err_msg = "Doorbell plan is empty";
            return false;
        }
        const size_t base = out.size();
        out.reserve(base + entries_.size() * 2u * sizeof(ge::QmanPacketMsgLong));
        for (const auto& e : entries_) {
            const auto pair = build_msg_long_pair(e);
            const auto* raw = reinterpret_cast<const uint8_t*>(pair.data());
            out.insert(out.end(), raw, raw + sizeof(pair));
        }
        consumed_ = true;
        return true;
    }

    // Fail-closed `compute0` Scheduler ARC `LBW_WRITE` serializer (24 bytes per doorbell).
    bool emit_sched_lbw_writes(std::vector<uint8_t>& out,
                               bool wait_fence_first = false,
                               uint8_t fence_id = 0u,
                               uint8_t target = 0u,
                               bool allow_unvalidated_silicon_probe = false,
                               std::string* err_msg = nullptr) const {
        if (!kQmanDoorbellSiliconValidated && !allow_unvalidated_silicon_probe) {
            if (err_msg) {
                *err_msg = "Fail-closed: ARC LBW_WRITE RoCE doorbell is not silicon-validated "
                           "(kQmanDoorbellSiliconValidated == false); use host ring_doorbell()";
            }
            return false;
        }
        if (consumed_) {
            if (err_msg) {
                *err_msg = "NEVER CACHE/REPLAY QmanRoceDoorbellPlan: plan captures live "
                           "wqe_pi/fifo_pi and was already emitted; call clear() and rebuild";
            }
            return false;
        }
        if (entries_.empty()) {
            if (err_msg) *err_msg = "Doorbell plan is empty";
            return false;
        }
        if (wait_fence_first && (fence_id >= 64u || target == 0u || target >= 64u)) {
            if (err_msg) *err_msg = "Invalid scheduler fence_id (0..63) or target (1..63)";
            return false;
        }
        const size_t base = out.size();
        out.reserve(base + entries_.size() * 2u * sizeof(ge::SchedCmdLbwWrite));
        for (size_t i = 0; i < entries_.size(); ++i) {
            const bool wf = wait_fence_first && (i == 0u);
            const auto pair = build_sched_lbw_pair(entries_[i], wf, fence_id, target);
            const auto* raw = reinterpret_cast<const uint8_t*>(pair.data());
            out.insert(out.end(), raw, raw + sizeof(pair));
        }
        consumed_ = true;
        return true;
    }

private:
    struct FifoCreditSlot {
        uint64_t key               = 0ULL;
        uint32_t max_entries       = 0u;
        uint32_t remaining_credits = 0u;
    };

    static constexpr uint64_t make_fifo_key(uint32_t local_mod,
                                            uint32_t hw_nic,
                                            uint32_t fifo_num) noexcept {
        return (static_cast<uint64_t>(local_mod) << 32) |
               (static_cast<uint64_t>(hw_nic) << 16) |
               static_cast<uint64_t>(fifo_num);
    }

    FifoCreditSlot* find_slot(uint64_t key) noexcept {
        for (auto& s : fifo_slots_) {
            if (s.key == key) return &s;
        }
        return nullptr;
    }

    bool                           allow_node_b_      = false;
    uint8_t                        allowed_peer_mask_ = kNodeAModuleMask;
    std::vector<DoorbellPlanEntry> entries_;
    std::vector<FifoCreditSlot>    fifo_slots_;
    mutable bool                   consumed_ = false;
};

// ============================================================================
// Cross-Layer MME || TPC Overlap Schedule Helper (Hiding MoE Epilogue Tail)
// ============================================================================

enum class OverlapMode : uint8_t {
    kDisabled            = 0u,
    kSplitHalfIntraLayer = 1u, // Half-0 TPC epilogue || Half-1 MME (respects layer RAW)
    kCrossLayerDisjoint  = 2u, // Layer L TPC epilogue || Layer L+1 independent MME
    kCrossLayerDualEpoch = 3u, // Same with PreparedChain epoch_snapshot SOB tracking
};

struct CrossLayerOverlapSpec {
    uint32_t layer_idx              = 0u;
    uint32_t num_layers             = 0u;
    double   moe_epilogue_us        = 0.0;  // TPC tail to hide (e.g. ~27.6 us/layer x 42 = 1.16 ms)
    double   next_mme_us            = 0.0;  // Overlappable MME work window
    double   allreduce_us           = 0.0;  // Optional inter-rank AR between L and L+1
    bool     has_data_dependency    = true; // True if next MME reads L's epilogue output
    bool     buffers_disjoint       = false;// Caller proof: TPC write VA != MME read/write VA
    bool     split_half_enabled     = false;// True when work is split into 2 disjoint halves
    bool     epoch_snapshot_enabled = false;// Matches PreparedChain::enable_epoch_snapshot
    bool     prefer_qman_doorbell   = false;// Request QMAN doorbell (gated by validation flag)
    uint32_t epoch_sob_current      = 0u;
    uint32_t tpc_sigs_in_slot       = 24u;  // 24 TPC completions
    uint32_t next_tpc_sigs          = 24u;  // Next wave TPC completions
    uint32_t mme_sigs_in_slot       = 4u;   // 4 MME completions
    uint32_t safe_sob_limit         = kG2SafeMaxSobPerSeg;
};

struct CrossLayerOverlapHint {
    OverlapMode mode                                 = OverlapMode::kDisabled;
    bool        safe_to_overlap                      = false;
    uint8_t     barrier_engine_mask                  = 0x3u; // bit0=MME, bit1=TPC
    bool        emit_mme_wait_tpc_sob                = true;
    bool        use_qman_doorbell_after_epilogue     = false;
    uint32_t    projected_sob_total                  = 0u;
    double      baseline_us                          = 0.0;
    double      critical_path_us                     = 0.0;
    double      hidden_us                            = 0.0;
    const char* reject_reason                        = "uninitialized";
};

inline bool is_valid_nonneg_us(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

inline CrossLayerOverlapHint plan_cross_layer_overlap(
    const CrossLayerOverlapSpec& s) noexcept {
    CrossLayerOverlapHint h{};

    if (!is_valid_nonneg_us(s.moe_epilogue_us) || !is_valid_nonneg_us(s.next_mme_us) ||
        !is_valid_nonneg_us(s.allreduce_us)) {
        h.reject_reason = "non-finite or negative timing input";
        return h;
    }

    h.baseline_us      = s.moe_epilogue_us + s.allreduce_us + s.next_mme_us;
    h.critical_path_us = h.baseline_us;

    if (s.num_layers == 0u || s.layer_idx >= s.num_layers) {
        h.reject_reason = "layer_idx out of range";
        return h;
    }
    if (!s.buffers_disjoint) {
        h.reject_reason = "buffers not proven disjoint (aliasing hazard)";
        return h;
    }
    if (s.moe_epilogue_us <= 0.0 || s.next_mme_us <= 0.0) {
        h.reject_reason = "zero overlap window";
        return h;
    }

    const uint32_t sob_cap = std::min(s.safe_sob_limit, kG2HwMaxSobValue);
    const uint64_t sob_sum = static_cast<uint64_t>(s.epoch_sob_current) +
                             static_cast<uint64_t>(s.tpc_sigs_in_slot) +
                             static_cast<uint64_t>(s.next_tpc_sigs) +
                             static_cast<uint64_t>(s.mme_sigs_in_slot);
    if (sob_sum > sob_cap) {
        h.projected_sob_total = static_cast<uint32_t>(std::min<uint64_t>(sob_sum, UINT32_MAX));
        h.reject_reason = "15-bit SOB headroom exceeded";
        return h;
    }
    h.projected_sob_total = static_cast<uint32_t>(sob_sum);

    // Gate device-side QMAN doorbell strictly behind kQmanDoorbellSiliconValidated.
    h.use_qman_doorbell_after_epilogue =
        s.prefer_qman_doorbell && kQmanDoorbellSiliconValidated;

    // Case 1: Strict cross-layer RAW dependency -> only safe via 2-half intra-layer pipeline.
    if (s.has_data_dependency) {
        if (!s.split_half_enabled) {
            h.reject_reason = "RAW data dependency without split_half_enabled";
            return h;
        }
        // Half 0: MME0 -> TPC0; Half 1: MME1 runs concurrently with TPC0 -> TPC1.
        const double half_epi = 0.5 * s.moe_epilogue_us;
        const double half_mme = 0.5 * s.next_mme_us;
        const double hidden   = std::min(half_epi, half_mme);
        h.mode                = OverlapMode::kSplitHalfIntraLayer;
        h.safe_to_overlap     = true;
        h.barrier_engine_mask = 0x3u;
        h.emit_mme_wait_tpc_sob = true;
        h.hidden_us           = hidden;
        h.critical_path_us    = h.baseline_us - hidden;
        h.reject_reason       = "ok";
        return h;
    }

    // Case 2: No cross-layer RAW dependency (e.g. disjoint shared-expert / parallel branch /
    // next-layer pre-norm prefetch). Requires layer_idx + 1 < num_layers and no blocking AR.
    if (s.layer_idx + 1u >= s.num_layers) {
        h.reject_reason = "final layer has no successor layer";
        return h;
    }
    if (s.allreduce_us > 0.0 && !s.split_half_enabled) {
        h.reject_reason = "blocking allreduce between layers without split_half_enabled";
        return h;
    }

    const double hidden = std::min(s.moe_epilogue_us, s.next_mme_us);
    h.mode = s.epoch_snapshot_enabled ? OverlapMode::kCrossLayerDualEpoch
                                      : OverlapMode::kCrossLayerDisjoint;
    h.safe_to_overlap       = true;
    h.barrier_engine_mask   = 0x3u;
    h.emit_mme_wait_tpc_sob = false; // Disjoint stream; SOB resolved at epoch join
    h.hidden_us             = hidden;
    h.critical_path_us      = std::max(s.moe_epilogue_us, s.next_mme_us) + s.allreduce_us;
    h.reject_reason         = "ok";
    return h;
}

struct StepOverlapSummary {
    uint32_t eligible_layers      = 0u;
    double   total_baseline_ms    = 0.0;
    double   total_overlapped_ms  = 0.0;
    double   total_saved_ms       = 0.0;
};

inline StepOverlapSummary estimate_step_overlap_summary(
    const CrossLayerOverlapSpec& template_spec) noexcept {
    StepOverlapSummary out{};
    CrossLayerOverlapSpec cur = template_spec;
    for (uint32_t l = 0u; l < template_spec.num_layers; ++l) {
        cur.layer_idx = l;
        const CrossLayerOverlapHint h = plan_cross_layer_overlap(cur);
        out.total_baseline_ms   += h.baseline_us * 1e-3;
        out.total_overlapped_ms += h.critical_path_us * 1e-3;
        if (h.safe_to_overlap) {
            ++out.eligible_layers;
            out.total_saved_ms += h.hidden_us * 1e-3;
            cur.epoch_sob_current = h.projected_sob_total;
            // Reset simulated segment counter at safe segment boundary when needed.
            if (cur.epoch_sob_current + cur.tpc_sigs_in_slot + cur.next_tpc_sigs +
                    cur.mme_sigs_in_slot > std::min(cur.safe_sob_limit, kG2HwMaxSobValue)) {
                cur.epoch_sob_current = 0u;
            }
        }
    }
    return out;
}

// ============================================================================
// Wave-12 Item #1: Strict Per-Probe Timeout Guards & Register/SOB Verifiers
// Guarantees isolated Node A silicon probes can NEVER hang a card and verifies
// exact 2x32-bit UMR doorbell ordering (dw0 at +0 before dw1 commit at +4).
// ============================================================================

inline constexpr double kMinProbeTimeoutMs     = 10.0;
inline constexpr double kDefaultProbeTimeoutMs = 250.0;
inline constexpr double kMaxProbeTimeoutMs     = 2000.0;
inline constexpr double kMaxSuiteTimeoutMs     = 10000.0;

struct SiliconProbeGuardConfig {
    uint32_t mod_a             = 4u;
    uint32_t mod_b             = 5u;
    uint32_t links             = 1u;
    uint32_t probe2_iters      = 32u;
    double   per_probe_ms      = kDefaultProbeTimeoutMs;
    double   total_suite_ms    = 4000.0;
    bool     require_node_a    = true;
};

inline bool validate_silicon_probe_guard(const SiliconProbeGuardConfig& cfg,
                                         std::string* err_msg = nullptr) {
    if (!is_node_a_module(cfg.mod_a) || !is_node_a_module(cfg.mod_b)) {
        if (err_msg) *err_msg = "Silicon probe refused: modules must be Node A (4..7 only)";
        return false;
    }
    if (cfg.mod_a == cfg.mod_b) {
        if (err_msg) *err_msg = "Silicon probe refused: mod_a and mod_b must be distinct";
        return false;
    }
    if (cfg.links < 1u || cfg.links > kG2LinksPerPeer) {
        if (err_msg) *err_msg = "Silicon probe refused: links must be in [1..3]";
        return false;
    }
    if (cfg.probe2_iters == 0u || cfg.probe2_iters > 256u) {
        if (err_msg) *err_msg = "Silicon probe refused: probe2_iters must be in [1..256]";
        return false;
    }
    if (!std::isfinite(cfg.per_probe_ms) ||
        cfg.per_probe_ms < kMinProbeTimeoutMs || cfg.per_probe_ms > kMaxProbeTimeoutMs) {
        if (err_msg) *err_msg = "Silicon probe refused: per_probe_ms must be finite in [10, 2000] ms";
        return false;
    }
    if (!std::isfinite(cfg.total_suite_ms) ||
        cfg.total_suite_ms < cfg.per_probe_ms || cfg.total_suite_ms > kMaxSuiteTimeoutMs) {
        if (err_msg) *err_msg = "Silicon probe refused: total_suite_ms must be finite in [per_probe_ms, 10000] ms";
        return false;
    }
    return true;
}

class ProbeWatchdog {
public:
    explicit ProbeWatchdog(double budget_ms) noexcept
        : start_(std::chrono::steady_clock::now()),
          budget_ms_(std::clamp(std::isfinite(budget_ms) ? budget_ms : kDefaultProbeTimeoutMs,
                                kMinProbeTimeoutMs, kMaxSuiteTimeoutMs)) {}

    [[nodiscard]] double elapsed_ms() const noexcept {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_).count();
    }

    [[nodiscard]] double remaining_ms() const noexcept {
        const double rem = budget_ms_ - elapsed_ms();
        return (rem > 0.0) ? rem : 0.0;
    }

    [[nodiscard]] static double clamp_remaining_timeout_ms(double rem_ms,
                                                           double per_probe_ms) noexcept {
        // [W12-Audit P2-2] Never return 0.0 when expired (0 can mean infinite wait in wait APIs).
        if (!std::isfinite(rem_ms) || rem_ms <= 0.0) return -1.0;
        const double cap = std::clamp(std::isfinite(per_probe_ms) ? per_probe_ms : kDefaultProbeTimeoutMs,
                                      kMinProbeTimeoutMs, kMaxProbeTimeoutMs);
        return std::min(cap, rem_ms);
    }

    [[nodiscard]] double step_timeout_ms(double per_probe_ms) const noexcept {
        return clamp_remaining_timeout_ms(remaining_ms(), per_probe_ms);
    }

    [[nodiscard]] double clamped_step_timeout_ms(double per_probe_ms) const noexcept {
        return step_timeout_ms(per_probe_ms);
    }

    [[nodiscard]] bool expired() const noexcept {
        return elapsed_ms() >= budget_ms_;
    }

private:
    std::chrono::steady_clock::time_point start_;
    double                                budget_ms_ = kDefaultProbeTimeoutMs;
};

// Pure CPU verifier for serialized Engine QMAN `MSG_LONG` doorbell byte streams:
// confirms every doorbell emits exact ordered 2x32-bit writes (`dw0` at +0, `dw1` commit at +4),
// `weakly_ordered == 0`, `msg_barrier == 1`, valid Node A UMR LBW address, and `eng_barrier`
// parity matching the planned entries.
inline bool verify_msg_long_doorbell_sequence(const std::vector<uint8_t>& raw,
                                              const QmanRoceDoorbellPlan& plan,
                                              std::string* err_msg = nullptr) {
    const size_t expected_bytes = plan.size() * 2u * sizeof(ge::QmanPacketMsgLong);
    if (plan.empty() || raw.size() != expected_bytes) {
        if (err_msg) *err_msg = "MSG_LONG stream byte size mismatch against doorbell plan";
        return false;
    }
    for (size_t i = 0u; i < plan.size(); ++i) {
        const auto& e = plan.entries()[i];
        ge::QmanPacketMsgLong p0{}, p1{};
        const size_t off = i * 2u * sizeof(ge::QmanPacketMsgLong);
        std::memcpy(&p0, raw.data() + off, sizeof(p0));
        std::memcpy(&p1, raw.data() + off + sizeof(p0), sizeof(p1));
        if (p0.opcode != ge::kQmanMsgLong || p1.opcode != ge::kQmanMsgLong) {
            if (err_msg) *err_msg = "MSG_LONG doorbell opcode mismatch";
            return false;
        }
        if (p0.weakly_ordered != 0u || p1.weakly_ordered != 0u ||
            p0.msg_barrier != 1u || p1.msg_barrier != 1u) {
            if (err_msg) *err_msg = "MSG_LONG doorbell ordering flags violated (requires WO=0, MB=1)";
            return false;
        }
        if (p0.eng_barrier != (e.eng_barrier_before ? 1u : 0u) || p1.eng_barrier != 0u) {
            if (err_msg) *err_msg = "MSG_LONG doorbell eng_barrier mismatch";
            return false;
        }
        if (p0.addr != e.lbw_addr || p1.addr != e.lbw_addr + 4ULL) {
            if (err_msg) *err_msg = "MSG_LONG doorbell LBW address sequence mismatch (+0 then +4 required)";
            return false;
        }
        if (p0.value != e.dwords.dw0 || p1.value != e.dwords.dw1) {
            if (err_msg) *err_msg = "MSG_LONG doorbell payload dword mismatch (dw0 then dw1 required)";
            return false;
        }
    }
    return true;
}

// Pure CPU verifier for serialized `compute0` Scheduler ARC `LBW_WRITE` doorbell byte streams.
inline bool verify_sched_lbw_doorbell_sequence(const std::vector<uint8_t>& raw,
                                               const QmanRoceDoorbellPlan& plan,
                                               bool expect_wait_fence_first = false,
                                               uint8_t expect_fence_id = 0u,
                                               uint8_t expect_target = 0u,
                                               std::string* err_msg = nullptr) {
    const size_t expected_bytes = plan.size() * 2u * sizeof(ge::SchedCmdLbwWrite);
    if (plan.empty() || raw.size() != expected_bytes) {
        if (err_msg) *err_msg = "SchedCmdLbwWrite stream byte size mismatch against doorbell plan";
        return false;
    }
    for (size_t i = 0u; i < plan.size(); ++i) {
        const auto& e = plan.entries()[i];
        ge::SchedCmdLbwWrite c0{}, c1{};
        const size_t off = i * 2u * sizeof(ge::SchedCmdLbwWrite);
        std::memcpy(&c0, raw.data() + off, sizeof(c0));
        std::memcpy(&c1, raw.data() + off + sizeof(c0), sizeof(c1));
        if (c0.opcode != ge::kOpLbwWrite || c1.opcode != ge::kOpLbwWrite) {
            if (err_msg) *err_msg = "SchedCmdLbwWrite opcode mismatch";
            return false;
        }
        const bool wf = expect_wait_fence_first && (i == 0u);
        if ((c0.fence != 0u) != wf || c1.fence != 0u) {
            if (err_msg) *err_msg = "SchedCmdLbwWrite fence placement mismatch (only first write may fence)";
            return false;
        }
        if (wf && (c0.fence_id != expect_fence_id || c0.target != expect_target)) {
            if (err_msg) *err_msg = "SchedCmdLbwWrite fence_id/target mismatch";
            return false;
        }
        if (c0.dst_addr != e.lbu_addr || c1.dst_addr != e.lbu_addr + 4u) {
            if (err_msg) *err_msg = "SchedCmdLbwWrite LBU address sequence mismatch (+0 then +4 required)";
            return false;
        }
        if (c0.src_data != e.dwords.dw0 || c1.src_data != e.dwords.dw1) {
            if (err_msg) *err_msg = "SchedCmdLbwWrite payload dword mismatch (dw0 then dw1 required)";
            return false;
        }
    }
    return true;
}

} // namespace banz::qman_roce
